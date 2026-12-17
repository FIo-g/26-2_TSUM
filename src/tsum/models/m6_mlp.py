"""Memory-safe 3-fold OOF Cut-In MLP (M6-A) fusing tabular features + 192d E2 embeddings."""
from __future__ import annotations

from collections.abc import Sequence
import copy
import json
import math
from pathlib import Path
from typing import Any
import warnings

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score
from sklearn.model_selection import StratifiedGroupKFold
import torch
from torch import nn

from tsum.models.m4_rule import normalize_id
from tsum.schema import E2_FEATURE_COLS, KEY_COLS, LABEL_FRAMES, PAST_FEATURE_COLS

_TABULAR_COLS: tuple[str, ...] = (*PAST_FEATURE_COLS, *E2_FEATURE_COLS)
_CHUNK_PRED: int = 8192


class CutInMLP(nn.Module):
    """Lightweight MLP over standardized past/E2 tabular features and 192d social token."""

    def __init__(self, in_dim: int, hidden: tuple[int, ...] = (128, 64), dropout: float = 0.2) -> None:
        super().__init__()
        layers: list[nn.Module] = []
        dim = int(in_dim)
        for h in hidden:
            layers.extend([nn.Linear(dim, int(h)), nn.LayerNorm(int(h)), nn.GELU(), nn.Dropout(float(dropout))])
            dim = int(h)
        layers.append(nn.Linear(dim, 1))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)


def make_scenario_folds(
    seq_ids: np.ndarray,
    y: np.ndarray,
    n_splits: int = 3,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Create disjoint scenario-grouped folds stratified by binary label."""
    groups = np.asarray([normalize_id(s) for s in seq_ids], dtype=object)
    labels = np.asarray(y, dtype=np.int64)
    if len(np.unique(groups)) < n_splits:
        raise ValueError(f"Need at least n_splits={n_splits} unique scenarios, got {len(np.unique(groups))}")
    splitter = StratifiedGroupKFold(n_splits=int(n_splits))
    dummy_x = np.zeros((len(labels), 1), dtype=np.float32)
    return [(tr, va) for tr, va in splitter.split(dummy_x, labels, groups)]


def _match_interval_mask(
    seq_col: np.ndarray,
    trk_col: np.ndarray,
    ts_col: np.ndarray,
    intervals: dict[tuple[str, str], list[tuple[int, int]]],
) -> np.ndarray:
    mask = np.zeros(len(ts_col), dtype=bool)
    if not intervals:
        return mask
    target_seqs = {k[0] for k in intervals}
    cand_idx = np.flatnonzero(np.isin(seq_col, list(target_seqs)))
    for i in cand_idx:
        spans = intervals.get((seq_col[i], trk_col[i]))
        if spans is None:
            continue
        t = int(ts_col[i])
        if any(lo <= t <= hi for lo, hi in spans):
            mask[i] = True
    return mask


def _parse_labels_and_hardnegs(
    fit_df: pd.DataFrame,
    labels_fit_csv: Path,
    hardneg_fit_csv: Path | None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return `(y_pos, is_ambiguous, is_hardneg)` aligned with `fit_df` rows."""
    lbl = pd.read_csv(labels_fit_csv, dtype={"seq_id": str, "track_id": str})
    pos_spans: dict[tuple[str, str], list[tuple[int, int]]] = {}
    ambig_keys: set[tuple[str, str]] = set()
    for r in lbl.itertuples(index=False):
        key = (normalize_id(r.seq_id), normalize_id(r.track_id))
        et = str(r.event_type).strip()
        if et == "cut_in":
            pos_spans.setdefault(key, []).append((int(r.t_start_idx), int(r.t_cross_idx)))
        elif et == "cut_in_ambiguous":
            ambig_keys.add(key)

    hn_spans: dict[tuple[str, str], list[tuple[int, int]]] = {}
    if hardneg_fit_csv is not None and Path(hardneg_fit_csv).is_file():
        hn = pd.read_csv(hardneg_fit_csv, dtype={"seq_id": str, "track_id": str})
        for r in hn.itertuples(index=False):
            key = (normalize_id(r.seq_id), normalize_id(r.track_id))
            tc_idx = int(r.t_cross_idx)
            hn_spans.setdefault(key, []).append((tc_idx - LABEL_FRAMES, tc_idx))

    seq_col = np.array([normalize_id(s) for s in fit_df["seq_id"]], dtype=object)
    trk_col = np.array([normalize_id(t) for t in fit_df["track_id"]], dtype=object)
    ts_col = pd.to_numeric(fit_df["timestep"], errors="raise").to_numpy(dtype=np.int64)

    y_pos = _match_interval_mask(seq_col, trk_col, ts_col, pos_spans)
    is_hardneg = _match_interval_mask(seq_col, trk_col, ts_col, hn_spans)

    is_ambig = np.zeros(len(fit_df), dtype=bool)
    if ambig_keys:
        amb_seqs = {k[0] for k in ambig_keys}
        for i in np.flatnonzero(np.isin(seq_col, list(amb_seqs))):
            if (seq_col[i], trk_col[i]) in ambig_keys:
                is_ambig[i] = True
    y_pos[is_ambig] = False
    return y_pos, is_ambig, is_hardneg


def _assemble_chunk(
    tab: np.ndarray,
    emb: np.ndarray,
    idx: np.ndarray,
    mean: np.ndarray | None = None,
    std: np.ndarray | None = None,
) -> np.ndarray:
    t_part = np.nan_to_num(tab[idx], nan=0.0, posinf=0.0, neginf=0.0)
    e_part = np.nan_to_num(np.asarray(emb[idx], dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    x = np.concatenate([t_part, e_part], axis=1)
    if mean is not None and std is not None:
        x = (x - mean) / std
    return x


@torch.inference_mode()
def _predict_stream(
    model: CutInMLP,
    tab: np.ndarray,
    emb: np.ndarray,
    indices: np.ndarray,
    mean: np.ndarray,
    std: np.ndarray,
    torch_device: torch.device,
) -> np.ndarray:
    model.eval()
    out = np.empty(len(indices), dtype=np.float64)
    for lo in range(0, len(indices), _CHUNK_PRED):
        hi = min(len(indices), lo + _CHUNK_PRED)
        x_np = _assemble_chunk(tab, emb, indices[lo:hi], mean, std)
        logits = model(torch.from_numpy(x_np).to(torch_device))
        out[lo:hi] = torch.sigmoid(logits).cpu().numpy()
    return out


def _eval_fold_score(y_val: np.ndarray, probs: np.ndarray) -> float:
    if len(y_val) == 0:
        return 0.0
    if 0 < int(y_val.sum()) < len(y_val):
        return float(average_precision_score(y_val, probs))
    p = np.clip(probs, 1e-6, 1.0 - 1e-6)
    bce = -np.mean(y_val * np.log(p) + (1.0 - y_val) * np.log(1.0 - p))
    return float(-bce)


def train_m6a_oof_and_predict(
    fit_df: pd.DataFrame,
    fit_emb: np.ndarray,
    labels_fit_csv: Path,
    dev_df: pd.DataFrame,
    dev_emb: np.ndarray,
    val_df: pd.DataFrame,
    val_emb: np.ndarray,
    out_dir: Path,
    *,
    hardneg_fit_csv: Path | None = None,
    neg_ratio: int = 20,
    seeds: tuple[int, ...] = (0, 1, 2),
    n_folds: int = 3,
    epochs: int = 20,
    batch_size: int = 1024,
    device: str = "cuda",
    tabular_cols: Sequence[str] | None = None,
    hidden: tuple[int, ...] = (128, 64),
    regime: str = "A",
    prob_col_name: str = "m6a_prob",
    file_prefix: str = "m6a",
) -> dict[str, Path]:
    """Train 3-fold scenario-OOF `CutInMLP` with per-fold hard-neg retention & CPU streaming."""
    if regime not in {"A", "B"}:
        raise ValueError(f"regime must be 'A' or 'B', got {regime!r}")
    tab_cols = tuple(tabular_cols) if tabular_cols is not None else _TABULAR_COLS
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    for name, df, emb in (("fit", fit_df, fit_emb), ("dev", dev_df, dev_emb), ("val", val_df, val_emb)):
        missing = [c for c in (*KEY_COLS, *tab_cols) if c not in df.columns]
        if missing:
            raise ValueError(f"{name}_df missing required columns: {missing}")
        if emb.ndim != 2 or emb.shape[0] != len(df):
            raise ValueError(f"{name}_emb shape {emb.shape} incompatible with len({name}_df)={len(df)}")
    if not (fit_emb.shape[1] == dev_emb.shape[1] == val_emb.shape[1]):
        raise ValueError("Embedding dimension mismatch across fit/dev/val")

    fit_seqs = {normalize_id(s) for s in fit_df["seq_id"]}
    dev_seqs = {normalize_id(s) for s in dev_df["seq_id"]}
    val_seqs = {normalize_id(s) for s in val_df["seq_id"]}
    if not (fit_seqs.isdisjoint(dev_seqs) and fit_seqs.isdisjoint(val_seqs) and dev_seqs.isdisjoint(val_seqs)):
        raise ValueError("Scenario leakage detected across fit/dev/val splits")

    y_pos, is_ambig, is_hardneg = _parse_labels_and_hardnegs(fit_df, Path(labels_fit_csv), hardneg_fit_csv)
    folds = make_scenario_folds(fit_df["seq_id"].to_numpy(), y_pos.astype(np.int64), n_splits=n_folds)

    k10 = pd.to_numeric(fit_df["kappa_ego"], errors="coerce").fillna(0.0).to_numpy(dtype=np.float64) if "kappa_ego" in fit_df.columns else np.zeros(len(fit_df))
    k20 = pd.to_numeric(fit_df["kappa_ego_20"], errors="coerce").fillna(0.0).to_numpy(dtype=np.float64) if "kappa_ego_20" in fit_df.columns else np.zeros(len(fit_df))
    is_curve_fit = (np.abs(k10) >= 0.002) | (np.abs(k20) >= 0.002)
    is_stat_fit = (
        pd.to_numeric(fit_df["v_abs_10"], errors="coerce").fillna(99.0).to_numpy(dtype=np.float64) < 0.5
        if "v_abs_10" in fit_df.columns
        else np.zeros(len(fit_df), dtype=bool)
    )

    fit_tab = fit_df[list(tab_cols)].to_numpy(dtype=np.float32, copy=False)
    dev_tab = dev_df[list(tab_cols)].to_numpy(dtype=np.float32, copy=False)
    val_tab = val_df[list(tab_cols)].to_numpy(dtype=np.float32, copy=False)
    in_dim = len(tab_cols) + int(fit_emb.shape[1])

    use_device = device if (device != "cuda" or torch.cuda.is_available()) else "cpu"
    torch_device = torch.device(use_device)

    oof_prob = np.zeros(len(fit_df), dtype=np.float64)
    dev_prob = np.zeros(len(dev_df), dtype=np.float64)
    val_prob = np.zeros(len(val_df), dtype=np.float64)
    dev_all_idx = np.arange(len(dev_df), dtype=np.int64)
    val_all_idx = np.arange(len(val_df), dtype=np.int64)

    best_epochs: dict[str, list[int]] = {}
    min_best_epoch = epochs

    for seed in seeds:
        oof_seed = np.zeros(len(fit_df), dtype=np.float64)
        dev_seed = np.zeros(len(dev_df), dtype=np.float64)
        val_seed = np.zeros(len(val_df), dtype=np.float64)
        seed_best_epochs: list[int] = []

        for fold_idx, (tr_idx, va_idx) in enumerate(folds):
            rng = np.random.default_rng([int(seed), int(fold_idx)])
            torch.manual_seed(int(seed) * 100 + int(fold_idx))

            tr_keep = tr_idx[~is_ambig[tr_idx]]
            pos_tr = tr_keep[y_pos[tr_keep]]
            hn_tr = tr_keep[(~y_pos[tr_keep]) & is_hardneg[tr_keep]]
            gen_tr = tr_keep[(~y_pos[tr_keep]) & (~is_hardneg[tr_keep])]
            max_gen = max(1, int(neg_ratio)) * max(len(pos_tr), 1)
            if len(gen_tr) > max_gen:
                if regime == "B":
                    # Stratify ordinary negatives across (is_curve, is_stationary) buckets
                    buckets = is_curve_fit[gen_tr].astype(np.int64) * 2 + is_stat_fit[gen_tr].astype(np.int64)
                    counts = np.bincount(buckets, minlength=4)
                    exact = counts * (max_gen / len(gen_tr))
                    take = np.floor(exact).astype(np.int64)
                    rem = max_gen - int(take.sum())
                    if rem > 0:
                        avail = np.flatnonzero((counts - take) > 0)
                        w_b = np.where((exact - take)[avail] > 0, (exact - take)[avail], 1e-12)
                        w_b /= w_b.sum()
                        take[rng.choice(avail, size=rem, replace=False, p=w_b)] += 1
                    parts = [
                        rng.choice(gen_tr[buckets == b], size=int(take[b]), replace=False)
                        for b in range(4) if take[b] > 0
                    ]
                    gen_tr = np.concatenate(parts) if parts else gen_tr[:max_gen]
                else:
                    gen_tr = rng.choice(gen_tr, size=max_gen, replace=False)

            sampled_tr = np.concatenate([pos_tr, hn_tr, gen_tr])
            y_tr = y_pos[sampled_tr].astype(np.float32)
            sw_tr = np.ones(len(sampled_tr), dtype=np.float32)
            if regime == "B":
                c_s = is_curve_fit[sampled_tr]
                h_s = is_hardneg[sampled_tr]
                st_s = is_stat_fit[sampled_tr]
                sw_tr[c_s & ((y_tr > 0.5) | h_s)] = 2.0
                sw_tr[(y_tr < 0.5) & (~h_s) & (c_s | st_s)] = 1.5

            x_tr_raw = _assemble_chunk(fit_tab, fit_emb, sampled_tr)
            mean = x_tr_raw.mean(axis=0)
            std = x_tr_raw.std(axis=0)
            std = np.where(std < 1e-6, 1.0, std).astype(np.float32)
            x_tr = (x_tr_raw - mean) / std
            del x_tr_raw

            va_eval_idx = va_idx[~is_ambig[va_idx]]
            y_va_eval = y_pos[va_eval_idx].astype(np.int64)

            model = CutInMLP(in_dim=in_dim, hidden=hidden).to(torch_device)
            n_pos = int(y_tr.sum())
            n_neg = len(y_tr) - n_pos
            pos_w = min(max(n_neg / max(n_pos, 1), 1.0), 5.0)
            criterion = nn.BCEWithLogitsLoss(
                pos_weight=torch.tensor([pos_w], dtype=torch.float32, device=torch_device),
                reduction="none",
            )
            optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, int(epochs)))

            init_va = _predict_stream(model, fit_tab, fit_emb, va_eval_idx, mean, std, torch_device)
            best_score = _eval_fold_score(y_va_eval, init_va)
            best_epoch = 0
            best_state = copy.deepcopy(model.state_dict())

            n_tr = len(sampled_tr)
            for ep in range(1, int(epochs) + 1):
                model.train()
                perm = rng.permutation(n_tr)
                for b_lo in range(0, n_tr, int(batch_size)):
                    b_sel = perm[b_lo : min(n_tr, b_lo + int(batch_size))]
                    xb = torch.from_numpy(x_tr[b_sel]).to(torch_device)
                    yb = torch.from_numpy(y_tr[b_sel]).to(torch_device)
                    wb = torch.from_numpy(sw_tr[b_sel]).to(torch_device)
                    optimizer.zero_grad(set_to_none=True)
                    loss = (criterion(model(xb), yb) * wb).mean()
                    loss.backward()
                    nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    optimizer.step()
                scheduler.step()

                va_probs = _predict_stream(model, fit_tab, fit_emb, va_eval_idx, mean, std, torch_device)
                score = _eval_fold_score(y_va_eval, va_probs)
                if score > best_score:
                    best_score = score
                    best_epoch = ep
                    best_state = copy.deepcopy(model.state_dict())

            if best_epoch == 0:
                warnings.warn(
                    f"M6-A seed={seed} fold={fold_idx} recorded best_epoch=0 (no val improvement over init)",
                    RuntimeWarning,
                    stacklevel=2,
                )
            seed_best_epochs.append(int(best_epoch))
            min_best_epoch = min(min_best_epoch, int(best_epoch))

            model.load_state_dict(best_state)
            oof_seed[va_idx] = _predict_stream(model, fit_tab, fit_emb, va_idx, mean, std, torch_device)
            dev_seed += _predict_stream(model, dev_tab, dev_emb, dev_all_idx, mean, std, torch_device) / len(folds)
            val_seed += _predict_stream(model, val_tab, val_emb, val_all_idx, mean, std, torch_device) / len(folds)

        best_epochs[str(seed)] = seed_best_epochs
        oof_prob += oof_seed / len(seeds)
        dev_prob += dev_seed / len(seeds)
        val_prob += val_seed / len(seeds)

    oof_prob = np.clip(oof_prob, 0.0, 1.0)
    dev_prob = np.clip(dev_prob, 0.0, 1.0)
    val_prob = np.clip(val_prob, 0.0, 1.0)

    oof_path = out_dir / f"{file_prefix}_oof_fit.parquet"
    dev_path = out_dir / f"{file_prefix}_pred_dev.parquet"
    val_path = out_dir / f"{file_prefix}_pred_val.parquet"
    metrics_path = out_dir / f"{file_prefix}_metrics.json"

    fit_df[list(KEY_COLS)].assign(**{prob_col_name: oof_prob}).to_parquet(oof_path, index=False)
    dev_df[list(KEY_COLS)].assign(**{prob_col_name: dev_prob, "prob": dev_prob}).to_parquet(dev_path, index=False)
    val_df[list(KEY_COLS)].assign(**{prob_col_name: val_prob, "prob": val_prob}).to_parquet(val_path, index=False)

    non_ambig = ~is_ambig
    oof_ap = (
        float(average_precision_score(y_pos[non_ambig], oof_prob[non_ambig]))
        if 0 < int(y_pos[non_ambig].sum()) < int(non_ambig.sum())
        else None
    )
    metrics_payload: dict[str, Any] = {
        "best_epochs": best_epochs,
        "all_best_epoch_gt_zero": bool(min_best_epoch > 0),
        "min_best_epoch": int(min_best_epoch),
        "oof_ap": oof_ap,
        "seeds": [int(s) for s in seeds],
        "n_folds": int(n_folds),
        "neg_ratio": int(neg_ratio),
        "regime": regime,
        "tabular_dim": len(tab_cols),
        "in_dim": int(in_dim),
        "hidden": [int(h) for h in hidden],
        "n_fit_rows": int(len(fit_df)),
        "n_fit_pos": int(y_pos.sum()),
        "n_fit_hardneg": int(is_hardneg.sum()),
        "n_fit_ambiguous_excluded": int(is_ambig.sum()),
    }
    metrics_path.write_text(json.dumps(metrics_payload, indent=2) + "\n", encoding="utf-8")

    return {
        "oof_fit": oof_path,
        "pred_dev": dev_path,
        "pred_val": val_path,
        "metrics_json": metrics_path,
    }
