"""Vectorized episode-level PR sweep matching `sehyun_1130/metrics.py` exactly (Track 4)."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from tsum.eval.metrics_adapter import load_sehyun_metrics_module
from tsum.models.m5_lgbm import _normalize_series
from tsum.schema import HZ, validate_dataframe

RECALL_FP_BUDGETS: tuple[int, ...] = (1000, 1500, 2960)


def build_threshold_grid(probs: np.ndarray, n_active: int = 80, n_anchors: int = 20) -> np.ndarray:
    """Build descending unique thresholds with dense upper-tail coverage for class-imbalanced scores."""
    p = np.asarray(probs, dtype=np.float64)
    p = p[np.isfinite(p)]
    parts: list[np.ndarray] = []
    active = p[p > 0.005]
    if active.size > 0 and n_active > 0:
        parts.append(np.quantile(active, np.linspace(0.0, 1.0, int(n_active))))
    upper = p[p > 0.5]
    if upper.size > 0 and n_active > 0:
        parts.append(np.quantile(upper, np.linspace(0.0, 1.0, max(10, int(n_active) // 2))))
    if n_anchors > 0:
        if n_anchors >= 4:
            n_lo = n_anchors // 2
            anchors = np.concatenate([
                np.geomspace(1e-3, 0.1, n_lo, endpoint=False),
                np.linspace(0.1, 0.99, n_anchors - n_lo),
                1.0 - np.geomspace(1e-4, 0.5, max(10, int(n_anchors))),
            ])
        else:
            anchors = np.linspace(1e-3, 0.99, int(n_anchors))
        parts.append(anchors)
    if not parts:
        return np.array([0.5], dtype=np.float64)
    grid = np.unique(np.concatenate(parts))
    return grid[::-1].copy()


def monotone_pr_auc(recalls: np.ndarray, precisions: np.ndarray) -> float:
    """Integrate monotone upper precision envelope over valid points via `np.trapezoid`."""
    r = np.asarray(recalls, dtype=np.float64)
    p = np.asarray(precisions, dtype=np.float64)
    valid = np.isfinite(r) & np.isfinite(p)
    if not valid.any():
        return 0.0
    r_v, p_v = r[valid], p[valid]
    order = np.lexsort((-p_v, r_v))
    r_s, p_s = r_v[order], p_v[order]
    p_env = np.maximum.accumulate(p_s[::-1])[::-1]
    if r_s[0] > 0.0:
        r_s = np.concatenate(([0.0], r_s))
        p_env = np.concatenate(([p_env[0]], p_env))
    return float(np.trapezoid(p_env, r_s))


def _load_sehyun_ground_truth(
    labels_csv: Path,
    exclude_csvs: list[Path],
    hardneg_csv: Path | None,
    sehyun_dir: Path,
) -> tuple[
    dict[tuple[str, str], list[tuple[int, int]]],
    set[tuple[str, str]],
    dict[tuple[str, str], list[tuple[int, int, str]]],
]:
    common_mod, metrics_mod = load_sehyun_metrics_module(Path(sehyun_dir))
    label_rows = common_mod.read_csv(str(labels_csv), metrics_mod.LABEL_COLS, "labels")
    exclude_rows: list[dict[str, Any]] = []
    for path in exclude_csvs:
        exclude_rows.extend(common_mod.read_csv(str(path), metrics_mod.EXCLUDE_COLS, f"exclude({path})"))
    hardneg_rows = (
        common_mod.read_csv(str(hardneg_csv), metrics_mod.HARDNEG_COLS, "hard_negatives")
        if hardneg_csv is not None
        else None
    )
    events_raw, ambiguous = metrics_mod.load_labels(label_rows)
    extra = metrics_mod.load_exclusions(exclude_rows) if exclude_rows else {}
    excluded = ambiguous | set(extra)
    hard = metrics_mod.load_hard_negatives(hardneg_rows) if hardneg_rows else {}
    events = {k: [(e["t_start"], e["t_cross"]) for e in evs] for k, evs in events_raw.items() if k not in excluded}
    return events, excluded, hard


def _pack_non_excluded_rows(
    df: pd.DataFrame,
    value_col: str,
    excluded: set[tuple[str, str]],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, dict[str, int], dict[str, int]]:
    """Factorize normalized IDs, drop excluded tracks, and verify key uniqueness."""
    seq_norm = _normalize_series(df["seq_id"])
    trk_norm = _normalize_series(df["track_id"])
    ts = pd.to_numeric(df["timestep"], errors="raise").to_numpy(dtype=np.int64)
    if ((ts < 0) | (ts > 109)).any():
        raise ValueError(f"timestep out of valid [0, 109] range in {value_col} table")
    vals = pd.to_numeric(df[value_col], errors="raise").to_numpy(dtype=np.float64)

    seq_codes, seq_uniques = pd.factorize(seq_norm, sort=False)
    trk_codes, trk_uniques = pd.factorize(trk_norm, sort=False)
    pair_ids = (seq_codes.astype(np.uint64) << 32) | trk_codes.astype(np.uint64)

    seq_to_code = {s: i for i, s in enumerate(seq_uniques.tolist())}
    trk_to_code = {t: i for i, t in enumerate(trk_uniques.tolist())}

    if excluded:
        excl_ids = np.array(
            [
                (seq_to_code[s] << 32) | trk_to_code[t]
                for s, t in excluded
                if s in seq_to_code and t in trk_to_code
            ],
            dtype=np.uint64,
        )
        non_excl = ~np.isin(pair_ids, excl_ids) if excl_ids.size else np.ones(len(df), dtype=bool)
    else:
        non_excl = np.ones(len(df), dtype=bool)

    pair_k = pair_ids[non_excl]
    ts_k = ts[non_excl]
    if pair_k.size > 1:
        s_key = np.sort((pair_k << 7) | ts_k.astype(np.uint64))
        if (s_key[1:] == s_key[:-1]).any():
            raise ValueError("Duplicate (seq_id, track_id, timestep) rows detected")

    return pair_k, ts_k, vals[non_excl], seq_codes[non_excl], seq_to_code, trk_to_code


def compute_episode_pr_curve(
    labels_csv: Path,
    prob_df: pd.DataFrame,
    exclude_csvs: list[Path],
    hardneg_csv: Path | None,
    sehyun_dir: Path,
) -> tuple[pd.DataFrame, float, dict[int, float]]:
    """Sweep thresholds matching `sehyun_1130/metrics.py` episode rules and return `(curve_df, pr_auc_env, recall@fp)`."""
    validate_dataframe(prob_df, ("seq_id", "track_id", "timestep", "prob"), "prob_df")
    events, excluded, hard = _load_sehyun_ground_truth(labels_csv, exclude_csvs, hardneg_csv, sehyun_dir)
    n_events = sum(len(evs) for evs in events.values())

    pair_k, ts_k, prob_k, _, seq_to_code, trk_to_code = _pack_non_excluded_rows(prob_df, "prob", excluded)
    thresholds = build_threshold_grid(pd.to_numeric(prob_df["prob"], errors="coerce").to_numpy(dtype=np.float64))
    min_tau = float(thresholds[-1])

    active_mask = np.isfinite(prob_k) & (prob_k >= min_tau)
    a_pair = pair_k[active_mask]
    a_ts = ts_k[active_mask]
    a_prob = prob_k[active_mask]
    if a_pair.size:
        order = np.lexsort((a_ts, a_pair))
        a_pair = a_pair[order]
        a_ts = a_ts[order]
        a_prob = a_prob[order]

    ev_by_pid: dict[int, list[tuple[int, int]]] = {
        (seq_to_code[k[0]] << 32) | trk_to_code[k[1]]: evs
        for k, evs in events.items()
        if k[0] in seq_to_code and k[1] in trk_to_code
    }
    hn_by_pid: dict[int, list[tuple[int, int, str]]] = {
        (seq_to_code[k[0]] << 32) | trk_to_code[k[1]]: hns
        for k, hns in hard.items()
        if k not in excluded and k[0] in seq_to_code and k[1] in trk_to_code
    }
    special_pids = np.array(sorted(set(ev_by_pid) | set(hn_by_pid)), dtype=np.uint64)
    ev_pid_arr = np.array(sorted(ev_by_pid), dtype=np.uint64)

    ev_rows_by_pid: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    if ev_pid_arr.size and a_pair.size:
        is_ev_row = np.isin(a_pair, ev_pid_arr)
        if is_ev_row.any():
            ep_p, ep_t, ep_pr = a_pair[is_ev_row], a_ts[is_ev_row], a_prob[is_ev_row]
            bounds = np.flatnonzero(ep_p[1:] != ep_p[:-1]) + 1
            starts = np.concatenate(([0], bounds))
            ends = np.concatenate((bounds, [len(ep_p)]))
            for st, en in zip(starts.tolist(), ends.tolist()):
                ev_rows_by_pid[int(ep_p[st])] = (ep_t[st:en], ep_pr[st:en])

    rows_out: list[dict[str, Any]] = []
    for tau in thresholds.tolist():
        sel = a_prob >= tau
        pids, tss = a_pair[sel], a_ts[sel]

        n_ep = n_ep_true = n_hard_fp = n_cross_fp = n_enc_fp = 0
        if pids.size > 0:
            is_new = np.empty(pids.size, dtype=bool)
            is_new[0] = True
            is_new[1:] = (pids[1:] != pids[:-1]) | (tss[1:] != tss[:-1] + 1)
            ep_starts = np.flatnonzero(is_new)
            ep_ends = np.empty_like(ep_starts)
            ep_ends[:-1] = ep_starts[1:] - 1
            ep_ends[-1] = pids.size - 1
            n_ep = int(ep_starts.size)

            if special_pids.size > 0:
                sp_idx = np.flatnonzero(np.isin(pids[ep_starts], special_pids))
                for pid_val, s, e in zip(
                    pids[ep_starts[sp_idx]].tolist(),
                    tss[ep_starts[sp_idx]].tolist(),
                    tss[ep_ends[sp_idx]].tolist(),
                ):
                    evs = ev_by_pid.get(pid_val)
                    if evs and any(s <= tc and e >= ts0 for ts0, tc in evs):
                        n_ep_true += 1
                    else:
                        hns = hn_by_pid.get(pid_val)
                        if hns:
                            hit = [why for hs, he, why in hns if s <= he and e >= hs]
                            if hit:
                                n_hard_fp += 1
                                top_reason = sorted(hit)[0]
                                if top_reason == "crossing":
                                    n_cross_fp += 1
                                elif top_reason == "lane_encroachment":
                                    n_enc_fp += 1

        n_detected = 0
        leads: list[float] = []
        for pid_val, evs in ev_by_pid.items():
            rec = ev_rows_by_pid.get(pid_val)
            if rec is None:
                continue
            t_arr, p_arr = rec
            t_hit = t_arr[p_arr >= tau]
            if t_hit.size == 0:
                continue
            for ts0, tc in evs:
                in_win = t_hit[(t_hit >= ts0) & (t_hit <= tc)]
                if in_win.size > 0:
                    n_detected += 1
                    leads.append(round((tc - int(in_win[0])) / HZ, 2))

        ev_recall = (n_detected / n_events) if n_events > 0 else np.nan
        ev_prec = (n_ep_true / n_ep) if n_ep > 0 else np.nan
        if np.isfinite(ev_recall) and np.isfinite(ev_prec):
            ev_f1 = (2.0 * ev_recall * ev_prec / (ev_recall + ev_prec)) if (ev_recall + ev_prec) > 0.0 else 0.0
        else:
            ev_f1 = np.nan

        rows_out.append({
            "threshold": float(tau),
            "event_recall": float(ev_recall),
            "event_precision": float(ev_prec),
            "event_f1": float(ev_f1),
            "false_alarms": int(n_ep - n_ep_true),
            "n_alarm_episodes": int(n_ep),
            "n_true_episodes": int(n_ep_true),
            "n_detected": int(n_detected),
            "n_events": int(n_events),
            "hard_neg_fp": int(n_hard_fp),
            "hard_neg_crossing_fp": int(n_cross_fp),
            "hard_neg_encroachment_fp": int(n_enc_fp),
            "lead_mean": float(np.mean(leads)) if leads else np.nan,
            "lead_median": float(np.median(leads)) if leads else np.nan,
        })

    curve_df = pd.DataFrame(rows_out)
    pr_auc = monotone_pr_auc(curve_df["event_recall"].to_numpy(), curve_df["event_precision"].to_numpy())
    r_at_fp = {
        budget: float(sub.max()) if not (
            sub := curve_df.loc[(curve_df["false_alarms"] <= budget) & np.isfinite(curve_df["event_recall"]), "event_recall"]
        ).empty else 0.0
        for budget in RECALL_FP_BUDGETS
    }
    return curve_df, pr_auc, r_at_fp
