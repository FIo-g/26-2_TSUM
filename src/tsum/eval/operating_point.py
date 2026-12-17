"""Monotonic Platt calibration, dev threshold locking, scenario bootstrap CI, 5-subset scoring, and tables/figures (Track 4)."""
from __future__ import annotations

import json
from pathlib import Path
import tempfile
from typing import Any
import unicodedata

import matplotlib

matplotlib.use("Agg")
from matplotlib import font_manager  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.optimize import minimize  # noqa: E402
from scipy.special import expit  # noqa: E402
from sklearn.metrics import average_precision_score, roc_auc_score  # noqa: E402

from tsum.eval.metrics_adapter import score_alarm_table  # noqa: E402
from tsum.eval.pr_curve import (  # noqa: E402
    _load_sehyun_ground_truth,
    _pack_non_excluded_rows,
    compute_episode_pr_curve,
)
from tsum.models.m5_lgbm import _normalize_series  # noqa: E402
from tsum.schema import (  # noqa: E402
    AV2_ATTRIBUTION,
    CURVE_DEG,
    CURVE_STEPS,
    PRED_COLS,
    validate_dataframe,
    validate_dev_selection_lock,
)

SUBSET_ORDER: tuple[str, ...] = ("main", "straight", "curve", "le20m", "tcross_25_43")
NO_PREC_COLS: tuple[str, ...] = (
    "event_n_alarm_episodes",
    "event_n_true_alarm_episodes",
    "event_n_false_alarm_episodes",
    "event_precision",
    "event_f1",
    "frame_TP",
    "frame_FP",
    "frame_FN",
    "frame_TN",
    "frame_precision",
    "frame_f1",
    "hard_neg_fp",
    "hard_neg_crossing_fp",
    "hard_neg_encroachment_fp",
    "event_precision_ci_lo",
    "event_precision_ci_hi",
    "false_alarms_ci_lo",
    "false_alarms_ci_hi",
    "pr_auc_env",
    "frame_pr_auc",
    "frame_roc_auc",
    "recall_at_fp_1000",
    "recall_at_fp_1500",
    "recall_at_fp_2960",
)


def fit_platt_calibrator(raw_probs: np.ndarray, y_true: np.ndarray) -> dict[str, float]:
    """Fit strictly monotonic Platt scaling (`a >= 1e-3`) minimizing binary NLL on logit-clipped probs."""
    p = np.asarray(raw_probs, dtype=np.float64)
    y = np.asarray(y_true, dtype=np.float64)
    valid = np.isfinite(p) & np.isfinite(y)
    if not valid.any():
        raise ValueError("fit_platt_calibrator requires at least one finite observation")
    p_c = np.clip(p[valid], 1e-6, 1.0 - 1e-6)
    y_v = y[valid]
    logits = np.log(p_c / (1.0 - p_c))

    def _loss_and_grad(params: np.ndarray) -> tuple[float, np.ndarray]:
        a, b = float(params[0]), float(params[1])
        z = a * logits + b
        loss = float(np.mean(np.logaddexp(0.0, z) - y_v * z))
        diff = expit(z) - y_v
        grad = np.array([float(np.mean(diff * logits)), float(np.mean(diff))], dtype=np.float64)
        return loss, grad

    res = minimize(
        _loss_and_grad,
        x0=np.array([1.0, 0.0], dtype=np.float64),
        jac=True,
        method="L-BFGS-B",
        bounds=[(1e-3, 50.0), (-30.0, 30.0)],
    )
    return {"a": float(max(res.x[0], 1e-3)), "b": float(res.x[1])}


def apply_platt(probs: np.ndarray | float, cal: dict[str, float]) -> np.ndarray | float:
    """Apply strictly monotonic Platt transform `sigmoid(a * logit(clip(p)) + b)`."""
    a = float(cal["a"])
    b = float(cal["b"])
    if not (np.isfinite(a) and np.isfinite(b) and a > 0.0):
        raise ValueError(f"Invalid Platt calibrator parameters: {cal!r}")
    is_scalar = np.ndim(probs) == 0
    p_c = np.clip(np.asarray(probs, dtype=np.float64), 1e-6, 1.0 - 1e-6)
    out = expit(a * np.log(p_c / (1.0 - p_c)) + b)
    return float(out) if is_scalar else out


def _frame_labels_for_non_excluded(
    pair_k: np.ndarray,
    ts_k: np.ndarray,
    seq_to_code: dict[str, int],
    trk_to_code: dict[str, int],
    events: dict[tuple[str, str], list[tuple[int, int]]],
) -> np.ndarray:
    y = np.zeros(pair_k.size, dtype=np.int8)
    ev_by_pid = {
        (seq_to_code[k[0]] << 32) | trk_to_code[k[1]]: evs
        for k, evs in events.items()
        if k[0] in seq_to_code and k[1] in trk_to_code
    }
    if not ev_by_pid or pair_k.size == 0:
        return y
    ev_pids = np.array(sorted(ev_by_pid), dtype=np.uint64)
    cand_idx = np.flatnonzero(np.isin(pair_k, ev_pids))
    for i in cand_idx.tolist():
        t = int(ts_k[i])
        if any(ts0 <= t <= tc for ts0, tc in ev_by_pid[int(pair_k[i])]):
            y[i] = 1
    return y


def scenario_bootstrap_ci(
    labels_csv: Path,
    alarm_df: pd.DataFrame,
    exclude_csvs: list[Path],
    hardneg_csv: Path | None,
    sehyun_dir: Path,
    *,
    n_boot: int = 1000,
    seed: int = 42,
) -> dict[str, tuple[float, float]]:
    """Compute scenario-level (`seq_id`) 95% percentile bootstrap CIs for recall, precision, and false alarms."""
    validate_dataframe(alarm_df, PRED_COLS, "alarm_df")
    events, excluded, _ = _load_sehyun_ground_truth(labels_csv, exclude_csvs, hardneg_csv, sehyun_dir)
    pair_k, ts_k, alarm_k, _, seq_to_code, trk_to_code = _pack_non_excluded_rows(alarm_df, "alarm", excluded)

    all_seqs = sorted(set(seq_to_code) | {k[0] for k in events})
    if not all_seqs:
        nan_ci = (float("nan"), float("nan"))
        return {"event_recall": nan_ci, "event_precision": nan_ci, "false_alarms": nan_ci}
    seq_idx_map = {s: i for i, s in enumerate(all_seqs)}
    code_to_boot_idx = {code: seq_idx_map[s] for s, code in seq_to_code.items()}

    n_seq = len(all_seqs)
    ev_cnt = np.zeros(n_seq, dtype=np.float64)
    det_cnt = np.zeros(n_seq, dtype=np.float64)
    ep_cnt = np.zeros(n_seq, dtype=np.float64)
    ep_true_cnt = np.zeros(n_seq, dtype=np.float64)

    for (seq_id, _), evs in events.items():
        ev_cnt[seq_idx_map[seq_id]] += len(evs)

    ev_by_pid = {
        (seq_to_code[k[0]] << 32) | trk_to_code[k[1]]: evs
        for k, evs in events.items()
        if k[0] in seq_to_code and k[1] in trk_to_code
    }

    on_mask = alarm_k > 0.5
    pids, tss = pair_k[on_mask], ts_k[on_mask]
    if pids.size > 0:
        order = np.lexsort((tss, pids))
        pids, tss = pids[order], tss[order]
        is_new = np.empty(pids.size, dtype=bool)
        is_new[0] = True
        is_new[1:] = (pids[1:] != pids[:-1]) | (tss[1:] != tss[:-1] + 1)
        ep_starts = np.flatnonzero(is_new)
        ep_ends = np.empty_like(ep_starts)
        ep_ends[:-1] = ep_starts[1:] - 1
        ep_ends[-1] = pids.size - 1

        ep_pids = pids[ep_starts]
        ep_seq_codes = (ep_pids >> 32).astype(np.int64)
        ep_boot_idx = np.fromiter((code_to_boot_idx[int(c)] for c in ep_seq_codes), dtype=np.int64, count=ep_pids.size)
        ep_cnt += np.bincount(ep_boot_idx, minlength=n_seq)

        if ev_by_pid:
            ev_pid_arr = np.array(sorted(ev_by_pid), dtype=np.uint64)
            ev_ep_idx = np.flatnonzero(np.isin(ep_pids, ev_pid_arr))
            for idx in ev_ep_idx.tolist():
                pid_val = int(ep_pids[idx])
                s, e = int(tss[ep_starts[idx]]), int(tss[ep_ends[idx]])
                if any(s <= tc and e >= ts0 for ts0, tc in ev_by_pid[pid_val]):
                    ep_true_cnt[ep_boot_idx[idx]] += 1.0

            is_ev_row = np.isin(pids, ev_pid_arr)
            if is_ev_row.any():
                ev_p, ev_t = pids[is_ev_row], tss[is_ev_row]
                bounds = np.flatnonzero(ev_p[1:] != ev_p[:-1]) + 1
                starts = np.concatenate(([0], bounds))
                ends = np.concatenate((bounds, [len(ev_p)]))
                for st, en in zip(starts.tolist(), ends.tolist()):
                    pid_val = int(ev_p[st])
                    t_hit = ev_t[st:en]
                    b_idx = code_to_boot_idx[pid_val >> 32]
                    for ts0, tc in ev_by_pid[pid_val]:
                        if ((t_hit >= ts0) & (t_hit <= tc)).any():
                            det_cnt[b_idx] += 1.0

    rng = np.random.default_rng(int(seed))
    n_b = max(int(n_boot), 1)
    rec_s = np.empty(n_b, dtype=np.float64)
    prec_s = np.empty(n_b, dtype=np.float64)
    fp_s = np.empty(n_b, dtype=np.float64)
    for b in range(n_b):
        w = np.bincount(rng.integers(0, n_seq, size=n_seq), minlength=n_seq).astype(np.float64)
        b_ev = float(w @ ev_cnt)
        b_det = float(w @ det_cnt)
        b_ep = float(w @ ep_cnt)
        b_true = float(w @ ep_true_cnt)
        rec_s[b] = (b_det / b_ev) if b_ev > 0.0 else np.nan
        prec_s[b] = (b_true / b_ep) if b_ep > 0.0 else np.nan
        fp_s[b] = b_ep - b_true

    def _ci(arr: np.ndarray) -> tuple[float, float]:
        fin = arr[np.isfinite(arr)]
        if fin.size == 0:
            return (float("nan"), float("nan"))
        lo, hi = np.percentile(fin, [2.5, 97.5])
        return (float(lo), float(hi))

    return {
        "event_recall": _ci(rec_s),
        "event_precision": _ci(prec_s),
        "false_alarms": _ci(fp_s),
    }


def _pick_operating_points(curve_df: pd.DataFrame, target_recall: float) -> tuple[dict[str, Any], dict[str, Any]]:
    fin_rec = curve_df[np.isfinite(curve_df["event_recall"])]
    if fin_rec.empty:
        row0 = curve_df.iloc[0].to_dict()
        return row0, row0

    hr_cand = fin_rec[fin_rec["event_recall"] >= float(target_recall) - 1e-12]
    if hr_cand.empty:
        max_r = float(fin_rec["event_recall"].max())
        hr_cand = fin_rec[fin_rec["event_recall"] >= max_r - 1e-12]
    hr_row = (
        hr_cand.sort_values(
            ["false_alarms", "lead_median", "threshold"],
            ascending=[True, False, False],
            na_position="last",
        )
        .iloc[0]
        .to_dict()
    )

    bal_cand = curve_df[np.isfinite(curve_df["event_f1"])]
    if bal_cand.empty:
        bal_row = curve_df.iloc[0].to_dict()
    else:
        bal_row = (
            bal_cand.sort_values(
                ["event_f1", "false_alarms", "event_recall", "threshold"],
                ascending=[False, True, False, False],
                na_position="last",
            )
            .iloc[0]
            .to_dict()
        )
    return hr_row, bal_row


def select_m6_and_lock_thresholds(
    dev_probs: dict[str, pd.DataFrame],
    dev_m3_recall: float,
    labels_csv: Path,
    exclude_csvs: list[Path],
    hardneg_csv: Path | None,
    sehyun_dir: Path,
    out_json: Path,
) -> dict[str, Any]:
    """Select M6-A vs M6-B on `train-dev`, lock Op-HighRecall/Op-Balanced, fit Platt, and save lock JSON."""
    if "m6a" not in dev_probs or "m6b" not in dev_probs:
        raise ValueError("dev_probs must include both 'm6a' and 'm6b' for model selection")

    target_high_recall = max(0.80, float(dev_m3_recall))
    events, excluded, _ = _load_sehyun_ground_truth(labels_csv, exclude_csvs, hardneg_csv, sehyun_dir)

    pr_auc_env: dict[str, float] = {}
    thresholds: dict[str, dict[str, float]] = {}
    platt_calibrators: dict[str, dict[str, float]] = {}
    hr_false_alarms: dict[str, int] = {}

    for key, prob_df in dev_probs.items():
        curve_df, auc_env, _ = compute_episode_pr_curve(
            labels_csv, prob_df, exclude_csvs, hardneg_csv, sehyun_dir
        )
        hr_row, bal_row = _pick_operating_points(curve_df, target_high_recall)
        pr_auc_env[key] = float(auc_env)
        thresholds[key] = {
            "op_high_recall": float(hr_row["threshold"]),
            "op_balanced": float(bal_row["threshold"]),
        }
        hr_false_alarms[key] = int(hr_row["false_alarms"])

        pair_k, ts_k, prob_k, _, seq_to_code, trk_to_code = _pack_non_excluded_rows(prob_df, "prob", excluded)
        y_true = _frame_labels_for_non_excluded(pair_k, ts_k, seq_to_code, trk_to_code, events)
        platt_calibrators[key] = fit_platt_calibrator(prob_k, y_true)

    auc_a, auc_b = pr_auc_env["m6a"], pr_auc_env["m6b"]
    if abs(auc_b - auc_a) > 1e-3:
        selected_m6 = "m6b" if auc_b > auc_a else "m6a"
    elif hr_false_alarms["m6b"] != hr_false_alarms["m6a"]:
        selected_m6 = "m6b" if hr_false_alarms["m6b"] < hr_false_alarms["m6a"] else "m6a"
    else:
        selected_m6 = "m6b"

    lock: dict[str, Any] = {
        "selected_m6": selected_m6,
        "target_high_recall": float(target_high_recall),
        "dev_m3_recall": float(dev_m3_recall),
        "pr_auc_env": pr_auc_env,
        "thresholds": thresholds,
        "platt_calibrators": platt_calibrators,
    }
    validate_dev_selection_lock(lock)
    out_path = Path(out_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(lock, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return lock


def _nfc_file(parent: Path | None, name: str) -> Path | None:
    if parent is None:
        return None
    for norm in ("NFC", "NFD"):
        cand = Path(parent) / unicodedata.normalize(norm, name)
        if cand.is_file():
            return cand
    return None


def _compute_frame_aucs(
    prob_df: pd.DataFrame,
    labels_csv: Path,
    exclude_csvs: list[Path],
    sehyun_dir: Path,
) -> tuple[float | None, float | None]:
    events, excluded, _ = _load_sehyun_ground_truth(labels_csv, exclude_csvs, None, sehyun_dir)
    pair_k, ts_k, prob_k, _, seq_to_code, trk_to_code = _pack_non_excluded_rows(prob_df, "prob", excluded)
    fin = np.isfinite(prob_k)
    if not fin.any():
        return None, None
    y_true = _frame_labels_for_non_excluded(pair_k[fin], ts_k[fin], seq_to_code, trk_to_code, events)
    if np.unique(y_true).size < 2:
        return None, None
    return (
        float(average_precision_score(y_true, prob_k[fin])),
        float(roc_auc_score(y_true, prob_k[fin])),
    )


def evaluate_model_subsets(
    model_name: str,
    alarm_df: pd.DataFrame,
    prob_df: pd.DataFrame | None,
    shard_path: Path,
    labels_csv: Path,
    exclude_dir: Path | None,
    hardneg_csv: Path | None,
    sehyun_dir: Path,
    *,
    with_ci: bool = False,
    n_boot: int = 1000,
    seed: int = 42,
) -> list[dict[str, Any]]:
    """Evaluate a model across `(main, straight, curve, le20m, tcross_25_43)` with `NO_PREC` nulling."""
    validate_dataframe(alarm_df, PRED_COLS, "alarm_df")
    if prob_df is not None:
        validate_dataframe(prob_df, ("seq_id", "track_id", "timestep", "prob"), "prob_df")

    shard_dir = Path(shard_path)
    seq_df = pd.read_parquet(shard_dir / "seq_ids.parquet")
    seq_ids_norm = _normalize_series(seq_df["seq_id"]).to_numpy()
    ego_pose = np.load(shard_dir / "ego_pose.npy", mmap_mode="r")
    heading = np.unwrap(np.asarray(ego_pose[:, :, 2], dtype=np.float64), axis=1)
    if heading.shape[1] <= CURVE_STEPS:
        turn_deg = np.degrees(np.abs(heading[:, -1] - heading[:, 0]))
    else:
        turn_deg = np.degrees(np.abs(heading[:, CURVE_STEPS:] - heading[:, :-CURVE_STEPS]).max(axis=1))
    curve_seqs = set(seq_ids_norm[turn_deg >= CURVE_DEG].tolist())

    labels_df = pd.read_csv(labels_csv, dtype={"seq_id": str, "track_id": str})
    labels_norm = labels_df.assign(
        seq_id=_normalize_series(labels_df["seq_id"]),
        track_id=_normalize_series(labels_df["track_id"]),
        t_cross_idx=pd.to_numeric(labels_df["t_cross_idx"], errors="coerce"),
    )
    alarm_pairs = pd.DataFrame({
        "seq_id": _normalize_series(alarm_df["seq_id"]),
        "track_id": _normalize_series(alarm_df["track_id"]),
    })
    vehicles = pd.concat([alarm_pairs, labels_norm[["seq_id", "track_id"]]], ignore_index=True).drop_duplicates()
    is_curve = vehicles["seq_id"].isin(curve_seqs)

    early_csv = _nfc_file(exclude_dir, "t_cross_44미만.csv")
    over20_csv = _nfc_file(exclude_dir, "20m초과.csv")
    frag_csv = _nfc_file(exclude_dir, "track_fragment_라벨분.csv")

    results: list[dict[str, Any]] = []
    with tempfile.TemporaryDirectory() as tmp_dir_str:
        tmp_dir = Path(tmp_dir_str)
        late_csv = tmp_dir / "t_cross_44이상.csv"
        on_curve_csv = tmp_dir / "curve_vehicles.csv"
        on_straight_csv = tmp_dir / "straight_vehicles.csv"

        labels_norm.loc[labels_norm["t_cross_idx"] >= 44, ["seq_id", "track_id"]].drop_duplicates().assign(
            reason="t_cross_44이상"
        ).to_csv(late_csv, index=False)
        vehicles.loc[is_curve, ["seq_id", "track_id"]].assign(reason="곡선장면").to_csv(on_curve_csv, index=False)
        vehicles.loc[~is_curve, ["seq_id", "track_id"]].assign(reason="직선장면").to_csv(on_straight_csv, index=False)

        subset_excludes: dict[str, list[Path]] = {
            "main": [p for p in (early_csv, frag_csv) if p is not None],
            "straight": [p for p in (early_csv, frag_csv, on_curve_csv) if p is not None],
            "curve": [p for p in (early_csv, frag_csv, on_straight_csv) if p is not None],
            "le20m": [p for p in (early_csv, frag_csv, over20_csv) if p is not None],
            "tcross_25_43": [p for p in (late_csv, frag_csv) if p is not None],
        }

        for subset in SUBSET_ORDER:
            excl_list = subset_excludes[subset]
            m = score_alarm_table(labels_csv, alarm_df, excl_list, hardneg_csv, sehyun_dir)
            ev, fr, lt = m["event"], m["frame"], m["lead_time_s"]
            hn = m["hard_negatives"]
            by_reason = hn["by_reason"] if hn else {}

            ev_r, ev_p = ev["recall"], ev["precision"]
            ev_f1 = (
                (2.0 * ev_r * ev_p / (ev_r + ev_p) if (ev_r + ev_p) > 0.0 else 0.0)
                if (ev_r is not None and ev_p is not None)
                else None
            )

            row: dict[str, Any] = {
                "model": model_name,
                "subset": subset,
                **{f"event_{k}": v for k, v in ev.items()},
                "event_f1": ev_f1,
                **{f"frame_{k}": v for k, v in fr.items()},
                **{f"lead_{k}": v for k, v in lt.items()},
                "hard_neg_fp": hn["n_false_alarm_episodes_on_hard_negatives"] if hn else None,
                "hard_neg_crossing_fp": by_reason.get("crossing", 0) if hn else None,
                "hard_neg_encroachment_fp": by_reason.get("lane_encroachment", 0) if hn else None,
            }

            if prob_df is not None and subset not in ("le20m", "tcross_25_43"):
                _, auc_env, r_at_fp = compute_episode_pr_curve(
                    labels_csv, prob_df, excl_list, hardneg_csv, sehyun_dir
                )
                fr_pr_auc, fr_roc_auc = _compute_frame_aucs(prob_df, labels_csv, excl_list, sehyun_dir)
                row["pr_auc_env"] = auc_env
                row["frame_pr_auc"] = fr_pr_auc
                row["frame_roc_auc"] = fr_roc_auc
                for budget, val in r_at_fp.items():
                    row[f"recall_at_fp_{budget}"] = val
            else:
                row["pr_auc_env"] = None
                row["frame_pr_auc"] = None
                row["frame_roc_auc"] = None
                for budget in (1000, 1500, 2960):
                    row[f"recall_at_fp_{budget}"] = None

            if with_ci:
                ci = scenario_bootstrap_ci(
                    labels_csv, alarm_df, excl_list, hardneg_csv, sehyun_dir, n_boot=n_boot, seed=seed
                )
                row["event_recall_ci_lo"], row["event_recall_ci_hi"] = ci["event_recall"]
                row["event_precision_ci_lo"], row["event_precision_ci_hi"] = ci["event_precision"]
                row["false_alarms_ci_lo"], row["false_alarms_ci_hi"] = ci["false_alarms"]

            if subset in ("le20m", "tcross_25_43"):
                for col in NO_PREC_COLS:
                    if col in row:
                        row[col] = None

            results.append(row)

    return results


def _write_table_pair(df: pd.DataFrame, stem: Path, title: str) -> list[Path]:
    csv_path = stem.with_suffix(".csv")
    md_path = stem.with_suffix(".md")
    df.to_csv(csv_path, index=False)
    if df.empty:
        body = "_No rows available._"
    else:
        fmt_df = df.copy()
        for col in fmt_df.columns:
            if pd.api.types.is_float_dtype(fmt_df[col]):
                fmt_df[col] = fmt_df[col].map(lambda v: "-" if pd.isna(v) else f"{v:.4f}")
        headers = [str(c) for c in fmt_df.columns]
        lines = [
            "| " + " | ".join(headers) + " |",
            "| " + " | ".join(["---"] * len(headers)) + " |",
            *(
                "| " + " | ".join("-" if pd.isna(v) else str(v) for v in r) + " |"
                for r in fmt_df.itertuples(index=False, name=None)
            ),
        ]
        body = "\n".join(lines)
    md_path.write_text(f"# {title}\n\n{body}\n\n> {AV2_ATTRIBUTION}\n", encoding="utf-8")
    return [csv_path, md_path]


_KOREAN_FONTS = (
    "AppleGothic",
    "Apple SD Gothic Neo",
    "NanumGothic",
    "Malgun Gothic",
    "Noto Sans CJK KR",
    "Noto Sans KR",
)


def _use_korean_font() -> None:
    available = {f.name for f in font_manager.fontManager.ttflist}
    for name in _KOREAN_FONTS:
        if name in available:
            plt.rcParams["font.family"] = name
            break
    plt.rcParams["axes.unicode_minus"] = False


def generate_final_tables_and_figures(
    eval_summary_csv: Path,
    curves_dict: dict[str, pd.DataFrame],
    tables_dir: Path,
    figures_dir: Path,
) -> list[Path]:
    """Generate final CSV/MD evaluation tables and PR/FP comparison figures with AV2 attribution."""
    _use_korean_font()
    summary = pd.read_csv(eval_summary_csv)
    tables_dir = Path(tables_dir)
    figures_dir = Path(figures_dir)
    tables_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    written: list[Path] = []
    main_df = summary[summary["subset"] == "main"].copy() if "subset" in summary.columns else summary.copy()
    cmp_df = main_df.copy()
    if "subset" in summary.columns and {"model", "event_recall"}.issubset(summary.columns) and not cmp_df.empty:
        for extra_sub, col_name in (("le20m", "le20m_recall"), ("tcross_25_43", "tcross_25_43_recall")):
            sub_rows = summary[summary["subset"] == extra_sub][["model", "event_recall"]].drop_duplicates("model")
            if not sub_rows.empty:
                cmp_df = cmp_df.merge(sub_rows.rename(columns={"event_recall": col_name}), on="model", how="left")

    sc_df = (
        summary[summary["subset"].isin(["straight", "curve"])].copy()
        if "subset" in summary.columns
        else pd.DataFrame()
    )

    written.extend(_write_table_pair(cmp_df, tables_dir / "model_comparison", "Model Comparison (Main Subset)"))
    written.extend(_write_table_pair(main_df, tables_dir / "model_ablation", "Model Ablation Summary (Main Subset)"))
    written.extend(_write_table_pair(sc_df, tables_dir / "model_straight_curve", "Straight vs Curve Breakdown"))

    pr_path = figures_dir / "pr_curves.png"
    fig, ax = plt.subplots(figsize=(10.4, 5.8))
    for name, cdf in curves_dict.items():
        if cdf.empty:
            continue
        sub = cdf[np.isfinite(cdf["event_recall"]) & np.isfinite(cdf["false_alarms"])].sort_values("false_alarms")
        if not sub.empty:
            ax.plot(sub["false_alarms"], sub["event_recall"], lw=2.0, label=name)
    max_op_fp = 0.0
    if not main_df.empty and {"model", "event_n_false_alarm_episodes", "event_recall"}.issubset(main_df.columns):
        pts = main_df[main_df["model"].isin([m for m in main_df["model"] if m not in curves_dict])]
        for row in pts.itertuples(index=False):
            if pd.notna(row.event_n_false_alarm_episodes) and pd.notna(row.event_recall):
                fp_val = float(row.event_n_false_alarm_episodes)
                max_op_fp = max(max_op_fp, fp_val)
                ax.scatter(
                    [fp_val],
                    [float(row.event_recall)],
                    s=50,
                    zorder=5,
                    label=str(row.model),
                )
    ax.set_xlabel("False Alarm Episodes")
    ax.set_ylabel("Event Recall")
    if max_op_fp > 0:
        ax.set_xlim(-200.0, max(3500.0, max_op_fp * 1.06))
    ax.set_ylim(0.0, 1.05)
    ax.set_title("Episode-Level Recall vs False Alarm Episodes")
    ax.grid(alpha=0.3)
    if ax.get_legend_handles_labels()[0]:
        ax.legend(fontsize=7.2, loc="upper left", bbox_to_anchor=(1.01, 1.0), borderaxespad=0.0)
    fig.text(0.01, 0.01, AV2_ATTRIBUTION, fontsize=8, color="#5c677d")
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(pr_path, dpi=150)
    plt.close(fig)
    written.append(pr_path)

    fp_path = figures_dir / "fp_comparison.png"
    n_bars = len(main_df.dropna(subset=["event_n_false_alarm_episodes"])) if (not main_df.empty and "event_n_false_alarm_episodes" in main_df.columns) else 1
    fig, ax = plt.subplots(figsize=(max(9.0, 0.54 * n_bars), 5.6))
    if not main_df.empty and {"model", "event_n_false_alarm_episodes"}.issubset(main_df.columns):
        plot_df = main_df.dropna(subset=["event_n_false_alarm_episodes"])
        x_pos = np.arange(len(plot_df))
        vals = plot_df["event_n_false_alarm_episodes"].to_numpy(dtype=np.float64)
        bars = ax.bar(x_pos, vals, color="#2b5c8f")
        ax.set_xticks(x_pos)
        ax.set_xticklabels(plot_df["model"].astype(str).tolist(), rotation=35, ha="right", fontsize=8)
        for bar, v in zip(bars, vals):
            ax.text(bar.get_x() + bar.get_width() / 2.0, v, f"{int(round(v))}", ha="center", va="bottom", fontsize=7.5)
    ax.set_ylabel("False Alarm Episodes (Main)")
    ax.set_title("False Alarm Comparison Across Models")
    ax.grid(axis="y", alpha=0.3)
    fig.text(0.01, 0.01, AV2_ATTRIBUTION, fontsize=8, color="#5c677d")
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(fp_path, dpi=150)
    plt.close(fig)
    written.append(fp_path)

    return written
