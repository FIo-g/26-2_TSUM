"""Adapter calling `sehyun_1130/metrics.py` without modifying read-only PBL assets (Track 4)."""
from __future__ import annotations

import importlib.util
from pathlib import Path
import sys
from types import ModuleType
from typing import Any

import pandas as pd

from tsum.models.m5_lgbm import _normalize_series
from tsum.schema import PRED_COLS, validate_dataframe


def load_sehyun_metrics_module(sehyun_dir: Path) -> tuple[ModuleType, ModuleType]:
    """Load `common` and `metrics` directly from `sehyun_dir` with isolated sys.modules restoration."""
    sehyun_path = Path(sehyun_dir).resolve()
    common_file = sehyun_path / "common.py"
    metrics_file = sehyun_path / "metrics.py"
    if not common_file.is_file() or not metrics_file.is_file():
        raise FileNotFoundError(f"Missing sehyun_1130 common.py or metrics.py under {sehyun_path}")

    prev_common = sys.modules.get("common")
    prev_metrics = sys.modules.get("metrics")
    try:
        common_spec = importlib.util.spec_from_file_location("common", common_file)
        metrics_spec = importlib.util.spec_from_file_location("metrics", metrics_file)
        assert common_spec is not None and common_spec.loader is not None
        assert metrics_spec is not None and metrics_spec.loader is not None
        common_mod = importlib.util.module_from_spec(common_spec)
        metrics_mod = importlib.util.module_from_spec(metrics_spec)
        sys.modules["common"] = common_mod
        common_spec.loader.exec_module(common_mod)
        sys.modules["metrics"] = metrics_mod
        metrics_spec.loader.exec_module(metrics_mod)
        return common_mod, metrics_mod
    finally:
        if prev_common is None:
            sys.modules.pop("common", None)
        else:
            sys.modules["common"] = prev_common
        if prev_metrics is None:
            sys.modules.pop("metrics", None)
        else:
            sys.modules["metrics"] = prev_metrics


def score_alarm_table(
    labels_csv: Path,
    alarm_df: pd.DataFrame,
    exclude_csvs: list[Path],
    hardneg_csv: Path | None,
    sehyun_dir: Path,
) -> dict[str, Any]:
    """Score an in-memory alarm DataFrame using `sehyun_1130/metrics.py::evaluate()`."""
    validate_dataframe(alarm_df, PRED_COLS, "alarm_df")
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

    seq_col = _normalize_series(alarm_df["seq_id"]).tolist()
    trk_col = _normalize_series(alarm_df["track_id"]).tolist()
    ts_col = pd.to_numeric(alarm_df["timestep"], errors="raise").astype(int).tolist()
    alarm_col = pd.to_numeric(alarm_df["alarm"], errors="raise").astype(int).tolist()
    # Real sehyun_1130/common.py indexes rows[0], so pred_rows must be a concrete list of dicts.
    pred_rows = [
        {"seq_id": s, "track_id": t, "timestep": ts, "alarm": al}
        for s, t, ts, al in zip(seq_col, trk_col, ts_col, alarm_col)
    ]

    summary, _ = metrics_mod.evaluate(
        label_rows,
        pred_rows,
        exclude_rows or None,
        hardneg_rows,
    )
    return summary
