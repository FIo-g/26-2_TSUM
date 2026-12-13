"""Sequential pipeline runner and safety guardrails for T-SUM desktop execution (Track 3)."""
from __future__ import annotations

import argparse
from collections.abc import Callable
from datetime import datetime, timezone
import gc
import hashlib
import importlib
import json
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
from typing import Any
import unicodedata

import yaml

try:
    import fcntl
except ImportError:  # pragma: no cover - POSIX lock unavailable on native Windows
    fcntl = None  # type: ignore[assignment]

REPO_ROOT = Path(__file__).resolve().parents[1]
STAGES: tuple[str, ...] = (
    "labels",
    "m4_past",
    "e2_m6a",
    "train_lgbm_dev",
    "val_freeze",
    "post_analysis",
)
GPU_STAGES: frozenset[str] = frozenset({"e2_m6a"})
GPU_IDLE_SCRIPT: Path = REPO_ROOT / "scripts" / "check_gpu_idle.sh"
_INT_WITH_ZERO_DECIMALS = re.compile(r"^([+-]?\d+)\.0+$")


def _ensure_src_on_path() -> None:
    src_str = str(REPO_ROOT / "src")
    if src_str not in sys.path:
        sys.path.insert(0, src_str)


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _realpath(path: str | Path) -> Path:
    return Path(os.path.realpath(os.path.expanduser(str(path))))


def _normalize_id(val: Any) -> str:
    s = "" if val is None else str(val).strip()
    m = _INT_WITH_ZERO_DECIMALS.match(s)
    return m.group(1) if m else s


def _nfc_path(parent: Path, name: str) -> Path:
    nfc = parent / unicodedata.normalize("NFC", name)
    if nfc.exists():
        return nfc
    nfd = parent / unicodedata.normalize("NFD", name)
    return nfd if nfd.exists() else nfc


def _atomic_write_json(path: Path, payload: Any) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    os.replace(tmp, path)
    return path


def _load_callable(module_name: str, attr_name: str) -> Any:
    _ensure_src_on_path()
    try:
        mod = importlib.import_module(module_name)
    except ImportError as exc:
        raise RuntimeError(f"Required module '{module_name}' is not available: {exc}") from exc
    fn = getattr(mod, attr_name, None)
    if fn is None:
        raise RuntimeError(f"Required symbol '{module_name}.{attr_name}' is not available")
    return fn


def _optional_callable(module_name: str, attr_name: str) -> Any | None:
    _ensure_src_on_path()
    try:
        mod = importlib.import_module(module_name)
    except ImportError:
        return None
    return getattr(mod, attr_name, None)


def _flatten_pbl_paths(pbl_cfg: dict[str, Any]) -> list[Path]:
    out: list[Path] = []
    for val in pbl_cfg.values():
        if isinstance(val, str):
            out.append(_realpath(val))
        elif isinstance(val, (list, tuple)):
            out.extend(_realpath(item) for item in val if isinstance(item, str))
    return out


def _assert_not_protected_tsum_root(tsum_root: str | Path, cfg: dict[str, Any]) -> Path:
    tsum_real = _realpath(tsum_root)
    ro_paths = [
        _realpath("~/26-2_PBL"),
        _realpath("~/pbl_data"),
        _realpath("~/venvs/bevtraj"),
        *_flatten_pbl_paths(cfg.get("pbl", {})),
    ]
    for ro in ro_paths:
        if tsum_real == ro or ro in tsum_real.parents:
            raise ValueError(f"Refusing protected read-only path for tsum_root: {tsum_real}")
    if tsum_real in (_realpath(REPO_ROOT), _realpath(Path.home())):
        raise ValueError(f"Refusing protected path for tsum_root: {tsum_real}")
    return tsum_real


def _resolve_paths(cfg: dict[str, Any], tsum_root: Path) -> dict[str, Any]:
    pbl = cfg["pbl"]
    pbl_data = _realpath(pbl["data_root"])
    sehyun_dir = _realpath(pbl["sehyun_dir"])
    cache_root = _realpath(pbl["cache_dir"]) if "cache_dir" in pbl else pbl_data / "cache" / "mf-a45ff522"
    av2_root = _realpath(pbl["av2_dir"]) if "av2_dir" in pbl else pbl_data / "av2" / "mf"
    val_alarm_dir = (
        _realpath(pbl["alarm_val_dir"])
        if "alarm_val_dir" in pbl
        else pbl_data / "runs" / "a1-e2-alarm-val" / "alarm" / "val"
    )
    resolved_pbl = dict(pbl)
    if "repo_dir" in pbl and isinstance(pbl["repo_dir"], str):
        resolved_pbl["repo_dir"] = str(_realpath(pbl["repo_dir"]))
    resolved_pbl["data_root"] = str(pbl_data)
    resolved_pbl["sehyun_dir"] = str(sehyun_dir)
    resolved_pbl["cache_dir"] = str(cache_root)
    resolved_pbl["av2_dir"] = str(av2_root)
    resolved_pbl["alarm_val_dir"] = str(val_alarm_dir)
    if "e2_ckpts" in pbl and isinstance(pbl["e2_ckpts"], (list, tuple)):
        resolved_pbl["e2_ckpts"] = [str(_realpath(p)) for p in pbl["e2_ckpts"]]

    resolved_cfg = dict(cfg)
    resolved_cfg["pbl"] = resolved_pbl
    resolved_cfg["tsum_data_root"] = str(tsum_root)
    return {
        "resolved_cfg": resolved_cfg,
        "pbl_data": pbl_data,
        "sehyun_dir": sehyun_dir,
        "cache_root": cache_root,
        "av2_root": av2_root,
        "val_alarm_dir": val_alarm_dir,
    }


def _validate_dev_selection_lock(lock_path: Path) -> tuple[dict[str, Any], str]:
    _ensure_src_on_path()
    from tsum.schema import validate_dev_selection_lock

    if not lock_path.is_file():
        raise FileNotFoundError(f"Missing required dev_selection_lock.json: {lock_path}")
    raw = lock_path.read_bytes()
    sha = hashlib.sha256(raw).hexdigest()
    data = json.loads(raw.decode("utf-8"))
    validate_dev_selection_lock(data)
    return data, sha


def _acquire_pipeline_lock(tsum_root: Path, stage: str) -> Any:
    runs_dir = tsum_root / "runs"
    runs_dir.mkdir(parents=True, exist_ok=True)
    lock_path = runs_dir / ".pipeline.lock"
    fh = lock_path.open("a+", encoding="utf-8")
    if fcntl is not None:
        try:
            fcntl.flock(fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            fh.close()
            raise RuntimeError(f"Another run_pipeline.py process already holds {lock_path}") from exc
    fh.seek(0)
    fh.truncate()
    fh.write(json.dumps({"pid": os.getpid(), "stage": stage, "timestamp_utc": _utc_now_iso()}) + "\n")
    fh.flush()
    return fh


def _release_pipeline_lock(fh: Any) -> None:
    if fh is None:
        return
    try:
        if fcntl is not None:
            fcntl.flock(fh.fileno(), fcntl.LOCK_UN)
    finally:
        fh.close()


def _check_gpu_idle() -> None:
    res = subprocess.run(["bash", str(GPU_IDLE_SCRIPT)], capture_output=True, text=True)
    if res.returncode != 0:
        detail = (res.stderr or res.stdout or f"exit code {res.returncode}").strip()
        raise RuntimeError(f"GPU idle check failed: {detail}")


def _git_info() -> tuple[str, bool | None]:
    try:
        rev = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=REPO_ROOT, capture_output=True, text=True, check=True
        )
        st = subprocess.run(
            ["git", "status", "--porcelain"], cwd=REPO_ROOT, capture_output=True, text=True, check=True
        )
        return rev.stdout.strip(), bool(st.stdout.strip())
    except (OSError, subprocess.CalledProcessError):
        return "unknown", None


def _split_label_tables(
    train_labels_dir: Path,
    fit_seqs_path: Path,
    dev_seqs_path: Path,
    out_dir: Path,
) -> dict[str, Path]:
    import pandas as pd

    fit_seqs = {_normalize_id(x) for x in fit_seqs_path.read_text(encoding="utf-8").splitlines() if x.strip()}
    dev_seqs = {_normalize_id(x) for x in dev_seqs_path.read_text(encoding="utf-8").splitlines() if x.strip()}
    if not fit_seqs.isdisjoint(dev_seqs):
        overlap = sorted(fit_seqs & dev_seqs)[:5]
        raise ValueError(f"fit_seqs and dev_seqs must be disjoint; overlap={overlap}")

    out_dir.mkdir(parents=True, exist_ok=True)
    outputs: dict[str, Path] = {}
    for src_name, prefix in (("labels_v0.3.1.csv", "labels"), ("hard_negatives.csv", "hardneg")):
        df = pd.read_csv(train_labels_dir / src_name, dtype={"seq_id": str, "track_id": str})
        df = df.assign(seq_id=df["seq_id"].map(_normalize_id), track_id=df["track_id"].map(_normalize_id))
        for split_name, seqs in (("fit", fit_seqs), ("dev", dev_seqs)):
            out_path = out_dir / f"{prefix}_{split_name}.csv"
            df.loc[df["seq_id"].isin(seqs)].to_csv(out_path, index=False)
            outputs[f"{prefix}_{split_name}"] = out_path

    frag_src = _nfc_path(train_labels_dir / "excludes", "track_fragment_라벨분.csv")
    if frag_src.is_file():
        frag_df = pd.read_csv(frag_src, dtype={"seq_id": str, "track_id": str})
        if "seq_id" in frag_df.columns:
            frag_df = frag_df.assign(seq_id=frag_df["seq_id"].map(_normalize_id))
            if "track_id" in frag_df.columns:
                frag_df = frag_df.assign(track_id=frag_df["track_id"].map(_normalize_id))
            frag_df = frag_df.loc[frag_df["seq_id"].isin(dev_seqs)]
        frag_out = out_dir / "dev_exclude_frag.csv"
        frag_df.to_csv(frag_out, index=False)
        outputs["dev_exclude_frag"] = frag_out
    return outputs


def _normalize_prob_df(df: Any, target_col: str = "prob") -> Any:
    import numpy as np
    import pandas as pd

    if "prob" in df.columns:
        src_col = "prob"
    elif "m6a_prob" in df.columns:
        src_col = "m6a_prob"
    else:
        raise ValueError("Missing probability column ('prob' or 'm6a_prob')")
    vals = pd.to_numeric(df[src_col], errors="coerce").to_numpy(dtype=np.float64)
    if not np.isfinite(vals).all() or ((vals < 0.0) | (vals > 1.0)).any():
        raise ValueError(f"Invalid probabilities in column '{src_col}' (must be finite in [0.0, 1.0])")
    out = df.copy()
    if src_col != target_col and target_col not in out.columns:
        out = out.rename(columns={src_col: target_col})
    out[target_col] = vals
    return out


def _merge_past_e2_preserve_emb(past_df: Any, e2_df: Any, emb: Any) -> tuple[Any, Any]:
    import numpy as np
    import pandas as pd

    _ensure_src_on_path()
    from tsum.schema import KEY_COLS

    key_cols = list(KEY_COLS)
    if emb.ndim != 2 or emb.shape[0] != len(e2_df) or emb.dtype != np.float16:
        raise ValueError(
            f"Invalid embedding array shape/dtype: shape={getattr(emb, 'shape', None)}, "
            f"dtype={getattr(emb, 'dtype', None)}, expected ({len(e2_df)}, D) float16"
        )
    if e2_df.duplicated(key_cols).any() or past_df.duplicated(key_cols).any():
        raise ValueError("Duplicate KEY_COLS rows detected before past/e2 merge")

    e2_base = e2_df.reset_index(drop=True).copy()
    drop_cols = [c for c in past_df.columns if c in e2_base.columns and c not in key_cols]
    past_trimmed = past_df.drop(columns=drop_cols).copy()
    for df in (e2_base, past_trimmed):
        df["seq_id"] = df["seq_id"].astype(str)
        df["track_id"] = df["track_id"].astype(str)
        df["timestep"] = pd.to_numeric(df["timestep"], errors="raise").astype(np.int64)
    merged = e2_base.merge(past_trimmed, on=key_cols, how="left", validate="one_to_one", sort=False, indicator="_m")
    if (merged["_m"] != "both").any():
        raise ValueError("Unmatched KEY_COLS rows between e2_df and past_df")
    merged = merged.drop(columns=["_m"])
    if len(merged) != len(e2_base) or len(merged) != emb.shape[0]:
        raise ValueError("Row count mismatch after past/e2 merge")
    if not merged[key_cols].reset_index(drop=True).equals(e2_base[key_cols]):
        raise ValueError("KEY_COLS order changed during past/e2 merge")
    return merged, emb


def _pad_predictions_to_eval_frames(
    pred_df: Any,
    ref_keys_df: Any,
    prob_col: str = "prob",
    threshold: float | None = None,
) -> Any:
    import numpy as np
    import pandas as pd

    _ensure_src_on_path()
    from tsum.schema import KEY_COLS

    key_cols = list(KEY_COLS)
    ref = ref_keys_df[key_cols].copy()
    ref["seq_id"] = ref["seq_id"].map(_normalize_id)
    ref["track_id"] = ref["track_id"].map(_normalize_id)
    ref["timestep"] = pd.to_numeric(ref["timestep"], errors="raise").astype(np.int64)

    src = pred_df.copy()
    src["seq_id"] = src["seq_id"].map(_normalize_id)
    src["track_id"] = src["track_id"].map(_normalize_id)
    src["timestep"] = pd.to_numeric(src["timestep"], errors="raise").astype(np.int64)
    if src.duplicated(key_cols).any():
        raise ValueError("Duplicate KEY_COLS rows in prediction table")

    carry: list[str] = []
    if prob_col in src.columns:
        carry.append(prob_col)
    if threshold is None and "alarm" in src.columns:
        carry.append("alarm")

    out = ref.merge(src[key_cols + carry], on=key_cols, how="left", validate="one_to_one", sort=False)
    if prob_col in out.columns:
        out[prob_col] = pd.to_numeric(out[prob_col], errors="coerce").fillna(0.0).astype(np.float64)
    else:
        out[prob_col] = np.zeros(len(out), dtype=np.float64)
    if threshold is not None:
        out["alarm"] = (out[prob_col].to_numpy(dtype=np.float64) >= float(threshold)).astype(np.int8)
    elif "alarm" in out.columns:
        out["alarm"] = pd.to_numeric(out["alarm"], errors="coerce").fillna(0).astype(np.int8)
    else:
        out["alarm"] = np.zeros(len(out), dtype=np.int8)
    assert len(out) == len(ref)
    return out


def _build_roi_index(shard_dir: Path, roi_cfg: dict[str, Any] | None = None) -> Any:
    import numpy as np

    _ensure_src_on_path()
    from tsum.schema import OBS_STEPS, bev_obs_mask, roi_mask

    rel_xy = np.load(shard_dir / "rel_xy.npy", mmap_mode="r")
    valid = np.load(shard_dir / "valid.npy", mmap_mode="r")
    agent_meta = np.load(shard_dir / "agent_meta.npy", mmap_mode="r")
    meta_path = shard_dir / "meta.json"
    veh_codes: tuple[int, ...] = (0, 4)
    if meta_path.is_file():
        type_names = json.loads(meta_path.read_text(encoding="utf-8")).get("type_names", [])
        found = tuple(i for i, name in enumerate(type_names) if name in ("vehicle", "bus"))
        if found:
            veh_codes = found

    roi_kwargs = dict(roi_cfg or {})
    is_vehicle = np.isin(agent_meta[..., 0], veh_codes) & (agent_meta[..., 1] != 0)
    rows_out: list[np.ndarray] = []
    for row in range(rel_xy.shape[0]):
        actors = is_vehicle[row]
        if not actors.any():
            continue
        xy = np.asarray(rel_xy[row], dtype=np.float64)
        val = np.asarray(valid[row], dtype=bool)
        bev_ok = bev_obs_mask(xy, val) & actors[:, None]
        counts = np.pad(np.cumsum(bev_ok, axis=1), ((0, 0), (1, 0)))
        in_win = counts[:, OBS_STEPS:] - counts[:, :-OBS_STEPS]
        xy_tc = xy[:, OBS_STEPS - 1 :]
        in_roi = roi_mask(xy_tc[..., 0], xy_tc[..., 1], bev_ok[:, OBS_STEPS - 1 :], **roi_kwargs)
        slot_idx, t0_idx = np.nonzero(in_roi & (in_win >= 10))
        if slot_idx.size:
            tc_idx = t0_idx + (OBS_STEPS - 1)
            rows_out.append(
                np.column_stack(
                    [
                        np.full(slot_idx.size, row, dtype=np.int64),
                        tc_idx.astype(np.int64),
                        slot_idx.astype(np.int64),
                    ]
                )
            )
    if not rows_out:
        return np.zeros((0, 3), dtype=np.int64)
    return np.concatenate(rows_out, axis=0)


def _get_locked_threshold(lock_data: dict[str, Any], model_key: str, op_key: str = "op_high_recall") -> float:
    candidates = [
        lock_data.get("thresholds", {}).get(model_key, {}).get(op_key)
        if isinstance(lock_data.get("thresholds"), dict)
        and isinstance(lock_data["thresholds"].get(model_key), dict)
        else None,
        lock_data.get(op_key, {}).get(model_key) if isinstance(lock_data.get(op_key), dict) else None,
        lock_data.get(f"{model_key}_{op_key}_threshold"),
        lock_data.get(f"{model_key}_threshold"),
    ]
    for val in candidates:
        if val is not None and not isinstance(val, bool):
            fval = float(val)
            if math.isfinite(fval):
                return fval
    raise KeyError(f"Missing locked threshold for '{model_key}' ({op_key}) in dev_selection_lock.json")


def _val_exclude_dir(sehyun_dir: Path, tsum_root: Path) -> Path | None:
    excl_dir = _nfc_path(sehyun_dir, "채점제외목록")
    if excl_dir.is_dir():
        return excl_dir
    fallback = tsum_root / "labels" / "val" / "excludes"
    return fallback if fallback.is_dir() else None


def _val_exclude_paths(sehyun_dir: Path, tsum_root: Path) -> list[Path]:
    excl_dir = _val_exclude_dir(sehyun_dir, tsum_root)
    if excl_dir is None:
        return []
    return [
        p
        for p in (
            _nfc_path(excl_dir, "t_cross_44미만.csv"),
            _nfc_path(excl_dir, "track_fragment_라벨분.csv"),
        )
        if p.is_file()
    ]


def _build_val_eval_keys(
    paths: dict[str, Any],
    fallback_df: Any | None = None,
    *,
    allow_fallback: bool = False,
) -> Any:
    import numpy as np
    import pandas as pd

    _ensure_src_on_path()
    from tsum.schema import KEY_COLS, OBS_STEPS

    val_shard = paths["cache_root"] / "val"
    index_npy = paths["val_alarm_dir"] / "index.npy"
    if index_npy.is_file() and (val_shard / "seq_ids.parquet").is_file():
        idx = np.load(index_npy, mmap_mode="r")
        seq_df = pd.read_parquet(val_shard / "seq_ids.parquet")
        trk_df = pd.read_parquet(val_shard / "track_ids.parquet")
        agent_meta = np.load(val_shard / "agent_meta.npy", mmap_mode="r")
        n_seq, n_slots = int(agent_meta.shape[0]), int(agent_meta.shape[1])

        seq_lookup = np.empty(n_seq, dtype=object)
        seq_lookup[seq_df["row"].to_numpy(dtype=np.int64)] = [_normalize_id(s) for s in seq_df["seq_id"]]
        tid_lookup = np.empty((n_seq, n_slots), dtype=object)
        tid_lookup[
            trk_df["row"].to_numpy(dtype=np.int64),
            trk_df["slot"].to_numpy(dtype=np.int64),
        ] = [_normalize_id(t) for t in trk_df["track_id"]]

        r_arr = np.asarray(idx[:, 0], dtype=np.int64)
        t0_arr = np.asarray(idx[:, 1], dtype=np.int64)
        s_arr = np.asarray(idx[:, 2], dtype=np.int64)
        keep = agent_meta[r_arr, s_arr, 1] != 0
        r_k = r_arr[keep]
        tc_k = t0_arr[keep] + (OBS_STEPS - 1)
        s_k = s_arr[keep]
        return pd.DataFrame(
            {
                "seq_id": seq_lookup[r_k],
                "track_id": tid_lookup[r_k, s_k],
                "timestep": tc_k.astype(np.int64),
            },
            columns=list(KEY_COLS),
        )
    if allow_fallback and fallback_df is not None:
        return fallback_df[list(KEY_COLS)].drop_duplicates().reset_index(drop=True)
    raise FileNotFoundError(f"Missing evaluation index: {index_npy}")


def _read_table(path: Path) -> Any:
    import pandas as pd

    if path.suffix == ".parquet":
        return pd.read_parquet(path)
    return pd.read_csv(path, dtype={"seq_id": str, "track_id": str})


def _run_labels(ctx: dict[str, Any]) -> None:
    extract_split_labels = _load_callable("tsum.labels.extract", "extract_split_labels")
    verify_val_parity = _load_callable("tsum.labels.extract", "verify_val_parity")
    build_train_fit_dev_splits = _load_callable("tsum.labels.split", "build_train_fit_dev_splits")
    check_roi_coverage = _optional_callable("tsum.labels.split", "check_roi_coverage")

    tsum_root: Path = ctx["tsum_root"]
    paths = ctx["paths"]
    cfg = ctx["cfg"]
    sehyun_dir: Path = paths["sehyun_dir"]
    av2_root: Path = paths["av2_root"]
    cache_root: Path = paths["cache_root"]
    roi_cfg = cfg.get("roi")

    labels_dir = tsum_root / "labels"
    skip_extract = bool(ctx.get("skip_extract_if_exists", False))
    val_lbl_path = labels_dir / "val" / "labels_v0.3.1.csv"
    val_hn_path = labels_dir / "val" / "hard_negatives.csv"
    if skip_extract and val_lbl_path.is_file() and val_hn_path.is_file():
        val_out = {"labels": val_lbl_path, "hard_negatives": val_hn_path}
    else:
        val_out = extract_split_labels(av2_root / "val", labels_dir / "val", sehyun_dir)
    parity = verify_val_parity(
        val_out["labels"],
        sehyun_dir / "labels_v0.3.1.csv",
        min_score=0.99,
        strict=False,
        extracted_hardneg_csv=val_out["hard_negatives"],
        reference_hardneg_csv=_nfc_path(sehyun_dir, "어려운음성목록.csv"),
    )
    _atomic_write_json(labels_dir / "val_parity.json", parity)
    if (
        not bool(parity.get("passed", True))
        or float(parity.get("recall", 1.0)) < 0.99
        or float(parity.get("precision", 1.0)) < 0.99
    ):
        raise RuntimeError(f"mf_val label parity check failed: {parity}")

    if check_roi_coverage is not None:
        check_roi_coverage(
            cache_root / "val",
            sehyun_dir / "labels_v0.3.1.csv",
            labels_dir / "val_roi_coverage.json",
            exclude_csvs=_val_exclude_paths(sehyun_dir, tsum_root),
            roi_cfg=roi_cfg,
            enforce=False,
        )

    train_lbl_path = labels_dir / "train" / "labels_v0.3.1.csv"
    train_hn_path = labels_dir / "train" / "hard_negatives.csv"
    if not (skip_extract and train_lbl_path.is_file() and train_hn_path.is_file()):
        extract_split_labels(av2_root / "train", labels_dir / "train", sehyun_dir)
    splits_dir = labels_dir / "splits"
    split_out = build_train_fit_dev_splits(cache_root, labels_dir / "train", splits_dir, roi_cfg=roi_cfg)
    dev_early_src = Path(split_out["dev_exclude_early"])
    dev_early_alias = splits_dir / "dev_exclude_early.csv"
    if dev_early_src.is_file() and dev_early_src.resolve() != dev_early_alias.resolve():
        dev_early_alias.write_bytes(dev_early_src.read_bytes())
    _split_label_tables(
        labels_dir / "train",
        Path(split_out["fit_seqs"]),
        Path(split_out["dev_seqs"]),
        splits_dir,
    )


def _run_m4_past(ctx: dict[str, Any]) -> None:
    run_m4_and_roi_ablations = _load_callable("tsum.models.m4_rule", "run_m4_and_roi_ablations")
    build_past_feature_table = _load_callable("tsum.features.past_features", "build_past_feature_table")

    tsum_root: Path = ctx["tsum_root"]
    paths = ctx["paths"]
    cfg = ctx["cfg"]
    resolved_cfg = paths["resolved_cfg"]
    cache_root: Path = paths["cache_root"]
    roi_cfg = cfg.get("roi")

    run_m4_and_roi_ablations(resolved_cfg, split=cfg["split"]["val_split"], out_dir=tsum_root / "eval" / "val" / "m4")

    past_dir = tsum_root / "features" / "past"
    past_dir.mkdir(parents=True, exist_ok=True)
    shards = [f"train-{p}" for p in [*cfg["split"]["fit_prefixes"], *cfg["split"]["dev_prefixes"]]]
    shards.append(cfg["split"]["val_split"])
    for shard in shards:
        shard_dir = cache_root / shard
        roi_index = _build_roi_index(shard_dir, roi_cfg=roi_cfg)
        build_past_feature_table(shard_dir, roi_index, past_dir / f"features_past_{shard}.parquet", roi_cfg=roi_cfg)


def _concat_embs_to_memmap(emb_paths: list[Path], out_path: Path, chunk_rows: int = 200_000) -> Path:
    import numpy as np

    shapes: list[tuple[int, int]] = []
    for p in emb_paths:
        mm = np.load(p, mmap_mode="r")
        if mm.ndim != 2 or mm.dtype != np.float16:
            raise ValueError(f"Expected 2D float16 embedding at {p}, got shape={mm.shape}, dtype={mm.dtype}")
        shapes.append((int(mm.shape[0]), int(mm.shape[1])))
        del mm
    if not shapes:
        raise ValueError("Cannot concatenate empty embedding list")
    d_model = shapes[0][1]
    if any(d != d_model for _, d in shapes):
        raise ValueError(f"Embedding dim mismatch across shards: {shapes}")
    total_rows = sum(n for n, _ in shapes)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    dst = np.lib.format.open_memmap(out_path, mode="w+", dtype=np.float16, shape=(total_rows, d_model))
    offset = 0
    for p, (n_rows, _) in zip(emb_paths, shapes):
        mm = np.load(p, mmap_mode="r")
        for lo in range(0, n_rows, chunk_rows):
            hi = min(n_rows, lo + chunk_rows)
            dst[offset + lo : offset + hi] = mm[lo:hi]
        offset += n_rows
        del mm
    dst.flush()
    del dst
    return out_path


def _run_e2_m6a(ctx: dict[str, Any]) -> None:
    import numpy as np
    import pandas as pd

    extract_e2 = _load_callable("tsum.features.e2_features", "extract_e2_features_and_embeddings")
    train_m6a = _load_callable("tsum.models.m6_mlp", "train_m6a_oof_and_predict")

    tsum_root: Path = ctx["tsum_root"]
    paths = ctx["paths"]
    cfg = ctx["cfg"]
    resolved_cfg = paths["resolved_cfg"]
    cache_root: Path = paths["cache_root"]
    roi_cfg = cfg.get("roi")
    past_dir = tsum_root / "features" / "past"
    e2_dir = tsum_root / "features" / "e2"
    merged_dir = tsum_root / "features" / "merged"
    shard_merged_dir = merged_dir / "shards"
    e2_dir.mkdir(parents=True, exist_ok=True)
    shard_merged_dir.mkdir(parents=True, exist_ok=True)

    fit_shards = [f"train-{p}" for p in cfg["split"]["fit_prefixes"]]
    dev_shards = [f"train-{p}" for p in cfg["split"]["dev_prefixes"]]
    val_shards = [cfg["split"]["val_split"]]

    group_shards: dict[str, tuple[list[Path], list[Path]]] = {
        "fit": ([], []),
        "dev": ([], []),
        "val": ([], []),
    }
    shard_to_group = {
        **{s: "fit" for s in fit_shards},
        **{s: "dev" for s in dev_shards},
        **{s: "val" for s in val_shards},
    }
    dev_m3_dir = tsum_root / "eval" / "dev"
    for shard, grp in shard_to_group.items():
        roi_index = _build_roi_index(cache_root / shard, roi_cfg=roi_cfg)
        e2_pq, emb_npy = extract_e2(
            resolved_cfg,
            shard,
            roi_index,
            e2_dir,
            device=ctx["device"],
            dev_m3_out_dir=dev_m3_dir if grp == "dev" else None,
        )
        past_df = pd.read_parquet(past_dir / f"features_past_{shard}.parquet")
        e2_df = pd.read_parquet(e2_pq)
        emb_mm = np.load(emb_npy, mmap_mode="r")
        merged_df, _ = _merge_past_e2_preserve_emb(past_df, e2_df, emb_mm)
        shard_pq = shard_merged_dir / f"merged_{shard}.parquet"
        merged_df.to_parquet(shard_pq, index=False)
        group_shards[grp][0].append(shard_pq)
        group_shards[grp][1].append(Path(emb_npy))
        del past_df, e2_df, merged_df, emb_mm
        gc.collect()
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except ImportError:
            pass

    seq_sets: dict[str, set[str]] = {}
    for grp in ("fit", "dev", "val"):
        pq_list, emb_list = group_shards[grp]
        grp_df = pd.concat([pd.read_parquet(p) for p in pq_list], ignore_index=True)
        seq_sets[grp] = set(grp_df["seq_id"].map(_normalize_id))
        grp_df.to_parquet(merged_dir / f"{grp}_features.parquet", index=False)
        del grp_df
        _concat_embs_to_memmap(emb_list, merged_dir / f"{grp}_emb.npy")
        gc.collect()

    if not (
        seq_sets["fit"].isdisjoint(seq_sets["dev"])
        and seq_sets["fit"].isdisjoint(seq_sets["val"])
        and seq_sets["dev"].isdisjoint(seq_sets["val"])
    ):
        raise ValueError("Scenario leakage detected across fit/dev/val feature tables")

    fit_df = pd.read_parquet(merged_dir / "fit_features.parquet")
    dev_df = pd.read_parquet(merged_dir / "dev_features.parquet")
    val_df = pd.read_parquet(merged_dir / "val_features.parquet")
    fit_emb = np.load(merged_dir / "fit_emb.npy", mmap_mode="r")
    dev_emb = np.load(merged_dir / "dev_emb.npy", mmap_mode="r")
    val_emb = np.load(merged_dir / "val_emb.npy", mmap_mode="r")

    m6a_dir = tsum_root / "runs" / "m6a"
    m6a_out = train_m6a(
        fit_df,
        fit_emb,
        tsum_root / "labels" / "splits" / "labels_fit.csv",
        dev_df,
        dev_emb,
        val_df,
        val_emb,
        m6a_dir,
        hardneg_fit_csv=tsum_root / "labels" / "splits" / "hardneg_fit.csv",
        neg_ratio=int(cfg["eval"]["neg_ratio"]),
        seeds=tuple(int(s) for s in cfg["eval"]["seeds"]),
        n_folds=int(cfg["eval"]["n_folds"]),
        epochs=int(cfg["eval"].get("epochs", 20)),
        device=ctx["device"],
    )
    _atomic_write_json(
        m6a_dir / "m6a_paths.json",
        {k: str(Path(v)) for k, v in m6a_out.items()},
    )
    del fit_df, dev_df, val_df, fit_emb, dev_emb, val_emb
    gc.collect()


def _read_m6a_paths(tsum_root: Path) -> dict[str, Path]:
    m6a_dir = tsum_root / "runs" / "m6a"
    paths_json = m6a_dir / "m6a_paths.json"
    if paths_json.is_file():
        data = json.loads(paths_json.read_text(encoding="utf-8"))
        return {k: Path(v) for k, v in data.items()}
    out: dict[str, Path] = {}
    for key, cands in (
        ("oof_fit", (m6a_dir / "m6a_oof_fit.parquet", m6a_dir / "oof_fit.parquet")),
        ("pred_dev", (m6a_dir / "m6a_pred_dev.parquet", m6a_dir / "pred_dev.parquet")),
        ("pred_val", (m6a_dir / "m6a_pred_val.parquet", m6a_dir / "pred_val.parquet")),
    ):
        found = next((p for p in cands if p.is_file()), None)
        if found is None:
            raise FileNotFoundError(f"Missing M6-A artifact '{key}' under {m6a_dir}")
        out[key] = found
    return out


def _join_m6a_prob(feat_df: Any, prob_df: Any) -> Any:
    _ensure_src_on_path()
    from tsum.schema import KEY_COLS

    norm = _normalize_prob_df(prob_df, target_col="m6a_prob")
    return feat_df.merge(
        norm[[*KEY_COLS, "m6a_prob"]], on=list(KEY_COLS), how="left", validate="one_to_one", sort=False
    )


def _run_seed_averaged_lgbm(
    train_fn: Any,
    seeds: tuple[int, ...],
    fit_df: Any,
    labels_fit_csv: Path,
    hardneg_fit_csv: Path,
    dev_df: Any,
    val_df: Any,
    out_dir: Path,
    extra_kwargs: dict[str, Any],
) -> tuple[Path, Path]:
    import numpy as np
    import pandas as pd

    _ensure_src_on_path()
    from tsum.schema import KEY_COLS

    dev_preds: list[pd.DataFrame] = []
    val_preds: list[pd.DataFrame] = []
    for seed in seeds:
        res = train_fn(
            fit_df,
            labels_fit_csv,
            hardneg_fit_csv,
            dev_df,
            val_df,
            out_dir / f"seed_{seed}",
            seed=seed,
            **extra_kwargs,
        )
        dev_preds.append(_normalize_prob_df(_read_table(Path(res["pred_dev"])), target_col="prob"))
        val_preds.append(_normalize_prob_df(_read_table(Path(res["pred_val"])), target_col="prob"))

    def _avg(dfs: list[pd.DataFrame], dest: Path) -> Path:
        base = dfs[0][list(KEY_COLS)].reset_index(drop=True)
        probs = np.mean([d["prob"].to_numpy(dtype=np.float64) for d in dfs], axis=0)
        for d in dfs[1:]:
            if not d[list(KEY_COLS)].reset_index(drop=True).equals(base):
                raise ValueError("Seed prediction KEY_COLS mismatch")
        out = base.assign(prob=probs)
        dest.parent.mkdir(parents=True, exist_ok=True)
        out.to_parquet(dest, index=False)
        return dest

    return _avg(dev_preds, out_dir / "pred_dev_mean.parquet"), _avg(val_preds, out_dir / "pred_val_mean.parquet")


def _run_train_lgbm_dev(ctx: dict[str, Any]) -> None:
    import numpy as np
    import pandas as pd

    train_m5 = _load_callable("tsum.models.m5_lgbm", "train_and_predict_m5")
    train_m6b = _load_callable("tsum.models.m6_stack", "train_and_predict_m6b")
    score_alarm_table = _load_callable("tsum.eval.metrics_adapter", "score_alarm_table")
    select_m6 = _load_callable("tsum.eval.operating_point", "select_m6_and_lock_thresholds")

    tsum_root: Path = ctx["tsum_root"]
    paths = ctx["paths"]
    cfg = ctx["cfg"]
    sehyun_dir: Path = paths["sehyun_dir"]
    splits_dir = tsum_root / "labels" / "splits"
    merged_dir = tsum_root / "features" / "merged"
    m6a_paths = _read_m6a_paths(tsum_root)

    fit_base = pd.read_parquet(merged_dir / "fit_features.parquet")
    dev_base = pd.read_parquet(merged_dir / "dev_features.parquet")
    val_base = pd.read_parquet(merged_dir / "val_features.parquet")
    fit_df = _join_m6a_prob(fit_base, pd.read_parquet(m6a_paths["oof_fit"]))
    dev_df = _join_m6a_prob(dev_base, pd.read_parquet(m6a_paths["pred_dev"]))
    val_df = _join_m6a_prob(val_base, pd.read_parquet(m6a_paths["pred_val"]))
    del fit_base, dev_base, val_base
    gc.collect()

    seeds = tuple(int(s) for s in cfg["eval"]["seeds"])
    neg_ratio = int(cfg["eval"]["neg_ratio"])
    labels_fit = splits_dir / "labels_fit.csv"
    hardneg_fit = splits_dir / "hardneg_fit.csv"
    labels_dev = splits_dir / "labels_dev.csv"
    hardneg_dev = splits_dir / "hardneg_dev.csv"
    dev_early_candidates = (
        splits_dir / "dev_exclude_early.csv",
        _nfc_path(splits_dir, "train_dev_t_cross_44미만.csv"),
    )
    dev_early = next((p for p in dev_early_candidates if p.is_file()), None)
    dev_excludes = [p for p in (dev_early, splits_dir / "dev_exclude_frag.csv") if p is not None and p.is_file()]

    m5_dev_pq, _ = _run_seed_averaged_lgbm(
        train_m5,
        seeds,
        fit_df,
        labels_fit,
        hardneg_fit,
        dev_df,
        val_df,
        tsum_root / "runs" / "m5",
        {"neg_ratio": neg_ratio},
    )
    m6b_dev_pq, _ = _run_seed_averaged_lgbm(
        train_m6b,
        seeds,
        fit_df,
        labels_fit,
        hardneg_fit,
        dev_df,
        val_df,
        tsum_root / "runs" / "m6b",
        {"include_m6a_oof": True, "neg_ratio": neg_ratio},
    )
    m6b_no_oof_dev_pq, _ = _run_seed_averaged_lgbm(
        train_m6b,
        seeds,
        fit_df,
        labels_fit,
        hardneg_fit,
        dev_df,
        val_df,
        tsum_root / "runs" / "m6b_no_oof",
        {"include_m6a_oof": False, "neg_ratio": neg_ratio},
    )
    del fit_df, dev_df, val_df
    gc.collect()

    if ctx["dev_m3_recall"] is not None:
        dev_m3_recall = float(ctx["dev_m3_recall"])
    else:
        dev_eval_dir = tsum_root / "eval" / "dev"
        seed_csvs = [dev_eval_dir / f"alarm_m3_dev_s{s}.csv" for s in seeds if (dev_eval_dir / f"alarm_m3_dev_s{s}.csv").is_file()]
        if seed_csvs:
            recalls: list[float] = []
            for csv_path in seed_csvs:
                m3_score = score_alarm_table(labels_dev, _read_table(csv_path), dev_excludes, hardneg_dev, sehyun_dir)
                rec = m3_score["event"]["recall"]
                if rec is None:
                    raise RuntimeError(f"M3 dev recall is None for {csv_path}")
                recalls.append(float(rec))
            dev_m3_recall = float(np.mean(recalls))
        else:
            m3_dev_csv = dev_eval_dir / "alarm_m3_dev.csv"
            if not m3_dev_csv.is_file():
                raise RuntimeError(
                    f"Missing dev_m3_recall: supply --dev-m3-recall or create {dev_eval_dir}/alarm_m3_dev_s*.csv"
                )
            m3_score = score_alarm_table(labels_dev, _read_table(m3_dev_csv), dev_excludes, hardneg_dev, sehyun_dir)
            dev_m3_recall = float(m3_score["event"]["recall"])
    if not math.isfinite(dev_m3_recall) or not (0.0 <= dev_m3_recall <= 1.0):
        raise ValueError(f"Invalid dev_m3_recall: {dev_m3_recall!r}")

    m6a_dev_df = _normalize_prob_df(pd.read_parquet(m6a_paths["pred_dev"]), target_col="prob")
    select_m6(
        {
            "m5": pd.read_parquet(m5_dev_pq),
            "m6a": m6a_dev_df,
            "m6b": pd.read_parquet(m6b_dev_pq),
            "m6b_no_oof": pd.read_parquet(m6b_no_oof_dev_pq),
        },
        dev_m3_recall=dev_m3_recall,
        labels_csv=labels_dev,
        exclude_csvs=dev_excludes,
        hardneg_csv=hardneg_dev,
        sehyun_dir=sehyun_dir,
        out_json=tsum_root / "eval" / "dev_selection_lock.json",
    )


def _aggregate_seed_subset_rows(label: str, per_seed_rows: list[list[dict[str, Any]]]) -> list[dict[str, Any]]:
    import numpy as np

    if not per_seed_rows:
        return []
    n_seeds = len(per_seed_rows)
    subsets = [r["subset"] for r in per_seed_rows[0]]
    std_cols = ("event_recall", "event_precision", "event_n_false_alarm_episodes", "lead_mean")
    ci_cols = {
        "event_recall_ci_lo",
        "event_recall_ci_hi",
        "event_precision_ci_lo",
        "event_precision_ci_hi",
        "false_alarms_ci_lo",
        "false_alarms_ci_hi",
    }
    agg_rows: list[dict[str, Any]] = []
    for s_idx, subset in enumerate(subsets):
        seed_recs = [rows[s_idx] for rows in per_seed_rows]
        assert all(r["subset"] == subset for r in seed_recs)
        merged: dict[str, Any] = {"model": label, "subset": subset}
        for key, first_val in seed_recs[0].items():
            if key in ("model", "subset"):
                continue
            if key in ci_cols:
                merged[key] = first_val
                continue
            vals = [r.get(key) for r in seed_recs]
            num_vals = [float(v) for v in vals if v is not None and not isinstance(v, bool) and math.isfinite(float(v))]
            if len(num_vals) == len(vals) and num_vals:
                merged[key] = float(np.mean(num_vals))
            else:
                merged[key] = None if all(v is None for v in vals) else first_val
        for col in std_cols:
            vals = [r.get(col) for r in seed_recs]
            num_vals = [float(v) for v in vals if v is not None and not isinstance(v, bool) and math.isfinite(float(v))]
            if len(num_vals) == len(vals) and num_vals:
                merged[f"{col}_std"] = float(np.std(num_vals, ddof=1)) if n_seeds > 1 else 0.0
            else:
                merged[f"{col}_std"] = None
        agg_rows.append(merged)
    return agg_rows


def _sync_files(src_paths: list[Path], dst_dir: Path) -> None:
    dst_dir.mkdir(parents=True, exist_ok=True)
    for src in src_paths:
        if src.is_file():
            shutil.copy2(src, dst_dir / src.name)


def _run_val_freeze(ctx: dict[str, Any]) -> None:
    import pandas as pd

    compute_pr_curve = _load_callable("tsum.eval.pr_curve", "compute_episode_pr_curve")
    eval_subsets = _load_callable("tsum.eval.operating_point", "evaluate_model_subsets")
    gen_tables_figs = _load_callable("tsum.eval.operating_point", "generate_final_tables_and_figures")

    tsum_root: Path = ctx["tsum_root"]
    paths = ctx["paths"]
    cfg = ctx["cfg"]
    sehyun_dir: Path = paths["sehyun_dir"]
    val_shard = paths["cache_root"] / "val"
    eval_val_dir = tsum_root / "eval" / "val"
    m4_dir = eval_val_dir / "m4"
    eval_val_dir.mkdir(parents=True, exist_ok=True)

    lock_path = tsum_root / "eval" / "dev_selection_lock.json"
    lock_data, lock_sha = _validate_dev_selection_lock(lock_path)
    ctx["lock_sha256"] = lock_sha
    selected_m6 = lock_data["selected_m6"]
    seeds = tuple(int(s) for s in cfg["eval"]["seeds"])
    n_boot = int(cfg["eval"].get("n_boot", 1000))

    thr_m5_hr = _get_locked_threshold(lock_data, "m5", "op_high_recall")
    thr_m5_bal = _get_locked_threshold(lock_data, "m5", "op_balanced")
    thr_m6_hr = _get_locked_threshold(lock_data, selected_m6, "op_high_recall")
    thr_m6_bal = _get_locked_threshold(lock_data, selected_m6, "op_balanced")
    thr_m6b_no_oof_hr = (
        _get_locked_threshold(lock_data, "m6b_no_oof", "op_high_recall")
        if "m6b_no_oof" in lock_data.get("thresholds", {})
        else thr_m6_hr
    )

    m6a_paths = _read_m6a_paths(tsum_root)
    m5_raw = _normalize_prob_df(pd.read_parquet(tsum_root / "runs" / "m5" / "pred_val_mean.parquet"), "prob")
    m6_src = m6a_paths["pred_val"] if selected_m6 == "m6a" else tsum_root / "runs" / "m6b" / "pred_val_mean.parquet"
    m6_raw = _normalize_prob_df(pd.read_parquet(m6_src), "prob")
    m6b_no_oof_pq = tsum_root / "runs" / "m6b_no_oof" / "pred_val_mean.parquet"
    m6b_no_oof_raw = _normalize_prob_df(pd.read_parquet(m6b_no_oof_pq), "prob") if m6b_no_oof_pq.is_file() else None

    ref_keys = _build_val_eval_keys(paths)
    m5_hr_full = _pad_predictions_to_eval_frames(m5_raw, ref_keys, prob_col="prob", threshold=thr_m5_hr)
    m5_bal_full = m5_hr_full[["seq_id", "track_id", "timestep"]].assign(
        alarm=(m5_hr_full["prob"].to_numpy() >= float(thr_m5_bal)).astype("int8")
    )
    m6_hr_full = _pad_predictions_to_eval_frames(m6_raw, ref_keys, prob_col="prob", threshold=thr_m6_hr)
    m6_bal_full = m6_hr_full[["seq_id", "track_id", "timestep"]].assign(
        alarm=(m6_hr_full["prob"].to_numpy() >= float(thr_m6_bal)).astype("int8")
    )
    m6b_no_oof_full = (
        _pad_predictions_to_eval_frames(m6b_no_oof_raw, ref_keys, prob_col="prob", threshold=thr_m6b_no_oof_hr)
        if m6b_no_oof_raw is not None
        else None
    )

    m5_hr_full[["seq_id", "track_id", "timestep", "alarm"]].to_csv(eval_val_dir / "val_m5_alarm.csv", index=False)
    m5_bal_full.to_csv(eval_val_dir / "val_m5_bal_alarm.csv", index=False)
    m5_hr_full[["seq_id", "track_id", "timestep", "prob"]].to_parquet(eval_val_dir / "val_m5_prob.parquet", index=False)
    m6_hr_full[["seq_id", "track_id", "timestep", "alarm"]].to_csv(eval_val_dir / "val_m6_alarm.csv", index=False)
    m6_bal_full.to_csv(eval_val_dir / "val_m6_bal_alarm.csv", index=False)
    m6_hr_full[["seq_id", "track_id", "timestep", "prob"]].to_parquet(eval_val_dir / "val_m6_prob.parquet", index=False)
    if m6b_no_oof_full is not None:
        m6b_no_oof_full[["seq_id", "track_id", "timestep", "alarm"]].to_csv(
            eval_val_dir / "val_m6b_no_oof_alarm.csv", index=False
        )
        m6b_no_oof_full[["seq_id", "track_id", "timestep", "prob"]].to_parquet(
            eval_val_dir / "val_m6b_no_oof_prob.parquet", index=False
        )

    val_labels = sehyun_dir / "labels_v0.3.1.csv"
    val_hardneg = _nfc_path(sehyun_dir, "어려운음성목록.csv")
    val_excl_dir = _val_exclude_dir(sehyun_dir, tsum_root)
    val_excludes = _val_exclude_paths(sehyun_dir, tsum_root)

    summary_rows: list[dict[str, Any]] = []
    per_seed_records: list[dict[str, Any]] = []

    for label, csv_path in (
        ("M1", m4_dir / "alarm_m1.csv"),
        ("M2", m4_dir / "alarm_m2_cv.csv"),
        ("Oracle", m4_dir / "alarm_oracle.csv"),
        ("Oracle+y_curv", m4_dir / "alarm_oracle_curv.csv"),
    ):
        if csv_path.is_file():
            print(f"[val_freeze] evaluating {label}", flush=True)
            summary_rows.extend(
                eval_subsets(
                    label,
                    _read_table(csv_path),
                    None,
                    val_shard,
                    val_labels,
                    val_excl_dir,
                    val_hardneg,
                    sehyun_dir,
                    with_ci=True,
                    n_boot=n_boot,
                )
            )

    for label, stem in (
        ("M3", "alarm_m3"),
        ("M3+ROI", "alarm_m3_roi"),
        ("M4", "alarm_m4"),
        ("M4+ROI", "alarm_m4_roi"),
    ):
        seed_results: list[list[dict[str, Any]]] = []
        for idx_s, seed in enumerate(seeds):
            csv_path = m4_dir / f"{stem}_s{seed}.csv"
            if not csv_path.is_file():
                continue
            print(f"[val_freeze] evaluating {label} (seed {seed})", flush=True)
            rows_s = eval_subsets(
                f"{label}_s{seed}",
                _read_table(csv_path),
                None,
                val_shard,
                val_labels,
                val_excl_dir,
                val_hardneg,
                sehyun_dir,
                with_ci=(idx_s == 0),
                n_boot=n_boot,
            )
            seed_results.append(rows_s)
            per_seed_records.extend(rows_s)
        if seed_results:
            summary_rows.extend(_aggregate_seed_subset_rows(label, seed_results))

    prob_eval_specs: list[tuple[str, Any, Any | None]] = [
        (
            "M5 @ Op-HighRecall",
            m5_hr_full[["seq_id", "track_id", "timestep", "alarm"]],
            m5_hr_full[["seq_id", "track_id", "timestep", "prob"]],
        ),
        ("M5 @ Op-Balanced", m5_bal_full, None),
        (
            f"M6 ({selected_m6}) @ Op-HighRecall",
            m6_hr_full[["seq_id", "track_id", "timestep", "alarm"]],
            m6_hr_full[["seq_id", "track_id", "timestep", "prob"]],
        ),
        (f"M6 ({selected_m6}) @ Op-Balanced", m6_bal_full, None),
    ]
    if m6b_no_oof_full is not None:
        prob_eval_specs.append(
            (
                "M6-B (no OOF)",
                m6b_no_oof_full[["seq_id", "track_id", "timestep", "alarm"]],
                m6b_no_oof_full[["seq_id", "track_id", "timestep", "prob"]],
            )
        )

    for label, alarm_df, prob_df in prob_eval_specs:
        print(f"[val_freeze] evaluating {label}", flush=True)
        summary_rows.extend(
            eval_subsets(
                label,
                alarm_df,
                prob_df,
                val_shard,
                val_labels,
                val_excl_dir,
                val_hardneg,
                sehyun_dir,
                with_ci=True,
                n_boot=n_boot,
            )
        )

    curves: dict[str, Any] = {}
    for curve_name, prob_tbl in (
        ("M5", m5_raw[["seq_id", "track_id", "timestep", "prob"]]),
        (f"M6 ({selected_m6})", m6_raw[["seq_id", "track_id", "timestep", "prob"]]),
        *(
            [("M6-B (no OOF)", m6b_no_oof_raw[["seq_id", "track_id", "timestep", "prob"]])]
            if m6b_no_oof_raw is not None
            else []
        ),
    ):
        cdf, _, _ = compute_pr_curve(val_labels, prob_tbl, val_excludes, val_hardneg, sehyun_dir)
        curves[curve_name] = cdf

    if per_seed_records:
        pd.DataFrame(per_seed_records).to_csv(eval_val_dir / "val_eval_per_seed.csv", index=False)

    summary_csv = eval_val_dir / "val_eval_summary.csv"
    pd.DataFrame(summary_rows).to_csv(summary_csv, index=False)
    written = gen_tables_figs(summary_csv, curves, eval_val_dir / "tables", eval_val_dir / "figures")

    results_dir: Path | None = ctx.get("results_dir")
    if results_dir is not None:
        table_files = [p for p in written if p.parent.name == "tables"]
        fig_files = [p for p in written if p.parent.name == "figures"]
        _sync_files(table_files, results_dir / "tables")
        _sync_files(fig_files, results_dir / "figures")

    _atomic_write_json(
        tsum_root / "eval" / "val_freeze_summary.json",
        {
            "frozen_at_utc": _utc_now_iso(),
            "selected_m6": selected_m6,
            "dev_selection_lock_sha256": lock_sha,
            "summary_csv": str(summary_csv),
            "n_summary_rows": len(summary_rows),
        },
    )


def _find_existing_file(candidates: list[Path], label: str) -> Path:
    for path in candidates:
        if path.is_file():
            return path
    raise FileNotFoundError(f"Missing required {label}; checked: {[str(p) for p in candidates]}")


def _resolve_canonical_m3_csv(m4_dir: Path, pbl_score: Path, seed: int = 0) -> Path:
    """Resolve canonical un-gated M3 alarm CSV; NEVER fall back to ROI-gated M3+ROI files."""
    return _find_existing_file(
        [
            m4_dir / f"alarm_m3_s{seed}.csv",
            m4_dir / "alarm_m3.csv",
            pbl_score / "out" / f"alarm_e2-p25-s{seed}.csv",
            pbl_score / f"alarm_e2-p25-s{seed}.csv",
        ],
        "canonical M3 alarm CSV",
    )


def _run_post_analysis(ctx: dict[str, Any]) -> None:
    import pandas as pd

    classify_cases = _load_callable("tsum.eval.error_taxonomy", "classify_error_and_success_cases")
    plot_cases = _load_callable("tsum.eval.case_plots", "plot_error_cases")
    export_bundle = _load_callable("tsum.webapp_export", "export_webapp_bundle")

    _ensure_src_on_path()
    from tsum.schema import T_CROSS_MAIN_MIN

    tsum_root: Path = ctx["tsum_root"]
    paths = ctx["paths"]
    sehyun_dir: Path = paths["sehyun_dir"]
    pbl_score = sehyun_dir.parent
    val_shard = paths["cache_root"] / "val"
    eval_val_dir = tsum_root / "eval" / "val"
    m4_dir = eval_val_dir / "m4"

    freeze_path = tsum_root / "eval" / "val_freeze_summary.json"
    if not freeze_path.is_file():
        raise FileNotFoundError(f"Missing val_freeze_summary.json (run val_freeze first): {freeze_path}")
    lock_data, _ = _validate_dev_selection_lock(tsum_root / "eval" / "dev_selection_lock.json")
    selected_m6 = lock_data["selected_m6"]

    m1_csv = _find_existing_file(
        [
            m4_dir / "alarm_m1.csv",
            pbl_score / "out" / "alarm_rule_baseline.csv",
            pbl_score / "alarm_rule_baseline.csv",
            pbl_score / "out" / "baseline" / "alarm.csv",
            pbl_score / "sehyun_1202" / "alarm_baseline.csv",
        ],
        "M1 baseline alarm CSV",
    )
    m3_csv = _resolve_canonical_m3_csv(m4_dir, pbl_score, seed=0)

    m5_prob = _normalize_prob_df(pd.read_parquet(eval_val_dir / "val_m5_prob.parquet"), "prob")
    m5_alarm = _read_table(eval_val_dir / "val_m5_alarm.csv")
    m6_prob = _normalize_prob_df(pd.read_parquet(eval_val_dir / "val_m6_prob.parquet"), "prob")
    m6_alarm = _read_table(eval_val_dir / "val_m6_alarm.csv")
    for df in (m5_prob, m5_alarm, m6_prob, m6_alarm):
        df["seq_id"] = df["seq_id"].map(_normalize_id)
        df["track_id"] = df["track_id"].map(_normalize_id)
        df["timestep"] = pd.to_numeric(df["timestep"], errors="raise").astype("int64")

    post_dir = tsum_root / "eval" / "post_analysis"
    val_labels = sehyun_dir / "labels_v0.3.1.csv"
    val_hardneg = _nfc_path(sehyun_dir, "어려운음성목록.csv")
    val_excludes = _val_exclude_paths(sehyun_dir, tsum_root)

    tax_path, cases_path = classify_cases(
        val_shard,
        val_labels,
        val_hardneg,
        m3_csv,
        eval_val_dir / "val_m6_alarm.csv",
        eval_val_dir / "val_m6_prob.parquet",
        post_dir / "tables",
        exclude_csvs=val_excludes,
        t_cross_min=T_CROSS_MAIN_MIN,
        exclude_fragments=True,
    )

    model_preds = {
        "M1": _read_table(m1_csv),
        "M3": _read_table(m3_csv),
        "M5": m5_prob.merge(
            m5_alarm[["seq_id", "track_id", "timestep", "alarm"]],
            on=["seq_id", "track_id", "timestep"],
            how="left",
            validate="one_to_one",
        ),
        "M6": m6_prob.merge(
            m6_alarm[["seq_id", "track_id", "timestep", "alarm"]],
            on=["seq_id", "track_id", "timestep"],
            how="left",
            validate="one_to_one",
        ),
    }
    raw_thresholds = {
        "M5": {
            "high_recall": _get_locked_threshold(lock_data, "m5", "op_high_recall"),
            "balanced": _get_locked_threshold(lock_data, "m5", "op_balanced"),
        },
        "M6": {
            "high_recall": _get_locked_threshold(lock_data, selected_m6, "op_high_recall"),
            "balanced": _get_locked_threshold(lock_data, selected_m6, "op_balanced"),
        },
    }
    case_pngs = plot_cases(
        cases_path,
        val_shard,
        model_preds,
        post_dir / "figures" / "cases",
        max_per_category=3,
        thresholds=raw_thresholds,
    )

    raw_cals = lock_data.get("platt_calibrators") or {}
    webapp_cals: dict[str, dict[str, float]] = {}
    if "m5" in raw_cals:
        webapp_cals["M5"] = raw_cals["m5"]
    if selected_m6 in raw_cals:
        webapp_cals["M6"] = raw_cals[selected_m6]

    export_bundle(
        val_shard,
        val_labels,
        val_hardneg,
        model_preds,
        tsum_root / "webapp_bundle" / "webapp_bundle.json",
        require_preds=True,
        model_info={
            "M1": {"label": "M1 (Rule Baseline)"},
            "M3": {"label": "M3 (PBL E2 + Rule)"},
            "M5": {
                "label": "M5 (Past-Only LGBM)",
                "threshold": raw_thresholds["M5"]["high_recall"],
                "thresholds": raw_thresholds["M5"],
            },
            "M6": {
                "label": f"M6 ({selected_m6})",
                "threshold": raw_thresholds["M6"]["high_recall"],
                "thresholds": raw_thresholds["M6"],
            },
        },
        platt_calibrators=webapp_cals or None,
    )

    results_dir: Path | None = ctx.get("results_dir")
    if results_dir is not None:
        _sync_files([Path(tax_path), Path(cases_path)], results_dir / "tables")
        _sync_files([Path(p) for p in case_pngs], results_dir / "figures" / "cases")


STAGE_HANDLERS: dict[str, Callable[[dict[str, Any]], None]] = {
    "labels": _run_labels,
    "m4_past": _run_m4_past,
    "e2_m6a": _run_e2_m6a,
    "train_lgbm_dev": _run_train_lgbm_dev,
    "val_freeze": _run_val_freeze,
    "post_analysis": _run_post_analysis,
}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Sequential T-SUM pipeline runner and safety guardrails.")
    parser.add_argument("--stage", required=True, choices=[*STAGES, "all"])
    parser.add_argument("--config", type=Path, default=REPO_ROOT / "configs" / "default.yaml")
    parser.add_argument("--tsum-root", type=Path, default=None)
    parser.add_argument("--results-dir", type=Path, default=REPO_ROOT / "results")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--skip-extract-if-exists", action="store_true")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--dev-m3-recall", type=float, default=None)
    args = parser.parse_args(argv)

    try:
        cfg_path = args.config.expanduser().resolve()
        cfg_bytes = cfg_path.read_bytes()
        cfg = yaml.safe_load(cfg_bytes)
        if not isinstance(cfg, dict) or "pbl" not in cfg or "tsum_data_root" not in cfg:
            raise ValueError(f"Invalid config file (requires 'pbl' and 'tsum_data_root'): {cfg_path}")
        tsum_root = _assert_not_protected_tsum_root(
            args.tsum_root if args.tsum_root is not None else cfg["tsum_data_root"], cfg
        )
        selected = STAGES if args.stage == "all" else (args.stage,)
        if args.dry_run:
            for name in selected:
                print(f"STAGE:{name}")
            return 0

        if "val_freeze" in selected:
            freeze_marker = tsum_root / "eval" / "val_freeze_summary.json"
            if freeze_marker.exists():
                raise RuntimeError(
                    f"val_freeze already executed: {freeze_marker}. Remove it manually only if intentionally resetting."
                )
            if "train_lgbm_dev" not in selected:
                _validate_dev_selection_lock(tsum_root / "eval" / "dev_selection_lock.json")

        lock_fh = _acquire_pipeline_lock(tsum_root, args.stage)
    except Exception as exc:
        print(f"Pipeline preflight failed: {exc}", file=sys.stderr)
        return 1

    paths = _resolve_paths(cfg, tsum_root)
    git_commit, git_dirty = _git_info()
    run_id = f"{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')}_{args.stage}_{os.getpid()}"
    manifest_path = tsum_root / "runs" / run_id / "manifest.json"
    manifest: dict[str, Any] = {
        "run_id": run_id,
        "timestamp_utc": _utc_now_iso(),
        "finished_utc": None,
        "status": "running",
        "git_commit": git_commit,
        "git_dirty": git_dirty,
        "config_path": str(cfg_path),
        "config_sha256": hashlib.sha256(cfg_bytes).hexdigest(),
        "resolved_config": paths["resolved_cfg"],
        "tsum_root": str(tsum_root),
        "requested_stage": args.stage,
        "stages": [],
        "lock_sha256": None,
        "error": None,
    }
    ctx: dict[str, Any] = {
        "cfg": cfg,
        "paths": paths,
        "tsum_root": tsum_root,
        "results_dir": args.results_dir.expanduser().resolve() if args.results_dir is not None else None,
        "skip_extract_if_exists": bool(args.skip_extract_if_exists),
        "device": args.device,
        "dev_m3_recall": args.dev_m3_recall,
        "lock_sha256": None,
    }

    rc = 0
    try:
        _atomic_write_json(manifest_path, manifest)
        for stage_name in selected:
            entry: dict[str, Any] = {
                "name": stage_name,
                "status": "running",
                "started_utc": _utc_now_iso(),
                "finished_utc": None,
                "error": None,
            }
            manifest["stages"].append(entry)
            _atomic_write_json(manifest_path, manifest)
            try:
                if stage_name in GPU_STAGES:
                    _check_gpu_idle()
                STAGE_HANDLERS[stage_name](ctx)
                entry["status"] = "completed"
                entry["finished_utc"] = _utc_now_iso()
                if ctx.get("lock_sha256") is not None:
                    manifest["lock_sha256"] = ctx["lock_sha256"]
                _atomic_write_json(manifest_path, manifest)
            except Exception as exc:
                err = f"{type(exc).__name__}: {exc}"
                entry["status"] = "failed"
                entry["finished_utc"] = _utc_now_iso()
                entry["error"] = err
                manifest["status"] = "failed"
                manifest["error"] = err
                print(f"Stage '{stage_name}' failed: {err}", file=sys.stderr)
                rc = 1
                break
        else:
            manifest["status"] = "completed"
    finally:
        if manifest["status"] == "running":
            manifest["status"] = "failed"
        manifest["finished_utc"] = _utc_now_iso()
        try:
            _atomic_write_json(manifest_path, manifest)
        finally:
            _release_pipeline_lock(lock_fh)
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
