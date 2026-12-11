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
    resolved_cfg = dict(cfg)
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
    if not lock_path.is_file():
        raise FileNotFoundError(f"Missing required dev_selection_lock.json: {lock_path}")
    raw = lock_path.read_bytes()
    sha = hashlib.sha256(raw).hexdigest()
    data = json.loads(raw.decode("utf-8"))
    if not isinstance(data, dict) or data.get("selected_m6") not in {"m6a", "m6b"}:
        raise ValueError(f"Invalid dev_selection_lock.json (missing valid 'selected_m6'): {lock_path}")
    if "target_high_recall" in data:
        val = data["target_high_recall"]
        if isinstance(val, bool) or not isinstance(val, (int, float)) or not math.isfinite(float(val)):
            raise ValueError(f"Invalid target_high_recall in {lock_path}: {val!r}")
        if not (0.80 <= float(val) <= 1.0):
            raise ValueError(f"target_high_recall out of [0.80, 1.0] in {lock_path}: {val!r}")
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

    e2_base = e2_df.reset_index(drop=True)
    drop_cols = [c for c in past_df.columns if c in e2_base.columns and c not in key_cols]
    past_trimmed = past_df.drop(columns=drop_cols)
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


def _build_roi_index(shard_dir: Path) -> Any:
    import numpy as np

    _ensure_src_on_path()
    from tsum.schema import OBS_STEPS, roi_mask

    # shortcut: Track 2 병합 시 index_rows 컬럼 규약 (row, tc, slot) vs (row, t0, slot) 확인
    rel_xy = np.load(shard_dir / "rel_xy.npy", mmap_mode="r")
    valid = np.load(shard_dir / "valid.npy", mmap_mode="r")
    agent_meta = np.load(shard_dir / "agent_meta.npy", mmap_mode="r")
    n_seq, n_slots, n_steps, _ = rel_xy.shape
    rows_out: list[np.ndarray] = []
    tcs_out: list[np.ndarray] = []
    slots_out: list[np.ndarray] = []

    non_frag = agent_meta[..., 1] != 0
    for tc in range(OBS_STEPS - 1, n_steps):
        obs_count = np.asarray(valid[:, :, tc - OBS_STEPS + 1 : tc + 1], dtype=np.int16).sum(axis=2)
        in_roi = roi_mask(rel_xy[:, :, tc, 0], rel_xy[:, :, tc, 1], valid[:, :, tc])
        mask = non_frag & (obs_count >= 10) & in_roi
        r_idx, s_idx = np.nonzero(mask)
        if len(r_idx):
            rows_out.append(r_idx.astype(np.int64))
            tcs_out.append(np.full(len(r_idx), tc, dtype=np.int64))
            slots_out.append(s_idx.astype(np.int64))
    if not rows_out:
        return np.zeros((0, 3), dtype=np.int64)
    return np.column_stack([np.concatenate(rows_out), np.concatenate(tcs_out), np.concatenate(slots_out)])


def _get_locked_threshold(lock_data: dict[str, Any], model_key: str, op_key: str = "op_high_recall") -> float:
    # shortcut: Track 4 병합 시 dev_selection_lock.json 임계값 키 이름 확정 확인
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


def _val_exclude_paths(sehyun_dir: Path, tsum_root: Path) -> list[Path]:
    excl_dir = _nfc_path(sehyun_dir, "채점제외목록")
    cand = [
        _nfc_path(excl_dir, "t_cross_44미만.csv"),
        _nfc_path(excl_dir, "track_fragment_라벨분.csv"),
    ]
    paths = [p for p in cand if p.is_file()]
    if paths:
        return paths
    fallback = tsum_root / "labels" / "val" / "excludes"
    return [
        p
        for p in (
            _nfc_path(fallback, "t_cross_44미만.csv"),
            _nfc_path(fallback, "track_fragment_라벨분.csv"),
        )
        if p.is_file()
    ]


def _build_val_eval_keys(paths: dict[str, Any], fallback_df: Any | None = None) -> Any:
    import numpy as np
    import pandas as pd

    _ensure_src_on_path()
    from tsum.schema import KEY_COLS, OBS_STEPS

    # shortcut: Track 4/PBL val 평가 창 인덱스(5,236,156행) 포맷 병합 시 최종 대조
    val_shard = paths["cache_root"] / "val"
    index_npy = paths["val_alarm_dir"] / "index.npy"
    if index_npy.is_file() and (val_shard / "seq_ids.parquet").is_file():
        idx = np.load(index_npy, mmap_mode="r")
        seq_df = pd.read_parquet(val_shard / "seq_ids.parquet")
        trk_df = pd.read_parquet(val_shard / "track_ids.parquet")
        agent_meta = np.load(val_shard / "agent_meta.npy", mmap_mode="r")
        row_to_seq = dict(zip(seq_df["row"].astype(int), seq_df["seq_id"].map(_normalize_id)))
        rs_to_tid = {
            (int(r), int(s)): _normalize_id(t)
            for r, s, t in zip(trk_df["row"], trk_df["slot"], trk_df["track_id"])
        }
        r_arr = np.asarray(idx[:, 0], dtype=np.int64)
        t_arr = np.asarray(idx[:, 1], dtype=np.int64)
        s_arr = np.asarray(idx[:, 2], dtype=np.int64)
        keep = agent_meta[r_arr, s_arr, 1] != 0
        # PBL index.npy stores either window start t0 or decision frame tc; ensure tc >= OBS_STEPS - 1 if needed.
        if int(t_arr.min(initial=0)) == 0:
            t_arr = t_arr + (OBS_STEPS - 1)
        rows = [
            (row_to_seq[int(r)], rs_to_tid[(int(r), int(s))], int(t))
            for r, t, s in zip(r_arr[keep].tolist(), t_arr[keep].tolist(), s_arr[keep].tolist())
        ]
        return pd.DataFrame(rows, columns=list(KEY_COLS))
    if fallback_df is not None:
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
    sehyun_dir: Path = paths["sehyun_dir"]
    av2_root: Path = paths["av2_root"]
    cache_root: Path = paths["cache_root"]

    labels_dir = tsum_root / "labels"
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
        )

    extract_split_labels(av2_root / "train", labels_dir / "train", sehyun_dir)
    splits_dir = labels_dir / "splits"
    split_out = build_train_fit_dev_splits(cache_root, labels_dir / "train", splits_dir)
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

    run_m4_and_roi_ablations(resolved_cfg, split=cfg["split"]["val_split"], out_dir=tsum_root / "eval" / "val" / "m4")

    past_dir = tsum_root / "features" / "past"
    past_dir.mkdir(parents=True, exist_ok=True)
    shards = [f"train-{p}" for p in [*cfg["split"]["fit_prefixes"], *cfg["split"]["dev_prefixes"]]]
    shards.append(cfg["split"]["val_split"])
    for shard in shards:
        shard_dir = cache_root / shard
        roi_index = _build_roi_index(shard_dir)
        build_past_feature_table(shard_dir, roi_index, past_dir / f"features_past_{shard}.parquet")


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
    past_dir = tsum_root / "features" / "past"
    e2_dir = tsum_root / "features" / "e2"
    e2_dir.mkdir(parents=True, exist_ok=True)

    fit_shards = [f"train-{p}" for p in cfg["split"]["fit_prefixes"]]
    dev_shards = [f"train-{p}" for p in cfg["split"]["dev_prefixes"]]
    val_shards = [cfg["split"]["val_split"]]

    merged_parts: dict[str, tuple[list[pd.DataFrame], list[np.ndarray]]] = {
        "fit": ([], []),
        "dev": ([], []),
        "val": ([], []),
    }
    shard_to_group = {
        **{s: "fit" for s in fit_shards},
        **{s: "dev" for s in dev_shards},
        **{s: "val" for s in val_shards},
    }
    for shard, grp in shard_to_group.items():
        roi_index = _build_roi_index(cache_root / shard)
        e2_pq, emb_npy = extract_e2(resolved_cfg, shard, roi_index, e2_dir, device=ctx["device"])
        past_df = pd.read_parquet(past_dir / f"features_past_{shard}.parquet")
        e2_df = pd.read_parquet(e2_pq)
        emb = np.load(emb_npy)
        merged_df, aligned_emb = _merge_past_e2_preserve_emb(past_df, e2_df, emb)
        merged_parts[grp][0].append(merged_df)
        merged_parts[grp][1].append(aligned_emb)
        gc.collect()
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except ImportError:
            pass

    fit_df = pd.concat(merged_parts["fit"][0], ignore_index=True)
    fit_emb = np.concatenate(merged_parts["fit"][1], axis=0).astype(np.float16, copy=False)
    dev_df = pd.concat(merged_parts["dev"][0], ignore_index=True)
    dev_emb = np.concatenate(merged_parts["dev"][1], axis=0).astype(np.float16, copy=False)
    val_df = pd.concat(merged_parts["val"][0], ignore_index=True)
    val_emb = np.concatenate(merged_parts["val"][1], axis=0).astype(np.float16, copy=False)

    fit_seqs = set(fit_df["seq_id"].map(_normalize_id))
    dev_seqs = set(dev_df["seq_id"].map(_normalize_id))
    val_seqs = set(val_df["seq_id"].map(_normalize_id))
    if not (fit_seqs.isdisjoint(dev_seqs) and fit_seqs.isdisjoint(val_seqs) and dev_seqs.isdisjoint(val_seqs)):
        raise ValueError("Scenario leakage detected across fit/dev/val feature tables")

    merged_dir = tsum_root / "features" / "merged"
    merged_dir.mkdir(parents=True, exist_ok=True)
    fit_df.to_parquet(merged_dir / "fit_features.parquet", index=False)
    dev_df.to_parquet(merged_dir / "dev_features.parquet", index=False)
    val_df.to_parquet(merged_dir / "val_features.parquet", index=False)

    train_m6a(
        fit_df,
        fit_emb,
        tsum_root / "labels" / "splits" / "labels_fit.csv",
        dev_df,
        dev_emb,
        val_df,
        val_emb,
        tsum_root / "runs" / "m6a",
        seeds=tuple(int(s) for s in cfg["eval"]["seeds"]),
        n_folds=int(cfg["eval"]["n_folds"]),
    )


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
    m6a_dir = tsum_root / "runs" / "m6a"

    fit_base = pd.read_parquet(merged_dir / "fit_features.parquet")
    dev_base = pd.read_parquet(merged_dir / "dev_features.parquet")
    val_base = pd.read_parquet(merged_dir / "val_features.parquet")
    fit_df = _join_m6a_prob(fit_base, pd.read_parquet(m6a_dir / "oof_fit.parquet"))
    dev_df = _join_m6a_prob(dev_base, pd.read_parquet(m6a_dir / "pred_dev.parquet"))
    val_df = _join_m6a_prob(val_base, pd.read_parquet(m6a_dir / "pred_val.parquet"))

    seeds = tuple(int(s) for s in cfg["eval"]["seeds"])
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
        train_m5, seeds, fit_df, labels_fit, hardneg_fit, dev_df, val_df, tsum_root / "runs" / "m5", {}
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
        {"include_m6a_oof": True},
    )
    _run_seed_averaged_lgbm(
        train_m6b,
        seeds,
        fit_df,
        labels_fit,
        hardneg_fit,
        dev_df,
        val_df,
        tsum_root / "runs" / "m6b_no_oof",
        {"include_m6a_oof": False},
    )

    if ctx["dev_m3_recall"] is not None:
        dev_m3_recall = float(ctx["dev_m3_recall"])
    else:
        m3_dev_csv = tsum_root / "eval" / "dev" / "alarm_m3_dev.csv"
        if not m3_dev_csv.is_file():
            raise RuntimeError(
                f"Missing dev_m3_recall: supply --dev-m3-recall or create {m3_dev_csv}"
            )
        m3_score = score_alarm_table(labels_dev, _read_table(m3_dev_csv), dev_excludes, hardneg_dev, sehyun_dir)
        dev_m3_recall = float(m3_score["event"]["recall"])
    if not math.isfinite(dev_m3_recall) or not (0.0 <= dev_m3_recall <= 1.0):
        raise ValueError(f"Invalid dev_m3_recall: {dev_m3_recall!r}")

    m6a_dev_df = _normalize_prob_df(pd.read_parquet(m6a_dir / "pred_dev.parquet"), target_col="prob")
    select_m6(
        {
            "m5": pd.read_parquet(m5_dev_pq),
            "m6a": m6a_dev_df,
            "m6b": pd.read_parquet(m6b_dev_pq),
        },
        dev_m3_recall=dev_m3_recall,
        labels_csv=labels_dev,
        exclude_csvs=dev_excludes,
        hardneg_csv=hardneg_dev,
        sehyun_dir=sehyun_dir,
        out_json=tsum_root / "eval" / "dev_selection_lock.json",
    )


def _run_val_freeze(ctx: dict[str, Any]) -> None:
    import pandas as pd

    score_alarm_table = _load_callable("tsum.eval.metrics_adapter", "score_alarm_table")
    compute_pr_curve = _load_callable("tsum.eval.pr_curve", "compute_episode_pr_curve")
    gen_tables_figs = _load_callable("tsum.eval.operating_point", "generate_final_tables_and_figures")

    tsum_root: Path = ctx["tsum_root"]
    paths = ctx["paths"]
    sehyun_dir: Path = paths["sehyun_dir"]
    eval_val_dir = tsum_root / "eval" / "val"
    eval_val_dir.mkdir(parents=True, exist_ok=True)

    lock_path = tsum_root / "eval" / "dev_selection_lock.json"
    lock_data, lock_sha = _validate_dev_selection_lock(lock_path)
    ctx["lock_sha256"] = lock_sha
    selected_m6 = lock_data["selected_m6"]

    thr_m5 = _get_locked_threshold(lock_data, "m5", "op_high_recall")
    thr_m6 = _get_locked_threshold(lock_data, selected_m6, "op_high_recall")

    m5_raw = _normalize_prob_df(pd.read_parquet(tsum_root / "runs" / "m5" / "pred_val_mean.parquet"), "prob")
    m6_src = (
        tsum_root / "runs" / "m6a" / "pred_val.parquet"
        if selected_m6 == "m6a"
        else tsum_root / "runs" / "m6b" / "pred_val_mean.parquet"
    )
    m6_raw = _normalize_prob_df(pd.read_parquet(m6_src), "prob")

    ref_keys = _build_val_eval_keys(paths, fallback_df=m6_raw)
    m5_full = _pad_predictions_to_eval_frames(m5_raw, ref_keys, prob_col="prob", threshold=thr_m5)
    m6_full = _pad_predictions_to_eval_frames(m6_raw, ref_keys, prob_col="prob", threshold=thr_m6)

    m5_alarm_csv = eval_val_dir / "val_m5_alarm.csv"
    m6_alarm_csv = eval_val_dir / "val_m6_alarm.csv"
    m6_prob_pq = eval_val_dir / "val_m6_prob.parquet"
    m5_prob_pq = eval_val_dir / "val_m5_prob.parquet"
    m5_full[["seq_id", "track_id", "timestep", "alarm"]].to_csv(m5_alarm_csv, index=False)
    m6_full[["seq_id", "track_id", "timestep", "alarm"]].to_csv(m6_alarm_csv, index=False)
    m5_full[["seq_id", "track_id", "timestep", "prob"]].to_parquet(m5_prob_pq, index=False)
    m6_full[["seq_id", "track_id", "timestep", "prob"]].to_parquet(m6_prob_pq, index=False)

    val_labels = sehyun_dir / "labels_v0.3.1.csv"
    val_hardneg = _nfc_path(sehyun_dir, "어려운음성목록.csv")
    val_excludes = _val_exclude_paths(sehyun_dir, tsum_root)

    curves: dict[str, Any] = {}
    summary_rows: list[dict[str, Any]] = []
    for name, df_full in (("m5", m5_full), (selected_m6, m6_full)):
        res = score_alarm_table(val_labels, df_full[["seq_id", "track_id", "timestep", "alarm"]], val_excludes, val_hardneg, sehyun_dir)
        curve_df, auc_env, _ = compute_pr_curve(
            val_labels, df_full[["seq_id", "track_id", "timestep", "prob"]], val_excludes, val_hardneg, sehyun_dir
        )
        curves[name] = curve_df
        ev = res.get("event", {})
        lt = res.get("lead_time_s", {})
        summary_rows.append({
            "model": name,
            "subset": "main",
            "event_recall": ev.get("recall"),
            "event_precision": ev.get("precision"),
            "event_n_false_alarm_episodes": ev.get("n_false_alarm_episodes"),
            "lead_mean": lt.get("mean"),
            "pr_auc_env": auc_env,
        })

    summary_csv = eval_val_dir / "val_eval_summary.csv"
    pd.DataFrame(summary_rows).to_csv(summary_csv, index=False)
    gen_tables_figs(summary_csv, curves, eval_val_dir / "tables", eval_val_dir / "figures")
    _atomic_write_json(
        tsum_root / "eval" / "val_freeze_summary.json",
        {
            "frozen_at_utc": _utc_now_iso(),
            "selected_m6": selected_m6,
            "dev_selection_lock_sha256": lock_sha,
            "summary_csv": str(summary_csv),
        },
    )


def _find_existing_file(candidates: list[Path], label: str) -> Path:
    for path in candidates:
        if path.is_file():
            return path
    raise FileNotFoundError(f"Missing required {label}; checked: {[str(p) for p in candidates]}")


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

    freeze_path = tsum_root / "eval" / "val_freeze_summary.json"
    if not freeze_path.is_file():
        raise FileNotFoundError(f"Missing val_freeze_summary.json (run val_freeze first): {freeze_path}")
    lock_data, _ = _validate_dev_selection_lock(tsum_root / "eval" / "dev_selection_lock.json")
    selected_m6 = lock_data["selected_m6"]

    m1_csv = _find_existing_file(
        [
            eval_val_dir / "m4" / "alarm_m1.csv",
            pbl_score / "out" / "baseline" / "alarm.csv",
            pbl_score / "sehyun_1202" / "alarm_baseline.csv",
        ],
        "M1 baseline alarm CSV",
    )
    m3_csv = _find_existing_file(
        [
            eval_val_dir / "m4" / "alarm_m3.csv",
            eval_val_dir / "m4" / "alarm_m3_roi.csv",
            pbl_score / "out" / "e2" / "alarm.csv",
        ],
        "M3 alarm CSV",
    )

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

    _, cases_path = classify_cases(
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
    plot_cases(cases_path, val_shard, model_preds, post_dir / "figures" / "cases", max_per_category=3)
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
            "M5": {"label": "M5 (Past-Only LGBM)", "threshold": _get_locked_threshold(lock_data, "m5", "op_high_recall")},
            "M6": {"label": f"M6 ({selected_m6})", "threshold": _get_locked_threshold(lock_data, selected_m6, "op_high_recall")},
        },
    )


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
    parser.add_argument("--dry-run", action="store_true")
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
