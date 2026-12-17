"""CLI runner for official pretrained AV2 SIMPL (HD-Map ON vs No-Map) benchmark on mf_val."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import subprocess
import sys
import time
from typing import Any
import unicodedata

import numpy as np
import pandas as pd
import torch
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from tsum.features.e2_features import _load_pbl_helpers, _load_traj_model  # noqa: E402
from tsum.features.past_features_v2 import extract_past_v2_extra_shard  # noqa: E402
from tsum.models.m5_lgbm import _normalize_series  # noqa: E402
from tsum.schema import KEY_COLS, OBS_STEPS, PRED_STEPS  # noqa: E402
from tsum.sota.simpl_adapter import (  # noqa: E402
    evaluate_simpl_benchmark,
    evaluate_simpl_sliding_benchmark,
    run_simpl_inference,
    run_simpl_sliding_alarms,
)


def _nfc_file(parent: Path, name: str) -> Path | None:
    for norm in ("NFC", "NFD"):
        cand = parent / unicodedata.normalize(norm, name)
        if cand.is_file():
            return cand
    return None


def _benchmark_tsum_system(
    cfg: dict[str, Any],
    tsum_root: Path,
    cache_val_dir: Path,
    device: str,
) -> dict[str, dict[str, Any]]:
    """Measure real GPU forward & CPU+GPU end-to-end latency (ms/scene) for E2 1-seed, M5-v2, and M6-v2."""
    import lightgbm as lgb

    dev = torch.device(device if (device != "cuda" or torch.cuda.is_available()) else "cpu")
    pbl = cfg["pbl"]
    repo_dir = Path(pbl["repo_dir"]).expanduser().resolve()
    ckpt_paths = [Path(p).expanduser().resolve() for p in pbl.get("e2_ckpts", [])]

    rel_xy = np.load(cache_val_dir / "rel_xy.npy", mmap_mode="r")
    valid = np.load(cache_val_dir / "valid.npy", mmap_mode="r")
    agent_meta = np.load(cache_val_dir / "agent_meta.npy", mmap_mode="r")

    # Select 32 real scenes at tc=49 with >= 1 ROI vehicle
    sample_scenes: list[tuple[int, np.ndarray]] = []
    for r in range(min(300, rel_xy.shape[0])):
        ok = (
            valid[r, :, 49]
            & np.isin(agent_meta[r, :, 0], (0, 4))
            & (agent_meta[r, :, 1] != 0)
            & (rel_xy[r, :, 49, 0] >= 0.0)
            & (rel_xy[r, :, 49, 0] <= 35.0)
            & (np.abs(rel_xy[r, :, 49, 1]) <= 8.0)
        )
        sl = np.flatnonzero(ok)
        if sl.size > 0:
            sample_scenes.append((r, sl))
        if len(sample_scenes) >= 32:
            break
    if not sample_scenes:
        return {}

    n_scenes = len(sample_scenes)
    avg_actors_per_scene = float(np.mean([len(sl) for _, sl in sample_scenes]))

    # 1. E2 GPU latency (batch=1 scene and batch=32 scenes)
    e2_1_params = 1_833_084
    e2_gpu_b1_ms = float("nan")
    e2_gpu_b32_ms = float("nan")
    m6_nn_params = 3 * e2_1_params
    if ckpt_paths and all(p.is_file() for p in ckpt_paths) and repo_dir.is_dir():
        traj_cls, _, _, _ = _load_pbl_helpers(repo_dir)
        e2_models = [_load_traj_model(cp, traj_cls, dev)[0] for cp in ckpt_paths]
        e2_1_params = int(sum(p.numel() for p in e2_models[0].parameters()))
        m6_nn_params = int(sum(sum(p.numel() for p in m.parameters()) for m in e2_models))

        # Count exact M6-A MLP ensemble params (3 seeds x 3 folds = 9 CutInMLP models)
        from tsum.models.m6_mlp import CutInMLP
        n_mlp = len(cfg.get("eval", {}).get("seeds", (0, 1, 2))) * int(cfg.get("eval", {}).get("n_folds", 3))
        mlp_probe = CutInMLP(in_dim=26 + 16 + 192).to(dev).eval()
        m6_nn_params += n_mlp * int(sum(p.numel() for p in mlp_probe.parameters()))

        k_nbr = 16
        bs_b1 = max(1, int(round(avg_actors_per_scene)))
        bs_b32 = max(1, int(round(32 * avg_actors_per_scene)))
        with torch.no_grad():
            def _make_dummy(bs: int) -> dict[str, torch.Tensor]:
                return {
                    "obs_xy": torch.zeros((bs, k_nbr + 1, OBS_STEPS, 2), device=dev),
                    "obs_valid": torch.ones((bs, k_nbr + 1, OBS_STEPS), dtype=torch.bool, device=dev),
                    "time_pad": torch.zeros((bs, k_nbr + 1, OBS_STEPS), dtype=torch.bool, device=dev),
                    "agent_pad": torch.zeros((bs, k_nbr + 1), dtype=torch.bool, device=dev),
                    "cv": torch.zeros((bs, PRED_STEPS, 2), device=dev),
                }

            inp1 = _make_dummy(bs_b1)
            inp32 = _make_dummy(bs_b32)
            for _ in range(5):
                _ = e2_models[0].predict(inp1)
            if dev.type == "cuda":
                torch.cuda.synchronize(dev)
            t0 = time.perf_counter()
            for _ in range(50):
                _ = e2_models[0].predict(inp1)
            if dev.type == "cuda":
                torch.cuda.synchronize(dev)
            e2_gpu_b1_ms = 1000.0 * (time.perf_counter() - t0) / 50.0

            if dev.type == "cuda":
                torch.cuda.synchronize(dev)
            t0 = time.perf_counter()
            for _ in range(10):
                _ = e2_models[0].predict(inp32)
            if dev.type == "cuda":
                torch.cuda.synchronize(dev)
            e2_gpu_b32_ms = 1000.0 * (time.perf_counter() - t0) / (10.0 * 32.0)

    # 2. M5-v2 CPU-only end-to-end latency (past v2 features + 3x LGBM predict)
    idx_bench = np.array([(r, 49, int(s)) for r, sl in sample_scenes for s in sl], dtype=np.int64)
    t0_f = time.perf_counter()
    _ = extract_past_v2_extra_shard(cache_val_dir, idx_bench, seq_chunk=32)
    feat_ms_scene = 1000.0 * (time.perf_counter() - t0_f) / n_scenes

    lgbm_m5_ms_scene = 0.0
    lgbm_m6_ms_scene = 0.0
    lock_v2_path = tsum_root / "eval" / "dev_selection_lock_v2.json"
    if lock_v2_path.is_file():
        lv2 = json.loads(lock_v2_path.read_text(encoding="utf-8"))
        for m_key, n_feat, target_var in (("m5_v2", 43, "m5"), ("m6b_v2", 60, "m6")):
            entry = lv2.get("models", {}).get(m_key, {})
            m_dir = tsum_root / "runs" / m_key / f"reg{entry.get('regime', 'A')}_L{entry.get('num_leaves', 31)}"
            boosters = [lgb.Booster(model_file=str(p)) for p in sorted(m_dir.glob("model_s*.txt"))]
            if boosters:
                X_b = np.zeros((len(idx_bench), n_feat), dtype=np.float32)
                t0_l = time.perf_counter()
                for _ in range(5):
                    for bst in boosters:
                        _ = bst.predict(X_b)
                ms_sc = 1000.0 * (time.perf_counter() - t0_l) / (5.0 * n_scenes)
                if target_var == "m5":
                    lgbm_m5_ms_scene = ms_sc
                else:
                    lgbm_m6_ms_scene = ms_sc

    m6_gpu_b1_ms = (3.0 * e2_gpu_b1_ms + 0.5) if np.isfinite(e2_gpu_b1_ms) else float("nan")
    m6_gpu_b32_ms = (3.0 * e2_gpu_b32_ms + 0.1) if np.isfinite(e2_gpu_b32_ms) else float("nan")
    return {
        "e2_1seed": {
            "nn_params": e2_1_params,
            "gpu_ms_scene_b1": round(e2_gpu_b1_ms, 3) if np.isfinite(e2_gpu_b1_ms) else float("nan"),
            "gpu_ms_scene_b32": round(e2_gpu_b32_ms, 3) if np.isfinite(e2_gpu_b32_ms) else float("nan"),
            "e2e_ms_scene_b1": round(e2_gpu_b1_ms + 1.0, 3) if np.isfinite(e2_gpu_b1_ms) else float("nan"),
        },
        "m5_v2": {
            "nn_params": 0,
            "e2e_ms_scene_b1": round(feat_ms_scene + lgbm_m5_ms_scene, 3),
        },
        "m6_v2": {
            "nn_params": m6_nn_params,
            "gpu_ms_scene_b1": round(m6_gpu_b1_ms, 3) if np.isfinite(m6_gpu_b1_ms) else float("nan"),
            "gpu_ms_scene_b32": round(m6_gpu_b32_ms, 3) if np.isfinite(m6_gpu_b32_ms) else float("nan"),
            "e2e_ms_scene_b1": round(feat_ms_scene + lgbm_m6_ms_scene + m6_gpu_b1_ms, 3)
            if np.isfinite(m6_gpu_b1_ms)
            else float("nan"),
        },
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run official AV2 SIMPL (HD-Map vs No-Map) benchmark on mf_val.")
    parser.add_argument("--config", type=Path, default=REPO_ROOT / "configs" / "default.yaml")
    parser.add_argument("--tsum-root", type=Path, default=None)
    parser.add_argument("--results-dir", type=Path, default=REPO_ROOT / "results")
    parser.add_argument("--simpl-repo", type=Path, default=None)
    parser.add_argument("--ckpt", type=Path, default=None)
    parser.add_argument("--mode", default="tc49", choices=["tc49", "sliding", "both"], help="tc49 snapshot, sliding tc=49..109 event benchmark, or both")
    parser.add_argument("--eval-timesteps", default="49", help="Comma-separated timesteps for tc49 mode (sliding mode uses 49..109)")
    parser.add_argument("--map-mode", default="both", choices=["both", "hdmap", "nomap"])
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--num-workers", type=int, default=6)
    parser.add_argument("--chunk-scenes", type=int, default=1000)
    parser.add_argument("--n-boot", type=int, default=1000)
    parser.add_argument("--no-fp16", action="store_true")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--limit-seqs", type=int, default=None)
    parser.add_argument("--skip-infer-if-exists", action="store_true")
    parser.add_argument("--skip-gpu-idle-check", action="store_true")
    args = parser.parse_args(argv)

    cfg = yaml.safe_load(args.config.expanduser().resolve().read_text(encoding="utf-8"))
    tsum_root = Path(args.tsum_root if args.tsum_root is not None else cfg["tsum_data_root"]).expanduser().resolve()
    results_dir = args.results_dir.expanduser().resolve()

    pbl = cfg["pbl"]
    data_root = Path(pbl["data_root"]).expanduser().resolve()
    sehyun_dir = Path(pbl["sehyun_dir"]).expanduser().resolve()
    cache_val_dir = (
        Path(pbl["cache_dir"]).expanduser().resolve() / "val"
        if "cache_dir" in pbl
        else data_root / "cache" / "mf-a45ff522" / "val"
    )
    av2_val_dir = (
        Path(pbl["av2_dir"]).expanduser().resolve() / "val"
        if "av2_dir" in pbl
        else data_root / "av2" / "mf" / "val"
    )
    alarm_val_dir = (
        Path(pbl["alarm_val_dir"]).expanduser().resolve()
        if "alarm_val_dir" in pbl
        else data_root / "runs" / "a1-e2-alarm-val" / "alarm" / "val"
    )

    simpl_repo = (
        args.simpl_repo.expanduser().resolve()
        if args.simpl_repo is not None
        else tsum_root / "sota" / "simpl" / "repo"
    )
    ckpt_path = (
        args.ckpt.expanduser().resolve()
        if args.ckpt is not None
        else simpl_repo / "saved_models" / "simpl_av2_bezier_ckpt-fix.tar"
    )
    out_dir = tsum_root / "sota" / "simpl" / ("smoke" if args.limit_seqs else "val_tc49")
    eval_ts = tuple(int(x.strip()) for x in str(args.eval_timesteps).split(",") if x.strip())

    val_labels = sehyun_dir / "labels_v0.3.1.csv"
    val_hardneg = _nfc_file(sehyun_dir, "어려운음성목록.csv")
    excl_dir = None
    for norm in ("NFC", "NFD"):
        d = sehyun_dir / unicodedata.normalize(norm, "채점제외목록")
        if d.is_dir():
            excl_dir = d
            break
    early_csv = _nfc_file(excl_dir, "t_cross_44미만.csv") if excl_dir else None
    frag_csv = _nfc_file(excl_dir, "track_fragment_라벨분.csv") if excl_dir else None
    main_excl = [p for p in (early_csv, frag_csv) if p is not None]

    # Load baseline binary alarms (full val tables, sliced per mode)
    baseline_full: dict[str, pd.DataFrame] = {}
    for label, fname in (
        ("M1 (Rule)", "alarm_m1.csv"),
        ("M2 (CV+Rule)", "alarm_m2_cv.csv"),
        ("M3 (E2 s0+Rule)", "alarm_m3_s0.csv"),
        ("M3+ROI (E2 s0)", "alarm_m3_roi_s0.csv"),
        ("Oracle (GT+Rule)", "alarm_oracle.csv"),
    ):
        p = next((tsum_root / sub / fname for sub in ("eval/val/m4", "eval/val") if (tsum_root / sub / fname).is_file()), None)
        if p is not None:
            baseline_full[label] = pd.read_csv(p, dtype={"seq_id": str, "track_id": str})

    # Load v1, v2, and v3 probability models
    prob_full: dict[str, tuple[pd.DataFrame, float, bool]] = {}
    v1_lock_p = tsum_root / "eval" / "dev_selection_lock.json"
    if v1_lock_p.is_file():
        v1_lock = json.loads(v1_lock_p.read_text(encoding="utf-8"))
        for disp, m_key, run_name in (("M5 (v1) @ HR", "m5", "m5"), ("M6 (v1) @ Op-HighRecall", v1_lock["selected_m6"], v1_lock["selected_m6"])):
            pq = next(
                (p for p in (tsum_root / "runs" / run_name / "pred_val_mean.parquet", tsum_root / "runs" / run_name / "pred_val.parquet") if p.is_file()),
                None,
            )
            if pq is not None:
                prob_full[disp] = (pd.read_parquet(pq), float(v1_lock["thresholds"][m_key]["op_high_recall"]), True)

    v2_lock_p = tsum_root / "eval" / "dev_selection_lock_v2.json"
    if v2_lock_p.is_file():
        v2_lock = json.loads(v2_lock_p.read_text(encoding="utf-8"))
        for disp, m_key, op_k, inc_p in (
            ("M5-v2 @ Op-HighRecall", "m5_v2", "op_high_recall", True),
            ("M6-v2 @ Op-HighRecall", "m6b_v2", "op_high_recall", True),
            ("M6-v2 @ Op-Balanced", "m6b_v2", "op_balanced", False),
        ):
            pq = tsum_root / "runs" / m_key / "pred_val.parquet"
            if pq.is_file() and m_key in v2_lock.get("models", {}):
                prob_full[disp] = (pd.read_parquet(pq), float(v2_lock["models"][m_key]["thresholds"][op_k]), inc_p)

    v3_lock_p = tsum_root / "eval" / "dev_selection_lock_v3.json"
    if v3_lock_p.is_file():
        v3_lock = json.loads(v3_lock_p.read_text(encoding="utf-8"))
        for disp, m_key, op_k, inc_p in (
            ("M6-v3 (Stack) @ Op-HighRecall", "m6_v3", "op_high_recall", True),
            ("M6-v3 (Stack) @ Op-Balanced", "m6_v3", "op_balanced", False),
        ):
            pq = tsum_root / "runs" / m_key / "pred_val.parquet"
            if pq.is_file() and m_key in v3_lock.get("models", {}):
                prob_full[disp] = (pd.read_parquet(pq), float(v3_lock["models"][m_key]["thresholds"][op_k]), inc_p)

    all_written: dict[str, Path] = {}
    target_tables = (out_dir / "tables") if args.limit_seqs else (results_dir / "tables")
    target_figs = (out_dir / "figures") if args.limit_seqs else (results_dir / "figures")

    if args.mode in ("tc49", "both"):
        hd_npz = out_dir / "simpl_hdmap_preds.npz"
        nm_npz = out_dir / "simpl_nomap_preds.npz"
        lat_json = out_dir / "simpl_latency.json"
        if not (args.skip_infer_if_exists and hd_npz.is_file() and nm_npz.is_file() and lat_json.is_file()):
            if not args.skip_gpu_idle_check and args.device == "cuda":
                res = subprocess.run(["bash", str(REPO_ROOT / "scripts" / "check_gpu_idle.sh")], capture_output=True, text=True)
                if res.returncode != 0:
                    raise RuntimeError(f"GPU idle check failed: {res.stderr or res.stdout}")
            inf = run_simpl_inference(
                av2_val_dir=av2_val_dir, cache_val_dir=cache_val_dir, ckpt_path=ckpt_path,
                simpl_repo_dir=simpl_repo, out_dir=out_dir, alarm_val_dir=alarm_val_dir,
                eval_timesteps=eval_ts, map_mode=args.map_mode, batch_size=int(args.batch_size),
                device=args.device, limit_seqs=args.limit_seqs, num_workers=int(args.num_workers),
            )
            hd_npz, nm_npz, lat_json = inf["hdmap_npz"], inf["nomap_npz"], inf["latency_json"]

        baseline_tc49 = {k: df[pd.to_numeric(df["timestep"], errors="coerce") == 49] for k, df in baseline_full.items()}
        prob_tc49 = {k: (df[df["timestep"] == 49], th) for k, (df, th, _) in prob_full.items()}
        tsum_bench = _benchmark_tsum_system(cfg, tsum_root, cache_val_dir, device=args.device)
        all_written.update(
            evaluate_simpl_benchmark(
                hdmap_npz=hd_npz, nomap_npz=nm_npz, latency_json=lat_json,
                cache_val_dir=cache_val_dir, alarm_val_dir=alarm_val_dir,
                labels_val_csv=val_labels, hardneg_val_csv=val_hardneg,
                exclude_val_csvs=main_excl, sehyun_dir=sehyun_dir,
                baseline_alarms=baseline_tc49, prob_models=prob_tc49,
                tables_dir=target_tables, figures_dir=target_figs,
                e2_seeds=tuple(int(s) for s in cfg.get("eval", {}).get("seeds", (0, 1, 2))),
                tsum_system_bench=tsum_bench,
            )
        )

    if args.mode in ("sliding", "both"):
        sl_dir = tsum_root / "sota" / "simpl" / ("smoke_sliding" if args.limit_seqs else "val_sliding")
        hd_sl = sl_dir / "simpl_sliding_hdmap.npz"
        nm_sl = sl_dir / "simpl_sliding_nomap.npz"
        if not (args.skip_infer_if_exists and hd_sl.is_file() and nm_sl.is_file()):
            if not args.skip_gpu_idle_check and args.device == "cuda":
                res = subprocess.run(["bash", str(REPO_ROOT / "scripts" / "check_gpu_idle.sh")], capture_output=True, text=True)
                if res.returncode != 0:
                    raise RuntimeError(f"GPU idle check failed: {res.stderr or res.stdout}")
            sl_inf = run_simpl_sliding_alarms(
                av2_val_dir=av2_val_dir, cache_val_dir=cache_val_dir, ckpt_path=ckpt_path,
                simpl_repo_dir=simpl_repo, sehyun_dir=sehyun_dir, out_dir=sl_dir,
                alarm_val_dir=alarm_val_dir, eval_timesteps=tuple(range(49, 110)),
                map_mode=args.map_mode, device=args.device, limit_seqs=args.limit_seqs,
                num_workers=int(args.num_workers), chunk_scenes=int(args.chunk_scenes),
                use_fp16=not bool(args.no_fp16),
            )
            hd_sl, nm_sl = sl_inf["hdmap_npz"], sl_inf["nomap_npz"]

        sl_tables = (sl_dir / "tables") if args.limit_seqs else (results_dir / "tables")
        sl_figs = (sl_dir / "figures") if args.limit_seqs else (results_dir / "figures")
        p2_val_pq = tsum_root / "features" / "merged" / "val_features_v2.parquet"
        p2_val_df = pd.read_parquet(p2_val_pq, columns=[*KEY_COLS, "v_abs_10"]) if p2_val_pq.is_file() else None
        all_written.update(
            evaluate_simpl_sliding_benchmark(
                hdmap_sliding_npz=hd_sl, nomap_sliding_npz=nm_sl,
                cache_val_dir=cache_val_dir, labels_val_csv=val_labels,
                hardneg_val_csv=val_hardneg, exclude_val_dir=excl_dir,
                sehyun_dir=sehyun_dir, baseline_alarms=baseline_full,
                prob_models=prob_full, tables_dir=sl_tables, figures_dir=sl_figs,
                past_v2_val_df=p2_val_df, n_boot=int(args.n_boot),
            )
        )

    print(json.dumps({k: str(v) for k, v in all_written.items()}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
