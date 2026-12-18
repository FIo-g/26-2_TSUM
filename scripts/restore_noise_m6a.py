"""Replay only the original train-fit M6-A folds. Never train against dev/val."""
from __future__ import annotations

from hashlib import sha256
import importlib.util
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np
import pandas as pd
import torch

ORIGINAL_SHA = "3d30c008bd16407fefce7f5660147774791d75b5084b37b6903be26daec595d7"
DATA = Path.home() / "tsum_data"
ROOT = DATA / "noise_robustness_jw"


def replay(source: Path) -> None:
    if sha256(source.read_bytes()).hexdigest() != ORIGINAL_SHA:
        raise ValueError("Expected m6_mlp.py from commit 1c84800")
    spec = importlib.util.spec_from_file_location("original_m6a", source)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    if not torch.cuda.is_available():
        raise RuntimeError("The original run requires CUDA")
    out = ROOT / "restored"
    out.mkdir(exist_ok=False)
    merged = DATA / "features/merged"
    labels = DATA / "labels/splits"
    fit, dev, val = [pd.read_parquet(merged / f"{s}_features.parquet") for s in ("fit", "dev", "val")]
    fit_emb, dev_emb, val_emb = [
        np.load(merged / f"{s}_emb.npy", mmap_mode="r") for s in ("fit", "dev", "val")
    ]
    if not set(fit.seq_id.unique()) <= set((labels / "fit_seqs.txt").read_text().splitlines()):
        raise ValueError("Unexpected sequence outside train-fit")
    predict = mod._predict_stream
    saved = []

    def save_fold(model, tab, emb, indices, mean, std, torch_device):
        # The first dev call follows load_state_dict(best_state) and OOF prediction.
        if emb is dev_emb:
            dst = out / f"fold_{len(saved)}.pt"
            torch.save(dict(weights=model.state_dict(), mean=torch.from_numpy(mean),
                            std=torch.from_numpy(std)), dst)
            saved.append(dst)
            print("saved", dst, flush=True)
        return predict(model, tab, emb, indices, mean, std, torch_device)

    with patch.object(mod, "_predict_stream", save_fold):
        paths = mod.train_m6a_oof_and_predict(
            fit, fit_emb, labels / "labels_fit.csv", dev, dev_emb, val, val_emb, out,
            hardneg_fit_csv=labels / "hardneg_fit.csv", seeds=(0, 1, 2),
            n_folds=3, neg_ratio=20, epochs=20, batch_size=1024, device="cuda",
        )
    if len(saved) != 9:
        raise RuntimeError("Missing final fold state")
    print(paths["metrics_json"].read_text())


if __name__ == "__main__":
    replay(Path(sys.argv[1]))
