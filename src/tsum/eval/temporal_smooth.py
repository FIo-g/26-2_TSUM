"""Strictly causal per-track temporal EMA smoothing (Track 4)."""
from __future__ import annotations

import numpy as np
import pandas as pd

from tsum.schema import KEY_COLS, validate_dataframe


def apply_causal_ema(
    prob_df: pd.DataFrame,
    alpha: float,
    prob_col: str = "prob",
) -> pd.DataFrame:
    """Apply causal EMA `p_ema[t] = alpha * p[t] + (1 - alpha) * p_ema[t-1]` per `(seq_id, track_id)`.

    Resets on timestep gaps (`t - t_prev > 1`) and preserves the original DataFrame row order.
    """
    validate_dataframe(prob_df, (*KEY_COLS, prob_col), "prob_df")
    a = float(alpha)
    if not (0.0 < a <= 1.0):
        raise ValueError(f"alpha must be in (0, 1], got {alpha!r}")
    out = prob_df.copy()
    if a >= 1.0 or out.empty:
        return out

    n = len(out)
    seq_codes = pd.factorize(out["seq_id"].astype(str), sort=False)[0].astype(np.int64)
    trk_codes = pd.factorize(out["track_id"].astype(str), sort=False)[0].astype(np.int64)
    ts = pd.to_numeric(out["timestep"], errors="raise").to_numpy(dtype=np.int64)
    probs = pd.to_numeric(out[prob_col], errors="raise").to_numpy(dtype=np.float64)

    order = np.lexsort((ts, trk_codes, seq_codes))
    s_seq = seq_codes[order]
    s_trk = trk_codes[order]
    s_ts = ts[order]
    s_p = probs[order]

    # Contiguous run boundaries: new track or timestep gap != 1
    is_cont = np.zeros(n, dtype=bool)
    if n > 1:
        is_cont[1:] = (s_seq[1:] == s_seq[:-1]) & (s_trk[1:] == s_trk[:-1]) & (s_ts[1:] == s_ts[:-1] + 1)

    # Vectorized run-position scan (max AV2 run length <= 110 -> <= 110 vectorized ops)
    run_id = np.cumsum(~is_cont)
    starts = np.flatnonzero(~is_cont)
    pos_in_run = np.arange(n, dtype=np.int64) - starts[run_id - 1]
    max_pos = int(pos_in_run.max()) if n > 0 else 0

    ema = s_p.copy()
    one_minus = 1.0 - a
    for step in range(1, max_pos + 1):
        idx = np.flatnonzero(pos_in_run == step)
        if idx.size == 0:
            break
        ema[idx] = a * s_p[idx] + one_minus * ema[idx - 1]

    restored = np.empty(n, dtype=np.float64)
    restored[order] = np.clip(ema, 0.0, 1.0)
    out[prob_col] = restored
    return out
