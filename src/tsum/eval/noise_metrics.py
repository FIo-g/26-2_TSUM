"""Scenario bootstrap for the frozen sehyun_1130 episode metrics."""
from __future__ import annotations

import numpy as np

from tsum.eval.metrics_adapter import score_alarm_table
from tsum.eval.noise_robustness import BOOT_SEED
from tsum.eval.pr_curve import (
    _load_sehyun_ground_truth, _pack_non_excluded_rows, build_threshold_grid, monotone_pr_auc,
)
from tsum.schema import KEY_COLS


def ratio(num, den):
    return np.divide(num, den, out=np.full(np.shape(num), np.nan), where=den > 0)


def f1(recall, precision):
    with np.errstate(invalid="ignore"):
        return np.where(recall + precision == 0, 0., ratio(2 * recall * precision, recall + precision))


def episode_starts(pair, time):
    return np.flatnonzero(np.r_[True, (pair[1:] != pair[:-1]) | (np.diff(time) != 1)]) if len(time) else np.empty(0, int)


def episode_totals(pair, time, inside, scene, size):
    """Rows must be sorted by (pair, time). A true episode may span several true frames."""
    starts = episode_starts(pair, time)
    true = np.logical_or.reduceat(inside, starts)
    return (np.bincount(scene[starts], minlength=size),
            np.bincount(scene[starts[true]], minlength=size))


def bootstrap_weights(n, samples, seed):
    rng = np.random.default_rng(seed)
    w = np.ones((samples + 1, n), np.float64)
    for row in w[1:]:
        row[:] = np.bincount(rng.integers(n, size=n), minlength=n)
    return w


class EpisodeStudy:
    """Row zero is the observed statistic. Remaining rows share paired scenario draws."""

    def __init__(self, keys, truth, curves, stationary, n_boot=1000, seed=BOOT_SEED):
        self.keys, self.truth = keys, truth
        events, excluded, _ = _load_sehyun_ground_truth(*truth)
        self.pair, self.ts, ix, _, seq, trk = _pack_non_excluded_rows(
            keys.assign(index_=np.arange(len(keys))), "index_", excluded)
        self.rows = ix.astype(np.int64)
        # Re-sort if the source frame order changes.
        order = np.lexsort((self.ts, self.pair))
        self.rows, self.pair, self.ts = self.rows[order], self.pair[order], self.ts[order]
        self.stationary = np.asarray(stationary)[self.rows]
        seqs = sorted(set(seq) | {s for s, _ in events})
        mapping = {s: i for i, s in enumerate(seqs)}
        self.n = len(seqs)
        self.curve = np.array([s in curves for s in seqs])
        self.scene = np.array([mapping[s] for s in seq])[(self.pair >> 32).astype(int)]
        self.inside = np.zeros(len(self.rows), bool)
        self.ev_idx, self.ev_scene = [], []
        for (s, a), spans in events.items():
            pid = (seq.get(s, len(seq)) << 32) | trk.get(a, len(trk))
            lo, hi = np.searchsorted(self.pair, np.array([pid, pid+1], np.uint64))
            time = self.ts[lo:hi]
            for start, cross in spans:
                ev = lo + np.flatnonzero((time >= start) & (time <= cross))
                self.inside[ev] = True
                self.ev_idx.append(ev)
                self.ev_scene.append(mapping[s])
        self.ev_scene = np.asarray(self.ev_scene, int)
        self.w = bootstrap_weights(self.n, n_boot, seed)
        self.events = self.w @ np.bincount(self.ev_scene, minlength=self.n)

    def counts(self, active):
        return episode_totals(self.pair[active], self.ts[active], self.inside[active],
                              self.scene[active], self.n)

    def detection(self, prob, thresholds):
        peaks = np.array([prob[e].max(initial=-np.inf) for e in self.ev_idx])
        return self.w[:, self.ev_scene] @ (peaks[:, None] >= thresholds)

    def point(self, alarm):
        labels, exclude, hard, sehyun = self.truth
        # In sehyun_1130 omitted off-frames cannot create or join an episode.
        # Labelled tracks with no predictions are counted as misses by evaluate().
        positives = self.keys.loc[alarm, list(KEY_COLS)].assign(alarm=1)
        if positives.empty:
            positives = self.keys.iloc[:1].assign(alarm=0)
        official = score_alarm_table(labels, positives, exclude, hard, sehyun)["event"]
        on = np.asarray(alarm)[self.rows]
        ep, true = self.counts(on)
        stat, _ = self.counts(on & self.stationary)
        detected = self.detection(on.astype(float), np.array([.5]))[:, 0]
        counts = [self.events[0], detected[0], ep.sum(), true.sum()]
        fields = ["n_cut_in_events", "n_detected", "n_alarm_episodes", "n_true_alarm_episodes"]
        if counts != [official[k] for k in fields]:
            raise ValueError(f"Scorer mismatch: {counts} vs {official}")
        recall = ratio(detected, self.events)
        precision = ratio(self.w @ true, self.w @ ep)
        return dict(recall=recall, precision=precision, f1=f1(recall, precision),
                    fp=self.w @ (ep-true), curve_fp=self.w @ ((ep-true)*self.curve),
                    stationary_fp=self.w @ stat)

    def auc(self, raw):
        grid = build_threshold_grid(raw)
        prob = np.asarray(raw)[self.rows]
        active = np.flatnonzero(prob >= grid[-1])
        ep = np.empty((self.n, len(grid)))
        true = np.empty_like(ep)
        scores = prob[active]
        for j, tau in enumerate(grid):
            ep[:, j], true[:, j] = self.counts(active[scores >= tau])
        precision = ratio(self.w @ true, self.w @ ep)
        recall = ratio(self.detection(prob, grid), self.events[:, None])
        return np.array([monotone_pr_auc(r, p) for r, p in zip(recall, precision)])


def summarize_draws(draws):
    result = {}
    for key, values in draws.items():
        lo, hi = np.nanpercentile(values[1:], [2.5, 97.5])
        result.update({key: values[0], key + "_lo": lo, key + "_hi": hi})
    return result
