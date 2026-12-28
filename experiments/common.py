"""Shared statistical helpers for the six independent experiments."""

import numpy as np


def paired(before, after, groups=None):
    if len(before) != len(after):
        raise ValueError("Unpaired inputs")
    delta = np.asarray(after, dtype=float) - np.asarray(before, dtype=float)
    if groups is None:
        groups = list(range(len(delta)))
    if len(delta) != len(groups) or not len(delta):
        raise ValueError("Unpaired inputs")
    _, ix = np.unique(groups, return_inverse=True)
    total = np.bincount(ix, weights=delta)
    counts = np.bincount(ix)
    rng = np.random.default_rng(2712)
    means = []
    for _ in range(40):
        sample = rng.integers(len(total), size=(50, len(total)))
        means.extend(total[sample].sum(axis=1) / counts[sample].sum(axis=1))
    return {
        "mean": float(delta.mean()),
        "interval95": np.quantile(means, [0.025, 0.975]).tolist(),
        "groups": len(total),
        "wins": int(sum(delta > 1e-10)),
        "losses": int(sum(delta < -1e-10)),
    }
