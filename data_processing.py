"""Build windows before joining recordings. Never bridge a removed epoch."""

import numpy as np

from data_load import load_record


def window_record(x, indices, width):
    if width < 1:
        raise ValueError("Sequence length must be positive")
    cuts = np.flatnonzero(np.diff(indices) != 1) + 1
    segments = np.split(np.arange(len(indices)), cuts)
    rows = np.concatenate([s[: len(s) // width * width] for s in segments]).reshape(
        -1, width
    )
    return x[rows], rows


def load_windows(paths, config):
    signals, targets, positions, counts = [], [], [], []
    for path in paths:
        x, y, indices = load_record(
            path, config["frequency"], config["frequency"] * config["epoch_length"]
        )
        windows, rows = window_record(x, indices, config["n_sleep_epochs"])
        if not len(rows):
            raise ValueError(f"No complete sequence in {path}")
        signals.append(windows)
        targets.append(y[rows])
        positions.append(indices[rows])
        counts.append(len(rows))
    return (
        np.concatenate(signals),
        np.concatenate(targets),
        np.concatenate(positions),
        counts,
    )


def fit_scale(x):
    mean, std = float(x.mean(dtype=np.float64)), float(x.std(dtype=np.float64))
    if not np.isfinite([mean, std]).all() or std <= 0:
        raise ValueError("Training signals must have finite, nonzero variance")
    return mean, std


def focal_weights(y):
    counts = np.bincount(y.ravel(), minlength=5)
    weights = np.zeros(5)
    present = counts > 0
    weights[present] = np.rint(counts.max() / counts[present])
    return (weights / weights.sum()).tolist()
