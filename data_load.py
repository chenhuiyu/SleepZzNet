"""Deterministic subject folds for the Sleep-EDF sleep-cassette recordings."""

import re
from pathlib import Path

import numpy as np


def split_subjects(ids, folds, fold, seed):
    ids = np.asarray(ids)
    if (
        len(np.unique(ids)) != len(ids)
        or not 2 <= folds <= len(ids)
        or not 0 <= fold < folds
    ):
        raise ValueError("Check subject IDs, number of folds and zero-based fold index")
    test = np.array_split(ids, folds)[fold]
    remaining = np.setdiff1d(ids, test)
    if len(remaining) < 2:
        raise ValueError("Need separate training and validation subjects")
    val = np.random.default_rng(seed).choice(
        remaining, max(1, round(len(remaining) * 0.1)), replace=False
    )
    return {
        "train": np.setdiff1d(remaining, val).tolist(),
        "val": sorted(val.tolist()),
        "test": test.tolist(),
    }


def recordings(root, splits):
    by_id = {}
    for path in sorted(Path(root).glob("SC4*.npz")):
        match = re.fullmatch(r"SC4(\d{2})[a-zA-Z0-9]+\.npz", path.name)
        if match:
            by_id.setdefault(int(match[1]), []).append(path)
    missing = sorted({s for ids in splits.values() for s in ids} - set(by_id))
    if missing:
        raise FileNotFoundError(
            f"Missing SC recordings for subjects {missing} in {root}. Run prepare_sleepedf.py first."
        )
    return {key: [p for sid in ids for p in by_id[sid]] for key, ids in splits.items()}


def load_record(path, frequency, samples):
    with np.load(path) as data:
        if data["fs"].item() != frequency:
            raise ValueError(f"{path}: expected {frequency} Hz")
        x = data["x"].astype(np.float32)
        y = data["y"].ravel()
        indices = data["epoch_index"] if "epoch_index" in data else np.arange(len(y))
    if x.shape != (len(y), samples) or not len(y) or not np.isfinite(x).all():
        raise ValueError(f"{path}: invalid epoch data {x.shape}")
    if not np.isin(y, np.arange(5)).all():
        raise ValueError(f"{path}: expected stage IDs 0 to 4")
    if (
        indices.shape != y.shape
        or not np.issubdtype(indices.dtype, np.integer)
        or np.any(np.diff(indices) <= 0)
    ):
        raise ValueError(f"{path}: invalid epoch indices")
    return x, y.astype(np.int32), indices
