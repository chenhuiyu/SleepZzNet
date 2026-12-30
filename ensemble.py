"""Fit a reusable offline ensemble from the benchmark cache or score an unlabeled night."""

import argparse
import csv
from pathlib import Path

import numpy as np
from lightgbm import Booster
from tensorflow import keras

from benchmark import STAGES, contextual, make_trees, spectral
from temporal import blocks, fit_network


def fit(output, exclude_fold=None):
    if output.exists():
        raise FileExistsError(output)
    with np.load("data/oof.npz") as data:
        x, y, sid, idx, record = [data[k] for k in ("x", "y", "sid", "idx", "record")]
    hold = (
        [] if exclude_fold is None else np.array_split(np.arange(20), 10)[exclude_fold]
    )
    keep = ~np.isin(sid, hold)
    x, y, idx, record = x[keep], y[keep], idx[keep], record[keep]
    tree = make_trees(125).fit(x, y)
    keras.backend.clear_session()
    keras.utils.set_random_seed(42)
    rows, valid = blocks(record, idx)
    mu, scale = x.mean(0), x.std(0)
    features = np.clip((x - mu) / np.maximum(scale, 1e-5), -5, 5)[rows]
    net = fit_network(features, y[rows], valid, np.bincount(y))
    output.mkdir(parents=True)
    tree.booster_.save_model(str(output / "trees.txt"))
    net.save(output / "temporal.keras")
    np.savez(output / "scale.npz", mu=mu, scale=scale, subjects=np.unique(sid[keep]))


def predict(model, recording, output):
    with np.load(recording) as data:
        x = data["x"].astype(np.float32)
        if (
            data["fs"].item() != 100
            or x.ndim != 2
            or x.shape[1] != 3000
            or not len(x)
            or not np.isfinite(x).all()
        ):
            raise ValueError(
                "Expected single-channel, finite 30 s epochs sampled at 100 Hz"
            )
        idx = data["epoch_index"] if "epoch_index" in data else np.arange(len(x))
    if (
        idx.shape != (len(x),)
        or not np.issubdtype(idx.dtype, np.integer)
        or np.any(idx[1:] <= idx[:-1])
    ):
        raise ValueError("Invalid epoch indices")
    with np.load(model / "scale.npz") as stats:
        mu, scale = stats["mu"], stats["scale"]
    features = contextual(spectral(x), idx)
    tree = Booster(model_file=str(model / "trees.txt"))
    probs = tree.predict(features, num_threads=2)
    net = keras.models.load_model(model / "temporal.keras", compile=False)
    rows, valid = blocks(np.zeros(len(x)), idx)
    z = np.clip((features - mu) / np.maximum(scale, 1e-5), -5, 5)[rows]
    probs = 0.5 * (probs + net.predict(z, verbose=0)[valid])
    if not np.isfinite(probs).all():
        raise ValueError("Non-finite predictions")
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["epoch", "stage", *[f"p_{stage}" for stage in STAGES]])
        for epoch, p in zip(idx, probs):
            writer.writerow([epoch, STAGES[p.argmax()], *p])
    return probs


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    modes = cli.add_subparsers(dest="command", required=True)
    train = modes.add_parser("fit")
    train.add_argument("output", type=Path)
    train.add_argument("--exclude-fold", type=int, choices=range(10))
    infer = modes.add_parser("predict")
    infer.add_argument("model", type=Path)
    infer.add_argument("recording", type=Path)
    infer.add_argument("output", type=Path)
    args = vars(cli.parse_args())
    command = args.pop("command")
    if command == "fit":
        fit(**args)
    else:
        predict(**args)
