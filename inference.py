"""Predict one prepared recording. Labels are optional and never read."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from matplotlib.figure import Figure

from data_processing import window_record
from sleepstage import class_dict
from SleepZznet import build_SleepZznet


def predict(run, recording, output):
    config = json.loads((run / "run.json").read_text())
    width = config["n_sleep_epochs"]
    frequency, seconds = config["frequency"], config["epoch_length"]
    with np.load(recording) as data:
        x = data["x"].astype(np.float32)
        if (
            data["fs"].item() != frequency
            or x.ndim != 2
            or x.shape[1] != frequency * seconds
            or not np.isfinite(x).all()
        ):
            raise ValueError(
                "Expected finite, single-channel epochs at the training sample rate"
            )
        has_indices = "epoch_index" in data
        indices = data["epoch_index"] if has_indices else np.arange(len(x))
    if (
        indices.shape != (len(x),)
        or not np.issubdtype(indices.dtype, np.integer)
        or np.any(np.diff(indices) <= 0)
    ):
        raise ValueError("Invalid epoch indices")
    windows, rows = window_record(x, indices, width)
    if not len(windows):
        raise ValueError("No complete sequence in recording")
    model = build_SleepZznet(n_epochs=width, frequency=frequency, epoch_length=seconds)
    model.load_weights(run / "best.weights.h5")
    probs = model.predict(
        (windows - config["mean"]) / config["std"],
        batch_size=config["batch_size"],
        verbose=0,
    ).reshape(-1, 5)
    if not np.isfinite(probs).all():
        raise ValueError("Non-finite predictions")
    stages = probs.argmax(axis=1)
    epochs = indices[rows.ravel()]
    output.mkdir(parents=True, exist_ok=False)
    with (output / "stages.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "epoch",
                "start_seconds",
                "stage",
                *[f"p_{class_dict[i]}" for i in range(5)],
            ]
        )
        for t, stage, row in zip(epochs, stages, probs):
            writer.writerow([t, t * seconds, class_dict[stage], *row])
    fig = Figure(figsize=(10, 3), layout="constrained")
    ax = fig.subplots()
    order = [0, 4, 1, 2, 3]
    for segment in np.split(
        np.arange(len(epochs)), np.flatnonzero(np.diff(epochs) != 1) + 1
    ):
        steps = np.r_[epochs[segment], epochs[segment[-1]] + 1]
        heights = np.argsort(order)[stages[segment]]
        ax.step(
            steps * seconds / 60,
            np.r_[heights, heights[-1]],
            where="post",
            color="#146d78",
        )
    ax.set_yticks(range(5), [class_dict[i] for i in order])
    ax.invert_yaxis()
    ax.set_xlabel(
        "Minutes from recording start" if has_indices else "Minutes in prepared array"
    )
    ax.set_title(
        "Synthetic smoke test" if config["synthetic"] else "Predicted sleep stages"
    )
    fig.savefig(output / "hypnogram.png", dpi=160)
    print(
        f"Scored {len(epochs)} epochs, skipped {len(x) - len(epochs)} incomplete-window epochs"
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("run", type=Path)
    cli.add_argument("recording", type=Path)
    cli.add_argument("--output", type=Path, default=Path("outputs/prediction"))
    predict(**vars(cli.parse_args()))
