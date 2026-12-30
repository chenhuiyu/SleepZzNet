"""Evaluate a fixed label vocabulary, including classes absent from a fold."""

import json
from pathlib import Path

import numpy as np
from matplotlib.figure import Figure
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    classification_report,
    confusion_matrix,
)


def evaluate(y, probabilities, names, directory, *, synthetic=False):
    truth = np.asarray(y).ravel()
    pred = probabilities.argmax(axis=-1).ravel()
    labels = np.arange(len(names))
    if not np.isfinite(probabilities).all() or not np.isin(truth, labels).all():
        raise ValueError("Invalid predictions or labels")
    cm = confusion_matrix(truth, pred, labels=labels)
    score = classification_report(
        truth,
        pred,
        labels=labels,
        target_names=names,
        zero_division=0,
        output_dict=True,
    )
    accuracy = float(np.mean(truth == pred))
    expected = (cm.sum(0) / cm.sum()) @ (cm.sum(1) / cm.sum())
    result = {
        "synthetic": synthetic,
        "samples": len(truth),
        "accuracy": accuracy,
        "macro_f1": score["macro avg"]["f1-score"],
        "kappa": float((accuracy - expected) / (1 - expected))
        if expected < 1
        else None,
        "labels": names,
        "confusion_matrix": cm.tolist(),
        "per_class": {name: score[name] for name in names},
    }
    directory = Path(directory)
    (directory / "metrics.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n"
    )
    fig = Figure(figsize=(6, 5), layout="constrained")
    ax = fig.subplots()
    ConfusionMatrixDisplay(cm, display_labels=names).plot(
        ax=ax, cmap="Blues", colorbar=False
    )
    ax.set_title("Synthetic smoke test" if synthetic else "Held-out test set")
    fig.savefig(directory / "confusion.png", dpi=160)
    print(
        "Synthetic check" if synthetic else "Test",
        f"accuracy={accuracy:.4f} macro-F1={result['macro_f1']:.4f}",
    )
    return result
