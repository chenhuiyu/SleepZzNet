"""Pool held-out predictions and retain each fold's confusion counts."""

import json
from pathlib import Path

import numpy as np
from sklearn.metrics import confusion_matrix


def scores(cm):
    n = cm.sum()
    hits = np.diag(cm)
    support = cm.sum(1)
    recall = hits / np.maximum(support, 1)
    f1 = 2 * hits / np.maximum(support + cm.sum(0), 1)
    accuracy = hits.sum() / n
    pe = (support / n) @ (cm.sum(0) / n)
    return {
        "n": int(n),
        "accuracy": float(accuracy),
        "balanced_accuracy": float(recall.mean()),
        "macro_f1": float(f1.mean()),
        "kappa": float((accuracy - pe) / (1 - pe)) if pe < 1 else None,
        "f1": f1.tolist(),
        "confusion": cm.tolist(),
    }


def report(dataset, labels, folds, output="results/benchmark.json"):
    result = {"dataset": dataset, "labels": labels, "folds": folds, "pooled": {}}
    for key in folds[0]["models"]:
        cm = np.sum([fold["models"][key]["confusion"] for fold in folds], axis=0)
        result["pooled"][key] = scores(cm)
        print(
            key,
            {
                k: round(v, 4)
                for k, v in result["pooled"][key].items()
                if isinstance(v, float)
            },
            flush=True,
        )
    path = Path(output)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    return result


def measure(y, pred, n):
    return scores(confusion_matrix(y, pred, labels=np.arange(n)))
