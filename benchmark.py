"""Offline, subject-held-out Sleep-EDF benchmark on single-channel Fpz-Cz."""

import numpy as np
from lightgbm import LGBMClassifier
from scipy.ndimage import uniform_filter1d
from scipy.signal import welch
from scipy.stats import kurtosis, skew

from benchmark_metrics import measure, report
from data_load import load_record, recordings

STAGES = ["W", "N1", "N2", "N3", "REM"]


def spectral(x):
    # Five-second Welch windows. Use one time-domain and spectral row per 30 s.
    f, p = welch(x, fs=100, nperseg=500, noverlap=250, axis=-1)
    p = p[:, (f >= 0.4) & (f < 40)]
    f = f[(f >= 0.4) & (f < 40)]
    p = np.maximum(p, 1e-12)
    total = p.sum(1)
    q = p / total[:, None]
    d = np.diff(x, axis=1)
    std = x.std(1) + 1e-7
    mobility = d.std(1) / std
    feats = [
        np.log(total),
        std,
        skew(x, axis=1),
        kurtosis(x, axis=1),
        mobility,
        np.diff(d, axis=1).std(1) / (d.std(1) + 1e-7) / (mobility + 1e-7),
        (np.diff(np.signbit(x), axis=1)).mean(1),
        np.abs(d).mean(1),
        np.percentile(x, 95, axis=1) - np.percentile(x, 5, axis=1),
        -(q * np.log(q)).sum(1),
        q @ f,
        f[q.argmax(1)],
        f[(q.cumsum(1) >= 0.9).argmax(1)],
    ]
    edges = [0.4, 1, 2, 4, 6, 8, 10, 12, 14, 16, 20, 25, 30, 40]
    bands = np.stack(
        [p[:, (f >= lo) & (f < hi)].sum(1) for lo, hi in zip(edges, edges[1:])], 1
    )
    local = x.reshape(len(x), 6, -1).std(2)
    return np.nan_to_num(
        np.column_stack(
            [
                *feats,
                local.min(1),
                local.max(1),
                local.std(1),
                np.log(bands),
                bands / total[:, None],
            ]
        )
    ).astype(np.float32)


def contextual(features, indices):
    # These features use the whole unlabeled night, including future epochs.
    med = np.median(features, axis=0)
    scale = np.diff(np.percentile(features, [25, 75], axis=0), axis=0)[0]
    norm = ((features - med) / np.maximum(scale, 1e-5)).astype(np.float32)
    parts = []
    for rows in np.split(
        np.arange(len(indices)), np.flatnonzero(np.diff(indices) != 1) + 1
    ):
        z = norm[rows]
        parts.append(
            np.column_stack(
                [
                    features[rows],
                    z,
                    uniform_filter1d(z, 5, axis=0, mode="nearest"),
                    uniform_filter1d(z, 21, axis=0, mode="nearest"),
                    z[np.maximum(0, np.arange(len(z)) - 1), :16],
                    z[np.minimum(len(z) - 1, np.arange(len(z)) + 1), :16],
                ]
            )
        )
    return np.vstack(parts)


def prepare():
    paths = recordings("data/real", {"all": range(20)})["all"]
    if len(paths) != 39:
        raise ValueError("Expected 39 Sleep-EDF recordings")
    X, Y, S, I, R = [], [], [], [], []
    for i, path in enumerate(paths):
        x, y, idx = load_record(path, 100, 3000)
        X.append(contextual(spectral(x), idx))
        Y.append(y)
        S.extend([int(path.name[3:5])] * len(y))
        R.extend([i] * len(y))
        I.append(idx)
    return np.vstack(X), np.concatenate(Y), np.array(S), np.concatenate(I), np.array(R)


def smooth(probs, train_y, train_record, train_index, record, index):
    # Smoothed first-order transitions fitted exclusively on training nights.
    valid = (np.diff(train_record) == 0) & (np.diff(train_index) == 1)
    counts = np.ones((5, 5))
    np.add.at(counts, (train_y[:-1][valid], train_y[1:][valid]), 1)
    prior = np.bincount(train_y) / len(train_y)
    transition = 0.32 * np.log(counts / counts.sum(1, keepdims=True) / prior)
    emission = np.log(probs.clip(1e-10))
    cuts = np.flatnonzero((np.diff(record) != 0) | (np.diff(index) != 1)) + 1
    labels = np.empty(len(record), int)
    for run in np.split(np.arange(len(record)), cuts):
        state = emission[run[0]]
        back = []
        for i in run[1:]:
            candidates = state[:, None] + transition
            back.append(candidates.argmax(0))
            state = candidates.max(0) + emission[i]
        labels[run[-1]] = state.argmax()
        for i, prev in zip(run[-2::-1], reversed(back)):
            labels[i] = prev[labels[i + 1]]
    return labels


def benchmark():
    X, y, sid, idx, record = prepare()
    print("Loaded", X.shape, np.bincount(y), flush=True)
    folds = []
    oof = np.zeros((len(y), 5))
    for fold, test_ids in enumerate(np.array_split(np.arange(20), 10)):
        test = np.isin(sid, test_ids)
        train = ~test
        metrics = {}
        for name, width, rounds in [("epoch", 42, 85), ("context", X.shape[1], 125)]:
            model = LGBMClassifier(
                n_estimators=rounds,
                num_leaves=24,
                learning_rate=0.075,
                colsample_bytree=0.65,
                min_child_samples=40,
                reg_lambda=2,
                random_state=42,
                n_jobs=3,
                deterministic=True,
                force_col_wise=True,
                verbosity=-1,
            )
            model.fit(X[train, :width], y[train])
            probs = model.booster_.predict(X[test, :width], num_threads=3)
            metrics[name] = measure(y[test], probs.argmax(1), 5)
        oof[test] = probs
        pred = smooth(
            probs, y[train], record[train], idx[train], record[test], idx[test]
        )
        metrics["context_viterbi"] = measure(y[test], pred, 5)
        folds.append({"test_subjects": test_ids.tolist(), "models": metrics})
        print(fold, [round(x["accuracy"], 4) for x in metrics.values()], flush=True)
    report("Sleep-EDF Expanded 1.0.0 / SC400–SC419", STAGES, folds)
    np.savez("data/oof.npz", probs=oof, y=y, sid=sid, idx=idx, record=record, x=X)


if __name__ == "__main__":
    benchmark()
