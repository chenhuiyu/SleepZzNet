"""CPU-friendly residual CNN + Transformer on per-epoch spectral features."""

import numpy as np
from tensorflow import keras
from tensorflow.keras import layers

from benchmark import STAGES
from benchmark_metrics import measure, report


def blocks(record, idx, length=32):
    """Right-pad by repeating the last row. Mark padding for loss and scoring."""
    cuts = np.flatnonzero((np.diff(record) != 0) | (np.diff(idx) != 1)) + 1
    result = []
    valid = []
    for run in np.split(np.arange(len(record)), cuts):
        pad = (-len(run)) % length
        result.append(np.pad(run, (0, pad), mode="edge").reshape(-1, length))
        valid.append((np.arange(len(run) + pad) < len(run)).reshape(-1, length))
    return np.vstack(result), np.vstack(valid)


def build_model(shape):
    inputs = keras.Input(shape)
    x = layers.Dense(64, activation="gelu")(inputs)
    for rate in (1, 2, 4):
        z = layers.LayerNormalization()(x)
        z = layers.Conv1D(64, 3, padding="same", dilation_rate=rate, activation="gelu")(
            z
        )
        x = layers.Add()([x, layers.Dropout(0.2)(z)])
    z = layers.LayerNormalization()(x)
    attn = layers.MultiHeadAttention(4, 16, dropout=0.1)(z, z)
    x = layers.Add()([x, attn])
    z = layers.Dense(128, activation="gelu")(layers.LayerNormalization()(x))
    x = layers.Add()([x, layers.Dense(64)(layers.Dropout(0.2)(z))])
    out = layers.Dense(5, activation="softmax")(layers.LayerNormalization()(x))
    return keras.Model(inputs, out)


def fit_network(features, labels, valid, counts):
    model = build_model(features.shape[1:])
    model.compile(
        optimizer=keras.optimizers.AdamW(learning_rate=0.001, weight_decay=0.005),
        loss="sparse_categorical_crossentropy",
    )

    weights = (counts.max() / counts) ** 0.35
    model.fit(
        features,
        labels,
        sample_weight=valid * weights[labels],
        epochs=12,
        batch_size=64,
        verbose=0,
    )
    return model


def main():
    with np.load("data/oof.npz") as data:
        x, y, sid, idx, record, tree = [
            data[k] for k in ["x", "y", "sid", "idx", "record", "probs"]
        ]
    rows, valid = blocks(record, idx)
    folds = []
    probs = np.zeros_like(tree)
    for fold, test_ids in enumerate(np.array_split(np.arange(20), 10)):
        keras.backend.clear_session()
        keras.utils.set_random_seed(42)
        test = np.isin(sid, test_ids)
        tr = ~test[rows[:, 0]]
        te = ~tr
        mu = x[~test].mean(0)
        scale = x[~test].std(0)
        features = np.clip((x - mu) / np.maximum(scale, 1e-5), -5, 5)[rows]
        model = fit_network(features[tr], y[rows[tr]], valid[tr], np.bincount(y[~test]))
        prob = model.predict(features[te], verbose=0)[valid[te]]
        np.testing.assert_array_equal(rows[te][valid[te]], np.flatnonzero(test))
        probs[test] = prob
        metrics = {}
        for name, p in [("temporal", prob), ("ensemble", 0.5 * (prob + tree[test]))]:
            metrics[name] = measure(y[test], p.argmax(1), 5)
        folds.append(
            {
                "test_subjects": test_ids.tolist(),
                "parameters": model.count_params(),
                "models": metrics,
            }
        )
        print(fold, metrics["ensemble"]["accuracy"], flush=True)
    np.save("data/temporal_oof.npy", probs)
    report(
        "Sleep-EDF / temporal CNN + Transformer", STAGES, folds, "results/temporal.json"
    )


if __name__ == "__main__":
    main()
