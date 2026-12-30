"""Train on complete sequences and evaluate a single held-out subject fold."""

import json
import runpy
from pathlib import Path

import numpy as np
from tensorflow import keras

from data_load import recordings, split_subjects
from data_processing import fit_scale, focal_weights, load_windows
from focal_loss import categorical_focal_loss
from report import evaluate
from sleepstage import class_dict
from SleepZznet import build_SleepZznet


def synthetic_recordings(root, seed):
    root.mkdir()
    rng = np.random.default_rng(seed)
    for sid in range(3):
        x = rng.normal(size=(10, 3000)).astype(np.float32)
        np.savez(root / f"SC4{sid:02d}1E0.npz", x=x, y=np.arange(10) % 5, fs=100)


def train(config_file, output_dir, random_seed, *, fold=1, demo=False, **overrides):
    config = runpy.run_path(str(config_file))["train"].copy()
    config.update({key: value for key, value in overrides.items() if value is not None})
    keras.utils.set_random_seed(random_seed)
    output = Path(output_dir)
    if output.exists():
        raise FileExistsError(f"Choose a new output directory: {output}")
    if demo:
        config.update(
            data_dir=str(output / "synthetic"),
            n_folds=3,
            n_epochs=1,
            batch_size=5,
            n_sleep_epochs=2,
        )
        output.mkdir(parents=True)
        synthetic_recordings(output / "synthetic", random_seed)
        ids = np.arange(3)
    else:
        ids = np.loadtxt(
            Path(__file__).with_name(config["dataset"] + ".txt"), dtype=int
        )
    splits = split_subjects(ids, config["n_folds"], fold, random_seed)
    paths = recordings(config["data_dir"], splits)
    x, y, _, _ = load_windows(paths["train"], config)
    mean, std = fit_scale(x)
    x -= mean
    x /= std
    val_x, val_y, _, _ = load_windows(paths["val"], config)
    val_x -= mean
    val_x /= std
    alpha = focal_weights(y)
    if not demo:
        output.mkdir(parents=True, exist_ok=False)
    manifest = dict(
        synthetic=demo,
        dataset=config["dataset"],
        seed=random_seed,
        fold=fold,
        subjects=splits,
        recordings={k: [p.name for p in v] for k, v in paths.items()},
        mean=mean,
        std=std,
        alpha=alpha,
        **{
            k: config[k]
            for k in (
                "n_folds",
                "n_sleep_epochs",
                "frequency",
                "epoch_length",
                "n_epochs",
                "batch_size",
                "learning_rate",
            )
        },
    )
    (output / "run.json").write_text(json.dumps(manifest, indent=2) + "\n")
    model = build_SleepZznet(
        n_epochs=config["n_sleep_epochs"],
        frequency=config["frequency"],
        epoch_length=config["epoch_length"],
        classes=5,
    )
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=config["learning_rate"]),
        loss=categorical_focal_loss(alpha),
        metrics=["sparse_categorical_accuracy"],
        run_eagerly=demo,
    )
    checkpoint = output / "best.weights.h5"
    callbacks = [
        keras.callbacks.TerminateOnNaN(),
        keras.callbacks.CSVLogger(output / "history.csv"),
        keras.callbacks.ModelCheckpoint(
            checkpoint, monitor="val_loss", save_best_only=True, save_weights_only=True
        ),
        keras.callbacks.EarlyStopping(
            monitor="val_loss", patience=config["no_improve_epochs"]
        ),
    ]
    batch_size = config["batch_size"]
    model.fit(
        x,
        y,
        validation_data=(val_x, val_y),
        batch_size=batch_size,
        epochs=config["n_epochs"],
        callbacks=callbacks,
        verbose=2,
    )
    model.load_weights(checkpoint)
    test_x, test_y, indices, counts = load_windows(paths["test"], config)
    test_x -= mean
    test_x /= std
    probs = model.predict(test_x, batch_size=batch_size, verbose=0)
    np.savez(
        output / "predictions.npz",
        probabilities=probs,
        truth=test_y,
        epoch_index=indices,
        recording=np.repeat([p.name for p in paths["test"]], counts),
    )
    evaluate(test_y, probs, [class_dict[i] for i in range(5)], output, synthetic=demo)
    print(f"Saved run to {output}")
