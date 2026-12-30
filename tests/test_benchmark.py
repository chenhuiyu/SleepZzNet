import json
from pathlib import Path

import numpy as np

from benchmark import contextual, spectral
from benchmark_metrics import scores
from temporal import blocks


def test_no_smoothing_across_gap():
    idx = np.array([0, 1, 2, 6, 7, 8])
    features = np.repeat([0.0, 10.0], 3)[:, None]
    z = contextual(features, idx)
    np.testing.assert_allclose(z[2, 2], z[2, 1])
    np.testing.assert_allclose(z[3, 2], z[3, 1])


def test_block_padding_masks_only_replicas():
    idx = np.array([0, 1, 2, 5, 6, 0, 1])
    records = np.array([0, 0, 0, 0, 0, 1, 1])
    rows, valid = blocks(records, idx, length=3)
    assert rows.tolist() == [[0, 1, 2], [3, 4, 4], [5, 6, 6]]
    np.testing.assert_array_equal(rows[valid], np.arange(7))


def test_epoch_features():
    x = np.random.default_rng(9).normal(size=(3, 3000))
    features = spectral(x)
    assert features.shape == (3, 42)
    assert np.isfinite(features).all()


def test_all_subjects_and_epochs_counted_once():
    for p in Path("results").glob("*.json"):
        report = json.loads(p.read_text())
        assert sorted(s for f in report["folds"] for s in f["test_subjects"]) == list(
            range(20)
        )
        for name, m in report["pooled"].items():
            cm = sum(
                np.asarray(f["models"][name]["confusion"]) for f in report["folds"]
            )
            assert cm.sum(1).tolist() == [8284, 2804, 17799, 5703, 7717]
            assert np.isclose(scores(cm)["macro_f1"], m["macro_f1"])


def test_ensemble_predicts_unlabeled_night(tmp_path):
    from benchmark import make_trees
    from ensemble import predict
    from temporal import build_model

    rng = np.random.default_rng(7)
    # This test only checks serialization and the inference contract.
    x = rng.normal(size=(100, 200))
    tree = make_trees(2).fit(x, np.arange(100) % 5)
    tree.booster_.save_model(str(tmp_path / "trees.txt"))
    build_model((32, 200)).save(tmp_path / "temporal.keras")
    np.savez(tmp_path / "scale.npz", mu=x.mean(0), scale=x.std(0))
    np.savez(
        tmp_path / "night.npz",
        x=rng.normal(size=(5, 3000)),
        fs=100,
        epoch_index=[0, 1, 2, 5, 6],
    )
    pred = predict(tmp_path, tmp_path / "night.npz", tmp_path / "scores.csv")
    assert pred.shape == (5, 5)
    np.testing.assert_allclose(pred.sum(1), 1, atol=1e-6)
    assert (tmp_path / "scores.csv").read_text().splitlines()[-1].startswith("6,")
