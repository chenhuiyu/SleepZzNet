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
