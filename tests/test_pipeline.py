import numpy as np
import pytest

from data_load import load_record, recordings, split_subjects
from data_processing import fit_scale, focal_weights, load_windows
from prepare_sleepedf import match_pairs


def test_subject_folds_are_disjoint_and_exhaustive():
    seen = []
    for fold in range(10):
        splits = split_subjects(range(20), 10, fold, 9)
        assert splits == split_subjects(range(20), 10, fold, 9)
        assert sorted(s for group in splits.values() for s in group) == list(range(20))
        seen.extend(splits["test"])
    assert sorted(seen) == list(range(20))
    with pytest.raises(ValueError):
        split_subjects(range(20), 10, 10, 9)


def test_never_join_nights_or_span_annotation_gaps(tmp_path):
    for night in (1, 2):
        np.savez(
            tmp_path / f"SC400{night}E0.npz",
            x=np.full((7, 3), night),
            y=[0, 1, 2, 3, 4, 0, 1],
            fs=1,
            epoch_index=[1, 2, 3, 7, 8, 9, 10],
        )
    paths = recordings(tmp_path, {"train": [0]})["train"]
    x, y, indices, counts = load_windows(
        paths, {"frequency": 1, "epoch_length": 3, "n_sleep_epochs": 2}
    )
    assert counts == [3, 3]
    assert np.all(x[:3] == 1) and np.all(x[3:] == 2)
    np.testing.assert_array_equal(indices, [[1, 2], [7, 8], [9, 10]] * 2)
    np.testing.assert_array_equal(y, [[0, 1], [3, 4], [0, 1]] * 2)
    with pytest.raises(ValueError):
        load_record(paths[0], 100, 3)
    with pytest.raises(FileNotFoundError):
        recordings(tmp_path, {"test": [1]})


def test_pair_by_night(tmp_path):
    (tmp_path / "SC4001E0-PSG.edf").touch()
    wrong = tmp_path / "SC4002EC-Hypnogram.edf"
    wrong.touch()
    with pytest.raises(ValueError):
        match_pairs(tmp_path)
    wrong.rename(tmp_path / "SC4001EC-Hypnogram.edf")
    assert len(match_pairs(tmp_path)) == 1


def test_training_stats_and_absent_class():
    with pytest.raises(ValueError):
        fit_scale(np.ones(10))
    np.testing.assert_allclose(
        focal_weights(np.array([0, 0, 2])), [1 / 3, 0, 2 / 3, 0, 0]
    )


def test_focal_loss_keeps_batch_and_time_aligned():
    import tensorflow as tf

    from focal_loss import categorical_focal_loss

    y = tf.constant([[0, 1], [1, 0]])
    pred = tf.constant([[[0.8, 0.2], [0.1, 0.9]], [[0.4, 0.6], [0.7, 0.3]]])
    p = np.array([0.8, 0.9, 0.6, 0.7])
    expected = np.mean(-np.array([0.3, 0.7, 0.7, 0.3]) * (1 - p) ** 2 * np.log(p))
    np.testing.assert_allclose(
        categorical_focal_loss([0.3, 0.7])(y, pred), expected, rtol=1e-5
    )


def test_model_roundtrip(tmp_path):
    from tensorflow import keras

    from SleepZznet import build_SleepZznet

    model = build_SleepZznet(n_epochs=2)
    x = np.random.default_rng(7).normal(size=(1, 2, 3000))
    probs = model(x, training=False)
    assert probs.shape == (1, 2, 5)
    model.save(tmp_path / "net.keras")
    restored = keras.models.load_model(tmp_path / "net.keras", compile=False)
    np.testing.assert_allclose(restored(x, training=False), probs, atol=1e-6)


def test_convert_edf_preserves_gaps_and_existing_results(tmp_path, monkeypatch):
    import sys
    from datetime import datetime

    from pyedflib import highlevel

    import prepare_sleepedf

    header = highlevel.make_header(startdate=datetime(2020, 1, 1))
    signals = np.sin(np.arange(12000) / 10)[None, :]
    channels = [highlevel.make_signal_header("EEG Fpz-Cz", sample_frequency=100)]
    highlevel.write_edf(str(tmp_path / "SC4001E0-PSG.edf"), signals, channels, header)
    header["annotations"] = [
        (i * 30, 30, "Sleep stage " + stage)
        for i, stage in enumerate(["W", "?", "2", "4"])
    ]
    highlevel.write_edf(
        str(tmp_path / "SC4001EC-Hypnogram.edf"), signals, channels, header
    )
    output = tmp_path / "processed"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "prepare_sleepedf.py",
            "--data_dir",
            str(tmp_path),
            "--output_dir",
            str(output),
        ],
    )
    prepare_sleepedf.main()
    with pytest.raises(FileExistsError):
        prepare_sleepedf.main()
    x, y, indices = load_record(output / "SC4001E0.npz", 100, 3000)
    assert x.shape == (3, 3000)
    assert y.tolist() == [0, 2, 3]
    assert indices.tolist() == [0, 2, 3]
