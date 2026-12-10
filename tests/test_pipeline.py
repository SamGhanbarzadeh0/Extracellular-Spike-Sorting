"""Numerical checks using synthetic data; no MAT recordings required."""
from dataclasses import replace

import numpy as np
import pytest
from sklearn.datasets import make_blobs
from sklearn.metrics import adjusted_rand_score

from Scripts.clustering import Config, METHODS, fcm, fit_method, gmm_bic, hdbscan
from Scripts.evaluation import match_onsets_to_peaks
from Scripts.preprocessing import detect, features, _db4_coefficients, _haar_coefficients


@pytest.fixture(scope="module")
def mixture():
    x, y = make_blobs(n_samples=450, centers=[[-5, -5], [0, 6], [6, -4]],
                      cluster_std=0.55, random_state=19)
    cfg = replace(Config(), max_k=6, pg_max_k=6, som_epochs=6,
                  fcm_restarts=4, gmeans_min_n=25)
    return x, y, cfg


def test_detection():
    rng = np.random.default_rng(2019)
    fs = 24000.0
    x = rng.normal(0, 0.2, 12000)
    samples = np.array([2000, 5000, 9000])
    window = np.arange(-20, 21)
    for sample in samples:
        x[sample + window] += 12 * np.exp(-0.5 * (window / 3) ** 2)
    result = detect({"x": x, "fs": fs}, Config())
    assert result["sigma"] > 0
    assert result["threshold"] == 4 * result["sigma"]
    assert result["waves"].shape[1] == 70
    for sample in samples:
        assert np.min(np.abs(result["peaks"] - sample)) <= 2
    assert np.min(np.diff(result["peaks"])) >= result["detector_spacing_samples"]


def test_wavelet_basis():
    transform = _db4_coefficients(np.eye(64))
    np.testing.assert_allclose(transform @ transform.T, np.eye(64), atol=5e-10)
    haar = _haar_coefficients(np.eye(64))
    np.testing.assert_allclose(haar @ haar.T, np.eye(64), atol=5e-10)


@pytest.mark.parametrize("mode, dimension", [
    ("db4_ks_weighted_pca", 5), ("db4_ks", 10), ("haar_ks", 10), ("pca", 5),
])
def test_training_only_features(mode, dimension):
    waves = np.random.default_rng(176).normal(size=(102, 70))
    altered = waves.copy()
    altered[71:] += 75.0
    a, meta = features(waves, 5, mode=mode, wavelet_coeffs=10)
    b, _ = features(altered, 5, mode=mode, wavelet_coeffs=10)
    assert a.shape == (102, dimension)
    assert meta["feature_fit_spikes"] == 71
    np.testing.assert_allclose(a[:71], b[:71], atol=1e-8)


def test_unique_event_matching():
    peaks = np.array([122, 223, 321, 327, 540])
    onsets = np.array([100, 200, 300, 303, 520])
    pi, ti = match_onsets_to_peaks(peaks, onsets, Config())
    assert len(pi) == len(set(pi)) == len(set(ti)) == 5
    assert np.all((peaks[pi] - onsets[ti] >= 12) & (peaks[pi] - onsets[ti] <= 36))


@pytest.mark.parametrize("method", METHODS)
def test_cluster_methods(method, mixture):
    x, y, cfg = mixture
    labels, _ = fit_method(method, x, cfg, cfg.seed)
    assert labels.shape == y.shape
    assert np.isfinite(labels).all()
    assert len(set(labels) - {-1}) >= 1
    if method in ("K-means", "Fuzzy C-means", "SOM", "GMM-ICL", "X-means", "PG-means"):
        assert adjusted_rand_score(y, labels) > 0.90


def test_membership_normalization(mixture):
    x, _, _ = mixture
    _, meta = fcm(x, 3, 19)
    assert meta["membership_sum_max_abs_error"] < 1e-8


def test_icl(mixture):
    x, _, cfg = mixture
    _, meta = gmm_bic(x, cfg, 19)
    rows = meta["icl_table"]
    assert meta["selected_k"] == min(rows, key=lambda row: row["icl"])["k"]
    for row in rows:
        assert row["icl"] == pytest.approx(row["bic"] + 2 * row["classification_entropy"], abs=1e-7)


def test_hdbscan_assignments(mixture):
    x, _, cfg = mixture
    labels, meta = hdbscan(x, replace(cfg, hdbscan_postassign=True), 19)
    raw = np.asarray(meta["raw_hdbscan_labels"])
    assert len(raw) == len(labels)
    np.testing.assert_array_equal(labels[raw >= 0], raw[raw >= 0])
    assert meta["unassigned_fraction"] <= meta["raw_unassigned_fraction"]


def test_event_level_scoring():
    from Scripts.evaluation import _holdout_event_scores

    rows = _holdout_event_scores(
        peaks=np.array([123, 223, 323, 523]),
        pred_labels=np.array([1, 1, 0, 2]),
        reference_times=np.array([100, 200, 300, 400]),
        reference_classes=np.array([1, 2, 0, 2]),
        t_start=50,
        cfg=Config(),
        recording_end=1000,
        dataset="synthetic",
        branch="primary_4sigma",
        selected_k=3,
    )
    by_task = {row["task"]: row for row in rows}
    all_codes = by_task["all_three_annotation_codes"]
    assert (all_codes["tp"], all_codes["fp"], all_codes["fn"]) == (2, 2, 2)
    assert all_codes["f1"] == pytest.approx(0.5)
    two_codes = by_task["two_single_units"]
    assert (two_codes["tp"], two_codes["fp"], two_codes["fn"]) == (1, 2, 2)
    assert two_codes["f1"] == pytest.approx(1 / 3)


def test_reference_tables():
    import json
    from pathlib import Path
    from dataclasses import asdict

    import pandas as pd
    from Scripts.evaluation import validation_table_spec

    root = Path(__file__).resolve().parents[1] / "Results"
    manifest = json.loads((root / "manifest.json").read_text())
    assert json.loads(json.dumps(asdict(Config()))) == manifest["config"]
    primary = pd.read_csv(root / "comparison.csv")
    assert len(primary) == 5 * len(METHODS)
    assert not primary.duplicated(["dataset", "method"]).any()
    gmm = primary[primary.method == "GMM-ICL"]
    assert gmm.ari_annotated_all.mean() == pytest.approx(0.9624, abs=5e-5)
    assert gmm.ari_nonzero_matched.mean() == pytest.approx(0.9728, abs=5e-5)
    heldout = pd.read_csv(root / "END_TO_END_HELDOUT_MICRO_SUMMARY.csv")
    expected = 2 * heldout.tp / (2 * heldout.tp + heldout.fp + heldout.fn)
    np.testing.assert_allclose(heldout.f1, expected, atol=1e-12)
    for name, count in validation_table_spec(Config()).items():
        frame = pd.read_csv(root / name)
        assert len(frame) == count * 5
        assert (frame.groupby("dataset").size() == count).all()


@pytest.mark.parametrize("method, variant", [
    ("G-means", {"gmeans_variant": "tail_ashman"}),
    ("PG-means", {"pgmeans_variant": "train_dipoles"}),
    ("DP-means", {"dpmeans_variant": "microprune"}),
])
def test_optional_variants(method, variant, mixture):
    x, y, cfg = mixture
    labels, _ = fit_method(method, x, replace(cfg, **variant), cfg.seed)
    assert labels.shape == y.shape
    assert np.isfinite(labels).all()
