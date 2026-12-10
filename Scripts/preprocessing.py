"""Voltage filtering, event detection, and waveform representations."""
from __future__ import annotations

import hashlib
from math import gcd
from pathlib import Path

import numpy as np
from scipy.io import loadmat
from scipy.signal import butter, find_peaks, resample_poly, sosfiltfilt
from scipy.stats import kstest
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

from .clustering import Config

_DB4_LOWPASS = np.array([
    -0.010597401784997278, 0.032883011666982945, 0.030841381835986965,
    -0.18703481171909309, -0.02798376941698385, 0.6308807679298587,
    0.7148465705529154, 0.2303778133088965], dtype=float)


def read_mat(path: Path, cfg: Config) -> dict:
    if not path.exists():
        raise FileNotFoundError(f"Missing {path}. Upload all five MAT files.")
    raw = loadmat(path, variable_names=["data", "samplingInterval", "startData", "spike_times",
        "spike_class"], squeeze_me=True)
    for field in ("data", "samplingInterval", "spike_times", "spike_class"):
        if field not in raw:
            raise ValueError(f"{path.name} missing {field}")
    x = np.asarray(raw["data"], dtype=np.float64).ravel()
    if x.ndim != 1 or not np.isfinite(x).all():
        raise ValueError("Invalid voltage trace")
    dt = float(raw["samplingInterval"])
    if cfg.dt_unit != "ms":
        raise ValueError("dt_unit must be explicitly verified; supported working interpretation: ms")
    fs = 1000.0 / dt
    if not (cfg.high_hz < fs / 2 and 10000 < fs < 200000):
        raise ValueError(f"Invalid fs={fs}")
    ref = np.asarray(raw["spike_times"], dtype=np.int64).ravel()
    cls = np.asarray(raw["spike_class"], dtype=np.int32).ravel()
    if len(ref) != len(cls) or np.any(np.diff(ref) < 0) or np.min(ref) < 0 or np.max(ref) > len(x) + 1:
        raise ValueError("Invalid reference times or class array")
    return {"name": path.stem, "x": x, "fs": fs, "dt_ms": dt, "ref": ref, "cls": cls,
                "duration_s": len(x) / fs, "startData": float(raw.get("startData", 0)),
                "source_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                "n_samples": len(x), "reference_hist": {int(k): int(v) for k,
                    v in zip(*np.unique(cls, return_counts=True))}}


def detect(rec: dict, cfg: Config) -> dict:
    sos = butter(cfg.filter_order, [cfg.low_hz, cfg.high_hz], btype="bandpass", fs=rec["fs"],
        output="sos")
    voltage = sosfiltfilt(sos, rec["x"])
    center = np.median(voltage)
    sigma = float(np.median(np.abs(voltage - center)) / 0.6744897501960817)
    if sigma <= 0 or not np.isfinite(sigma):
        raise ValueError("Invalid median absolute deviation")
    if cfg.polarity == "positive":
        y = voltage
    elif cfg.polarity == "negative":
        y = -voltage
    elif cfg.polarity == "absolute":
        y = np.abs(voltage)
    else:
        raise ValueError("polarity must be positive, negative or absolute")
    distance = max(1, round(cfg.refractory_detect_ms * 1e-3 * rec["fs"]))
    peaks, props = find_peaks(y, height=cfg.threshold_sigma * sigma, distance=distance)
    pre = cfg.pre_samples
    post = cfg.waveform_samples - pre - 1
    valid = (peaks >= pre) & (peaks + post < len(voltage))
    peaks = peaks[valid]
    win = np.arange(-pre, post + 1)
    waves = voltage[peaks[:, None] + win[None, :]].astype(np.float32)
    # Reload and filter traces as needed to reduce memory use.
    return {"peaks": peaks.astype(np.int32), "waves": waves, "sigma": sigma,
                "threshold": float(cfg.threshold_sigma * sigma), "n_detected": len(peaks),
                "detector_spacing_samples": distance}


def _haar_coefficients(waves: np.ndarray) -> np.ndarray:
    """Orthonormal Haar coefficients from anti-aliased, 64-sample waveforms.

    The 70-sample window is resampled to 64 points before transformation.
    Coefficients are ordered from fine to coarse, followed by the final DC term."""
    n = int(waves.shape[1])
    g = gcd(64, n)
    z = resample_poly(np.asarray(waves, dtype=np.float64), 64 // g, n // g, axis=1)
    assert z.shape[1] == 64, z.shape
    work = z.copy()
    out = np.zeros_like(z)
    offset = 0
    width = 64
    while width > 1:
        avg = (work[:, :width:2] + work[:, 1:width:2]) / np.sqrt(2.)
        dif = (work[:, :width:2] - work[:, 1:width:2]) / np.sqrt(2.)
        out[:, offset:offset + width // 2] = dif
        offset += width // 2
        work[:, :width // 2] = avg
        width //= 2
    out[:, -1] = work[:, 0]
    return out


def _db4_coefficients(waves: np.ndarray, levels: int = 3) -> np.ndarray:
    """Three-level periodic db4 decomposition of 64-sample waveforms: D1, D2, D3, A3."""
    waves = np.asarray(waves, dtype=np.float64)
    if waves.ndim != 2 or waves.shape[1] < 4:
        raise ValueError("Expect a [spikes, waveform_samples] array")
    g = gcd(64, waves.shape[1])
    work = resample_poly(waves, 64 // g, waves.shape[1] // g, axis=1)
    h = _DB4_LOWPASS
    high = (-1.0)**np.arange(h.size) * h[::-1]
    details = []
    for _ in range(levels):
        L = work.shape[1]
        if L % 2:
            raise ValueError("Odd-length DWT level")
        inds = (2 * np.arange(L // 2)[:, None] + np.arange(h.size)[None, :]) % L
        details.append(work[:, inds] @ high)
        work = work[:, inds] @ h
    return np.concatenate(details + [work], axis=1)


def _ks_non_gaussianity(A):
    """Rank coefficients by the training-set KS distance from a Gaussian reference."""
    mu = A.mean(axis=0)
    sd = A.std(axis=0)
    z = (A - mu) / np.maximum(sd, 1e-12)
    D = np.array([float(kstest(z[:, j], "norm").statistic)
                  for j in range(A.shape[1])], dtype=float)
    D[sd < max(1e-12, 1e-5 * np.median(sd))] = 0.
    return D, mu, sd


def features(waves: np.ndarray, n_pcs: int, mode: str = "db4_ks_weighted_pca",
             wavelet_coeffs: int = 10, fit_fraction: float = .70) -> tuple[np.ndarray, dict]:
    """Fit each feature transform using chronological training events.

    The available representations are weighted db4 coefficients followed by PCA,
    selected db4 or Haar coefficients, and waveform PCA. KS distance measures
    departure from normality, which may reflect features other than multimodality.
    The fitted transform is applied unchanged to held-out events."""
    waves = np.asarray(waves, dtype=np.float64)
    if waves.ndim != 2 or len(waves) < max(40, n_pcs + 2) or not np.isfinite(waves).all():
        raise ValueError("Too few or non-finite spike waveforms")
    cut = max(30, min(len(waves) - 5, int(fit_fraction * len(waves))))
    if mode == "pca":
        m = PCA(n_components=int(n_pcs), svd_solver="full").fit(waves[:cut])
        score = m.transform(waves)
        scaler = StandardScaler().fit(score[:cut])
        X = scaler.transform(score)
        meta = {"feature_method": "Waveform PCA baseline", "n_features": n_pcs,
                  "pca_variance": float(m.explained_variance_ratio_.sum()),
                  "each_pc_variance": m.explained_variance_ratio_.tolist(),
                  "feature_fit_spikes": cut}
    elif mode in ("db4_ks_weighted_pca", "db4_ks", "haar_ks", "wavelet_ks"):
        coeff = (_db4_coefficients(waves) if mode.startswith("db4")
                 else _haar_coefficients(waves))
        D, mu, sd = _ks_non_gaussianity(coeff[:cut])
        if mode in ("haar_ks", "wavelet_ks"):
            D[-1] = 0.  # Drop the coarse Haar DC coefficient.
        if mode == "db4_ks_weighted_pca":
            # Rank coefficients using training waveforms.
            weights = D**2
            if np.count_nonzero(weights) > 0:
                weighted = ((coeff - mu) / np.maximum(sd, 1e-12)) * weights
            else:
                raise ValueError("All coefficients are constant")
            m = PCA(n_components=int(n_pcs), svd_solver="full").fit(weighted[:cut])
            score = m.transform(weighted)
            # Apply Tikhonov-regularized PCA scaling learned on training events.
            # Reuse those scales for the test interval.
            train_var = np.var(score[:cut], axis=0, keepdims=True)
            reg_fraction = 0.06  # Relative scale regularization.
            reg_sd = np.sqrt(train_var + reg_fraction * max(float(train_var[0, 0]), 1e-12))
            reg_sd = reg_sd / max(float(reg_sd[0, 0]), 1e-12)
            pc1_sd = max(float(np.std(score[:cut, 0])), 1e-12)
            X = (score - score[:cut].mean(axis=0, keepdims=True)) / (pc1_sd * reg_sd)
            meta = {"pca_score_scale_rule": "train-only Tikhonov-regularized relative whitening",
                      "pca_pc1_train_sd": pc1_sd,
                      "pca_regularization_ratio": reg_fraction,
                      "pca_relative_axis_sd": reg_sd.ravel().round(9).tolist(),
                      "feature_method": "db4 DWT + KS^2-weighted PCA (adapted)",
                      "n_features": n_pcs, "wavelet": "db4", "levels": 3,
                      "ks_weights_power": 2,
                      "pca_variance": float(m.explained_variance_ratio_.sum()),
                      "each_pc_variance": m.explained_variance_ratio_.tolist(),
                      "ks_ranked_indices": np.argsort(-D, kind="stable")[:10].tolist(),
                      "ks_ranked_D": np.sort(D)[-10:][::-1].round(6).tolist(),
                      "feature_fit_spikes": cut}
        else:
            usable = D.copy()
            usable[usable <= 0] = -np.inf
            chosen = np.argsort(-usable, kind="stable")[:int(wavelet_coeffs)]
            if len(chosen) != int(wavelet_coeffs) or not np.isfinite(usable[chosen]).all():
                raise ValueError("Insufficient variable wavelet coefficients")
            X = StandardScaler().fit(coeff[:cut, chosen]).transform(coeff[:, chosen])
            # Normalize KS weights relative to the training-set maximum.
            ks_scale = D[chosen] / max(float(np.max(D[chosen])), 1e-12)
            X = X * ks_scale[None, :]
            label = ("db4" if mode == "db4_ks" else "Haar (historical)")
            meta = {"feature_method": label + " DWT + KS-D top coefficients",
                      "n_features": int(wavelet_coeffs), "wavelet": label,
                      "levels": (3 if mode == "db4_ks" else 6),
                      "wavelet_selected_indices": chosen.tolist(),
                      "wavelet_selected_KS_D": D[chosen].round(6).tolist(),
                      "wavelet_relative_ks_weights": ks_scale.round(6).tolist(),
                      "pca_variance": None, "each_pc_variance": [],
                      "feature_fit_spikes": cut}
    else:
        raise ValueError(f"Unknown feature mode: {mode}")
    if X.shape[0] != len(waves) or not np.isfinite(X).all():
        raise ValueError("Invalid output of feature transformer")
    return np.asarray(X, dtype=np.float64), meta
