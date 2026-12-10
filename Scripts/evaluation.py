"""Reference matching, benchmark evaluation, and checkpointed analysis."""
from __future__ import annotations

import hashlib
import json
import os
import platform
import time
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import scipy
import sklearn
from scipy.optimize import linear_sum_assignment
from scipy.stats import kstest
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (adjusted_rand_score, adjusted_mutual_info_score,
                             balanced_accuracy_score, confusion_matrix, f1_score,
                             silhouette_score)
from sklearn.mixture import GaussianMixture
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .clustering import Config, METHODS, fit_method, _gmm
from .preprocessing import read_mat, detect, features, _haar_coefficients
from .plotting import (_plot_comparison, plot_signal_processing, plot_pca_and_reference,
                       plot_method_waveforms, plot_reference_contingencies,
                       plot_session_summary, plot_sensitivity_summary,
                       plot_feature_configurations, plot_event_scores, plot_feature_ablation,
                       plot_threshold_comparison, plot_identifiability, plot_pca_dimensions)


def json_safe(v: Any):
    if isinstance(v, dict):
        return {str(k): json_safe(val) for k, val in v.items()}
    if isinstance(v, (tuple, list)):
        return [json_safe(val) for val in v]
    if isinstance(v, np.ndarray):
        return json_safe(v.tolist())
    if isinstance(v, np.generic):
        return json_safe(v.item())
    if isinstance(v, float) and not np.isfinite(v):
        return None
    if isinstance(v, Path):
        return str(v)
    return v


def match_onsets_to_peaks(peaks, reference, cfg):
    """Match reference onsets to detected peaks by expected latency.

    Candidate pairs are ordered by absolute latency error and assigned greedily,
    with one-to-one matching enforced."""
    peaks = np.asarray(peaks, dtype=np.int64)
    ref = np.asarray(reference, dtype=np.int64)
    edges = []
    for j, t in enumerate(ref):
        lo = np.searchsorted(peaks, t + cfg.onset_peak_min_samples, side="left")
        hi = np.searchsorted(peaks, t + cfg.onset_peak_max_samples, side="right")
        for i in range(lo, hi):
            edges.append((abs((int(peaks[i]) - int(t)) - cfg.onset_peak_center_samples), i, j))
    edges.sort()
    pi = []
    ti = []
    seenp = set()
    seent = set()
    for err, i, j in edges:
        if i not in seenp and j not in seent:
            pi.append(i)
            ti.append(j)
            seenp.add(i)
            seent.add(j)
    if not pi:
        return np.array([], dtype=int), np.array([], dtype=int)
    order = np.argsort(pi)
    return np.asarray(pi, dtype=int)[order], np.asarray(ti, dtype=int)[order]


def detection_summary(peaks, ref, cls, pi, ti):
    tp = len(pi)
    n_ref = len(ref)
    n_pred = len(peaks)
    prec = tp / n_pred if n_pred else 0.
    rec = tp / n_ref if n_ref else 0.
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.
    nonzero_total = int(np.sum(cls > 0))
    nonzero_matched = int(np.sum(cls[ti] > 0))
    return {"tp_annotated": tp, "fp_unmatched": n_pred - tp, "fn_annotated": n_ref - tp,
                "precision_annotated": prec, "recall_annotated": rec, "f1_annotated": f1,
                # Recovery fractions use the supplied reference events.
                "annotated_match_fraction_of_detections": prec,
                "annotated_event_recovery_fraction": rec,
                "annotated_match_harmonic_summary": f1,
                "matched_class_counts": {int(k): int(v) for k, v in zip(*np.unique(cls[ti],
                    return_counts=True))},
                "reference_class_counts": {int(k): int(v) for k, v in zip(*np.unique(cls,
                    return_counts=True))},
                "n_nonzero_reference": nonzero_total, "n_nonzero_matched": nonzero_matched,
                "recall_nonzero_annotated": (nonzero_matched / nonzero_total if nonzero_total else None),
                "caveat": "class 0 semantics unverified; not certified single-neuron ground truth"}


def rpv_by_cluster(peaks, labels, fs, ref_ms):
    out = []
    for lab in np.unique(labels):
        if lab < 0:
            continue  # Keep HDBSCAN outliers separate from assigned clusters.
        p = np.sort(peaks[labels == lab])
        isi = np.diff(p) / fs * 1000.
        n = int((isi < ref_ms).sum())
        d = int(len(isi))
        out.append({"label": int(lab), "n_spikes": len(p), "rpv_count": n, "intervals": d,
                        "rpv_fraction": (n / d if d else None)})
    return out


def metric_dict(X, det, rec, labels, pi, ti, cfg):
    nonnoise = labels >= 0
    unique = np.unique(labels[nonnoise])
    ncl = len(unique)
    cls = rec["cls"]
    tr = cls[ti] if len(ti) else np.array([], dtype=int)
    valid = (tr > 0)
    ari_all = adjusted_rand_score(tr,
        labels[pi]) if ncl > 0 and len(ti) >= 10 and len(np.unique(tr)) >= 2 else np.nan
    if ncl > 0 and valid.sum() >= 10 and len(np.unique(tr[valid])) >= 2:
        ari = float(adjusted_rand_score(tr[valid], labels[pi][valid]))
        ami = float(adjusted_mutual_info_score(tr[valid], labels[pi][valid]))
    else:
        ari, ami = np.nan, np.nan
    # Retain noise category -1 when computing all-event ARI.
    rpv = rpv_by_cluster(det["peaks"], labels, rec["fs"], cfg.rpv_ms)
    weighted = sum(x["rpv_count"] for x in rpv) / max(1, sum(x["intervals"] for x in rpv))
    # Waveform SNR is reported as a descriptive statistic.
    wave = det["waves"]
    sigma = det["sigma"]
    snrs = []
    for k in unique:
        if np.sum(labels == k) >= 2:
            avg = wave[labels == k].mean(axis=0)
            snrs.append(float(np.ptp(avg) / (2 * max(sigma, 1e-9))))
    sil = np.nan
    if ncl >= 2 and nonnoise.sum() >= 40:
        zlabels = labels[nonnoise]
        if min(np.unique(zlabels, return_counts=True)[1]) >= 2:
            try:
                sil = float(silhouette_score(X[nonnoise], zlabels, sample_size=min(750,
                    int(nonnoise.sum())), random_state=cfg.seed))
            except ValueError:
                pass
    assigned_match = (labels[pi] >= 0) if len(pi) else np.array([], dtype=bool)
    ari_assigned_only = (float(adjusted_rand_score(tr[assigned_match],
        labels[pi][assigned_match]))
        if ncl > 0 and assigned_match.sum() >= 10 and len(np.unique(tr[assigned_match])) >= 2 else np.nan)
    return {"k": ncl, "noise_frac": float(np.mean(~nonnoise)),
                "assigned_reference_coverage": float(assigned_match.mean()) if len(pi) else np.nan,
                "ari_assigned_only": ari_assigned_only,
                "ari_annotated_all": float(ari_all), "ari_nonzero_matched": float(ari),
                "ami_nonzero_matched": float(ami), "n_nonzero_matched": int(valid.sum()),
                "silhouette": sil, "rpv_fraction": weighted,
                "rpv_count": int(sum(x["rpv_count"] for x in rpv)),
                "mean_waveform_snr_peak_to_peak": float(np.mean(snrs)) if snrs else np.nan,
                "min_cluster_size": int(min([np.sum(labels == i) for i in unique])) if len(unique) else 0,
                "cluster_qc": rpv}


def bootstrap_ari(ref, labels, n=100, seed=2019):
    """Stratified event bootstrap for exploratory matched-event ARI intervals."""
    ref = np.asarray(ref)
    labels = np.asarray(labels)
    if len(np.unique(ref)) < 2 or len(ref) < 25:
        return [np.nan, np.nan]
    rng = np.random.default_rng(seed)
    ix = [np.flatnonzero(ref == a) for a in np.unique(ref)]
    values = []
    for _ in range(n):
        sel = np.concatenate([rng.choice(i, len(i), replace=True) for i in ix])
        values.append(adjusted_rand_score(ref[sel], labels[sel]))
    return list(np.percentile(values, [2.5, 97.5]).astype(float))


def template_holdout(waves, cfg, seed):
    """Chronological holdout template matching for evaluation."""
    n = int(.7 * len(waves))
    if n < cfg.fixed_k * 10 or n >= len(waves):
        return {"status": "insufficient events"}
    a = waves[:n].astype("float64")
    b = waves[n:].astype("float64")
    km = KMeans(n_clusters=cfg.fixed_k, n_init=10, random_state=seed).fit(a)
    d2 = ((b[:, None, :] - km.cluster_centers_[None, :, :])**2).sum(axis=2)
    lab = d2.argmin(axis=1)
    return {"status": "ok", "train_events": n, "test_events": len(b),
                "mean_squared_template_distance": float(d2[np.arange(len(b)), lab].mean()),
                "assigned_template_count": int(len(np.unique(lab))),
                "limitation": "No true labels used in template construction; held-out feature-space distortion only"}


def analyze_session(path, out, cfg, methods=METHODS, seed=None, plot=True):
    seed = cfg.seed if seed is None else seed
    rec = read_mat(Path(path), cfg)
    det = detect(rec, cfg)
    if len(det["peaks"]) < max(30, cfg.fixed_k * 8):
        raise ValueError("Too few detected waveforms")
    X, pc = features(det["waves"], cfg.n_pcs, mode=cfg.feature_method,
        wavelet_coeffs=cfg.wavelet_coeffs)
    pi, ti = match_onsets_to_peaks(det["peaks"], rec["ref"], cfg)
    detect_stats = detection_summary(det["peaks"], rec["ref"], rec["cls"], pi, ti)
    summary = {"dataset": rec["name"], "sha256": rec["source_sha256"], "fs_hz": rec["fs"],
        "dt_ms": rec["dt_ms"],
                 "duration_s": rec["duration_s"], "n_samples": rec["n_samples"],
                 "reference_hist": rec["reference_hist"], "n_detected": det["n_detected"],
                 "noise_sigma": det["sigma"], "feature_extraction": pc,
                 "detection": detect_stats,
                 "offset_window_samples": [cfg.onset_peak_min_samples,
                     cfg.onset_peak_max_samples],
                 "observed_offset_samples": (det["peaks"][pi].astype(int) - rec["ref"][ti]).tolist()[:100],
                 "reference_notes": "timing index base and class 0 biological meaning unresolved"}
    rows = []
    labels_dict = {}
    details = {}
    figure_folder = out / rec["name"]
    if plot:
        figure_folder.mkdir(parents=True, exist_ok=True)
        plot_signal_processing(rec, det, cfg, figure_folder / "01_preprocessing_detection.png")
        plot_pca_and_reference(rec, det, X, pi, ti, cfg,
            figure_folder / "02_pca_reference_audit.png")
    for method in methods:
        lab, meta = fit_method(method, X, cfg, seed)
        m = metric_dict(X, det, rec, lab, pi, ti, cfg)
        ref = rec["cls"][ti]
        good = (ref > 0)
        if good.sum() >= 25 and len(np.unique(ref[good])) >= 2:
            ci = bootstrap_ari(ref[good], lab[pi][good], n=100, seed=seed)
        else:
            ci = [np.nan, np.nan]
        row = {"dataset": rec["name"], "method": method, **{k: v for k,
            v in m.items() if k != "cluster_qc"},
                 "ci_ari_low": ci[0], "ci_ari_high": ci[1],
                 "k_cap_hit": bool(meta.get("k_cap_hit", False)),
                 "fit_s": meta["wall_seconds"], "n_detected": len(det["peaks"]),
                 "pca_retained": pc.get("pca_variance"),
                 "feature_method": pc["feature_method"],
                 "detection_f1_annotated": detect_stats["f1_annotated"],
                 "detection_recall_nonzero": detect_stats["recall_nonzero_annotated"]}
        rows.append(row)
        labels_dict[method] = lab
        details[method] = {"meta": meta, "qc": m["cluster_qc"]}
        if plot:
            per_method = figure_folder / "per_method"
            per_method.mkdir(parents=True, exist_ok=True)
            methodslug = method.lower().replace(" ", "_").replace("-", "_")
            plot_method_waveforms(rec, det, X, lab, method, meta, cfg,
                per_method / f"{methodslug}_waveforms.png")
    summary["template_holdout"] = template_holdout(det["waves"], cfg, seed)
    summary["detector_audit"] = {
       "nonzero_reference_recall": detect_stats["recall_nonzero_annotated"],
       "class0_reference_recall": int(np.sum(rec["cls"][ti] == 0)) / max(1,
           int(np.sum(rec["cls"] == 0))),
       "matched_class_counts": detect_stats["matched_class_counts"],
       "limitation": "Code 0 semantics and annotation completeness unverified."}

    summary["method_details"] = details
    if plot:
        _plot_comparison(out / f"{rec["name"]}_nine_methods.png", X, labels_dict, seed)
        _plot_comparison(figure_folder / "03_nine_method_comparison.png", X, labels_dict, seed)
        plot_reference_contingencies(rec, labels_dict, pi, ti,
            figure_folder / "04_reference_contingency.png")
        plot_session_summary(rec, rows, figure_folder / "05_method_quality_summary.png")
    np.savez_compressed(out / f"{rec["name"]}_labels.npz", detected_peak_samples=det["peaks"],
                        reference_match_pred_indices=pi.astype(np.int32),
                        reference_match_ref_indices=ti.astype(np.int32),
                        reference_class=rec["cls"],
                        **{"label_" + k.lower().replace(" ", "_").replace("-",
                            "_"): v.astype(np.int16) for k, v in labels_dict.items()})
    # Release recording arrays before processing the next file.
    return summary, rows


def stability_session(path, cfg, seeds=range(2019, 2029), methods=METHODS):
    rec = read_mat(Path(path), cfg)
    det = detect(rec, cfg)
    X, _ = features(det["waves"], cfg.n_pcs, mode=cfg.feature_method,
        wavelet_coeffs=cfg.wavelet_coeffs)
    rows = []
    for method in methods:
        labs = []
        counts = []
        runtimes = []
        for seed in seeds:
            label, meta = fit_method(method, X, cfg, int(seed))
            labs.append(label)
            counts.append(len(set(label) - {-1}))
            runtimes.append(meta["wall_seconds"])
        a = labs[0]
        agreement = [adjusted_rand_score(a, lab) for lab in labs[1:]]
        rows.append({"dataset": rec["name"], "method": method, "n_seeds": len(labs),
                         "k_min": min(counts), "k_max": max(counts),
                         "k_values": ",".join(map(str, counts)),
                         "mean_pairwise_to_first_ARI": np.mean(agreement) if agreement else 1.,
                         "min_pairwise_to_first_ARI": np.min(agreement) if agreement else 1.,
                         "mean_fit_s": float(np.mean(runtimes))})
    return rows


def sensitivity_session(path, cfg, methods=METHODS):
    """Vary detection threshold and PCA dimension one factor at a time."""
    rec = read_mat(Path(path), cfg)
    rows = []
    for threshold in cfg.sensitivity_thresholds:
        c = replace(cfg, threshold_sigma=threshold)
        det = detect(rec, c)
        if len(det["peaks"]) < 50:
            continue
        X, _ = features(det["waves"], cfg.n_pcs, mode=cfg.feature_method,
            wavelet_coeffs=cfg.wavelet_coeffs)
        pi, ti = match_onsets_to_peaks(det["peaks"], rec["ref"], c)
        for method in methods:
            lab, meta = fit_method(method, X, c, c.seed)
            m = metric_dict(X, det, rec, lab, pi, ti, c)
            rows.append({"dataset": rec["name"], "axis": "threshold", "value": threshold,
                "method": method,
                             "k": m["k"], "ari_nonzero_matched": m["ari_nonzero_matched"],
                             "n_detected": len(lab), "noise_fraction": m["noise_frac"]})
    det = detect(rec, cfg)
    for n_pcs in cfg.sensitivity_pcs:
        c = replace(cfg, n_pcs=n_pcs)
        X, _ = features(det["waves"], n_pcs, mode="pca")
        pi, ti = match_onsets_to_peaks(det["peaks"], rec["ref"], c)
        for method in methods:
            lab, meta = fit_method(method, X, c, c.seed)
            m = metric_dict(X, det, rec, lab, pi, ti, c)
            rows.append({"dataset": rec["name"], "axis": "n_pcs", "value": n_pcs,
                "method": method,
                             "k": m["k"], "ari_nonzero_matched": m["ari_nonzero_matched"],
                             "n_detected": len(lab), "noise_fraction": m["noise_frac"]})
    return rows


def method_specific_sensitivity_session(path, cfg):
    """Sweep method-specific parameters and record clustering diagnostics."""
    rec = read_mat(Path(path), cfg)
    det = detect(rec, cfg)
    X, _ = features(det["waves"], cfg.n_pcs, mode=cfg.feature_method,
        wavelet_coeffs=cfg.wavelet_coeffs)
    pi, ti = match_onsets_to_peaks(det["peaks"], rec["ref"], cfg)
    experiments = []
    for m in (1.5, 2., 3., 5.):
        experiments.append(("Fuzzy C-means", "fcm_m", m, replace(cfg, fcm_m=m)))
    for a in (.01, .025):
        experiments.append(("G-means", "gmeans_alpha", a, replace(cfg, gmeans_alpha=a)))
    for p in (4, 8):
        experiments.append(("PG-means", "pg_n_projections", p, replace(cfg,
            pg_n_projections=p)))
    # Sensitivity follows the active DP-means penalty path.
    for scale in (0.8, 1.0, 1.25):
        search_grid = tuple(float(scale * q) for q in cfg.dp_lambda_multipliers)
        experiments.append(("DP-means", "lambda_grid_scale", scale,
                            replace(cfg, dp_lambda_multipliers=search_grid)))
    for n in (20, 35, 50):
        experiments.append(("HDBSCAN", "min_cluster_size", n, replace(cfg,
            hdbscan_min_cluster_size=n)))
    rows = []
    for method, name, value, c in experiments:
        lab, meta = fit_method(method, X, c, c.seed)
        m = metric_dict(X, det, rec, lab, pi, ti, c)
        rows.append({"dataset": rec["name"], "method": method, "parameter": name,
            "value": value,
                         "k": m["k"], "noise_fraction": m["noise_frac"],
                         "k_cap_hit": bool(meta.get("k_cap_hit", False)),
                         "ari_nonzero_matched": m["ari_nonzero_matched"]})
    return rows


def polarity_sensitivity_session(path, cfg, polarities=("positive", "negative", "absolute")):
    rec = read_mat(Path(path), cfg)
    rows = []
    for pol in polarities:
        c = replace(cfg, polarity=pol)
        det = detect(rec, c)
        pi, ti = match_onsets_to_peaks(det["peaks"], rec["ref"], c)
        m = detection_summary(det["peaks"], rec["ref"], rec["cls"], pi, ti)
        rows.append({"dataset": rec["name"], "polarity": pol, "n_detected": len(det["peaks"]),
                         "annotated_f1": m["f1_annotated"],
                         "nonzero_recall": m["recall_nonzero_annotated"]})
    return rows


def null_shuffle_session(path, cfg, methods=("K-means", "GMM-ICL"), n_permutations=250):
    """Compare observed ARI with permuted reference annotations."""
    rec = read_mat(Path(path), cfg)
    det = detect(rec, cfg)
    X, _ = features(det["waves"], cfg.n_pcs, mode=cfg.feature_method,
        wavelet_coeffs=cfg.wavelet_coeffs)
    pi, ti = match_onsets_to_peaks(det["peaks"], rec["ref"], cfg)
    ref = rec["cls"][ti]
    ok = ref > 0
    rows = []
    rng = np.random.default_rng(cfg.seed)
    for method in methods:
        labels, _ = fit_method(method, X, cfg, cfg.seed)
        if ok.sum() < 30 or len(np.unique(ref[ok])) < 2:
            continue
        obs = float(adjusted_rand_score(ref[ok], labels[pi][ok]))
        sh = np.array([adjusted_rand_score(rng.permutation(ref[ok]), labels[pi][ok])
                     for _ in range(n_permutations)])
        rows.append({"dataset": rec["name"], "method": method, "ari_observed": obs,
                         "shuffled_ari_mean": float(np.mean(sh)),
                         "permutation_p_one_sided": float((1 + np.sum(sh >= obs)) / (1 + n_permutations)),
                         "n_permutations": n_permutations})
    return rows


def alignment_sensitivity_session(path, cfg, windows=((12, 36), (17, 31), (10, 40))):
    rec = read_mat(Path(path), cfg)
    det = detect(rec, cfg)
    rows = []
    for lo, hi in windows:
        c = replace(cfg, onset_peak_min_samples=lo, onset_peak_max_samples=hi)
        pi, ti = match_onsets_to_peaks(det["peaks"], rec["ref"], c)
        s = detection_summary(det["peaks"], rec["ref"], rec["cls"], pi, ti)
        rows.append({"dataset": rec["name"], "window_low": lo, "window_high": hi,
                         "annotated_f1": s["f1_annotated"],
                         "nonzero_recall": s["recall_nonzero_annotated"],
                         "matched": s["tp_annotated"]})
    return rows


def run_all(data_dir, out_dir, cfg=Config(), do_stability=True, do_sensitivity=True,
    do_alignment=True,
            methods=METHODS, recordings=(1, 2, 3, 4, 5)):
    data_dir = Path(data_dir)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    missing = [str(data_dir / f"simulation_{i}.mat") for i in recordings if not (data_dir / f"simulation_{i}.mat").exists()]
    if missing:
        raise FileNotFoundError("Missing inputs: " + ", ".join(missing))
    rows = []
    summaries = []
    stability = []
    sensitivity = []
    alignment = []
    polarities = []
    nulls = []
    methodparam = []
    for idx in recordings:
        p = data_dir / f"simulation_{idx}.mat"
        print(f"\n=== {p.name}: primary 9-method analysis ===", flush=True)
        summ, res = analyze_session(p, out_dir, cfg, methods=methods)
        summaries.append(summ)
        rows.extend(res)
        # Save a checkpoint after each recording.
        pd.DataFrame(rows).to_csv(out_dir / "comparison.csv", index=False)
        with open(out_dir / "diagnostics.json", "w") as f:
            json.dump(json_safe({"config": asdict(cfg), "sessions": summaries}), f, indent=2)
        if do_stability:
            print("  seed stability", flush=True)
            stability.extend(stability_session(p, cfg, range(cfg.seed,
                cfg.seed + cfg.stability_seeds), methods=methods))
            pd.DataFrame(stability).to_csv(out_dir / "seed_stability.csv", index=False)
        if do_sensitivity:
            print("  detector threshold + PCA baseline sensitivity", flush=True)
            sensitivity.extend(sensitivity_session(p, cfg, methods=methods))
            pd.DataFrame(sensitivity).to_csv(out_dir / "parameter_sensitivity.csv",
                index=False)
            methodparam.extend(method_specific_sensitivity_session(p, cfg))
            pd.DataFrame(methodparam).to_csv(out_dir / "method_parameter_sensitivity.csv",
                index=False)
        if do_alignment:
            alignment.extend(alignment_sensitivity_session(p, cfg))
            pd.DataFrame(alignment).to_csv(out_dir / "onset_alignment_sensitivity.csv",
                index=False)
            polarities.extend(polarity_sensitivity_session(p, cfg))
            pd.DataFrame(polarities).to_csv(out_dir / "polarity_sensitivity.csv", index=False)
            nulls.extend(null_shuffle_session(p, cfg))
            pd.DataFrame(nulls).to_csv(out_dir / "reference_label_permutation_control.csv",
                index=False)
        if do_sensitivity:
            plot_sensitivity_summary(out_dir, p.stem)
        print("  completed, saved checkpoint", flush=True)
    manifest = {"project_source_year": 2019,
                  "result_status": "five simulated recordings processed under the configured analysis",
                  "config": asdict(cfg), "python": platform.python_version(),
                  "numpy": np.__version__,
                  "scipy": scipy.__version__, "sklearn": sklearn.__version__,
                  "methods": list(methods), "datasets": list(recordings),
                  "visualization": "Saved figures include filtered traces, waveform features, cluster assignments, and sensitivity checks.",
                  "limitations": ["samplingInterval ms interpretation pending external provenance",
                               "reference class 0 semantics not verified",
                               "reference event onset sample indexing requires confirmation",
                               "PG-means is documented holdout KS variant",
                               "X-means is documented BIC-split implementation",
                               "RPV is not a validated neuron-isolation certificate",
                               "ICL is approximate soft-entropy ICL and need not recover reference class count",
                               "DP-means radius multiplier and Tikhonov ratio are fixed heuristic choices",
                               "event-level bootstrap intervals do not account for neuronal dependence"]}
    (out_dir / "manifest.json").write_text(json.dumps(json_safe(manifest), indent=2))
    print("\nAnalysis complete. Results directory:", out_dir.resolve(), flush=True)
    return pd.DataFrame(rows)


def fixed_k_benchmark(path, cfg, ks=(2, 3, 4, 5), seed=None):
    """Compare four fixed-K methods on the same detected events and features.

    All tested values of K are retained in the result table."""
    seed = cfg.seed if seed is None else seed
    rec = read_mat(Path(path), cfg)
    det = detect(rec, cfg)
    X, _ = features(det["waves"], cfg.n_pcs, mode=cfg.feature_method,
        wavelet_coeffs=cfg.wavelet_coeffs)
    pi, ti = match_onsets_to_peaks(det["peaks"], rec["ref"], cfg)
    out = []
    for k in ks:
        c = replace(cfg, fixed_k=k)
        labels_at_k = {}
        for method in ("K-means", "Fuzzy C-means", "SOM", "GMM-fixed-K"):
            if method == "GMM-fixed-K":
                gm = _gmm(X, k, seed, n_init=4)
                labs = gm.predict(X)
            else:
                labs, _ = fit_method(method, X, c, seed)
            labels_at_k[method] = labs
            metr = metric_dict(X, det, rec, labs, pi, ti, c)
            out.append({"dataset": rec["name"], "K_prespecified": int(k), "method": method,
                       "observed_clusters": metr["k"],
                       "nonzero_ARI": metr["ari_nonzero_matched"],
                       "all_annotated_ARI": metr["ari_annotated_all"],
                       "silhouette": metr["silhouette"], "noise_fraction": metr["noise_frac"]})
        for item in out[-4:]:
            item["partition_ARI_vs_Kmeans_same_K"] = float(adjusted_rand_score(
                labels_at_k["K-means"], labels_at_k[item["method"]]))
    return out


def cross_method_audit(comparison, stability=None):
    """Summarize disagreements, cluster-count limits, and unstable assignments."""
    rows = []
    for _, r in comparison.iterrows():
        flags = []
        if bool(r.get("k_cap_hit", False)):
            flags.append("K_LIMIT_REACHED")
        if int(r["k"]) == 0:
            flags.append("NO_DENSE_CLUSTERS")
        if int(r["k"]) == 1:
            flags.append("ONE_CLUSTER")
        if float(r["noise_frac"]) > .4:
            flags.append("HIGH_OUTLIER_FRACTION")
        if np.isfinite(r["ari_nonzero_matched"]) and r["ari_nonzero_matched"] < 0.15:
            flags.append("LOW_NONZERO_REFERENCE_AGREEMENT")
        if stability is not None and len(stability):
            a = stability[(stability.dataset == r.dataset) & (stability.method == r.method)]
            if len(a) and float(a.iloc[0]["mean_pairwise_to_first_ARI"]) < .7:
                flags.append("INITIALIZATION_SENSITIVE")
        rows.append({"dataset": r.dataset, "method": r.method,
            "flags": "; ".join(flags) if flags else "NONE"})
    return pd.DataFrame(rows)


def extended_run(data_dir, out_dir, cfg=Config(), do_full=True, methods=METHODS, recordings=(1,
    2, 3, 4, 5)):
    """Run the nine-method comparison and fixed-K controls.

    The short mode omits supplementary sensitivity sweeps."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    comp = run_all(data_dir, out_dir, cfg, do_stability=do_full,
                 do_sensitivity=do_full, do_alignment=do_full,
                 methods=methods, recordings=recordings)
    shared = []
    for i in recordings:
        shared.extend(fixed_k_benchmark(Path(data_dir) / f"simulation_{i}.mat", cfg))
        pd.DataFrame(shared).to_csv(out_dir / "same_K_control.csv", index=False)
    stability = pd.read_csv(out_dir / "seed_stability.csv") if (out_dir / "seed_stability.csv").exists() and do_full else None
    audit = cross_method_audit(comp, stability)
    audit.to_csv(out_dir / "failure_flags.csv", index=False)
    return comp, pd.DataFrame(shared), audit


FEATURE_CONFIGS = (
    ("db4-KS2-weighted-PCA5", "db4_ks_weighted_pca", 5),
    ("db4-KS10", "db4_ks", 5),
    ("Haar-KS10", "haar_ks", 5),
)



def feature_config_holdout_benchmark(data_dir, out_dir, cfg=Config(), recordings=(1, 2, 3, 4,
    5),
                                     k_max=8, n_init=2, max_iter=180):
    """Compare three feature representations with a chronological 70/30 split."""
    out_dir = Path(out_dir) / "feature_config_comparison"
    out_dir.mkdir(parents=True, exist_ok=True)
    records = []
    bic_rows = []
    audit = []
    for index in recordings:
        rec = read_mat(Path(data_dir) / f"simulation_{index}.mat", cfg)
        det = detect(rec, cfg)
        n = len(det["waves"])
        cutoff = max(30, min(n - 5, int(.70 * n)))
        pi, ti = match_onsets_to_peaks(det["peaks"], rec["ref"], cfg)
        in_test = pi >= cutoff
        matched_test_pred = pi[in_test] - cutoff
        reference_test = rec["cls"][ti[in_test]]
        nonzero = reference_test > 0
        audit.append({"dataset": rec["name"], "events_detected": n, "train_events": cutoff,
                          "test_events": n - cutoff, "test_matched": len(reference_test),
                          "matched_test_nonzero": int(nonzero.sum()),
                          "reference_codes": sorted(set(rec["cls"].tolist()))})
        for display_name, mode, embedding_dim in FEATURE_CONFIGS:
            X, meta = features(det["waves"], n_pcs=embedding_dim, mode=mode,
                            wavelet_coeffs=10, fit_fraction=.70)
            assert meta["feature_fit_spikes"] == cutoff and len(X) == n
            train, test = X[:cutoff], X[cutoff:]
            gmm_candidates = []
            for k in range(1, min(int(k_max), cutoff // 20) + 1):
                gm = GaussianMixture(n_components=k, covariance_type="full",
                                   reg_covar=1e-3, n_init=n_init, max_iter=max_iter,
                                   random_state=cfg.seed, init_params="kmeans").fit(train)
                b = float(gm.bic(train))
                tau = gm.predict_proba(train)
                h = -float(np.sum(tau * np.log(np.clip(tau, 1e-12, 1.0))))
                icl = b + 2.0 * h
                bic_rows.append({"dataset": rec["name"], "configuration": display_name,
                                     "K": k, "train_BIC": b, "train_ICL": icl,
                                     "train_soft_entropy": h,
                                     "converged": bool(gm.converged_)})
                gmm_candidates.append((icl, b, k, gm))
            best_icl, raw_bic, best_k, best_model = min(gmm_candidates, key=lambda it:it[0])
            best_bic, k_bic, bic_model = min(((b, k, model) for icl, b, k,
                model in gmm_candidates), key=lambda it:it[0])
            bic_test_predictions = bic_model.predict(test)
            test_predictions = best_model.predict(test)
            pred_matched = test_predictions[matched_test_pred]
            enough = int(nonzero.sum()) >= 10 and len(np.unique(reference_test[nonzero])) >= 2
            ari_nonzero = (float(adjusted_rand_score(reference_test[nonzero],
                pred_matched[nonzero]))
                         if enough else np.nan)
            ami_nonzero = (float(adjusted_mutual_info_score(reference_test[nonzero],
                pred_matched[nonzero]))
                         if enough else np.nan)
            ari_all = (float(adjusted_rand_score(reference_test, pred_matched))
                     if len(reference_test) >= 10 and len(np.unique(reference_test)) >= 2 else np.nan)
            pred_bic = bic_test_predictions[matched_test_pred]
            ari_nonzero_bic = (float(adjusted_rand_score(reference_test[nonzero],
                pred_bic[nonzero])) if enough else np.nan)
            ari_all_bic = (float(adjusted_rand_score(reference_test,
                pred_bic)) if len(reference_test) >= 10 and len(np.unique(reference_test)) >= 2 else np.nan)
            r = {"dataset": rec["name"], "configuration": display_name,
                   "K_selected": int(best_k), "K_limit_reached": bool(best_k == k_max),
                   "K_selected_BIC": int(k_bic), "K_selected_ICL": int(best_k),
                   "train_BIC": raw_bic, "train_BIC_global_min": best_bic,
                   "train_ICL": best_icl,
                   "ARI_nonzero_heldout_BIC": ari_nonzero_bic,
                   "ARI_all_codes_heldout_BIC": ari_all_bic,
                   "ARI_nonzero_heldout": ari_nonzero,
                   "AMI_nonzero_heldout": ami_nonzero, "ARI_all_codes_heldout": ari_all,
                   "n_matched_test": int(len(reference_test)),
                   "n_matched_nonzero_test": int(nonzero.sum()),
                   "n_test_detected": int(len(test)), "train_event_count": int(cutoff),
                   "n_features": int(X.shape[1]),
                   "feature_fit_events": meta["feature_fit_spikes"],
                   "feature_details": json.dumps(json_safe(meta)),
                   "model_converged": bool(best_model.converged_)}
            records.append(r)
            # Durable partial progress in the current run directory (never treated as final results).
            progress_csv = out_dir / "GMM_ICL_FEATURE_CONFIG_HOLDOUT_IN_PROGRESS.csv"
            progress_json = out_dir / "FEATURE_CONFIG_PROGRESS.json"
            partial_path = progress_csv.with_suffix(".tmp")
            pd.DataFrame(records).to_csv(partial_path, index=False)
            partial_path.replace(progress_csv)
            progress_json.write_text(json.dumps({"status": "IN_PROGRESS",
                "completed": len(records),
                "expected": len(recordings) * len(FEATURE_CONFIGS),
                "last_dataset": rec["name"],
                "last_configuration": display_name}, indent=2), encoding="utf-8")
            print(f"Feature configurations: {len(records)}/{len(recordings)*len(FEATURE_CONFIGS)} completed", flush=True)
            print(f"{rec["name"]:12s} | {display_name:22s} | K={best_k} | "
                  f"ARI(nonzero)={ari_nonzero:.3f} | ARI(all)={ari_all:.3f}", flush=True)
    frame = pd.DataFrame(records)
    bic = pd.DataFrame(bic_rows)
    frame.to_csv(out_dir / "GMM_ICL_FEATURE_CONFIG_HOLDOUT.csv", index=False)
    bic.to_csv(out_dir / "TRAIN_ONLY_BIC_ICL_CURVES.csv", index=False)
    pd.DataFrame(audit).to_csv(out_dir / "ANNOTATION_AND_SPLIT_COUNTS.csv", index=False)
    plot_feature_configurations(frame, bic, out_dir, k_max, FEATURE_CONFIGS)
    manifest = {"configurations": [name for name, _, _ in FEATURE_CONFIGS],
                  "split": "First 70% of detected peaks for fitting, last 30% for evaluation",
                  "selection": "Training ICL=BIC+2*soft entropy only; raw BIC comparator logged; no reference labels used",
                  "fixed_detection": "4 sigma / same peaks for three feature configurations",
                  "k_grid": [1, int(k_max)],
                  "limitation": "Model family shortlisted post hoc on these same five recordings; independent validation is required",
                  "annotation_zero": "Unresolved biological meaning; both nonzero and all-coded ARI reported",
                  "source_recordings": [f"simulation_{i}.mat" for i in recordings]}
    (out_dir / "METHOD_SELECTION_PROVENANCE.json").write_text(json.dumps(manifest, indent=2))
    assert len(frame) == len(recordings) * len(FEATURE_CONFIGS), "Feature comparison incomplete"
    (out_dir / "FEATURE_CONFIG_PROGRESS.json").write_text(json.dumps({"status": "COMPLETE",
        "completed": len(frame), "expected": len(recordings) * len(FEATURE_CONFIGS)},
        indent=2), encoding="utf-8")
    # Remove only explicitly named ephemeral in-progress file after final verified CSV exists.
    (out_dir / "GMM_ICL_FEATURE_CONFIG_HOLDOUT_IN_PROGRESS.csv").unlink(missing_ok=True)
    return frame, bic


def _icl_training_fit(X_train, cfg, seed):
    """Fit GMM model order using training feature vectors."""
    candidates = []
    for k in range(1, min(cfg.max_k, len(X_train) // 20) + 1):
        fit = _gmm(X_train, k, seed, n_init=2)
        tau = fit.predict_proba(X_train)
        entropy = -float(np.sum(tau * np.log(np.clip(tau, 1e-12, 1.))))
        icl = float(fit.bic(X_train)) + 2 * entropy
        candidates.append((icl, k, fit))
    if not candidates:
        raise RuntimeError("Insufficient training spikes for GMM-ICL")
    return min(candidates, key=lambda a: a[0])


def _holdout_event_scores(peaks, pred_labels, reference_times, reference_classes,
                          t_start, cfg, recording_end, dataset, branch, selected_k):
    """Score held-out events, including missed references and false detections.

    A 36-sample buffer separates the chronological training and test intervals."""
    peaks = np.asarray(peaks, dtype=int)
    pred_labels = np.asarray(pred_labels, dtype=int)
    ref = np.asarray(reference_times, dtype=int)
    cls = np.asarray(reference_classes, dtype=int)
    if len(peaks) != len(pred_labels):
        raise AssertionError("One prediction per detection is required")
    if len(peaks) > 1 and np.any(np.diff(peaks) <= 0):
        raise AssertionError("Detected peaks must be strictly increasing")
    test_reference = (ref >= t_start) & (ref < recording_end - cfg.waveform_samples)
    test_prediction = (peaks >= t_start + cfg.onset_peak_min_samples) & (peaks < recording_end - cfg.waveform_samples)
    pi, ti = match_onsets_to_peaks(peaks, ref, cfg)
    eligible = test_prediction[pi] & test_reference[ti]
    pi, ti = pi[eligible], ti[eligible]
    result = []
    for task, targets in (
        ("unit_1", (1,)), ("unit_2", (2,)),
        ("two_single_units", (1, 2)), ("all_three_annotation_codes", (0, 1, 2))
    ):
        # A misassigned event contributes a false positive and a false negative.
        tp = int(np.sum(np.isin(cls[ti], targets) & (pred_labels[pi] == cls[ti])))
        n_truth = int(np.sum(test_reference & np.isin(cls, targets)))
        n_pred = int(np.sum(test_prediction & np.isin(pred_labels, targets)))
        fp, fn = n_pred - tp, n_truth - tp
        if tp > min(n_truth, n_pred) or fp < 0 or fn < 0:
            raise AssertionError("Invalid event-level TP/FP/FN accounting")
        precision = tp / n_pred if n_pred else 0.
        recall = tp / n_truth if n_truth else 0.
        f1 = 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0.
        result.append({"dataset": dataset, "branch": branch, "task": task,
                           "tp": tp, "fp": fp, "fn": fn, "n_predictions": n_pred,
                           "n_reference": n_truth, "precision": precision,
                           "recall": recall, "f1": f1,
                           "selected_k": int(selected_k)})
    return result


def two_tier_chronological_benchmark(data_dir, output_dir, cfg,
                                     recordings=(1, 2, 3, 4, 5),
                                     single_unit_sigma=4.0,
                                     multiunit_candidate_sigma=3.5,
                                     training_fraction=0.70):
    """Compare the 4-sigma detector with an auxiliary low-amplitude channel.

    Models are trained on the early segment; training annotations provide the
    cluster-to-code mapping used for evaluation. The auxiliary channel accounts
    for additional candidates between 3.5 and 4 sigma."""
    data_dir, output_dir = Path(data_dir), Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    provenance = []
    if not (0.5 <= training_fraction <= 0.85):
        raise ValueError("Chronological fit fraction must be within [0.5, 0.85]")
    if not (multiunit_candidate_sigma < single_unit_sigma):
        raise ValueError("Auxiliary amplitude threshold must be below primary threshold")
    for i in recordings:
        rec = read_mat(data_dir / f"simulation_{i}.mat", cfg)
        high = detect(rec, replace(cfg, threshold_sigma=single_unit_sigma))
        low = detect(rec, replace(cfg, threshold_sigma=multiunit_candidate_sigma))
        hpeaks = high["peaks"]
        lowpeaks = low["peaks"]
        if not np.all(np.isin(hpeaks, lowpeaks)):
            raise AssertionError("Primary detector should be nested in the auxiliary detector")
        boundary = int(training_fraction * rec["n_samples"])
        train_cut = int(np.searchsorted(hpeaks, boundary))
        if train_cut < 50 or (len(hpeaks) - train_cut) < 20:
            raise RuntimeError(f"Insufficient chronological training/test spikes: simulation_{i}")
        X, feature_meta = features(high["waves"], cfg.n_pcs,
                                   mode=cfg.feature_method, wavelet_coeffs=cfg.wavelet_coeffs,
                                   fit_fraction=train_cut / len(hpeaks))
        _, selected_k, fitted = _icl_training_fit(X[:train_cut], cfg, cfg.seed)
        predicted = fitted.predict(X)
        # Use training annotations to map clusters to reference categories.
        # PCA and ICL are fitted before this mapping.
        pi, ti = match_onsets_to_peaks(hpeaks, rec["ref"], cfg)
        train_matches = ((hpeaks[pi] < boundary - cfg.onset_peak_max_samples) &
                         (rec["ref"][ti] < boundary - cfg.onset_peak_max_samples))
        cluster_codes = np.unique(predicted)
        contingency = np.zeros((3, len(cluster_codes)), dtype=int)
        for truth, model_code in zip(rec["cls"][ti[train_matches]],
            predicted[pi[train_matches]]):
            if int(truth) in (0, 1, 2):
                j = np.flatnonzero(cluster_codes == model_code)[0]
                contingency[int(truth), j] += 1
        ri, ci = linear_sum_assignment(contingency, maximize=True)
        label_map = {int(cluster_codes[j]): int(k) for k, j in zip(ri, ci)}
        mapped = np.array([label_map.get(int(k), -1) for k in predicted], dtype=int)
        test_start = boundary + cfg.onset_peak_max_samples
        rows.extend(_holdout_event_scores(
            hpeaks, mapped, rec["ref"], rec["cls"], test_start, cfg, rec["n_samples"],
            rec["name"], "primary_4sigma", selected_k))
        low_only = lowpeaks[~np.isin(lowpeaks, hpeaks)]
        together = np.concatenate((hpeaks, low_only))
        predictions = np.concatenate((mapped, np.zeros(len(low_only), dtype=int)))
        order = np.argsort(together)
        rows.extend(_holdout_event_scores(
            together[order], predictions[order], rec["ref"], rec["cls"],
            test_start, cfg, rec["n_samples"], rec["name"],
            "two_tier_4sigma_plus_unresolved_3p5to4sigma", selected_k))
        provenance.append({"dataset": rec["name"], "n_high_detected": len(hpeaks),
                               "n_extra_unresolved": len(low_only),
                               "training_n_spikes": train_cut,
                               "selected_k": int(selected_k),
                               "label_map_evaluation_only": label_map,
                               "training_contingency": contingency.tolist(),
                               "sha256": rec["source_sha256"]})
    detail = pd.DataFrame(rows)
    summ = []
    for (branch, task), subset in detail.groupby(["branch", "task"], sort=True):
        tp, fp, fn = (int(subset[c].sum()) for c in ("tp", "fp", "fn"))
        summ.append({"branch": branch, "task": task, "tp": tp, "fp": fp, "fn": fn,
                         "precision": (tp / (tp + fp) if tp + fp else 0.),
                         "recall": (tp / (tp + fn) if tp + fn else 0.),
                         "f1": (2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0.),
                         "n_recordings": len(subset)})
    summary = pd.DataFrame(summ)
    detail.to_csv(output_dir / "END_TO_END_HELDOUT_BY_RECORDING.csv", index=False)
    summary.to_csv(output_dir / "END_TO_END_HELDOUT_MICRO_SUMMARY.csv", index=False)
    (output_dir / "end_to_end_protocol.json").write_text(json.dumps(json_safe({
       "version": "2019", "training_fraction": training_fraction,
       "unit_threshold_sigma": single_unit_sigma,
       "auxiliary_threshold_sigma": multiunit_candidate_sigma,
       "selected_model": "GMM-ICL fitted on training high-threshold spikes",
       "class_mapping": "Hungarian relabeling using training annotations for evaluation only",
       "model_selection": "ICL on chronological training waveforms only; no reference labels",
       "heldout": "final 30% of recording by time, plus 36-sample boundary guard",
       "event_matching": "one-to-one onset-to-peak using predeclared 12-36 sample window",
       "auxiliary_assumption": "extra low-amplitude candidates are unresolved/code-0 proxies; not identified as a neuron",
       "scientific_status": "exploratory analysis on previously inspected 5 simulations; no independent biological validation",
       "recordings": provenance}), indent=2), encoding="utf-8")
    plot_event_scores(detail, output_dir, recordings)
    return detail, summary


def _fit_transform_early_late(waves, cutoff, feature_name, n_wavelets=10):
    early, late = np.asarray(waves[:cutoff], float), np.asarray(waves[cutoff:], float)
    if feature_name == "PCA-3":
        basis = PCA(n_components=3, svd_solver="full").fit(early)
        scaler = StandardScaler().fit(basis.transform(early))
        return scaler.transform(basis.transform(early)), scaler.transform(basis.transform(late)), {"mode": "PCA", "n_features": 3}
    if feature_name == "Haar-KS-10":
        z1 = _haar_coefficients(early)
        z2 = _haar_coefficients(late)
        mu = z1.mean(0)
        sd = z1.std(0)
        z = (z1 - mu) / np.maximum(sd, 1e-10)
        ks = np.array([kstest(z[:, j], "norm").statistic for j in range(z.shape[1])])
        ks[sd < max(1e-12, 1e-5 * np.median(sd))] = -np.inf
        ks[-1] = -np.inf
        idx = np.argsort(-ks, kind="stable")[:n_wavelets]
        scaling = StandardScaler().fit(z1[:, idx])
        return scaling.transform(z1[:, idx]), scaling.transform(z2[:,
            idx]), {"mode": "Wavelet-KS", "n_features": n_wavelets,
                "selected_coefficients": idx.tolist()}
    raise ValueError(feature_name)


def run_feature_heldout(data_dir, output_dir, cfg=Config(), ks=(2, 3, 4), recordings=(1, 2, 3,
    4, 5)):
    rows = []
    root = Path(output_dir)
    for i in recordings:
        rec = read_mat(Path(data_dir) / f"simulation_{i}.mat", cfg)
        det = detect(rec, cfg)
        matched_ix, ref_ix = match_onsets_to_peaks(det["peaks"], rec["ref"], cfg)
        split = int(.70 * len(det["peaks"]))
        later = matched_ix >= split
        test_idx = matched_ix[later] - split
        labels = rec["cls"][ref_ix[later]]
        for extractor in ("PCA-3", "Haar-KS-10"):
            xx_train, xx_test, details = _fit_transform_early_late(det["waves"], split,
                extractor)
            for k in ks:
                model = KMeans(n_clusters=k, random_state=cfg.seed, n_init=20)
                model.fit(xx_train)
                predictions = model.predict(xx_test)
                pred = predictions[test_idx]
                nonzero = labels > 0
                ari_all = float(adjusted_rand_score(labels,
                    pred)) if len(np.unique(labels)) > 1 else np.nan
                ari_pos = float(adjusted_rand_score(labels[nonzero],
                    pred[nonzero])) if nonzero.sum() >= 20 and len(np.unique(labels[nonzero])) > 1 else np.nan
                rows.append({"dataset": rec["name"], "feature_extractor": extractor,
                    "K": int(k),
                     "n_train": int(split), "n_test": int(len(det["peaks"]) - split),
                     "n_test_annotated": int(len(labels)),
                     "n_test_nonzero": int(nonzero.sum()),
                     "ari_nonzero_heldout": ari_pos, "ari_all_codes_heldout": ari_all})
    frame = pd.DataFrame(rows)
    frame.to_csv(root / "feature_extraction_heldout_ablation.csv", index=False)
    plot_feature_ablation(frame, root)
    return frame

GATE_GRID = (4.0, 5.0, 5.5, 6.0, 6.5)

SECONDARY_GATE = 5.5  # Supplementary threshold chosen after inspection of the recordings.

FIXED_K_GRID = (2, 3, 4)


def _reference_posthoc_metrics(rec, det, cfg, labels):
    pi, ti = match_onsets_to_peaks(det["peaks"], rec["ref"], cfg)
    classes = rec["cls"][ti] if len(ti) else np.array([], dtype=np.int32)
    valid = classes > 0
    ari = (float(adjusted_rand_score(classes[valid], labels[pi][valid]))
           if valid.sum() >= 15 and len(np.unique(classes[valid])) >= 2 else np.nan)
    matched_by_class = {int(c): int(np.sum(classes == c)) for c in np.unique(rec["cls"])}
    total_by_class = {int(c): int(np.sum(rec["cls"] == c)) for c in np.unique(rec["cls"])}
    positive_recall = sum(n for c, n in matched_by_class.items() if c > 0) / max(1,
        sum(n for c, n in total_by_class.items() if c > 0))
    return {"ari_nonzero_matched": ari, "annotated_nonzero_recovery": positive_recall,
                "matched_annotation_class0": matched_by_class.get(0, 0),
                "matched_annotation_nonzero": sum(n for c,
                    n in matched_by_class.items() if c > 0),
                "n_annotated_matched": len(pi)}


def run_detection_gate_audit(data_dir, output_dir, cfg, recordings=(1, 2, 3, 4, 5),
                             gate_grid=GATE_GRID, secondary_gate=SECONDARY_GATE,
                             k_grid=FIXED_K_GRID, run_secondary_all_nine=True):
    """Measure cluster agreement and reference recovery across detection thresholds.

    The 5.5-sigma setting is a supplementary sensitivity comparison."""
    out = Path(output_dir)
    out.mkdir(exist_ok=True, parents=True)
    rows = []
    amplitudes = []
    secondary_rows = []
    for sid in recordings:
        rec = read_mat(Path(data_dir) / f"simulation_{sid}.mat", cfg)
        orig = detect(rec, replace(cfg, threshold_sigma=4.0))
        op, ot = match_onsets_to_peaks(orig["peaks"], rec["ref"], cfg)
        if len(op):
            h = orig["waves"].max(axis=1) / max(orig["sigma"], 1e-12)
            for c in np.unique(rec["cls"]):
                hh = h[op[rec["cls"][ot] == c]]
                if len(hh):
                    amplitudes.append({"dataset": rec["name"], "reference_code": int(c),
                        "n": int(len(hh)),
                                           "median_peak_z": float(np.median(hh)),
                                           "p10_peak_z": float(np.percentile(hh, 10)),
                                           "p90_peak_z": float(np.percentile(hh, 90))})
        for sigma in gate_grid:
            local_cfg = replace(cfg, threshold_sigma=float(sigma))
            det = orig if sigma == 4.0 else detect(rec, local_cfg)
            X, _ = features(det["waves"], local_cfg.n_pcs, mode=local_cfg.feature_method,
                wavelet_coeffs=local_cfg.wavelet_coeffs)
            pi, ti = match_onsets_to_peaks(det["peaks"], rec["ref"], local_cfg)
            rr = rec["cls"][ti]
            pos = rr > 0
            recovered = float(np.sum(pos) / max(1, np.sum(rec["cls"] > 0)))
            class0_matches = int(np.sum(rr == 0))
            matched_n = len(rr)
            for k in k_grid:
                # Fit the detector and clustering model without annotation labels.
                km = KMeans(n_clusters=k, n_init=15, max_iter=300,
                    random_state=cfg.seed).fit(X)
                gmm = GaussianMixture(n_components=k, covariance_type="full", reg_covar=1e-3,
                                    n_init=3, max_iter=200, random_state=cfg.seed).fit(X)
                for method, labels in [("K-means fixed K", km.labels_), ("GMM fixed K",
                    gmm.predict(X))]:
                    ari = (float(adjusted_rand_score(rr[pos], labels[pi][pos]))
                         if pos.sum() >= 15 and len(np.unique(rr[pos])) >= 2 else np.nan)
                    rows.append({"dataset": rec["name"], "threshold_sigma": float(sigma),
                                     "method": method, "k": int(k),
                                     "n_detected": len(det["peaks"]),
                                     "annotated_nonzero_recall": recovered,
                                     "class0_reference_matched": class0_matches,
                                     "matched_annotated_total": matched_n,
                                     "ari_nonzero_matched": ari})
            if run_secondary_all_nine and np.isclose(sigma, secondary_gate):
                for method in METHODS:
                    labs, meta = fit_method(method, X, local_cfg, cfg.seed)
                    scored = _reference_posthoc_metrics(rec, det, local_cfg, labs)
                    secondary_rows.append({"dataset": rec["name"],
                        "threshold_sigma": float(sigma),
                        "method": method, "n_detected": len(det["peaks"]),
                        "selected_clusters": len(set(labs) - {-1}),
                        "noise_fraction": float(np.mean(labs == -1)),
                        "k_cap_hit": bool(meta.get("k_cap_hit", False)), **scored})
        print(f"{rec["name"]}: amplitude gate audit finished", flush=True)

    df = pd.DataFrame(rows)
    amp = pd.DataFrame(amplitudes)
    df.to_csv(out / "threshold_tradeoff_fixed_K.csv", index=False)
    amp.to_csv(out / "reference_amplitude_posthoc_audit.csv", index=False)
    if secondary_rows:
        pd.DataFrame(secondary_rows).to_csv(out / "secondary_5p5_sigma_nine_methods.csv",
            index=False)
    plot_threshold_comparison(df, amp, out, recordings)
    return df, amp, pd.DataFrame(secondary_rows)


def run_identifiability_audit(data_dir, output_dir, cfg=Config(), method_comparison=None,
    same_k_frame=None, recordings=(1, 2, 3, 4, 5)):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    confusion_data = {}
    for i in recordings:
        rec = read_mat(Path(data_dir) / f"simulation_{i}.mat", cfg)
        det = detect(rec, cfg)
        pi, ti = match_onsets_to_peaks(det["peaks"], rec["ref"], cfg)
        stats = detection_summary(det["peaks"], rec["ref"], rec["cls"], pi, ti)
        if len(pi) < 100:
            raise RuntimeError(f"{rec["name"]}: fewer than 100 annotated event matches; check timing.")
        reference = rec["cls"][ti]
        features_in = det["waves"][pi].astype(np.float64)
        # Retain event order in the chronological split.
        order = np.argsort(det["peaks"][pi])
        reference = reference[order]
        features_in = features_in[order]
        cut = int(0.7 * len(reference))
        y_train = reference[:cut]
        y_test = reference[cut:]
        if len(np.unique(y_train)) != 3 or len(np.unique(y_test)) != 3:
            raise RuntimeError(f"{rec["name"]}: missing reference class in time split")
        # Ridge-regularized multinomial logistic regression.
        clf = make_pipeline(StandardScaler(), LogisticRegression(C=1.0,
            class_weight="balanced", max_iter=1000))
        clf.fit(features_in[:cut], y_train)
        predicted = clf.predict(features_in[cut:])
        distinct = np.sort(np.unique(reference))
        cm = confusion_matrix(y_test, predicted, labels=distinct)
        confusion_data[rec["name"]] = cm.tolist()
        rows.append({"dataset": rec["name"], "train_matched": cut, "test_matched": len(y_test),
             "class_codes": ",".join(map(str, distinct)),
             "conditional_reference_balanced_accuracy": float(balanced_accuracy_score(y_test,
                 predicted)),
             "conditional_reference_ari": float(adjusted_rand_score(y_test, predicted)),
             "conditional_reference_macro_f1": float(f1_score(y_test, predicted,
                 average="macro", zero_division=0)),
             "detected_total": int(len(det["peaks"])), "annotated_total": int(len(rec["ref"])),
             "annotated_recovered": int(stats["tp_annotated"]),
             "annotated_event_recovery_fraction": float(stats["recall_annotated"]),
             "code_nonzero_recovery_fraction": float(stats["recall_nonzero_annotated"])})
    table = pd.DataFrame(rows)
    if method_comparison is not None:
        base = method_comparison[["dataset", "method", "k", "ari_annotated_all",
            "ari_nonzero_matched", "noise_frac", "k_cap_hit"]].copy()
        base = base.merge(table[["dataset", "conditional_reference_balanced_accuracy",
            "conditional_reference_ari", "annotated_event_recovery_fraction"]], on="dataset",
            how="left")
        base.to_csv(output_dir / "diagnostic_model_vs_reference.csv", index=False)
    table.to_csv(output_dir / "identifiability_positive_control.csv", index=False)
    with (output_dir / "identifiability_confusion.json").open("w") as fh:
        json.dump(confusion_data, fh, indent=2)
    plot_identifiability(table, output_dir)
    return table


def run_pca_dimension_audit(data_dir, out_dir, cfg=Config(), dims=(2, 3, 5, 8, 10), K=3,
    recordings=(1, 2, 3, 4, 5)):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for i in recordings:
        rec = read_mat(Path(data_dir) / f"simulation_{i}.mat", cfg)
        det = detect(rec, cfg)
        pi, ti = match_onsets_to_peaks(det["peaks"], rec["ref"], cfg)
        truth = rec["cls"][ti]
        for dim in dims:
            embedding = PCA(n_components=dim, svd_solver="full").fit_transform(det["waves"])
            embedding = StandardScaler().fit_transform(embedding)
            labels = KMeans(n_clusters=K, n_init=15,
                random_state=cfg.seed).fit_predict(embedding)
            keep = truth > 0
            rows.append({"dataset": rec["name"], "n_pcs": dim, "K_diagnostic": K,
                 "reference_ARI_all_matched": float(adjusted_rand_score(truth, labels[pi])),
                 "reference_ARI_nonzero_matched": float(adjusted_rand_score(truth[keep],
                     labels[pi][keep])),
                 "n_matched": int(len(pi)), "n_nonzero_matched": int(keep.sum())})
    df = pd.DataFrame(rows)
    df.to_csv(out_dir / "pca_dimension_ablation.csv", index=False)
    plot_pca_dimensions(df, out_dir, dims, cfg)
    return df


def _file_sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


EXPECTED_MAT_SHA256 = {1: "e559eca84bd0fc75b6543997759caa6fb7720357f75f6cce93fdcb08d5be657b",
    2: "34c4df15348aa2f3e7b98ce4cccb4cf5a5743d76010f2eaa2de7b6e02c3f396e",
    3: "2819b28b8896e7e068c47216a5a9363bd159ac33c184d35595302cf6de0275ad",
    4: "ed83503c57400704fde7b8ab158ec5f3c1acac70b9f58a4888c9bf8bce89dad1",
    5: "c004968e4278dc821f7b5079088145ceba3637ab7eb573269a37a287ad5e023e"}


def validation_table_spec(cfg):
    return {
        "seed_stability.csv": len(METHODS),
        "parameter_sensitivity.csv": len(METHODS) * (
            len(cfg.sensitivity_thresholds) + len(cfg.sensitivity_pcs)
        ),
        "method_parameter_sensitivity.csv": 14,
        "onset_alignment_sensitivity.csv": 3,
        "polarity_sensitivity.csv": 3,
        "reference_label_permutation_control.csv": 2,
    }


def _atomic_dataframe_write(df, path):
    path = Path(path)
    temp = path.with_name(path.name + ".tmp")
    pd.DataFrame(df).to_csv(temp, index=False)
    os.replace(temp, path)


def _complete_stage_csv(folder, filename, expected, dataset):
    dest = folder / filename
    if not dest.is_file():
        return False
    try:
        x = pd.read_csv(dest)
        return len(x) == expected and set(x.dataset) == {dataset} and x.notna().all(axis=1).any()
    except (ValueError, KeyError, FileNotFoundError):
        return False


def run_full_validation_one(index, data_dir, output_dir, cfg):
    """Resume each recording's validation from its verified stage checkpoints."""
    name = f"simulation_{index}"
    checkpoint_root = Path(output_dir) / "checkpoints"
    checkpoint_root.mkdir(parents=True, exist_ok=True)
    table_spec = validation_table_spec(cfg)
    p = Path(data_dir) / f"{name}.mat"
    folder = checkpoint_root / name
    folder.mkdir(exist_ok=True)
    current_sha = _file_sha256(p)
    if current_sha != EXPECTED_MAT_SHA256[index]:
        raise ValueError(f"{name}: MAT checksum mismatch")
    stamp = {"dataset": name, "source_sha256": current_sha,
        "sklearn_version": sklearn.__version__,
        "config": asdict(cfg), "methods": list(METHODS), "seeds": list(range(cfg.seed,
            cfg.seed + cfg.stability_seeds))}
    stamp_hash = hashlib.sha256(json.dumps(stamp, sort_keys=True).encode()).hexdigest()
    fingerprint = folder / "validation_input_fingerprint.json"
    if fingerprint.exists():
        old = json.loads(fingerprint.read_text())
        if old.get("sha256") != stamp_hash:
            raise RuntimeError(f"{name}: checkpoint provenance mismatch; use a fresh output directory, never mix configurations")
    else:
        fingerprint.write_text(json.dumps({"sha256": stamp_hash, "input": stamp}, indent=2))
    start = time.monotonic()
    print(f"=== {name}: full validation, original parameters, 10 seeds ===", flush=True)
    # Ten-seed results are saved *per method*: a disconnected cell does not lose completed methods.
    seed_path = folder / "seed_stability.csv"
    prev = pd.read_csv(seed_path).to_dict("records") if seed_path.exists() else []
    if len(prev) != len({r["method"] for r in prev}):
        raise RuntimeError("Duplicate method in stability checkpoint")
    completed = {r["method"] for r in prev if int(r.get("n_seeds", -1)) == cfg.stability_seeds}
    if len(completed) != len(METHODS):
        rec = read_mat(p, cfg)
        det = detect(rec, cfg)
        X, _ = features(det["waves"], cfg.n_pcs, mode=cfg.feature_method,
            wavelet_coeffs=cfg.wavelet_coeffs)
        for method in METHODS:
            if method in completed:
                print(f" {method}: using validated 10-seed checkpoint", flush=True)
                continue
            labs = []
            counts = []
            runtimes = []
            for si, seed in enumerate(range(cfg.seed, cfg.seed + cfg.stability_seeds), 1):
                lab, meta = fit_method(method, X, cfg, seed)
                labs.append(lab)
                counts.append(len(set(lab) - {-1}))
                runtimes.append(meta["wall_seconds"])
            agreement = [adjusted_rand_score(labs[0], lab) for lab in labs[1:]]
            row = {"dataset": name, "method": method, "n_seeds": len(labs),
                "k_min": min(counts), "k_max": max(counts),
                "k_values": ",".join(map(str, counts)),
                "mean_pairwise_to_first_ARI": float(np.mean(agreement)) if agreement else 1.,
                "min_pairwise_to_first_ARI": float(np.min(agreement)) if agreement else 1.,
                "mean_fit_s": float(np.mean(runtimes))}
            prev = [r for r in prev if r["method"] != method] + [row]
            _atomic_dataframe_write(pd.DataFrame(prev).set_index("method").reindex(METHODS).dropna(how="all").reset_index(), seed_path)
            print(f" 10-seed stability: {len(prev)}/{len(METHODS)} methods complete - {method}", flush=True)
        del rec, det, X
    # Original routines, identical grids/parameters. Each stage gets its own atomic checkpoint.
    remaining = [
        ("parameter_sensitivity.csv", lambda:sensitivity_session(p, cfg, methods=METHODS)),
        ("method_parameter_sensitivity.csv", lambda:method_specific_sensitivity_session(p,
            cfg)),
        ("onset_alignment_sensitivity.csv", lambda:alignment_sensitivity_session(p, cfg)),
        ("polarity_sensitivity.csv", lambda:polarity_sensitivity_session(p, cfg)),
        ("reference_label_permutation_control.csv", lambda:null_shuffle_session(p, cfg)),
    ]
    for filename, fn in remaining:
        if _complete_stage_csv(folder, filename, table_spec[filename], name):
            print(f" {filename}: checkpoint verified, skipped recomputation", flush=True)
        else:
            records = fn()
            assert len(records) == table_spec[filename], f"{name}: unexpected {filename} rows {len(records)}"
            _atomic_dataframe_write(records, folder / filename)
            print(f" {filename}: {len(records)} records saved", flush=True)
    assert all(_complete_stage_csv(folder, f, n, name) for f,
        n in table_spec.items()), f"{name}: incomplete validation"
    # This plot expects aggregated parameter_sensitivity.csv; defer until final aggregation.
    (folder / "COMPLETE.json").write_text(json.dumps({"status": "COMPLETE", "dataset": name,
            "fingerprint": stamp_hash, "stages": table_spec,
            "elapsed_s_this_call": round(time.monotonic() - start, 2)}, indent=2))
    print(f"{name}: 10 seeds × 9 methods + all five sensitivity/null stages VERIFIED "
          f"({time.monotonic()-start:.1f} seconds).", flush=True)


def finalize_full_validation(output_dir, cfg, recordings, comparison):
    """Aggregate complete checkpoints and update the run manifest."""
    output_dir = Path(output_dir)
    checkpoint_root = output_dir / "checkpoints"
    table_spec = validation_table_spec(cfg)
    all_frames = {}
    for filename, n_per in table_spec.items():
        parts = []
        for index in recordings:
            name = f"simulation_{index}"
            folder = checkpoint_root / name
            if not (folder / "COMPLETE.json").exists() or not _complete_stage_csv(folder,
                filename, n_per, name):
                raise RuntimeError(f"Missing or incomplete validation: {name}/{filename}")
            parts.append(pd.read_csv(folder / filename))
        combined = pd.concat(parts, ignore_index=True)
        assert len(combined) == n_per * len(recordings)
        _atomic_dataframe_write(combined, output_dir / filename)
        all_frames[filename] = combined
        print(f" VERIFIED {filename}: {len(combined)} rows", flush=True)
    for i in recordings:
        plot_sensitivity_summary(output_dir, f"simulation_{i}")
    flags = cross_method_audit(comparison, all_frames["seed_stability.csv"])
    _atomic_dataframe_write(flags, output_dir / "failure_flags.csv")
    status = {"status": "COMPLETE", "number_recordings": len(recordings),
        "recordings": list(recordings),
                "seeds_per_method": cfg.stability_seeds, "methods": len(METHODS),
                "tables": {k: len(v) for k, v in all_frames.items()},
                "python": platform.python_version(), "sklearn": sklearn.__version__}
    manifest_path = output_dir / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["validation"] = status
    manifest_path.write_text(json.dumps(json_safe(manifest), indent=2), encoding="utf-8")
    return status, flags
