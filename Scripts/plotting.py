"""Diagnostic and comparison figures for the spike-sorting benchmark."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.signal import butter, sosfiltfilt
from sklearn.decomposition import PCA

plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False,
                     "grid.alpha": 0.18})


def _plot_comparison(path, X, labelmap, seed=2019):
    fig, axes = plt.subplots(3, 3, figsize=(13.5, 12), constrained_layout=True)
    rng = np.random.default_rng(seed)
    for ax, (name, labels) in zip(axes.flat, labelmap.items()):
        labels = np.asarray(labels)
        ix = np.arange(len(labels))
        if len(ix) > 1800:
            ix = np.sort(rng.choice(ix, 1800, replace=False))
        vals = labels[ix]
        ax.scatter(X[ix, 0], X[ix, 1], c=vals, s=3, cmap="tab10", alpha=.6, rasterized=True)
        ax.set_title(f"{name} | k={len(set(labels)-{-1})} | noise={np.mean(labels<0):.1%}",
            fontsize=11)
        ax.set_xlabel("Feature 1")
        ax.set_ylabel("Feature 2")
    fig.savefig(path, dpi=140)
    plt.close(fig)


def _plotting_context():
    return plt


def _cluster_palette(X, labels):
    """Order display colors by mean PC1; cluster assignments are unchanged."""
    plt = _plotting_context()
    cols = list(plt.get_cmap("tab10").colors)
    ids = sorted([int(j) for j in np.unique(labels) if j >= 0],
               key=lambda j:float(np.mean(X[labels == j, 0])))
    return {j: cols[r % len(cols)] for r, j in enumerate(ids)} | {-1: (.50, .51, .53)}


def _waveform_axis_ms(cfg, fs):
    return (np.arange(cfg.waveform_samples) - cfg.pre_samples) * 1000.0 / fs


def plot_signal_processing(rec, det, cfg, filepath):
    """Plot filtering, threshold crossings, and detected waveforms on the sampling-time axis."""
    plt = _plotting_context()
    sos = butter(cfg.filter_order, [cfg.low_hz, cfg.high_hz], btype="bandpass", fs=rec["fs"],
        output="sos")
    filtered = sosfiltfilt(sos, rec["x"])
    peaks = det["peaks"]
    candidate = peaks[peaks > int(10 * rec["fs"])]
    anchor = int(candidate[0]) if len(candidate) else (int(peaks[0]) if len(peaks) else int(.5 * len(filtered)))
    half = int(.125 * rec["fs"])
    lo = max(0, anchor - half)
    hi = min(len(filtered), anchor + half)
    x = (np.arange(lo, hi) - lo) * 1000 / rec["fs"]
    sel = (peaks >= lo) & (peaks < hi)
    px = (peaks[sel] - lo) * 1000 / rec["fs"]
    py = filtered[peaks[sel]]
    fig, axes = plt.subplots(3, 1, figsize=(13, 9), layout="constrained")
    axes[0].plot(x, rec["x"][lo:hi], color="#4a5568", lw=.8)
    axes[0].set_title("A. Raw recording")
    axes[0].set_ylabel("Amplitude (source units)")
    axes[1].plot(x, filtered[lo:hi], color="#245b93", lw=.8)
    if cfg.polarity == "positive":
        thrs = [det["threshold"]]
    elif cfg.polarity == "negative":
        thrs = [-det["threshold"]]
    else:
        thrs = [-det["threshold"], det["threshold"]]
    for v in thrs:
        axes[1].axhline(v, color="#cb553b", ls="--", lw=1)
    axes[1].set_title(f"B. Zero-phase {cfg.low_hz:.0f}-{cfg.high_hz:.0f} Hz filtered · robust sigma={det["sigma"]:.2f}")
    axes[1].set_ylabel("Amplitude (source units)")
    axes[2].plot(x, filtered[lo:hi], color="#245b93", lw=.75)
    axes[2].scatter(px, py, c="#cf3b2d", s=31, marker="v", zorder=5,
        label=f"Detected peaks in window: {len(px)}")
    axes[2].legend(loc="upper right")
    axes[2].set_title("C. Detected peaks")
    axes[2].set_xlabel("Time within displayed window (ms)")
    axes[2].set_ylabel("Amplitude (source units)")
    for a in axes:
        a.grid(alpha=.18)
        a.spines[["top", "right"]].set_visible(False)
    fig.suptitle(f"{rec["name"]} | spike detection and preprocessing", fontsize=16,
        weight="bold")
    fig.savefig(filepath, dpi=150)
    plt.close(fig)
    del filtered


def plot_pca_and_reference(rec, det, X, pi, ti, cfg, filepath):
    """Display the PCA embedding and the reference annotations."""
    plt = _plotting_context()
    pca = PCA(n_components=min(8, det["waves"].shape[1], len(X) - 1),
        svd_solver="full").fit(det["waves"])
    expl = pca.explained_variance_ratio_ * 100
    fig, ax = plt.subplots(2, 2, figsize=(14, 10), layout="constrained")
    ax[0, 0].bar(np.arange(1, len(expl) + 1), expl, color="#4273a6", alpha=.8)
    ax[0, 0].plot(np.arange(1, len(expl) + 1), np.cumsum(expl), color="#cb553b", marker="o",
        label="Cumulative %")
    ax[0, 0].set_xlabel("Principal component")
    ax[0, 0].set_ylabel("Explained variance (%)")
    ax[0, 0].set_title("A. PCA spectrum")
    ax[0, 0].legend()
    rng = np.random.default_rng(2019)
    sel = np.arange(len(X)) if len(X) < 2200 else rng.choice(len(X), 2200, replace=False)
    ax[0, 1].scatter(X[sel, 0], X[sel, 1], s=5, alpha=.45, color="#41688b")
    ax[0, 1].set_title("B. Waveform features")
    ax[0, 1].set_xlabel("Feature 1 (relative-scaled)")
    ax[0, 1].set_ylabel("Feature 2 (relative-scaled)")
    cls = rec["cls"][ti] if len(ti) else np.array([], dtype=int)
    vals = {0: ("#74777b", "Code 0; meaning unverified"), 1: ("#1677b8", "Code 1"),
        2: ("#d17a18", "Code 2")}
    ax[1, 0].scatter(X[sel, 0], X[sel, 1], s=3, alpha=.18, color="#b1b1b1",
        label="All detected")
    for k, (color, name) in vals.items():
        idx = pi[cls == k]
        if len(idx):
            ax[1, 0].scatter(X[idx, 0], X[idx, 1], s=9, alpha=.5, color=color,
                label=f"{name} (n={len(idx)})")
    ax[1, 0].legend(fontsize=8)
    ax[1, 0].set_title("C. Reference annotations")
    ax[1, 0].set_xlabel("Feature 1 (relative-scaled)")
    ax[1, 0].set_ylabel("Feature 2 (relative-scaled)")
    t = _waveform_axis_ms(cfg, rec["fs"])
    rng = np.random.default_rng(2020)
    for k, (color, name) in vals.items():
        idx = pi[cls == k]
        if len(idx):
            sample = rng.choice(idx, min(40, len(idx)), replace=False)
            ax[1, 1].plot(t, det["waves"][sample].T, color=color, alpha=.07, lw=.65)
            ax[1, 1].plot(t, np.median(det["waves"][idx], axis=0), color=color, lw=2.4,
                label=f"Code {k} (n={len(idx)})")
    ax[1, 1].set_title("D. Matched waveforms")
    ax[1, 1].set_xlabel("Time relative to detected peak (ms)")
    ax[1, 1].set_ylabel("Amplitude (source units)")
    ax[1, 1].legend(fontsize=8)
    for a in ax.flat:
        a.grid(alpha=.15)
        a.spines[["top", "right"]].set_visible(False)
    fig.suptitle(f"{rec["name"]} | PCA spectrum, active features and annotation (descriptive)",
        fontsize=16, weight="bold")
    fig.savefig(filepath, dpi=150)
    plt.close(fig)


def _draw_objective(ax, method, meta):
    """Plot fit histories when they are available for the method."""
    ax.set_title("C. Method objective / model order")
    if method == "Fuzzy C-means" and len(meta.get("objective_trace", [])):
        y = meta["objective_trace"]
        ax.plot(np.arange(1, len(y) + 1), y, color="#c66a43")
        ax.set_ylabel("Fuzzy objective")
        ax.set_xlabel("Iteration")
    elif method == "SOM" and len(meta.get("quantization_curve", [])):
        y = meta["quantization_curve"]
        ax.plot(np.arange(1, len(y) + 1), y, color="#c66a43", marker="o")
        ax.set_ylabel("SOM quantization error")
        ax.set_xlabel("Training epoch")
    elif method == "GMM-ICL":
        rows = meta.get("icl_table", [])
        ax.plot([r["k"] for r in rows], [r["icl"] for r in rows], marker="o", color="#3b7799",
            label="ICL")
        ax.plot([r["k"] for r in rows], [r["bic"] for r in rows], marker=".", color="#999999",
            ls="--", label="BIC")
        ax.set_ylabel("ICL / BIC (lower is better)")
        ax.set_xlabel("Mixture components")
        ax.legend(fontsize=7)
    elif method in ("G-means", "X-means"):
        y = meta.get("k_history", [])
        ax.step(range(len(y)), y, where="mid", color="#c66a43", marker="o")
        ax.set_xlabel("Split round")
        ax.set_ylabel("Cluster count")
    elif method == "PG-means":
        rows = meta.get("checks", [])
        if rows:
            ax.plot([r["k"] for r in rows], [min(r["ks_p_values"]) for r in rows],
                color="#a05b8f", marker="o")
            ax.axhline(meta.get("alpha_per_projection", .01 / len(rows[0]["ks_p_values"])),
                color="#c66a43", ls="--", label="Bonferroni cutoff")
            ax.set_ylabel("Smallest projected-KS p-value")
            ax.set_xlabel("Candidate K")
            ax.legend(fontsize=7)
    elif method == "DP-means":
        y = meta.get("objective", [])
        ax.plot(range(1, len(y) + 1), y, color="#a05b8f", marker="o")
        ax.set_xlabel("Iteration")
        ax.set_ylabel("SSE + lambda*K")
    elif method == "K-means":
        ax.text(.05, .76, f"Lloyd iterations: {meta.get("n_iter","?")}",
            transform=ax.transAxes)
        ax.text(.05, .53, f"Final inertia: {meta.get("inertia",np.nan):.2f}",
            transform=ax.transAxes)
        ax.text(.05, .17, "Per-iteration inertia was not logged.", transform=ax.transAxes,
            fontsize=8)
    elif method == "HDBSCAN":
        ax.text(.05, .69, "Density hierarchy has no", transform=ax.transAxes)
        ax.text(.05, .50, "Lloyd-style loss history.", transform=ax.transAxes)
        ax.text(.05, .2, f"Unassigned: {meta.get("unassigned_fraction",0):.1%}",
            transform=ax.transAxes)
    else:
        ax.text(.05, .5, "No objective trace available", transform=ax.transAxes)
    ax.grid(alpha=.15)


def plot_method_waveforms(rec, det, X, labels, method, meta, cfg, filepath):
    """Plot feature assignments, waveform groups, and fit diagnostics."""
    plt = _plotting_context()
    rng = np.random.default_rng(2019)
    colors = _cluster_palette(X, labels)
    labels = np.asarray(labels, dtype=int)
    clusters = [k for k in colors if k >= 0]
    times = _waveform_axis_ms(cfg, rec["fs"])
    waves = det["waves"]
    categories = clusters.copy()
    if np.any(labels == -1):
        categories.append(-1)
    nrows = 1 + int(np.ceil(max(1, len(categories)) / 3))
    fig, axs = plt.subplots(nrows, 3, figsize=(16, 3.5 + 3.5 * (nrows - 1)),
        layout="constrained", squeeze=False)
    ax = axs[0, 0]
    for k in ([*clusters, -1] if np.any(labels == -1) else clusters):
        ix = np.flatnonzero(labels == k)
        if len(ix):
            s = rng.choice(ix, min(400, len(ix)), replace=False)
            ax.scatter(X[s, 0], X[s, 1], s=6, alpha=.40, c=[colors[k]],
                label=f"C{k}: {len(ix)}")
            if k >= 0:
                cen = X[ix].mean(axis=0)
                ax.plot(cen[0], cen[1], marker="X", ms=9, mec="black", mew=.6, color=colors[k])
    ax.set_title("A. Active feature space and centroids")
    ax.set_xlabel("Feature 1")
    ax.set_ylabel("Feature 2")
    ax.legend(fontsize=7, ncol=2, loc="best")
    ax = axs[0, 1]
    for k in ([*clusters, -1] if np.any(labels == -1) else clusters):
        ix = np.flatnonzero(labels == k)
        if len(ix):
            sel = rng.choice(ix, min(30, len(ix)), replace=False)
            ax.plot(times, waves[sel].T, color=colors[k], lw=.6, alpha=.10)
            ax.plot(times, np.median(waves[ix], axis=0), lw=1.9, color=colors[k],
                label=f"C{k} ({len(ix)})")
    ax.set_title("B. All waveform groups: sample traces and median")
    ax.set_xlabel("Time from detected peak (ms)")
    ax.set_ylabel("Amplitude (source units)")
    ax.legend(fontsize=7, ncol=2)
    _draw_objective(axs[0, 2], method, meta)
    for a in axs[1:, :].flat:
        a.axis("off")
    for a, k in zip(axs[1:, :].flat, categories[:9]):
        a.axis("on")
        ix = np.flatnonzero(labels == k)
        s = rng.choice(ix, min(50, len(ix)), replace=False)
        a.plot(times, waves[s].T, color=colors[k], alpha=.10, lw=.7)
        mid = np.median(waves[ix], axis=0)
        low, high = np.percentile(waves[ix], [10, 90], axis=0)
        a.fill_between(times, low, high, color=colors[k], alpha=.22)
        a.plot(times, mid, color=colors[k], lw=2.0)
        a.axvline(0, color="#555", alpha=.2, lw=.8, ls="--")
        a.set_title(("Unassigned/noise" if k == -1 else f"Cluster {k}") + f" · n={len(ix)}",
            fontsize=10)
        a.set_xlabel("Time (ms)", fontsize=8)
        a.set_ylabel("Amplitude (source units)", fontsize=8)
        a.tick_params(labelsize=8)
        a.grid(alpha=.1)
    for a in axs.flat:
        a.spines[["top", "right"]].set_visible(False)
    fig.suptitle(f"{rec["name"]} · {method} | K={len(clusters)}, noise={np.mean(labels<0):.1%} | waveform groups", fontsize=14, weight="bold")
    fig.savefig(filepath, dpi=140)
    plt.close(fig)


def plot_reference_contingencies(rec, labelmap, pi, ti, filepath):
    """Cross-tabulate reference annotation codes and inferred cluster IDs."""
    plt = _plotting_context()
    fig, axes = plt.subplots(3, 3, figsize=(15, 12), layout="constrained")
    refs = rec["cls"][ti]
    src = sorted(np.unique(rec["cls"]))
    for ax, (method, labs) in zip(axes.flat, labelmap.items()):
        matched = np.asarray(labs)[pi]
        cats = sorted(set(int(v) for v in matched))
        if not cats:
            ax.text(.3, .5, "No assignments", transform=ax.transAxes)
            continue
        a = np.array([[int(np.sum((refs == r) & (matched == c))) for c in cats] for r in src],
            dtype=float)
        a = a / np.maximum(a.sum(axis=1, keepdims=True), 1)
        ax.imshow(a, aspect="auto", cmap="Blues", vmin=0, vmax=1)
        ax.set_xticks(range(len(cats)), ["out" if c < 0 else str(c) for c in cats], fontsize=8)
        ax.set_yticks(range(len(src)), [str(r) for r in src], fontsize=8)
        ax.set_xlabel("Inferred cluster", fontsize=8)
        ax.set_ylabel("Reference annotation code", fontsize=8)
        ax.set_title(method, fontsize=10)
        if a.shape[1] <= 8:
            for (rr, cc), value in np.ndenumerate(a):
                ax.text(cc, rr, f"{value:.2f}", ha="center", va="center",
                    color="white" if value > .55 else "black", fontsize=7)
    fig.suptitle(f"{rec["name"]} | row-normalized post-hoc contingency (reference code 0 unverified)", fontsize=15, weight="bold")
    fig.savefig(filepath, dpi=145)
    plt.close(fig)


def plot_session_summary(rec, rows, filepath):
    plt = _plotting_context()
    d = pd.DataFrame(rows)
    fig, axs = plt.subplots(2, 2, figsize=(14, 9), layout="constrained")
    names = d.method.tolist()
    x = np.arange(len(names))
    axs[0, 0].bar(x, d.k, color="#376f98")
    axs[0, 0].set_title("A. Output cluster count")
    axs[0, 0].set_ylabel("Number of non-noise clusters")
    axs[0, 1].bar(x, d.ari_nonzero_matched, color="#b66b40")
    axs[0, 1].set_ylim(-.25, 1.05)
    axs[0, 1].set_title("B. ARI of matched nonzero codes (post hoc)")
    axs[0, 1].set_ylabel("Adjusted Rand index")
    axs[1, 0].bar(x, d.noise_frac, color="#9476a8")
    axs[1, 0].set_ylim(0, 1)
    axs[1, 0].set_title("C. Unassigned/noise fraction")
    axs[1, 1].bar(x, d.rpv_fraction, color="#6a9b79")
    axs[1, 1].set_title("D. Refractory-interval fraction")
    axs[1, 1].set_ylabel("Within-cluster short-ISI fraction")
    for a in axs.flat:
        a.set_xticks(x, names, rotation=35, ha="right", fontsize=8)
        a.grid(axis="y", alpha=.15)
        a.spines[["top", "right"]].set_visible(False)
    fig.suptitle(f"{rec["name"]} | Method-level diagnostics", fontsize=14, weight="bold")
    fig.savefig(filepath, dpi=145)
    plt.close(fig)


def plot_sensitivity_summary(out, recname):
    plt = _plotting_context()
    p = Path(out) / "parameter_sensitivity.csv"
    if not p.exists():
        return
    df = pd.read_csv(p)
    df = df[df.dataset == recname]
    if df.empty:
        return
    fig, axs = plt.subplots(1, 2, figsize=(14, 5.4), layout="constrained")
    for name, g in df.groupby("method"):
        a = g[g.axis == "threshold"].sort_values("value")
        b = g[g.axis == "n_pcs"].sort_values("value")
        if not a.empty:
            axs[0].plot(a.value, a.ari_nonzero_matched, marker="o", markersize=3, label=name)
        if not b.empty:
            axs[1].plot(b.value, b.ari_nonzero_matched, marker="o", markersize=3, label=name)
    axs[0].set_xlabel("Threshold (MAD noise multiples)")
    axs[1].set_xlabel("Number of PCA components")
    for a in axs:
        a.set_ylabel("Matched nonzero annotation ARI")
        a.set_ylim(-.2, 1.05)
        a.grid(alpha=.15)
    axs[1].legend(loc="center left", bbox_to_anchor=(1.01, .5), fontsize=8)
    axs[0].set_title("A. Detection threshold sensitivity")
    axs[1].set_title("B. PCA dimensionality sensitivity")
    fig.suptitle(f"{recname} | parameter sensitivity", fontsize=14, weight="bold")
    fig.savefig(Path(out) / recname / "06_sensitivity.png", dpi=140)
    plt.close(fig)


def plot_feature_configurations(frame, bic, out_dir, k_max, feature_configs):
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.7), layout="constrained")
    colors = plt.rcParams["axes.prop_cycle"].by_key()["color"]
    ds = list(frame.dataset.drop_duplicates())
    x = np.arange(len(ds))
    width = .25
    for j, (name, _, _) in enumerate(feature_configs):
        vals = frame[frame.configuration == name].set_index("dataset").reindex(ds)
        axes[0].bar(x + (j - 1) * width, vals.ARI_nonzero_heldout, width, label=name,
            color=colors[j])
        axes[1].plot(x, vals.K_selected, marker="o", label=name, color=colors[j])
    axes[0].set_xticks(x, ds, rotation=20)
    axes[0].set_ylim(-.12, 1.04)
    axes[0].set_ylabel("Held-out ARI (matched codes 1 & 2)")
    axes[0].set_title("ARI on matched events")
    axes[1].set_xticks(x, ds, rotation=20)
    axes[1].set_ylabel("K selected from training ICL")
    axes[1].set_yticks(range(1, k_max + 1))
    axes[1].set_ylim(.5, k_max + .5)
    axes[1].set_title("Model-order stability across feature representations")
    axes[0].legend(fontsize=8, loc="upper right")
    for ax in axes:
        ax.grid(axis="y", alpha=.15)
    fig.suptitle("Wavelet representations - chronological 70/30 split", fontsize=13)
    fig.savefig(out_dir / "THREE_FEATURE_CONFIG_COMPARISON.png", dpi=175)
    plt.close(fig)
    # Plot ICL differences relative to the minimum within each configuration.
    # This keeps the curves interpretable across different feature scales.
    fig_b, axs = plt.subplots(1, len(ds), figsize=(max(12, 3.25 * len(ds)), 3.6),
        layout="constrained")
    if len(ds) == 1:
        axs = [axs]
    for di, ds_name in enumerate(ds):
        for ci, (name, _, _) in enumerate(feature_configs):
            subset = bic[(bic.dataset == ds_name) & (bic.configuration == name)].sort_values("K")
            deltaicl = subset.train_ICL.to_numpy() - subset.train_ICL.min()
            axs[di].plot(subset.K, np.log10(1 + np.maximum(deltaicl, 0)),
                         marker="o", ms=3, label=name, color=colors[ci])
        axs[di].set_title(ds_name.replace("_", " ").title())
        axs[di].set_xlabel("Number of Gaussian components (K)")
        axs[di].set_xticks(range(1, k_max + 1))
        axs[di].grid(alpha=.14)
    axs[0].set_ylabel("log10(1 + ΔICL) within configuration")
    axs[-1].legend(loc="upper right", fontsize=7)
    fig_b.suptitle("Relative ICL across mixture sizes")
    fig_b.savefig(out_dir / "TRAIN_ONLY_DELTA_ICL_CURVES.png", dpi=160)
    plt.close(fig_b)


def plot_event_scores(detail, output_dir, recordings):
    # Use a common F1 axis for both panels.
    fig, axes = plt.subplots(1, 2, figsize=(12, 4), sharey=True)
    for ax, task, title in zip(axes, ("two_single_units", "all_three_annotation_codes"),
                             ("Single-unit end-to-end F1 (units 1 & 2)",
                                "All 3 annotated categories (incl. code 0)")):
        tab = detail[detail.task == task]
        sims = [f"Sim {i}" for i in recordings]
        a = tab[tab.branch == "primary_4sigma"].set_index("dataset").reindex([f"simulation_{i}" for i in recordings])["f1"].to_numpy()
        b = tab[tab.branch.str.startswith("two_tier")].set_index("dataset").reindex([f"simulation_{i}" for i in recordings])["f1"].to_numpy()
        xx = np.arange(len(sims))
        ax.bar(xx - .18, a, .34, label="4 sigma / single units")
        ax.bar(xx + .18, b, .34, label="4 sigma + 3.5-4 unresolved")
        ax.set_xticks(xx, sims)
        ax.set_ylim(0, 1.02)
        ax.grid(axis="y", alpha=.24)
        ax.set_title(title)
        ax.set_ylabel("Held-out event-level F1")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.96), ncol=2,
        fontsize=9)
    fig.suptitle("End-to-end F1 on the chronological holdout", y=1.06)
    fig.tight_layout(rect=(0, 0, 1, .88))
    fig.savefig(output_dir / "END_TO_END_TWO_TIER_COMPARISON.png", dpi=160,
        bbox_inches="tight")
    plt.close(fig)


def plot_feature_ablation(frame, root):
    fig, axs = plt.subplots(1, 2, figsize=(13, 5), layout="constrained")
    for col, ax in zip(["ari_nonzero_heldout", "ari_all_codes_heldout"], axs):
        for extractor, sub in frame[frame.K == 3].groupby("feature_extractor"):
            ax.plot(sub.dataset, sub[col], marker="o", label=extractor)
        ax.set_title(col.replace("_", " "))
        ax.set_ylabel("Matched-event ARI")
        ax.tick_params(axis="x", rotation=25)
        ax.grid(alpha=.2)
    axs[0].legend()
    fig.suptitle("PCA and wavelet features - chronological holdout", weight="bold")
    fig.savefig(root / "feature_extraction_heldout_ablation.png", dpi=160)
    plt.close(fig)


def plot_threshold_comparison(df, amp, out, recordings):
    for sid in recordings:
        name = f"simulation_{sid}"
        q = df[(df.dataset == name) & (df.k == 3)]
        fig, axes = plt.subplots(1, 2, figsize=(12, 4.3), layout="constrained")
        for method in ["K-means fixed K", "GMM fixed K"]:
            z = q[q.method == method].sort_values("threshold_sigma")
            axes[0].plot(z.threshold_sigma, z.ari_nonzero_matched, "o-", label=method)
        z = q[q.method == "K-means fixed K"].sort_values("threshold_sigma")
        axes[1].plot(z.threshold_sigma, z.annotated_nonzero_recall, "o-",
            label="Nonzero annotation recovery")
        ax2 = axes[1].twinx()
        ax2.plot(z.threshold_sigma, z.n_detected, "s--", color="0.45", label="Detected events")
        axes[0].set_ylabel("Matched-event ARI, codes 1 and 2")
        axes[1].set_ylabel("Event recovery, codes 1 and 2")
        ax2.set_ylabel("Total detected peaks")
        for a in axes:
            a.set_xlabel("Detection threshold (robust σ)")
            a.grid(alpha=.2)
            a.axvline(4.0, color="0.6", ls=":")
            a.axvline(5.5, color="0.6", ls="--")
        axes[0].set_title("Clustering agreement by threshold")
        axes[1].set_title("Detection trade-off")
        axes[0].legend(fontsize=8, loc="best")
        fig.suptitle(name + " | detection-threshold sensitivity", fontsize=11)
        dest = out / name
        dest.mkdir(parents=True, exist_ok=True)
        fig.savefig(dest / "16_threshold_tradeoff.png", dpi=160)
        plt.close(fig)
    fig, ax = plt.subplots(figsize=(11, 5), layout="constrained")
    colors = ["#657d95", "#d17b44", "#467b69"]
    x = np.arange(len(recordings))
    for j, c in enumerate([0, 1, 2]):
        z = amp[amp.reference_code == c].set_index("dataset")
        y = [z.loc[f"simulation_{i}",
            "median_peak_z"] if f"simulation_{i}" in z.index else np.nan for i in recordings]
        ax.plot(x, y, marker="o", label=f"Code {c}", color=colors[j])
    ax.set_xticks(x, [f"Sim {i}" for i in recordings])
    ax.set_ylabel("Median matched peak / noise MAD σ")
    ax.set_title("Matched-event amplitude by reference code")
    ax.legend()
    ax.grid(alpha=.2)
    fig.savefig(out / "reference_class_amplitude_audit.png", dpi=160)
    plt.close(fig)


def plot_identifiability(table, output_dir):
    # Display the positive control and reference matching fractions.
    fig, ax = plt.subplots(figsize=(9, 4.5))
    t = np.arange(len(table))
    ax.bar(t - .18, table.conditional_reference_balanced_accuracy, width=.36,
        label="Linear positive control: held-out balanced accuracy")
    ax.bar(t + .18, table.annotated_event_recovery_fraction, width=.36,
        label="Annotation match fraction (all codes)")
    ax.set_xticks(t, table.dataset, rotation=25, ha="right")
    ax.set_ylim(0, 1.08)
    ax.set_ylabel("Fraction / score")
    ax.set_title("Linear separability and event recovery")
    ax.legend(fontsize=8, loc="lower left")
    ax.grid(axis="y", alpha=.2)
    fig.tight_layout()
    fig.savefig(output_dir / "identifiability_audit.png", dpi=150)
    plt.close(fig)


def plot_pca_dimensions(df, out_dir, dims, cfg):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), layout="constrained")
    for ds, group in df.groupby("dataset"):
        axes[0].plot(group.n_pcs, group.reference_ARI_all_matched, marker="o", label=ds)
        axes[1].plot(group.n_pcs, group.reference_ARI_nonzero_matched, marker="o", label=ds)
    for ax, title in zip(axes, ["All reference codes", "Codes 1 and 2 only"]):
        ax.axvline(cfg.n_pcs, color="grey", ls="--", lw=1, label="Default embedding dimension")
        ax.set_title(title + " - post hoc agreement")
        ax.set_xlabel("Number of PCs (fixed K=3)")
        ax.set_ylabel("Adjusted Rand Index")
        ax.set_xticks(dims)
        ax.set_ylim(-.1, 1.05)
        ax.grid(alpha=.2)
    axes[0].legend(fontsize=7)
    fig.savefig(out_dir / "pca_dimension_ablation.png", dpi=150)
    plt.close(fig)
