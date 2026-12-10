"""Clustering algorithms and their fixed benchmark configuration."""
from __future__ import annotations

import time
from dataclasses import dataclass, replace

import numpy as np
from scipy.stats import anderson, norm, kstest
from sklearn.cluster import KMeans, HDBSCAN
from sklearn.covariance import LedoitWolf
from sklearn.decomposition import PCA
from sklearn.metrics import calinski_harabasz_score
from sklearn.mixture import GaussianMixture

METHODS = ("K-means", "Fuzzy C-means", "SOM", "G-means", "GMM-ICL", "X-means", "PG-means",
    "HDBSCAN", "DP-means")


@ dataclass(frozen=True)
class Config:
    dt_unit: str = "ms"  # Sampling interval is interpreted in milliseconds.
    low_hz: float = 300.0
    high_hz: float = 3000.0
    filter_order: int = 3
    polarity: str = "positive"
    threshold_sigma: float = 4.0
    refractory_detect_ms: float = 0.8
    pre_samples: int = 30
    waveform_samples: int = 70
    n_pcs: int = 5  # PCA dimension for the weighted db4 representation.
    feature_method: str = "db4_ks_weighted_pca"  # Default waveform representation.
    wavelet_coeffs: int = 10  # Number of selected wavelet coefficients.
    fixed_k: int = 3  # Fixed-K setting for the three annotation categories.
    max_k: int = 8
    seed: int = 2019
    # Onset-to-peak matching window (samples).
    # Window limits reflect the signal timing.
    onset_peak_min_samples: int = 12
    onset_peak_max_samples: int = 36
    onset_peak_center_samples: int = 23
    fcm_m: float = 1.4
    fcm_restarts: int = 10
    som_epochs: int = 12
    som_restarts: int = 5
    gmeans_alpha: float = 0.01
    gmeans_min_n: int = 45
    pg_alpha: float = 0.01
    pg_n_projections: int = 4
    pg_holdout: float = 0.30
    pg_max_k: int = 8
    hdbscan_min_cluster_size: int = 22
    hdbscan_min_samples: int = 5
    gmeans_variant: str = "icl_split_guard"  # Projected Anderson-Darling tests with local ICL split selection.
    pgmeans_variant: str = "train_dipoles"  # Projection axes from training data; KS tests on holdout events.
    dpmeans_variant: str = "lambda_path_ch"  # Calinski-Harabasz selection across the fixed penalty grid.
    dp_lambda: float = 10.0  # Penalty used by the basic DP-means option.
    dp_radius_multiplier: float = 1.25  # Multiplier used by the microcluster option.
    dp_lambda_floor: float = 2.5  # Lower bound for the DP-means penalty.
    hdbscan_postassign: bool = True  # Optional noise-point reassignment.
    hdbscan_mahalanobis_radius: float = 4.0
    dp_min_cluster_size: int = 20
    dp_lambda_multipliers: tuple[float, ...] = (1.5, 2.0, 2.25, 2.5, 2.75, 3.0, 3.25, 4.0, 4.5,
        5.5, 6.0)
    xmeans_bic_penalty_factor: float = 2.0  # Split penalty: delta BIC exceeds 2*d*ln(n).
    rpv_ms: float = 1.5
    stability_seeds: int = 10
    sensitivity_thresholds: tuple[float, ...] = (3.5, 4.0, 4.5)
    sensitivity_pcs: tuple[int, ...] = (2, 3, 5)


def fcm(X, k, seed, m=2.0, restarts=8, max_iter=400, tol=1e-6):
    """Fuzzy c-means initialized using K-means++ centers.

    Memberships are normalized, and centers are recomputed after convergence.
    The restart with the lowest fuzzy objective is retained."""
    if m <= 1:
        raise ValueError("FCM fuzzifier must be >1")
    best = None
    for r in range(restarts):
        objective_trace = []
        km = KMeans(n_clusters=k, init="k-means++", n_init=1, max_iter=15,
                  random_state=seed + 101 * r).fit(X)
        d2 = np.sum((X[:, None, :] - km.cluster_centers_[None, :, :])**2, axis=2)
        inv = np.maximum(d2, 1e-12)**(-1 / (m - 1))
        U = inv / inv.sum(axis=1, keepdims=True)
        for it in range(max_iter):
            Um = U**m
            centers = (Um.T @ X) / np.maximum(Um.sum(axis=0)[:, None], 1e-12)
            d2 = np.sum((X[:, None, :] - centers[None, :, :])**2, axis=2)
            exact = d2 <= 1e-12
            w = np.maximum(d2, 1e-12)**(-1 / (m - 1))
            Un = w / w.sum(axis=1, keepdims=True)
            isexact = exact.any(axis=1)
            if isexact.any():
                Un[isexact] = exact[isexact] / exact[isexact].sum(axis=1, keepdims=True)
            change = np.max(np.abs(Un - U))
            U = Un
            u2 = U**m
            ctr = (u2.T @ X) / np.maximum(u2.sum(axis=0)[:, None], 1e-12)
            objective_trace.append(float(np.sum(u2 * np.sum((X[:, None, :] - ctr[None, :,
                :])**2, axis=2))))
            if change < tol:
                break
        Um = U**m
        centers = (Um.T @ X) / np.maximum(Um.sum(axis=0)[:, None], 1e-12)
        obj = float(np.sum(Um * np.sum((X[:, None, :] - centers[None, :, :])**2, axis=2)))
        cand = (obj, U.argmax(axis=1), {"objective": obj, "iterations": it + 1,
               "membership_sum_max_abs_error": float(np.max(np.abs(U.sum(axis=1) - 1))),
               "converged": change < tol, "objective_trace": objective_trace,
               "init": "independent K-means++ restarts"})
        if best is None or obj < best[0]:
            best = cand
    return best[1], best[2]


def _som_single(X, k, seed, epochs=12):
    """One-dimensional self-organizing map with a final Lloyd refinement.

    The map supplies initial centers for the fixed-K partition."""
    rng = np.random.default_rng(seed)
    w = KMeans(n_clusters=k, n_init=1, max_iter=8, random_state=seed).fit(X).cluster_centers_
    w = w[np.argsort(w[:, 0])].copy() # Order prototypes by their PC1 locations.
    grid = np.arange(k)
    steps = max(1, epochs * len(X))
    tick = 0
    quantization_curve = []
    for ep in range(epochs):
        for i in rng.permutation(len(X)):
            xi = X[i]
            bmu = int(np.argmin(((w - xi)**2).sum(axis=1)))
            progress = tick / steps
            alpha = 0.20 * (0.012 / 0.20)**progress
            radius = max(.35, max(1, k / 2) * (.35 / max(1, k / 2))**progress)
            h = np.exp(-.5 * ((grid - bmu) / radius)**2)
            w += alpha * h[:, None] * (xi - w)
            tick += 1
        quantization_curve.append(float(np.mean(np.min(np.sum((X[:, None, :] - w[None, :,
            :])**2, axis=2), axis=1))))
    pure_labels = np.square(X[:, None, :] - w[None, :, :]).sum(axis=2).argmin(axis=1)
    pure_sizes = np.bincount(pure_labels, minlength=k)
    if (pure_sizes == 0).any():
        # Initialize K-means when a map unit has no assignments.
        w = KMeans(n_clusters=k, n_init=5, random_state=seed).fit(X).cluster_centers_
    km = KMeans(n_clusters=k, init=w, n_init=1, max_iter=150, random_state=seed).fit(X)
    return km.labels_, {"epochs": epochs,
        "topology": "one-dimensional SOM plus disclosed Lloyd refinement",
                           "pure_som_cluster_sizes": pure_sizes.tolist(),
                           "quantization_curve": quantization_curve,
                           "distortion_final": float(km.inertia_),
                           "note": "Lloyd stage is included for comparability with other fixed-K procedures"}


def som(X, k, seed, epochs=12, restarts=5):
    # Retain the SOM/Lloyd restart with the lowest distortion.
    best = None
    trials = []
    for r in range(restarts):
        lab, meta = _som_single(X, k, seed + 101 * r, epochs=epochs)
        error = float(meta["distortion_final"])
        trials.append(error)
        if best is None or error < best[0]:
            best = (error, lab, meta, r)
    _, labels, meta, best_restart = best
    meta = {**meta, "som_restarts": int(restarts), "restart_distortions": trials,
              "chosen_restart": int(best_restart),
              "selection_rule": "minimum unsupervised distortion"}
    return labels, meta


def _ad_reject(z, alpha):
    try:
        # Use interpolated Anderson-Darling p-values where supported.
        a = anderson(z, dist="norm", method="interpolate")
        return bool(a.pvalue <= alpha), float(a.statistic), float("nan"), float(alpha)
    except TypeError:
        # Fallback for runtimes without interpolated p-values.
        a = anderson(z, dist="norm")
        levels = np.asarray(a.significance_level, dtype=float) / 100
        crit = np.asarray(a.critical_values, dtype=float)
        i = int(np.argmin(abs(levels - alpha)))
        return bool(a.statistic > crit[i]), float(a.statistic), float(crit[i]), float(levels[i])


def _ashman_d_2groups(X, labels, centers):
    """Compute the projected two-group Ashman separation statistic."""
    v = centers[1] - centers[0]
    nv = np.linalg.norm(v)
    if nv < 1e-12:
        return 0.0
    z = X @ (v / nv)
    a = z[np.asarray(labels) == 0]
    b = z[np.asarray(labels) == 1]
    if min(len(a), len(b)) < 2:
        return 0.0
    return float(abs(a.mean() - b.mean()) / max(np.sqrt(.5 * (a.var() + b.var())), 1e-12))


def _two_means_candidates(X, seed, min_size=15):
    """Construct standard and upper-tail two-means starting configurations."""
    X = np.asarray(X)
    n, d = X.shape
    if n < max(2 * min_size, 10):
        return []
    mu = X.mean(axis=0)
    r2 = np.sum((X - mu)**2, axis=1)
    upper = np.argsort(r2)[-max(min_size, int(np.ceil(.05 * n))):]
    base = np.ones(n, dtype=bool)
    base[upper] = False
    initials = [None]
    if base.any() and len(upper) > 0:
        initials.append(np.vstack([X[base].mean(axis=0), X[upper].mean(axis=0)]))
    candidates = []
    for i, init in enumerate(initials):
        kw = {"n_clusters": 2, "max_iter": 150, "random_state": seed + 29 * i}
        if init is None:
            kw.update(init="k-means++", n_init=5)
        else:
            kw.update(init=init, n_init=1)
        km = KMeans(**kw).fit(X)
        if min(np.bincount(km.labels_, minlength=2)) < min_size:
            continue
        D = _ashman_d_2groups(X, km.labels_, km.cluster_centers_)
        candidates.append({"centers": km.cluster_centers_, "labels": km.labels_,
                               "d": D, "inertia": float(km.inertia_),
                               "initializer": "standard" if i == 0 else "tail"})
    return candidates


def _gmeans_tail_ashman(X, cfg, seed):
    """G-means variant combining projected normality tests and Ashman separation."""
    centers = X.mean(axis=0)[None, :]
    labels = np.zeros(len(X), dtype=int)
    decisions = []
    cap = False
    k_history = [1]
    for rd in range(cfg.max_k + 3):
        candidates = []
        splits = 0
        for j, c in enumerate(centers):
            group = X[labels == j]
            remaining = len(centers) - j - 1
            if len(group) < cfg.gmeans_min_n or len(candidates) + remaining + 2 > cfg.max_k:
                candidates.append(c)
                continue
            attempts = _two_means_candidates(group, seed + rd * 23 + j, min_size=15)
            checks = []
            for att in attempts:
                v = att["centers"][1] - att["centers"][0]
                z = group @ (v / max(np.linalg.norm(v), 1e-12))
                reject, stat, critical, effective_alpha = _ad_reject(z, cfg.gmeans_alpha)
                accept = bool(reject and att["d"] > 2.0)
                checks.append({"ad_stat": stat, "ad_critical": critical,
                    "ashman_d": att["d"], "alpha": effective_alpha,
                    "initializer": att["initializer"],
                    "inertia": att["inertia"], "accepted": accept})
            valid = [(a, ch) for a, ch in zip(attempts, checks) if ch["accepted"]]
            if valid:
                # Rank candidate splits by their projected separation evidence.
                a, chosen = min(valid,
                    key=lambda pair:(0 if pair[0]["initializer"] == "standard" else 1,
                        pair[0]["inertia"]))
                candidates.extend(a["centers"])
                splits += 1
            else:
                candidates.append(c)
            decisions.append({"round": rd, "cluster": j, "n": len(group), "attempts": checks,
                                  "split": bool(valid),
                                  "selected_initializer": (a["initializer"] if valid else None)})
        centers = np.asarray(candidates)
        if len(centers) > 1:
            km = KMeans(n_clusters=len(centers), init=centers, n_init=1, max_iter=150,
                      random_state=seed + rd).fit(X)
            centers, labels = km.cluster_centers_, km.labels_
        k_history.append(int(len(centers)))
        if len(centers) >= cfg.max_k:
            cap = True
        if splits == 0 or cap:
            break
    return labels, {"k_cap_hit": cap, "iterations": rd + 1, "ad_tests": decisions,
        "k_history": k_history,
                       "variant": "AD + Ashman D>2; standard and far-tail two-means starts"}


def _gmeans_icl_split_guard(X, cfg, seed):
    """G-means variant combining projected Anderson-Darling tests with local ICL.

    A proposed split is retained when the two-component GMM has lower soft-ICL
    than a one-component fit to the same observations."""
    centers = X.mean(axis=0)[None, :]
    labels = np.zeros(len(X), dtype=np.int32)
    split_log = []
    k_history = [1]
    k_cap_hit = False
    for rd in range(cfg.max_k + 3):
        new_centers = []
        accepted_splits = 0
        for j, c in enumerate(centers):
            group = X[labels == j]
            available = cfg.max_k - (len(new_centers) + (len(centers) - j - 1))
            if len(group) < cfg.gmeans_min_n or available < 2:
                new_centers.append(c)
                continue
            attempts = _two_means_candidates(group, seed + 23 * rd + j, min_size=15)
            valid = []
            for att in attempts:
                direction = att["centers"][1] - att["centers"][0]
                projection = group @ (direction / max(float(np.linalg.norm(direction)), 1e-12))
                ad_reject, ad_stat, ad_crit, alpha = _ad_reject(projection, cfg.gmeans_alpha)
                if ad_reject:  # Store Ashman D as a diagnostic; use ICL and AD for split decisions.
                    valid.append((att, ad_stat, ad_crit, alpha))
            if not valid:
                new_centers.append(c)
                continue
            att, ad_stat, ad_crit, alpha = min(valid, key=lambda entry:
                (entry[0]["initializer"] != "standard", entry[0]["inertia"]))
            # Compare one- and two-component fits within the candidate cluster.
            one = _gmm(group, 1, seed + rd + j, n_init=1)
            two = _gmm(group, 2, seed + rd + j, n_init=1)
            prob = two.predict_proba(group)
            entropy = -float(np.sum(prob * np.log(np.clip(prob, 1e-12, 1))))
            icl_one = float(one.bic(group))
            icl_two = float(two.bic(group) + 2.0 * entropy)
            accept = bool(icl_two < icl_one)
            split_log.append({"round": int(rd), "cluster": int(j), "n": int(len(group)),
                "initializer": att["initializer"], "ashman_d": float(att["d"]),
                "ad_statistic": float(ad_stat), "ad_alpha": float(alpha),
                "icl_single": icl_one, "icl_split": icl_two,
                "delta_icl": float(icl_one - icl_two),
                "accepted": accept})
            if accept:
                new_centers.extend(att["centers"])
                accepted_splits += 1
            else:
                new_centers.append(c)
        centers = np.asarray(new_centers)
        if len(centers) > 1:
            km = KMeans(n_clusters=len(centers), init=centers, n_init=1, max_iter=150,
                      random_state=seed + rd).fit(X)
            centers, labels = km.cluster_centers_, km.labels_
        k_history.append(int(len(centers)))
        if len(centers) >= cfg.max_k:
            k_cap_hit = True
        if accepted_splits == 0 or k_cap_hit:
            break
    return labels, {"selected_k": len(centers), "k_history": k_history,
        "k_cap_hit": k_cap_hit, "local_icl_decisions": split_log,
        "selection_rule": "split iff projected AD rejects normality and canonical local soft-ICL decreases; hard-split D is descriptive only",
        "variant": "G-means + local soft-ICL split guard (explicit noncanonical hybrid)"}


def _gmm(X, k, seed, n_init=1):
    return GaussianMixture(n_components=k, covariance_type="full",
                           reg_covar=1e-3, max_iter=150, n_init=n_init,
                           random_state=seed, init_params="kmeans").fit(X)


def gmm_bic(X, cfg, seed):
    """Select Gaussian mixture order using approximate soft-entropy ICL.

    ICL = BIC + 2H(tau), where H(tau) = -sum(tau_ik * log(tau_ik)).
    The raw BIC and ICL curves are both returned."""
    table = []
    fits = []
    for k in range(1, min(cfg.max_k, len(X) // 20) + 1):
        fit = _gmm(X, k, seed, n_init=2)
        bic = float(fit.bic(X))
        tau = fit.predict_proba(X)
        entropy = -float(np.sum(tau * np.log(np.clip(tau, 1e-12, 1.0))))
        icl = bic + 2.0 * entropy
        fits.append(fit)
        table.append({"k": k, "bic": bic, "icl": icl, "classification_entropy": entropy,
                          "converged": bool(fit.converged_)})
    i = int(np.argmin([row["icl"] for row in table]))
    fit = fits[i]
    best = table[i]["k"]
    bic_best = table[int(np.argmin([r["bic"] for r in table]))]["k"]
    vals = np.array([r["icl"] for r in table])
    margin = (float(np.partition(vals, 1)[1] - vals.min()) if len(vals) > 1 else np.nan)
    return fit.predict(X), {"selected_k": best, "bic_optimum_k": int(bic_best),
                              "delta_icl_to_runner_up": margin,
                              "selection_rule": "minimum training ICL = BIC + 2*soft classification entropy",
                              "k_cap_hit": best == cfg.max_k, "bic_table": table,
                              "icl_table": table, "log_likelihood": float(fit.score(X))}


def xmeans(X, cfg, seed):
    """X-means variant using local penalized GMM-BIC tests and multiple split starts.

    Ashman separation is recorded but does not determine split acceptance."""
    centers = X.mean(axis=0)[None, :]
    labels = np.zeros(len(X), dtype=int)
    rounds = []
    cap = False
    k_history = [1]
    for rd in range(cfg.max_k + 2):
        cand = []
        accepted = 0
        for j, c in enumerate(centers):
            ids = np.flatnonzero(labels == j)
            sub = X[ids]
            available = cfg.max_k - (len(cand) + (len(centers) - j))
            if available < 1 or len(sub) < max(45, 2 * X.shape[1] + 15):
                cand.append(c)
                continue
            attempts = _two_means_candidates(sub, seed + 100 * rd + j, min_size=15)
            if not attempts:
                cand.append(c)
                continue
            g1 = GaussianMixture(n_components=1, covariance_type="full", reg_covar=.01,
                               random_state=seed, n_init=2).fit(sub)
            bic1 = float(g1.bic(sub))
            records = []
            for a in attempts:
                g2 = GaussianMixture(n_components=2, covariance_type="full", reg_covar=.01,
                         random_state=seed, n_init=2, means_init=a["centers"]).fit(sub)
                gain = bic1 - float(g2.bic(sub))
                threshold = float(cfg.xmeans_bic_penalty_factor * X.shape[1] * np.log(len(sub)))
                ok = bool(gain > threshold)  # Ashman D is excluded from the split rule.
                records.append({"candidate": a, "improvement": gain, "threshold": threshold,
                                    "bic_two": float(g2.bic(sub)), "accepted": ok})
            valid = [z for z in records if z["accepted"]]
            if valid:
                best = max(valid, key=lambda z:z["improvement"])
                cand.extend(best["candidate"]["centers"])
                accepted += 1
            else:
                cand.append(c)
            rounds.append({"round": rd, "parent": j, "n": len(sub), "bic_one": bic1,
                "split": bool(valid),
                "attempts": [{"initializer": z["candidate"]["initializer"],
                "ashman_d": z["candidate"]["d"], "bic_two": z["bic_two"],
                "delta_bic": z["improvement"],
                "threshold": z["threshold"], "split": z["accepted"]} for z in records]})
        centers = np.asarray(cand)
        if len(centers) > 1:
            km = KMeans(n_clusters=len(centers), init=centers, n_init=1, max_iter=150,
                      random_state=seed + rd).fit(X)
            centers, labels = km.cluster_centers_, km.labels_
        k_history.append(int(len(centers)))
        cap = len(centers) >= cfg.max_k
        if accepted == 0 or cap:
            break
    return labels, {"selected_k": len(centers), "k_cap_hit": cap,
        "bic_split_decisions": rounds,
       "k_history": k_history, "variant": "conservative local penalized GMM-BIC split selection; Ashman D reported separately"}


def _mixture_projected_cdf(values, unit, fit):
    mu = fit.means_ @ unit
    if fit.covariance_type != "full":
        raise ValueError("Require full covariance")
    v = np.einsum("i,kij,j->k", unit, fit.covariances_, unit)
    z = (np.asarray(values)[:, None] - mu[None, :]) / np.sqrt(np.maximum(v[None, :], 1e-12))
    return norm.cdf(z) @ fit.weights_


def _pgmeans_train_dipoles(X, cfg, seed):
    """Projected KS tests on a disjoint holdout sample.

    Projection directions include training-set PCA axes, random directions,
    and candidate mixture-center contrasts."""
    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(X))
    split = int((1 - cfg.pg_holdout) * len(X))
    train, test = X[perm[:split]], X[perm[split:]]
    if len(test) < 40:
        raise ValueError("Insufficient PG holdout size")
    base = PCA(n_components=min(X.shape[1], len(train) - 1)).fit(train).components_
    random_dirs = rng.normal(size=(cfg.pg_n_projections, X.shape[1]))
    random_dirs /= np.maximum(np.linalg.norm(random_dirs, axis=1, keepdims=True), 1e-12)
    checks = []
    chosen = cfg.pg_max_k
    accepted = False
    maxtry = min(cfg.pg_max_k, len(train) // 20)
    for k in range(1, maxtry + 1):
        model = _gmm(train, k, seed, n_init=3)
        dipoles = []
        if k < maxtry:
            proposal = _gmm(train, k + 1, seed + 41, n_init=2)
            for ia in range(k + 1):
                for ib in range(ia + 1, k + 1):
                    vec = proposal.means_[ib] - proposal.means_[ia]
                    if np.linalg.norm(vec) > 1e-10:
                        dipoles.append(vec / np.linalg.norm(vec))
        directions = np.vstack([base, random_dirs] + ([np.array(dipoles)] if dipoles else []))
        pvals = []
        for unit in directions:
            vals = test @ unit
            proj_cdf = lambda v, unit = unit, model = model: _mixture_projected_cdf(np.atleast_1d(v), unit, model)
            pvals.append(float(kstest(vals, proj_cdf, method="asymp").pvalue))
        passed = all(p >= cfg.pg_alpha / len(directions) for p in pvals)
        checks.append({"k": k, "ks_p_values": pvals, "pass_test": passed,
                           "directions": int(len(directions)), "train_events": int(len(train)),
                           "heldout_events": int(len(test)),
                           "dipole_directions": int(len(dipoles))})
        if passed:
            chosen = k
            accepted = True
            break
    final = _gmm(X, chosen, seed, n_init=3)
    return final.predict(X), {"selected_k": chosen,
        "k_cap_hit": (not accepted and chosen >= cfg.pg_max_k),
        "holdout_fraction": cfg.pg_holdout,
        "checks": checks, "test_accepted": accepted,
        "variant": "train-only centroid dipoles + PCA/random KS directions, disjoint holdout; noncanonical PG-means"}


def hdbscan(X, cfg, seed):
    """HDBSCAN with raw noise assignments and optional post-assignment labels."""
    model = HDBSCAN(min_cluster_size=cfg.hdbscan_min_cluster_size,
                  min_samples=cfg.hdbscan_min_samples, n_jobs=1)
    raw = model.fit_predict(X).astype(int)
    labels = raw.copy()
    clusters = np.array(sorted(set(raw) - {-1}), dtype=int)
    raw_frac = float(np.mean(raw == -1))
    reassigned = 0
    if cfg.hdbscan_postassign and len(clusters) and (raw == -1).any():
        means = []
        precision = []
        for j in clusters:
            pts = X[raw == j]
            mu = np.median(pts, axis=0)
            cov = LedoitWolf().fit(pts).covariance_
            means.append(mu)
            precision.append(np.linalg.pinv(cov + 1e-5 * np.eye(X.shape[1])))
        means = np.array(means)
        precision = np.array(precision)
        remaining = np.flatnonzero(raw == -1)
        d2 = np.array([np.einsum("ni,ij,nj->n", X[remaining] - mu, p, X[remaining] - mu)
                     for mu, p in zip(means, precision)]).T
        nearest = np.argmin(d2, axis=1)
        eligible = d2[np.arange(len(remaining)), nearest] <= cfg.hdbscan_mahalanobis_radius**2
        labels[remaining[eligible]] = clusters[nearest[eligible]]
        reassigned = int(np.sum(eligible))
    return labels, {"selected_k": int(len(clusters)),
         "raw_unassigned_fraction": raw_frac,
         "unassigned_fraction": float(np.mean(labels == -1)),
         "postassign_enabled": bool(cfg.hdbscan_postassign),
         "postassign_mahalanobis_radius": float(cfg.hdbscan_mahalanobis_radius),
         "postassign_count": reassigned,
         "raw_hdbscan_labels": raw.tolist(), "noisy_label": -1, "stochastic": False,
         "variant": "HDBSCAN + explicitly disclosed Mahalanobis boundary reassignment"}


def _dpmeans_microprune(X, cfg, seed):
    """Sequential DP-means with small-cluster merging."""
    rng = np.random.default_rng(seed)
    centers = X.mean(axis=0)[None, :]
    labels = np.zeros(len(X), dtype=np.int32)
    history = []
    cap_hit = False
    pruned_history = []
    for it in range(20):
        prev = labels.copy()
        prev_k = len(centers)
        for i in rng.permutation(len(X)):
            d2 = np.sum((centers - X[i])**2, axis=1)
            j = int(np.argmin(d2))
            if d2[j] > cfg.dp_lambda and len(centers) < cfg.max_k:
                centers = np.vstack([centers, X[i]])
                labels[i] = len(centers) - 1
            else:
                if d2[j] > cfg.dp_lambda:
                    cap_hit = True
                labels[i] = j
        ids, labels = np.unique(labels, return_inverse=True)
        centers = np.vstack([X[labels == j].mean(axis=0) for j in range(len(ids))])
        sizes = np.bincount(labels, minlength=len(centers))
        micro = np.flatnonzero(sizes < cfg.dp_min_cluster_size)
        main = np.flatnonzero(sizes >= cfg.dp_min_cluster_size)
        if len(main) == 0:
            main = np.array([int(np.argmax(sizes))])
            micro = np.array([j for j in range(len(centers)) if j != main[0]])
        pruned = 0
        if len(micro):
            mask = np.isin(labels, micro)
            d2 = np.sum((X[mask, None, :] - centers[main][None, :, :])**2, axis=2)
            labels[mask] = main[np.argmin(d2, axis=1)]
            pruned = int(mask.sum())
            ids, labels = np.unique(labels, return_inverse=True)
            centers = np.vstack([X[labels == j].mean(axis=0) for j in range(len(ids))])
        pruned_history.append({"iteration": it, "removed_microclusters": int(len(micro)),
                                   "reassigned_points": pruned})
        obj = float(np.sum((X - centers[labels])**2) + cfg.dp_lambda * len(centers))
        history.append(obj)
        if len(centers) == prev_k and np.array_equal(labels, prev):
            break
    return labels, {"selected_k": len(centers), "k_cap_hit": cap_hit, "iterations": it + 1,
                       "lambda_squared": cfg.dp_lambda, "objective": history,
                       "min_cluster_size": cfg.dp_min_cluster_size,
                       "microcluster_reassignments": pruned_history,
                       "variant": "DP-means with microcluster pruning; not monotone original DP-means"}


def _dpmeans_lambda_path_ch(X, cfg, seed):
    """Evaluate a fixed, covariance-scaled DP-means penalty path.

    Calinski-Harabasz selects among nondegenerate fitted partitions, with
    microcluster pruning applied at each candidate penalty."""
    trace = float(np.mean(np.sum((X - X.mean(axis=0))**2, axis=1)))
    if trace <= 0 or not np.isfinite(trace):
        raise ValueError("DP-means requires positive finite trace variance")
    curve = []
    best = None
    for multiplier in cfg.dp_lambda_multipliers:
        lam = float(multiplier * trace)
        candidate_cfg = replace(cfg, dp_lambda=lam)
        labels, metadata = _dpmeans_microprune(X, candidate_cfg, seed)
        k = int(len(np.unique(labels)))
        score = float(calinski_harabasz_score(X, labels)) if 1 < k < len(X) else float("-inf")
        curve.append({"multiplier": float(multiplier), "lambda_squared": lam, "k": k,
                          "calinski_harabasz": (score if np.isfinite(score) else None),
                          "cap_hit": bool(metadata["k_cap_hit"])})
        if np.isfinite(score) and (best is None or score > best[0]):
            best = (score, labels, metadata, lam)
    if best is None:
        # Record when the penalty grid produces no accepted partition.
        lam = float(cfg.dp_lambda_multipliers[len(cfg.dp_lambda_multipliers) // 2] * trace)
        labels, metadata = _dpmeans_microprune(X, replace(cfg, dp_lambda=lam), seed)
        best = (float("nan"), labels, metadata, lam)
        fallback = True
    else:
        fallback = False
    score, labels, metadata, lam = best
    metadata = {**metadata, "lambda_squared": float(lam),
        "dp_penalty_calibration": "prespecified trace(var) multiplier grid; train labels unused",
        "dp_lambda_grid": curve, "lambda_selection_score": (float(score) if np.isfinite(score) else None),
        "mean_squared_radius": trace, "lambda_search_failure": bool(fallback),
        "selected_k": int(len(np.unique(labels))),
        "variant": "DP-means + microprune + CH-selected lambda path (noncanonical hybrid)"}
    return labels, metadata


def _gmeans_baseline(X, cfg, seed):
    centers = X.mean(axis=0)[None, :]
    labels = np.zeros(len(X), dtype=int)
    decisions = []
    cap = False
    k_history = [1]
    for rd in range(cfg.max_k + 3):
        candidates = []
        splits = 0
        for j, c in enumerate(centers):
            group = X[labels == j]
            remaining = len(centers) - j - 1
            if len(group) < cfg.gmeans_min_n or len(candidates) + remaining + 2 > cfg.max_k:
                candidates.append(c)
                continue
            km = KMeans(n_clusters=2, n_init=3, random_state=seed + rd * 23 + j,
                max_iter=100).fit(group)
            v = km.cluster_centers_[1] - km.cluster_centers_[0]
            if np.linalg.norm(v) < 1e-10:
                candidates.append(c)
                continue
            z = group @ (v / np.linalg.norm(v))
            if np.std(z) < 1e-10:
                candidates.append(c)
                continue
            reject, stat, critical, effective_alpha = _ad_reject(z, cfg.gmeans_alpha)
            decisions.append({"round": rd, "cluster": j, "n": len(group), "stat": stat,
                                  "critical": critical, "alpha": effective_alpha,
                                  "split": reject})
            if reject:
                candidates.extend(km.cluster_centers_)
                splits += 1
            else:
                candidates.append(c)
        centers = np.asarray(candidates)
        if len(centers) > 1:
            km = KMeans(n_clusters=len(centers), init=centers, n_init=1, max_iter=150,
                      random_state=seed + rd).fit(X)
            centers, labels = km.cluster_centers_, km.labels_
        k_history.append(int(len(centers)))
        if len(centers) >= cfg.max_k:
            cap = True
        if splits == 0 or cap:
            break
    return labels, {"k_cap_hit": cap, "iterations": rd + 1, "ad_tests": decisions,
        "k_history": k_history}


def gmeans(X, cfg, seed):
    if cfg.gmeans_variant == "icl_split_guard":
        return _gmeans_icl_split_guard(X, cfg, seed)
    if cfg.gmeans_variant == "tail_ashman":
        return _gmeans_tail_ashman(X, cfg, seed)
    lab, meta = _gmeans_baseline(X, cfg, seed)
    meta["variant"] = "G-means with projected Anderson-Darling tests; optional tail-split variant"
    return lab, meta


def _pgmeans_baseline(X, cfg, seed):
    """Projected KS variant fitted on a training subset and tested on a holdout.

    Directions comprise PCA axes and random projections, with Bonferroni
    adjustment across the projection tests."""
    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(X))
    split = int((1 - cfg.pg_holdout) * len(X))
    train, test = X[perm[:split]], X[perm[split:]]
    if len(test) < 40:
        raise ValueError("Insufficient PG holdout size")
    basis = PCA(n_components=X.shape[1]).fit(train).components_
    random_dirs = rng.normal(size=(cfg.pg_n_projections, X.shape[1]))
    random_dirs /= np.maximum(np.linalg.norm(random_dirs, axis=1, keepdims=True), 1e-12)
    directions = np.vstack([basis, random_dirs])
    checks = []
    chosen = cfg.pg_max_k
    accepted = False
    for k in range(1, min(cfg.pg_max_k, len(train) // 20) + 1):
        model = _gmm(train, k, seed, n_init=3)
        pvals = []
        for unit in directions:
            vals = test @ unit
            proj_cdf = lambda v, unit = unit, model = model: _mixture_projected_cdf(np.atleast_1d(v), unit, model)
            pvals.append(float(kstest(vals, proj_cdf, method="asymp").pvalue))
        passed = all(p >= cfg.pg_alpha / len(directions) for p in pvals)
        checks.append({"k": k, "ks_p_values": pvals, "pass_test": passed})
        if passed:
            chosen = k
            accepted = True
            break
    final = _gmm(X, chosen, seed, n_init=3)
    return final.predict(X), {"selected_k": chosen,
        "k_cap_hit": (not accepted and chosen >= cfg.pg_max_k),
      "holdout_fraction": cfg.pg_holdout, "checks": checks, "test_accepted": accepted,
      "variant": "holdout projected KS: training PCA directions plus random directions; Bonferroni corrected"}


def pgmeans(X, cfg, seed):
    if cfg.pgmeans_variant == "train_dipoles":
        return _pgmeans_train_dipoles(X, cfg, seed)
    lab, meta = _pgmeans_baseline(X, cfg, seed)
    meta["variant"] = "Projected-KS PG-means; optional training-derived dipole directions"
    return lab, meta


def _dpmeans_baseline(X, cfg, seed):
    """Sequential DP-means with a cluster cap and recorded objective values."""
    rng = np.random.default_rng(seed)
    centers = X.mean(axis=0)[None, :]
    labels = np.zeros(len(X), dtype=np.int32)
    history = []
    cap_hit = False
    for it in range(20):
        prev = labels.copy()
        prev_k = len(centers)
        for i in rng.permutation(len(X)):
            d2 = ((centers - X[i])**2).sum(axis=1)
            j = int(d2.argmin())
            if d2[j] > cfg.dp_lambda and len(centers) < cfg.max_k:
                centers = np.vstack([centers, X[i]])
                labels[i] = len(centers) - 1
            else:
                if d2[j] > cfg.dp_lambda:
                    cap_hit = True
                labels[i] = j
        unique, labels = np.unique(labels, return_inverse=True)
        centers = np.vstack([X[labels == j].mean(axis=0) for j in range(len(unique))])
        obj = float(np.sum((X - centers[labels])**2) + cfg.dp_lambda * len(centers))
        history.append(obj)
        if len(centers) == prev_k and np.array_equal(labels, prev):
            break
    return labels, {"selected_k": len(centers), "k_cap_hit": cap_hit, "iterations": it + 1,
                       "lambda_squared": cfg.dp_lambda, "objective": history}


def dpmeans(X, cfg, seed):
    if cfg.dpmeans_variant == "lambda_path_ch":
        return _dpmeans_lambda_path_ch(X, cfg, seed)
    if cfg.dpmeans_variant == "microprune":
        return _dpmeans_microprune(X, cfg, seed)
    lab, meta = _dpmeans_baseline(X, cfg, seed)
    meta["variant"] = "Sequential DP-means; optional microcluster merging"
    return lab, meta


def fit_method(method, X, cfg, seed):
    start = time.perf_counter()
    if method == "K-means":
        km = KMeans(n_clusters=cfg.fixed_k, n_init=15, max_iter=300, random_state=seed).fit(X)
        lab = km.labels_
        meta = {"inertia": float(km.inertia_), "n_iter": int(km.n_iter_)}
    elif method == "Fuzzy C-means":
        lab, meta = fcm(X, cfg.fixed_k, seed, m=cfg.fcm_m, restarts=cfg.fcm_restarts)
    elif method == "SOM":
        lab, meta = som(X, cfg.fixed_k, seed, epochs=cfg.som_epochs, restarts=cfg.som_restarts)
    elif method == "G-means":
        lab, meta = gmeans(X, cfg, seed)
    elif method == "GMM-ICL":
        lab, meta = gmm_bic(X, cfg, seed)
    elif method == "X-means":
        lab, meta = xmeans(X, cfg, seed)
    elif method == "PG-means":
        lab, meta = pgmeans(X, cfg, seed)
    elif method == "HDBSCAN":
        lab, meta = hdbscan(X, cfg, seed)
    elif method == "DP-means":
        # Scale the penalty using covariance, then infer the cluster count.
        if cfg.dpmeans_variant == "lambda_path_ch":
            lab, meta = dpmeans(X, cfg, seed)
            mean_sq_radius = float(meta["mean_squared_radius"])
            calibrated_lambda = float(meta["lambda_squared"])
        elif cfg.dpmeans_variant == "microprune":
            mean_sq_radius = float(np.mean(np.sum((X - X.mean(axis=0))**2, axis=1)))
            calibrated_lambda = max(cfg.dp_radius_multiplier * mean_sq_radius,
                cfg.dp_lambda_floor)
        else:
            mean_sq_radius = float(np.mean(np.sum((X - X.mean(axis=0))**2, axis=1)))
            calibrated_lambda = cfg.dp_lambda * X.shape[1] / 3.
        if cfg.dpmeans_variant != "lambda_path_ch":
            dp_cfg = replace(cfg, dp_lambda=calibrated_lambda)
            lab, meta = dpmeans(X, dp_cfg, seed)
            meta.update(mean_squared_radius=mean_sq_radius,
                dp_penalty_calibration=("1.25*trace(var), floor=2.5" if cfg.dpmeans_variant == "microprune" else "historical baseline"))
        meta.update(dp_lambda_feature_scaled=float(calibrated_lambda))
    else:
        raise KeyError(method)
    lab = np.asarray(lab, dtype=np.int32)
    if len(lab) != len(X):
        raise AssertionError("Invalid label count")
    if not np.isfinite(lab).all():
        raise AssertionError("Nonfinite labels")
    meta = {**meta, "wall_seconds": float(time.perf_counter() - start)}
    return lab, meta
