# Extracellular Spike Sorting

## Overview

This study compares extracellular spike detection, waveform representation, and clustering across five simulated recordings. Each recording contains approximately 120 s of voltage samples at 24 kHz under the working time-unit interpretation. The pipeline uses a 300-3000 Hz Butterworth bandpass, positive-peak detection at four robust noise standard deviations, and 70-sample waveform windows. The main representation combines three-level db4 coefficients, squared Kolmogorov-Smirnov distance weights, and five-dimensional PCA with regularized scaling.

The project began as a 2019 course project at the Neural Engineering Laboratory, Iran University of Science and Technology (IUST). In 2026 it was extended into a Python benchmark of nine clustering methods: K-means, fuzzy C-means, SOM, G-means, GMM-ICL, X-means, PG-means, HDBSCAN, and DP-means. All methods use the same primary detections and waveform representation. Separate experiments examine the cluster-count choice, feature representation, chronological holdout, and sensitivity to detection and clustering parameters.

## Key results

| Measure | Reference result |
|---|---:|
| Recording-method combinations | 5 x 9 = 45 |
| GMM-ICL mean matched-event ARI, codes 0/1/2 | 0.9624 |
| GMM-ICL mean matched-event ARI, codes 1/2 | 0.9728 |
| Held-out micro-F1, codes 1/2, 4-sigma detection | 0.9738 |
| Held-out micro-F1, codes 0/1/2, 4-sigma detection | 0.7131 |
| Held-out micro-F1, codes 0/1/2, two-tier detection | 0.7368 |

The held-out event-level scores use the last 30% of each recording by time. GMM-ICL obtained an all-code ARI of 0.8995 in simulation 3, compared with perfect agreement on the matched events of simulations 1 and 2. The two-tier detector includes additional unresolved candidates between 3.5 and 4 sigma, increasing all-code recall at the cost of precision. The tabulated scores are from the completed November 22, 2026 reference execution.

![Nine-method comparison on simulation 3](Figures/simulation_3_nine_methods.png)

Simulation 3 illustrates the differences in partition geometry and estimated model order across the nine methods.

![Chronological event-level evaluation](Figures/END_TO_END_TWO_TIER_COMPARISON.png)

Event-level F1 for the primary and two-tier detectors, separated by the two-code and all-code scoring populations.

![Wavelet feature configuration comparison](Figures/feature_config_comparison/THREE_FEATURE_CONFIG_COMPARISON.png)

Three feature representations are compared using training-only model-order selection and held-out matched-event ARI.

![Reference category separability and recovery](Figures/identifiability_audit.png)

The supervised waveform separability control is shown alongside the fraction of annotated events recovered by detection.

## Repository structure

```text
Data/          Source descriptions and MAT file checksums
Figures/       Selected reference figures
Notebooks/     Spike-sorting benchmark and reproducible analysis
Results/       Reference tables, manifest, and event-matching protocol
Scripts/       Preprocessing, clustering, evaluation, and plotting modules
tests/         Synthetic numerical and regression tests
```

## Usage

Clone the repository and work from its root:

```bash
git clone https://github.com/SamGhanbarzadeh0/Extracellular-Spike-Sorting.git
cd Extracellular-Spike-Sorting
python -m pip install -r requirements.txt
python -m pytest -q
```

Open [the benchmark notebook](Notebooks/01_spike_sorting_benchmark.ipynb). The default `RUN_MODE = "reference"` loads the tracked tables and figures without requiring the source recordings. To repeat the analysis, place `simulation_1.mat` through `simulation_5.mat` in `Data/`, verify them against `Data/SHA256SUMS.txt`, and set `RUN_MODE = "recompute"`. For Colab, set `DATA_DIR_OVERRIDE` if the recordings are stored in a different Drive folder. Keep `FULL_VALIDATION = True` to run the ten-seed and supplementary controls. Each recomputation writes to a separate local output directory, leaving the published tables intact; `RESUME_OUTPUT_DIR` points to an earlier run if a validation stage was interrupted.

The reference environment used Python 3.13.18, NumPy 2.4.6, SciPy 1.16.3, pandas 2.2.3, and scikit-learn 1.6.1. A December 10, 2026 replay with scikit-learn 1.8.0, Python 3.13.5, NumPy 2.3.5, and SciPy 1.17.0 matched 43 of 45 primary all-code ARI values; the two differences were HDBSCAN on simulations 3 and 5. All held-out event-level micro-F1 values matched. Supplementary sweeps were also replayed, with differences in HDBSCAN-related diagnostics and small amplitude-quantile rounding differences. The [manifest](Results/manifest.json) records the reference execution, source hashes, and the replay comparison. Published figures and numerical tables remain those of the reference environment.

## Data availability

The five source MAT files are maintained separately from Git. Their SHA-256 fingerprints are recorded in [Data/SHA256SUMS.txt](Data/SHA256SUMS.txt). The [v1.0.0 release](https://github.com/SamGhanbarzadeh0/Extracellular-Spike-Sorting/releases/tag/v1.0.0) contains a release-asset checksum list; the full reference-results archive and source MAT bundle are not attached there as of December 10, 2026. The code license does not extend to laboratory-provided data.

## Limitations

The five simulated recordings contain reference codes 0, 1, and 2. Code 0 may represent background or multi-unit activity; its biological identity, the original onset-index convention, and the millisecond interpretation of `samplingInterval` require the source simulator documentation. Matched-event ARI is conditional on detection and matching, whereas event-level F1 includes missed events and assignment errors. The chronological holdout is within recordings already used to explore features and thresholds, and training annotations are used for Hungarian relabeling only at evaluation. G-means, X-means, PG-means, HDBSCAN reassignment, and DP-means implement the adaptations described in `Scripts/clustering.py`; the GMM criterion uses a soft-entropy approximation to ICL. Absolute information criteria across feature spaces of different scales and dimensions are not directly comparable. Refractory-interval violations and event-level bootstrap intervals are descriptive diagnostics; they do not establish single-unit isolation or account for all temporal dependence.

## References

1. Quian Quiroga, R., Nadasdy, Z., & Ben-Shaul, Y. (2004). Unsupervised spike detection and sorting with wavelets and superparamagnetic clustering. *Neural Computation, 16*, 1661-1687. [doi:10.1162/089976604774201631](https://doi.org/10.1162/089976604774201631).
2. Biernacki, C., Celeux, G., & Govaert, G. (2000). Assessing a mixture model for clustering with the integrated completed likelihood. *IEEE Transactions on Pattern Analysis and Machine Intelligence, 22*, 719-725. [doi:10.1109/34.865189](https://doi.org/10.1109/34.865189).
3. Hamerly, G., & Elkan, C. (2003). Learning the k in k-means. *Advances in Neural Information Processing Systems 16*. [Proceedings](https://papers.nips.cc/paper_files/paper/2003/hash/234833147b97bb6aed53a8f4f1c7a7d8-Abstract.html).
4. Pelleg, D., & Moore, A. W. (2000). X-means: Extending K-means with efficient estimation of the number of clusters. *Proceedings of ICML*. [DBLP record](https://dblp.org/rec/conf/icml/PellegM00.html).
5. Feng, Y., & Hamerly, G. (2006). PG-means: Learning the number of clusters in data. *Advances in Neural Information Processing Systems 19*. [Proceedings](https://proceedings.neurips.cc/paper_files/paper/2006/hash/a9986cb066812f440bc2bb6e3c13696c-Abstract.html).
6. Kulis, B., & Jordan, M. I. (2012). Revisiting k-means: New algorithms via Bayesian nonparametrics. *Proceedings of ICML*. [Author manuscript](https://arxiv.org/abs/1111.0352).
7. Campello, R. J. G. B., Moulavi, D., & Sander, J. (2013). Density-based clustering based on hierarchical density estimates. *Advances in Knowledge Discovery and Data Mining*. [doi:10.1007/978-3-642-37456-2_14](https://doi.org/10.1007/978-3-642-37456-2_14).

## License

The code and author-owned documentation are available under the [MIT License](LICENSE). External laboratory data and third-party material remain subject to their own terms.

Sam Ghanbarzadeh | [ORCID 0000-0003-4040-1098](https://orcid.org/0000-0003-4040-1098)
