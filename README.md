# Extracellular Spike Sorting

## Overview

This study compares extracellular spike detection, waveform representation, and clustering across five simulated recordings. Each recording contains approximately 120 s of voltage samples at 24 kHz under the working time-unit interpretation. The pipeline uses a 300-3000 Hz Butterworth bandpass, positive-peak detection at four MAD-based noise standard deviations, and 70-sample waveform windows. The main representation combines three-level db4 coefficients, squared Kolmogorov-Smirnov distance weights, and five-dimensional PCA with regularized scaling.

The original 2019 work was carried out at the Neural Engineering Laboratory, Iran University of Science and Technology (IUST). In 2026 it was extended into a Python benchmark of nine clustering methods: K-means, fuzzy C-means, SOM, G-means, GMM-ICL, X-means, PG-means, HDBSCAN, and DP-means. All methods use the same primary detections and waveform representation. Separate experiments examine the cluster-count choice, feature representation, chronological holdout, and sensitivity to detection and clustering parameters.

## Results

| Measure | Reference result |
|---|---:|
| Recording-method combinations | 5 x 9 = 45 |
| GMM-ICL mean matched-event ARI, codes 0/1/2 | 0.9624 |
| GMM-ICL mean matched-event ARI, codes 1/2 | 0.9728 |
| Held-out micro-F1, codes 1/2, 4-sigma detection | 0.9738 |
| Held-out micro-F1, codes 0/1/2, 4-sigma detection | 0.7131 |
| Held-out micro-F1, codes 0/1/2, two-tier detection | 0.7368 |

The held-out event-level scores use the last 30% of each recording by time. GMM-ICL obtained an all-code ARI of 0.8995 in simulation 3, compared with perfect agreement on the matched events of simulations 1 and 2. The two-tier detector includes additional unresolved candidates between 3.5 and 4 sigma, increasing all-code recall at the cost of precision.

## Key figures

![Figure 1: Bandpass filtering and 4-sigma spike detection in simulation 3](Figures/simulation_3/01_preprocessing_detection.png)

Raw voltage, the 300-3000 Hz bandpass-filtered signal, and positive peaks retained at the 4-sigma threshold in simulation 3.

![Figure 2: Comparison of nine clustering methods in simulation 3](Figures/simulation_3/03_nine_method_comparison.png)

For matched events with codes 1 and 2 in simulation 3, GMM-ICL and PG-means attain an ARI of 0.8715, compared with 0.3707 for K-means.

![Figure 3: GMM-ICL spike waveforms and model-order selection in simulation 3](Figures/simulation_3/per_method/gmm_icl_waveforms.png)

GMM-ICL resolves three groups in simulation 3, with waveform medians, 10th-90th percentile envelopes, and the mixture-order diagnostic.

![Figure 4: Reference contingency matrices across nine methods in simulation 3](Figures/simulation_3/04_reference_contingency.png)

The reference contingency matrices show the mixing of codes 1 and 2, the four-cluster X-means partition, and the unassigned HDBSCAN events in simulation 3.

![Figure 5: Chronological 70/30 held-out event-level micro-F1 comparison](Figures/END_TO_END_TWO_TIER_COMPARISON.png)

Across the last 30% of all five recordings, micro-F1 is 0.9738 for codes 1 and 2 and 0.7131 for all codes, rising to 0.7368 for all codes with two-tier detection.

![Figure 6: Comparison of three wavelet feature configurations across all five recordings](Figures/feature_config_comparison/THREE_FEATURE_CONFIG_COMPARISON.png)

Across all five recordings, db4-KS2-weighted-PCA5 selects K=3 by training ICL, whereas Haar-KS10 selects K=2 in simulations 3 and 5 and db4-KS10 in simulation 5.

![Figure 7: Training-only delta ICL curves across candidate cluster counts](Figures/feature_config_comparison/TRAIN_ONLY_DELTA_ICL_CURVES.png)

The training-only delta ICL curves locate the minimum at K=3 for the weighted db4-PCA representation in every recording.

![Figure 8: Peak amplitude distributions by reference annotation code](Figures/reference_class_amplitude_audit.png)

Matched code-0 peaks have a median amplitude near 4.95 noise standard deviations, close to the 4-sigma detection threshold.

![Figure 9: Conditional linear separability versus total event recovery](Figures/identifiability_audit.png)

Conditional balanced accuracy ranges from 0.9514 to 1.0000 despite recovering only 45.58-63.63% of all annotated events.

![Figure 10: Detection threshold trade-off between matched-event ARI and recovery in simulation 3](Figures/simulation_3/16_threshold_tradeoff.png)

In simulation 3, raising the detection threshold from 4 to 5 sigma increases matched-event ARI for K-means and GMM at K=3 while reducing reference-event recovery.

See the [complete figure gallery](Figures/GALLERY.md) for all 87 figures across simulations 1 through 5.

## Repository structure

```text
Data/          Source descriptions and MAT file checksums
Figures/       All 87 reference figure files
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

Open [the benchmark notebook](Notebooks/01-%20ExtraCellular%20-%20Spike%20Sorting.ipynb). The default `RUN_MODE = "reference"` loads the tracked tables and figures without requiring the source recordings. To repeat the analysis, place `simulation_1.mat` through `simulation_5.mat` in `Data/`, check their SHA-256 digests against `Data/SHA256SUMS.txt`, and set `RUN_MODE = "recompute"`. For Colab, set `DATA_DIR_OVERRIDE` if the recordings are stored in a different Drive folder. Keep `FULL_VALIDATION = True` to run the ten-seed and supplementary controls. Each recomputation writes to a separate local output directory, leaving the published tables intact; `RESUME_OUTPUT_DIR` points to an earlier run if a validation stage was interrupted.

The reference environment used Python 3.13.18, NumPy 2.4.6, SciPy 1.16.3, pandas 2.2.3, and scikit-learn 1.6.1. A replay in an updated environment with scikit-learn 1.8.0 reproduced 43 of 45 primary all-code ARI values and all held-out micro-F1 scores, with small HDBSCAN differences in simulations 3 and 5. The [manifest](Results/manifest.json) records the reference configuration and source hashes.

## Data availability

The five source MAT files are maintained separately from Git. Their SHA-256 fingerprints are recorded in [Data/SHA256SUMS.txt](Data/SHA256SUMS.txt). The [v1.0.0 release](https://github.com/SamGhanbarzadeh0/Extracellular-Spike-Sorting/releases/tag/v1.0.0) contains a release-asset checksum list; the full reference-results archive and source MAT bundle are not attached there. The code license does not extend to laboratory-provided data.

## Limitations

The biological identity of code 0, the original onset indexing, and the sampling interval unit remain unresolved without the simulator documentation. Matched-event ARI omits missed detections, while event-level F1 counts them and uses training annotations only to map clusters to reference codes for evaluation. The chronological holdout uses recordings already examined during method and feature selection, so the split is an internal holdout. Several clustering implementations are adapted variants, and the soft-entropy ICL approximation should not be compared across differently scaled feature spaces. Refractory violations and event-level bootstrap intervals describe the fitted partitions but are descriptive measures; single-unit isolation and temporal dependence require additional evidence.

## References

1. Quian Quiroga, R., Nadasdy, Z., & Ben-Shaul, Y. (2004). Unsupervised spike detection and sorting with wavelets and superparamagnetic clustering. *Neural Computation, 16*, 1661-1687. [doi:10.1162/089976604774201631](https://doi.org/10.1162/089976604774201631).
2. Biernacki, C., Celeux, G., & Govaert, G. (2000). Assessing a mixture model for clustering with the integrated completed likelihood. *IEEE Transactions on Pattern Analysis and Machine Intelligence, 22*, 719-725. [doi:10.1109/34.865189](https://doi.org/10.1109/34.865189).
3. Hamerly, G., & Elkan, C. (2003). Learning the k in k-means. *Advances in Neural Information Processing Systems 16*. [Proceedings](https://papers.nips.cc/paper_files/paper/2003/hash/234833147b97bb6aed53a8f4f1c7a7d8-Abstract.html).
4. Pelleg, D., & Moore, A. W. (2000). X-means: Extending K-means with efficient estimation of the number of clusters. *Proceedings of ICML*. [DBLP record](https://dblp.org/rec/conf/icml/PellegM00.html).
5. Feng, Y., & Hamerly, G. (2006). PG-means: Learning the number of clusters in data. *Advances in Neural Information Processing Systems 19*. [Proceedings](https://proceedings.neurips.cc/paper_files/paper/2006/hash/a9986cb066812f440bc2bb6e3c13696c-Abstract.html).
6. Kulis, B., & Jordan, M. I. (2012). Revisiting k-means: New algorithms via Bayesian nonparametrics. *Proceedings of ICML*. [Author manuscript](https://arxiv.org/abs/1111.0352).
7. Campello, R. J. G. B., Moulavi, D., & Sander, J. (2013). Density-based clustering based on hierarchical density estimates. *Advances in Knowledge Discovery and Data Mining*. [doi:10.1007/978-3-642-37456-2_14](https://doi.org/10.1007/978-3-642-37456-2_14).

## License

The code and documentation are available under the [MIT License](LICENSE). External laboratory data and third-party material remain subject to their own terms.

Sam Ghanbarzadeh | [ORCID 0000-0003-4040-1098](https://orcid.org/0000-0003-4040-1098)
