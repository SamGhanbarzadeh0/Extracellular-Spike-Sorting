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

The held-out event-level scores use the last 30% of each recording by time. GMM-ICL obtained an all-code ARI of 0.8995 in simulation 3, compared with perfect agreement on the matched events of simulations 1 and 2. The two-tier detector includes additional unresolved candidates between 3.5 and 4 sigma, increasing all-code recall at the cost of precision. The values in the table are from the reference run.

## Repository structure

```text
Data/          Source descriptions and MAT file checksums
Figures/       All 92 reference figure files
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

The biological identity of code 0, the original onset indexing and the sampling interval unit remain unresolved without the simulator documentation. Matched-event ARI omits missed detections, while event-level F1 counts them and uses training annotations only to map clusters to reference codes for evaluation. The chronological holdout uses recordings already examined during method and feature selection, so the split is an internal holdout. Several clustering implementations are adapted variants, and the soft-entropy ICL approximation should not be compared across differently scaled feature spaces. Refractory violations and event-level bootstrap intervals describe the fitted partitions but are descriptive measures; single-unit isolation and temporal dependence require additional evidence.

## Reference figures

The gallery contains all 92 PNG files from the reference run. Each recording has a set of signal and cluster diagnostics, followed by the nine individual method panels. The five overview plots also appear in their corresponding recording folders.

### Simulation 1

![Simulation 1: clustering overview](Figures/simulation_1_nine_methods.png)

#### Signal and cluster diagnostics

**Filtering and detection**

![Simulation 1: Filtering and detection](Figures/simulation_1/01_preprocessing_detection.png)

Raw voltage, the bandpass-filtered segment, and peaks retained by the detector.

**Waveform representation**

![Simulation 1: Waveform representation](Figures/simulation_1/02_pca_reference_audit.png)

PCA variance, the active feature coordinates, reference annotations, and matched waveforms.

**Nine clustering methods**

![Simulation 1: Nine clustering methods](Figures/simulation_1/03_nine_method_comparison.png)

Partitions in the shared feature space, with inferred cluster counts and unassigned fractions.

**Reference agreement**

![Simulation 1: Reference agreement](Figures/simulation_1/04_reference_contingency.png)

Row-normalized contingency matrices relate annotation codes to inferred clusters.

**Cluster diagnostics**

![Simulation 1: Cluster diagnostics](Figures/simulation_1/05_method_quality_summary.png)

Cluster count, matched-event ARI for codes 1 and 2, unassigned fraction, and the fraction of short within-cluster intervals.

**Parameter sensitivity**

![Simulation 1: Parameter sensitivity](Figures/simulation_1/06_sensitivity.png)

Matched-event ARI as the detection threshold and PCA dimension vary.

**Detection threshold**

![Simulation 1: Detection threshold](Figures/simulation_1/16_threshold_tradeoff.png)

At fixed K=3, the plots relate the clustering agreement of K-means and GMM to event recovery and detected peak count.

#### Individual clustering methods

Each method panel contains the feature-space partition, sample waveforms and medians, available fit or model-order diagnostics, and the waveform distribution within each assigned group.

**K-means**

![Simulation 1: K-means](Figures/simulation_1/per_method/k_means_waveforms.png)

**Fuzzy C-means**

![Simulation 1: Fuzzy C-means](Figures/simulation_1/per_method/fuzzy_c_means_waveforms.png)

**SOM**

![Simulation 1: SOM](Figures/simulation_1/per_method/som_waveforms.png)

**G-means**

![Simulation 1: G-means](Figures/simulation_1/per_method/g_means_waveforms.png)

**GMM-ICL**

![Simulation 1: GMM-ICL](Figures/simulation_1/per_method/gmm_icl_waveforms.png)

**X-means**

![Simulation 1: X-means](Figures/simulation_1/per_method/x_means_waveforms.png)

**PG-means**

![Simulation 1: PG-means](Figures/simulation_1/per_method/pg_means_waveforms.png)

**HDBSCAN**

![Simulation 1: HDBSCAN](Figures/simulation_1/per_method/hdbscan_waveforms.png)

**DP-means**

![Simulation 1: DP-means](Figures/simulation_1/per_method/dp_means_waveforms.png)

### Simulation 2

![Simulation 2: clustering overview](Figures/simulation_2_nine_methods.png)

#### Signal and cluster diagnostics

**Filtering and detection**

![Simulation 2: Filtering and detection](Figures/simulation_2/01_preprocessing_detection.png)

Raw voltage, the bandpass-filtered segment, and peaks retained by the detector.

**Waveform representation**

![Simulation 2: Waveform representation](Figures/simulation_2/02_pca_reference_audit.png)

PCA variance, the active feature coordinates, reference annotations, and matched waveforms.

**Nine clustering methods**

![Simulation 2: Nine clustering methods](Figures/simulation_2/03_nine_method_comparison.png)

Partitions in the shared feature space, with inferred cluster counts and unassigned fractions.

**Reference agreement**

![Simulation 2: Reference agreement](Figures/simulation_2/04_reference_contingency.png)

Row-normalized contingency matrices relate annotation codes to inferred clusters.

**Cluster diagnostics**

![Simulation 2: Cluster diagnostics](Figures/simulation_2/05_method_quality_summary.png)

Cluster count, matched-event ARI for codes 1 and 2, unassigned fraction, and the fraction of short within-cluster intervals.

**Parameter sensitivity**

![Simulation 2: Parameter sensitivity](Figures/simulation_2/06_sensitivity.png)

Matched-event ARI as the detection threshold and PCA dimension vary.

**Detection threshold**

![Simulation 2: Detection threshold](Figures/simulation_2/16_threshold_tradeoff.png)

At fixed K=3, the plots relate the clustering agreement of K-means and GMM to event recovery and detected peak count.

#### Individual clustering methods

Each method panel contains the feature-space partition, sample waveforms and medians, available fit or model-order diagnostics, and the waveform distribution within each assigned group.

**K-means**

![Simulation 2: K-means](Figures/simulation_2/per_method/k_means_waveforms.png)

**Fuzzy C-means**

![Simulation 2: Fuzzy C-means](Figures/simulation_2/per_method/fuzzy_c_means_waveforms.png)

**SOM**

![Simulation 2: SOM](Figures/simulation_2/per_method/som_waveforms.png)

**G-means**

![Simulation 2: G-means](Figures/simulation_2/per_method/g_means_waveforms.png)

**GMM-ICL**

![Simulation 2: GMM-ICL](Figures/simulation_2/per_method/gmm_icl_waveforms.png)

**X-means**

![Simulation 2: X-means](Figures/simulation_2/per_method/x_means_waveforms.png)

**PG-means**

![Simulation 2: PG-means](Figures/simulation_2/per_method/pg_means_waveforms.png)

**HDBSCAN**

![Simulation 2: HDBSCAN](Figures/simulation_2/per_method/hdbscan_waveforms.png)

**DP-means**

![Simulation 2: DP-means](Figures/simulation_2/per_method/dp_means_waveforms.png)

### Simulation 3

![Simulation 3: clustering overview](Figures/simulation_3_nine_methods.png)

#### Signal and cluster diagnostics

**Filtering and detection**

![Simulation 3: Filtering and detection](Figures/simulation_3/01_preprocessing_detection.png)

Raw voltage, the bandpass-filtered segment, and peaks retained by the detector.

**Waveform representation**

![Simulation 3: Waveform representation](Figures/simulation_3/02_pca_reference_audit.png)

PCA variance, the active feature coordinates, reference annotations, and matched waveforms.

**Nine clustering methods**

![Simulation 3: Nine clustering methods](Figures/simulation_3/03_nine_method_comparison.png)

Partitions in the shared feature space, with inferred cluster counts and unassigned fractions.

**Reference agreement**

![Simulation 3: Reference agreement](Figures/simulation_3/04_reference_contingency.png)

Row-normalized contingency matrices relate annotation codes to inferred clusters.

**Cluster diagnostics**

![Simulation 3: Cluster diagnostics](Figures/simulation_3/05_method_quality_summary.png)

Cluster count, matched-event ARI for codes 1 and 2, unassigned fraction, and the fraction of short within-cluster intervals.

**Parameter sensitivity**

![Simulation 3: Parameter sensitivity](Figures/simulation_3/06_sensitivity.png)

Matched-event ARI as the detection threshold and PCA dimension vary.

**Detection threshold**

![Simulation 3: Detection threshold](Figures/simulation_3/16_threshold_tradeoff.png)

At fixed K=3, the plots relate the clustering agreement of K-means and GMM to event recovery and detected peak count.

#### Individual clustering methods

Each method panel contains the feature-space partition, sample waveforms and medians, available fit or model-order diagnostics, and the waveform distribution within each assigned group.

**K-means**

![Simulation 3: K-means](Figures/simulation_3/per_method/k_means_waveforms.png)

**Fuzzy C-means**

![Simulation 3: Fuzzy C-means](Figures/simulation_3/per_method/fuzzy_c_means_waveforms.png)

**SOM**

![Simulation 3: SOM](Figures/simulation_3/per_method/som_waveforms.png)

**G-means**

![Simulation 3: G-means](Figures/simulation_3/per_method/g_means_waveforms.png)

**GMM-ICL**

![Simulation 3: GMM-ICL](Figures/simulation_3/per_method/gmm_icl_waveforms.png)

**X-means**

![Simulation 3: X-means](Figures/simulation_3/per_method/x_means_waveforms.png)

**PG-means**

![Simulation 3: PG-means](Figures/simulation_3/per_method/pg_means_waveforms.png)

**HDBSCAN**

![Simulation 3: HDBSCAN](Figures/simulation_3/per_method/hdbscan_waveforms.png)

**DP-means**

![Simulation 3: DP-means](Figures/simulation_3/per_method/dp_means_waveforms.png)

### Simulation 4

![Simulation 4: clustering overview](Figures/simulation_4_nine_methods.png)

#### Signal and cluster diagnostics

**Filtering and detection**

![Simulation 4: Filtering and detection](Figures/simulation_4/01_preprocessing_detection.png)

Raw voltage, the bandpass-filtered segment, and peaks retained by the detector.

**Waveform representation**

![Simulation 4: Waveform representation](Figures/simulation_4/02_pca_reference_audit.png)

PCA variance, the active feature coordinates, reference annotations, and matched waveforms.

**Nine clustering methods**

![Simulation 4: Nine clustering methods](Figures/simulation_4/03_nine_method_comparison.png)

Partitions in the shared feature space, with inferred cluster counts and unassigned fractions.

**Reference agreement**

![Simulation 4: Reference agreement](Figures/simulation_4/04_reference_contingency.png)

Row-normalized contingency matrices relate annotation codes to inferred clusters.

**Cluster diagnostics**

![Simulation 4: Cluster diagnostics](Figures/simulation_4/05_method_quality_summary.png)

Cluster count, matched-event ARI for codes 1 and 2, unassigned fraction, and the fraction of short within-cluster intervals.

**Parameter sensitivity**

![Simulation 4: Parameter sensitivity](Figures/simulation_4/06_sensitivity.png)

Matched-event ARI as the detection threshold and PCA dimension vary.

**Detection threshold**

![Simulation 4: Detection threshold](Figures/simulation_4/16_threshold_tradeoff.png)

At fixed K=3, the plots relate the clustering agreement of K-means and GMM to event recovery and detected peak count.

#### Individual clustering methods

Each method panel contains the feature-space partition, sample waveforms and medians, available fit or model-order diagnostics, and the waveform distribution within each assigned group.

**K-means**

![Simulation 4: K-means](Figures/simulation_4/per_method/k_means_waveforms.png)

**Fuzzy C-means**

![Simulation 4: Fuzzy C-means](Figures/simulation_4/per_method/fuzzy_c_means_waveforms.png)

**SOM**

![Simulation 4: SOM](Figures/simulation_4/per_method/som_waveforms.png)

**G-means**

![Simulation 4: G-means](Figures/simulation_4/per_method/g_means_waveforms.png)

**GMM-ICL**

![Simulation 4: GMM-ICL](Figures/simulation_4/per_method/gmm_icl_waveforms.png)

**X-means**

![Simulation 4: X-means](Figures/simulation_4/per_method/x_means_waveforms.png)

**PG-means**

![Simulation 4: PG-means](Figures/simulation_4/per_method/pg_means_waveforms.png)

**HDBSCAN**

![Simulation 4: HDBSCAN](Figures/simulation_4/per_method/hdbscan_waveforms.png)

**DP-means**

![Simulation 4: DP-means](Figures/simulation_4/per_method/dp_means_waveforms.png)

### Simulation 5

![Simulation 5: clustering overview](Figures/simulation_5_nine_methods.png)

#### Signal and cluster diagnostics

**Filtering and detection**

![Simulation 5: Filtering and detection](Figures/simulation_5/01_preprocessing_detection.png)

Raw voltage, the bandpass-filtered segment, and peaks retained by the detector.

**Waveform representation**

![Simulation 5: Waveform representation](Figures/simulation_5/02_pca_reference_audit.png)

PCA variance, the active feature coordinates, reference annotations, and matched waveforms.

**Nine clustering methods**

![Simulation 5: Nine clustering methods](Figures/simulation_5/03_nine_method_comparison.png)

Partitions in the shared feature space, with inferred cluster counts and unassigned fractions.

**Reference agreement**

![Simulation 5: Reference agreement](Figures/simulation_5/04_reference_contingency.png)

Row-normalized contingency matrices relate annotation codes to inferred clusters.

**Cluster diagnostics**

![Simulation 5: Cluster diagnostics](Figures/simulation_5/05_method_quality_summary.png)

Cluster count, matched-event ARI for codes 1 and 2, unassigned fraction, and the fraction of short within-cluster intervals.

**Parameter sensitivity**

![Simulation 5: Parameter sensitivity](Figures/simulation_5/06_sensitivity.png)

Matched-event ARI as the detection threshold and PCA dimension vary.

**Detection threshold**

![Simulation 5: Detection threshold](Figures/simulation_5/16_threshold_tradeoff.png)

At fixed K=3, the plots relate the clustering agreement of K-means and GMM to event recovery and detected peak count.

#### Individual clustering methods

Each method panel contains the feature-space partition, sample waveforms and medians, available fit or model-order diagnostics, and the waveform distribution within each assigned group.

**K-means**

![Simulation 5: K-means](Figures/simulation_5/per_method/k_means_waveforms.png)

**Fuzzy C-means**

![Simulation 5: Fuzzy C-means](Figures/simulation_5/per_method/fuzzy_c_means_waveforms.png)

**SOM**

![Simulation 5: SOM](Figures/simulation_5/per_method/som_waveforms.png)

**G-means**

![Simulation 5: G-means](Figures/simulation_5/per_method/g_means_waveforms.png)

**GMM-ICL**

![Simulation 5: GMM-ICL](Figures/simulation_5/per_method/gmm_icl_waveforms.png)

**X-means**

![Simulation 5: X-means](Figures/simulation_5/per_method/x_means_waveforms.png)

**PG-means**

![Simulation 5: PG-means](Figures/simulation_5/per_method/pg_means_waveforms.png)

**HDBSCAN**

![Simulation 5: HDBSCAN](Figures/simulation_5/per_method/hdbscan_waveforms.png)

**DP-means**

![Simulation 5: DP-means](Figures/simulation_5/per_method/dp_means_waveforms.png)

### Comparisons across recordings

**Wavelet representations**

![Wavelet representations](Figures/feature_config_comparison/THREE_FEATURE_CONFIG_COMPARISON.png)

The three wavelet representations share the same detected events. The panels compare held-out ARI for codes 1 and 2 and the number of components selected by training ICL.

**Training mixture order**

![Training mixture order](Figures/feature_config_comparison/TRAIN_ONLY_DELTA_ICL_CURVES.png)

The curves show the ICL difference from the minimum within each representation as the number of Gaussian components varies.

**Chronological event-level F1**

![Chronological event-level F1](Figures/END_TO_END_TWO_TIER_COMPARISON.png)

The final 30% of each recording is scored for codes 1 and 2 and for all three codes. The second detector adds unresolved candidates between 3.5 and 4 noise standard deviations.

**PCA and Haar coefficients**

![PCA and Haar coefficients](Figures/feature_extraction_heldout_ablation.png)

Held-out matched-event ARI compares three-dimensional PCA with ten Haar coefficients selected by KS distance, for the fixed cluster counts in the ablation.

**Amplitude by reference code**

![Amplitude by reference code](Figures/reference_class_amplitude_audit.png)

The median matched peak amplitude is expressed in units of the MAD-based noise estimate for each annotation code.

**Linear separability and event recovery**

![Linear separability and event recovery](Figures/identifiability_audit.png)

The supervised logistic regression control measures class separability among matched waveforms. Event recovery uses the full set of annotated events as its denominator.

**PCA dimension**

![PCA dimension](Figures/pca_dimension_ablation.png)

With K-means fixed at three clusters, matched-event ARI is shown as the waveform representation varies from 2 to 10 principal components.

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
