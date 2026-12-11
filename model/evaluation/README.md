# Leakage-free evaluation of the ECG model

These notebooks re-evaluate the 3,977-parameter multi-scale SE-residual 1D CNN (the network on the
VEGA board and on the PYNQ-Z2 FPGA) after a data-leakage problem was found in the first
evaluation. They run on Kaggle or Colab (T4 GPU) and download MIT-BIH from PhysioNet themselves.

| Notebook | What it does | Outputs kept |
|---|---|---|
| `01_similarity_check.ipynb` | measures how close each test beat is to its nearest training beat under the old and new protocols | yes |
| `02_main_leakage_free.ipynb` | main result: 10-fold CV, inter-patient and leave-patients-out tests, Q8.8 deployment check, noise robustness, automatic R-peak detector, paper numbers | yes |
| `03_ablation.ipynb` | the five ablation variants on the same folds (teammate B's share; v3 settings) | no (results below are from the run's exported results) |
| `04_baselines.ipynb` | four baseline networks on the same folds (teammate C's share) | yes |

## What went wrong and how it was fixed

The first protocol balanced the classes (by duplicating and augmenting rare beats) **before**
splitting into training and test sets, so copies of the same beat ended up on both sides.
The fixed protocol splits the **original** 109,452 beats first, then balances only the training
portion.

| Protocol | Test beats with an exact copy in training | Median max. correlation to a training beat |
|---|---|---|
| Original: balance → split | 20,588 of 40,000 (51.47 %) | 1.0000 |
| Revised: split → balance training only | 0 | 0.9971 |
| Patient-disjoint DS1 → DS2 | 0 | 0.9654 |

In the original protocol 93 % of the S test beats and 100 % of the F test beats had an exact copy
in training.

## Results (revised protocol)

**10-fold stratified CV**, 109,452 original beats (N 90,594, S 2,781, V 7,235, F 802, Q 8,040):

| Metric | Value |
|---|---|
| Accuracy | **95.64 % ± 0.84** |
| Macro-F1 | 82.53 % ± 2.59 |
| Balanced accuracy | 83.64 % ± 2.78 |
| Per-class F1 | N 97.46, S 62.48, V 87.56, F 67.67, Q 97.45 |

**Unseen patients** (records of the test patients never seen in training):

| Protocol | Accuracy | Macro-F1 (N/S/V/F) | S Se / PPV | V Se / PPV |
|---|---|---|---|---|
| Inter-patient DS1 → DS2 (49,692 beats) | **90.40 %** | 44.16 % | 1.7 / 4.1 | 83.2 / 75.4 |
| Leave-patients-out, 5 folds (pooled) | 85.10 % (fold mean 85.36 ± 5.54) | 35.04 % | 0.6 / 0.6 | 60.8 / 39.1 |

The accuracy on unseen patients is carried mostly by N and V; S and F beats of new patients are
rarely recognised. This is the model's main limitation and the main target of future work.

**Ablation on the same 10 folds** (mean ± SD; p-values: paired t-test / Wilcoxon against the full model):

| Variant | Parameters | Accuracy | Macro-F1 | Δ macro-F1 (pp) | p (t / W) |
|---|---|---|---|---|---|
| Full network | 3,977 | 95.64 ± 0.84 | 82.53 ± 2.59 | – | – |
| No SE attention | 3,749 | 95.27 ± 0.64 | 80.23 ± 3.26 | −2.29 | 0.074 / 0.064 |
| No dilation (k = 7, d = 1) | 3,977 | 94.42 ± 1.76 | 78.15 ± 4.01 | −4.38 | 0.010 / 0.014 |
| No residual connections | 3,833 | 94.78 ± 1.48 | 76.32 ± 7.50 | −6.20 | 0.044 / 0.020 |
| Concatenation + 1 × 1 fusion | 4,177 | 95.39 ± 0.70 | 80.56 ± 3.59 | −1.96 | 0.099 / 0.131 |
| Single scale (k = 5) | 3,665 | 93.50 ± 4.27 | 72.16 ± 17.87 | −10.37 | 0.133 / 0.002 |

Removing any component lowers macro-F1. The drop is significant for dilation, residual connections
and the multi-scale branches; SE attention gives a consistent 2.29 pp gain that is not significant
at the 5 % level. Balancing with exact duplicates instead of perturbed copies gave only
89.20 ± 3.80 % accuracy and 71.57 ± 4.29 % macro-F1, because each fusion beat was copied about
12 times and the model overfitted to the copies.

**Baselines on the same 10 folds** (from the fold logs in `04_baselines.ipynb`) and on DS1 → DS2:

| Model | Parameters | 10-fold accuracy | 10-fold macro-F1 | DS1 → DS2 accuracy | DS1 → DS2 macro-F1 (N/S/V/F) |
|---|---|---|---|---|---|
| This network | 3,977 | 95.64 % | 82.53 % | 90.40 % | 44.16 % |
| Plain 1D-CNN | 7,333 | 96.14 % | 78.64 % | 89.89 % | 43.95 % |
| ResNet-1D | 86,341 | 97.04 % | 85.70 % | 89.03 % | 23.55 % |
| Acharya et al. 2017 CNN | 19,205 | 95.96 % | 83.53 % | 80.74 % | 38.91 % |
| DS-CNN (lightweight) | 5,141 | 95.58 % | 81.82 % | 90.09 % | 37.68 % |

**Deployment checks**

| Check | Result |
|---|---|
| Q8.8 fixed point vs float, fold 2 (10,946 untouched test beats) | 96.05 % vs 96.18 %; 99.47 % of predictions agree |
| Beats centred by an automatic R-peak detector (XQRS, Se 99.21 %, PPV 99.30 %) | 95.68 % on detected beats; 94.93 % counting missed beats as errors |
| Noise (MIT-BIH Noise Stress Test), 6 dB SNR | baseline wander 95.63 %, electrode motion 92.09 %, muscle artefact 90.48 % |
| PYNQ-Z2 accelerator | 1.684 ms per beat, 0.228 W PL fabric dynamic power |

An experiment that adds four RR-interval features is in
[`../experiments/rr_features/`](../experiments/rr_features).
