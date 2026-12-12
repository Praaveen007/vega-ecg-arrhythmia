# Model development notebook (original protocol)

`ecg_model_development.ipynb` is the original Colab notebook in which the ECG model was designed, shrunk to fit the hardware, exported and first evaluated. Its outputs are kept as they were when it was run.

**The accuracy figures in this notebook are not the project's results.** The notebook balanced the classes before splitting into train and test sets, so copies of the same beat landed on both sides. The leakage-free figures are in [`../evaluation/`](../evaluation): 95.64% 10-fold and 90.40% on unseen patients. This notebook is kept to show how the model and the hardware export were built.

## What is in it

| Cells | Step |
|---|---|
| Data | Downloads the 48 MIT-BIH records, band-pass filters, cuts 256-sample beats around each R-peak (90 before), maps to the 5 AAMI classes. Gives 109,452 beats, 82.8% of them Normal |
| Balancing and split | Resamples to 8,000 beats per class, then splits 28,000 / 6,000 / 6,000. This is the step that caused the leakage |
| First model | Multi-scale SE-residual CNN with 52,721 parameters |
| Shrinking for hardware | Small, medium and tiny variants. The tiny model (8 / 16 channels, **3,977 parameters**) is the one deployed on the PYNQ-Z2 and VEGA |
| Hardware export | Folds BatchNorm into the conv weights and writes Q8.8 `weights.h` (21.7 KB for the tiny model), with shape checks on the SE layers. Writes `test_vectors.h` (50, then 300 beats) and `X_test_q88.npy` for the board |
| Evaluation | 10-fold CV, layer-wise Q8.8 error, ablation, cross-database test on INCART, DS1→DS2 inter-patient split, simulated Q8.8 accuracy, lead check and noise sweep |

## Results under the original protocol

These numbers are recorded for completeness and are superseded by `../evaluation/`.

| Test | Result |
|---|---|
| 52,721-parameter model, 6,000 test beats | 99.32% |
| Tiny model, 10-fold CV | 97.15% ± 0.72% |
| Ablation (tiny model) | full 97.77%, no SE 96.33%, no dilation 91.55%, no residual 97.03% |
| Q8.8 weight quantization error | mean 0.000976, max 0.001953 (half an LSB) |
| Inter-patient DS1 → DS2 | 23.64% |
| INCART (different database) | 32.95% |
| Simulated Q8.8 activations | 78.52% vs 98.45% float |
| Noise sweep | 75.94% clean, 40.38% at 0 dB SNR |

The near-perfect beat-level accuracy, the 23.64% on unseen patients and the 20-point quantization drop pointed to the leakage. The fixed protocol in `../evaluation/` splits the original beats first and balances only the training portion. It gives 90.40% on DS1 → DS2, and a Q8.8 deployment check at 96.05% vs 96.18% float.

## Notes

- Built for Google Colab with a GPU. It downloads MIT-BIH itself with `wfdb`. The Drive-mount cells near the middle only reload saved models after a session restart.
- Two cells stopped with an error during the original run:
  - The first accuracy-table cell failed because the tiny model was not loaded in that session.
  - The DS1/DS2 cell finished training, then failed while saving the weights file. The next cell evaluated the trained model from memory.
- The Colab install log and download widgets were removed from the outputs. Nothing else was changed.
