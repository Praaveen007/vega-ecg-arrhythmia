# Experiment: RR-interval features (not in the deployed model)

`ecg_rr_features.ipynb` adds four RR-interval features to the network and repeats the
leakage-free evaluation of the deployed model. Run on Kaggle (2 GPUs); the notebook keeps its
outputs.

**Features per beat**, from the R-peak annotation times: pre-RR, post-RR, mean RR of the previous
10 beats, and pre-RR / local RR. They are concatenated with the 16 global-average-pooling outputs,
so the first dense layer grows from 16 to 20 inputs.

## Results

| Protocol | Deployed network (no RR) | With RR features |
|---|---|---|
| 10-fold stratified CV, accuracy | 95.64 % | **97.25 % ± 0.37** |
| 10-fold stratified CV, macro-F1 | 82.53 % | **86.94 % ± 2.34** |
| Inter-patient DS1 → DS2, accuracy | 90.40 % | 84.57 % |
| Leave-patients-out (5 folds, pooled), accuracy | – | 86.10 % |
| Parameters / MACs per beat | 3,977 / 555,008 | 4,041 / 555,072 |

Same folds and seeds as the main result. The 10-fold gain is significant (paired t-test
p = 0.0006, corrected resampled t-test p = 0.008, Wilcoxon p = 0.002).

**Per class with RR, 10-fold CV** (Se / PPV): N 97.9 / 99.0, S 82.1 / 74.6, V 95.8 / 90.1,
F 72.1 / 67.1, Q 98.4 / 97.1.

## Why it is not in the deployed model

- **It does not help on unseen patients.** Inter-patient accuracy falls from 90.40 % to 84.57 %,
  and S-class sensitivity on DS2 is 3.7 %: the RR features help on patients already seen in
  training, but they don't transfer.
- **Hardware cost is small** (+64 parameters, +64 MACs, 4 extra Q8.8 inputs computed from the
  R-peak times the firmware already measures), so it stays an option for future work, together
  with patient-adaptive training.
