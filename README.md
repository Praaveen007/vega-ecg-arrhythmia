# VEGA-ECG: On-Device Arrhythmia Classification on the C-DAC VEGA ARIES v2.0 (THEJAS32 RISC-V)

> 🏆 **1st Prize — Embrix'26 Vegathon, Track 2 (TinyML)** · Team ByteForge

Real-time ECG arrhythmia classification running entirely on-device on the
indigenous C-DAC **VEGA ARIES v2.0** board (**THEJAS32** SoC, VEGA ET1031
32-bit RV32IM RISC-V core, 100 MHz, no FPU, no NN accelerator) — part of a
multimodal Edge-AI health monitor (ECG + heart rate/SpO2 + motion + body
temperature), built for the **Embrix'26 Vegathon** (BIT Sathy + C-DAC).

No cloud, no GPU: a 3,977-parameter 1D CNN (`MultiScale-SE-CNN-Tiny` /
LME-SE-RCNN) is quantized to Q8.8 fixed-point with BatchNorm folded into the
convolution weights, and runs from a portable, dependency-free C inference
kernel — no HLS, no `ap_int`, just plain C99 that cross-compiles for
RV32IMAC, Cortex-M and x86-64 alike.

## Status — completed

The final build classifies **live ECG** acquired from an AD8232 front-end with
electrode patches, directly on the ARIES v2.0 board, alongside MAX30102
(HR/SpO2), MPU6050 (motion / fall) and MLX90614 (temperature) on a 20x4 I2C
LCD — all from one combined sketch
(`firmware/arduino_vega/ecg_vega_aries_combined.ino`).

Bring-up followed a gated hardware protocol:

| Stage | What it checks | Result |
|---|---|---|
| 01 | Unit tests | ✅ Passed |
| 02 | Fixed-point vs. float quantization parity | ✅ Passed — 198/200 real MIT-BIH beats, 0.00 pp quantization cost |
| 03 | On-target timing | ✅ Passed |
| 04 | End-to-end beat classification | ✅ Passed |
| 05 | Full pipeline on real hardware | ✅ Passed — 42 real MIT-BIH beats classified on-device, R-R interval / QRS width reported, 719,175 µs vs. an 800,000 µs budget |
| Final | Live AD8232 ECG + vitals sensors + LCD on the board | ✅ Demonstrated at the Vegathon |

Model performance (5-class AAMI: N/S/V/F/Q, leakage-free evaluation: the
beats are split first and only the training portion is balanced):
**95.64% ± 0.84%** 10-fold stratified cross-validation accuracy, and
**90.40%** on unseen patients (inter-patient DS1 → DS2). The figures in the
earlier technical report in `docs/` (98.45% on 6,000 held-out beats, 97.15%
10-fold) came from a split that balanced the classes before splitting, so
duplicated beats appeared in both training and test sets; the leakage-free
figures above replace them.

The full leakage-free evaluation (similarity check, 10-fold CV, unseen-patient tests, baselines,
noise robustness, Q8.8 check) is in [`model/evaluation/`](model/evaluation).

An experiment adding four RR-interval features is in
[`model/experiments/rr_features/`](model/experiments/rr_features): 97.25%
10-fold, but lower on unseen patients, so it is not in the deployed model.

The original development notebook (model design, size reduction and Q8.8 export) is in
[`model/development/`](model/development). Its accuracy figures use the earlier protocol.

A hard preprocessing problem specific to embedded deployment was solved
along the way: training uses zero-phase (`filtfilt`) offline filtering,
but the device must extract beats causally, in real time. Naively doing so
dropped train/device agreement to 64.1%; a 1024-sample causal context
window with centred 256-sample extraction recovered **94.1%** agreement.
See `firmware/host/rpeak.c` and the technical report for the full analysis.

## Repository layout

```
firmware/
  host/            Desktop/host build of the inference kernel — used to
                    cross-verify the fixed-point C kernel against a NumPy
                    reference before anything touches hardware
                    (`make verify`, `make rpeak`, `make real`).
  arduino_vega/     The on-board sketch actually flashed to the VEGA ARIES v2.0
                    (Arduino-framework build: model_forward + rpeak + weights
                    + LCD driver, combined).
model/
  weights_keras.h   Q8.8 weights as exported from the trained Keras model.
  convert_weights.py  Transposes the Keras layout to the C layout used by
                    model_forward.c, with per-element assertions.
  test_vectors.h    Real, quantized MIT-BIH test beats + true labels, used
                    for on-target verification (Stage 02/05).
  evaluation/       Leakage-free evaluation notebooks (similarity check, main
                    result, ablation, baselines) with results summary.
  experiments/rr_features/  RR-interval feature experiment (Kaggle notebook
                    with outputs and results summary).
  development/      Original Colab notebook: model design, shrinking to 3,977
                    parameters, Q8.8 weights.h / test-vector export, first
                    (leaky) evaluation. Kept for the build history.
docs/
  field_visits/     Photos from the team's hospital and clinical-lab visits
                    (Jan and Mar 2026).
  ECG_on_VEGA_technical_report.pdf   Full write-up: architecture, metrics,
                    confusion matrix, hardware verification log, limitations.
  ECG_on_VEGA_paper.pdf              IEEE-style paper draft (VEGA-specific).
  ECG_on_VEGA_deck.pdf               Project slide deck.
images/
  fig1_pipeline.png   End-to-end pipeline: MIT-BIH → training → Q8.8
                    quantization → C kernel → VEGA ARIES → UART output.
  fig_frontend_architecture.png  Tri-branch Conv1D + SE front end with the
                    Q8.8 fixed-point adder.
  fig_aami_beat_classes.png      Example beats of the five AAMI classes.
  fig2_beats.png      Real MIT-BIH beats (Normal vs. ventricular-ectopic)
                    as seen by the network, dequantized from Q8.8.
  fig_confmat.png     Confusion matrix, intra-patient 5-class AAMI split.
  fig_stages.png      Stage-gate hardware verification progress (01–08).
```

## Model architecture (as implemented)

![Tri-branch front end](images/fig_frontend_architecture.png)

*Front end of the network: three parallel Conv1D branches (k = 3, k = 5, k = 7 with dilation 2), each followed by
BatchNorm, ReLU and its own SE block. Each branch's 8 channels are scaled by their SE weights, and the three scaled maps
are added in Q8.8, not concatenated. The result goes to the residual blocks.*


```
input 256x1 (Q8.8, beat normalized to [-1,1], centred on R-peak)
├─ Conv1D(8, k=3)             ─┐
├─ Conv1D(8, k=5)              ├─ each: BN(folded) → ReLU → SE(8→4→8, hard_sigmoid)
└─ Conv1D(8, k=7, dilation=2) ─┘
        Add()   ← fused, not concatenated
ResBlock1: 8→16, k=3, 1x1 projection shortcut
MaxPool1D(2)                  256 → 128
ResBlock2: 16→16, k=3, identity shortcut
MaxPool1D(2)                  128 → 64
GlobalAveragePooling1D        → 16
Dense(16) + ReLU
Dense(5)                      → argmax (AAMI classes N/S/V/F/Q)
```

## The five AAMI beat classes

![Example beats of the five AAMI classes](images/fig_aami_beat_classes.png)

*Example beats from MIT-BIH, one per class: Normal (N), supraventricular ectopic (S), ventricular ectopic (V),
fusion (F) and unknown/paced (Q). Each beat is cut around the R-peak and normalized to [-1, 1] before it goes into the network.*

## Fixed-point notes

- Q8.8 throughout (`value = round(real * 256)`); BatchNorm already folded
  into the convolution weights at export time.
- All MACs accumulate in `int64_t`, requantized once with round-half-up
  `>> 8` and saturated to `int16_t`.
- `hard_sigmoid` is Keras's `clip(0.2x + 0.5, 0, 1)`, **not** a logistic
  sigmoid — every SE gate depends on getting this exact.
- Branch 3 is dilated (`k=7, dilation=2`, 13-tap span), not a plain k=7.

## Build & verify (host side)

```sh
cd firmware/host
make verify      # builds, runs the kernel, cross-checks against NumPy
make rpeak       # runs the R-peak detector against synthetic test vectors
make real        # validates against real, labelled MIT-BIH beats
```

## Hardware

- **Board:** C-DAC VEGA ARIES v2.0 (THEJAS32 SoC, VEGA ET1031 RV32IM RISC-V
  core, 100 MHz, 256 KB SRAM, 2 MB flash, no FPU, no accelerator)
- **Sensors:** AD8232 ECG front-end (live electrodes), MAX30102 (HR/SpO2),
  MPU6050 (motion / fall), MLX90614 (temperature), 20x4 I2C LCD, UART
  telemetry to a laptop dashboard

## Acknowledgements / references

MIT-BIH Arrhythmia Database (PhysioNet); AAMI EC57/EC38; de Chazal et al.
2004 (inter-patient heartbeat classification); Pan & Tompkins 1985 (QRS
detection); Hu, Shen & Sun 2018 (Squeeze-and-Excitation Networks); C-DAC
VEGA ARIES v2.0 / THEJAS32 SoC documentation. Full reference list in
`docs/ECG_on_VEGA_paper.pdf`.

## Team ByteForge

- [Praaveen Hari G S](https://github.com/Praaveen007)
- [Indra Priyadharshani M G](https://github.com/INDRA2006MG)
- [Rahul Sivesh S](https://github.com/Rahul-Sivesh)
