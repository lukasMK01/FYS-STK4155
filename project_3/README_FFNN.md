# FFNN: hyperspectral cloud property retrieval

**FYS-STK4155 — Project 3, University of Oslo**  
FFNN contribution: Esme Hookham. Shared data preparation and original baseline helpers: Lukas Monrad-Krohn.

This directory contains the NumPy feed-forward neural network (FFNN), classical baseline experiments and physical identifiability analyses accompanying the report *Retrieving Cloud Properties from Hyperspectral Remote Sensing using Neural Networks*. The CNN workflow is documented separately in `README_CNN.md`.

## 1. Overview

The objective is to retrieve liquid effective radius, ice effective radius, total optical thickness and ice optical thickness fraction from simulated hyperspectral transmittance. The FFNN is implemented using explicit forward propagation, backpropagation and Adam optimisation in NumPy, without TensorFlow or automatic differentiation.

The investigation consists of grouped cross-validation, joint hyperparameter search, extended convergence experiments, regularisation, spectral selection, target weighting, repeated-seed confirmation, classical baseline comparisons and final grouped holdout evaluation. Physical sensitivity and Jacobian analyses investigate limitations of the inverse problem.

## 2. File inventory

| File | Purpose |
|---|---|
| `ffnn_data.py` | Original shared LUT preparation, noise, spectral views, scaling and scoring, preserved for the FFNN experiments. |
| `ffnn_model.py` | NumPy FFNN, masked loss, backpropagation, dropout, Adam and early stopping. |
| `ffnn_splits.py` | Grouped development, validation and holdout partitions. |
| `ffnn_evaluate.py` | Common evaluation protocol, experiment identifiers and result storage. |
| `ffnn_run.py` | Joint hyperparameter search and resumable CV execution. |
| `ffnn_extended.py` | Extended convergence and learning-rate experiments; also contains an alternative regularisation stage. |
| `ffnn_regularisation.py` | Final factorial dropout/L2 search. |
| `ffnn_spectral.py` | Spectral range and binning search. |
| `ffnn_weighting.py` | Ice-radius loss-weight experiments. |
| `ffnn_confirm.py` | Four finalists evaluated across five folds and five seeds. |
| `ffnn_baseline_helpers.py` | Inherited baseline training functions and options. |
| `ffnn_baselines.py` | Grouped classical baseline experiments. |
| `ffnn_final_holdout.py` | Frozen selected configurations and final holdout evaluation. |
| `ffnn_analyse.py` | Hyperparameter, convergence and performance summaries. |
| `ffnn_analyse_baselines.py` | Baseline CV comparison and selection manifest. |
| `ffnn_analyse_confirmation.py` | Finalist comparisons and variability summaries. |
| `ffnn_analyse_regularisation.py` | Regularisation analysis and plots. |
| `ffnn_analyse_spectral.py` | Spectral selection analysis and plots. |
| `ffnn_analyse_weighting.py` | Target weighting analysis and plots. |
| `ffnn_analyse_final_physics.py` | Conditional retrieval errors and scatter plots. |
| `ffnn_analyse_final_uncertainty.py` | Group-bootstrap uncertainty and error attribution. |
| `ffnn_analyse_sensitivity.py` | Noise-weighted adjacent-spectrum sensitivity analysis. |
| `ffnn_analyse_jacobian.py` | Local finite-difference Jacobians, whitening and SVD. |
| `ffnn_runtimes.py` | Runtime, parameter count and convergence summaries. |
| `ffnn_runtime_short.py` | Condensed runtime summary. |
| `ffnn_benchmark.py` | Auxiliary runtime benchmarking. |
| `ffnn_diagnose_lut.py` | Auxiliary LUT diagnostics. |
| `test_ffnn_gradients.py` | Numerical finite-difference gradient checks. |
| `test_ffnn_evaluate.py` | Evaluation consistency checks. |
| `requirements_ffnn.txt` | Recorded direct Python dependency versions. |
| `setup_ffnn_env.sh` | Local input and output environment variables. |
| `ffnn_configs/` | Archived experimental designs and input checksums. |
| `legacy/ffnn/` | Superseded scripts retained for historical reference. |

## 3. Installation

Run all commands from `project_3`. The recorded FFNN experiments used Python 3.12.0 on a MacBook Air. The direct dependency versions are recorded in `requirements_ffnn.txt` (NumPy 2.5.2, SciPy 1.18.1, pandas 3.0.5, scikit-learn 1.9.0, Matplotlib 3.11.1). Use a separate environment from the CNN.

```bash
git clone https://github.com/lukasMK01/FYS-STK4155.git
cd FYS-STK4155/project_3
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements_ffnn.txt
```

The pinned versions describe the recorded environment, not a fully tested cross-platform lockfile. Installation in a new environment has not been independently verified.

## 4. Input data

Place these original input files in `project_3/`:

- `miniLUT_zenith_transmittance.npz`
- `dark_noise_versions_transmittance_452bands.csv`

The first contains simulated transmittance and physical cloud parameters; the second contains wavelength-dependent measurement-noise estimates. These files are excluded from Git. Consult the shared CNN/data documentation and project authors for access to the original files; availability of an external download has not been verified.

```bash
source setup_ffnn_env.sh
shasum -a 256 -c ffnn_configs/data_checksums.sha256
```

Both checks should return `OK`. The prepared dataset identifier is `c55d6af49d`.

The original LUT contains 1,920 simulations and 452 spectral channels (approximately 378–2502 nm). Removing 30 clear-sky cases and 343 redundant pure-cloud spectra leaves 1,547 spectra: 35 pure liquid, 42 pure ice and 1,470 mixed-phase cases.

The four targets are `reff_liq`, `reff_ice`, `tau_total = tau_liq + tau_ice`, and `f_ice = tau_ice / tau_total`. Effective radii are masked when the corresponding cloud phase is absent. Total optical thickness is represented logarithmically during training.

## 5. Evaluation and model implementation

Samples are grouped by the pair of liquid and ice optical thicknesses, giving 63 groups. The development pool contains 1,231 samples in 50 groups; the reserved holdout contains 316 samples in 13 groups. Five grouped CV folds are used, with an additional grouped validation partition for early stopping. The split seed is 42. The evaluation seed is 1234, with deterministic offsets for folds and noise realisations.

Noise augmentation uses `T_noisy = (T + sigma*z_abs)*(1 + 0.02*z_gain)`, where the independent standard normal additive draws are channel-specific and the gain draw is shared across channels within a spectrum. Inputs are log-transformed with a floor of 1e-4. Training data determine input and target scaling. Fresh noise is generated during training; evaluation uses five fixed noise realisations per fit.

The FFNN uses a masked, target-wise mean squared error with optional target weighting and L2 regularisation of weights. Hidden-layer dropout is inverted dropout. Adam, gradient clipping and early stopping are implemented explicitly; the best validation weights are restored. The selected model uses equal target weights.

The primary score is the arithmetic mean of four target-specific standardised RMSE values, using training-derived scales and valid target entries (log optical thickness for its standardised RMSE). Joint success requires every applicable target to meet its tolerance: 2 micrometres for liquid radius, 10 micrometres for ice radius, 20% relative error for total optical thickness and 0.1 absolute error for ice fraction.

## 6. Quick verification

```bash
source setup_ffnn_env.sh
python test_ffnn_gradients.py
python test_ffnn_evaluate.py
python ffnn_run.py search --configs 1 --quick
python ffnn_baselines.py knn rf --quick
```

The gradient test should pass all 12 cases. The quick FFNN test uses only three epochs and two folds; the baseline quick test uses one fold. These are smoke tests, not report-quality experiments. They write to `ffnn_results_v2_quick/` and `baseline_results_v2_quick/`, separately from the full results.

## 7. Full experimental reproduction

Run from `project_3/` with the original input files and environment configured. The commands below describe the final grouped investigation, not the superseded random-split exploration. Subsequent stages require completed earlier configurations. Time limits are checked by the runners; if a stage stops before all fits are complete, rerun it to resume. Use `--help` for supported options. Do not proceed to a dependent stage until its required configurations are complete.

```bash
python ffnn_run.py search --configs 30 --minutes 180
python ffnn_extended.py convergence --minutes 180
python ffnn_regularisation.py --minutes 180
python ffnn_spectral.py --minutes 180
python ffnn_weighting.py --reference 734ee0b0be83 --minutes 180
python ffnn_confirm.py --minutes 180
python ffnn_baselines.py --minutes 180
python ffnn_analyse_baselines.py
python ffnn_analyse_confirmation.py
python ffnn_final_holdout.py
```

The generous time limits above are suggested reproduction settings, not the original recorded wall-clock budgets. The full sequence has not been rerun end-to-end after renaming; individual smoke tests and stored-result analyses have passed.

The joint search comprises 30 configurations, followed by six extended convergence configurations. The final regularisation grid contains 16 configurations, spectral selection 24 configurations, and weighting four configurations. Some fits are reused across stages. Confirmation evaluates four fixed finalists across five folds and five seeds. Classical baselines comprise a training-mean predictor, kNN, ridge, PCA+ridge, random forest and gradient boosting. Only complete five-fold baseline configurations enter selection.

`ffnn_analyse_baselines.py` must precede final holdout evaluation because it writes `baseline_results_v2/analysis/candidate_baselines.json`. The final holdout runner checks the selected configuration identifiers. If a reproduced search selects different candidates, the checks may fail; do not silently change the identifiers to bypass these safeguards.

## 8. Reproduce only the frozen holdout experiment

The archived JSON designs permit a shorter route without repeating the full CV search. From a fresh results directory, restore the two selection manifests to their expected locations:

```bash
mkdir -p ffnn_results_v2 baseline_results_v2/analysis
cp -n ffnn_configs/finalist_design.json ffnn_results_v2/
cp -n ffnn_configs/candidate_baselines.json baseline_results_v2/analysis/
python ffnn_final_holdout.py --dry-run
python ffnn_final_holdout.py
```

This route is inferred from the verified manifest dependencies and has not been tested end-to-end in a fresh clone. The archived `frozen_design.json` is provided for comparison with the newly generated design. Do not overwrite existing experimental results. This route reproduces the final selected models, not the model-selection evidence or full runtime totals.

## 9. Selected FFNN

| Setting | Value |
|---|---|
| Configuration ID | `943cf652aad4` |
| Architecture | 132–128–128–128–128–4 |
| Hidden activation | Leaky ReLU |
| Optimiser | Adam |
| Learning rate | 0.0001, constant |
| Dropout | 0.2 |
| L2 coefficient | 0.001 |
| Batch size | 128 |
| Maximum epochs | 3000 |
| Early stopping patience | 200 |
| Gradient clipping | 5 |
| Input standardisation | Channel-wise |
| Target weights | Equal |
| Spectral range | 970–1700 nm |
| Binning | 1 (no binning) |
| Trainable parameters | 67,076 |
| Confirmation/holdout seeds | 42, 43, 44, 45, 46 |
| Evaluation noise draws per fit | 5 |

## 10. Recorded results

These are results of the original grouped experiments, reproduced from stored outputs after migration. They are not promises of bitwise-identical retraining on different hardware.

| Model | Grouped holdout mean standardised RMSE |
|---|---:|
| FFNN | 0.531073 |
| Gradient boosting | 0.647476 |
| kNN | 0.660116 |
| Random forest | 0.670843 |
| PCA+ridge | 0.905567 |
| Training mean | 0.983481 |
| Ridge | 1.025203 |

Selected FFNN CV RMSE: 0.412019; SD across five fold means: 0.043078; fold-mean range: 0.365018–0.469405. Holdout RMSE SD across five training seeds: 0.031961. The recorded mean training times were 16.924 s per selected CV fit and 17.64 s per holdout fit. The complete logged grouped investigation comprises 676 fits (475 FFNN and 201 baseline fits), with approximately 2.353 hours of summed training time. These are implementation- and hardware-dependent measurements, not controlled comparisons with the CNN.

The reduced spectrum uses 132 of 452 channels. Ice effective radius remains the most difficult retrieval target; no evaluated spectrum-based model beats the training-mean predictor on its holdout standardised RMSE.

## 11. Analysis and figures

After completing the corresponding experiments, run:

```bash
python ffnn_analyse.py
python ffnn_analyse_regularisation.py
python ffnn_analyse_spectral.py
python ffnn_analyse_weighting.py
python ffnn_analyse_baselines.py
python ffnn_analyse_confirmation.py
python ffnn_analyse_sensitivity.py
python ffnn_analyse_jacobian.py
python ffnn_analyse_final_physics.py
python ffnn_analyse_final_uncertainty.py
python ffnn_runtimes.py
python ffnn_runtime_short.py
```

The physical sensitivity analysis uses adjacent parameter pairs in the mixed-phase development pool, excluding the holdout. With gain standard deviation `g = 0.02`, the noise covariance is `(1+g^2)*diag(sigma^2) + g^2*T*T^T`. Pairwise distances are calculated using the mean covariance of the two spectra and normalised by parameter step relative to the grid range.

The Jacobian analysis uses finite differences, parameter-range scaling, noise whitening and singular value decomposition. Of 1,170 mixed development samples, 1,080 have complete Jacobians. The median condition numbers are approximately 291 for the full spectrum and 296 for 970–1700 nm. Ice radius dominates the weakest direction on average. These are local, scaling-dependent identifiability diagnostics, not universal error bounds.

The final uncertainty analysis resamples the 13 holdout optical-thickness groups in 5,000 paired bootstrap replicates. The FFNN bootstrap SD is 0.070025 and the percentile interval is [0.410923, 0.666081]. The interval is conditional on the fitted models and sampled groups, not a calibrated uncertainty interval for individual atmospheric retrievals. Group 62 accounts for 40.45% of FFNN ice-radius squared error; it remains included in the official score.

## 12. Outputs and archived designs

- `ffnn_results_v2/`: CV job records and FFNN analysis outputs.
- `baseline_results_v2/`: baseline job records, analysis and selection manifest.
- `final_results_v2/`: frozen holdout design, job records, predictions and holdout analyses.
- `runtime_summary/`: extracted runtime tables.
- `ffnn_configs/`: tracked snapshots of regularisation, spectral, weighting, finalist, baseline and holdout designs, plus data checksums.

Generated results, predictions, figures, local data and quick-test outputs are excluded from Git. The tracked configuration snapshots do not replace the runtime manifests automatically. Historical scripts in `legacy/ffnn/` retain original imports and are not guaranteed to execute independently.

## 13. Limitations and verification status

The final FFNN evaluation uses grouped optical-thickness partitions rather than the earlier sample-level exploration. Earlier exploration used the same LUT, so the final holdout is reserved within the final protocol but cannot be described as entirely untouched throughout development. Direct comparisons with CNN scores require attention to differences in partitioning and implementation. The LUT is small, simulated and physically restricted; the FFNN has not been validated on real atmospheric measurements. Effective-radius outputs are not constrained to physical ranges. Bootstrap intervals reflect a small set of groups and do not establish population-level guarantees.

After migration, the prepared dataset identifier, numerical gradient tests, evaluation tests, stored confirmation and holdout results, physical sensitivity and Jacobian analyses, bootstrap analysis and runtime summaries were checked successfully. Fresh short FFNN, kNN and random forest training also succeeded. A clean-environment installation and complete retraining of all 676 fits have not been verified. Input data access outside the project team remains to be documented.

## 14. AI use and attribution

Substantial assistance (level 4) from ChatGPT (OpenAI, November–December 2026) was used to adapt the Project 2 FFNN, develop the evaluation and experimental code, derive and implement physical/statistical analyses, debug, organise files and draft this README. Esme Hookham directed development, ran experiments, examined outputs and selected subsequent experiments. The original shared data and baseline helper modules were developed by Lukas Monrad-Krohn with AI assistance and are retained with attribution. Individual script headers and Appendix A.3 of the report provide further details. This README is AI-assisted documentation and should be read alongside the report.
