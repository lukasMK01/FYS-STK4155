# ===========================================================================
#    _   ___
#   /_\ |_ _|   99 % AI ASSISTED (substantial)
#  / _ \ | |    Level 4 of 4
# /_/ \_\___|   Most text written by AI, directed and checked by the author.
# ---------------------------------------------------------------------------
# Tool    : Claude (Anthropic), chat sessions, Nov-Dec 2026
# Scale   : 0 none | 1 debugging | 2 snippet | 3 skeleton | 4 substantial
# AI did  : everything
# Author  : tiny changes
# Details : appendix A.3 of the report (table of AI use)
# ===========================================================================


# Project 3: a 1D-CNN retrieval of cloud properties from below-cloud transmittance spectra

FYS-STK4155, University of Oslo. Author: Lukas Monrad-Krohn.

This directory trains and evaluates a one-dimensional convolutional neural network (CNN) that retrieves four cloud
properties from zenith-viewing, below-cloud **transmittance spectra** (380-2500 nm):

| target | meaning |
|---|---|
| `reff_liq` | effective radius of the liquid droplets (micrometre), only defined where there is liquid |
| `reff_ice` | effective radius of the ice crystals (micrometre), only defined where there is ice |
| `tau_total` | total cloud optical thickness (regressed as ln tau) |
| `f_ice` | ice fraction of the optical thickness, tau_ice / (tau_liq + tau_ice) |

The network is trained on simulated spectra (libRadtran look-up tables, LUTs) with measured instrument noise added
on the fly, compared with classical machine-learning baselines (kNN, PCA + ridge, PCA + random forest, PCA +
gradient boosting, and a random forest on the full spectrum), and then applied to spectra measured by the AisaFENIX
hyperspectral imager (VNIR + SWIR) and compared with cloud radar, Cloudnet and ceilometer (CL61) data.

The project answers four questions:

1. Which CNN architecture works best? (5-fold cross-validation in three steps A, B, C, with the 1-standard-error rule.)
2. How much better is the CNN than classical methods on the same data, folds and noise?
3. How does the wavelength range and the spectral binning (that is, the choice of instrument) influence the retrieval?
4. Does the network work on real AisaFENIX measurements, and where does it extrapolate?

---

## Contents

1. [Pipeline at a glance](#1-pipeline-at-a-glance)
2. [Files in this directory](#2-files-in-this-directory)
3. [Data](#3-data)
4. [Installation](#4-installation)
5. [Settings to edit before the first run](#5-settings-to-edit-before-the-first-run)
6. [Running the code](#6-running-the-code)
7. [Outputs](#7-outputs)
8. [Method in detail](#8-method-in-detail)
9. [Results of the logged run](#9-results-of-the-logged-run)
10. [Reproducibility checklist](#10-reproducibility-checklist)
11. [Known limitations and open issues](#11-known-limitations-and-open-issues)
12. [Troubleshooting](#12-troubleshooting)
13. [AI use](#13-ai-use)

---

## 1. Pipeline at a glance

```
LUT (libRadtran, .nc) --cnn_make_cache.py--> cache (.npz, transmittance T)        [case260213 only; the miniLUT cache is provided]
                                                    |
                                                    v
                        cnn_run.py A -> cnn_analyse.py A      conv blocks x filters x kernel     -> best_A.json
                        cnn_run.py B -> cnn_analyse.py B      dense layers x units x lr          -> best_B.json
                        cnn_run.py C -> cnn_analyse.py C      dropout x L2                       -> best_C.json
                        cnn_run.py spectral -> cnn_analyse.py spectral   wavelength range and binning
                        cnn_baselines.py, cnn_rf.py -> cnn_analyse.py compare    CNN against classical methods
                                                    |
                                                    v
                        cnn_scatter.py <data>     final CNN (best_A/B/C) on the classic split + scatter plot
                                                    |
                                                    v
                        cnn_retrieve.py           CNN applied to AisaFENIX radiance -> retrieval (.nc)
                        cnn_timeseries.py         retrieval + radar + Cloudnet + CL61 on one time axis
                        cnn_compare_fenix.py      are the measured spectra inside the range of the LUT?
```

Every model that is trained is one small json file (a "job") in the results folder, so a long run can be stopped,
restarted and split over several processes; finished jobs are skipped.

---

## 2. Files in this directory

### Code (the pipeline)

| file | what it does | needs |
|---|---|---|
| `cnn_data.py` | Shared by all scripts. Settings and paths, reading the LUT cache, removing clear-sky runs and duplicate pure clouds, stratified splits (hold-out test set, 5-fold CV, classic split), the noise model, spectral views (wavelength range and binning), target scaling, scores, job files. | numpy, pandas, scikit-learn |
| `cnn_cnn.py` | The 1D-CNN: build, train (new noise realisation for every batch), predict, save and load. | TensorFlow (imported only when a model is trained) |
| `cnn_run.py` | Cross-validation of the CNN configurations, stage by stage (`A`, `B`, `C`, `spectral`). Options `--quick`, `--list`, `--part i/n`. | TensorFlow |
| `cnn_analyse.py` | Tables, the 1-SE choice, heat maps; writes `best_<stage>.json`; `compare` puts the CNN next to the baselines. | matplotlib |
| `cnn_baselines.py` | kNN, PCA + ridge, PCA + random forest, PCA + gradient boosting, on the same splits and noise. | scikit-learn |
| `cnn_rf.py` | Random forest on the full spectrum (no PCA): grid search with CV and classic split, final model, feature importance against wavelength, scatter plot. | scikit-learn, joblib |
| `cnn_scatter.py` | Trains the final CNN (architecture from `best_A/B/C.json`) on the classic split of one LUT, saves it, plots predicted against true values coloured by the true ice fraction. | TensorFlow |
| `cnn_make_cache.py` | Builds the `.npz` cache of the case LUT (`combined_case260213*.nc`): zenith pixel, radiance to transmittance. | xarray, netCDF4 |
| `cnn_retrieve.py` | Applies the case CNN to AisaFENIX radiance and writes the retrieval as netCDF. | TensorFlow, xarray, netCDF4 |
| `cnn_retrieve_miniLUT.py` | The same with the miniLUT CNN and `data/fenix_subset2.nc` (a test without reference data); also makes its time-series figure. | TensorFlow, xarray, netCDF4 |
| `cnn_timeseries.py` | Retrieved values together with radar reflectivity and Doppler velocity, Cloudnet target classification, ice and liquid effective radius, Cloudnet optical depth and the CL61 attenuated backscatter. | xarray, netCDF4 |
| `cnn_compare_fenix.py` | Quick check of the simulated against the measured spectra: same ranges? Prints a window table, the share of measured values outside the LUT range and the distance to the closest LUT spectrum; makes two figures. | xarray, netCDF4 |
| `cnn_runtimes.py` | Terminal summary of the training diagnostics (time, epochs, best epoch, validation loss, parameters) per stage and the time of the final CNN. | pandas |

### Environment and logs

| file | what it is |
|---|---|
| `cnn_env.yml` | The conda environment to use (Python 3.11, CPU-only TensorFlow, numpy < 2, xarray, netCDF4, cmcrameri). |
| `environment_cnn-311.yaml` | Full `conda env export` of the earlier environment `cnn-311` (also contains GDAL and `spectral` for the FENIX post-processing). Kept for reference only. |

### Data (`data/`)

| file | what it is |
|---|---|
| `combined_miniLUT.nc` (292 MB) | The miniLUT: 1920 libRadtran runs, 452 channels, solar zenith angle 60 deg. |
| `miniLUT_zenith_transmittance.npz` | The cache of the miniLUT that all scripts read (see [section 3](#3-data)). |
| `NewGuey2003_convolved.nc` | Solar irradiance on the 452 channels, used by `cnn_retrieve_miniLUT.py`. |
| `dark_noise/*.csv`, `*.png` | Measured AisaFENIX dark noise per channel, in radiance and in transmittance, from the noise analysis. `dark_noise_versions_transmittance_452bands.csv` (column `detrended`) is what the miniLUT scripts use. |
| `fenix_subset.nc`, `fenix_subset2.nc`, `fenix_subset3.nc` | Measured AisaFENIX radiance. Only `fenix_subset2.nc` is read by a script (`cnn_retrieve_miniLUT.py`). |
| `fenix_functions.py` | Own functions for the FENIX post-processing (dark-current correction, reading libRadtran output, solar angles, spectral convolution). Not imported by the `cnn_*` scripts; needs `spectral` and GDAL. |

### Figures (`figures/`)

| file | content |
|---|---|
| `cnn_stageA_heatmaps.png`, `cnn_stageB_heatmaps.png`, `cnn_stageC_heatmap.png` | CV score of every configuration of the three stages (red frame = lowest, dashed black = 1-SE choice, bold = within 1 SE). |
| `cnn_spectral_range_<target>.png`, `cnn_spectral_bin_<target>.png` | Score against wavelength range and against binning, per target and for `all_targets`; CV and classic split. |
| `cnn_compare_models.png` | CNN against the baselines: a) 5-fold CV, b) test set. |
| `cnn_scatter_miniLUT.png`, `cnn_scatter_case260213.png` | Predicted against true values of the held-out test clouds, coloured by the true ice fraction. |
| `cnn_rf_selection.png`, `cnn_rf_scatter.png`, `cnn_rf_importance.png` | Random-forest hyper-parameter selection, scatter plot and channel importance. |
| `cnn_timeseries_20260213_1400-1430.png` | Retrieved values (CNN and Cloudnet optical thickness and ice fraction, effective radii) above radar reflectivity, Doppler velocity, Cloudnet classification, ice and liquid effective radius and the CL61 backscatter, 14:00-14:30 UTC. |
| `cnn_fenix_subset2_miniLUT_timeseries.png` | Retrieval of the miniLUT CNN on `fenix_subset2`. |
| `cnn_fenix_vs_lut_transmittance_fixedtime.png` | Transmittance of the LUT and the FENIX spectra (solar zenith angle fixed). |

`figures/figures/` is an accidental second copy of the same files and can be deleted. All figures are 12 inches wide,
saved as png (500 dpi), with the font sizes defined at the top of each script.

### Other

| file | what it is |
|---|---|
| `legacy/cnn_CNNframework.py`, `legacy/cnn_runCNNexperiments.py` | The earlier miniLUT CNN framework and experiment runner that this pipeline started from. Not used any more; kept for reference. |
| `__pycache__/` | Python bytecode, not part of the project (do not commit). |
| `FYS_STK_project3_Spectra.pdf` | project report | 

---

## 3. Data

### The simulations

Both LUTs are libRadtran simulations of the radiance seen by a zenith-looking instrument below a cloud, for a
grid of liquid and ice clouds. One run is one combination of the four cloud parameters.

| | miniLUT | case260213 |
|---|---|---|
| file | `combined_miniLUT.nc` | `combined_case260213_vnir8b_solid-column_1520.nc` (not in this directory) |
| runs | 1920 (= 8 x 8 x 5 x 6) | 3402 (= 9 x 9 x 7 x 6) |
| channels | 452 (378-2502 nm) | 364 (380-2502 nm) |
| solar zenith angle | 60 deg (cos = 0.5) | 69.6465 deg (cos = 0.3478), one SZA only |
| liquid optical thickness | 0, 1, 2, 5, 10, 20, 40, 80 | 0, 1, 2, 3, 4, 5, 10, 20, 40 |
| ice optical thickness | 0, 0.1, 0.2, 0.5, 1, 2, 5, 10 | 0, 0.1, 0.2, 0.5, 1, 2, 3, 5, 10 |
| liquid effective radius (um) | 1, 5, 10, 15, 20 | 1, 5, 8, 10, 12, 15, 20 |
| ice effective radius (um) | 10, 20, 30, 40, 50, 60 | 10, 20, 30, 40, 50, 60 |
| noise table | `dark_noise_versions_transmittance_452bands.csv` | `dark_noise_versions_transmittance_364bands.csv` (not in this directory) |
| clouds after cleaning | 1547 (35 pure liquid, 42 pure ice, 1470 mixed) | 2792 (56 pure liquid, 48 pure ice, 2688 mixed) |

**Add here:** the libRadtran version and input settings (atmosphere, surface albedo, cloud geometry, ice habit,
viewing geometry). They are not part of this directory but are needed to reproduce the LUTs.

Cleaning (`cnn_data.prepare`): the clear-sky runs (tau = 0) are dropped, and a pure liquid (ice) cloud, which appears
once for every `reff` of the absent phase with an identical spectrum, is kept only once. That is why 1920 runs
become 1547 clouds (30 clear-sky runs and 343 duplicates dropped; case LUT: 42 and 568).

### Transmittance

The scripts never use radiance directly but the transmittance

    T = pi * L / (F0 * cos(SZA))

with the radiance L (mW m-2 nm-1 sr-1), the solar irradiance F0 (mW m-2 nm-1) of the same channels and the
solar zenith angle SZA. The same function (`cnn_data.radiance_to_transmittance`) is used for the LUT and for the
measured radiance, so both are normalised in the same way. With pi treated as a plain number the quantity carries
the unit sr-1, which is how it is labelled in `cnn_fenix_vs_lut_transmittance*.png`.

### The caches (`.npz`)

`cnn_data.prepare()` reads a cache with the keys `wavelength`, `transmittance` (runs x channels), `tau_liq`,
`reff_liq`, `tau_ice`, `reff_ice`, `cos_sza`, `view_azimuth`, `view_cos_zenith` (the cache of the case LUT has the
solar irradiance `solar_irradiance` as well). The zenith pixel is the first azimuth with the viewing cosine closest
to -1. `data/miniLUT_zenith_transmittance.npz` is the miniLUT cache; `cnn_make_cache.py` builds the case cache.

### What is **not** in this directory

The miniLUT part of the project can be run completely from the files here (after editing the paths). The
case260213 part needs, in addition:

| missing file | used by |
|---|---|
| the case LUT `combined_case260213_vnir8b_solid-column_1520.nc` | `cnn_make_cache.py` |
| `data/NewGuey2003_convolved_8binned.nc` (solar irradiance, 364 channels) | `cnn_make_cache.py` |
| `dark_noise_versions_transmittance_364bands.csv` | `cnn_data.py` (dataset `case260213`) |
| `fenix_subset_20260213_1400-1430_small.nc` (360 spectra, 364 channels) | `cnn_retrieve.py`, `cnn_compare_fenix.py` |
| Cloudnet files `categorize/classification/der/ier/cod_cloudnet_20260213.nc` in `data/cloudnet/` | `cnn_timeseries.py` |
| CL61 files `data/cl61/*20260213*.nc` | `cnn_timeseries.py` |
| the results folder (`jobs/`, `best_*.json`, `final/`) | everything after the CV stages |

The solar irradiance file is the NewGuey2003 spectrum of libRadtran convolved to the AisaFENIX channels.

---

## 4. Installation

```bash
conda env create -f cnn_env.yml
conda activate cnn
```

The environment has Python 3.11, numpy < 2, pandas, scikit-learn, matplotlib, xarray, netCDF4, cmcrameri and the
CPU-only `tensorflow-cpu` (>= 2.16, < 2.19; Keras 3). There is no GPU code. `cmcrameri` is optional: without it the
figures fall back to matplotlib colour maps. TensorFlow is only imported when a network is trained or loaded, and
xarray/netCDF4 are only needed for the scripts that read or write netCDF files, so the data preparation, the baselines and
the analysis also work without them.

Notes

* `environment_cnn-311.yaml` is a full export of an earlier environment (TensorFlow 2.21, numpy 2) and is not what
  `cnn_env.yml` installs. To record exactly what you ran, export your own environment next to the results:
  `conda env export --no-builds > cnn_env_locked.yml` and `pip freeze > cnn_pip_freeze.txt`.
* `data/fenix_functions.py` needs `spectral` and GDAL (`osgeo`); install them only if you want to run it.
* Thread limits: the scripts set `OMP_NUM_THREADS` and friends from the environment variable `CNN_N_THREADS`
  (default 8). Lower it if the server refuses to start threads (see [troubleshooting](#12-troubleshooting)).

---

## 5. Settings to edit before the first run

The paths in the files are those of the author's server. Edit them (or set the environment variables) once.

| where | setting | what it is |
|---|---|---|
| `cnn_data.py` | `SIMS` | base folder of the simulations and results (`/scratch/lukasmk/data/sims`) |
| | `CACHE_PATH`, env `cnn_CACHE` | cache of the miniLUT; the copy in this directory is `./data/miniLUT_zenith_transmittance.npz` |
| | `NOISE_CSV`, env `cnn_NOISE`; `NOISE_DIR` | noise table of the miniLUT and the folder with the noise tables (also for the 364-channel table) |
| | `RESULTS_DIR`, env `cnn_RESULTS` | where jobs, `best_*.json` and the final networks go (default `SIMS/cnn_cnn`) |
| | `DATASETS['case260213']` | cache and noise table of the case LUT |
| `cnn_make_cache.py` | `LUT_PATH`, `SOLAR_PATH`, `SZA_DEG` | case LUT, its solar irradiance, its solar zenith angle (69.6465 deg) |
| `cnn_retrieve.py` | `FENIX_PATH`, `OUT_PATH`, `MODEL_PATH` | measured file, retrieval output, network (written by `cnn_scatter.py`) |
| | `RAD_FACTOR` | factor that brings the FENIX radiance to the LUT units (1.0 = already the same) |
| | `SZA_FROM_TIME` | `True`: solar zenith angle of every time stamp (currently `True`); `False`: the SZA of the LUT |
| | `LAT`, `LON` | site, used for the solar zenith angle (Eriswil) |
| `cnn_retrieve_miniLUT.py` | `FENIX_PATH`, `SOLAR_PATH`, `OUT_PATH` | `./data/fenix_subset2.nc`, `./data/NewGuey2003_convolved.nc` |
| `cnn_timeseries.py` | `RETRIEVAL_PATH`, `CLOUDNET_DIR`, `CL61_FILES`, `DAY`, `T_START`, `T_END`, `RP_HEIGHT` | retrieval, Cloudnet and CL61 files, the time window, height of the CL61 above sea level |
| `cnn_run.py` | `STAGES`, `LOWER`, `UPPER`, `RANGE_SETS`, `BINS` | the options of every stage and the spectral grid |

The figures are written to `./figures/` relative to the folder you start the script from.

---

## 6. Running the code

All commands are run from this directory with the environment activated.

### Step 0: a quick test of the whole chain

`--quick` trains for 3 epochs on a few configurations and 2 folds and writes to its own folder (`<RESULTS_DIR>_quick`),
so it never mixes with the real results:

```bash
python cnn_run.py A --quick && python cnn_analyse.py A --quick
python cnn_run.py B --quick && python cnn_analyse.py B --quick
python cnn_run.py C --quick && python cnn_analyse.py C --quick
python cnn_run.py spectral --quick && python cnn_analyse.py spectral --quick
python cnn_baselines.py --quick && python cnn_rf.py --quick && python cnn_analyse.py compare --quick
python cnn_scatter.py miniLUT --quick
python cnn_runtimes.py --quick
```

### Step 1: the cross-validation (the long part)

```bash
python cnn_run.py A        # 27 configurations x 5 folds = 135 jobs
python cnn_analyse.py A    # table, heat maps, best_A.json
python cnn_run.py B        # 27 x 5 = 135 jobs, uses best_A.json
python cnn_analyse.py B
python cnn_run.py C        # 9 x 5 = 45 jobs, uses best_A and best_B
python cnn_analyse.py C
python cnn_run.py spectral # 35 configurations: 175 CV + 105 classic-split jobs (current grid), uses best_A/B/C
python cnn_analyse.py spectral
```

* `python cnn_analyse.py <stage>` writes `best_<stage>.json` with the **1-SE choice**. **Open the file and edit it if you
  want to choose a different cell yourself**; the next stage reads it.
* `--list` shows how many jobs of a stage exist and are finished without training anything.
* The runs can be interrupted (Ctrl-C, a killed job) and started again: finished jobs are skipped.
* To use all cores with several processes: `CNN_N_THREADS=2 python cnn_run.py A --part 1/4 &` ... `--part 4/4 &`
  (every 4th job per process), then `wait`.
* A long run on a server: `nohup sh chain.sh > cnn_chain.log 2>&1 &`.
* If you change the spectral grid (`LOWER`, `UPPER`, ...), old spectral jobs stay in the folder; `cnn_analyse.py spectral`
  only shows the jobs of the current grid.

### Step 2: the baselines and the comparison

```bash
python cnn_baselines.py                 # kNN, PCA+ridge, PCA+RF, PCA+GBM (or name some: python cnn_baselines.py knn rf)
python cnn_rf.py                        # random forest on the full spectrum, 3 figures (--replot redraws them only)
python cnn_analyse.py compare           # CNN next to the baselines, cnn_compare_models.png
```

### Step 3: the final CNN and the retrieval

```bash
python cnn_scatter.py miniLUT           # final CNN on the miniLUT, scatter plot (--replot: redraw only)
python cnn_make_cache.py                # case LUT -> cache (needs the case LUT and solar file)
python cnn_scatter.py case260213        # the same architecture trained on the case LUT
python cnn_retrieve.py                  # retrieval from AisaFENIX radiance
python cnn_timeseries.py                # time series with radar, Cloudnet, CL61
python cnn_compare_fenix.py             # simulated against measured spectra
python cnn_retrieve_miniLUT.py          # miniLUT CNN on fenix_subset2 (a test)
python cnn_runtimes.py                  # training times and diagnostics in the terminal
```

### The whole chain in one go

```bash
set -e
export CNN_N_THREADS=8
for s in A B C spectral; do python cnn_run.py $s; python cnn_analyse.py $s; done
python cnn_baselines.py
python cnn_rf.py
python cnn_analyse.py compare
python cnn_scatter.py miniLUT
python cnn_make_cache.py
python cnn_scatter.py case260213
python cnn_retrieve.py
python cnn_timeseries.py
python cnn_compare_fenix.py
python cnn_runtimes.py
```

In this chain the 1-SE choices are accepted automatically. Run the stages one by one if you want to inspect
and edit `best_<stage>.json` in between.

### Which scripts must be re-run after a change

| you changed | re-run |
|---|---|
| anything in the data preparation, the noise, the splits or the LUT cache | everything (job files carry a data id; `cnn_analyse.py` warns when jobs from different datasets are mixed) |
| the options of a stage or `best_*.json` | the later stages, `cnn_scatter.py`, `cnn_retrieve.py` |
| only a figure setting | the analysis script of that figure (`cnn_scatter.py` and `cnn_rf.py` have `--replot`) |
| `RAD_FACTOR`, `SZA_FROM_TIME` or the FENIX file | `cnn_retrieve.py`, then `cnn_timeseries.py` |

---

## 7. Outputs

```
<RESULTS_DIR>/
    jobs/<name>__cv0..cv4.json, <name>__classic0..2.json     one file per trained model (settings, scores, timing)
    best_A.json, best_B.json, best_C.json                    the architecture chosen in each stage
    final/<data>.keras, <data>.json                          trained network and its target scaling and wavelengths
    final/<data>_test_predictions.csv, <data>_test_scores.json
    final/rf_miniLUT.joblib, rf_miniLUT_importance.csv, ... random forest
<SIMS>/fenix_retrievals/*.nc                                 retrievals: reff_liq, reff_ice, tau_total, f_ice,
                                                             lut_misfit, valid (one value per time step)
./figures/cnn_*.png                                        all figures
```

A job file stores its full configuration, a hash of the data set, the scores on the held-out spectra and
`n_params`, `epochs_trained`, `best_epoch`, `best_val_loss`, `train_time_s`.

---

## 8. Method in detail

### Data preparation and splits

* Targets: `reff_liq` (masked where there is no liquid), `reff_ice` (masked where there is no ice), `ln(tau_total)`,
  `f_ice`. Targets are standardised with the mean and standard deviation of the training clouds; the loss only counts the
  defined entries (masked mean squared error).
* Splits are **stratified by cloud type** (pure liquid, pure ice, mixed), so every part contains all three.
  A hold-out test set (20 %, 310 clouds for the miniLUT) is untouched until the final evaluation. The rest (the pool) is
  used for a 5-fold CV; from the training part of every fold 15 % are held back for early stopping. The "classic"
  split trains on the pool (with its own 15 % validation set) and tests on the test set.
* All splits are fixed (`SPLIT_SEED = 42`), so every CNN configuration, baseline and spectral view sees the same clouds.

### Noise

The noise is the same for every model: the measured dark noise sigma_T(wavelength) of the AisaFENIX (column `detrended`,
interpolated to the channels) plus a 2 % gain term, `T_noisy = (T + sigma * z1) * (1 + 0.02 * z2)` with standard-normal
`z1` (per channel) and `z2` (per spectrum). The CNN gets **new noise for every batch**; the validation spectra and the
held-out spectra get one fixed noise realisation (the same for every model). When channels are binned, the noise is
interpolated to the wavelength of the binned channel and not reduced by the averaging.

### Network input

`ln(max(T, 1e-4))`: transmittance is floored at 1e-4 (noisy values can be zero or negative) and log-transformed. The
first layer of the network is a Keras `Normalization(axis=None)`: **one global mean and standard deviation** of ln T,
fitted on the clean training spectra and stored inside the network, so the spectral shape is kept and measured spectra
are normalised exactly like the training spectra. It is not fitted on the FENIX data.

### CNN

`n_blocks` x [Conv1D (padding "same", ReLU) + MaxPooling1D(2)] with the number of filters doubling in every block, Flatten
(not global pooling: where a feature sits in the spectrum matters), Dropout, `n_dense` dense layers of `units` (ReLU),
and a linear output layer with four values. L2 regularisation acts on the weights of the convolution and hidden dense layers (not the output layer). Training:
Adam, batch 32, at most 500 epochs, early stopping on the validation loss (patience 40, best weights restored),
`ReduceLROnPlateau` (factor 0.5, patience a third of the early-stopping patience). Pooling is skipped once the spectrum is
one value long (very coarse binning).

Default configuration `BASE` in `cnn_run.py`: 3 blocks, 16 filters, kernel 9, 1 dense layer with 64 units,
dropout 0.2, L2 1e-5, learning rate 1e-3.

### Selecting the architecture (stages A, B, C)

| stage | options (full grid) | 
|---|---|
| A | conv blocks {2, 3, 4} x filters in the first block {8, 16, 32} x kernel size {5, 9, 15} |
| B | dense layers {1, 2, 3} x units {32, 64, 128} x learning rate {3e-4, 1e-3, 3e-3} |
| C | dropout {0, 0.2, 0.4} x L2 {0, 1e-5, 1e-4} |

Each stage keeps the winners of the earlier stages. The score is the **mean standardised RMSE** of the four targets
(RMSE in units of the standard deviation of the target, ln tau for the optical thickness; 0 = perfect, 1 = no better than
the mean), averaged over the 5 CV folds. **1-SE rule:** a configuration is "within 1 SE" of the best if its mean
difference to the best, computed fold by fold, is smaller than the standard error of that difference; of those, the one
with the fewest parameters is chosen. The success rate within tolerances (reff_liq 2 um, reff_ice 10 um, tau 20 %,
f_ice 0.1) is reported as well but not used for the selection.

### Spectral stage

With the chosen architecture, the CNN is trained on (a) lower x upper wavelength limits at native resolution and
(b) binning factors {1, 2, 4, 8, 16} for four ranges (full, 380-1700 nm, VNIR 380-970 nm, SWIR 970-2500 nm). The limits
are `LOWER = [0, 762, 970, 1380, 1700]` and `UPPER = [970, 1380, 1700, 1870, 10000]` nm (absorption-band
boundaries; ranges narrower than 150 nm are skipped). Bins never cross 970 nm, where the instrument changes from the
VNIR to the SWIR detector. Every configuration is scored with the 5-fold CV and with the classic split (3 seeds).

### Baselines

All use the same data, folds, noise and score as the CNN. The models of `cnn_baselines.py` use the same kind of global normalisation of ln T
(the forest of `cnn_rf.py` needs none). The learning models are trained on 5 noisy copies of the training spectra.

| name | model |
|---|---|
| `knn` | nearest neighbours (k = 1, 5, 15) in the clean LUT: a look-up without learning |
| `pca_ridge` | PCA (10, 20, 40 components) + ridge regression |
| `rf` | PCA (20) + random forest (200 trees, minimum leaf 1 or 5) |
| `gbm` | PCA (20) + gradient boosting (depth 3 or 6) |
| `rf_full` (`cnn_rf.py`) | random forest on all channels, no PCA; grid of `max_features` x minimum leaf; its own selection figure |

### Retrieval from AisaFENIX spectra

1. Radiance x `RAD_FACTOR` is converted to T with the same function and solar irradiance as the LUT. With
   `SZA_FROM_TIME = True` the solar zenith angle of every time stamp is used, otherwise the SZA of the LUT.
2. Spectra with fewer than 90 % finite channels are skipped; missing channels are filled from the closest LUT spectrum
   (the network needs a value in every channel).
3. The CNN predicts the four parameters; **no noise is added** (the measurement has its own).
4. `lut_misfit` is the rms difference of ln T (in %) between a measured spectrum and the closest LUT spectrum. A value
   far above the typical distance between LUT spectra (`lut_spacing`) means the spectrum is outside the LUT and the
   CNN extrapolates.

---

## 9. Results of the logged run

Source: `cnn_chain.log`; the architecture is the one chosen by the three stages.

| | miniLUT | case260213 |
|---|---|---|
| architecture | 4 conv blocks, 16 filters, kernel 15, 1 dense layer of 128, dropout 0, L2 1e-4, lr 1e-3 | the same |
| parameters | 621 159 | 522 855 |
| epochs (best) | 264 (224) | 375 (335) |
| training time | 227 s | 495 s |
| test clouds | 310 | 559 |
| mean standardised RMSE (test) | 0.274 | 0.228 |
| joint success within the tolerances | 58 % | 73 % |

Comparison with the baselines on the miniLUT (`figures/cnn_compare_models.png`, values read from the bars): CNN about 0.28,
random forest and gradient boosting about 0.49, kNN about 0.56, PCA + ridge about 0.71 (CV and test set agree).

Retrieval of the 360 FENIX spectra of 2026-02-13 14:00-14:30 UTC (log written with the solar zenith angle fixed to the LUT value):

* measured T at 872 nm: 0.284-0.551 (5-95 %), cloudy LUT: 0.062-0.351, so the measured values lie partly above the LUT range;
* `lut_misfit` median 32.6 % against a typical distance of 2.0 % between LUT spectra;
* retrieved medians: `reff_liq` 29.7 um, `tau_total` 3.25, but `reff_ice` -34 um (not physical) and `f_ice` = 1.000.

This means the CNN extrapolates on these measurements. See the next section.

---

## 10. Reproducibility checklist

* **Seeds.** Splits `SPLIT_SEED = 42`; noise on the held-out spectra `EVAL_SEED = 1234` (+ fold number); training seed
  `seed = 42` in the configuration (classic split: + model number); validation noise seed + 1. `train_cnn` calls
  `keras.utils.set_random_seed`.
* **Data identity.** `prepare()` hashes the cleaned spectra and targets; the id is stored in every job file and in the
  saved network, and `cnn_analyse.py` warns if the jobs come from different data sets. A job name contains a hash of
  the complete configuration, so a changed setting never reuses an old result.
* **Resumable.** A job file is written atomically (complete or absent). Re-running a command continues where it stopped.
* **Software.** `cnn_env.yml` gives ranges, not exact versions. Export your own lock files (section 4) and keep
  them with the results. TensorFlow on a multi-threaded CPU is not guaranteed to be bit-identical between machines or
  versions, so expect small differences in single jobs; the selection should not depend on them but this has not been tested
  here.
* **Inputs.** Keep the LUT, the solar irradiance file, the noise table and the libRadtran input files (see section 3) with
  the results. The cache is built from them and must be rebuilt (`cnn_make_cache.py`) if one changes.
* **Order.** Run the stages in the order A, B, C, spectral; `cnn_run.py` stops with a message if `best_A.json` or
  `best_B.json` is missing.
* **What is not included here:** the results folder (jobs, `best_*.json`, trained networks), the case LUT and the Cloudnet,
  CL61 and case FENIX data. A fresh checkout therefore reproduces the miniLUT chain, not the figures of the case study.
* **Large files.** `combined_miniLUT.nc` (292 MB) is above GitHub's file limit of 100 MiB and `fenix_subset.nc` (101 MB) is
  close to it. Keep these out of the repository (see the `.gitignore` below) or use Git LFS, and state where the data can be found.

Suggested `.gitignore`:

```
__pycache__/
*.pyc
data/combined_miniLUT.nc
data/fenix_subset.nc
figures/figures/
```

---

## 11. Known limitations and open issues

* **The FENIX spectra are partly outside the LUT.** See section 9: higher T than the LUT in the VNIR, and clearly higher in the SWIR windows
  (`figures/cnn_fenix_vs_lut_transmittance_fixedtime.png`: for example about 0.38 against 0.14 at 1700 nm for the medians). In
  `figures/cnn_timeseries_20260213_1400-1430.png` the retrieved ice fraction is about 1 and the retrieved ice effective radius is
  negative, while the Cloudnet ice fraction of the optical depth is below about 0.4. The retrieved values on the real data should not
  be interpreted until this is understood. Things to check: the settings of the LUT (surface albedo, cloud geometry, ice habit), the
  radiometric calibration and units of the FENIX radiance (`RAD_FACTOR`), the solar zenith angle, and whether the FENIX pixel really
  looks at zenith like the LUT pixel. `cnn_compare_fenix.py` prints the numbers for this.
* **The log is older than the current code.** It used a fixed solar zenith angle; the code now has `SZA_FROM_TIME = True`, which
  changes T by about -8 % to +7 % over the 30 minutes compared with the fixed value. The log also shows the time-series script
  looking for Cloudnet files with other names ("not found"); the figure in `figures/` was made later and has all panels. Re-run
  `cnn_retrieve.py` and `cnn_timeseries.py` to refresh the retrieval with the current settings.
* **One solar zenith angle and one viewing direction** per LUT (the zenith pixel). The miniLUT is for 60 deg; applying it to
  measurements at other angles (`cnn_retrieve_miniLUT.py`) only makes sense if the transmittance normalisation removes the
  angle dependence, which is approximately but not exactly true. At the site set in `cnn_retrieve.py` (Eriswil) the solar zenith angle in mid-February is never
  below about 59.7 deg.
* **The noise table does not match the measurements perfectly** (known, accepted for this project).
* **Pure clouds are rare in the LUT** (35 liquid and 42 ice clouds out of 1547), so the scores of the single targets
  for pure clouds are based on few examples.
* **The grids are searched stepwise** (A, then B, then C), not as one full grid, so interactions between the stages are not explored.
* **`data/fenix_subset.nc` and `data/fenix_subset3.nc` are not used** by any script.

---

## 12. Troubleshooting

| message or problem | what to do |
|---|---|
| `pthread_create() failed` or thread errors on a shared server | lower `CNN_N_THREADS` (for example 4 or 2); with `--part`, give every process only a few threads |
| `best_A.json is missing: run ...` | run `cnn_run.py A` and `cnn_analyse.py A` first (B and spectral need `best_A.json`; spectral also needs `best_B.json`) |
| `no finished jobs in ...` | the analysis reads `RESULTS_DIR/jobs`; check `RESULTS_DIR` (and `--quick`, which uses its own folder) |
| `WARNING: the jobs come from N different data sets` | the cache or the cleaning changed after some jobs were run; delete the old jobs or use a new `RESULTS_DIR` |
| `The FENIX spectra have N channels, the LUT M` | the FENIX file is on other channels than the LUT: use the matching LUT/network |
| `The network was trained on other channels than the LUT cache has` | `final/<data>.json` and the cache have different wavelengths: retrain (`cnn_scatter.py`) or point `MODEL_PATH` to the right network |
| `The cache has no solar_irradiance` | build the case cache with `cnn_make_cache.py` (the miniLUT cache has none; its script reads the solar file) |
| `ModuleNotFoundError: tensorflow / xarray / cmcrameri` | TensorFlow only for training and retrieval, xarray/netCDF4 only for netCDF files, cmcrameri is optional |
| figures look different | the font sizes and the width are defined at the top of each plotting script |

---

## 13. AI use

AI assistance (Claude, Anthropic) was used extensively for the code of this project. The level of AI use is stated in the
header of every script (scale: 0 none, 1 debugging, 2 snippet, 3 skeleton, 4 substantial) and summarised in the table of AI use
in the report (appendix A.3). The scientific questions, the design of the experiments (CV protocol, noise, stages, spectral
ranges), the choice of settings and paths, the LUT simulations, the noise measurements, the AisaFENIX post-processing and the
interpretation of the results are the author's own work; all numbers in this README come from the files in this directory.