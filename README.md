# MECE694_project

Classification of cognitive state from EEG (and physiological signals) with NSGA-II
multi-objective feature selection (accuracy vs. number of features), on two datasets:
`neuroergonomics` (MATB-II mental workload: easy / medium / difficult) and
`smartphone_interaction` (smartphone use vs video viewing).

**Dataset:** Hinss et al. (2021), *An EEG dataset for cross-session mental workload
estimation*, Passive BCI competition, Neuroergonomics Conference 2021 (Zenodo).
15 subjects × 3 sessions, 61-channel EEG, 2-s epochs at 250 Hz, already preprocessed.
Sessions 1–2 are labelled; session 3 is the unlabelled competition test set.

**Dataset:** Mishra et al. (2026), *A multimodal dataset of EEG, eye-tracking, and
physiological signals during naturalistic smartphone interactions* (NEMAR on007537 /
OpenNeuro ds007537). 23 subjects, 64-channel EEG + GSR + PPG at 1000 Hz (raw), 10 min
smartphone use followed by 5 min video viewing. `data_preparation.py` preprocesses the EEG
to match MATB (50 Hz notch, 1–40 Hz band-pass, bad channels left out of the region
averages, average reference, 250 Hz, 2-s epochs: 300 + 150 per subject) and adds four
GSR / PPG features per epoch (tonic SCL, SCR rate, heart rate, RMSSD; 20-s windows).
Classification is within subject: first half of each condition → second half and back.

## Setup

1. **Environment.** Managed with [uv](https://docs.astral.sh/uv/) (Python 3.12, pinned in
   `.python-version`; dependencies in `pyproject.toml` / `uv.lock`):

   ```bash
   uv sync
   ```

   Activate it with `.venv\Scripts\Activate.ps1` (PowerShell) or `source .venv/bin/activate`
   (bash), or prefix commands with `uv run`. For Jupyter, select the `.venv` kernel.

2. **Data.** Run from the project root, after `uv sync`:

   ```bash
   bash scripts/download_datasets.sh      # bash
   .\scripts\download_datasets.ps1        # PowerShell
   ```

   Every dataset in `datasets_link.yaml` with `download: true` is fetched into
   `datasets/<name>/`. A dataset whose link is a Zenodo record needs no `command`:
   `scripts/download_zenodo.py` downloads, verifies and unzips it (rerun to resume). The
   MATB-II data (`neuroergonomics_val`, Zenodo 5055046, ~2.7 GB) lands in
   `datasets/neuroergonomics_val/P01/S1/eeg/*.set` … `P15/S3/eeg/*.set`, where
   `dataloader.py` reads it.

## Run

NSGA-II feature selection (~5 min on 20 cores), from the project root or from `experiments/`:

```bash
uv run python experiments/run_nsga2.py --dataset neuroergonomics|smartphone_interaction [--outliers none|mahalanobis|knn] [--pop 100] [--gen 200] [--seed 0] [--workers N]
```

Features are computed in memory by `data_preparation.py`, so no feature-cache step is
needed. `--outliers` removes flagged epochs from the training part of each split only
(test sessions / halves are never touched). Results go to
`results/nsga2/<dataset>/<outliers>/`. From Python or a notebook:

```python
from experiments.run_nsga2 import run
results = run("neuroergonomics", pop=50, gen=50)
```

**Outlier-detection comparison** (Mahalanobis-Beta, Mahalanobis-χ², k-NN top 5%, k-NN
O_k > 1, peak amplitude): detection statistics and agreement (A), synthetic artifact
injection (B), NSGA-II per outlier track × seed (C) and PCA / Kernel PCA / LDA
separability before vs after NSGA-II (D). Results go to `results/outliers/<dataset>/`.

```bash
uv run python experiments/compare_outliers.py                    # MATB, all parts: 4 tracks x 5 seeds, pop 100, gen 100
uv run python experiments/compare_outliers.py --dataset smartphone_interaction
uv run python experiments/compare_outliers.py --parts A B        # detection only, a few minutes
uv run python experiments/compare_outliers.py --subjects 1 2 3 --seeds 1 --pop 12 --gen 3   # quick check
```

**EDA (optional).** `eda/eda.ipynb` reads the old on-disk feature cache. Build it first
with `uv run python features.py` (~25 s), which writes `eda/cache/spectral_features.npz`.

## Files

- `dataloader.py`: one loader per dataset, each returning
  `{"time_series": {event: (N_electrodes, T)}, "electrode": {i: "<type>_<name>"}}`.
  `load_neuroergonomics_data` (EEGLAB files; fixes the FT8/FT10 channel swap in session 3)
  and `load_smartphone_interaction` (BrainVision EEG + GSR + PPG per condition).
- `features.py`: Welch band power, region × band EEG features (any montage; bad channels
  skipped), GSR / PPG epoch features and per-session z-scoring, used by
  `data_preparation.py`. Its on-disk feature cache (`python features.py`) is the old MATB
  pipeline, kept for EDA only.
- `data_preparation.py`: per-dataset epoch sources (loading + preprocessing) described in
  `DATASET_SPECS`, and a generic `prepare(name)` that builds the feature matrix, outlier
  flags and per-subject train/test splits; the prepare functions are registered in `DATASETS`.
- `preprocessing.py`: dataset-independent signal preprocessing (band-pass/notch filtering,
  resampling, re-referencing, bad-channel detection, epoching, amplitude rejection,
  z-scoring) and
  label-free outlier detection on feature matrices (Mahalanobis distance with Beta or χ²
  threshold, local k-NN outlierness, per-group application).
- `dimensionality.py`: from-scratch PCA, Gaussian Kernel PCA and Fisher LDA
  (fit / transform), plus the Fisher-ratio separability score.
- `algorithms.py`: from-scratch NSGA-II (non-dominated sort, crowding distance, tournament
  selection, uniform crossover, bit-flip mutation, elitist survival, Pareto-front extraction).
- `metrics.py`: classification metrics (accuracy, sensitivity, specificity, balanced
  accuracy) and the 2-D hypervolume of a Pareto front.
- `plotting.py`: figures for the NSGA-II results and the shared plot style.
- `experiments/run_nsga2.py`: Stage 3 (runs from the project root or from `experiments/`).
  `--dataset` picks a dataset registered in `data_preparation.py`; `run()` returns the
  results for use in notebooks. NSGA-II over 50 EEG features (5 regions × 5 bands, absolute
  and relative log power; plus 4 GSR/PPG features for smartphone_interaction). Objectives:
  1 − held-out balanced accuracy (shrinkage LDA; MATB: train S1→test S2 and back;
  smartphone: first half → second half and back) and the number of features. Evaluated
  with an outer 3-fold CV over subjects, followed by a final run on all subjects.
- `experiments/compare_outliers.py`: the outlier-detection comparison (parts A–D above).
- `eda/eda.ipynb`: exploratory data analysis (local; `eda/` and `results/` are gitignored).
- `notebooks/`: experimenting notebooks.
- `next_steps.md`: open work (experiments to run, deferred fixes, classifier phase,
  report notes, differences from the project plan).
- `datasets_link.yaml`: dataset names, download flags, commands and links.
- `scripts/download_datasets.sh` / `.ps1`: download every dataset flagged `download: true`.
- `scripts/download_zenodo.py`: download, verify and unzip a Zenodo record (resumable).
- `scripts/list_datasets.py`: print `datasets_link.yaml` as tab-separated lines for the
  download scripts.

## Results

- `results/nsga2/<dataset>/<outliers>/pareto_front_final.csv`: final Pareto front with the outer-CV estimate
  for each subset size.
- `results/nsga2/<dataset>/<outliers>/nsga2_results.json`: the feature subsets for Stage 4.
- `results/nsga2/<dataset>/<outliers>/figures/`: Pareto front, convergence, selection matrix, region × band frequency.
- `results/outliers/<dataset>/A_detection/`: flag rates, agreement (Jaccard, Cohen's κ), d² vs O_k.
- `results/outliers/<dataset>/B_injection/`: precision / recall / F1 per detector, artifact type and severity.
- `results/outliers/<dataset>/C_nsga2/`: per-track outer-CV fronts, hypervolume and knees (mean ± SD over seeds).
- `results/outliers/<dataset>/D_dimensionality/`: held-out 2-D BA and Fisher ratio (all features vs knee) and example projections.
