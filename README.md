# MECE694_project

Mental-workload classification (easy / medium / difficult MATB-II) from EEG, with
NSGA-II multi-objective feature selection (accuracy vs. number of features).

**Dataset:** Hinss et al. (2021), *An EEG dataset for cross-session mental workload
estimation*, Passive BCI competition, Neuroergonomics Conference 2021 (Zenodo).
15 subjects × 3 sessions, 61-channel EEG, 2-s epochs at 250 Hz, already preprocessed.
Sessions 1–2 are labelled; session 3 is the unlabelled competition test set.

**Also available:** Mishra et al. (2026), *A multimodal dataset of EEG, eye-tracking, and
physiological signals during naturalistic smartphone interactions* (NEMAR on007537 /
OpenNeuro ds007537). 23 subjects, 64-channel EEG + GSR + PPG at 1000 Hz (raw), 10 min
smartphone use followed by 5 min video viewing.

## Setup

The environment is managed with [uv](https://docs.astral.sh/uv/) (Python 3.12, pinned in
`.python-version`; dependencies in `pyproject.toml` / `uv.lock`):

```bash
uv sync
```

Activate it with `.venv\Scripts\Activate.ps1` (PowerShell) or `source .venv/bin/activate`
(bash), or prefix commands with `uv run`. For Jupyter, select the `.venv` kernel.

**Data.** Unzip the MATB-II data so the layout is `data/P01/S1/eeg/*.set` …
`data/P15/S3/eeg/*.set`. Datasets listed in `datasets_link.yaml` with `download: true`
are fetched into `datasets/<name>/` by `scripts/download_datasets.ps1` (PowerShell) or
`scripts/download_datasets.sh` (bash).

## Run

| Step | Command | Output |
|---|---|---|
| 1. Feature cache (~25 s) | `uv run python features.py` | `eda/cache/spectral_features.npz` |
| 2. EDA | open `eda/eda.ipynb` | `eda/figures/` |
| 3. NSGA-II feature selection (~5 min on 20 cores) | `uv run python experiments/run_nsga2.py --dataset neuroergonomics` | `results/nsga2/neuroergonomics/` |

## Files

- `dataloader.py`: one loader per dataset, each returning
  `{"time_series": {event: (N_electrodes, T)}, "electrode": {i: "<type>_<name>"}}`.
  `load_neuroergonomics_data` (EEGLAB files; fixes the FT8/FT10 channel swap in session 3)
  and `load_smartphone_interaction` (BrainVision EEG + GSR + PPG per condition).
- `features.py`: Welch band power, region × band features, per-session z-scoring and the
  on-disk feature cache.
- `preprocessing.py`: dataset-independent signal preprocessing (band-pass/notch filtering,
  re-referencing, bad-channel detection, epoching, amplitude rejection, z-scoring).
- `algorithms.py`: from-scratch NSGA-II (non-dominated sort, crowding distance, tournament
  selection, uniform crossover, bit-flip mutation, elitist survival, Pareto-front extraction).
- `metrics.py`: classification metrics (accuracy, sensitivity, specificity, balanced
  accuracy) and the 2-D hypervolume of a Pareto front.
- `plotting.py`: figures for the NSGA-II results and the shared plot style.
- `experiments/run_nsga2.py`: Stage 3 (runs from the project root or from `experiments/`). `--dataset` picks a registered dataset, which is loaded with
  `dataloader.py`; `run()` returns the results for use in notebooks. NSGA-II over 50 EEG features (5 regions × 5 bands, absolute
  and relative log power). Objectives: 1 − cross-session balanced accuracy (shrinkage LDA,
  train S1→test S2 and S2→S1) and the number of features. Evaluated with an outer 3-fold
  CV over subjects, followed by a final run on all subjects.
- `eda/eda.ipynb`: exploratory data analysis.
- `notebooks/`: experimenting notebooks.
- `datasets_link.yaml` + `scripts/`: dataset links and the download scripts.

## Results

- `results/nsga2/<dataset>/pareto_front_final.csv`: final Pareto front with the outer-CV estimate
  for each subset size.
- `results/nsga2/<dataset>/nsga2_results.json`: the feature subsets for Stage 4.
- `results/nsga2/<dataset>/figures/`: Pareto front, convergence, selection matrix, region × band frequency.
