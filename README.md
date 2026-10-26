# MECE694_project

Mental-workload classification (easy / medium / difficult MATB-II) from EEG, with
NSGA-II multi-objective feature selection (accuracy vs. number of features).

**Dataset:** Hinss et al. (2021), *An EEG dataset for cross-session mental workload
estimation*, Passive BCI competition, Neuroergonomics Conference 2021 (Zenodo).
15 subjects × 3 sessions, 61-channel EEG, 2-s epochs at 250 Hz, already preprocessed.
Sessions 1–2 are labelled; session 3 is the unlabelled competition test set.

## Setup

```bash
python3 -m venv .venv
.venv/bin/pip install mne numpy scipy pandas matplotlib scikit-learn ipykernel nbconvert
```

Unzip the data so the layout is `data/P01/S1/eeg/*.set` … `data/P15/S3/eeg/*.set`.

## Run

| Step | Command | Output |
|---|---|---|
| 1. Feature cache (~25 s) | `.venv/bin/python dataloader.py` | `eda/cache/spectral_features.npz` |
| 2. EDA | open `eda/eda.ipynb` (or `jupyter nbconvert --execute --inplace eda/eda.ipynb`) | `eda/figures/` |
| 3. NSGA-II feature selection (~5 min on 20 cores) | `.venv/bin/python run_nsga2.py` | `results/nsga2/` |

## Files

- `dataloader.py`: loads the EEGLAB files (fixes the FT8/FT10 channel swap in session 3),
  computes Welch band power, region × band features, per-session z-scoring.
- `algorithms.py`: from-scratch NSGA-II (non-dominated sort, crowding distance, tournament
  selection, uniform crossover, bit-flip mutation, elitist survival), 2-D hypervolume and
  classification metrics (accuracy, sensitivity, specificity, balanced accuracy).
- `run_nsga2.py`: Stage 3. NSGA-II over 50 EEG features (5 regions × 5 bands, absolute
  and relative log power). Objectives: 1 − cross-session balanced accuracy (shrinkage LDA,
  train S1→test S2 and S2→S1) and the number of features. Evaluated with an outer 3-fold
  CV over subjects, followed by a final run on all subjects.
- `eda/eda.ipynb`: exploratory data analysis.

## Results

- `results/nsga2/pareto_front_final.csv`: final Pareto front with the outer-CV estimate
  for each subset size.
- `results/nsga2/nsga2_results.json`: the feature subsets for Stage 4.
- `results/nsga2/figures/`: Pareto front, convergence, selection matrix, region × band frequency.
