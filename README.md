# Multi-objective EEG/ECG feature selection for motor learning and workload (MEC E 694)

NSGA-II searches subsets of 52 features (25 absolute and 25 relative regional EEG band powers, heart rate and
RMSSD) that maximise balanced accuracy and minimise subset size. The data are COG-BCI subjects 1–9 (Hinss et
al., 2023; Zenodo 7413650): MATB runs at three difficulty levels and a PVT control in three weekly sessions.
Two targets are used:
- **Proficiency:** session 1 vs session 3.
- **Difficulty:** easy / medium / difficult.

Selection is nested in cross-subject validation (LSSO/LSSO and LSSO/LOSO, outer/inner), so the held-out
subjects never enter the search.

The report is `report/report.pdf` (source `report/report.tex`). Its appendix "Running the Code" lists the same
commands as below.

## Setup

Python 3.12 with [uv](https://docs.astral.sh/uv/) (dependencies pinned in `pyproject.toml` / `uv.lock`):

```bash
uv sync
bash scripts/download_datasets.sh          # PowerShell: .\scripts\download_datasets.ps1
```

COG-BCI is downloaded into `datasets/cog_bci/`. Preprocessing and features are computed in memory by
`utils/data_preparation.py` at the start of every run, so no separate step is needed. Prefix commands with
`uv run`, or activate `.venv`.

## Reproducing the report

Run all commands from the project root. Results go to `results/`. Seeds 0–4 were used for the five-seed runs;
replace `$s` with each seed.

**1. Grid search** (Sec. 2.5, Fig. 3a). Add `--target difficulty` for the difficulty target, and use
`--cv lsso --inner-cv loso`, `--cv final` and `--cv within` for the other schemes:
```bash
uv run python experiments/grid_search.py --cv lsso --inner-cv lsso --inner-folds 3 --pop 50 --gen 25 \
    --pc 0.3 0.5 0.7 --pm 1/P 0.3 0.5 0.7
```

**2. Validation schemes, five seeds** (Tab. 1, Fig. 3). Takes the same `--target` and `--cv` variants:
```bash
uv run python experiments/run_nsga2.py --cv lsso --inner-cv lsso --inner-folds 3 --pop 50 --gen 100 \
    --pc 0.5 --seed $s --out results/nested_schemes_nsga_seeds
```

**3. Session effects and PVT detrending** (Secs. 3.2–3.3, Fig. 4, Tab. 2):
- add `--rel-power` for relative power only;
- add `--pvt-detrend` to `day_confound_cross.py`, or to the step-2 command, for detrending.
```bash
uv run python experiments/day_confound_check.py --pop 50 --gen 100 --pc 0.5 --pm 1/P \
    --out results/session_effects/within
uv run python experiments/day_confound_cross.py --inner-cv lsso --pop 50 --gen 100 --pc 0.5 --pm 1/P \
    --out results/session_effects/lsso_lsso       # --inner-cv loso: LSSO/LOSO
```

**4. Sparse and random baselines** (Sec. 3.4, Tab. 3, Fig. 5). Add `--pvt-detrend` for the detrended L1 runs:
```bash
uv run python experiments/sparse_lr_baseline.py --seed $s     # -> results/sparse_lr/session/seed-$s
uv run python experiments/summarize_sparse_lr.py --group baseline=results/sparse_lr/session \
    --group detrended=results/sparse_lr/session_detrend --out results/sparse_lr/session_seeds
uv run python experiments/run_nsga2.py --cv baselines --inner-cv lsso --inner-folds 3 --pop 50 --gen 100 \
    --seed $s --out results/nested_schemes_nsga_seeds
```

**5. LDA versus SVM** (Sec. 3.5, Tab. 4, Fig. 6). Use seeds 0 and 1, `--classifier lda` and `svm`, for each
target:
```bash
uv run python experiments/run_nsga2.py --classifier svm --cv lsso --inner-cv lsso --inner-folds 3 \
    --pop 50 --gen 50 --pc 0.5 --seed $s --out results/classifier_comparison
uv run python experiments/knee_confusion.py          # confusion matrices of the knee classifiers
```

**6. Figures.**
- Every run writes its own figures and CSV summaries.
- `experiments/make_figures.py` redraws them from saved results without recomputing.
- The report panels are drawn from the saved results in `notebooks/new_analysis.ipynb`.

**Quick check.** Any command above runs in about a minute with
`--subjects 1 2 3 4 5 6 --pop 6 --gen 2 --out <scratch folder>`.

## Main options of `run_nsga2.py`

Every script takes `--help`.

| Option | Meaning |
|---|---|
| `--cv lsso \| loso \| final \| within \| baselines` | Outer scheme: LSSO-5 or LOSO outer CV, the all-subject LOSO search, the within-subject search, or the same-budget random search |
| `--inner-cv lsso \| loso`, `--inner-folds 3` | Inner scheme on the selection subjects (the NSGA-II fitness) |
| `--target session \| difficulty` | Proficiency (S1 vs S3, default) or MATB difficulty level |
| `--classifier lda \| svm \| mlp \| rbf` | Fitness classifier (default shrinkage LDA) |
| `--pvt-detrend` | Project the training subjects' PVT S1→S3 shift out of the MATB features |
| `--rel-power` | Use the relative band powers only |
| `--pop --gen --pc --pm` | NSGA-II population, generations, crossover and per-bit mutation probability (default `pm` = 1/P) |
| `--seed`, `--subjects`, `--workers`, `--out` | Seed (NSGA-II and fold assignment), subject subset, processes, output folder |

## Code layout

- `utils/data_preparation.py`: loading, preprocessing and the 52 features (`prepare_cog_bci`).
- `utils/preprocessing.py`, `utils/features.py`: filtering, bad channels, re-referencing, epoching; Welch band
  power, region averages, ECG features.
- `utils/algorithms.py`: NSGA-II written from scratch (non-dominated sort, crowding distance, tournament,
  uniform crossover, bit-flip mutation, elitist survival).
- `utils/classifiers.py`, `utils/evaluation.py`, `utils/metrics.py`: classifier registry, split scoring,
  balanced accuracy and hypervolume.
- `utils/plotting/`: figure style and per-run figures.
- `experiments/`: the scripts above.
- `scripts/`: dataset download (`datasets_link.yaml`).
- `notebooks/`: analysis notebooks and the figure sources (`presentation_report_figures/`).
- `report/`: report source, figures and PDF.

## Results used in the report

```
results/
  grid_search/                  p_c x p_m grid (seed 0, G = 25)
  nested_schemes_nsga_seeds/    five-seed runs of every scheme, PVT-detrended runs, random search
  session_effects/              within, lsso_lsso, lsso_loso (+ _detrend, _rel) session-effect checks
  sparse_lr/                    L1 baseline per seed and its summary (session_seeds/)
  classifier_comparison/        LDA vs SVM runs and confusion/
```

## Other experiments (not in the report)

The code also supports two more datasets, `neuroergonomics` and `smartphone_interaction`. It also has scripts
for further checks; each takes `--help`:
- `compare_outliers.py`: outlier detection;
- `session2_check.py`: the session-2 check;
- `workload_by_session.py`: workload within each session;
- `benchmark_classifiers.py`: the classifier benchmark.

The previous, longer README is in the git history.
