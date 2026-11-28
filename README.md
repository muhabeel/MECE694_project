# MECE694_project

Classification of cognitive state from EEG (and physiological signals) with NSGA-II
multi-objective feature selection (accuracy vs. number of features), on two datasets:
`neuroergonomics` (MATB-II mental workload: easy / medium / difficult) and
`smartphone_interaction` (smartphone use vs video viewing) and `cog_bci` (motor-learning
state: novice in session 1 vs proficient in session 3 of MATB practice).

**Dataset:** Hinss et al. (2021), *An EEG dataset for cross-session mental workload
estimation*, Passive BCI competition, Neuroergonomics Conference 2021 (Zenodo).
15 subjects × 3 sessions, 61-channel EEG, 2-s epochs at 250 Hz, already preprocessed.
Sessions 1–2 are labelled; session 3 is the unlabelled competition test set.

**Dataset:** Mishra et al. (2026), *A multimodal dataset of EEG, eye-tracking, and
physiological signals during naturalistic smartphone interactions* (NEMAR on007537 /
OpenNeuro ds007537). 23 subjects, 64-channel EEG + GSR + PPG at 1000 Hz (raw), 10 min
smartphone use followed by 5 min video viewing. `utils/data_preparation.py` preprocesses the EEG
to match MATB (50 Hz notch, 1–40 Hz band-pass, bad channels left out of the region
averages, average reference, 250 Hz, 2-s epochs: 300 + 150 per subject) and adds four
GSR / PPG features per epoch (tonic SCL, SCR rate, heart rate, RMSSD; 20-s windows).
Classification is within subject: first half of each condition → second half and back.

**Dataset:** Hinss et al. (2023), *COG-BCI database* (Zenodo 7413650). 29 subjects × 3
sessions one week apart. `cog_bci` uses the three 5-min MATB runs (easy / medium / difficult) per
session: 62-channel EEG + ECG at 500 Hz (raw), plus the joystick-tracking log. Labels: session
1 = novice, session 3 = proficient (tracking error falls from session 1 to session 3).
`utils/data_preparation.py` preprocesses the EEG like the smartphone data (bad channels = union over
both sessions) and adds two ECG features (heart rate, RMSSD; 20-s windows). Features are z-scored
per subject, not per session, because the classes are sessions. Splits: first half of every run →
second half and back. Session 2 is kept out, to check the classifier later.
A subject whose bad channels cover a whole EEG region (e.g. cog_bci subject 14, all frontal
channels) is left out with a printed warning, since its region features would be undefined;
see `excluded_subjects` in the `prepare()` result and in each run's `config.json`.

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
   `utils/dataloader.py` reads it.

## Run

Every classifier is registered by name in `utils/classifiers.py` (`lda`, `mlp`, `svm`, `rbf`)
and selected with `--classifier`, the same way datasets and outlier detectors are.

**1. NSGA-II feature selection** with a classifier inside the fitness, from the project root
or from `experiments/`. Pop / gen default to the classifier's budget (LDA 100/200, SVM and
RBF 100/100, MLP 40/50); about 5 min (LDA) to 30 min (MLP) on 20 cores for MATB:

```bash
uv run python experiments/run_nsga2.py --dataset neuroergonomics|smartphone_interaction|cog_bci \
    [--classifier lda|mlp|svm|rbf] [--outliers none|mahalanobis|knn] [--pop P] [--gen G] \
    [--seed 0] [--workers N] [--subjects 1 2 3]
```

`--cv` picks one job per run:
- `lsso` / `loso`: the **outer cross-validation only**. Features are selected on some subjects and tested on held-out ones, with all features scored on the same folds as a reference. Each fold's knee is chosen on its **selection subjects only** (smallest subset within 0.01 of the fold's best inner-CV BA). The reported estimate is the held-out BA of those fold knees, averaged over folds (`knee_holdout_ba`; per-fold table `outer_cv_knees.csv`), and `knee_k` is their median. No subset size is picked on held-out scores. Picking it there, among sizes often found by only one fold, inflated the old value to 0.80–0.88, against about 0.75 now.
- `final`: only the all-subject search, giving the subsets for later stages.
- `baselines`: no NSGA-II. Random subsets of every size plus the fixed feature groups. Run it once per data setting; it doesn't depend on pop / gen / pc / pm.
- `within`: one search per subject.

A typical sequence:
1. run `--cv baselines` once;
2. tune with `grid_search.py --cv lsso`;
3. run `--cv final` with the chosen settings.

Features are computed in memory by `utils/data_preparation.py`, so no feature-cache step is
needed. `--outliers` removes flagged epochs from the training part of each split only
(test sessions / halves are never touched). Results go to `<out>/<run name>/`, where `<out>` is
`--out` (`out_dir=` in Python, default `results/nsga2`) and `<run name>` spells out the settings,
e.g. `classifier-lda_outliers-none_dataset-cog_bci_task-matb_conditions-diff_sessions-1+3_cv-loso_inner-loso_pop-100_gen-200_seed-0`.
From Python or a notebook:

```python
from experiments.run_nsga2 import run
results = run("neuroergonomics", classifier="svm", pop=50, gen=50)
```

**NSGA-II hyperparameter grid** (`experiments/grid_search.py`, cog_bci): one full `run_nsga2`
run per (pc, pm, pop, gen) combination, same options as `run_nsga2.py`. By default
(`--parallel combos`) whole combinations run in parallel, `--workers` at a time, one core each
(the data are prepared once; results are identical to running them one by one); `--parallel runs`
runs one combination at a time with a `--workers` pool inside. Rows go to
`<out>/<grid name>/grid_summary.csv`; rerunning skips finished combinations.

```bash
uv run python experiments/grid_search.py --cv lsso --pop 5 --workers 20 [--pc ...] [--pm ...] [--gen ...]
```

Summary columns for outer-CV grids:
- `knee_k_folds`: each fold's knee.
- `knee_k`: their median.
- `outer_cv_ba_knee`: the held-out BA of the fold knees, averaged over folds.
- `cv_holdout_mean`: over k, the held-out BA of each fold's best subset with at most k features.

`cv_holdout_max` was dropped, because it is chosen on held-out scores. To recompute the summaries of grids that already ran, with the current rules and no NSGA-II:

```bash
uv run python experiments/grid_search.py --resummarise results/grid_search
```

This rebuilds every `grid_summary.csv` under the folder and keeps the previous one as `grid_summary_old.csv`.

**2. Classifier benchmark** (Stage 4) on the subsets of finished NSGA-II runs. For every
outer fold it takes all features, the minimum-error subset and the sparse subset (fewest
features within 5% of the minimum error) from that fold's front, tunes each classifier's
grid on the fold's selection subjects, and tests on its held-out subjects. Paired Wilcoxon
tests (Holm) compare the classifiers. `--selectors` lists the NSGA-II runs to use:

```bash
uv run python experiments/benchmark_classifiers.py --dataset neuroergonomics --selectors lda svm \
    [--classifiers lda mlp svm rbf] [--outliers none] [--seed 0]
```

**3. Figures.** Every run writes its own figures. To redraw all figures from saved results
(nothing is recomputed) and draw the cross-run comparisons:

```bash
uv run python experiments/make_figures.py [--dataset neuroergonomics]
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
uv run python experiments/compare_outliers.py --parts C D --classifier svm   # NSGA-II tracks with SVM
```

**Session-2 check** (`cog_bci` only): trains novice (S1) vs proficient (S3) per subject on one half
of every run and predicts the other half and all of session 2. If the classifier tracks skill,
S2 should land between S1 and S3 and follow each subject's tracking-error progress. If it only
tracks "which day", S2 falls on one side. Feature sets: all, EEG only, ECG only and the NSGA-II
knee (if `results/nsga2/cog_bci/none/<classifier>_seed0` exists). Results go to `results/session2/<classifier>/`.

```bash
uv run python experiments/session2_check.py [--classifier lda] [--subjects 1 2 3]
```

**Workload by session** (`cog_bci` only): classifies easy vs difficult separately within each
practice session (both classes recorded the same day). It reports held-out BA, decision-score d′
and per-feature Cohen's d per session, and relates their S1→S3 change to tracking-error
improvement. Results go to `results/workload_by_session/<classifier>/`.

```bash
uv run python experiments/workload_by_session.py [--classifier lda] [--levels easy difficult]
```

**Label: session or difficulty (`--target`).** `run_nsga2.py`, `grid_search.py`, `compare_outliers.py` (part C) and `sparse_lr_baseline.py` take `--target session|difficulty` (cog_bci MATB only).
- **`session`** (default) keeps S1 vs S3; existing commands and folders are unchanged.
- **`difficulty`** labels each epoch with the MATB level of its run: easy 0, medium 1, difficult 2 (chance 1/3), or easy vs difficult with `--conditions easy diff`. Sessions default to 1 2 3, so every subject-session contributes every level and the day is balanced across the classes.
- Features, z-scoring, outlier detection, splits, NSGA-II and the knee are unchanged. Folder names gain `target-difficulty` (`_difficulty` for `compare_outliers`, `results/sparse_lr/difficulty/` for the L1 baseline).
- `--pvt-detrend` and the day-confound scripts stay session-only.
- The MATB level order within a session is randomised (`datasets/cog_bci/notebook.mat`: no link between level and position, ρ ≈ 0), so run order is not a confound across subjects. Within subject, each level is a single run, so a within-subject split can still learn run identity; use the cross-subject schemes.

```bash
uv run python experiments/run_nsga2.py --target difficulty --cv lsso --inner-cv lsso --inner-folds 3 --pc 0.5 --pop 100 --gen 10
uv run python experiments/run_nsga2.py --target difficulty --conditions easy diff --cv lsso --inner-cv lsso --inner-folds 3 --pc 0.5 --pop 100 --gen 10
```

**Day-confound checks** (`cog_bci` only). Do S1-vs-S3 classifiers detect proficiency or the
recording day? Both scripts use MATB and the PVT control (sessions 1–3), each with all 52
features and NSGA-II knee subsets (pop 100, gen 10, pc 0.7, pm 1/P by default, the grid-search setting).
Both scripts take `--pop`, `--gen`, `--pc` and `--pm` (a number or `1/P`); give each setting its own `--out` folder.

**Reducing the shared day effect.** `run_nsga2.py`, `grid_search.py` and `day_confound_cross.py` take two options:
- **`--rel-power`:** use only the 24 relative band powers, without frontal gamma; no absolute power, no ECG. Ratios cancel overall amplitude changes from impedance and cap placement. `day_confound_check.py` takes this option too. The run name gets `feat-rel`.
- **`--pvt-detrend`:** MATB with a cross-subject `--cv` only.
  - For every split (inner folds, outer folds, final LOSO), the PVT session-1-vs-3 shift is learned on that split's **training subjects only**: the mean of each subject's PVT session-mean difference (`utils.evaluation.day_direction`).
  - That direction is projected out of the MATB training and test features before classifying.
  - The PVT has nothing to learn, so this removes a session shift that MATB and PVT share. The run name gets `pvt-detrend`.
  - In `day_confound_cross.py`, the check is that MATB→PVT transfer falls toward 0.5 and the MATB/PVT weight cosine toward 0. MATB accuracy that remains is not explained by that shared shift.

```bash
uv run python experiments/day_confound_cross.py --workers 20 --pvt-detrend --out results/day_confound_cross/lsso_loso_detrend
uv run python experiments/grid_search.py --cv lsso --pvt-detrend --rel-power --workers 20
```

- **`day_confound_check.py`** tests the **within-subject** classifier (one NSGA-II per subject,
  task and pair of sessions; knee = smallest subset within 0.01 of the best):
  - A. Transfer: each subject's S1-vs-S3 classifier is tested on every other subject. The cosine
    of LDA weight vectors is also computed, between subjects and between the same subject's two halves.
    - `transfer_matrix`: subject × subject heatmap.
    - `transfer_boxplots`: per subject, a box for the other subjects and a diamond for its own held-out data.
    - `weight_cosine`: the cosines.
  - B. Within-subject BA for S1–S2, S2–S3 and S1–S3, MATB vs PVT (`day_pairs`).
  - C. Held-out score vs tracking error inside each subject × session × level (`behaviour_coupling`).
  - D. Cross-task: each subject's MATB classifier tested on their PVT and vice versa, plus the MATB
    vs PVT weight cosine (`cross_task`). The references are different-subject pairs (chance) and
    the within-task halves (ceiling).

  Results go to `results/day_confound/`:
  - CSV tables: `knee_subsets`, `transfer_ba`, `weight_cosine`, `day_pairs`, `behaviour_coupling`,
    `cross_task`, `cross_task_cosine`;
  - `summary.txt`;
  - `figures/`.
- **`day_confound_cross.py`** asks the same questions for the **cross-subject** schemes:
  - **Folds:** the same LSSO outer folds as the lsso grids (`--n-folds 5`, seed 0). Each fold's
    classifier is trained on its selection subjects only and tested on each held-out subject.
  - **Knee:** from one NSGA-II per task, pair and fold on the selection subjects only. The inner CV
    is LOSO, or LSSO with `--inner-cv lsso --inner-folds 3`.
  - **Tests:**
    - B. Held-out BA per pair of sessions (`day_pairs`).
    - C. Score vs tracking error (`behaviour_coupling`).
    - D. The fold's MATB classifier tested on the held-out subject's PVT and vice versa, plus the cosine
      between the MATB and PVT classifiers of the same fold (`cross_task`). The chance level of this
      cosine is 0, not the different-fold value, because folds share most training subjects.
    - The held-out subject's session-2 position (`session2_shares`, `session2_positions`).

  Results go to `--out`; use one folder per inner CV. Tables: `fold_knees`, `day_pairs`,
  `behaviour_coupling`, `cross_task`, `cross_task_cosine`, `session2_per_level`,
  `session2_per_subject`, plus `summary.txt` and `figures/`.

```bash
uv run python experiments/day_confound_check.py --workers 20
uv run python experiments/day_confound_cross.py --workers 20 --inner-cv loso --out results/day_confound_cross/lsso_loso
uv run python experiments/day_confound_cross.py --workers 20 --inner-cv lsso --inner-folds 3 --out results/day_confound_cross/lsso_lsso
```

**Day effect per classifier.** `day_confound_cross.py --classifier lda|svm|mlp` uses that classifier in the
NSGA-II fitness and in every check. Scores come from `decision_function`, or for the MLP from the log-odds
of `predict_proba`. Any classifier gets a MATB/PVT **score correlation** (`cross_task_score_corr.csv`, the
right panel of `cross_task.png`); the LDA weight cosine is LDA only. Then compare the runs:

```bash
uv run python experiments/day_confound_cross.py --classifier svm --inner-cv lsso --inner-folds 3 --pc 0.5 --pop 100 --gen 10 --out results/day_confound_cross/lsso_lsso_svm
uv run python experiments/compare_classifier_day_effects.py --runs lda=results/day_confound_cross/lsso_lsso_lda svm=results/day_confound_cross/lsso_lsso_svm mlp=results/day_confound_cross/lsso_lsso_mlp
```

**Sparse logistic regression baseline.** `experiments/sparse_lr_baseline.py` runs L1-regularised logistic regression along a path of 40 regularisation strengths. It uses the same data, LSSO-5 outer folds and inner LSSO-3 as the LDA LSSO/LSSO NSGA-II run, so it gives a one-shot selected subset of every size. Each subset is scored twice on the held-out subjects: as the L1 model itself, and with shrinkage LDA refitted on the selected features, which compares the selectors only. The knee is picked with the NSGA-II rule, on the selection subjects. The comparison with NSGA-II goes to `results/sparse_lr/` (`summary.txt`, `sparse_lr_vs_nsga2.png`). It runs in a few minutes:

```bash
uv run python experiments/sparse_lr_baseline.py   # --nsga2-run DIR to compare with another NSGA-II run
```

The classifier comparison is written to `results/day_confound_cross/classifier_comparison/`: `table.csv`, `paired_tests.csv` (each classifier against the first) and `classifier_day_effects.png`. A classifier relies less on the day effect if its MATB S1–S3 accuracy stays up while the PVT accuracy and MATB→PVT transfer fall toward 0.5.

**Findings so far (9 subjects; Methods, Sec. "Session effects", of `report/report.tex`):**
- **Within subject, it's a person-specific day signature.**
  - Any two sessions separate at about 0.95, on the PVT as well as MATB.
  - Classifiers fail on other people (0.58) and their weights are unrelated across people (cosine about 0.1).
  - Within a person, MATB transfers to the PVT (0.90).
  - The score doesn't follow tracking error.
- **Across subjects, a task-specific part remains.**
  - MATB stays above chance (0.70) while the PVT doesn't (0.62, n.s.), and MATB S1–S3 beats the adjacent pairs.
  - A shared session effect remains as well: MATB→PVT transfer is 0.64 and the MATB/PVT cosine is about 0.38.
  - The held-out accuracy is therefore an upper bound on proficiency information. Report it next to the PVT control.

**EDA (optional).** `eda/eda.ipynb` reads the old on-disk feature cache. Build it first
with `uv run python -m utils.features` (~25 s), which writes `eda/cache/spectral_features.npz`.

## Files

- `utils/dataloader.py`: one loader per dataset, each returning
  `{"time_series": {event: (N_electrodes, T)}, "electrode": {i: "<type>_<name>"}}`.
  `load_neuroergonomics_data` (EEGLAB files; fixes the FT8/FT10 channel swap in session 3)
  and `load_smartphone_interaction` (BrainVision EEG + GSR + PPG per condition);
  `load_cog_bci` (EEGLAB EEG + ECG per MATB level, plus the tracking log from the annotations)
  and `load_cog_bci_behavior` (MATB behavioural `.mat`).
- `utils/features.py`: Welch band power, region × band EEG features (any montage; bad channels
  skipped), GSR / PPG epoch features and per-session z-scoring, used by
  `utils/data_preparation.py`. Its on-disk feature cache (`python -m utils.features`) is the old MATB
  pipeline, kept for EDA only.
- `utils/data_preparation.py`: per-dataset epoch sources (loading + preprocessing) described in
  `DATASET_SPECS`, and a generic `prepare(name)` that builds the feature matrix, outlier
  flags and per-subject train/test splits; the prepare functions are registered in `DATASETS`.
- `utils/preprocessing.py`: dataset-independent signal preprocessing (band-pass/notch filtering,
  resampling, re-referencing, bad-channel detection, epoching, amplitude rejection,
  z-scoring) and
  label-free outlier detection on feature matrices (Mahalanobis distance with Beta or χ²
  threshold, local k-NN outlierness, per-group application).
- `utils/dimensionality.py`: from-scratch PCA, Gaussian Kernel PCA and Fisher LDA
  (fit / transform), plus the Fisher-ratio separability score.
- `utils/algorithms.py`: from-scratch NSGA-II (non-dominated sort, crowding distance, tournament
  selection, uniform crossover, bit-flip mutation, elitist survival, Pareto-front extraction).
- `utils/metrics.py`: classification metrics (accuracy, sensitivity, specificity, balanced
  accuracy) and the 2-D hypervolume of a Pareto front.
- `utils/classifiers.py`: classifier registry `CLASSIFIERS` (LDA, MLP, kernel SVM, RBF network)
  with default parameters, tuning grids and NSGA-II budgets; `make_classifier(name, **params)`,
  `param_grid(name)`; the from-scratch `RBFNetwork` (k-means centres, pseudo-inverse weights).
- `utils/evaluation.py`: `score_splits`, the train/test scoring shared by NSGA-II and the benchmark
  (per-subject BA, or with `detail=True` accuracy, sensitivity, specificity, confusion matrix,
  fit time).
- `utils/plotting/plotting.py`: the shared figure style (fixed colour + marker per classifier / outlier track,
  PNG + PDF output, report-width sizes) and the per-run NSGA-II figures.
- `utils/plotting/comparison_plots.py`: cross-run figures (fronts by classifier, classifier benchmark,
  confusion matrices, sensitivity / specificity, accuracy vs cost, outlier tracks).
- `experiments/run_nsga2.py`: Stage 3 (runs from the project root or from `experiments/`).
  `--dataset` picks a dataset registered in `utils/data_preparation.py`; `run()` returns the
  results for use in notebooks. NSGA-II over 50 EEG features (5 regions × 5 bands, absolute
  and relative log power; plus 4 GSR/PPG features for smartphone_interaction, 2 ECG features
  for cog_bci). Objectives:
  1 − held-out balanced accuracy (`--classifier`, default shrinkage LDA; MATB: train S1→test S2 and back;
  smartphone: first half → second half and back) and the number of features. Evaluated
  with an outer 3-fold CV over subjects, followed by a final run on all subjects.
- `experiments/benchmark_classifiers.py`: Stage 4, the classifier benchmark (above).
- `experiments/make_figures.py`: redraws every figure from `results/`.
- `experiments/compare_outliers.py`: the outlier-detection comparison (parts A–D above).
- `experiments/session2_check.py`: the cog_bci session-2 check (skill vs day effect, above).
- `experiments/workload_by_session.py`: cog_bci easy vs difficult within each session (above).
- `experiments/day_confound_check.py`, `experiments/day_confound_cross.py`: day-confound checks for the
  within-subject and the cross-subject classifiers (above).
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

```
results/
  nsga2/<dataset>/<outliers>/<classifier>_seed<s>/   one NSGA-II run
  benchmark/<dataset>/<outliers>/                    classifier benchmark
  outliers/<dataset>/A_detection, B_injection         outlier-detector comparison
  outliers/<dataset>/C_nsga2/<classifier>, D_dimensionality/<classifier>
  session2/<classifier>/                             cog_bci session-2 check
  workload_by_session/<classifier>/                  cog_bci easy vs difficult per session
  day_confound/                                      cog_bci day-confound checks, within subject
  day_confound_cross/lsso_loso, lsso_lsso/           the same checks across subjects (inner LOSO / LSSO-3)
  figures/<dataset>/                                 cross-run comparison figures (make_figures.py)
```

- `nsga2/.../pareto_front_final.csv`: final Pareto front with the outer-CV estimate for each
  subset size; `pareto_front_outer_cv.csv`: each fold's front with held-out BA.
- `nsga2/.../nsga2_results.json`: config, feature subsets, knee and baselines.
- `nsga2/.../figures/`: `pareto_front`, `convergence`, `feature_selection` (PNG + PDF).
- `benchmark/.../per_subject.csv`: held-out BA, accuracy, per-class sensitivity / specificity
  and fit time per selector × subset × classifier × subject; `summary.csv` (mean, SD, 95% CI),
  `stats.csv` (Wilcoxon, Holm), `grid_search.csv`, `confusion.json`,
  `summary_table.md` / `.tex` (for the report), `figures/`.
- `figures/<dataset>/`: `fronts_by_classifier_*`, `benchmark_<outliers>/` (benchmark figures),
  `outlier_tracks_<classifier>`.
- `outliers/<dataset>/A_detection/`: flag rates, agreement (Jaccard, Cohen's κ), d² vs O_k.
- `outliers/<dataset>/B_injection/`: precision / recall / F1 per detector, artifact type and severity.
- `outliers/<dataset>/C_nsga2/<classifier>/`: per-track outer-CV fronts, hypervolume and knees (mean ± SD over seeds).
- `outliers/<dataset>/D_dimensionality/<classifier>/`: held-out 2-D BA and Fisher ratio (all features vs knee) and example projections.
