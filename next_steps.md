# Next steps

Open work for the MECE694 project, as of 2026-11-10. Done so far: data loading for both
datasets, NSGA-II (`experiments/run_nsga2.py`), the outlier detectors (`utils/preprocessing.py`),
outlier tracks with a fixed test set (`utils/data_preparation.py`, `--outliers`), from-scratch
PCA / KPCA / LDA (`utils/dimensionality.py`), the comparison script
(`experiments/compare_outliers.py`), and the **smartphone_interaction** preparation (EEG
preprocessed to match MATB + 4 GSR/PPG features, within-subject half splits). Both
experiment scripts take `--dataset neuroergonomics|smartphone_interaction`.

## 2026-11-27: main target changed to MATB difficulty (`--target difficulty`)

### What the labels are
- **S1, S2, S3** are the three **sessions**, one week apart (`datasets/cog_bci/sub-XX/ses-S1..S3`).
- **easy, medium, difficult** are three separate 5-minute **MATB runs recorded in every session** (`MATBeasy.set`, `MATBmed.set`, `MATBdiff.set`).
- Until now every result used `COGBCI_LABELS = {1: 0, 3: 1}`: label = session (S1 "novice" vs S3 "proficient"), with all three levels pooled into each class. Difficulty was never the label.

### Why the reframing
- **S1 vs S3 cannot answer "does the EEG detect proficiency?"** Every subject learns over the same weeks, so session is perfectly confounded with the recording day: electrode placement, impedance, novelty, anxiety and habituation all change with it. No analysis of this design can separate learning from the day.
- **The PVT control is one-sided.** It shows that part of the S1-vs-S3 signal is not learning (within subject almost all of it; across subjects MATB→PVT transfer is 0.64). It cannot show that the rest *is* learning.
- **The about 0.67 left after `--pvt-detrend` is not evidence of proficiency either.** Detrending removes only the shift shared with the PVT. MATB-specific session changes survive it: familiarity with the interface, strategy, or a different noise level in that task.
- **COG-BCI was designed for workload:** difficulty varies *within* every session, so both classes come from the same day and the day can't create the effect. This is the identifiable question.
- **The S1-vs-S3 work is not wasted.** It becomes the session-confound analysis: within-subject accuracy is a day signature, and even cross-subject accuracy is partly a shared session effect.

### The option
- **`--target session|difficulty`** (default `session`: old commands and folder names are unchanged).
- **`difficulty`:** label = MATB level of the epoch's run.
  - Default: all three levels, easy 0, medium 1, difficult 2 (3 classes, chance 1/3, which plots show as 33%). `--conditions easy diff` gives easy vs difficult (chance 0.5).
  - Sessions default to 1 2 3, so every subject-session contributes every level (298 epochs per level per session): the day is balanced across classes.
  - Implemented in `prepare_cog_bci(..., target=)` (`utils/data_preparation.py`). Features, per-subject z-scoring and outlier detection (all label-free), subject folds, NSGA-II, the knee and the classifiers are unchanged.
  - Folder names gain `target-difficulty` (`run_nsga2`, `grid_search`), `_difficulty` (`compare_outliers` C), or `results/sparse_lr/difficulty/` (L1 baseline).
  - **Errors on purpose:** `--pvt-detrend` (it removes the *session* shift) and `compare_outliers.py` part D (within subject, session labels).

### Which scripts support it
| Script | `--target difficulty` |
|---|---|
| `run_nsga2.py` | yes, every `--cv` (but see the `within` caveat below) |
| `grid_search.py` | yes (tested); use `--pm 1/P`, not `none`, for 1/P |
| `compare_outliers.py` | parts A, B (label-free; "per condition" flag rates are now per class), C (tested). D: error |
| `sparse_lr_baseline.py` | yes (tested); 3 classes use multinomial L1 (`saga`) |
| `day_confound_check.py`, `day_confound_cross.py`, `session2_check.py`, `compare_classifier_day_effects.py` | no, session-only by design (their tests are about sessions and the PVT) |
| `workload_by_session.py` | older separate script: easy vs difficult *within* each session, within subject (run-identity issue below applies) |
| `benchmark_classifiers.py`, `make_figures.py` | broken for any target (old result layout) |
| `notebooks/analysis.ipynb` | grid functions read `GRID_ROOT = ../results/grid_search`; for a difficulty grid pass `root=` its folder. Check plots for a hard-coded 50% chance line (should be 33% with 3 classes) |

### Caveat: `--cv within` runs but is biased upward for difficulty
- Within a session each level is **one run**, and the within-subject split trains on the first half and tests on the second half **of the same run**.
- The test epochs therefore share the run's signature with the training epochs: same moment in the session, same electrode state, fatigue and preceding task.
- Since each run is one class, recognising the run gives the label without learning workload. It is the same mechanism as within-subject S1 vs S3, where the classifier recognised the day.
- Cross-subject schemes (`lsso`, `loso`, `final`) avoid it: held-out people's runs are never seen, and the randomised level order (below) prevents a time→level shortcut.
- Use `within` only to *show* the inflation, never as the difficulty result.

### Checks done
- **Run order** (`datasets/cog_bci/notebook.mat`, `notebook.SBJ_i.SESS_s.Order`; codes from `COG-BCI_info.pdf`: 1 PVT, 2 Flanker, 3–5 2/1/0-back, 6 MATB easy, 7 medium, 8 difficult). The file doesn't say whether `Order` lists tasks in time order or gives each task's position, so both readings were tested:
  - all 6 orders of the three levels occur, about equally often (87 subject-sessions);
  - level vs position ρ = −0.00 / −0.06 (9 subjects) and +0.09 / +0.03 (29 subjects), all p ≥ 0.13;
  - first MATB run easy/medium/difficult = 9/11/7 or 9/8/10 in our 27 subject-sessions.

  **Conclusion:** run order is not a confound across subjects.
- **Interrupted sessions** (`interrupted = 1`): subject 2 S1, 5 S2, 8 S1, 9 S1. The notebook doesn't say which task was interrupted.
- **"Difficult" differs in more than workload.** It adds the communication subtask (auditory radio messages) and a harder tracking task, so the classes also differ in sensory input. This is inherent to MATB: say so in the report; it can't be removed.

### Runs to do (in order)
Use the LSSO/LSSO setting (pc 0.5, pm 1/P, μ 100). Leaving out `--pm` gives 1/P in `run_nsga2`. For each step, do the 3-class version first, then `--conditions easy diff`.
- [ ] Classifiers at G 10 (seed 0): `uv run python experiments/run_nsga2.py --target difficulty --cv lsso --inner-cv lsso --inner-folds 3 --pc 0.5 --pop 100 --gen 10 --classifier lda` (then `svm`, `mlp`; MLP is slow).
- [ ] Final runs: the same with `--gen 100 --seed 0` … `--seed 4`, plus `--cv final --gen 100` (the subset to deploy; its accuracy is optimistic).
- [ ] Baselines: `--cv baselines` (feature groups and random subsets, LOSO).
- [ ] Outliers: `uv run python experiments/compare_outliers.py --dataset cog_bci --parts A B C --target difficulty --inner-cv lsso --inner-folds 3 --pc 0.5 --pm 0 --gen 10`. Its defaults are pc 0.7 / pm 0.5; `--pm 0` means 1/P.
- [ ] Sparse LR: `uv run python experiments/sparse_lr_baseline.py --target difficulty`, after the LDA G 10 run, which it compares against by default.
- [ ] Optional grid: `grid_search.py --target difficulty ... --pm 1/P 0.3 0.5 0.7`, or reuse pc 0.5 / pm 1/P (chosen for the session target; say so in the report).

### Report
- [ ] Rewrite Introduction, Objectives and Results around difficulty (workload) decoding across subjects.
- [ ] Keep S1 vs S3 + PVT as the **session-confound analysis**: the motivation for cross-subject validation and a methodological result.
- [ ] Don't claim the post-detrending 0.67 is proficiency.
- [ ] Don't claim tracking error falls from S1 to S3 unless it is checked.
- [ ] Mention the run-order check, the `within` inflation and the auditory subtask.

### Session target (S1 vs S3): status of finished results
- **Final LDA runs** (LSSO/LSSO, G 100, 5 seeds): held-out BA at the knee 0.738 ± 0.014 (median 8 features) vs 0.725 all features. Hypervolume levels off after about generation 50. Final all-subject knee: 7 features, abs temporal β in every front subset. In the report: `sec:final`.
- **Classifiers** (G 10, seed 0): knee BA LDA 0.763, SVM 0.768, MLP 0.753; all 52 features 0.733 / 0.745 / 0.687. The SVM does not reduce the session effect (`results/day_confound_cross/classifier_comparison/`).
- **Sparse LR:** NSGA-II 0.763 vs L1 0.707–0.719 at the knee (`results/sparse_lr/`).
- **Outliers** (LSSO/LSSO, 5 seeds): removal changes knee BA by ≤ 0.004; Mahalanobis flags about 2%, equal in S1 and S3 (`results/outliers/cog_bci/`).

---

## Earlier entries (session target)

**2026-11-24: classifier comparison under LSSO/LSSO (pc 0.5, pm 1/P, pop 100, gen 10):**
- [ ] `run_nsga2.py --cv lsso --inner-cv lsso --inner-folds 3 --pc 0.5 --pop 100 --gen 10 --classifier lda|svm|mlp`: held-out BA at the per-fold knee per classifier.
- [ ] `day_confound_cross.py --classifier lda|svm|mlp` (same settings, `--out results/day_confound_cross/lsso_lsso_<clf>`), then `compare_classifier_day_effects.py --runs lda=... svm=... mlp=...`. The question is whether SVM or MLP relies less on the shared session effect than LDA: lower PVT BA and MATB→PVT transfer at the same MATB BA.
- Note: `day_confound_cross.py`'s default `--pc` is still 0.7. Pass `--pc 0.5` for the LSSO/LSSO setting.
- **Done:** LDA vs SVM day effect (`classifier_comparison/`). The SVM does not reduce it: PVT BA 0.66 vs 0.62, MATB→PVT 0.72 vs 0.69 at the knee, margin 0 vs 0.04, nothing significant. MLP skipped (too slow).
- **Done:** `sparse_lr_baseline.py`, NSGA-II vs L1 logistic regression (`results/sparse_lr/`). Held-out BA at the knee: NSGA-II 0.763 (median 9 features), L1 + LDA 0.707 and L1-LR 0.719 (median 3 features), all 52 features 0.725 (mean over folds). L1 knees are smaller but no better than all features; in one fold the L1 knee kept 38 features.

**2026-11-19: options against the shared day effect (`--rel-power`, `--pvt-detrend`):**
- **`--rel-power`:** 24 relative band powers, no frontal gamma, no absolute power, no ECG. Available in run_nsga2, grid_search and both day-confound scripts.
- **`--pvt-detrend`:** per split, the PVT session-1-vs-3 **mean shift** of the training subjects is projected out of the MATB features. Available in run_nsga2, grid_search (cross-subject cv) and day_confound_cross.
  - **Tried first:** removing the PVT **LDA weight** direction instead. It made the MATB/PVT cosine ≈ 0, but MATB→PVT transfer stayed at about 0.70. The LDA weight is the shift reshaped by the feature covariance, so most of the shift remained. Hence the mean shift.
- **Small test** (5 subjects, 2 folds, tiny search; not evidence): with all features, `--pvt-detrend` moves MATB→PVT transfer 0.70 → 0.56, the same-fold MATB/PVT cosine 0.42 → −0.09, and MATB S1–S3 0.74 → 0.68. With `--rel-power`, within-subject S1–S3 BA drops from about 0.96 to 0.81 (3 subjects).
- [ ] Full runs on 9 subjects:
  - `day_confound_cross.py --pvt-detrend` and `--rel-power` (each in its own `--out`);
  - `day_confound_check.py --rel-power`;
  - grid / `run_nsga2` with the options if they help.

  Then update the report.

**2026-11-19: unbiased knee for the outer-CV schemes:**
- **Old rule:** `run_nsga2 --cv lsso/loso` picked the knee from the **held-out** BA, averaged per k over only the folds whose front had that k. That is choosing on test data, often from one fold, so `outer_cv_ba_knee` read 0.80–0.88 against 0.733 for all 52 features.
- **New rule (`run_nsga2.outer_knee_summary`):** each fold's knee is chosen on its selection subjects (smallest k within 0.01 of the fold's best `selection_ba`).
  - **Reported value:** `knee_holdout_ba`, the mean held-out BA of the fold knees. `knee_k` is the median of the fold knees.
  - **Outputs:** `outer_cv_knees.csv` per run.
  - **The `cv` table** is now a step curve (each fold's best subset with at most k features), so every fold counts at every k.
- **`grid_search.py`:**
  - `outer_cv_ba_knee` is the new value, and there is a new `knee_k_folds` column;
  - `cv_holdout_max` was dropped;
  - `--resummarise DIR` rebuilds existing summaries from the saved runs, keeping `grid_summary_old.csv`.
  - `load_run` recomputes the knee for old runs too.
- **Effect on the lsso_loso grid** (checked on a copy): `outer_cv_ba_knee` is now 0.66–0.78 (median 0.75); for pop 100, pc 0.7, pm 1/P, 0.772 with fold knees 6/4/8/6/9.
  - **Size confound:** by the mean over the grid, pm 1/P is now *lowest* at the knee (0.73 vs 0.75–0.76). Its knees are much smaller (about 6 vs 13–20 features), so knee BA mixes accuracy and size.
  - **Compare settings by:** hypervolume, `cv_holdout_mean`, or BA at a fixed k.
- [x] Grids resummarised (`grid_summary_old.csv` kept) and the notebook heatmaps redrawn.
- **Settings chosen per scheme (2026-11-19), the best cell at pop 100, gen 10:**
  - within: pc 0.5, pm 1/P (best within BA 0.971; within gives no tuning signal anyway).
  - lsso_lsso: pc 0.5, pm 1/P (knee BA 0.763, fold knees 9/10/10/6/8, hypervolume 0.78).
  - lsso_loso: pc 0.7, pm 0.5 (knee BA 0.776, but fold knees 19/20/20/20/20 and hypervolume 0.75). pm 1/P with pc 0.7 gives 0.772 with knees 6/4/8/6/9 and hypervolume 0.78.
  - [ ] Decide whether to use pm 1/P for lsso_loso too: about a third as many features for 0.4 points. The report has a TODO for this.
- [x] Report updated:
  - the grid subsection now shows the lsso_loso / lsso_lsso **knee** heatmap (`heatmap_pc_pm_lsso_loso_lsso_lsso.png`) and states the per-scheme settings;
  - the 4-scheme heatmap (scored by held-out BA averaged over all front sizes) is in Appendix A (`fig:grid_heatmap_app`);
  - the NSGA-II subsection lists pc / pm per scheme.
- [x] `fig:grid_fronts` redrawn with each scheme's chosen setting (`front_comparison_pop100_gen10_chosen_settings.png`; the final search uses the LSSO/LOSO setting).
  - In `notebooks/analysis.ipynb`, `plot_front_comparison` now takes `settings={grid: (pc, pm)}`.
  - **Observation:** below 12 features the pm 0.5 fronts (LSSO/LOSO, final) stay at 72–74%, while the pm 1/P LSSO/LSSO front reaches 77% with 3 features. Another argument for pm 1/P in LSSO/LOSO.

**2026-11-18 additions:**
- **New scripts:** `experiments/day_confound_check.py` (within subject) and `experiments/day_confound_cross.py` (cross-subject, LSSO outer folds). The findings are in section 5b, "Day-confound checks".
- **Report:** `report/report.tex` gains Methods › Grid search, with the subsubsection "Session effects in within- and cross-subject evaluation" (`sec:dayeffect`, table `tab:dayeffect`, figures `fig:day_within` / `fig:day_cross`).
  - The session-2 plots go to an appendix later.
  - All numbers are from 9 subjects; update them after downloading more.
- **Plotting:** `session2_check.plot_shares` takes an optional `subtitle`. The `day_confound_check` plot functions take optional `feature_sets` and captions.

**2026-11-17 changes (affect existing workflows):**
- **`run_nsga2.py --cv` modes each do one job.**
  - `lsso` / `loso` run **only the outer folds**. They no longer include the final all-subject search or the random-subset baselines.
  - In those runs the knee comes from the mean held-out BA (smallest k within 1 point of the best). `knee_features` is None, because each fold has its own subsets, and there is no `pareto_front_final.csv`.
  - `final` runs only the all-subject search, without baselines.
  - The new `baselines` mode runs random subsets of every size k = 1..P-1 (`--baseline-reps`, default 30) plus the fixed groups, with LOSO over all subjects, and no NSGA-II.
  - Verified on a small run: the `final` front and the outer fronts are identical to the old combined run's.
- **`grid_search.py`:**
  - Combinations now run in parallel, `--workers` at a time with one core each (`--parallel runs` keeps the old way). Results are identical.
  - With `--cv lsso` the grid's `knee_k` / `outer_cv_ba_knee` come from the outer folds, and the `final_*` columns are NaN.
  - `--cv baselines` is rejected; run it once with `run_nsga2.py`.

**2026-11-10 changes:**
- The cog_bci loader and epochs were reworked:
  - `load_cog_bci(task="matb"|"pvt", conditions=...)` returns one joined MATB array plus a per-sample `trials` table, or the PVT run with per-trial RTs;
  - `load_cog_bci_trials` loads many sessions without the EEG;
  - `cog_bci_epochs(task, conditions, sessions, labels)` and `prepare_cog_bci(task, conditions, sessions)` take the same options;
  - the PVT control is available as `cog_bci_pvt`.
- `prepare` **no longer returns train/test splits**. It returns `features`, `meta`, `subjects`, `flags` and the like. `build_splits` is kept but unused, because `compare_outliers.py` imports it.
- **`run_nsga2.py` and `benchmark_classifiers.py` will raise a KeyError on `data["splits"]` until section 0 is done.**

---

## 0. Cross-subject validation: LOSO and LSSO (next)
Replace the within-subject splits (first half → second half of each run, or session 1 ↔ 2) with
**leave-one-subject-out (LOSO)** and **leave-several-subjects-out (LSSO)** validation.

### Why: advantages over the within-subject approach
- **Day effects can't help the classifier.** Cap placement, electrode impedance, arousal and task order shift the
  features of each session in a direction specific to that person. A within-subject classifier learns each
  person's own "S1 vs S3 signature". Across subjects, only an S1→S3 change that **goes the same way in everyone**
  can be classified, which is what a learning effect should look like.
  - **Evidence (2026-11-10, 3 subjects, LDA, all 52 features):** within-subject, S1 vs S3 gives BA 0.96–0.99 on MATB and 0.94–1.00 on the **PVT control** (no learning).
  - LOSO with plain LDA gives MATB 0.48, MATB difficult-only 0.59 and PVT 0.49.
  - LOSO with the project's shrinkage LDA (`utils.data_splits.loso_splits`, held-out sub-01 / 02 / 03) gives:
    - MATB 0.57 / 0.87 / 0.71 (mean 0.72);
    - MATB difficult-only 0.73 / 0.95 / 0.55 (mean 0.74);
    - PVT 0.48 / 0.63 / 0.23 (mean 0.44).
  - With regularisation, MATB stays above chance across subjects while the PVT doesn't. That's the pattern a learning effect would give, but it's 3 subjects.
  - So the within-subject result is almost entirely day signature.
- **No leakage between neighbouring epochs.** Today's train and test sets are halves of the *same* recording, so
  slow signal drift, gel and impedance changes, and the session's noise level are shared between them. A different
  person shares none of it.
- **It answers the project's question.** The question is which few physiological features identify a learning state *in a new person*. Under LOSO / LSSO the held-out subject needs **no labelled calibration session**. Today's outer CV still trains each held-out subject's classifier on its own labels (see section 6).
- **The PVT control becomes conclusive.** Under cross-subject validation, MATB above chance with the PVT at chance points to a change specific to MATB and shared across people, i.e. learning, rather than the day.
- **LOSO vs LSSO:**
  - **LOSO** trains on N−1 subjects. It uses the most training data per fold and is the standard for small N.
  - **LSSO** (k folds of subjects, e.g. 5) needs fewer fits, which makes the NSGA-II fitness cheaper. With many subjects its estimate varies less, and it tests generalisation from less training data. Use LOSO for small N and LSSO when N is large or the fitness cost matters.

### Design
- **Splitters: done (2026-11-10), in `utils/data_splits.py`.** `loso_splits(data, subjects=None)` and `lsso_splits(data, n_folds=5, subjects=None, seed=0)` take a `prepare()` result and return `{key: [(X_tr, y_tr, X_te, y_te)]}`.
  - The key is the held-out subject for LOSO, or the fold index for LSSO. `lsso_folds(subjects, n_folds, seed)` tells which subjects each fold holds out.
  - Built from `loso_folds` / `lsso_folds` + `subject_splits`. Passing `subjects=` restricts the splits to those subjects (needed for the inner NSGA-II folds).
  - Train = all epochs of the training subjects, with outlier-flagged epochs dropped from the **train side only**.
  - Test = all epochs of the held-out subjects.
  - The dict shape is the same as before, so `utils.evaluation.score_splits` is unchanged. The key is the held-out subject for LOSO, or the fold id for LSSO.
  - Folds are class-balanced automatically, because every subject contributes both sessions.
- **NSGA-II (`experiments/run_nsga2.py`), nested:**
  - **Outer:** LSSO over subjects, e.g. 5 folds. Held-out subjects are never used for feature selection **or** for classifier training. This gives an unbiased held-out BA per Pareto subset.
  - **Inner fitness:** LOSO for small N, or LSSO for large N (cheaper), computed on the selection subjects only.
  - **Final run** on all subjects gives the reported subsets. Quote the outer numbers.
  - Splits are built from `prepare`'s output (`features`, `meta`, `flags`, `subjects`), replacing `data["splits"]`.
- **`experiments/benchmark_classifiers.py`:** use the same outer folds. Tune on the selection subjects and test on the held-out subjects.
- **Normalisation:** z-scoring per subject uses the held-out subject's *unlabelled* data from both sessions. That's transductive and slightly optimistic. Report it, and add a stricter option: z-score each subject on its first session or resting state only (`RS_Beg_*`, which needs a loader), or on the training subjects' statistics.
- **Significance:** with few subjects, test BA against chance with a **subject-level permutation test** (swap each subject's S1/S3 labels at random). Report the BA of each subject, not only the mean.
- **Runs** (all through `prepare_cog_bci`):
  - MATB all levels;
  - MATB difficult only (`conditions="diff"`): the clearest behavioural learning, with 11–20% less error in every subject;
  - the PVT control (`task="pvt"`).

### Checklist
- [ ] **Download more cog_bci subjects first** (29 exist, 3 are on disk). Cross-subject results with 3 subjects are anecdotal.
- [x] Implement `subject_splits`, with checks: no subject is in both train and test, and flagged epochs are removed from train only. Done in `utils/data_splits.py`. A training set missing a test class also raises an error.
- [x] Port `run_nsga2.py` (done 2026-11-10):
  - nested cross-subject CV (`--cv lsso|loso --n-folds`, `--inner-cv loso|lsso --inner-folds`);
  - `--outliers none|knn|mahalanobis|both` (both = union);
  - cog_bci options `--task --conditions --sessions --all-epochs`;
  - `--classifier-params` / `--detector-params` (JSON).
  - Results go to `results/nsga2/<key-value run name>/` with `config.json`; workers share one feature matrix plus index splits.
  - Smoke tests pass on 3 subjects (MATB diff with LSSO3/LOSO and outliers both; PVT with LOSO/LOSO).
- [ ] **(Undecided) Port `benchmark_classifiers.py` (Stage 4, classifier comparison) to the cross-subject splits.**
  - **What it does:** for each NSGA-II run (the "selector") and each outer fold, it:
    - takes the `all`, `min_error` and `sparse` subsets from that fold's Pareto front;
    - tunes each classifier's grid on the selection subjects;
    - tests on the held-out subjects (per-subject BA, sensitivity/specificity, confusion matrix, fit time);
    - then writes the summary, Wilcoxon + Holm tests, Markdown/LaTeX tables and figures.
  - **Why it's broken now:** it looks for `results/nsga2/<dataset>/<outliers>/<clf>_seed<seed>`, rebuilds the data with `prepare(dataset)` (no cog_bci task, levels or sessions) and scores `data["splits"]`, which no longer exists.
  - **What the port would change:**

    | | today | after the port |
    |---|---|---|
    | finding runs | builds the old path | `--runs DIR ...`; settings read from each run's `config.json` |
    | data | `prepare(dataset)` | rebuilt from the run's config (same task, levels, sessions, outliers) |
    | tuning | each subject's own half → half splits | the inner CV on the selection subjects (the same criterion as the NSGA-II fitness) |
    | testing | each held-out subject trained on its own labelled half (calibration) | trained on all selection subjects, tested on each unseen subject (no calibration) |
    | output | `results/benchmark/<dataset>/<outliers>/` | a self-describing name: `results/benchmark/selectors-…_<data/cv parts>/` |
  - **What it means:** the benchmark BA becomes a true cross-subject accuracy, comparable with `outer_cv_ba`. The old numbers meant "a new person plus one labelled calibration session", which the day effect inflates.
  - **Work involved:**
    - reuse refactors in `run_nsga2.py` (`run_parts`, `prepare_from_config`, `build_split_sets`);
    - `score_index_splits(detail=True)`;
    - checks that all combined runs share the same data settings, folds and features;
    - later, the new benchmark folder layout in `make_figures.py`.
  - **Caveat:** with 3 subjects the Wilcoxon statistics are only a smoke test.
  - **Alternatives if it's not ported:**
    - report only `run_nsga2`'s outer-CV numbers per classifier (one NSGA-II run per classifier as selector, via `--classifier`); or
    - drop the separate Stage 4 tuning from the report.
- [ ] `compare_outliers.py` part C passes `data` with old splits into `run()`. Pass the outlier track via `outliers=` instead (`run` builds its own splits now).
- [ ] `session2_check.py`: its default NSGA-II path (`results/nsga2/cog_bci/none/<clf>_seed0`) no longer exists. Pass `--nsga2-run <new run folder>`.
- [ ] Before NSGA-II, make a quick LDA LOSO baseline table (all features) for MATB, MATB difficult and PVT.
- [ ] Choose the inner scheme (LOSO vs LSSO) from the fitness cost at the final number of subjects.
- [ ] Decide whether `build_splits` (within-subject) stays as a secondary analysis or is deleted (`compare_outliers.py` still imports it).

---

## 1. Run the outlier-detection comparison (next), for both datasets
- [ ] Parts A and B, detection statistics and synthetic artifact injection. These take a few minutes per dataset:
  `uv run python experiments/compare_outliers.py --dataset <neuroergonomics|smartphone_interaction> --parts A B`
- [ ] Parts C and D: 4 tracks (none, mahalanobis_beta, mahalanobis_chi2, knn_top5) × 5 seeds,
  pop 100, gen 100. That's about 1 hour per dataset on 20 cores (smartphone has 23 subjects,
  so somewhat longer); run it in the background on fewer cores:
  `uv run python experiments/compare_outliers.py --dataset <...> --parts C D`
- Outputs go to `results/outliers/<dataset>/`.
- [ ] Check `C_nsga2/hypervolume.csv`. If the final-run hypervolume still rises at gen 100, rerun with `--gen 200`.
- [ ] Interpret the results for the report:
  - Does outlier removal move the outer-CV front (higher BA at the same k, larger hypervolume)?
  - Where do the detectors agree and disagree (`A_detection/agreement.csv`, `d2_vs_Ok.png`)?
  - Which detector catches which artifact type (`B_injection/`)?
  - Is the knee subset more separable than all 50 features on held-out data (`D_dimensionality/`)?
  - Check whether flag rates differ by workload class (`A_detection/flag_rates.csv`). If so, artifacts may be confounded with workload: NSGA-II could be selecting artifact-driven features.
  - **smartphone_interaction: likely artifact confound.** In a 6-subject test run, phone vs video reached BA ≈ 0.96–0.98, and the most selected features were **gamma** (occipital, temporal, frontal). Holding and using a phone involves muscle activity and eye or head movement, so gamma may reflect EMG and movement rather than brain activity. Check this, e.g. by comparing EEG-only and physio-only baselines, by checking whether knees without gamma features still separate the conditions, and by using the outlier tracks.

## 2. Small fixes (deferred)
- [ ] **`.gitignore`:** the patterns `data/` and `datasets/` match any folder with those names, so `papers/datasets/smartphone_interaction.pdf` is ignored. Anchor them to the root as `/data/` and `/datasets/`.
- [ ] **Rename `neuroergonomics_val` → `neuroergonomics`** in `datasets_link.yaml`, `utils/dataloader.py` (`DATA_DIR`) and the README. Zenodo 5055046 is **version 2 of the full dataset**, not a validation split. 4917218 (`neuroergonomics_train`) is version 1: rename it to something like `neuroergonomics_v1` or remove it.
- [ ] **Clean up merged branches:** local `reconcile_main` and `dataloading_processing`, the remote `origin/dataloading_processing`, and `stash@{0}` (an old WIP stash). All of them are fully merged into `main`.
- [ ] **Commit** the smartphone / dataset-generic work: changes to `utils/data_preparation.py`, `utils/features.py`, `utils/preprocessing.py`, `utils/plotting/plotting.py`, `experiments/run_nsga2.py`, `experiments/compare_outliers.py`, `README.md` and `next_steps.md`.

## 3. Session 3 as a true held-out test
- [ ] Check `datasets/neuroergonomics_val/estimation_results_session3.csv` (447 rows, columns `epochID,prediction`, one row per session-3 test epoch) against `documentation_pBCI_hackathon.pdf`. Are these the **true labels** or an example submission?
- [ ] If they are true labels, add a session-3 test split to `prepare_neuroergonomics`. It's never used for feature selection, so it is the cleanest test for the classifier benchmark (see 4).

## 4. Classifier phase (implemented 2026-11-05; full runs pending)
- **Done:**
  - `utils/classifiers.py` registry: LDA, MLP, SVM and RBF network, each with defaults, a grid and an NSGA-II budget;
  - `utils.evaluation.score_splits`;
  - `run_nsga2.py --classifier`;
  - `experiments/benchmark_classifiers.py`: nested tuning on outer-fold selection subjects, tested on held-out subjects, Wilcoxon + Holm;
  - `utils/plotting/comparison_plots.py` and `experiments/make_figures.py`.
- **Checks:**
  - `--classifier lda` reproduces the earlier LDA results exactly;
  - smoke runs pass for every classifier on both datasets.
- **Cost per fit+predict on one 447×50 split:** LDA ≈ 2 ms, SVM ≈ 7 ms, RBF ≈ 22 ms, MLP ≈ 160 ms.
- [ ] Full NSGA-II runs per classifier and dataset, then `benchmark_classifiers.py --selectors lda mlp svm rbf`, then `make_figures.py`.
- Keep in mind:
  - wrapper subsets are classifier-specific, so compare classifiers by held-out (outer-CV) BA, as the benchmark does;
  - inside NSGA-II the classifiers use fixed defaults (SVM γ = "scale", which adapts to subset size); only the benchmark tunes.

## 5. smartphone_interaction dataset (done; open items)
- **Done:** `prepare_smartphone_interaction` / `smartphone_epochs` in `utils/data_preparation.py`.
  - EEG: 50 Hz notch, 1–40 Hz band-pass, bad channels found per subject and left out of the region averages, average reference (Cz included), 250 Hz, 2-s epochs (300 + 150 per subject).
  - Physio: `gsr_scl`, `gsr_scr_rate`, `ppg_hr` and `ppg_rmssd` from 20-s windows clipped to each half.
  - No ±300 µV rejection, as decided: the outlier tracks handle that.
  - Labels: smartphone_use = 0, video_viewing = 1. Splits: first half → second half and back.
- [ ] Full runs on all 23 subjects (`run_nsga2.py --dataset smartphone_interaction` and `compare_outliers.py --dataset smartphone_interaction`). Note that preparation takes about 10 s per subject.
- [ ] Report the bad channels per subject: `prepare(..., verbose=True)`, or `bad_channels` in the returned dict.
- [ ] Optional: an eye-tracking loader (Tobii, about 50 Hz, aligned through the TTL `sig` rows) if gaze or pupil features are wanted. Physio features are carried through the `extra` DataFrame of an epoch source, so new modalities plug in the same way.

## 5b. cog_bci dataset: motor-learning state (added 2026-11-09; now 3 subjects on disk)
- **Done:** `utils.dataloader.load_cog_bci` / `load_cog_bci_behavior` and `utils.data_preparation.cog_bci_epochs` / `prepare_cog_bci`.
  - **Labels:** session 1 = novice (0), session 3 = proficient (1), a week of practice apart. Session 2 is not used for training.
  - **EEG (raw 500 Hz):** 50 Hz notch, then 1–40 Hz band-pass, then 250 Hz.
    - Bad channels are the union over S1 and S3, so both classes use the same channels. They're always Fp/AF, from blinks, since there's no ICA.
    - Average reference, then 2-s epochs: 149 per MATB level, 447 per session.
  - **Features:** 50 EEG features plus `ecg_hr` and `ecg_rmssd` (20-s windows inside each half), z-scored **per subject**. Per-session z-scoring would erase the classes.
  - **Splits:** first half of each MATB run → second half, and back.
  - `meta.tracking_error` is the per-epoch joystick error, for validating the labels only (it is never a feature). Mean on Diff: 4.02 in S1 → 2.89 in S3.
- **Short run (6 subjects, pop 12, gen 3):** all 52 features give BA 0.95; ECG alone gives 0.77.
- **Session-2 check: done (`experiments/session2_check.py`, results in `results/session2/<classifier>/`).**
  - **Result (6 subjects, LDA):** held-out S1-vs-S3 BA is 0.95. S2 is called proficient in 39% of epochs on average, but that average hides an all-or-nothing split:
    - subjects 1, 5 and 6 look like S1 (0–5%);
    - subjects 2 and 4 look like S3 (97–98%);
    - only subject 3 is in between (30%).
  - Where S2 lands does **not** follow tracking performance: Spearman ρ = −0.09 over subjects and 0.16 over subject × level. EEG only, ECG only and the NSGA-II knee give the same picture.
  - **Interpretation:** each session is classified as a whole, which is the signature of a session/day effect, not a graded skill state. The S1-vs-S3 BA should not be reported as "motor-learning state" without this caveat.
  - **2026-11-10 (3 subjects, LDA, all features), confirming the day effect:**
    - the PVT control (no learning) separates S1 vs S3 within-subject as well as MATB does (0.94–1.00 vs 0.96–0.99);
    - subtracting the same-day PVT mean from the MATB features barely changes this;
    - leave-one-subject-out: plain LDA drops to chance (MATB 0.48, PVT 0.49); shrinkage LDA keeps MATB at 0.72 mean, with PVT at 0.44 (see section 0).
    - This is why validation moves to cross-subject (section 0).
  - [ ] Repeat with more subjects, which gives more power for ρ.
  - [ ] Try features robust to day effects: relative power only, or per-session z-scoring of the EEG with the label carried by the difference *between* levels. Or reframe the task (for example, the Diff−Easy contrast per session).
  - [ ] Discuss with the instructor/team before building the report on S1 vs S3.
- **Option 3: easy vs difficult within each session. Done (`experiments/workload_by_session.py`, results in `results/workload_by_session/<classifier>/`).**
  - Both classes come from the same day, so day offsets cancel. Learning = how the workload contrast changes from S1 to S3.
  - **Result (6 subjects, LDA):**
    - Easy vs difficult is classified well in every session: BA 0.92 / 0.94 / 0.90 (all features).
    - The separation does not shrink consistently: held-out d′ is 3.25 / 4.08 / 3.33, Friedman p = 0.31.
    - The workload effect size (mean |Cohen's d| over all features) does fall, 0.85 → 0.78 → 0.66, but only in 4 of 6 subjects. It rises in subjects 2 and 5. Wilcoxon S1 vs S3 p = 0.31.
    - Neither change follows each subject's tracking improvement (ρ ≈ 0.1).
    - ECG: the heart-rate workload effect peaks in S2 (Friedman p = 0.04), so it isn't monotonic.
  - **Reading:** a consistent workload signature (good for classification), with a weak, non-significant trend toward a smaller contrast after practice. 6 subjects is too few to test it.
  - **Caveats:**
    - The fading effects are mostly temporal/central β–γ, which are EMG-prone. Less muscle tension with practice is plausible, but it's not "neural" efficiency.
    - Rank features on all sessions (done), not on S1 alone, which would bias toward a decline.
  - [ ] More subjects, as for the session-2 check.
  - [ ] Optional: register `cog_bci` easy-vs-difficult per session as an NSGA-II dataset (splits keyed by subject-session), to compare the selected features across sessions.
- **Day-confound checks (2026-11-18, 9 subjects, LDA). Done (`experiments/day_confound_check.py` → `results/day_confound/`; `experiments/day_confound_cross.py` → `results/day_confound_cross/lsso_loso_pc0.7_pm0.5/` and `results/day_confound_cross/lsso_lsso_pc0.5/`). Rerun 2026-11-19 with each scheme's chosen setting; the all-52 numbers did not change.**
  - **Setup:**
    - MATB and the PVT control, sessions 1–3, features z-scored per subject over all three sessions.
    - Two feature sets: all 52, and NSGA-II knee subsets (pop 100, gen 10; pc 0.5 / pm 1/P within subject and for inner LSSO-3, pc 0.7 / pm 0.5 for inner LOSO). Within subject there is one search per subject × task × pair of sessions; cross-subject, one per task × pair × outer fold, on the selection subjects only.
    - Cross-subject uses the same LSSO-5 outer folds (seed 0) as the lsso grids: held out 5 6 / 3 7 / 4 9 / 1 8 / 2.
  - **Within subject: a person-specific day signature, not proficiency.**
    - **Any two days separate:** S1–S2 / S2–S3 / S1–S3 BA are 0.96 / 0.95 / 0.95 on MATB and 0.92 / 0.92 / 0.97 on the PVT. MATB S1–S3 is not above the adjacent pairs (p = 0.82), and MATB ≈ PVT (0.95 vs 0.97, p = 0.57).
    - **On the PVT, S1–S3 is the easiest pair** (p = 0.004), with nothing to learn. A bigger gap between days alone makes recordings more different, so "S1–S3 > adjacent" is not proof of learning by itself.
    - **Transfer to other subjects:** 0.58 on average, 38% of subject pairs below 0.5. Each classifier is stable across its own halves (cosine 0.86 MATB / 0.75 PVT), but the weights of different subjects are unrelated (0.11 / 0.07; knee 0.07 / 0.00; knee halves 0.96 / 0.93).
    - **Cross-task within a subject:** MATB→PVT 0.90 and PVT→MATB 0.86 (9/9 subjects above 0.5). The MATB vs PVT weight cosine is 0.55 for the same subject vs 0.07 between subjects (p < 0.001), against a 0.80 halves ceiling (knee: transfer 0.88, cosine 0.36 vs 0.04).
    - **Behaviour:** the held-out score does not follow tracking error within a session, ρ = −0.007 (p = 0.55, 81 cells); knee −0.009 (p = 0.45).
  - **Cross-subject: most of the person-specific effect is gone, but a shared session effect remains.**
    - With all 52 features `lsso_loso` and `lsso_lsso` are identical, because they use the same folds and no search.
    - **S1–S3 BA:** MATB 0.70 (p = 0.004; knee 0.75 / 0.73 for inner LOSO / LSSO), PVT 0.62 (p = 0.16; knee 0.66 / 0.63). MATB vs PVT: p = 0.20 with all features, p = 0.16 / 0.43 with the knee, so **not significant** with 9 subjects. The earlier p = 0.02 came from the previous run, whose knee PVT was 0.58.
    - **Adjacent pairs:** MATB S1–S2 / S2–S3 are 0.54 / 0.46 (chance), so S1–S3 beats the adjacent pairs (p = 0.008; knee 0.004). The PVT doesn't with all features (p = 0.20), but does with the inner-LOSO knee (p = 0.03). This is the pattern learning predicts, with the PVT caveat above.
    - **Cross-task:** a MATB classifier trained on other subjects separates the held-out subject's PVT sessions at 0.64 (p = 0.02, 8/9 subjects); PVT→MATB is 0.63. With the knee: MATB→PVT 0.68 / 0.69 (inner LOSO / LSSO). The MATB vs PVT cosine within a fold is 0.38 (chance 0; different folds 0.30, because folds share most training subjects).
    - **Behaviour:** ρ(score, tracking error) is −0.010 (p = 0.45) over all sessions, but there is a small negative correlation in **session 1** (ρ = −0.05, p = 0.02; −0.06, p = 0.006 with the inner-LSSO knee). Over all sessions with that knee, −0.026 (p = 0.04). It's a weak coupling with performance, confined to the novice session.
    - **Session 2 of the held-out subject:** the share called proficient is 0.29 → 0.52 → 0.68 on average. S2 lies in between for only 4/9 subjects (6/9 with the inner-LOSO knee). ρ(neural, behavioural position) is +0.29 (p = 0.54, n = 7); knee +0.54 (n = 7) / +0.89 (n = 6, p = 0.02).
  - **Reading for the report:**
    - Within-subject accuracy can't be used for selection or as a result.
    - The cross-subject MATB accuracy contains a task-specific part (MATB > chance and the PVT not; S1–S3 > adjacent pairs) plus a session effect common to everyone and to both tasks (transfer to the PVT 0.64, cosine 0.38), e.g. habituation.
    - So treat the held-out MATB BA as an **upper bound** on proficiency information and always report it next to the PVT control.
  - [ ] Rerun both scripts after downloading more subjects; the MATB vs PVT differences are underpowered with 9.
  - [x] Session-2 figures moved to report Appendix B (`app:s2`): within (`results/session2/lda`, 6 subjects) and cross-subject (`lsso_loso_pc0.7_pm0.5`).
  - [ ] Rerun `uv run python experiments/session2_check.py` on all 9 subjects and update Appendix B (the within figure is still from 6 subjects, 2026-11-09).
  - [ ] Optional: a ceiling reference for the cross-subject MATB/PVT cosine (MATB fold vs MATB other fold).
  - [ ] Optional: features or a target less sensitive to shared session effects, e.g. the PVT-referenced MATB contrast or the Diff−Easy contrast per session (see option 3).
- **Bad channels and excluded subjects (2026-11-16):**
  - **Criterion** (`utils.preprocessing.find_bad_channels`): per subject-session, on the filtered (50 Hz notch, 1–40 Hz) 250 Hz EEG of the loaded MATB runs. Take each channel's variance over the whole session, then a robust z-score of its log-variance across channels: (log var − median) / (1.4826 · MAD). A channel is bad if |z| > 3 (too noisy or too quiet) or flat. The union over the subject's sessions counts as bad, and bad channels are left out of the region averages and the average reference.
  - **What it flags:** the eye-dominated Fp/AF channels in every subject (blinks), so in practice it's an "artifact-dominated channel" detector, not only a broken-electrode one.
  - **Limits for the report:** one variance per channel per session (it can't see a channel that fails for a few minutes), and the union makes it stricter.
  - **Exclusion rule:** `prepare()` leaves out any subject with a region that has no good channel, because its region features would be NaN, and prints a warning. The excluded subjects are in `data["excluded_subjects"]` and `config.json`.
  - **Subject 14 is excluded:** all 16 frontal channels are flagged. This caused the `grid_search --cv within` crash "Input X contains NaN".
  - `compare_outliers.py`, `session2_check.py` and `workload_by_session.py` skip such subjects the same way.
  - Run folder names don't change because of an automatic exclusion.
- [ ] Download more subjects (29 in total) by widening the pattern in `datasets_link.yaml`. `dl.cog_bci_subjects()` picks them up automatically. Cz exists from subject 10 on and is dropped to keep one montage.
- [ ] Optional: ICA/EOG cleaning, so that Fp/AF can stay in the frontal region.
- [ ] Ask the instructor to approve the dataset and scope change.

## 6. Report notes to remember
- **Outer CV:** subjects are held out *for feature selection only*. A held-out subject's classifier is still trained on its own S1 labels, so `outer_cv_ba` means "features transfer to a new person given one labelled calibration session". Quote `outer_cv_ba`, not the final-run `ba`, which is optimistic.
  - **Under the cross-subject scheme (section 0)** the held-out subjects are also excluded from classifier training. There is no calibration session, so `outer_cv_ba` then means "features *and* classifier transfer to a new person". Say which scheme a number comes from.
- **Outliers and NSGA-II:** NSGA-II does not "ignore" bad epochs. Artifacts affect specific features (blinks → frontal delta, muscle → temporal gamma) and distort the LDA fit, so their effect depends on the subset. That's the motivation for the track comparison.
- **Mahalanobis threshold:** the χ² rule under-flags when μ and Σ are estimated in-sample. That's about 3.8% instead of 5% at n = 450, P = 50. The exact Beta threshold (Gnanadesikan & Kettenring, 1972) is the default. The classical μ and Σ are also pulled by outliers (masking), which is a limitation.
- **k-NN rule:** the plan's Oₖ > 1 flags about 50–80% of epochs, so it is only suitable for "review". The rejection track uses the top 5% of Oₖ. k-NN misses clusters of similar outliers, which are each other's neighbours.
- **Projections:** fit on training data and project the **held-out** session. Training-data projections always favour more features. Report both held-out 2-D BA and Fisher ratio, because they can disagree.
- **Data facts:** MATB epochs are 2 s at 250 Hz and **don't overlap**. There are 149 epochs per condition, 447 per session, and session 3 has 447 test epochs.

## 7. Differences from `MECE694_UPDATED_PROJECT_PLAN.pdf` (check before writing the report)
- The plan describes motor-learning classes (novice vs proficient, 2 classes) and 11 multimodal features (EEG + PPG + GSR + eye tracking). The repo does **MATB workload, easy / medium / difficult (3 classes)**, with **50 EEG region × band features**: the MATB data provides EEG only.
- The plan's NSGA-II fitness is "3-fold stratified CV". The repo uses **per-subject cross-session BA** (S1↔S2) with an outer 3-fold CV over subjects.
- The plan's NSGA-II settings are pop 40, gen 50, single-point crossover with probability 0.8. The repo uses pop 100, gen 100–200, uniform crossover with probability 0.9.
- The plan's evaluation is "stratified 5-fold CV". Decide what the report uses: cross-session, outer-CV subjects, or session 3.
- The plan has outlier detection and dimensionality reduction as pipeline stages. They're now **analyses**, with outlier tracks compared and DR used as a before/after-NSGA-II sanity check, as agreed.
