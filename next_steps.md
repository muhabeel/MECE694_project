# Next steps

Open work for the MECE694 project, as of 2026-10-27. Done so far: data loading for both
datasets, NSGA-II (`experiments/run_nsga2.py`), the outlier detectors (`preprocessing.py`),
outlier tracks with a fixed test set (`data_preparation.py`, `--outliers`), from-scratch
PCA / KPCA / LDA (`dimensionality.py`) and the comparison script
(`experiments/compare_outliers.py`, smoke-tested on 3 subjects).

---

## 1. Run the outlier-detection comparison (next)
- [ ] Parts A and B, detection statistics and synthetic artifact injection. These take a few minutes:
  `uv run python experiments/compare_outliers.py --parts A B`
- [ ] Parts C and D: 4 tracks (none, mahalanobis_beta, mahalanobis_chi2, knn_top5) × 5 seeds,
  pop 100, gen 100. That's about 1 hour on 20 cores; run it in the background on fewer cores:
  `uv run python experiments/compare_outliers.py --parts C D`
- [ ] Check `C_nsga2/hypervolume.csv`. If the final-run hypervolume still rises at gen 100, rerun with `--gen 200`.
- [ ] Interpret the results for the report:
  - Does outlier removal move the outer-CV front (higher BA at the same k, larger hypervolume)?
  - Where do the detectors agree and disagree (`A_detection/agreement.csv`, `d2_vs_Ok.png`)?
  - Which detector catches which artifact type (`B_injection/`)?
  - Is the knee subset more separable than all 50 features on held-out data (`D_dimensionality/`)?
  - Check whether flag rates differ by workload class (`A_detection/flag_rates.csv`). If so, artifacts may be confounded with workload: NSGA-II could be selecting artifact-driven features.

## 2. Small fixes (deferred)
- [ ] **`.gitignore`:** the patterns `data/` and `datasets/` match any folder with those names, so `papers/datasets/smartphone_interaction.pdf` is ignored. Anchor them to the root as `/data/` and `/datasets/`.
- [ ] **Rename `neuroergonomics_val` → `neuroergonomics`** in `datasets_link.yaml`, `dataloader.py` (`DATA_DIR`) and the README. Zenodo 5055046 is **version 2 of the full dataset**, not a validation split. 4917218 (`neuroergonomics_train`) is version 1: rename it to something like `neuroergonomics_v1` or remove it.
- [ ] **Clean up merged branches:** local `reconcile_main` and `dataloading_processing`, the remote `origin/dataloading_processing`, and `stash@{0}` (an old WIP stash). All of them are fully merged into `main`.
- [ ] **Commit** the current work: `dimensionality.py`, `experiments/compare_outliers.py` and the changes to `data_preparation.py`, `preprocessing.py`, `plotting.py`, `experiments/run_nsga2.py` and `README.md`.

## 3. Session 3 as a true held-out test
- [ ] Check `datasets/neuroergonomics_val/estimation_results_session3.csv` (447 rows, columns `epochID,prediction`, one row per session-3 test epoch) against `documentation_pBCI_hackathon.pdf`. Are these the **true labels** or an example submission?
- [ ] If they are true labels, add a session-3 test split to `prepare_neuroergonomics`. It's never used for feature selection, so it is the cleanest test for the classifier benchmark (see 4).

## 4. Classifier phase (LDA → SVM, MLP, RBF network)
The user will implement the MLP, RBF network and other classifiers. Notes for when we get there:
- **Where the classifier is:** one line in `subject_scores` in `experiments/run_nsga2.py` (`LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto")`). Anything with `fit`/`predict` can replace it. `algorithms.py` (NSGA-II) needs no change.
- **Proposed implementation:**
  - A module-level registry of presets, e.g. `CLASSIFIERS = {"lda": ..., "svm": ..., "mlp": ..., "rbf": ...}`. Each is a picklable zero-argument factory.
  - `run(..., classifier="lda")` plus `--classifier`. The name is passed to workers via `init_worker` / `_STATE`.
  - Output to `results/nsga2/<dataset>/<outliers>/<classifier>/`.
  - `--classifier lda` must reproduce the current results exactly.
- **Considerations:**
  1. **Cost.** There are 2 fits per subject for every new mask: up to about 10⁶ fits with pop 100 / gen 200. An RBF-kernel SVM is about 5–20× slower than LDA, an MLP about 50–500× slower. Reduce pop/gen or add workers.
  2. **Hyperparameters.** Fix them beforehand; tuning inside the fitness multiplies the cost. The project plan uses a documented manual grid search: MLP h ∈ {5, 10, 20}; SVM C ∈ {0.1, 1, 10}, γ ∈ {0.01, 0.1, 1}; RBF network m ∈ {3, 5, 10} k-means centres, σ = d_max/√(2m), pseudoinverse weights.
  3. **Determinism.** Set `random_state` for MLP and RF. NSGA-II caches the first score it gets for a mask, so noisy scores corrupt the search.
  4. **The selected features are specific to the classifier** (a wrapper method). Compare classifiers by **outer-CV BA**, each with its own NSGA-II search.
  5. **Scaling.** The features are already z-scored per subject-session, so no extra scaler is needed.
- **Pitfall 5: selection bias in the classifier benchmark.** The Pareto subsets were chosen *with LDA* on the *same subjects*, so benchmarking MLP / SVM / RBF on them is optimistic and favours LDA. Benchmark on the outer-CV held-out subjects, or on session 3 if its labels are confirmed (see 3).
- Report BA, sensitivity, specificity and confusion matrices with `metrics.compute_metrics`.

## 5. smartphone_interaction dataset (not started)
- [ ] Add `prepare_smartphone_interaction` to `data_preparation.py` and register it in `DATASETS`.
  - **Task (user's choice):** phone use vs video viewing, **within subject**. Split each condition into an earlier and a later part (train on one, test on the other, both ways).
  - **Data:** raw EEG, so preprocess with `preprocessing.py` first: notch 50 Hz, band-pass, average re-reference, 2-s epochs, ±300 µV rejection. `EEG_Cz` is all zeros (it was the online reference); keep it for average re-referencing. GSR and PPG features are possible too (the "°C" unit in the files is a mislabel).
- [ ] Optional: an eye-tracking loader (Tobii, about 50 Hz, aligned through the TTL `sig` rows) if gaze or pupil features are wanted.

## 6. Report notes to remember
- **Outer CV:** subjects are held out *for feature selection only*. A held-out subject's classifier is still trained on its own S1 labels, so `outer_cv_ba` means "features transfer to a new person given one labelled calibration session". Quote `outer_cv_ba`, not the final-run `ba`, which is optimistic.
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
