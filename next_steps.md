# Next steps

Open work for the MECE694 project, as of 2026-11-02. Done so far: data loading for both
datasets, NSGA-II (`experiments/run_nsga2.py`), the outlier detectors (`preprocessing.py`),
outlier tracks with a fixed test set (`data_preparation.py`, `--outliers`), from-scratch
PCA / KPCA / LDA (`dimensionality.py`), the comparison script
(`experiments/compare_outliers.py`), and the **smartphone_interaction** preparation (EEG
preprocessed to match MATB + 4 GSR/PPG features, within-subject half splits). Both
experiment scripts take `--dataset neuroergonomics|smartphone_interaction`.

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
- [ ] **Rename `neuroergonomics_val` → `neuroergonomics`** in `datasets_link.yaml`, `dataloader.py` (`DATA_DIR`) and the README. Zenodo 5055046 is **version 2 of the full dataset**, not a validation split. 4917218 (`neuroergonomics_train`) is version 1: rename it to something like `neuroergonomics_v1` or remove it.
- [ ] **Clean up merged branches:** local `reconcile_main` and `dataloading_processing`, the remote `origin/dataloading_processing`, and `stash@{0}` (an old WIP stash). All of them are fully merged into `main`.
- [ ] **Commit** the smartphone / dataset-generic work: changes to `data_preparation.py`, `features.py`, `preprocessing.py`, `plotting.py`, `experiments/run_nsga2.py`, `experiments/compare_outliers.py`, `README.md` and `next_steps.md`.

## 3. Session 3 as a true held-out test
- [ ] Check `datasets/neuroergonomics_val/estimation_results_session3.csv` (447 rows, columns `epochID,prediction`, one row per session-3 test epoch) against `documentation_pBCI_hackathon.pdf`. Are these the **true labels** or an example submission?
- [ ] If they are true labels, add a session-3 test split to `prepare_neuroergonomics`. It's never used for feature selection, so it is the cleanest test for the classifier benchmark (see 4).

## 4. Classifier phase (implemented 2026-11-05; full runs pending)
- **Done:**
  - `classifiers.py` registry: LDA, MLP, SVM and RBF network, each with defaults, a grid and an NSGA-II budget;
  - `evaluation.score_splits`;
  - `run_nsga2.py --classifier`;
  - `experiments/benchmark_classifiers.py`: nested tuning on outer-fold selection subjects, tested on held-out subjects, Wilcoxon + Holm;
  - `comparison_plots.py` and `experiments/make_figures.py`.
- **Checks:**
  - `--classifier lda` reproduces the earlier LDA results exactly;
  - smoke runs pass for every classifier on both datasets.
- **Cost per fit+predict on one 447×50 split:** LDA ≈ 2 ms, SVM ≈ 7 ms, RBF ≈ 22 ms, MLP ≈ 160 ms.
- [ ] Full NSGA-II runs per classifier and dataset, then `benchmark_classifiers.py --selectors lda mlp svm rbf`, then `make_figures.py`.
- Keep in mind:
  - wrapper subsets are classifier-specific, so compare classifiers by held-out (outer-CV) BA, as the benchmark does;
  - inside NSGA-II the classifiers use fixed defaults (SVM γ = "scale", which adapts to subset size); only the benchmark tunes.

## 5. smartphone_interaction dataset (done; open items)
- **Done:** `prepare_smartphone_interaction` / `smartphone_epochs` in `data_preparation.py`.
  - EEG: 50 Hz notch, 1–40 Hz band-pass, bad channels found per subject and left out of the region averages, average reference (Cz included), 250 Hz, 2-s epochs (300 + 150 per subject).
  - Physio: `gsr_scl`, `gsr_scr_rate`, `ppg_hr` and `ppg_rmssd` from 20-s windows clipped to each half.
  - No ±300 µV rejection, as decided: the outlier tracks handle that.
  - Labels: smartphone_use = 0, video_viewing = 1. Splits: first half → second half and back.
- [ ] Full runs on all 23 subjects (`run_nsga2.py --dataset smartphone_interaction` and `compare_outliers.py --dataset smartphone_interaction`). Note that preparation takes about 10 s per subject.
- [ ] Report the bad channels per subject: `prepare(..., verbose=True)`, or `bad_channels` in the returned dict.
- [ ] Optional: an eye-tracking loader (Tobii, about 50 Hz, aligned through the TTL `sig` rows) if gaze or pupil features are wanted. Physio features are carried through the `extra` DataFrame of an epoch source, so new modalities plug in the same way.

## 5b. cog_bci dataset: motor-learning state (added 2026-11-09; subjects 1-6 on disk)
- **Done:** `dataloader.load_cog_bci` / `load_cog_bci_behavior` and `data_preparation.cog_bci_epochs` / `prepare_cog_bci`.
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
- [ ] Download more subjects (29 in total) by widening the pattern in `datasets_link.yaml`. `dl.cog_bci_subjects()` picks them up automatically. Cz exists from subject 10 on and is dropped to keep one montage.
- [ ] Optional: ICA/EOG cleaning, so that Fp/AF can stay in the frontal region.
- [ ] Ask the instructor to approve the dataset and scope change.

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
