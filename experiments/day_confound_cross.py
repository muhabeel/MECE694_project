"""Day-confound checks for the cross-subject schemes (cog_bci): does a classifier trained on
other people separate a new person's sessions by proficiency, or by a day effect that is
shared across people (habituation, less anxiety in later sessions, setup differences)?

day_confound_check.py shows that the within-subject classifier learns each person's own
day differences, which point in a different direction for every person and so cannot be
learned across subjects. A day effect common to everyone can, however, survive cross-subject
validation. These checks use the outer folds of the cross-subject (LSSO) schemes: each
fold's classifier is trained on its selection subjects only and tested on its held-out
subjects (every subject is held out once). Two feature sets:
  all features, and
  NSGA-II outer-fold knee: one NSGA-II per task, pair of sessions and outer fold, on the
                           fold's selection subjects only (inner LOSO fitness, or inner LSSO
                           with --inner-cv lsso; pop 100, gen 10, pc 0.7, pm 1/P: the grid-search
                           setting; knee = smallest subset within 0.01 of the best), so the
                           held-out subjects never influence the selection.

B. Day pairs (MATB and the PVT control). Held-out BA for S1-S2, S2-S3 and S1-S3. Skill
   predicts MATB above chance, MATB above PVT and S1-S3 above the adjacent pairs; a day
   effect shared across people predicts the PVT (nothing to learn) above chance too.
C. Behaviour coupling (MATB). The fold's S1-vs-S3 classifier scores all of the held-out
   subject's epochs (positive = proficient); the score is correlated with tracking error
   within each subject x session x MATB level. Skill predicts rho < 0.
D. Cross-task. The fold's MATB S1-vs-S3 classifier is tested on the held-out subject's PVT
   S1/S3 epochs, and vice versa (knee masks: the training task's). If the MATB classifier
   also separates the PVT days, its "proficiency" signal is a day signal. Similarity of the
   MATB and PVT classifiers of a fold: correlation of their scores on the same held-out
   epochs (any classifier) and, for LDA, the cosine of their weight vectors.

--classifier lda|svm|mlp|rbf (default lda) is used in the NSGA-II fitness and in every check;
scores are decision_function (LDA, SVM) or the log-odds of predict_proba (MLP).
experiments/compare_classifier_day_effects.py compares the runs of several classifiers.
S2. Session 2 position (MATB). Share of the held-out subject's S1, S2, S3 epochs called
   proficient; skill predicts p1 < p2 < p3 and the S2 position following the subject's
   tracking improvement (positions and rho as in session2_check.py).

Features are z-scored per subject over the three sessions (no labels).

Outputs (results/day_confound_cross/):
  fold_knees.csv          task x pair x fold: held-out subjects, knee size, selection BA, features
  day_pairs.csv           task x feature set x pair x held-out subject: BA
  behaviour_coupling.csv  feature set x subject x session x level: Spearman rho(score, tracking error)
  cross_task.csv          feature set x subject x direction: BA (and the own-task held-out BA)
  cross_task_cosine.csv   feature set x MATB fold x PVT fold: cosine of the LDA weights (LDA only)
  cross_task_score_corr.csv  feature set x MATB fold x PVT fold: correlation of the scores
  session2_per_level.csv, session2_per_subject.csv   shares, tracking errors, positions
  summary.txt
  figures/                day_pairs, behaviour_coupling, cross_task, session2_shares,
                          session2_positions (.png/.pdf)

Usage:  python experiments/day_confound_cross.py [--subjects ...] [--workers 20]
                                                 [--pop 100 --gen 10 --pc 0.7 --pm 1/P]
                                                 [--n-folds 5] [--inner-cv loso|lsso --inner-folds 3]
"""
import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import argparse
import multiprocessing as mp
import sys
import time
import warnings
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
for p in (PROJECT_ROOT, PROJECT_ROOT / "experiments"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon
from sklearn.exceptions import ConvergenceWarning

from day_confound_check import (CATEGORICAL, DOUBLE, INK2, MUTED, PAIRS, SESSIONS, TASKS, _fisher_test,
                                _wilcoxon, cosine, finish, line_handle, load_features, pair_label, pm_label, pm_value,
                                plot_coupling, plot_day_pairs, save_figure)
from session2_check import plot_positions, plot_shares, positions, spearman
from utils import dataloader as dl
from utils.algorithms import nsga2, pareto_front
from utils.classifiers import make_classifier
from utils.data_splits import loso_folds, lsso_folds
from utils.data_preparation import select_features
from utils.evaluation import day_direction, project_out
from utils.metrics import balanced_accuracy

RESULTS_DIR = PROJECT_ROOT / "results" / "day_confound_cross"
FEATURE_SETS = ("all features", "NSGA-II outer-fold knee")
KNEE_TOL = 0.01
MIN_CELL = 10


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #
def pair_data(meta, X, pair, key=None, pvt=None):
    """Epochs of the two sessions in `pair`: X, y (1 = later session), subject per row.
    pvt: the PVT pair_data of the same pair; then (--pvt-detrend) every classifier fitted on
    these data first projects its features off the PVT day direction learned on its own
    training subjects."""
    rows = meta.session.isin(pair).to_numpy()
    return {"X": X[rows], "y": (meta.session[rows] == pair[1]).to_numpy().astype(int),
            "subj": meta.subject[rows].to_numpy(), "key": key, "pvt": pvt}


_DIRS = {}


def day_dir(d, train_subjects):
    """PVT day direction for a classifier on `d` trained on `train_subjects` (None without
    --pvt-detrend); learned on those subjects' PVT only, cached per process."""
    p = d.get("pvt")
    if p is None:
        return None
    key = (d["key"], frozenset(np.asarray(train_subjects).tolist()))
    if key not in _DIRS:
        _DIRS[key] = day_direction(p["X"], p["y"], p["subj"], train_subjects)
    return _DIRS[key]


_CLF = {"name": "lda"}        # classifier of every fit (set by run(); copied to the workers)


def fit(d, subjects, mask):
    """The chosen classifier (--classifier, its utils.classifiers defaults) on `subjects` of d;
    with --pvt-detrend on features projected off the day direction of those subjects (kept on
    the classifier as _day_u, applied again at test)."""
    rows = np.isin(d["subj"], subjects)
    u = day_dir(d, subjects)
    with warnings.catch_warnings():         # MLP: max_iter is a fixed budget (as utils.classifiers.fit_predict)
        warnings.simplefilter("ignore", ConvergenceWarning)
        clf = make_classifier(_CLF["name"]).fit(project_out(d["X"][rows], u)[:, mask], d["y"][rows])
    clf._day_u = u
    return clf


def transform(clf, X, mask):
    return project_out(X, getattr(clf, "_day_u", None))[:, mask]


def score(clf, X):
    """Continuous S1-vs-S3 score, positive = later session: decision_function where it exists
    (LDA, SVM), else the log-odds of predict_proba (MLP)."""
    if hasattr(clf, "decision_function"):
        s = np.asarray(clf.decision_function(X), dtype=float)
        return s if s.ndim == 1 else s[:, 1] - s[:, 0]          # RBF network: one output per class
    p = np.clip(clf.predict_proba(X)[:, 1], 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def ba_on(clf, d, subjects, mask):
    rows = np.isin(d["subj"], subjects)
    return balanced_accuracy(d["y"][rows], clf.predict(transform(clf, d["X"][rows], mask)), n_classes=2)


def inner_ba(d, selection, mask, inner_cv, inner_folds):
    """Mean BA over the inner folds of the selection subjects (each inner fold's test
    subjects pooled), as run_nsga2's inner loop."""
    folds = (loso_folds(selection) if inner_cv == "loso"
             else lsso_folds(selection, min(inner_folds, len(selection)), seed=0))
    return float(np.mean([ba_on(fit(d, tr, mask), d, te, mask) for tr, te in folds]))


# --------------------------------------------------------------------------- #
# NSGA-II per task x pair x outer fold (selection subjects only), in parallel
# --------------------------------------------------------------------------- #
_STATE = {}


def _init(pairs, folds, nsga, inner_cv, inner_folds, classifier="lda"):
    _STATE.update(pairs=pairs, folds=folds, nsga=nsga, inner_cv=inner_cv, inner_folds=inner_folds)
    _CLF["name"] = classifier


def _fold_search(job):
    task, pair, k = job
    d = _STATE["pairs"][task, pair]
    selection, held = _STATE["folds"][k]
    n = d["X"].shape[1]
    evaluate = lambda m: (1.0 - inner_ba(d, selection, m, _STATE["inner_cv"], _STATE["inner_folds"]), m.sum())
    Xp, Fp = pareto_front(*nsga2(evaluate, n, seed=0, **_STATE["nsga"])[:2])
    ba = 1.0 - Fp[:, 0]
    i = int(np.flatnonzero(ba >= ba.max() - KNEE_TOL)[0])
    return {"task": task, "pair": pair_label(pair), "fold": k, "held_out": " ".join(map(str, held)),
            "k": int(Fp[i, 1]), "selection_ba": float(ba[i]), "mask": Xp[i]}


def fold_searches(pairs, folds, nsga, inner_cv, inner_folds, workers):
    jobs = [(t, p, k) for t in TASKS for p in PAIRS for k in range(len(folds))]
    n_procs = max(1, min(workers, len(jobs)))
    inner = "LOSO" if inner_cv == "loso" else f"LSSO-{inner_folds}"
    print(f"\n{len(jobs)} NSGA-II searches on the outer folds' selection subjects (inner {inner}; "
          f"pop {nsga['pop_size']}, gen {nsga['n_gen']}, pc {nsga['pc']}, pm {pm_label(nsga['pm'])}) on {n_procs} processes",
          flush=True)
    t0, out = time.time(), []
    pool = None
    if n_procs == 1:
        _init(pairs, folds, nsga, inner_cv, inner_folds, _CLF["name"])
        it = map(_fold_search, jobs)
    else:
        pool = mp.get_context("spawn").Pool(n_procs, initializer=_init,
                                            initargs=(pairs, folds, nsga, inner_cv, inner_folds, _CLF["name"]))
        it = pool.imap_unordered(_fold_search, jobs, chunksize=1)
    try:
        for i, r in enumerate(it, 1):
            out.append(r)
            print(f"  [{i}/{len(jobs)}] {r['task']} {r['pair']} fold {r['fold']} (held out {r['held_out']}): "
                  f"knee {r['k']} features, selection BA {r['selection_ba']:.3f}  ({time.time() - t0:.0f}s)",
                  flush=True)
    finally:
        if pool is not None:
            pool.close(); pool.join()
    return pd.DataFrame(out).sort_values(["task", "pair", "fold"]).reset_index(drop=True)


def fold_mask(knees, task, pair, k, fs, n):
    if fs == "all features":
        return np.ones(n, bool)
    return knees[(knees.task == task) & (knees.pair == pair_label(pair)) & (knees.fold == k)]["mask"].iloc[0]


# --------------------------------------------------------------------------- #
# B. day pairs
# --------------------------------------------------------------------------- #
def day_pairs(pairs, folds, knees, n):
    rows = []
    for (task, pair), d in pairs.items():
        for fs in FEATURE_SETS:
            for k, (selection, held) in enumerate(folds):
                mask = fold_mask(knees, task, pair, k, fs, n)
                clf = fit(d, selection, mask)
                for s in held:
                    rows.append({"task": task, "feature_set": fs, "pair": pair_label(pair), "fold": k,
                                 "subject": s, "ba": ba_on(clf, d, [s], mask)})
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- #
# C + S2: scores of the held-out subjects' MATB epochs (all three sessions)
# --------------------------------------------------------------------------- #
def matb_scores(data, pairs, folds, knees, n):
    meta, X = data["matb"][:2]
    d13, out = pairs["matb", (1, 3)], []
    for fs in FEATURE_SETS:
        for k, (selection, held) in enumerate(folds):
            mask = fold_mask(knees, "matb", (1, 3), k, fs, n)
            clf = fit(d13, selection, mask)
            rows = meta.subject.isin(held).to_numpy()
            out.append(meta.loc[rows, ["subject", "session", "condition", "tracking_error"]]
                       .assign(feature_set=fs, fold=k, score=score(clf, transform(clf, X[rows], mask))))
    return pd.concat(out, ignore_index=True)


def behaviour_coupling(scores):
    rows = []
    for (fs, s, session, level), g in scores.groupby(["feature_set", "subject", "session", "condition"], sort=False):
        g = g.dropna(subset=["tracking_error"])
        if len(g) < MIN_CELL or g.tracking_error.nunique() < 3:
            continue
        rows.append({"feature_set": fs, "subject": s, "session": session, "condition": level, "n": len(g),
                     "rho": g.score.corr(g.tracking_error, method="spearman"),
                     "mean_score": g.score.mean(), "mean_error": g.tracking_error.mean()})
    return pd.DataFrame(rows)


def session2(scores):
    cell = (scores.assign(p=scores.score > 0)
            .groupby(["feature_set", "subject", "condition", "session"])
            .agg(p=("p", "mean"), err=("tracking_error", "mean")).unstack("session"))
    cell.columns = [f"{'p' if a == 'p' else 'err'}_S{s}" for a, s in cell.columns]
    cell = cell.reset_index().sort_values("feature_set", key=lambda c: c.map(FEATURE_SETS.index), kind="stable")
    per_level = positions(cell.reset_index(drop=True))
    num = [f"p_S{k}" for k in SESSIONS] + [f"err_S{k}" for k in SESSIONS]
    per_subject = positions(per_level.groupby(["feature_set", "subject"], sort=False)[num].mean().reset_index())
    return per_level, per_subject


# --------------------------------------------------------------------------- #
# D. cross-task
# --------------------------------------------------------------------------- #
def cross_task(pairs, folds, knees, n, day_pairs_df):
    rows, pair = [], (1, 3)
    own = day_pairs_df[day_pairs_df.pair == "S1-S3"].set_index(["task", "feature_set", "subject"]).ba
    for fs in FEATURE_SETS:
        for k, (selection, held) in enumerate(folds):
            for train, test in (("matb", "pvt"), ("pvt", "matb")):
                mask = fold_mask(knees, train, pair, k, fs, n)
                clf = fit(pairs[train, pair], selection, mask)
                for s in held:
                    rows.append({"feature_set": fs, "subject": s, "fold": k,
                                 "direction": f"{TASKS[train].split()[0]} -> {TASKS[test].split()[0]}",
                                 "ba": ba_on(clf, pairs[test, pair], [s], mask),
                                 "own_task_ba": own[train, fs, s], "test_task_ba": own[test, fs, s]})
    return pd.DataFrame(rows)


def fold_cosines(pairs, folds, knees, n):
    """Cosine between the MATB and the PVT S1-vs-S3 classifier (LDA weights, 52-dim, features
    outside a knee subset = 0), both trained on the same fold's selection subjects; reference:
    MATB of one fold vs PVT of another fold."""
    pair, rows = (1, 3), []
    for fs in FEATURE_SETS:
        w = {}
        for t in TASKS:
            for k, (selection, _) in enumerate(folds):
                mask = fold_mask(knees, t, pair, k, fs, n)
                w[t, k] = np.zeros(n)
                w[t, k][mask] = fit(pairs[t, pair], selection, mask).coef_[0]   # in the projected space
        for a in range(len(folds)):
            for b in range(len(folds)):
                rows.append({"feature_set": fs, "kind": "same fold" if a == b else "different folds",
                             "matb_fold": a, "pvt_fold": b, "cosine": cosine(w["matb", a], w["pvt", b])})
    return pd.DataFrame(rows)


def fold_score_corr(pairs, folds, knees, n):
    """MATB-vs-PVT similarity for any classifier: Pearson correlation between the scores of the
    MATB S1-vs-S3 classifier of fold a and the PVT classifier of fold b on the same epochs, the
    S1/S3 MATB and PVT epochs of fold a's held-out subjects. Same fold (a = b) vs different folds
    as for the LDA weight cosine; 0 = the two classifiers rank the epochs unrelatedly."""
    pair, rows = (1, 3), []
    for fs in FEATURE_SETS:
        clf, mask = {}, {}
        for t in TASKS:
            for k, (selection, _) in enumerate(folds):
                mask[t, k] = fold_mask(knees, t, pair, k, fs, n)
                clf[t, k] = fit(pairs[t, pair], selection, mask[t, k])
        for a, (_, held) in enumerate(folds):
            X = np.vstack([pairs[t, pair]["X"][np.isin(pairs[t, pair]["subj"], held)] for t in TASKS])
            s_m = score(clf["matb", a], transform(clf["matb", a], X, mask["matb", a]))
            for b in range(len(folds)):
                s_p = score(clf["pvt", b], transform(clf["pvt", b], X, mask["pvt", b]))
                r = np.corrcoef(s_m, s_p)[0, 1] if s_m.std() > 0 and s_p.std() > 0 else np.nan
                rows.append({"feature_set": fs, "kind": "same fold" if a == b else "different folds",
                             "matb_fold": a, "pvt_fold": b, "score_corr": r})
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- #
# Summary
# --------------------------------------------------------------------------- #
def _vs_half(v):
    v = np.asarray(v)
    return float(wilcoxon(v - 0.5).pvalue) if len(v) >= 3 and not np.allclose(v, 0.5) else np.nan


def summarise(pairs_df, coupling, cross, s2_level, s2_subject, fold_cos=None, score_corr=None):
    lines = ["B. Held-out (cross-subject) BA per pair of sessions"]
    for (task, fs), d in pairs_df.groupby(["task", "feature_set"], sort=False):
        piv = d.pivot(index="subject", columns="pair", values="ba")
        parts = [f"{p} {piv[p].mean():.3f} (p vs 0.5 = {_vs_half(piv[p]):.3g})" for p in map(pair_label, PAIRS)]
        adjacent = piv[["S1-S2", "S2-S3"]].mean(axis=1)
        lines.append(f"  {TASKS[task]:14s} {fs:24s} " + "  ".join(parts) +
                     f" | S1-S3 vs adjacent p = {_wilcoxon(piv['S1-S3'], adjacent):.3g}")
    for fs in FEATURE_SETS:
        d = pairs_df[(pairs_df.feature_set == fs) & (pairs_df.pair == "S1-S3")].pivot(
            index="subject", columns="task", values="ba").dropna()
        lines.append(f"  MATB vs PVT, S1-S3, {fs}: {d.matb.mean():.3f} vs {d.pvt.mean():.3f}, "
                     f"Wilcoxon p = {_wilcoxon(d.matb, d.pvt):.3g} (n = {len(d)})")

    lines.append("\nC. Held-out subject's score vs tracking error within subject x session x level "
                 "(Spearman; skill predicts rho < 0)")
    for fs, d in coupling.groupby("feature_set", sort=False):
        for label, g in [("all sessions", d)] + [(f"S{s}", d[d.session == s]) for s in SESSIONS]:
            r, p, n = _fisher_test(g.rho)
            lines.append(f"  {fs:24s} {label:12s} mean rho {r:+.3f}, t-test on Fisher z p = {p:.3g} "
                         f"({n} cells, {int((g.rho < 0).sum())} negative)")

    lines.append("\nD. Cross-task: classifier from the other subjects' task A, tested on the held-out subject's task B")
    for (fs, direction), d in cross.groupby(["feature_set", "direction"], sort=False):
        lines.append(f"  {fs:24s} {direction:12s} BA {d.ba.mean():.3f} (same task held-out {d.own_task_ba.mean():.3f}), "
                     f"{int((d.ba > 0.5).sum())}/{len(d)} subjects above 0.5, p vs 0.5 = {_vs_half(d.ba):.3g}")
    if fold_cos is not None:
        for fs, d in fold_cos.groupby("feature_set", sort=False):
            same, diff = d[d.kind == "same fold"].cosine, d[d.kind == "different folds"].cosine
            lines.append(f"  {fs:24s} MATB-vs-PVT weight cosine: same fold {same.mean():.2f} "
                         f"(range {same.min():.2f} to {same.max():.2f}), different folds {diff.mean():.2f}")
    if score_corr is not None:
        for fs, d in score_corr.groupby("feature_set", sort=False):
            same, diff = d[d.kind == "same fold"].score_corr, d[d.kind == "different folds"].score_corr
            lines.append(f"  {fs:24s} MATB-vs-PVT score correlation: same fold {same.mean():.2f} "
                         f"(range {same.min():.2f} to {same.max():.2f}), different folds {diff.mean():.2f}")

    lines.append("\nS2. Session 2 of the held-out subject (MATB, share of epochs called proficient)")
    for fs in FEATURE_SETS:
        sub = s2_subject[s2_subject.feature_set == fs]
        lvl = s2_level[s2_level.feature_set == fs]
        rho_s, p_s, n_s = spearman(sub)
        rho_l, p_l, n_l = spearman(lvl)
        lines.append(f"  {fs:24s} mean p S1 {sub.p_S1.mean():.2f}, S2 {sub.p_S2.mean():.2f}, S3 {sub.p_S3.mean():.2f}; "
                     f"S1 < S2 < S3 in {int(sub.intermediate.sum())}/{len(sub)} subjects, "
                     f"{int(lvl.intermediate.sum())}/{len(lvl)} subject x levels; "
                     f"rho(neural, behavioural position) subjects {rho_s:+.2f} (p = {p_s:.3g}, n = {n_s}), "
                     f"levels {rho_l:+.2f} (p = {p_l:.3g}, n = {n_l})")
    return "\n".join(lines)


# --------------------------------------------------------------------------- #
# Figures
# --------------------------------------------------------------------------- #
def plot_cross_task(cross, fold_sim, path, column="score_corr", classifier="lda"):
    """Left: cross-task BA. Right: MATB-vs-PVT similarity per fold pair, `column` of fold_sim
    ('score_corr' for any classifier, 'cosine' for the LDA weights)."""
    fold_cos = fold_sim.rename(columns={column: "cosine"})
    sim_label = "cosine of LDA weights" if column == "cosine" else "correlation of classifier scores"
    fig, (ax, a2) = plt.subplots(1, 2, figsize=(DOUBLE, 2.8), gridspec_kw={"width_ratios": [1.4, 1]})
    rng = np.random.default_rng(0)
    groups = list(cross.groupby(["feature_set", "direction"], sort=False).groups)
    for x, (fs, direction) in enumerate(groups):
        d = cross[(cross.feature_set == fs) & (cross.direction == direction)]
        ax.bar(x, 100 * d.ba.mean(), width=0.6, color=CATEGORICAL[0], alpha=0.35)
        ax.scatter(x + rng.uniform(-0.12, 0.12, len(d)), 100 * d.ba, s=10, color=CATEGORICAL[0], zorder=3)
        ax.scatter([x], [100 * d.test_task_ba.mean()], s=60, marker="_", color=CATEGORICAL[1],
                   linewidths=2, zorder=4)
    ax.axhline(50, color=INK2, ls=(0, (4, 3)), lw=0.8)
    ax.set_xticks(range(len(groups)), [f"{dr.replace(' -> ', '→')}\n{'all features' if fs == 'all features' else 'knee'}"
                                       for fs, dr in groups], fontsize=7)
    ax.set_ylim(-3, 103)
    ax.set_ylabel("held-out BA (%)")
    ax.set_title("trained on one task, tested on the other", fontsize=8)

    for x, fs in enumerate(FEATURE_SETS):
        d = fold_cos[fold_cos.feature_set == fs]
        for j, (kind, color) in enumerate([("same fold", CATEGORICAL[0]), ("different folds", MUTED)]):
            v = d[d.kind == kind].cosine
            pos = x + (j - 0.5) * 0.36
            a2.boxplot([v], positions=[pos], widths=0.28, showfliers=False, medianprops=dict(color=INK2),
                       boxprops=dict(color=MUTED), whiskerprops=dict(color=MUTED), capprops=dict(color=MUTED))
            a2.scatter(pos + rng.uniform(-0.07, 0.07, len(v)), v, s=10, color=color, zorder=3)
    a2.axhline(0, color=INK2, ls=(0, (4, 3)), lw=0.8)
    a2.set_xticks(range(len(FEATURE_SETS)), ["all features", "knee"], fontsize=7)
    a2.set_ylim(-1.05, 1.05)
    a2.set_ylabel(sim_label)
    a2.set_title("MATB vs PVT classifiers", fontsize=8)
    handles = [line_handle(CATEGORICAL[0], "held-out subject (left) / same fold (right)", "o", ls="none"),
               line_handle(MUTED, "different folds (right)", "o", ls="none"),
               line_handle(CATEGORICAL[1], "reference: classifier trained on task B itself", "_", ls="none")]
    sim_text = ("cosine between the LDA weights" if column == "cosine" else
                "correlation between the scores (on the same held-out epochs)")
    finish(fig, f"Is the cross-subject S1-vs-S3 signal shared by MATB and the PVT? ({classifier.upper()})",
           "Left: bars = mean BA when the fold's classifier trained on task A (other subjects) is tested on the "
           f"held-out subject's task B; dots = held-out subjects. Right: {sim_text} of the MATB and PVT "
           "classifiers of the same fold. Transfer to the PVT (nothing to learn) means a day signal.",
           handles, ncol=2, legend_rows=2)
    save_figure(fig, path)


# --------------------------------------------------------------------------- #
def run(subjects=None, workers=None, pop=100, gen=10, pc=0.7, n_folds=5, inner_cv="loso",
        inner_folds=3, out=None, pm=None, rel_power=False, pvt_detrend=False, classifier="lda"):
    _CLF["name"] = classifier
    subjects = list(subjects or dl.cog_bci_subjects())
    out = Path(out or RESULTS_DIR)
    nsga = {"pop_size": pop, "n_gen": gen, "pc": pc, "pm": pm}
    t0 = time.time()
    data = {}
    for task in TASKS:
        print(f"Loading cog_bci {task}, sessions 1-3, subjects {subjects}", flush=True)
        meta, features = load_features(subjects, task)
        features = features[select_features(features.columns, rel_power)]
        data[task] = (meta, features.to_numpy(), list(features.columns))
    subjects = [s for s in subjects if all(s in set(data[t][0].subject) for t in TASKS)]
    folds = lsso_folds(subjects, n_folds, seed=0)
    for selection, held in folds:
        assert not set(selection) & set(held)
    print("outer folds (held out): " + "; ".join(" ".join(map(str, h)) for _, h in folds), flush=True)
    pairs = {("pvt", p): pair_data(*data["pvt"][:2], p, key=("pvt", p)) for p in PAIRS}
    pairs |= {("matb", p): pair_data(*data["matb"][:2], p, key=("matb", p),
                                     pvt=pairs["pvt", p] if pvt_detrend else None) for p in PAIRS}
    n = data["matb"][1].shape[1]
    names = data["matb"][2]

    knees = fold_searches(pairs, folds, nsga, inner_cv, inner_folds, workers or os.cpu_count() or 1)
    pairs_df = day_pairs(pairs, folds, knees, n)
    scores = matb_scores(data, pairs, folds, knees, n)
    coupling = behaviour_coupling(scores)
    s2_level, s2_subject = session2(scores)
    cross = cross_task(pairs, folds, knees, n, pairs_df)
    fold_cos = fold_cosines(pairs, folds, knees, n) if classifier == "lda" else None   # needs linear weights
    score_corr = fold_score_corr(pairs, folds, knees, n)
    summary = summarise(pairs_df, coupling, cross, s2_level, s2_subject, fold_cos, score_corr)

    out.mkdir(parents=True, exist_ok=True)
    knees.assign(features=knees["mask"].map(lambda m: " ".join(f for f, b in zip(names, m) if b))) \
         .drop(columns="mask").to_csv(out / "fold_knees.csv", index=False)
    pairs_df.to_csv(out / "day_pairs.csv", index=False)
    coupling.to_csv(out / "behaviour_coupling.csv", index=False)
    cross.to_csv(out / "cross_task.csv", index=False)
    if fold_cos is not None:
        fold_cos.to_csv(out / "cross_task_cosine.csv", index=False)
    score_corr.to_csv(out / "cross_task_score_corr.csv", index=False)
    s2_level.to_csv(out / "session2_per_level.csv", index=False)
    s2_subject.to_csv(out / "session2_per_subject.csv", index=False)
    inner = "LOSO" if inner_cv == "loso" else f"LSSO-{inner_folds}"
    header = (f"classifier: {classifier}\nsubjects: {subjects}\nouter folds: LSSO-{n_folds} (seed 0), held out: " +
              "; ".join(" ".join(map(str, h)) for _, h in folds) +
              f"\nNSGA-II per fold: inner {inner}, pop {pop}, gen {gen}, pc {pc}, pm {pm_label(pm)}, seed 0, "
              f"knee tol {KNEE_TOL}\nfeatures: {'relative power only, no frontal gamma' if rel_power else 'all'} "
              f"({n}); MATB projected off the PVT day direction: {'yes' if pvt_detrend else 'no'}\n\n")
    (out / "summary.txt").write_text(header + summary + "\n", encoding="utf-8")

    fig_dir = out / "figures"
    plot_day_pairs(pairs_df, fig_dir / "day_pairs", feature_sets=FEATURE_SETS, ylim=(0, 101),
                   ylabel="held-out BA (%)", title="Do sessions separate in people the classifier never saw?",
                   subtitle="Cross-subject (LSSO outer folds) balanced accuracy per pair of sessions; bars: mean, "
                            "dots: held-out subjects. Skill predicts MATB > 50% and > PVT; a day effect shared "
                            "across people predicts the PVT above 50% too.")
    plot_coupling(coupling, fig_dir / "behaviour_coupling", feature_sets=FEATURE_SETS,
                  subtitle="Correlation of the cross-subject S1-vs-S3 score of the held-out subject (positive = "
                           "proficient) with tracking error, within each subject x session x MATB level. "
                           "Skill predicts rho < 0.")
    plot_cross_task(cross, score_corr, fig_dir / "cross_task", classifier=classifier)
    if fold_cos is not None:
        plot_cross_task(cross, fold_cos, fig_dir / "cross_task_cosine", column="cosine", classifier=classifier)
    plot_shares(s2_subject, classifier, fig_dir / "session2_shares",
                subtitle="Share of the held-out subject's epochs that the S1-vs-S3 classifier trained on the other "
                         "subjects calls proficient (S2 never trained on). Skill predicts S1 < S2 < S3.")
    plot_positions(s2_subject, s2_level, classifier, fig_dir / "session2_positions")
    print("\n" + header + summary)
    print(f"\nResults in {out} ({time.time() - t0:.0f}s)")
    return {"knees": knees, "pairs": pairs_df, "coupling": coupling, "cross_task": cross,
            "session2_per_level": s2_level, "session2_per_subject": s2_subject, "cross_task_cosine": fold_cos,
            "cross_task_score_corr": score_corr}


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--subjects", type=int, nargs="+")
    ap.add_argument("--workers", type=int, default=None, help="processes for the NSGA-II searches (default: all cores)")
    ap.add_argument("--pop", type=int, default=100)
    ap.add_argument("--gen", type=int, default=10)
    ap.add_argument("--pc", type=float, default=0.7)
    ap.add_argument("--pm", type=pm_value, default=None,
                    help="per-bit mutation probability, a number in (0, 1] or 1/P (default: 1/P)")
    ap.add_argument("--n-folds", type=int, default=5, help="outer LSSO folds")
    ap.add_argument("--inner-cv", choices=["loso", "lsso"], default="loso")
    ap.add_argument("--inner-folds", type=int, default=3)
    ap.add_argument("--rel-power", action="store_true",
                    help="use only the relative band powers, without frontal gamma (24 features)")
    ap.add_argument("--pvt-detrend", action="store_true",
                    help="project MATB features off the PVT session-1-vs-3 shift learned on each classifier's "
                         "training subjects")
    ap.add_argument("--classifier", default="lda", choices=["lda", "svm", "mlp", "rbf"],
                    help="classifier of the NSGA-II fitness and of every check (utils.classifiers defaults)")
    ap.add_argument("--out")
    args = ap.parse_args()
    run(args.subjects, args.workers, args.pop, args.gen, args.pc, args.n_folds, args.inner_cv,
        args.inner_folds, args.out, pm=args.pm, rel_power=args.rel_power, pvt_detrend=args.pvt_detrend,
        classifier=args.classifier)


if __name__ == "__main__":
    main()
