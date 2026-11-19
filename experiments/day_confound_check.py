"""Day-confound check for cog_bci: is the high within-subject S1-vs-S3 accuracy a
subject-specific difference between recording days rather than proficiency?

Sessions are a week apart, so a within-subject classifier can separate them by anything
that differs between the two days (cap placement, impedance, arousal) as well as by skill.
Three tests, each with two feature sets:
  all features (52, or the 24 relative powers with --rel-power), and
  NSGA-II within knee: each subject's within-subject knee subset, from one NSGA-II search
                       per subject, task and pair of sessions (pop 100, gen 10, pc 0.7,
                       pm 1/P: the setting chosen by the grid search; fitness = mean BA of
                       half 1 -> half 2 and half 2 -> half 1, as run_nsga2 --cv within;
                       knee = smallest subset within 0.01 of the best).

A. Transfer (MATB and the PVT control, S1 vs S3). Subject i's classifier (its features,
   trained on all its S1 and S3 epochs) is tested on every other subject j. Skill shared
   across people predicts off-diagonal BA clearly above 0.5 and LDA weight vectors pointing
   the same way (cosine > 0). A subject-specific day effect predicts off-diagonal BA near
   0.5, often below it, and between-subject cosines near 0, while the same subject's two
   halves give similar weights (within-subject cosine high).
B. Day pairs (MATB and PVT). Within-subject BA for S1-S2, S2-S3 and S1-S3. Skill predicts
   S1-S3 (two weeks of practice) above the adjacent pairs, and the PVT (nothing to learn)
   lower than the MATB. A day effect predicts every pair near ceiling on both tasks.
C. Behaviour coupling (MATB). The held-out LDA score per epoch (positive = "proficient";
   S1 / S3 = held-out halves, S2 = never trained on, scores of the two half-models
   averaged) is correlated with that epoch's tracking error inside each subject x session
   x MATB level, so the day and the level are held constant. Skill predicts a negative
   correlation (more error, more novice-like); a day effect predicts none.
D. Cross-task (same subject). The subject's S1-vs-S3 classifier trained on MATB is tested on
   their PVT, and vice versa (knee subsets: the training task's), and the subject's MATB and
   PVT LDA weights are compared (cosine; reference: MATB weights of one subject vs PVT weights
   of another). Both tasks were recorded on the same days with the same cap, so one shared
   recording-day signature predicts transfer well above 0.5 and same-subject cosines above
   the different-subject ones. B alone only shows both tasks separate the days equally well.

Features are z-scored per subject over the three sessions (no labels); bad channels are the
union over the three sessions; subjects with an empty EEG region are skipped (as in prepare).

Outputs (results/day_confound/):
  knee_subsets.csv        task x subject x pair: knee size, selection BA, all-feature BA, features
  transfer_ba.csv         task x feature set x train subject x test subject: BA (diagonal = within)
  weight_cosine.csv       task x feature set: cosine of LDA weights, within (half 1 vs half 2) and
                          between subjects
  day_pairs.csv           task x feature set x subject x pair: within-subject BA
  behaviour_coupling.csv  feature set x subject x session x level: Spearman rho(score, tracking error)
  cross_task.csv          feature set x subject x direction (MATB -> PVT, PVT -> MATB): BA, within-task BAs
  cross_task_cosine.csv   feature set x MATB subject x PVT subject: cosine of LDA weights
  summary.txt             the headline numbers and tests
  figures/                transfer_matrix, transfer_boxplots, weight_cosine, day_pairs,
                          behaviour_coupling, cross_task (.png/.pdf)

Usage:  python experiments/day_confound_check.py [--subjects 1 2 3] [--workers 8]
                                                 [--pop 100 --gen 10 --pc 0.7 --pm 1/P]
"""
import os

# one BLAS thread per process (set before numpy is imported, also in spawned workers)
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import argparse
import multiprocessing as mp
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu, spearmanr, ttest_1samp, wilcoxon

from utils import dataloader as dl
from utils.algorithms import nsga2, pareto_front
from utils.classifiers import make_classifier
from utils.data_preparation import cog_bci_epochs, empty_regions, log_band_power
from utils.features import workload_features
from utils.data_preparation import select_features
from utils.metrics import balanced_accuracy
from utils.plotting.plotting import (CATEGORICAL, DIVERGING_CMAP, DOUBLE, INK2, MUTED, finish,
                                     line_handle, save_figure)

RESULTS_DIR = PROJECT_ROOT / "results" / "day_confound"
SESSIONS = (1, 2, 3)
PAIRS = [(1, 2), (2, 3), (1, 3)]
TASKS = {"matb": "MATB", "pvt": "PVT (control)"}
FEATURE_SETS = ("all features", "NSGA-II within knee")
KNEE_TOL = 0.01
MIN_CELL = 10                       # epochs with a tracking error needed for a correlation


def pm_value(token):
    """--pm: '1/P' -> None (1 / number of features), otherwise a float in (0, 1]."""
    if str(token).upper() == "1/P":
        return None
    value = float(token)
    if not 0 < value <= 1:
        raise argparse.ArgumentTypeError(f"pm must be in (0, 1] or 1/P, got {token}")
    return value


def pm_label(pm):
    return "1/P" if pm is None else f"{pm:g}"


def pair_label(pair):
    return f"S{pair[0]}-S{pair[1]}"


# --------------------------------------------------------------------------- #
# Data
# --------------------------------------------------------------------------- #
def load_features(subjects, task):
    """meta + z-scored features for sessions 1-3 of one task ('label' = session)."""
    metas, bps, extras, channels = [], [], [], None
    for item in cog_bci_epochs(subjects, sessions=SESSIONS, task=task, labels={s: s for s in SESSIONS}):
        subject = item["meta"].subject.iloc[0]
        empty = empty_regions(item["channels"], item["bad"])
        if empty:
            print(f"  {task}: subject {subject} excluded, no good channel in region(s) "
                  f"{', '.join(empty)}", flush=True)
            continue
        bp = log_band_power(item["epochs"])
        if item["bad"]:
            bp[:, item["bad"], :] = np.nan
        channels = item["channels"]
        metas.append(item["meta"]); bps.append(bp); extras.append(item["extra"])
        print(f"  {task}: subject {subject}, {len(bp)} epochs", flush=True)
    meta = pd.concat(metas, ignore_index=True)
    meta, features = workload_features({"bp": np.concatenate(bps), "meta": meta}, channels=channels,
                                       extra=pd.concat(extras, ignore_index=True),
                                       zscore_by=("subject",))
    return meta.reset_index(drop=True), features.reset_index(drop=True)


def subject_xy(meta, X, subject, pair):
    """One subject's epochs of the two sessions in `pair`: X, y (1 = later session), half,
    and the meta rows."""
    rows = ((meta.subject == subject) & meta.session.isin(pair)).to_numpy()
    m = meta[rows]
    return X[rows], (m.session == pair[1]).to_numpy().astype(int), m.half.to_numpy(), m


def half_splits(half):
    return [(np.flatnonzero(half == a), np.flatnonzero(half == b)) for a, b in ((1, 2), (2, 1))]


def within_ba(X, y, half, mask):
    """Within-subject BA, mean of half 1 -> half 2 and half 2 -> half 1."""
    bas = []
    for tr, te in half_splits(half):
        clf = make_classifier("lda").fit(X[tr][:, mask], y[tr])
        bas.append(balanced_accuracy(y[te], clf.predict(X[te][:, mask]), n_classes=2))
    return float(np.mean(bas))


def lda_weights(X, y, mask):
    """LDA weight vector in the full feature space (0 for features not in mask)."""
    w = np.zeros(X.shape[1])
    w[mask] = make_classifier("lda").fit(X[:, mask], y).coef_[0]
    return w


def cosine(a, b):
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b)))


# --------------------------------------------------------------------------- #
# NSGA-II within-subject searches (one per task x subject x pair), run in parallel
# --------------------------------------------------------------------------- #
_DATA = {}


def _init(data, nsga):
    _DATA.update(data=data, nsga=nsga)


def _knee_search(job):
    task, subject, pair = job
    meta, X, _ = _DATA["data"][task]
    Xs, y, half, _ = subject_xy(meta, X, subject, pair)
    n = Xs.shape[1]
    Xp, Fp = pareto_front(*nsga2(lambda m: (1.0 - within_ba(Xs, y, half, m), m.sum()), n,
                                 seed=0, **_DATA["nsga"])[:2])
    ba = 1.0 - Fp[:, 0]
    i = int(np.flatnonzero(ba >= ba.max() - KNEE_TOL)[0])          # front sorted by size
    return {"task": task, "subject": subject, "pair": pair_label(pair), "k": int(Fp[i, 1]),
            "knee_ba": float(ba[i]), "best_ba": float(ba.max()),
            "all_ba": within_ba(Xs, y, half, np.ones(n, bool)), "mask": Xp[i]}


def knee_searches(data, subjects, nsga, workers):
    jobs = [(t, s, p) for t in data for s in subjects[t] for p in PAIRS]
    n_procs = max(1, min(workers, len(jobs)))
    print(f"\n{len(jobs)} NSGA-II within searches (pop {nsga['pop_size']}, gen {nsga['n_gen']}, "
          f"pc {nsga['pc']}, pm {pm_label(nsga['pm'])}) on {n_procs} processes", flush=True)
    t0, out = time.time(), []
    if n_procs == 1:
        _init(data, nsga)
        it = map(_knee_search, jobs)
        pool = None
    else:
        pool = mp.get_context("spawn").Pool(n_procs, initializer=_init, initargs=(data, nsga))
        it = pool.imap_unordered(_knee_search, jobs, chunksize=1)
    try:
        for i, r in enumerate(it, 1):
            out.append(r)
            print(f"  [{i}/{len(jobs)}] {r['task']} subject {r['subject']} {r['pair']}: knee {r['k']} "
                  f"features, BA {r['knee_ba']:.3f} (all features: {r['all_ba']:.3f})  "
                  f"({time.time() - t0:.0f}s)", flush=True)
    finally:
        if pool is not None:
            pool.close(); pool.join()
    return pd.DataFrame(out).sort_values(["task", "subject", "pair"]).reset_index(drop=True)


def subject_mask(knees, task, subject, pair, fs, n):
    if fs == "all features":
        return np.ones(n, bool)
    return knees[(knees.task == task) & (knees.subject == subject)
                 & (knees.pair == pair_label(pair))]["mask"].iloc[0]


# --------------------------------------------------------------------------- #
# A. transfer + weight cosines
# --------------------------------------------------------------------------- #
def transfer(data, subjects, knees):
    ba_rows, cos_rows, pair = [], [], (1, 3)
    for task, (meta, X, _) in data.items():
        subs = subjects[task]
        xy = {s: subject_xy(meta, X, s, pair) for s in subs}
        for fs in FEATURE_SETS:
            weights = {}
            for i in subs:
                Xi, yi, hi, _ = xy[i]
                mask = subject_mask(knees, task, i, pair, fs, X.shape[1])
                clf = make_classifier("lda").fit(Xi[:, mask], yi)
                weights[i] = lda_weights(Xi, yi, mask)
                halves = [lda_weights(Xi[idx], yi[idx], mask) for idx, _ in half_splits(hi)]
                cos_rows.append({"task": task, "feature_set": fs, "kind": "within subject (half 1 vs 2)",
                                 "subject_a": i, "subject_b": i, "cosine": cosine(*halves)})
                for j in subs:
                    Xj, yj, _, _ = xy[j]
                    ba = (within_ba(Xi, yi, hi, mask) if i == j else
                          balanced_accuracy(yj, clf.predict(Xj[:, mask]), n_classes=2))
                    ba_rows.append({"task": task, "feature_set": fs, "train_subject": i,
                                    "test_subject": j, "ba": ba})
            for a in subs:
                for b in subs:
                    if a < b:
                        cos_rows.append({"task": task, "feature_set": fs, "kind": "between subjects",
                                         "subject_a": a, "subject_b": b,
                                         "cosine": cosine(weights[a], weights[b])})
    return pd.DataFrame(ba_rows), pd.DataFrame(cos_rows)


# --------------------------------------------------------------------------- #
# B. day pairs
# --------------------------------------------------------------------------- #
def day_pairs(knees):
    rows = []
    for r in knees.itertuples():
        rows.append({"task": r.task, "feature_set": "all features", "subject": r.subject, "pair": r.pair,
                     "k": 52, "ba": r.all_ba})
        rows.append({"task": r.task, "feature_set": "NSGA-II within knee", "subject": r.subject,
                     "pair": r.pair, "k": r.k, "ba": r.knee_ba})
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- #
# C. behaviour coupling (MATB)
# --------------------------------------------------------------------------- #
def behaviour_coupling(data, subjects, knees):
    meta, X, _ = data["matb"]
    rows, pair = [], (1, 3)
    for fs in FEATURE_SETS:
        for s in subjects["matb"]:
            mask = subject_mask(knees, "matb", s, pair, fs, X.shape[1])
            m = meta[meta.subject == s]
            Xs = X[m.index.to_numpy()]
            score = pd.Series(0.0, index=m.index)
            n_scores = pd.Series(0, index=m.index)
            for train_half in (1, 2):
                train = (m.session.isin(pair) & (m.half == train_half)).to_numpy()
                test = ((m.session.isin(pair) & (m.half != train_half)) | (m.session == 2)).to_numpy()
                y = (m.session[train] == pair[1]).to_numpy().astype(int)
                clf = make_classifier("lda").fit(Xs[train][:, mask], y)
                score.loc[m.index[test]] += clf.decision_function(Xs[test][:, mask])
                n_scores.loc[m.index[test]] += 1
            m = m.assign(score=score / n_scores)
            for (session, level), g in m.groupby(["session", "condition"]):
                g = g.dropna(subset=["tracking_error"])
                if len(g) < MIN_CELL or g.tracking_error.nunique() < 3:
                    continue
                rho = spearmanr(g.score, g.tracking_error)[0]
                rows.append({"feature_set": fs, "subject": s, "session": session, "condition": level,
                             "n": len(g), "rho": rho, "mean_score": g.score.mean(),
                             "mean_error": g.tracking_error.mean()})
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- #
# D. cross-task, same subject (MATB <-> PVT)
# --------------------------------------------------------------------------- #
def cross_task(data, subjects, knees):
    """Per subject: S1-vs-S3 LDA trained on one task, tested on the other task (all S1/S3
    epochs), and the cosine between the subject's MATB and PVT weight vectors (reference:
    MATB weights of one subject vs PVT weights of another). Knee masks: the training task's."""
    pair = (1, 3)
    subs = [s for s in subjects["matb"] if s in set(subjects["pvt"])]
    n = data["matb"][1].shape[1]
    xy = {t: {s: subject_xy(data[t][0], data[t][1], s, pair) for s in subs} for t in ("matb", "pvt")}
    ba_rows, cos_rows = [], []
    for fs in FEATURE_SETS:
        masks = {t: {s: subject_mask(knees, t, s, pair, fs, n) for s in subs} for t in xy}
        weights = {t: {s: lda_weights(xy[t][s][0], xy[t][s][1], masks[t][s]) for s in subs} for t in xy}
        for s in subs:
            within = {t: within_ba(xy[t][s][0], xy[t][s][1], xy[t][s][2], masks[t][s]) for t in xy}
            for train, test in (("matb", "pvt"), ("pvt", "matb")):
                Xa, ya = xy[train][s][:2]
                Xb, yb = xy[test][s][:2]
                clf = make_classifier("lda").fit(Xa[:, masks[train][s]], ya)
                ba_rows.append({"feature_set": fs, "subject": s,
                                "direction": f"{TASKS[train].split()[0]} -> {TASKS[test].split()[0]}",
                                "ba": balanced_accuracy(yb, clf.predict(Xb[:, masks[train][s]]), n_classes=2),
                                "within_ba_train_task": within[train], "within_ba_test_task": within[test]})
            for s2 in subs:
                cos_rows.append({"feature_set": fs, "kind": "same subject" if s == s2 else "different subjects",
                                 "matb_subject": s, "pvt_subject": s2,
                                 "cosine": cosine(weights["matb"][s], weights["pvt"][s2])})
    return pd.DataFrame(ba_rows), pd.DataFrame(cos_rows)


# --------------------------------------------------------------------------- #
# Summary
# --------------------------------------------------------------------------- #
def _fisher_test(rho):
    z = np.arctanh(np.clip(rho.dropna(), -0.999, 0.999))
    if len(z) < 3:
        return np.nan, np.nan, len(z)
    t = ttest_1samp(z, 0.0)
    return float(np.tanh(z.mean())), float(t.pvalue), len(z)


def _wilcoxon(a, b):
    d = np.asarray(a) - np.asarray(b)
    if len(d) < 3 or np.allclose(d, 0):
        return np.nan
    return float(wilcoxon(a, b).pvalue)


def _summarise_cross(cross, cross_cos, cos):
    lines = ["\nD. Cross-task, same subject: S1-vs-S3 classifier trained on one task, tested on the other"]
    for (fs, direction), d in cross.groupby(["feature_set", "direction"], sort=False):
        p = float(wilcoxon(d.ba - 0.5).pvalue) if len(d) >= 3 and not np.allclose(d.ba, 0.5) else np.nan
        lines.append(f"  {fs:20s} {direction:12s} BA {d.ba.mean():.3f} (within-task {d.within_ba_test_task.mean():.3f}), "
                     f"{int((d.ba > 0.5).sum())}/{len(d)} subjects above 0.5, Wilcoxon vs 0.5 p = {p:.3g}")
    for fs, d in cross_cos.groupby("feature_set", sort=False):
        same, diff = d[d.kind == "same subject"].cosine, d[d.kind == "different subjects"].cosine
        p = float(mannwhitneyu(same, diff, alternative="greater").pvalue) if len(same) >= 3 else np.nan
        halves = cos[(cos.feature_set == fs) & cos.kind.str.startswith("within")].cosine
        lines.append(f"  {fs:20s} MATB-vs-PVT weight cosine: same subject {same.mean():.2f}, different "
                     f"subjects {diff.mean():.2f} (Mann-Whitney same > different p = {p:.3g}); "
                     f"within-task halves {halves.mean():.2f}")
    return lines


def summarise(transfer_ba, cos, pairs, coupling, cross=None, cross_cos=None):
    lines = ["A. Transfer of each subject's S1-vs-S3 classifier (BA)"]
    for (task, fs), d in transfer_ba.groupby(["task", "feature_set"], sort=False):
        diag = d[d.train_subject == d.test_subject].ba
        off = d[d.train_subject != d.test_subject].ba
        c = cos[(cos.task == task) & (cos.feature_set == fs)]
        cw = c[c.kind.str.startswith("within")].cosine
        cb = c[c.kind == "between subjects"].cosine
        lines.append(f"  {TASKS[task]:14s} {fs:20s} within {diag.mean():.3f} | other subjects "
                     f"{off.mean():.3f} (sd {off.std():.3f}, {100 * (off < 0.5).mean():.0f}% below 0.5) | "
                     f"weight cosine within {cw.mean():.2f}, between {cb.mean():.2f}")
    lines.append("\nB. Within-subject BA per pair of sessions (mean over subjects)")
    for (task, fs), d in pairs.groupby(["task", "feature_set"], sort=False):
        piv = d.pivot(index="subject", columns="pair", values="ba")
        adjacent = piv[["S1-S2", "S2-S3"]].mean(axis=1)
        lines.append(f"  {TASKS[task]:14s} {fs:20s} " +
                     "  ".join(f"{p} {piv[p].mean():.3f}" for p in map(pair_label, PAIRS)) +
                     f" | S1-S3 vs adjacent: Wilcoxon p = {_wilcoxon(piv['S1-S3'], adjacent):.3g}")
    for fs in FEATURE_SETS:
        d = pairs[(pairs.feature_set == fs) & (pairs.pair == "S1-S3")].pivot(
            index="subject", columns="task", values="ba").dropna()
        if {"matb", "pvt"} <= set(d.columns):
            lines.append(f"  MATB vs PVT, S1-S3, {fs}: {d.matb.mean():.3f} vs {d.pvt.mean():.3f}, "
                         f"Wilcoxon p = {_wilcoxon(d.matb, d.pvt):.3g} (n = {len(d)})")
    lines.append("\nC. Held-out LDA score vs tracking error within subject x session x level "
                 "(Spearman; skill predicts rho < 0)")
    for fs, d in coupling.groupby("feature_set", sort=False):
        for label, g in [("all sessions", d)] + [(f"S{s}", d[d.session == s]) for s in SESSIONS]:
            r, p, n = _fisher_test(g.rho)
            lines.append(f"  {fs:20s} {label:12s} mean rho {r:+.3f}, t-test on Fisher z p = {p:.3g} "
                         f"({n} cells, {int((g.rho < 0).sum())} negative)")
    if cross is not None and len(cross):
        lines += _summarise_cross(cross, cross_cos, cos)
    return "\n".join(lines)


# --------------------------------------------------------------------------- #
# Figures
# --------------------------------------------------------------------------- #
def plot_transfer(transfer_ba, path):
    keys = list(transfer_ba.groupby(["task", "feature_set"], sort=False).groups)
    fig, axes = plt.subplots(1, len(keys), figsize=(DOUBLE, 2.7), squeeze=False)
    for ax, (task, fs) in zip(axes[0], keys):
        d = transfer_ba[(transfer_ba.task == task) & (transfer_ba.feature_set == fs)]
        piv = d.pivot(index="train_subject", columns="test_subject", values="ba")
        im = ax.imshow(piv.values, cmap=DIVERGING_CMAP, vmin=0, vmax=1)
        ax.grid(False)
        ax.set_xticks(range(len(piv.columns)), piv.columns, fontsize=6)
        ax.set_yticks(range(len(piv.index)), piv.index, fontsize=6)
        ax.set_title(f"{TASKS[task]}\n{fs}", fontsize=7.5)
        ax.set_xlabel("tested on subject", fontsize=7)
    axes[0, 0].set_ylabel("trained on subject", fontsize=7)
    finish(fig, "Does a subject's S1-vs-S3 classifier work on other people?",
           "BA of each subject's LDA (rows) on every subject (columns); diagonal = within subject. "
           "A day effect predicts ~0.5 or below (red) off the diagonal.")
    fig.colorbar(im, ax=axes[0].tolist(), shrink=0.8, label="BA")
    save_figure(fig, path)


def plot_transfer_boxes(transfer_ba, path):
    """Per training subject: box of its classifier's BA on the other subjects, and a point for
    its BA on its own held-out data."""
    keys = list(transfer_ba.groupby(["task", "feature_set"], sort=False).groups)
    ncols = 2
    nrows = int(np.ceil(len(keys) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(DOUBLE, 2.0 * nrows + 0.6), sharey=True, squeeze=False)
    rng = np.random.default_rng(0)
    for ax, (task, fs) in zip(axes.ravel(), keys):
        d = transfer_ba[(transfer_ba.task == task) & (transfer_ba.feature_set == fs)]
        subs = sorted(d.train_subject.unique())
        others = [100 * d[(d.train_subject == s) & (d.test_subject != s)].ba for s in subs]
        own = [100 * d[(d.train_subject == s) & (d.test_subject == s)].ba.iloc[0] for s in subs]
        x = np.arange(len(subs))
        ax.boxplot(others, positions=x, widths=0.55, showfliers=False, patch_artist=True,
                   boxprops=dict(facecolor="#e8eef7", edgecolor=MUTED), medianprops=dict(color=INK2),
                   whiskerprops=dict(color=MUTED), capprops=dict(color=MUTED))
        for xi, v in zip(x, others):
            ax.scatter(xi + rng.uniform(-0.12, 0.12, len(v)), v, s=6, color=CATEGORICAL[0], alpha=0.5, zorder=2)
        ax.scatter(x, own, s=28, color=CATEGORICAL[1], marker="D", zorder=4)
        ax.axhline(50, color=INK2, ls=(0, (4, 3)), lw=0.8)
        ax.set_xticks(x, subs)
        ax.set_ylim(-3, 103)
        ax.set_title(f"{TASKS[task]}, {fs}", fontsize=8)
    for ax in axes.ravel()[len(keys):]:
        ax.set_visible(False)
    for ax in axes[-1]:
        ax.set_xlabel("classifier of subject")
    for ax in axes[:, 0]:
        ax.set_ylabel("BA (%)")
    handles = [line_handle(CATEGORICAL[0], "tested on the other subjects (box)", "o", ls="none"),
               line_handle(CATEGORICAL[1], "tested on its own subject (held-out halves)", "D", ls="none"),
               line_handle(INK2, "chance", ls=(0, (4, 3)))]
    finish(fig, "Each subject's S1-vs-S3 classifier works on its own subject only",
           "Per subject: balanced accuracy of its LDA on every other subject (box) and on its own held-out "
           "data (diamond). A skill signature shared across people predicts boxes well above 50%.", handles)
    save_figure(fig, path)


def plot_cross_task(cross, cross_cos, cos, path):
    fig, axes = plt.subplots(1, 2, figsize=(DOUBLE, 2.7), squeeze=False)
    rng = np.random.default_rng(0)
    a1, a2 = axes[0]
    groups = list(cross.groupby(["feature_set", "direction"], sort=False).groups)
    for x, (fs, direction) in enumerate(groups):
        d = cross[(cross.feature_set == fs) & (cross.direction == direction)]
        a1.bar(x, 100 * d.ba.mean(), width=0.6, color=CATEGORICAL[0], alpha=0.35)
        a1.scatter(x + rng.uniform(-0.12, 0.12, len(d)), 100 * d.ba, s=10, color=CATEGORICAL[0], zorder=3)
        a1.scatter([x], [100 * d.within_ba_test_task.mean()], s=40, marker="_", color=CATEGORICAL[1],
                   linewidths=2, zorder=4)
    a1.axhline(50, color=INK2, ls=(0, (4, 3)), lw=0.8)
    a1.set_xticks(range(len(groups)), [f"{dr.replace(' -> ', '→')}\n{'all features' if fs == 'all features' else 'knee'}"
                                       for fs, dr in groups], fontsize=7)
    a1.set_ylim(-3, 103)
    a1.set_ylabel("BA (%)")
    a1.set_title("trained on one task, tested on the other", fontsize=8)

    kinds = [("same subject", CATEGORICAL[0]), ("different subjects", MUTED), ("within-task halves", CATEGORICAL[1])]
    for x, fs in enumerate(FEATURE_SETS):
        d = cross_cos[cross_cos.feature_set == fs]
        vals = [d[d.kind == "same subject"].cosine, d[d.kind == "different subjects"].cosine,
                cos[(cos.feature_set == fs) & cos.kind.str.startswith("within")].cosine]
        for k, ((_, color), v) in enumerate(zip(kinds, vals)):
            pos = x + (k - 1) * 0.27
            a2.boxplot([v], positions=[pos], widths=0.22, showfliers=False, medianprops=dict(color=INK2),
                       boxprops=dict(color=MUTED), whiskerprops=dict(color=MUTED), capprops=dict(color=MUTED))
            a2.scatter(pos + rng.uniform(-0.06, 0.06, len(v)), v, s=6, color=color, alpha=0.7, zorder=3)
    a2.axhline(0, color=INK2, ls=(0, (4, 3)), lw=0.8)
    a2.set_xticks(range(len(FEATURE_SETS)), FEATURE_SETS, fontsize=7)
    a2.set_ylim(-1.05, 1.05)
    a2.set_ylabel("cosine of LDA weights")
    a2.set_title("MATB vs PVT weight vectors", fontsize=8)
    handles = [line_handle(CATEGORICAL[0], "same subject", "o", ls="none"),
               line_handle(MUTED, "different subjects (MATB of one, PVT of another)", "o", ls="none"),
               line_handle(CATEGORICAL[1], "within task: own held-out BA / halves cosine", "_", ls="none")]
    finish(fig, "Is the same day signature used in both tasks?",
           "S1 vs S3 within subject. A shared recording-day signature predicts transfer between tasks well above "
           "50% and same-subject MATB/PVT weights more alike than different subjects'.", handles, ncol=2,
           legend_rows=2)
    save_figure(fig, path)


def plot_cosine(cos, path):
    keys = list(cos.groupby(["task", "feature_set"], sort=False).groups)
    fig, ax = plt.subplots(figsize=(DOUBLE, 2.4))
    rng = np.random.default_rng(0)
    kinds = ["within subject (half 1 vs 2)", "between subjects"]
    for x, (task, fs) in enumerate(keys):
        for k, kind in enumerate(kinds):
            v = cos[(cos.task == task) & (cos.feature_set == fs) & (cos.kind == kind)].cosine
            pos = x + (k - 0.5) * 0.36
            ax.boxplot([v], positions=[pos], widths=0.28, showfliers=False,
                       medianprops=dict(color=INK2), boxprops=dict(color=MUTED),
                       whiskerprops=dict(color=MUTED), capprops=dict(color=MUTED))
            ax.scatter(pos + rng.uniform(-0.08, 0.08, len(v)), v, s=8, color=CATEGORICAL[k], zorder=3)
    ax.axhline(0, color=INK2, ls=(0, (4, 3)), lw=0.8)
    ax.set_xticks(range(len(keys)), [f"{TASKS[t]}\n{fs}" for t, fs in keys], fontsize=7)
    ax.set_ylabel("cosine of LDA weights")
    ax.set_ylim(-1.05, 1.05)
    handles = [line_handle(CATEGORICAL[k], kind, "o", ls="none") for k, kind in enumerate(kinds)]
    finish(fig, "Do subjects' S1-vs-S3 classifiers point the same way?",
           "Cosine similarity of LDA weight vectors (52-dim; features outside a knee subset = 0). Within: "
           "the same subject's two halves; between: every pair of subjects. A shared skill signature "
           "predicts between > 0.", handles)
    save_figure(fig, path)


def plot_day_pairs(pairs, path, feature_sets=FEATURE_SETS, ylim=(40, 101),
                   ylabel="within-subject BA (%)",
                   title="Any two days are separable, with or without learning",
                   subtitle="Within-subject balanced accuracy per pair of sessions (bars: mean; dots: subjects). "
                            "Skill predicts S1-S3 > adjacent pairs and MATB > PVT; a day effect predicts all "
                            "near ceiling."):
    fig, axes = plt.subplots(1, len(feature_sets), figsize=(DOUBLE, 2.5), sharey=True, squeeze=False)
    rng = np.random.default_rng(0)
    labels = [pair_label(p) for p in PAIRS]
    for ax, fs in zip(axes[0], feature_sets):
        for k, task in enumerate(TASKS):
            d = pairs[(pairs.feature_set == fs) & (pairs.task == task)]
            if d.empty:
                continue
            for x, p in enumerate(labels):
                v = 100 * d[d.pair == p].ba
                pos = x + (k - 0.5) * 0.36
                ax.bar(pos, v.mean(), width=0.34, color=CATEGORICAL[k], alpha=0.35)
                ax.scatter(pos + rng.uniform(-0.08, 0.08, len(v)), v, s=8, color=CATEGORICAL[k], zorder=3)
        ax.axhline(50, color=INK2, ls=(0, (4, 3)), lw=0.8)
        ax.set_xticks(range(len(labels)), labels)
        ax.set_ylim(*ylim)
        ax.set_title(fs, fontsize=8)
    axes[0, 0].set_ylabel(ylabel)
    handles = [line_handle(CATEGORICAL[k], TASKS[t], "s", ls="none") for k, t in enumerate(TASKS)]
    finish(fig, title, subtitle, handles)
    save_figure(fig, path)


def plot_coupling(coupling, path, feature_sets=FEATURE_SETS,
                  subtitle="Correlation of the held-out S1-vs-S3 LDA score (positive = proficient) with "
                           "tracking error, within each subject x session x MATB level. Skill predicts rho < 0."):
    fig, axes = plt.subplots(1, len(feature_sets), figsize=(DOUBLE, 2.4), sharey=True, squeeze=False)
    rng = np.random.default_rng(0)
    for ax, fs in zip(axes[0], feature_sets):
        d = coupling[coupling.feature_set == fs]
        for x, s in enumerate(SESSIONS):
            v = d[d.session == s].rho.dropna()
            ax.scatter(x + rng.uniform(-0.15, 0.15, len(v)), v, s=8, color=MUTED, zorder=2)
            if len(v):
                z = np.arctanh(np.clip(v, -0.999, 0.999))
                ci = 1.96 * z.std(ddof=1) / np.sqrt(len(z)) if len(z) > 1 else 0
                ax.errorbar(x, np.tanh(z.mean()), yerr=[[np.tanh(z.mean()) - np.tanh(z.mean() - ci)],
                                                       [np.tanh(z.mean() + ci) - np.tanh(z.mean())]],
                            fmt="o", color=CATEGORICAL[0], ms=5, capsize=3, zorder=3)
        ax.axhline(0, color=INK2, ls=(0, (4, 3)), lw=0.8)
        ax.set_xticks(range(len(SESSIONS)), [f"S{s}" for s in SESSIONS])
        ax.set_title(fs, fontsize=8)
    axes[0, 0].set_ylabel("rho (score, error)")
    handles = [line_handle(MUTED, "subject x MATB level", "o", ls="none"),
               line_handle(CATEGORICAL[0], "mean (Fisher z) with 95% CI", "o", ls="none")]
    finish(fig, "Does the classifier score follow behaviour within a day?", subtitle, handles)
    save_figure(fig, path)


# --------------------------------------------------------------------------- #
def run(subjects=None, workers=None, pop=100, gen=10, pc=0.7, out=None, pm=None, rel_power=False):
    subjects = list(subjects or dl.cog_bci_subjects())
    out = Path(out or RESULTS_DIR)
    nsga = {"pop_size": pop, "n_gen": gen, "pc": pc, "pm": pm}             # pm None = 1/P
    t0 = time.time()
    data, subs = {}, {}
    for task in TASKS:
        print(f"Loading cog_bci {task}, sessions 1-3, subjects {subjects}", flush=True)
        meta, features = load_features(subjects, task)
        features = features[select_features(features.columns, rel_power)]
        data[task] = (meta, features.to_numpy(), list(features.columns))
        subs[task] = [s for s in subjects if s in set(meta.subject)]

    knees = knee_searches(data, subs, nsga, workers or os.cpu_count() or 1)
    names = data["matb"][2]
    transfer_ba, cos = transfer(data, subs, knees)
    pairs = day_pairs(knees)
    coupling = behaviour_coupling(data, subs, knees)
    cross, cross_cos = cross_task(data, subs, knees)
    summary = summarise(transfer_ba, cos, pairs, coupling, cross, cross_cos)

    out.mkdir(parents=True, exist_ok=True)
    knees.assign(features=knees["mask"].map(lambda m: " ".join(n for n, b in zip(names, m) if b))) \
         .drop(columns="mask").to_csv(out / "knee_subsets.csv", index=False)
    transfer_ba.to_csv(out / "transfer_ba.csv", index=False)
    cos.to_csv(out / "weight_cosine.csv", index=False)
    pairs.to_csv(out / "day_pairs.csv", index=False)
    coupling.to_csv(out / "behaviour_coupling.csv", index=False)
    cross.to_csv(out / "cross_task.csv", index=False)
    cross_cos.to_csv(out / "cross_task_cosine.csv", index=False)
    header = (f"subjects: " + "; ".join(f"{t} {subs[t]}" for t in TASKS) +
              f"\nNSGA-II within: pop {pop}, gen {gen}, pc {pc}, pm {pm_label(pm)}, seed 0, knee tol {KNEE_TOL}"
              f"\nfeatures: {'relative power only, no frontal gamma' if rel_power else 'all'} "
              f"({len(data['matb'][2])})\n\n")
    (out / "summary.txt").write_text(header + summary + "\n", encoding="utf-8")
    plot_transfer(transfer_ba, out / "figures" / "transfer_matrix")
    plot_transfer_boxes(transfer_ba, out / "figures" / "transfer_boxplots")
    plot_cosine(cos, out / "figures" / "weight_cosine")
    plot_day_pairs(pairs, out / "figures" / "day_pairs")
    plot_coupling(coupling, out / "figures" / "behaviour_coupling")
    plot_cross_task(cross, cross_cos, cos, out / "figures" / "cross_task")
    print("\n" + header + summary)
    print(f"\nResults in {out} ({time.time() - t0:.0f}s)")
    return {"knees": knees, "transfer": transfer_ba, "cosine": cos, "pairs": pairs, "coupling": coupling,
            "cross_task": cross, "cross_task_cosine": cross_cos}


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--subjects", type=int, nargs="+")
    ap.add_argument("--workers", type=int, default=None, help="processes for the NSGA-II searches "
                                                              "(default: all cores)")
    ap.add_argument("--pop", type=int, default=100)
    ap.add_argument("--gen", type=int, default=10)
    ap.add_argument("--pc", type=float, default=0.7)
    ap.add_argument("--rel-power", action="store_true",
                    help="use only the relative band powers, without frontal gamma (24 features)")
    ap.add_argument("--pm", type=pm_value, default=None,
                    help="per-bit mutation probability, a number in (0, 1] or 1/P (default: 1/P)")
    ap.add_argument("--out")
    args = ap.parse_args()
    run(args.subjects, args.workers, args.pop, args.gen, args.pc, args.out, pm=args.pm,
        rel_power=args.rel_power)


if __name__ == "__main__":
    main()
