"""Session-2 check for cog_bci: does the novice (S1) vs proficient (S3) classifier
track skill, or only "which day"?

S1 and S3 are a week of practice apart, but also two different days (cap placement,
impedance, mood). A classifier can separate any two days, so high S1-vs-S3 accuracy
alone does not show that it learned skill. Session 2 (one week of practice in
between) was never used for training. If the classifier tracks skill:
  1. the share of S2 epochs called "proficient" lies between those of S1 and S3, and
  2. where S2 lands between S1 and S3 (neural position) follows where the subject's
     S2 tracking error lands between S1 and S3 (behavioural position).
A pure day effect predicts neither. (1) alone is also consistent with any monotonic
drift over the weeks, so (2) is the more specific evidence.

Per subject, feature set and fold: train on one half of every S1 and S3 MATB run,
predict the other half of S1 and S3 (held out) and all of S2; the two folds are
averaged. Positions: neural = (p2 - p1) / (p3 - p1), behavioural = (e1 - e2) / (e1 - e3)
with p = share called proficient and e = mean tracking error; 0 = like S1, 1 = like S3.
A position is only defined (used in the correlations) when S1 and S3 differ enough:
p3 - p1 >= MIN_NEURAL_GAP and e1 - e3 >= MIN_BEHAV_GAP * e1.

Feature sets: all features, EEG only, ECG only and, if a finished NSGA-II run exists
(experiments/run_nsga2.py --dataset cog_bci), its knee subset.

Outputs (results/session2/<classifier>/):
  per_level.csv     subject x MATB level x feature set: p_S1..p_S3, err_S1..err_S3, positions
  per_subject.csv   the same pooled over levels
  summary.csv       per feature set: held-out S1-vs-S3 BA, mean p per session, subjects
                    with p1 < p2 < p3, Spearman rho (neural vs behavioural position)
  figures/          proficient_share (per subject, S1 -> S2 -> S3), positions (scatter)

Usage:  python experiments/session2_check.py [--classifier lda] [--subjects 1 2 3]
                                             [--nsga2-run results/nsga2/cog_bci/none/lda_seed0]
"""
import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from utils import dataloader as dl
from utils.classifiers import fit_predict
from utils.data_preparation import DATASET_SPECS, cog_bci_epochs, empty_regions, log_band_power
from utils.features import workload_features
from utils.metrics import balanced_accuracy
from utils.plotting.plotting import (CATEGORICAL, DOUBLE, INK2, MUTED, classifier_style, finish, line_handle,
                      percent_axis, save_figure)

RESULTS_DIR = PROJECT_ROOT / "results" / "session2"
NSGA2_DIR = PROJECT_ROOT / "results" / "nsga2" / "cog_bci" / "none"
SESSIONS = (1, 2, 3)
MIN_NEURAL_GAP = 0.2          # p3 - p1 needed for a defined neural position
MIN_BEHAV_GAP = 0.05          # (e1 - e3) / e1 needed for a defined behavioural position


def load_features(subjects):
    """meta + z-scored features for sessions 1-3 (z-scored per subject over all three
    sessions; bad channels = union over the three sessions)."""
    metas, bps, extras, channels = [], [], [], None
    for item in cog_bci_epochs(subjects, sessions=SESSIONS):
        empty = empty_regions(item["channels"], item["bad"])
        if empty:                                   # region features would be NaN (as in prepare)
            print(f"  subject {item['meta'].subject.iloc[0]} excluded, no good channel in "
                  f"region(s) {', '.join(empty)}", flush=True)
            continue
        bp = log_band_power(item["epochs"])
        if item["bad"]:
            bp[:, item["bad"], :] = np.nan
        channels = item["channels"]
        metas.append(item["meta"]); bps.append(bp); extras.append(item["extra"])
        print(f"  subject {item['meta'].subject.iloc[0]}: {len(bp)} epochs", flush=True)
    meta = pd.concat(metas, ignore_index=True)
    meta, features = workload_features({"bp": np.concatenate(bps), "meta": meta}, channels=channels,
                                       extra=pd.concat(extras, ignore_index=True),
                                       zscore_by=DATASET_SPECS["cog_bci"]["zscore_by"])
    return meta, features


def feature_sets(names, nsga2_run):
    eeg = [n for n in names if n.startswith(("abs_", "rel_"))]
    sets = {"all": list(names), "EEG only": eeg, "ECG only": [n for n in names if n not in eeg]}
    info = Path(nsga2_run) / "nsga2_results.json" if nsga2_run else None
    if info is not None and info.exists():
        knee = json.loads(info.read_text())["knee_features"]
        if knee:                                   # None for cv lsso / loso runs (no final front)
            sets[f"NSGA-II knee ({len(knee)})"] = knee
        else:
            print(f"  {nsga2_run} has no knee subset (use a --cv final run): skipped")
    elif nsga2_run:
        print(f"  no NSGA-II run at {nsga2_run}: knee subset skipped")
    return sets


def predict_sessions(meta, features, subject, cols, classifier):
    """Share of epochs called proficient per (session, condition), averaged over the two
    half-folds, and the held-out S1-vs-S3 balanced accuracy."""
    m = meta[meta.subject == subject]
    X = features.loc[m.index, cols].to_numpy()
    shares, bas = [], []
    for train_half in (1, 2):
        train = (m.session.isin([1, 3]) & (m.half == train_half)).to_numpy()
        test = ((m.session.isin([1, 3]) & (m.half != train_half)) | (m.session == 2)).to_numpy()
        pred = fit_predict(classifier, {}, X[train], m.label.to_numpy()[train], X[test])
        t = m[test].assign(pred=pred)
        held = t.session != 2
        bas.append(balanced_accuracy(t.label[held].to_numpy(), t.pred[held].to_numpy(), n_classes=2))
        shares.append(t.groupby(["session", "condition"]).pred.mean())
    return pd.concat(shares, axis=1).mean(axis=1), float(np.mean(bas))


def positions(df):
    p1, p2, p3 = df.p_S1, df.p_S2, df.p_S3
    e1, e2, e3 = df.err_S1, df.err_S2, df.err_S3
    ok_n, ok_b = (p3 - p1) >= MIN_NEURAL_GAP, (e1 - e3) >= MIN_BEHAV_GAP * e1
    return df.assign(neural_pos=((p2 - p1) / (p3 - p1)).where(ok_n),
                     behav_pos=((e1 - e2) / (e1 - e3)).where(ok_b),
                     intermediate=(p1 < p2) & (p2 < p3))


def spearman(df):
    d = df.dropna(subset=["neural_pos", "behav_pos"])
    if len(d) < 3:
        return np.nan, np.nan, len(d)
    rho, p = spearmanr(d.neural_pos, d.behav_pos)
    return rho, p, len(d)


def run(subjects=None, classifier="lda", nsga2_run=None, out=None):
    subjects = list(subjects or dl.cog_bci_subjects())
    nsga2_run = nsga2_run if nsga2_run is not None else NSGA2_DIR / f"{classifier}_seed0"
    out = Path(out or RESULTS_DIR / classifier)
    print(f"Loading cog_bci sessions 1-3 for subjects {subjects}")
    meta, features = load_features(subjects)
    subjects = [s for s in subjects if s in set(meta.subject)]      # minus excluded
    err = meta.groupby(["subject", "session", "condition"]).tracking_error.mean()
    sets = feature_sets(list(features.columns), nsga2_run)

    rows, bas = [], []
    for fs, cols in sets.items():
        for s in subjects:
            share, ba = predict_sessions(meta, features, s, cols, classifier)
            bas.append({"feature_set": fs, "subject": s, "ba_s1_vs_s3": ba})
            for c in sorted(meta.condition.unique()):
                rows.append({"feature_set": fs, "subject": s, "condition": c,
                             **{f"p_S{k}": share[k, c] for k in SESSIONS},
                             **{f"err_S{k}": err[s, k, c] for k in SESSIONS}})
    per_level = positions(pd.DataFrame(rows))
    num = [f"p_S{k}" for k in SESSIONS] + [f"err_S{k}" for k in SESSIONS]
    per_subject = positions(per_level.groupby(["feature_set", "subject"], sort=False)[num].mean().reset_index())
    bas = pd.DataFrame(bas)

    summary = []
    for fs in sets:
        sub, lvl = per_subject[per_subject.feature_set == fs], per_level[per_level.feature_set == fs]
        rho_s, p_s, n_s = spearman(sub)
        rho_l, p_l, n_l = spearman(lvl)
        summary.append({"feature_set": fs, "n_features": len(sets[fs]),
                        "ba_s1_vs_s3": bas[bas.feature_set == fs].ba_s1_vs_s3.mean(),
                        **{f"mean_p_S{k}": sub[f"p_S{k}"].mean() for k in SESSIONS},
                        "subjects_intermediate": f"{int(sub.intermediate.sum())}/{len(sub)}",
                        "levels_intermediate": f"{int(lvl.intermediate.sum())}/{len(lvl)}",
                        "rho_subjects": rho_s, "p_subjects": p_s, "n_subjects_defined": n_s,
                        "rho_levels": rho_l, "p_levels": p_l, "n_levels_defined": n_l})
    summary = pd.DataFrame(summary)

    out.mkdir(parents=True, exist_ok=True)
    per_level.to_csv(out / "per_level.csv", index=False)
    per_subject.merge(bas, on=["feature_set", "subject"]).to_csv(out / "per_subject.csv", index=False)
    summary.to_csv(out / "summary.csv", index=False)
    plot_shares(per_subject, classifier, out / "figures" / "proficient_share")
    plot_positions(per_subject, per_level, classifier, out / "figures" / "positions")

    with pd.option_context("display.width", 200, "display.max_columns", 30, "display.precision", 2):
        print("\nPer subject (pooled over MATB levels):")
        print(per_subject[["feature_set", "subject", "p_S1", "p_S2", "p_S3", "err_S1", "err_S2",
                           "err_S3", "neural_pos", "behav_pos"]].to_string(index=False))
        print("\nSummary:")
        print(summary.to_string(index=False))
    print(f"\nResults in {out}")
    return {"per_level": per_level, "per_subject": per_subject, "summary": summary}


def plot_shares(per_subject, classifier, path,
                subtitle="Share of epochs the S1 (novice) vs S3 (proficient) classifier calls proficient; "
                         "S1/S3 = held-out halves, S2 never trained on. Skill predicts S1 < S2 < S3."):
    sets = list(dict.fromkeys(per_subject.feature_set))
    fig, axes = plt.subplots(1, len(sets), figsize=(DOUBLE, 2.5), sharey=True, squeeze=False)
    color = classifier_style(classifier)["color"]
    for ax, fs in zip(axes[0], sets):
        d = per_subject[per_subject.feature_set == fs]
        P = 100 * d[[f"p_S{k}" for k in SESSIONS]].to_numpy()
        for row, s in zip(P, d.subject):
            ax.plot(SESSIONS, row, color=MUTED, lw=1, marker="o", ms=3)
            ax.annotate(str(s), (3, row[-1]), xytext=(3, 0), textcoords="offset points",
                        va="center", fontsize=6.5, color=INK2)
        ax.plot(SESSIONS, P.mean(0), color=color, lw=2, marker="o", ms=5)
        ax.set_xticks(SESSIONS, ["S1", "S2", "S3"])
        ax.set_xlim(0.8, 3.3)
        ax.set_ylim(-3, 103)
        ax.set_title(fs, fontsize=8.5)
        percent_axis(ax)
    axes[0, 0].set_ylabel('epochs called "proficient"')
    handles = [line_handle(MUTED, "one subject (number at line end)", "o"),
               line_handle(color, f"mean ({classifier_style(classifier)['label']})", "o")]
    finish(fig, "Session 2 sits between novice and proficient?", subtitle, handles)
    save_figure(fig, path)


def plot_positions(per_subject, per_level, classifier, path):
    sets = list(dict.fromkeys(per_subject.feature_set))
    fig, axes = plt.subplots(1, len(sets), figsize=(DOUBLE, 2.6), sharey=True, squeeze=False)
    for ax, fs in zip(axes[0], sets):
        lv = per_level[per_level.feature_set == fs].dropna(subset=["neural_pos", "behav_pos"])
        sb = per_subject[per_subject.feature_set == fs].dropna(subset=["neural_pos", "behav_pos"])
        ax.axhspan(0, 1, color=CATEGORICAL[0], alpha=0.06, lw=0)
        ax.plot([-0.5, 1.5], [-0.5, 1.5], color=INK2, ls=(0, (4, 3)), lw=0.8)
        ax.scatter(lv.behav_pos, lv.neural_pos, s=12, color=MUTED, zorder=2)
        ax.scatter(sb.behav_pos, sb.neural_pos, s=26, color=CATEGORICAL[0], zorder=3)
        rho, p, n = spearman(sb)
        ax.set_title(f"{fs}\nρ = {rho:.2f} (n = {n})" if n >= 3 else f"{fs}\nn = {n}", fontsize=8)
        ax.set_xlim(-0.6, 1.6)
        ax.set_ylim(-1.1, 2.1)
        ax.set_xlabel("behavioural position of S2")
    axes[0, 0].set_ylabel("neural position of S2")
    handles = [line_handle(CATEGORICAL[0], "subject (pooled levels)", "o", ls="none"),
               line_handle(MUTED, "subject x MATB level", "o", ls="none"),
               line_handle(INK2, "neural = behavioural", ls=(0, (4, 3)))]
    finish(fig, "Does the classifier's S2 position follow tracking performance?",
           "0 = like S1, 1 = like S3. Behavioural = (e1 - e2)/(e1 - e3) of tracking error; neural = "
           "(p2 - p1)/(p3 - p1) of the proficient share. Shaded: S2 between S1 and S3.", handles)
    save_figure(fig, path)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--classifier", default="lda")
    ap.add_argument("--subjects", type=int, nargs="+")
    ap.add_argument("--nsga2-run", help="NSGA-II run directory for the knee subset "
                                        "(default results/nsga2/cog_bci/none/<classifier>_seed0)")
    ap.add_argument("--out")
    args = ap.parse_args()
    run(args.subjects, args.classifier, args.nsga2_run, args.out)


if __name__ == "__main__":
    main()
