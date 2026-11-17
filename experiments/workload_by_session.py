"""cog_bci: easy vs difficult MATB workload, classified separately within each of the
three practice sessions. Does the workload signature change with practice?

Both classes of every comparison come from the same session (same day, same cap), so
a day-to-day offset cannot create or remove the effect, unlike novice (S1) vs
proficient (S3) classification (see experiments/session2_check.py). Learning is
measured as the change of the easy-vs-difficult contrast across sessions: with
practice the difficult condition should cost less effort ("neural efficiency"), so
its separation from easy should shrink; and that shrinkage should be larger for the
subjects whose tracking performance improved more.

Per subject and session (features z-scored per subject-session; easy = 0,
difficult = 1, medium dropped unless --levels says otherwise): train on the first
half of each run, test on the second, and back. Two held-out measures:
  ba       balanced accuracy (can saturate near 1)
  dprime   separation of the classifier's decision scores on the held-out half,
           (mean_difficult - mean_easy) / pooled SD (does not saturate)
plus a per-feature effect size (Cohen's d, difficult - easy, all epochs of the session).
Learning effect per subject: dprime_S3 - dprime_S1, compared with the improvement of
difficult-level tracking error, (err_S1 - err_S3) / err_S1.

Outputs (results/workload_by_session/<classifier>/):
  per_session.csv     subject x session x feature set: ba, dprime, tracking error
  feature_effects.csv subject x session x feature: Cohen's d
  summary.csv         per feature set: mean ba / dprime per session, Friedman test over
                      sessions, Wilcoxon S1 vs S3, Spearman (change vs behavioural gain)
  mean_abs_effect_per_subject.csv, effect_summary.csv
                      mean |d| over all features per subject x session, and the same tests
  figures/            separation_by_session, change_vs_learning, feature_effects

Usage:  python experiments/workload_by_session.py [--classifier lda] [--subjects 1 2 3]
                                                  [--levels easy difficult]
"""
import argparse
import sys
import warnings
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import friedmanchisquare, spearmanr, wilcoxon
from sklearn.exceptions import ConvergenceWarning

from utils import dataloader as dl
from utils.classifiers import make_classifier
from utils.data_preparation import cog_bci_epochs, empty_regions, log_band_power
from utils.features import workload_features
from utils.metrics import balanced_accuracy
from utils.plotting.plotting import (CATEGORICAL, DIVERGING_CMAP, DOUBLE, INK2, MUTED, classifier_style, finish,
                      line_handle, pretty_feature, save_figure)

RESULTS_DIR = PROJECT_ROOT / "results" / "workload_by_session"
SESSIONS = (1, 2, 3)


def load_features(subjects):
    """meta + features for sessions 1-3, z-scored per subject-session (both classes of
    every comparison come from one session, so per-session scaling removes day offsets
    without touching the contrast)."""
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
        print(f"  subject {item['meta'].subject.iloc[0]}: {len(bp)} epochs, "
              f"bad channels {[channels[i] for i in item['bad']]}", flush=True)
    meta = pd.concat(metas, ignore_index=True)
    return workload_features({"bp": np.concatenate(bps), "meta": meta}, channels=channels,
                             extra=pd.concat(extras, ignore_index=True))   # per subject-session


def scores(clf, X):
    """Continuous decision score for class 1 (decision_function or P(class 1))."""
    if hasattr(clf, "decision_function"):
        s = np.asarray(clf.decision_function(X))
        return s if s.ndim == 1 else s[:, 1] - s[:, 0]
    return clf.predict_proba(X)[:, 1]


def evaluate(X, y, half, classifier):
    """Held-out BA and decision-score d' (difficult - easy), averaged over both half-folds."""
    bas, dps = [], []
    for train_half in (1, 2):
        tr, te = half == train_half, half != train_half
        clf = make_classifier(classifier)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", ConvergenceWarning)
            clf.fit(X[tr], y[tr])
        bas.append(balanced_accuracy(y[te], clf.predict(X[te]), n_classes=2))
        s = scores(clf, X[te])
        a, b = s[y[te] == 0], s[y[te] == 1]
        dps.append((b.mean() - a.mean()) / np.sqrt((a.var(ddof=1) + b.var(ddof=1)) / 2))
    return float(np.mean(bas)), float(np.mean(dps))


def cohens_d(F, y):
    a, b = F[y == 0], F[y == 1]
    sd = np.sqrt((a.var(ddof=1) + b.var(ddof=1)) / 2)
    return (b.mean() - a.mean()) / sd.where(sd > 0, np.nan)


def run(subjects=None, classifier="lda", levels=("easy", "difficult"), out=None):
    subjects = list(subjects or dl.cog_bci_subjects())
    low, high = levels
    out = Path(out or RESULTS_DIR / classifier)
    print(f"Loading cog_bci sessions 1-3 for subjects {subjects}")
    meta, features = load_features(subjects)
    subjects = [s for s in subjects if s in set(meta.subject)]      # minus excluded
    keep = meta.condition.isin(levels).to_numpy()
    meta, features = meta[keep], features[keep]
    y_all = (meta.condition == high).astype(int)
    eeg = [n for n in features.columns if n.startswith(("abs_", "rel_"))]
    sets = {"all": list(features.columns), "EEG only": eeg,
            "ECG only": [n for n in features.columns if n not in eeg]}

    rows, effects = [], []
    for s in subjects:
        for k in SESSIONS:
            idx = ((meta.subject == s) & (meta.session == k)).to_numpy()
            m, y = meta[idx], y_all[idx].to_numpy()
            err = m.groupby("condition").tracking_error.mean()
            for fs, cols in sets.items():
                ba, dp = evaluate(features.loc[m.index, cols].to_numpy(), y, m.half.to_numpy(), classifier)
                rows.append({"feature_set": fs, "subject": s, "session": k, "ba": ba, "dprime": dp,
                             f"err_{low}": err[low], f"err_{high}": err[high]})
            d = cohens_d(features.loc[m.index], pd.Series(y, index=m.index))
            effects.append(pd.DataFrame({"subject": s, "session": k, "feature": d.index, "d": d.values}))
    per_session = pd.DataFrame(rows)
    effects = pd.concat(effects, ignore_index=True)

    summary = []
    for fs in sets:
        d = per_session[per_session.feature_set == fs]
        wide = d.pivot(index="subject", columns="session", values=["ba", "dprime", f"err_{high}"])
        row = {"feature_set": fs, "n_features": len(sets[fs]), "n_subjects": len(wide)}
        for metric in ("ba", "dprime"):
            for k in SESSIONS:
                row[f"{metric}_S{k}"] = wide[metric][k].mean()
            if len(wide) >= 3:
                row[f"{metric}_friedman_p"] = friedmanchisquare(*[wide[metric][k] for k in SESSIONS]).pvalue
                row[f"{metric}_wilcoxon_S1_S3_p"] = wilcoxon(wide[metric][1], wide[metric][3]).pvalue
        change = wide["dprime"][3] - wide["dprime"][1]
        gain = (wide[f"err_{high}"][1] - wide[f"err_{high}"][3]) / wide[f"err_{high}"][1]
        row["subjects_dprime_decreased"] = f"{int((change < 0).sum())}/{len(change)}"
        if len(wide) >= 3:
            rho, p = spearmanr(change, gain)
            row["rho_dprime_change_vs_gain"], row["p_rho"] = rho, p
        summary.append(row)
    summary = pd.DataFrame(summary)

    # Effect-size summary: mean |Cohen's d| over features, per subject and session.
    abs_d = effects.assign(d=effects.d.abs()).groupby(["subject", "session"]).d.mean().unstack()
    gain_all = per_session[per_session.feature_set == "all"].pivot(index="subject", columns="session",
                                                                    values=f"err_{high}")
    effect_summary = {"n_subjects": len(abs_d), **{f"mean_abs_d_S{k}": abs_d[k].mean() for k in SESSIONS},
                      "subjects_decreased_S1_S3": f"{int((abs_d[3] < abs_d[1]).sum())}/{len(abs_d)}"}
    if len(abs_d) >= 3:
        effect_summary["friedman_p"] = friedmanchisquare(*[abs_d[k] for k in SESSIONS]).pvalue
        effect_summary["wilcoxon_S1_S3_p"] = wilcoxon(abs_d[1], abs_d[3]).pvalue
        effect_summary["rho_change_vs_gain"], effect_summary["p_rho"] = spearmanr(
            abs_d[3] - abs_d[1], (gain_all[1] - gain_all[3]) / gain_all[1])
    effect_summary = pd.DataFrame([effect_summary])

    out.mkdir(parents=True, exist_ok=True)
    per_session.to_csv(out / "per_session.csv", index=False)
    effects.to_csv(out / "feature_effects.csv", index=False)
    summary.to_csv(out / "summary.csv", index=False)
    abs_d.add_prefix("S").to_csv(out / "mean_abs_effect_per_subject.csv")
    effect_summary.to_csv(out / "effect_summary.csv", index=False)
    plot_separation(per_session, classifier, levels, out / "figures" / "separation_by_session")
    plot_change(per_session, high, out / "figures" / "change_vs_learning")
    plot_effects(effects, levels, out / "figures" / "feature_effects")

    with pd.option_context("display.width", 220, "display.max_columns", 40, "display.precision", 3):
        print("\nPer subject and session:")
        print(per_session.pivot_table(index=["feature_set", "subject"], columns="session",
                                      values=["ba", "dprime"]).round(2).to_string())
        print("\nSummary:")
        print(summary.T.to_string(header=False))
        print("\nMean |Cohen's d| over all features, per subject:")
        print(abs_d.round(2).to_string())
        print(effect_summary.T.to_string(header=False))
    print(f"\nResults in {out}")
    return {"per_session": per_session, "feature_effects": effects, "summary": summary}


def plot_separation(per_session, classifier, levels, path):
    sets = list(dict.fromkeys(per_session.feature_set))
    fig, axes = plt.subplots(2, len(sets), figsize=(DOUBLE, 4.2), sharex=True, squeeze=False)
    color = classifier_style(classifier)["color"]
    for j, fs in enumerate(sets):
        d = per_session[per_session.feature_set == fs]
        for i, (metric, label) in enumerate([("ba", "held-out BA"), ("dprime", "held-out d′")]):
            ax = axes[i, j]
            W = d.pivot(index="subject", columns="session", values=metric)
            for s, row in W.iterrows():
                ax.plot(SESSIONS, row.to_numpy(), color=MUTED, lw=1, marker="o", ms=3)
            ax.plot(SESSIONS, W.mean().to_numpy(), color=color, lw=2, marker="o", ms=5)
            if metric == "ba":
                ax.axhline(0.5, color=INK2, ls=(0, (4, 3)), lw=0.8)
                ax.set_ylim(0.4, 1.02)
                ax.set_title(fs, fontsize=8.5)
            ax.set_xticks(SESSIONS, ["S1", "S2", "S3"])
            if j == 0:
                ax.set_ylabel(label)
    handles = [line_handle(MUTED, "one subject", "o"),
               line_handle(color, f"mean ({classifier_style(classifier)['label']})", "o"),
               line_handle(INK2, "chance", ls=(0, (4, 3)))]
    finish(fig, f"{levels[0].capitalize()} vs {levels[1]} within each practice session",
           "Train on one half of each run, test on the other, separately per session. "
           "Neural efficiency predicts the separation to shrink from S1 to S3.", handles)
    save_figure(fig, path)


def plot_change(per_session, high, path):
    sets = list(dict.fromkeys(per_session.feature_set))
    fig, axes = plt.subplots(1, len(sets), figsize=(DOUBLE, 2.5), sharey=True, squeeze=False)
    for ax, fs in zip(axes[0], sets):
        W = per_session[per_session.feature_set == fs].pivot(index="subject", columns="session")
        change = W["dprime"][3] - W["dprime"][1]
        gain = 100 * (W[f"err_{high}"][1] - W[f"err_{high}"][3]) / W[f"err_{high}"][1]
        ax.axhline(0, color=INK2, lw=0.8)
        ax.scatter(gain, change, s=26, color=CATEGORICAL[0], zorder=3)
        for s in change.index:
            ax.annotate(str(s), (gain[s], change[s]), xytext=(3, 2), textcoords="offset points",
                        fontsize=6.5, color=INK2)
        rho = spearmanr(gain, change)[0] if len(change) >= 3 else np.nan
        ax.set_title(f"{fs}\nρ = {rho:.2f} (n = {len(change)})", fontsize=8)
        ax.set_xlabel(f"{high} tracking error\nreduction S1→S3 (%)")
    axes[0, 0].set_ylabel("d′ change S1→S3")
    finish(fig, "Does the workload contrast change more for those who learned more?",
           "Learning predicts points below 0 (contrast shrinks), lower for larger behavioural gains "
           "(negative ρ).")
    save_figure(fig, path)


def plot_effects(effects, levels, path, top=14):
    mean = effects.groupby(["feature", "session"]).d.mean().unstack()
    mean = mean.loc[mean.abs().mean(axis=1).sort_values(ascending=False).index[:top]]   # unbiased: all sessions
    fig, ax = plt.subplots(figsize=(DOUBLE * 0.6, 0.22 * top + 1.2))
    lim = np.nanmax(np.abs(mean.to_numpy()))
    im = ax.imshow(mean.to_numpy(), cmap=DIVERGING_CMAP.reversed(), vmin=-lim, vmax=lim, aspect="auto")
    for (i, j), v in np.ndenumerate(mean.to_numpy()):
        ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=6.5,
                color="white" if abs(v) > 0.6 * lim else INK2)
    ax.set_xticks(range(3), ["S1", "S2", "S3"])
    ax.set_yticks(range(len(mean)), [pretty_feature(f) for f in mean.index], fontsize=7)
    ax.grid(False)
    fig.colorbar(im, ax=ax, fraction=0.05, pad=0.02, label=f"Cohen's d ({levels[1]} − {levels[0]})")
    finish(fig, "Workload effect per feature and session",
           f"Mean over subjects; the {top} features with the largest mean |d| over the three sessions. "
           "Learning predicts the effects to fade toward 0 by S3.")
    save_figure(fig, path)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--classifier", default="lda")
    ap.add_argument("--subjects", type=int, nargs="+")
    ap.add_argument("--levels", nargs=2, default=["easy", "difficult"],
                    choices=["easy", "medium", "difficult"], help="low and high workload level")
    ap.add_argument("--out")
    args = ap.parse_args()
    run(args.subjects, args.classifier, tuple(args.levels), args.out)


if __name__ == "__main__":
    main()
