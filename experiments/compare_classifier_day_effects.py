"""Compare classifiers on the cross-subject day/session effect (cog_bci, MATB vs the PVT control).

Reads the output folders of experiments/day_confound_cross.py, one per classifier (run with
the same folds and NSGA-II setting, e.g. LSSO/LSSO, pc 0.5, pm 1/P, pop 100, gen 10), and asks
whether a classifier relies less on the session effect shared by both tasks:

  MATB S1-S3      held-out BA on MATB (proficiency + day)
  PVT S1-S3       held-out BA on the PVT control (nothing to learn: day only)
  MATB -> PVT     the MATB classifier tested on the held-out subject's PVT (day signal in the MATB model)
  margin          MATB S1-S3 minus MATB -> PVT: the part of the MATB accuracy not explained by the day
  score corr.     correlation of the MATB and PVT classifiers' scores on the same held-out epochs (same fold)
  rho S1 / all    score vs tracking error within subject x session x level (skill predicts rho < 0)

A classifier reduces the day effect if its MATB BA stays up while PVT BA and MATB -> PVT transfer
fall towards 0.5 (larger margin, lower score correlation).

Outputs (default results/day_confound_cross/classifier_comparison/):
  table.csv          classifier x feature set: the measures above (+ Wilcoxon p vs 0.5)
  paired_tests.csv   per-subject paired Wilcoxon tests of each classifier against the first one
  per_subject.csv    classifier x feature set x subject: MATB, PVT, MATB -> PVT BA and the margin
  classifier_day_effects.png/.pdf

Usage:
  python experiments/compare_classifier_day_effects.py \
      --runs lda=results/day_confound_cross/lsso_lsso_lda svm=results/day_confound_cross/lsso_lsso_svm \
             mlp=results/day_confound_cross/lsso_lsso_mlp
"""
import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

from utils.plotting.plotting import (CATEGORICAL, DOUBLE, INK2, band_handle, finish, line_handle,
                                     percent_axis, save_figure)

OUT = PROJECT_ROOT / "results" / "day_confound_cross" / "classifier_comparison"
FEATURE_SETS = ("all features", "NSGA-II outer-fold knee")
MEASURES = {"matb": "MATB S1-S3", "pvt": "PVT S1-S3 (control)", "transfer": "MATB → PVT transfer"}


def _p(v, ref=0.5):
    v = np.asarray(v, float) - ref
    v = v[np.isfinite(v)]
    return float(wilcoxon(v).pvalue) if len(v) >= 3 and not np.allclose(v, 0) else np.nan


def load_run(name, folder):
    folder = Path(folder)
    pairs = pd.read_csv(folder / "day_pairs.csv")
    cross = pd.read_csv(folder / "cross_task.csv")
    s13 = pairs[pairs.pair == "S1-S3"].pivot_table(index=["feature_set", "subject"], columns="task", values="ba")
    to_pvt = cross[cross.direction.str.startswith("MATB")].set_index(["feature_set", "subject"]).ba
    to_matb = cross[cross.direction.str.startswith("PVT")].set_index(["feature_set", "subject"]).ba
    per_subject = pd.DataFrame({"matb": s13["matb"], "pvt": s13["pvt"], "transfer": to_pvt,
                                "transfer_pvt_to_matb": to_matb}).reset_index()
    per_subject["margin"] = per_subject.matb - per_subject.transfer
    per_subject.insert(0, "classifier", name)

    adjacent = (pairs[(pairs.task == "matb")].pivot_table(index=["feature_set", "subject"], columns="pair",
                                                         values="ba"))
    coupling = pd.read_csv(folder / "behaviour_coupling.csv")
    corr_path = folder / "cross_task_score_corr.csv"
    corr = pd.read_csv(corr_path) if corr_path.exists() else None
    rows = []
    for fs, d in per_subject.groupby("feature_set", sort=False):
        a = adjacent.loc[fs]
        c = coupling[coupling.feature_set == fs]
        row = {"classifier": name, "feature_set": fs, "n_subjects": len(d)}
        for m in ("matb", "pvt", "transfer", "transfer_pvt_to_matb"):
            row[m] = d[m].mean()
            row[f"{m}_p_vs_0.5"] = _p(d[m])
        row["margin"] = d.margin.mean()
        row["margin_p_vs_0"] = _p(d.margin, 0.0)
        row["s13_vs_adjacent_p"] = _p(a["S1-S3"] - a[["S1-S2", "S2-S3"]].mean(axis=1), 0.0)
        if corr is not None:
            same = corr[(corr.feature_set == fs) & (corr.kind == "same fold")].score_corr
            diff = corr[(corr.feature_set == fs) & (corr.kind == "different folds")].score_corr
            row["score_corr_same_fold"], row["score_corr_different_folds"] = same.mean(), diff.mean()
        row["rho_all"] = c.rho.mean()
        row["rho_S1"] = c[c.session == 1].rho.mean()
        rows.append(row)
    return pd.DataFrame(rows), per_subject


def paired_tests(per_subject, reference):
    rows = []
    ref = per_subject[per_subject.classifier == reference].set_index(["feature_set", "subject"])
    for name, g in per_subject[per_subject.classifier != reference].groupby("classifier", sort=False):
        g = g.set_index(["feature_set", "subject"])
        for fs in FEATURE_SETS:
            if fs not in g.index.get_level_values(0):
                continue
            for m in ("matb", "pvt", "transfer", "margin"):
                a, b = g.loc[fs, m], ref.loc[fs, m].reindex(g.loc[fs].index)
                rows.append({"classifier": name, "vs": reference, "feature_set": fs, "measure": m,
                             "mean_diff": float((a - b).mean()), "n_higher": int((a > b).sum()), "n": int(len(a)),
                             "wilcoxon_p": _p(a - b, 0.0)})
    return pd.DataFrame(rows)


def plot(per_subject, path):
    names = list(dict.fromkeys(per_subject.classifier))
    fig, axes = plt.subplots(1, len(FEATURE_SETS), figsize=(DOUBLE, 3.0), sharey=True)
    rng = np.random.default_rng(0)
    width = 0.8 / len(names)
    for ax, fs in zip(axes, FEATURE_SETS):
        d = per_subject[per_subject.feature_set == fs]
        for i, name in enumerate(names):
            g = d[d.classifier == name]
            for j, m in enumerate(MEASURES):
                x = j + (i - (len(names) - 1) / 2) * width
                ax.bar(x, 100 * g[m].mean(), width * 0.9, color=CATEGORICAL[i], alpha=0.45, zorder=2)
                ax.scatter(x + rng.uniform(-width * 0.25, width * 0.25, len(g)), 100 * g[m], s=7,
                           color=CATEGORICAL[i], zorder=3, lw=0)
                ax.text(x, 100 * g[m].mean() + 1.5, f"{100 * g[m].mean():.0f}", ha="center", va="bottom",
                        fontsize=6, color=INK2)
        ax.axhline(50, color=INK2, ls=(0, (4, 3)), lw=0.9, zorder=1)
        ax.set_xticks(range(len(MEASURES)), [v.replace(" (control)", "\n(control)") for v in MEASURES.values()],
                      fontsize=7)
        ax.set_ylim(20, 103)
        ax.grid(axis="x", visible=False)
        percent_axis(ax)
        ax.set_title("all features" if fs == "all features" else "NSGA-II knee subset (per outer fold)", fontsize=8)
    axes[0].set_ylabel("held-out BA")
    handles = [band_handle(CATEGORICAL[i], n.upper(), alpha=0.6) for i, n in enumerate(names)]
    handles.append(line_handle(INK2, "chance (50%)", ls=(0, (4, 3)), lw=0.9))
    save_figure(finish(fig, "Does the classifier change how much it relies on the session (day) effect?",
                       "Cross-subject (LSSO outer folds) balanced accuracy, bars: mean, dots: held-out subjects. "
                       "Less day effect = MATB stays high while the PVT control and MATB→PVT transfer fall "
                       "towards 50%.", handles, ncol=len(handles)), path)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--runs", nargs="+", required=True, metavar="NAME=DIR",
                    help="day_confound_cross.py output folders; the first is the reference of the paired tests")
    ap.add_argument("--out", type=Path, default=OUT)
    args = ap.parse_args()
    runs = [r.split("=", 1) for r in args.runs]
    tables, subjects = zip(*(load_run(name, folder) for name, folder in runs))
    table, per_subject = pd.concat(tables, ignore_index=True), pd.concat(subjects, ignore_index=True)
    tests = paired_tests(per_subject, runs[0][0])
    args.out.mkdir(parents=True, exist_ok=True)
    table.to_csv(args.out / "table.csv", index=False)
    per_subject.to_csv(args.out / "per_subject.csv", index=False)
    tests.to_csv(args.out / "paired_tests.csv", index=False)
    plot(per_subject, args.out / "classifier_day_effects")
    cols = ["classifier", "feature_set", "matb", "pvt", "transfer", "margin", "score_corr_same_fold",
            "s13_vs_adjacent_p", "rho_S1"]
    print(table[[c for c in cols if c in table]].round(3).to_string(index=False))
    if len(tests):
        print("\npaired tests vs " + runs[0][0] + ":\n" + tests.round(3).to_string(index=False))
    print(f"\n-> {args.out}")


if __name__ == "__main__":
    main()
