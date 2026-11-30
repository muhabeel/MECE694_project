"""Sparse (L1) logistic regression as a feature-selection baseline for NSGA-II (cog_bci MATB, S1 vs S3).

L1-regularised logistic regression sets many weights to exactly zero, so sweeping its strength C
gives one subset of every size in a single cheap fit each (an "embedded" selector). This script runs
that path on the same data and outer folds as run_nsga2.py (LSSO-5 with --seed; inner LSSO-3 on the
selection subjects, same seed) and compares it with an NSGA-II run of the same seed:

  L1-LR          held-out BA of the L1 logistic regression itself
  L1 + LDA       shrinkage LDA refitted on the L1-selected features (the NSGA-II fitness classifier,
                 so this compares the selectors only)
  NSGA-II        the saved run_nsga2 result (--nsga2-run)

Knee per outer fold, chosen on the selection subjects only (as run_nsga2.outer_knee_summary): the
smallest subset whose inner-CV BA (mean over the inner LSSO folds, L1-LR) is within 0.01 of the
fold's best; its held-out BA is read once. Held-out BA = mean over the fold's held-out subjects of
each subject's BA (as run_nsga2).

The L1 path has no randomness: --seed only changes the LSSO fold assignment (as run_nsga2 --seed).
--pvt-detrend (session target): for every training set (outer selection subjects, each inner training
part) the PVT S1->S3 shift of those subjects (utils.evaluation.day_direction) is projected out of all
MATB features before fitting, as run_nsga2 --pvt-detrend.

Outputs (results/sparse_lr/<target>[_detrend]/seed-<seed>/): path.csv, knees.csv, knee_points.csv,
curve.csv, meta.json, summary.txt, sparse_lr_vs_nsga2.png/.pdf. Several seeds: summarize_sparse_lr.py.

Usage:  python experiments/sparse_lr_baseline.py [--seed S] [--pvt-detrend] [--nsga2-run DIR] [--subjects ...]
"""
import argparse
import json
import sys
import warnings
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
for p in (PROJECT_ROOT, PROJECT_ROOT / "experiments"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sklearn
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression

from run_nsga2 import KNEE_TOL, load_run
from utils.classifiers import make_classifier
from utils.data_preparation import prepare_cog_bci
from utils.data_splits import lsso_folds
from utils.evaluation import day_direction, project_out
from utils.metrics import balanced_accuracy
from utils.plotting.plotting import CATEGORICAL, DOUBLE, INK2, finish, line_handle, percent_axis, save_figure

OUT = PROJECT_ROOT / "results" / "sparse_lr"
NSGA2_DIR = PROJECT_ROOT / "results" / "nested_schemes_nsga_seeds"
NSGA2_RUN = ("classifier-lda_outliers-none_dataset-cog_bci_task-matb_conditions-all_sessions-1+3_cv-lsso5_"
             "inner-lsso3_pop-50_gen-100_pc-0.5_pm-1overP_seed-{seed}")
NSGA2_RUN_DIFFICULTY = ("classifier-lda_outliers-none_dataset-cog_bci_task-matb_conditions-all_sessions-1+2+3_"
                        "target-difficulty_cv-lsso5_inner-lsso3_pop-50_gen-100_pc-0.5_pm-1overP_seed-{seed}")
C_GRID = np.logspace(-4, 1, 40)
N_CLASSES = {"n": 2}          # set in main() from the data (3 for difficulty with all MATB levels)
L1_KW = ({"l1_ratio": 1.0} if tuple(int(v) for v in sklearn.__version__.split(".")[:2]) >= (1, 8)
         else {"penalty": "l1"})  # pure L1 on either side of the 1.8 API change (see l1_lr)


def l1_lr(C):
    """Pure-L1 logistic regression: liblinear for two classes, multinomial saga for more.
    scikit-learn < 1.8 needs penalty="l1" (l1_ratio alone is ignored and penalty defaults to "l2": no
    zero weights, every subset = all 52 features); >= 1.8 deprecates penalty and uses l1_ratio=1."""
    if N_CLASSES["n"] == 2:
        return LogisticRegression(**L1_KW, solver="liblinear", C=C, max_iter=2000)
    return LogisticRegression(**L1_KW, solver="saga", C=C, max_iter=2000, tol=1e-3)


def fit(model, X, y):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        return model.fit(X, y)


def ba(y, pred):
    return balanced_accuracy(y, pred, n_classes=N_CLASSES["n"])


def held_out_ba(model, X, y, subj, held, cols=None):
    """Mean over the held-out subjects of each subject's BA (as run_nsga2's outer folds)."""
    Xs = X if cols is None else X[:, cols]
    return float(np.mean([ba(y[subj == s], model.predict(Xs[subj == s])) for s in held]))


def detrender(X, pvt=None):
    """Function train_subjects -> the X to use for that training set: X itself, or (pvt = (Xp, yp,
    sp), the PVT rows on the same feature columns) X with the PVT S1->S3 shift of those subjects
    projected out (as run_nsga2 --pvt-detrend; cached per subject set)."""
    if pvt is None:
        return lambda train_subjects: X
    cache = {}

    def get(train_subjects):
        key = frozenset(int(s) for s in train_subjects)
        if key not in cache:
            cache[key] = project_out(X, day_direction(*pvt, key))
        return cache[key]
    return get


def run_path(X, y, subj, names, folds, inner_folds=3, seed=0, Xfor=None):
    Xfor = Xfor or detrender(X)
    rows = []
    for k_fold, (selection, held) in enumerate(folds):
        tr = np.isin(subj, selection)
        Xo = Xfor(selection)
        inner = lsso_folds(selection, min(inner_folds, len(selection)), seed=seed)
        Xin = [Xfor(itr) for itr, _ in inner]
        for C in C_GRID:
            lr = fit(l1_lr(C), Xo[tr], y[tr])
            cols = np.flatnonzero(np.any(lr.coef_ != 0, axis=0))       # non-zero for any class
            if len(cols) == 0:
                continue
            lda = fit(make_classifier("lda"), Xo[tr][:, cols], y[tr])
            inner_ba = np.mean([ba(y[np.isin(subj, te)],
                                   fit(l1_lr(C), Xi[np.isin(subj, itr)], y[np.isin(subj, itr)])
                                   .predict(Xi[np.isin(subj, te)])) for (itr, te), Xi in zip(inner, Xin)])
            rows.append({"fold": k_fold, "held_out": " ".join(map(str, held)), "C": C, "k": len(cols),
                         "inner_ba": inner_ba,
                         "holdout_ba_lr": held_out_ba(lr, Xo, y, subj, held),
                         "holdout_ba_lda": held_out_ba(lda, Xo, y, subj, held, cols),
                         "features": " ".join(names[i] for i in cols)})
        print(f"  fold {k_fold} (held out {held}): path of {len(C_GRID)} C values done", flush=True)
    return pd.DataFrame(rows)


def knees(path):
    out = []
    for fold, g in path.groupby("fold"):
        best = g.inner_ba.max()
        out.append(g[g.inner_ba >= best - KNEE_TOL].sort_values(["k", "inner_ba"], ascending=[True, False]).iloc[0])
    return pd.DataFrame(out).reset_index(drop=True)


def step_curve(df, ba_col, sel_col, k_max):
    """Per fold, the member with the best selection score among those with <= k features; its
    held-out BA; mean over folds (folds without such a member are skipped)."""
    rows = []
    for fold, g in df.groupby("fold"):
        for k in range(1, k_max + 1):
            m = g[g.k <= k]
            if len(m):
                rows.append({"fold": fold, "k": k, "ba": m.loc[m[sel_col].idxmax(), ba_col]})
    return pd.DataFrame(rows).groupby("k").ba.agg(["mean", "count"])


def plot(curves, knee_points, all_ba, path, n_folds, target="session", seed=0, detrend=False):
    fig, ax = plt.subplots(figsize=(DOUBLE * 0.75, 3.2))
    for i, (label, c) in enumerate(curves.items()):
        c = c[c["count"] == n_folds]
        ax.plot(c.index, 100 * c["mean"], color=CATEGORICAL[i], lw=1.6, label=label, zorder=3)
        kp = knee_points[label]
        ax.scatter(kp.k, 100 * kp.ba, color=CATEGORICAL[i], s=22, marker="D", edgecolor="white", lw=0.6, zorder=4)
        ax.scatter([kp.k.median()], [100 * kp.ba.mean()], color=CATEGORICAL[i], s=110, marker="*",
                   edgecolor=INK2, lw=0.6, zorder=5)
    ax.axhline(100 * all_ba, color=INK2, ls=(0, (4, 3)), lw=0.9)
    chance = 100 / N_CLASSES["n"]
    ax.axhline(chance, color=INK2, lw=0.6, alpha=0.5)
    ax.set_xlabel("number of selected features (k)")
    ax.set_ylabel("held-out balanced accuracy")
    ax.set_ylim(chance - 5, 90)
    percent_axis(ax)
    handles = [line_handle(CATEGORICAL[i], label) for i, label in enumerate(curves)]
    handles += [line_handle(INK2, "fold knee", "D", ls="none"), line_handle(INK2, "mean knee", "*", ls="none"),
                line_handle(INK2, f"all 52 features (LDA, {100 * all_ba:.1f}%)", ls=(0, (4, 3)), lw=0.9)]
    save_figure(finish(fig, "NSGA-II vs sparse logistic regression as feature selector",
                       ("MATB S1 vs S3" if target == "session" else
                        f"MATB difficulty ({N_CLASSES['n']} levels)")
                       + (", PVT S1->S3 shift projected out" if detrend else "")
                       + f", LSSO-{n_folds} outer folds (inner LSSO-3, seed {seed}). Curves: mean over folds of "
                       "each fold's best subset with at most k features (selection score), scored on held-out "
                       "subjects. Knees chosen on the selection subjects only.", handles, ncol=3), path)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--subjects", type=int, nargs="+", default=None)
    ap.add_argument("--n-folds", type=int, default=5)
    ap.add_argument("--inner-folds", type=int, default=3)
    ap.add_argument("--target", choices=["session", "difficulty"], default="session",
                    help="label: sessions S1 vs S3, or the MATB difficulty level (sessions 1 2 3)")
    ap.add_argument("--conditions", nargs="+", default=None, help="MATB levels (default: all three)")
    ap.add_argument("--seed", type=int, default=0,
                    help="LSSO fold assignment, outer and inner (as run_nsga2 --seed); the L1 path is deterministic")
    ap.add_argument("--pvt-detrend", action="store_true",
                    help="project the PVT S1->S3 shift of each training set out of the features (session target)")
    ap.add_argument("--nsga2-run", type=Path, default=None,
                    help="NSGA-II run to compare with (default: results/nested_schemes_nsga_seeds, LSSO/LSSO LDA, "
                         "pop 50 gen 100, same target / seed / detrend; skipped if missing)")
    ap.add_argument("--out", type=Path, default=None,
                    help="default: results/sparse_lr/<session|difficulty>[_detrend]/seed-<seed>")
    args = ap.parse_args()
    difficulty = args.target == "difficulty"
    if difficulty and args.pvt_detrend:
        ap.error("--pvt-detrend removes the session shift; it only applies to --target session")
    if args.nsga2_run is None:
        args.nsga2_run = NSGA2_DIR / ((NSGA2_RUN_DIFFICULTY if difficulty else NSGA2_RUN).format(seed=args.seed)
                                      + ("_pvt-detrend" if args.pvt_detrend else ""))
    args.out = args.out or (OUT / (args.target + ("_detrend" if args.pvt_detrend else "")) / f"seed-{args.seed}")

    data = prepare_cog_bci(args.subjects, task="matb", conditions=args.conditions,
                           sessions=(1, 2, 3) if difficulty else (1, 3), target=args.target)
    N_CLASSES["n"] = data["n_classes"]
    X, names = data["features"].to_numpy(), list(data["feature_names"])
    y, subj = data["meta"]["label"].to_numpy(), data["meta"]["subject"].to_numpy()
    pvt = None
    if args.pvt_detrend:
        pvt_data = prepare_cog_bci(data["subjects"], task="pvt", sessions=(1, 3), stimulus_epochs_only=True)
        missing = sorted(set(data["subjects"]) - set(pvt_data["subjects"]))
        if missing:
            raise SystemExit(f"--pvt-detrend: no PVT data for subjects {missing}; pass --subjects without them")
        pvt = (pvt_data["features"][names].to_numpy(), pvt_data["meta"]["label"].to_numpy(),
               pvt_data["meta"]["subject"].to_numpy())
    Xfor = detrender(X, pvt)
    subjects = sorted(data["subjects"])
    folds = lsso_folds(subjects, args.n_folds, seed=args.seed)
    print(f"{len(subjects)} subjects, {X.shape[1]} features; outer folds held out: "
          + "; ".join(" ".join(map(str, h)) for _, h in folds), flush=True)

    path = run_path(X, y, subj, names, folds, args.inner_folds, args.seed, Xfor)
    kn = knees(path)
    all_ba = float(np.mean([held_out_ba(fit(make_classifier("lda"), Xfor(sel)[np.isin(subj, sel)],
                                            y[np.isin(subj, sel)]), Xfor(sel), y, subj, held)
                            for sel, held in folds]))
    k_max = int(path.k.max())
    curves = {"L1 selection + LDA": step_curve(path, "holdout_ba_lda", "inner_ba", k_max),
              "L1 logistic regression": step_curve(path, "holdout_ba_lr", "inner_ba", k_max)}
    knee_points = {"L1 selection + LDA": kn.rename(columns={"holdout_ba_lda": "ba"})[["fold", "k", "ba"]],
                   "L1 logistic regression": kn.rename(columns={"holdout_ba_lr": "ba"})[["fold", "k", "ba"]]}

    lines = [f"target {args.target} ({data['n_classes']} classes: {data['class_names']}); "
             f"subjects {subjects}; outer LSSO-{args.n_folds} (seed {args.seed}), inner LSSO-{args.inner_folds}; "
             f"PVT detrend {'yes' if args.pvt_detrend else 'no'}; "
             f"C grid {C_GRID[0]:g}..{C_GRID[-1]:g} ({len(C_GRID)} values); knee tol {KNEE_TOL}",
             f"all 52 features, LDA: held-out BA {all_ba:.3f}",
             "(all BAs here: mean over the 5 outer folds of each fold's mean over its held-out subjects, as the\n"
             " NSGA-II knee; run_nsga2's 'held-out 52' averages over the 9 subjects instead)", "",
             "Knee per fold (chosen on the selection subjects): k, held-out BA"]
    nsga = None
    run_folds = None
    if Path(args.nsga2_run).exists():
        cfg = json.loads((Path(args.nsga2_run) / "nsga2_results.json").read_text(encoding="utf-8"))["config"]
        run_folds = [sorted(int(s) for s in h) for h in cfg.get("outer_folds_held_out") or []]
    if run_folds is None:
        print(f"NSGA-II run not found, L1 only: {args.nsga2_run}", flush=True)
    elif run_folds != [sorted(int(s) for s in h) for _, h in folds]:
        print(f"NSGA-II run has other outer folds ({run_folds}), L1 only: {args.nsga2_run}", flush=True)
    else:
        nsga = load_run(args.nsga2_run)
        outer = nsga["outer"].copy()
        curves = {"NSGA-II (LDA fitness)": step_curve(outer, "holdout_ba", "selection_ba", int(outer.k.max()))} | curves
        knee_points = {"NSGA-II (LDA fitness)": nsga["outer_knees"].rename(columns={"holdout_ba": "ba"})} | knee_points
    for label, kp in knee_points.items():
        per_fold = ", ".join(f"{int(r.k)}: {r.ba:.3f}" for r in kp.itertuples())
        lines.append(f"  {label:24s} mean BA {kp.ba.mean():.3f} (SD {kp.ba.std():.3f}), median k "
                     f"{kp.k.median():.0f}  | folds {per_fold}")
    lines += ["", "Held-out BA of the best subset with at most k features (mean over folds):"]
    for k in (1, 2, 3, 5, 8, 10, 15, 20):
        parts = [f"{label} {c.loc[k, 'mean']:.3f}" for label, c in curves.items()
                 if k in c.index and c.loc[k, "count"] == args.n_folds]
        lines.append(f"  k <= {k:2d}: " + "; ".join(parts))
    lines += ["", "Knee features per fold (L1):"] + [f"  fold {int(r.fold)}: {r.features}" for r in kn.itertuples()]
    if nsga is not None:
        lines += ["", f"NSGA-II run: {Path(args.nsga2_run).name}"]
    summary = "\n".join(lines)

    args.out.mkdir(parents=True, exist_ok=True)
    path.to_csv(args.out / "path.csv", index=False)
    kn.to_csv(args.out / "knees.csv", index=False)
    pd.concat({label: kp[["fold", "k", "ba"]].reset_index(drop=True) for label, kp in knee_points.items()},
              names=["method"]).reset_index(level=0).to_csv(args.out / "knee_points.csv", index=False)
    (args.out / "meta.json").write_text(json.dumps({
        "seed": args.seed, "pvt_detrend": args.pvt_detrend, "target": args.target,
        "n_classes": int(data["n_classes"]), "n_folds": args.n_folds, "subjects": [int(s) for s in subjects],
        "outer_folds": [[int(s) for s in h] for _, h in folds], "all_ba": all_ba,
        "nsga2_run": str(args.nsga2_run) if nsga is not None else None}, indent=2), encoding="utf-8")
    pd.concat({label: c for label, c in curves.items()}, names=["method"]).to_csv(args.out / "curve.csv")
    (args.out / "summary.txt").write_text(summary + "\n", encoding="utf-8")
    plot(curves, knee_points, all_ba, args.out / "sparse_lr_vs_nsga2", args.n_folds, args.target,
         args.seed, args.pvt_detrend)
    print("\n" + summary + f"\n\n-> {args.out}")


if __name__ == "__main__":
    main()
