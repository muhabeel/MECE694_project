"""Stage 3: NSGA-II feature selection for cross-session mental-workload classification.

Objectives (both minimised):
  f1 = 1 - balanced accuracy, cross-session: for every subject in the set, train on
       session 1 -> test on session 2 and train on 2 -> test on 1; averaged
  f2 = number of selected features (out of 50 region x band EEG features)

Classifier inside the fitness: shrinkage LDA (fast and robust; MATLAB equivalent:
fitcdiscr with Gamma regularisation).

Protocol
  1. Outer 3-fold CV over subjects: NSGA-II runs on 10 subjects, and each Pareto subset
     is re-scored on the 5 subjects it never saw. This gives an unbiased estimate of
     how well "NSGA-II-selected k features" generalise.
  2. Final run on all 15 subjects -> the Pareto front and feature subsets to use
     downstream (Stage 4). Its accuracies are optimistic; quote the outer-CV numbers.
  3. Baselines on all 15 subjects: random subsets of the same size, all 50 features,
     25 absolute, 25 relative.

Usage:  .venv/bin/python run_nsga2.py [--pop 100] [--gen 200] [--seed 0]
Outputs: results/nsga2/  (CSV/JSON tables + figures/)
"""
import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import argparse
import json
import time
from functools import partial
import multiprocessing as mp
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis

from algorithms import balanced_accuracy, fast_non_dominated_sort, hypervolume_2d, nsga2
from dataloader import BANDS, REGIONS, SUBJECTS, workload_features

OUT = Path(__file__).resolve().parent / "results" / "nsga2"
OUTER_FOLDS = [[1, 4, 7, 10, 13], [2, 5, 8, 11, 14], [3, 6, 9, 12, 15]]   # held-out subjects

# --------------------------------------------------------------------------- #
# Data (module level: every 'spawn' worker re-imports this module and loads it once)
# --------------------------------------------------------------------------- #
meta, FEATURES = workload_features()
FEATURE_NAMES = list(FEATURES.columns)
N_FEATURES = len(FEATURE_NAMES)
SESSIONS = {}                                  # (subject, session) -> (X, y), labelled epochs
for (s, sess), idx in meta[meta.label >= 0].groupby(["subject", "session"]).groups.items():
    SESSIONS[(s, sess)] = (FEATURES.loc[idx].to_numpy(), meta.loc[idx, "label"].to_numpy())


def cross_session_scores(mask, subjects):
    """Balanced accuracy per subject (mean of S1->S2 and S2->S1) using the features in mask."""
    scores = []
    for s in subjects:
        both = []
        for tr, te in [(1, 2), (2, 1)]:
            Xtr, ytr = SESSIONS[(s, tr)]
            Xte, yte = SESSIONS[(s, te)]
            clf = LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto")
            clf.fit(Xtr[:, mask], ytr)
            both.append(balanced_accuracy(yte, clf.predict(Xte[:, mask])))
        scores.append(np.mean(both))
    return np.array(scores)


def fitness(mask, subjects):
    return 1.0 - cross_session_scores(mask, subjects).mean(), mask.sum()


def names(mask):
    return [f for f, m in zip(FEATURE_NAMES, mask) if m]


def pareto_front(X, F):
    """Rank-0 solutions of a population, one per subset size, sorted by size."""
    idx = fast_non_dominated_sort(F)[0]
    idx = idx[np.argsort(F[idx, 1], kind="stable")]
    _, first = np.unique(F[idx, 1], return_index=True)
    return X[idx[first]], F[idx[first]]


def run_nsga2(subjects, args, pool, tag):
    ref = np.array([1.0, N_FEATURES + 1.0])
    hv, t0 = [], time.time()

    def log(gen, X, F):
        hv.append({"run": tag, "gen": gen, "hypervolume": hypervolume_2d(F, ref) / ref.prod()})
        if gen % 50 == 0:
            print(f"  [{tag}] gen {gen:3d}  best BA {1 - F[:, 0].min():.3f}  "
                  f"HV {hv[-1]['hypervolume']:.4f}  ({time.time() - t0:.0f}s)", flush=True)

    X, F, history = nsga2(partial(fitness, subjects=subjects), N_FEATURES, pop_size=args.pop,
                          n_gen=args.gen, seed=args.seed, map_fn=pool.map, callback=log)
    return X, F, history, hv


# --------------------------------------------------------------------------- #
# Plots
# --------------------------------------------------------------------------- #
INK, INK2, MUTED, GRID = "#0b0b0b", "#52514e", "#b5b4ae", "#e4e3df"
SEL_COLOR, HOLD_COLOR = "#2a78d6", "#eb6834"
plt.rcParams.update({
    "figure.dpi": 110, "savefig.dpi": 200, "font.size": 9,
    "axes.edgecolor": MUTED, "axes.labelcolor": INK2, "axes.titlesize": 10,
    "axes.titleweight": "bold", "axes.titlecolor": INK,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
    "xtick.color": INK2, "ytick.color": INK2, "lines.linewidth": 1.5,
    "legend.frameon": False,
})


def plot_pareto(final, outer, cv, rand, baselines, knee_k, path):
    fig, ax = plt.subplots(figsize=(10, 5.5))
    ax.fill_between(rand.index, (rand["mean"] - rand["std"]) * 100, (rand["mean"] + rand["std"]) * 100,
                    color=MUTED, alpha=0.35, lw=0, label="random subsets of the same size (mean ± SD)")
    ax.plot(final.k, final.ba * 100, "-o", color=SEL_COLOR, ms=5,
            label="Pareto front, all 15 subjects (optimised on these → optimistic)")
    for _, g in outer.groupby("fold"):
        ax.plot(g.k, g.holdout_ba * 100, color=HOLD_COLOR, lw=0.8, alpha=0.35)
    cv = cv[cv.n_folds == len(OUTER_FOLDS)]          # sizes found in every fold
    ax.plot(cv.index, cv.holdout_ba * 100, "-o", color=HOLD_COLOR, ms=5,
            label="outer-CV estimate on unseen subjects (mean of 3 folds; thin lines = folds)")
    for name, (k, ba) in baselines.items():
        ax.scatter(k, ba * 100, marker="D", s=40, color=INK, zorder=4)
        ax.annotate(f"{name}: {ba:.1%}", (k, ba * 100), xytext=(8, 0), textcoords="offset points",
                    va="center", color=INK2)
    knee = final[final.k == knee_k].iloc[0]
    ax.annotate(f"knee: {knee_k} features\n{knee.ba:.1%} optimised, {cv.holdout_ba.get(knee_k, np.nan):.1%} outer-CV",
                (knee_k, knee.ba * 100), xytext=(30, 57.5), textcoords="data",
                arrowprops=dict(arrowstyle="-", color=INK2, lw=0.8), color=INK)
    ax.axhline(100 / 3, color=INK2, ls="--", lw=1)
    ax.text(1, 34, "chance (33.3%)", va="bottom", color=INK2)
    ax.set_xlim(0, N_FEATURES + 8)
    ax.set_xlabel("number of selected features  (objective 2)")
    ax.set_ylabel("cross-session balanced accuracy (%)  (1 − objective 1)")
    ax.set_title("NSGA-II Pareto front: accuracy vs. number of EEG features")
    ax.legend(loc="lower right", bbox_to_anchor=(1, 0.06))
    fig.tight_layout(); fig.savefig(path, bbox_inches="tight"); plt.close(fig)


def plot_convergence(history, hv, path):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    for (run, g), col in zip(hv.groupby("run", sort=False), ["#86b6ef", "#5598e7", "#256abf", INK]):
        axes[0].plot(g.gen, g.hypervolume, color=col, label=run)
    axes[0].set_xlabel("generation"); axes[0].set_ylabel("hypervolume (normalised)")
    axes[0].set_title("Convergence"); axes[0].legend()
    gens = [0, len(history) // 10, len(history) // 3, len(history) - 1]
    shades = ["#b7d3f6", "#6da7ec", "#2a78d6", "#0d366b"]
    for g, col in zip(gens, shades):
        F = history[g]["F"]
        axes[1].scatter(F[:, 1], (1 - F[:, 0]) * 100, s=12, color=col, label=f"gen {g}", lw=0)
    axes[1].set_xlabel("number of features"); axes[1].set_ylabel("balanced accuracy (%)")
    axes[1].set_title("Final run: population over generations"); axes[1].legend()
    fig.tight_layout(); fig.savefig(path, bbox_inches="tight"); plt.close(fig)


def plot_selection_matrix(final, outer, path):
    M = np.array([[f in feats for f in FEATURE_NAMES] for feats in final.features])
    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(14, 0.28 * len(final) + 2.6),
                                  gridspec_kw={"width_ratios": [4, 1]})
    ax.imshow(M, aspect="auto", cmap=plt.matplotlib.colors.ListedColormap(["#f0efec", SEL_COLOR]),
              interpolation="none")
    ax.set_yticks(range(len(final)), [f"{k} ({ba:.0%})" for k, ba in zip(final.k, final.ba)])
    ax.set_xticks(range(N_FEATURES), [n.split("_", 1)[1].replace("_", " ") for n in FEATURE_NAMES],
                  rotation=90, fontsize=7)
    ax.axvline(N_FEATURES / 2 - 0.5, color=INK, lw=1.2)
    ax.text(0.25, 1.01, "absolute power", transform=ax.transAxes, ha="center", fontweight="bold")
    ax.text(0.75, 1.01, "relative power", transform=ax.transAxes, ha="center", fontweight="bold")
    ax.set_ylabel("final Pareto solution: n features (BA)")
    ax.set_xticks(np.arange(-0.5, N_FEATURES), minor=True)
    ax.set_yticks(np.arange(-0.5, len(final)), minor=True)
    ax.grid(which="minor", color="white", lw=1); ax.grid(which="major", visible=False)
    ax.tick_params(which="minor", length=0)

    # stability: share of ALL Pareto solutions (3 outer folds + final run) containing each feature
    every = list(outer.features) + list(final.features)
    freq = pd.Series([np.mean([f in s for s in every]) for f in FEATURE_NAMES], FEATURE_NAMES)
    freq = freq.sort_values().tail(15)
    ax2.barh([n.replace("_", " ") for n in freq.index], freq * 100, color=SEL_COLOR, height=0.7)
    ax2.set_xlabel("% of Pareto solutions (4 runs)"); ax2.set_title("Most selected features")
    ax2.grid(axis="y", visible=False)
    fig.tight_layout(); fig.savefig(path, bbox_inches="tight"); plt.close(fig)


def plot_region_band(final, outer, path):
    every = list(outer.features) + list(final.features)
    M = np.array([np.mean([f in s for s in every]) for f in FEATURE_NAMES])
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
    for ax, (kind, part) in zip(axes, [("absolute", M[:25]), ("relative", M[25:])]):
        grid = part.reshape(len(REGIONS), len(BANDS)) * 100
        im = ax.imshow(grid, cmap="Blues", vmin=0, vmax=100)
        ax.set_xticks(range(len(BANDS)), list(BANDS)); ax.set_yticks(range(len(REGIONS)), list(REGIONS))
        for i in range(grid.shape[0]):
            for j in range(grid.shape[1]):
                ax.text(j, i, f"{grid[i, j]:.0f}", ha="center", va="center",
                        color="white" if grid[i, j] > 55 else INK, fontsize=8)
        ax.set_title(f"{kind} power"); ax.grid(False)
    fig.colorbar(im, ax=axes.tolist(), shrink=0.8, label="% of Pareto solutions using feature")
    fig.suptitle("How often each region × band feature appears on the Pareto fronts (3 outer folds + final run)",
                 x=0.01, y=1.04, ha="left", fontweight="bold")
    fig.savefig(path, bbox_inches="tight"); plt.close(fig)


# --------------------------------------------------------------------------- #
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pop", type=int, default=100)
    ap.add_argument("--gen", type=int, default=200)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--workers", type=int, default=os.cpu_count())
    args = ap.parse_args()
    (OUT / "figures").mkdir(parents=True, exist_ok=True)
    print(f"{N_FEATURES} features, pop {args.pop}, {args.gen} generations, seed {args.seed}")
    t0 = time.time()
    hv_all, outer_rows = [], []

    # 'spawn' (not fork): forked workers can inherit a held lock and deadlock
    with mp.get_context("spawn").Pool(args.workers) as pool:
        # 1. Outer CV over subjects
        for fold, held_out in enumerate(OUTER_FOLDS):
            selection = [s for s in SUBJECTS if s not in held_out]
            print(f"outer fold {fold}: held-out subjects {held_out}")
            X, F, _, hv = run_nsga2(selection, args, pool, f"fold {fold}")
            hv_all += hv
            for mask, f in zip(*pareto_front(X, F)):
                outer_rows.append({"fold": fold, "k": int(f[1]), "selection_ba": 1 - f[0],
                                   "holdout_ba": cross_session_scores(mask, held_out).mean(),
                                   "features": names(mask)})
        # 2. Final run on all subjects
        print("final run: all 15 subjects")
        X, F, history, hv = run_nsga2(SUBJECTS, args, pool, "final (all)")
        hv_all += hv

    outer = pd.DataFrame(outer_rows)
    cv = outer.groupby("k").agg(holdout_ba=("holdout_ba", "mean"), selection_ba=("selection_ba", "mean"),
                                n_folds=("fold", "size"))
    final_rows = []
    for mask, f in zip(*pareto_front(X, F)):
        per_subject = cross_session_scores(mask, SUBJECTS)
        final_rows.append({"k": int(f[1]), "ba": 1 - f[0], "ba_sd_subjects": per_subject.std(),
                           "outer_cv_ba": cv.holdout_ba.get(int(f[1]), np.nan), "features": names(mask)})
    final = pd.DataFrame(final_rows)

    # Knee: smallest subset within 1 percentage point of the best accuracy on the final front
    knee_k = int(final.loc[final.ba >= final.ba.max() - 0.01, "k"].min())

    # 3. Baselines (no label-based selection involved, so all 15 subjects are fair game)
    rng = np.random.default_rng(args.seed)
    rand = {}
    for k in final.k:
        accs = []
        for _ in range(30):
            mask = np.zeros(N_FEATURES, bool); mask[rng.choice(N_FEATURES, k, replace=False)] = True
            accs.append(cross_session_scores(mask, SUBJECTS).mean())
        rand[k] = {"mean": np.mean(accs), "std": np.std(accs)}
    rand = pd.DataFrame(rand).T
    is_abs = np.array([f.startswith("abs_") for f in FEATURE_NAMES])
    baselines = {
        "all 50": (N_FEATURES, cross_session_scores(np.ones(N_FEATURES, bool), SUBJECTS).mean()),
        "25 absolute": (25, cross_session_scores(is_abs, SUBJECTS).mean()),
        "25 relative": (25, cross_session_scores(~is_abs, SUBJECTS).mean()),
    }

    # Save
    final.assign(features=final.features.map(" ".join)).to_csv(OUT / "pareto_front_final.csv", index=False)
    outer.assign(features=outer.features.map(" ".join)).to_csv(OUT / "pareto_front_outer_cv.csv", index=False)
    rand.rename_axis("k").to_csv(OUT / "random_subset_baseline.csv")
    pd.DataFrame(hv_all).to_csv(OUT / "hypervolume.csv", index=False)
    with open(OUT / "nsga2_results.json", "w") as fh:
        json.dump({
            "config": vars(args) | {"outer_folds_held_out": OUTER_FOLDS},
            "feature_names": FEATURE_NAMES,
            "knee_k": knee_k,
            "knee_features": final.loc[final.k == knee_k, "features"].iloc[0],
            "pareto_subsets": {str(r.k): r.features for r in final.itertuples()},
            "baselines_ba": {k: v[1] for k, v in baselines.items()},
        }, fh, indent=2)

    plot_pareto(final, outer, cv, rand, baselines, knee_k, OUT / "figures" / "pareto_front.png")
    plot_convergence(history, pd.DataFrame(hv_all), OUT / "figures" / "convergence.png")
    plot_selection_matrix(final, outer, OUT / "figures" / "selection_matrix.png")
    plot_region_band(final, outer, OUT / "figures" / "region_band_frequency.png")

    pd.set_option("display.width", 250)
    short = lambda f: ", ".join(f) if len(f) <= 5 else f"{len(f)} features"
    print("\nFinal Pareto front (all subjects) with outer-CV estimate:")
    print(final.assign(features=final.features.map(short)).round(3).to_string(index=False))
    print("\nOuter CV per k:\n", cv.round(3).to_string())
    print(f"\nknee: {knee_k} features -> {final.loc[final.k == knee_k, 'features'].iloc[0]}")
    print("baselines:", {k: round(v[1], 3) for k, v in baselines.items()})
    print(f"done in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
