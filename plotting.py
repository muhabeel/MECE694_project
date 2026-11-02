"""Figures for the NSGA-II feature-selection results. Importing this module applies
the shared matplotlib style."""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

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


def feature_groups(feature_names):
    """Contiguous feature groups by name prefix: [(label, start, stop), ...] with
    'absolute power' (abs_*), 'relative power' (rel_*) and 'physiological' (others)."""
    kind = lambda n: ("absolute power" if n.startswith("abs_") else
                      "relative power" if n.startswith("rel_") else "physiological")
    groups = []
    for i, n in enumerate(feature_names):
        if groups and groups[-1][0] == kind(n):
            groups[-1][2] = i + 1
        else:
            groups.append([kind(n), i, i + 1])
    return [tuple(g) for g in groups]


def plot_pareto(final, outer, cv, rand, baselines, knee_k, n_features, n_folds, path,
                n_classes=3, n_subjects=15, eeg_only=True):
    """Final Pareto front vs. outer-CV estimate, random-subset band and baselines.
    n_folds: number of outer folds; only subset sizes found in every fold are drawn.
    n_classes sets the chance line; eeg_only only changes the title wording."""
    chance = 100 / n_classes
    fig, ax = plt.subplots(figsize=(10, 5.5))
    ax.fill_between(rand.index, (rand["mean"] - rand["std"]) * 100, (rand["mean"] + rand["std"]) * 100,
                    color=MUTED, alpha=0.35, lw=0, label="random subsets of the same size (mean ± SD)")
    ax.plot(final.k, final.ba * 100, "-o", color=SEL_COLOR, ms=5,
            label=f"Pareto front, all {n_subjects} subjects (optimised on these → optimistic)")
    for _, g in outer.groupby("fold"):
        ax.plot(g.k, g.holdout_ba * 100, color=HOLD_COLOR, lw=0.8, alpha=0.35)
    cv = cv[cv.n_folds == n_folds]                   # sizes found in every fold
    ax.plot(cv.index, cv.holdout_ba * 100, "-o", color=HOLD_COLOR, ms=5,
            label=f"outer-CV estimate on unseen subjects (mean of {n_folds} folds; thin lines = folds)")
    for name, (k, ba) in baselines.items():
        ax.scatter(k, ba * 100, marker="D", s=40, color=INK, zorder=4)
        ax.annotate(f"{name}: {ba:.1%}", (k, ba * 100), xytext=(8, 0), textcoords="offset points",
                    va="center", color=INK2)
    knee = final[final.k == knee_k].iloc[0]
    ax.annotate(f"knee: {knee_k} features\n{knee.ba:.1%} optimised, {cv.holdout_ba.get(knee_k, np.nan):.1%} outer-CV",
                (knee_k, knee.ba * 100), xytext=(0.55, 0.88), textcoords="axes fraction",
                arrowprops=dict(arrowstyle="-", color=INK2, lw=0.8), color=INK)
    ax.axhline(chance, color=INK2, ls="--", lw=1)
    ax.text(1, chance + 0.7, f"chance ({chance:.1f}%)", va="bottom", color=INK2)
    ax.set_xlim(0, n_features + 8)
    ax.set_xlabel("number of selected features  (objective 2)")
    ax.set_ylabel("held-out balanced accuracy (%)  (1 − objective 1)")
    ax.set_title(f"NSGA-II Pareto front: accuracy vs. number of {'EEG ' if eeg_only else ''}features")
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


def plot_selection_matrix(final, outer, feature_names, path):
    """feature_names: grouped by prefix (abs_*, rel_*, then physiological features)."""
    n_features = len(feature_names)
    M = np.array([[f in feats for f in feature_names] for feats in final.features])
    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(14, 0.28 * len(final) + 2.6),
                                  gridspec_kw={"width_ratios": [4, 1]})
    ax.imshow(M, aspect="auto", cmap=plt.matplotlib.colors.ListedColormap(["#f0efec", SEL_COLOR]),
              interpolation="none")
    ax.set_yticks(range(len(final)), [f"{k} ({ba:.0%})" for k, ba in zip(final.k, final.ba)])
    short = lambda n: (n.split("_", 1)[1] if n[:4] in ("abs_", "rel_") else n).replace("_", " ")
    ax.set_xticks(range(n_features), [short(n) for n in feature_names], rotation=90, fontsize=7)
    for label, start, stop in feature_groups(feature_names):
        if start:
            ax.axvline(start - 0.5, color=INK, lw=1.2)
        ax.text((start + stop) / 2 / n_features, 1.01, label, transform=ax.transAxes,
                ha="center", fontweight="bold")
    ax.set_ylabel("final Pareto solution: n features (BA)")
    ax.set_xticks(np.arange(-0.5, n_features), minor=True)
    ax.set_yticks(np.arange(-0.5, len(final)), minor=True)
    ax.grid(which="minor", color="white", lw=1); ax.grid(which="major", visible=False)
    ax.tick_params(which="minor", length=0)

    # stability: share of ALL Pareto solutions (3 outer folds + final run) containing each feature
    every = list(outer.features) + list(final.features)
    freq = pd.Series([np.mean([f in s for s in every]) for f in feature_names], feature_names)
    freq = freq.sort_values().tail(15)
    ax2.barh([n.replace("_", " ") for n in freq.index], freq * 100, color=SEL_COLOR, height=0.7)
    ax2.set_xlabel("% of Pareto solutions (4 runs)"); ax2.set_title("Most selected features")
    ax2.grid(axis="y", visible=False)
    fig.tight_layout(); fig.savefig(path, bbox_inches="tight"); plt.close(fig)


def plot_region_band(final, outer, feature_names, regions, bands, path):
    """Selection frequency of every abs_/rel_<region>_<band> feature; other features
    (e.g. physiological) are ignored."""
    every = list(outer.features) + list(final.features)
    freq = lambda f: np.mean([f in s for s in every]) if f in feature_names else np.nan
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
    for ax, (kind, prefix) in zip(axes, [("absolute", "abs"), ("relative", "rel")]):
        grid = np.array([[freq(f"{prefix}_{r}_{b}") for b in bands] for r in regions]) * 100
        im = ax.imshow(grid, cmap="Blues", vmin=0, vmax=100)
        ax.set_xticks(range(len(bands)), list(bands)); ax.set_yticks(range(len(regions)), list(regions))
        for i in range(grid.shape[0]):
            for j in range(grid.shape[1]):
                ax.text(j, i, f"{grid[i, j]:.0f}", ha="center", va="center",
                        color="white" if grid[i, j] > 55 else INK, fontsize=8)
        ax.set_title(f"{kind} power"); ax.grid(False)
    fig.colorbar(im, ax=axes.tolist(), shrink=0.8, label="% of Pareto solutions using feature")
    fig.suptitle("How often each region × band feature appears on the Pareto fronts (3 outer folds + final run)",
                 x=0.01, y=1.04, ha="left", fontweight="bold")
    fig.savefig(path, bbox_inches="tight"); plt.close(fig)


CLASS_COLORS = ["#2a78d6", "#eb6834", "#2f9e5b", "#8a5cd1", "#c43c6b"]


def plot_projections(projections, y, class_names, path, title=None, ncols=None):
    """Grid of 2-D scatter plots, one panel per projection.

    projections : {panel title: (n_samples, 2) array}, all rows aligned with y.
    class_names : {label: name}, e.g. {0: "easy", 1: "medium", 2: "difficult"}.
    ncols       : panels per row (default: all in one row).
    """
    n = len(projections)
    ncols = ncols or n
    nrows = -(-n // ncols)
    fig, axes = plt.subplots(nrows, ncols, figsize=(3.6 * ncols, 3.6 * nrows), squeeze=False)
    for ax in axes.flat[n:]:
        ax.set_visible(False)
    for ax, (name, Z) in zip(axes.flat, projections.items()):
        for (label, cname), col in zip(class_names.items(), CLASS_COLORS):
            pts = Z[y == label]
            ax.scatter(pts[:, 0], pts[:, 1] if Z.shape[1] > 1 else np.zeros(len(pts)),
                       s=8, alpha=0.6, color=col, lw=0, label=cname)
        ax.set_title(name); ax.set_xlabel("component 1"); ax.set_ylabel("component 2")
    axes[0][0].legend(markerscale=2)
    if title:
        fig.suptitle(title, x=0.01, ha="left", fontweight="bold")
    fig.tight_layout(); fig.savefig(path, bbox_inches="tight"); plt.close(fig)
