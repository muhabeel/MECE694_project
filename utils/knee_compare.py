import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from pathlib import Path

KNEE_ROOT = Path("../results/grid_search")


def grid_search_run_name(config):
    return "_".join(f"{k}-{v}" for k, v in config.items())


def load_knee_summary(config, root=KNEE_ROOT):
    """grid_summary.csv of one grid run, with knee size (mean / min / max over folds)
    and BA in %. config: the run's config dict, e.g. {"cv": "lsso5", "inner": "loso", "seed": "0"}."""
    folder = Path(root) / grid_search_run_name(config)
    path = folder / "grid_summary.csv"
    if not path.exists():  # allow one extra sub-folder level
        found = sorted(folder.glob("*/grid_summary.csv"))
        if not found:
            raise FileNotFoundError(f"No grid_summary.csv in {folder.resolve()}")
        path = found[0]
    d = pd.read_csv(path)
    ks = d["knee_k_folds"].map(lambda s: [int(x) for x in str(s).split("/")])
    d["k_mean"], d["k_min"], d["k_max"] = ks.map(np.mean), ks.map(min), ks.map(max)
    d["ba"] = 100 * d["outer_cv_ba_knee"]
    d["pm"] = d["pm"].astype(str)
    return d


def _pm_order(v):  # "1/P" first, then numbers in increasing order
    return (0, 0.0) if str(v) == "1/P" else (1, float(v))


def plot_knee_comparison(schemes, pm=None, split_by="pm", root=KNEE_ROOT, out_dir=None,
                         name="knee_comparison", gap=0.25):
    """Both schemes on one axis, paired by setting (pop, pc, pm), with one column per
    value of `split_by` (e.g. each pm). The columns share the y-axis and each has its
    own x tick labels, so it reads like separate panels without being subplots.

    schemes  : {label: config dict}, exactly two, e.g.
               {"LSSO/LOSO": lsso5_loso, "LSSO/LSSO": lsso5_lsso3}
    pm       : keep only this mutation rate (e.g. "1/P"); None keeps all.
    split_by : column to split into columns, "pm" or "pop".
    gap      : space between columns, as a fraction of one column's width.
    Each grey line joins the same setting run with the two schemes.
    Returns the figure and a paired table with differences (second scheme minus first)."""
    from matplotlib.ticker import MaxNLocator

    labels = list(schemes)
    if len(labels) != 2:
        raise ValueError("pass exactly two schemes")
    a, b = labels
    colours = dict(zip(labels, ["tab:purple", "tab:green"]))
    markers = dict(zip(labels, ["o", "s"]))
    keys = ["pop", "pc", "pm"]

    data = {lab: load_knee_summary(cfg, root) for lab, cfg in schemes.items()}
    if pm is not None:
        data = {lab: d[d["pm"] == str(pm)] for lab, d in data.items()}
    paired = data[a][keys + ["k_mean", "ba"]].merge(
        data[b][keys + ["k_mean", "ba"]], on=keys, suffixes=(f" {a}", f" {b}"))
    paired["d_k"] = paired[f"k_mean {b}"] - paired[f"k_mean {a}"]
    paired["d_ba"] = paired[f"ba {b}"] - paired[f"ba {a}"]

    # one x range shared by all columns, so the columns are directly comparable
    allk = pd.concat(data.values())
    lo = max(0, np.floor(allk["k_min"].min()) - 1)
    hi = np.ceil(allk["k_max"].max()) + 1
    width = hi - lo
    step = width * (1 + gap)
    order = _pm_order if split_by == "pm" else float
    levels = sorted(allk[split_by].unique(), key=order)
    offset = {v: i * step - lo for i, v in enumerate(levels)}

    fig, ax = plt.subplots(figsize=(2.6 * len(levels) + 1.8, 4.6), layout="constrained")

    # pair lines
    for _, r in paired.iterrows():
        o = offset[r[split_by]]
        ax.plot([r[f"k_mean {a}"] + o, r[f"k_mean {b}"] + o], [r[f"ba {a}"], r[f"ba {b}"]],
                color="grey", lw=0.8, alpha=0.5, zorder=1)
    # points with min-max bars
    for lab, d in data.items():
        for v, g in d.groupby(split_by):
            o = offset[v]
            ax.errorbar(g["k_mean"] + o, g["ba"],
                        xerr=[g["k_mean"] - g["k_min"], g["k_max"] - g["k_mean"]],
                        fmt=markers[lab], color=colours[lab], ms=6.5, alpha=0.85,
                        elinewidth=0.7, capsize=2, ls="none", zorder=3)

    # per-column ticks, separators and headers
    base_ticks = [t for t in MaxNLocator(nbins=4, integer=True).tick_values(lo, hi) if lo <= t <= hi]
    ticks, ticklabels = [], []
    for i, v in enumerate(levels):
        x0 = i * step
        ticks += [t + offset[v] for t in base_ticks]
        ticklabels += [f"{t:g}" for t in base_ticks]
        if i:
            ax.axvline(x0 - width * gap / 2, color="#bbb", lw=0.8)
        head = f"$p_m={v}$" if split_by == "pm" else f"$\\mu={v}$"
        ax.text(x0 + width / 2, 1.01, head, transform=ax.get_xaxis_transform(),
                ha="center", va="bottom", fontsize=10)
    ax.set_xticks(ticks, ticklabels)
    ax.set_xlim(-width * gap / 2, (len(levels) - 1) * step + width + width * gap / 2)

    ax.set_xlabel("features in the fold knees (mean, bar = min–max)")
    ax.set_ylabel("held-out BA at the knee (%)")
    ax.set_title("Knee efficiency" + (f", $p_m={pm}$" if pm else ""), loc="left",
                 fontsize=11, pad=20)
    ax.grid(alpha=0.3)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)

    handles = ([Line2D([], [], color=colours[lab], marker=markers[lab], ls="none", label=lab)
                for lab in labels]
               + [Line2D([], [], color="grey", lw=0.8, label="same setting")])
    ax.legend(handles=handles, loc="center left", bbox_to_anchor=(1.01, 0.5),
              frameon=False, fontsize=9)

    if out_dir is not None:
        os.makedirs(out_dir, exist_ok=True)
        base = os.path.join(out_dir, name)
        fig.savefig(f"{base}.png", dpi=300, bbox_inches="tight")
        fig.savefig(f"{base}.pdf", bbox_inches="tight")
    return fig, paired.sort_values(keys).reset_index(drop=True)

# ---------- seeded runs with one fixed NSGA setting ----------

def knee_seed_summary(knees):
    """One row per seed from a per-fold knee table (columns fold, k, holdout_ba, seed):
    mean / min / max knee size over the folds and mean held-out BA (%) over the folds."""
    return (knees.groupby("seed")
                 .agg(k_mean=("k", "mean"), k_min=("k", "min"), k_max=("k", "max"),
                      ba=("holdout_ba", lambda v: 100 * v.mean()), n_folds=("fold", "nunique"))
                 .reset_index())


def plot_knee_seeds(knees, pair_seeds=False, out_dir=None, name="knee_comparison_seeds"):
    """Knee efficiency of each validation scheme across seeds (fixed NSGA setting).

    knees      : {label: per-fold knee dataframe with columns fold, k, holdout_ba, seed}
    pair_seeds : join the same seed across schemes with a grey line. Only meaningful if
                 the same seed gives the same initial population in both schemes.
    Small markers: one per seed (x = mean knee size over folds, bar = min–max over folds;
    y = mean held-out BA over folds). Large marker: mean over seeds, bars = ±1 SD over seeds.
    Returns the figure, the per-seed table and the summary table (mean / sd over seeds)."""
    labels = list(knees)
    palette = ["tab:purple", "tab:green", "tab:blue", "tab:orange"]
    colours = {lab: palette[i % len(palette)] for i, lab in enumerate(labels)}
    shapes = ["o", "s", "^", "D"]
    markers = {lab: shapes[i % len(shapes)] for i, lab in enumerate(labels)}

    per_seed = pd.concat([knee_seed_summary(d).assign(scheme=lab) for lab, d in knees.items()],
                         ignore_index=True)
    summary = (per_seed.groupby("scheme", sort=False)
                       .agg(k_mean=("k_mean", "mean"), k_sd=("k_mean", "std"),
                            ba_mean=("ba", "mean"), ba_sd=("ba", "std"), n_seeds=("seed", "nunique"))
                       .reset_index())

    fig, ax = plt.subplots(figsize=(6.8, 4.6), layout="constrained")
    if pair_seeds and len(labels) == 2:
        a, b = labels
        p = per_seed[per_seed.scheme == a].merge(per_seed[per_seed.scheme == b], on="seed")
        for _, r in p.iterrows():
            ax.plot([r.k_mean_x, r.k_mean_y], [r.ba_x, r.ba_y], color="grey", lw=0.7,
                    alpha=0.4, zorder=1)
    for lab in labels:
        d = per_seed[per_seed.scheme == lab]
        c = colours[lab]
        ax.errorbar(d.k_mean, d.ba, xerr=[d.k_mean - d.k_min, d.k_max - d.k_mean],
                    fmt=markers[lab], color=c, ms=5, alpha=0.45, elinewidth=0.6,
                    capsize=1.5, ls="none", zorder=2)
        s = summary[summary.scheme == lab].iloc[0]
        ax.errorbar(s.k_mean, s.ba_mean, xerr=s.k_sd, yerr=s.ba_sd, fmt=markers[lab],
                    color=c, mec="black", mew=0.8, ms=11, elinewidth=1.6, capsize=4, zorder=4)

    ax.set_xlabel("features in the fold knees (mean over folds)")
    ax.set_ylabel("held-out BA at the knee (%)")
    ax.grid(alpha=0.3)
    ax.set_axisbelow(True)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)

    n = int(summary.n_seeds.max())
    handles = ([Line2D([], [], color=colours[lab], marker=markers[lab], ls="none", ms=8,
                       mec="black", mew=0.8, label=lab) for lab in labels]
               + [Line2D([], [], color="grey", marker="o", ls="none", ms=5, alpha=0.45,
                         label="one seed (bar = min–max over folds)"),
                  Line2D([], [], color="grey", marker="o", ls="-", ms=9, mec="black", mew=0.8,
                         label=f"mean of {n} seeds (bars = ±1 SD)")])
    if pair_seeds and len(labels) == 2:
        handles.append(Line2D([], [], color="grey", lw=0.7, alpha=0.6, label="same seed"))
    ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=2,
              frameon=False, fontsize=8.5)

    if out_dir is not None:
        os.makedirs(out_dir, exist_ok=True)
        base = os.path.join(out_dir, name)
        fig.savefig(f"{base}.png", dpi=300, bbox_inches="tight")
        fig.savefig(f"{base}.pdf", bbox_inches="tight")
    return fig, per_seed, summary


def plot_knee_points(knees, dodge=0.18, out_dir=None, name="knee_points_by_size"):
    """Every fold knee of every seed as its own point: x = knee size, y = held-out BA.

    knees : {label: per-fold knee dataframe with columns fold, k, holdout_ba, seed}
    Points of each scheme are shifted left / right of the integer knee size (by `dodge`)
    and jittered slightly so they don't hide each other. At each knee size, a larger
    marker shows that scheme's mean BA with a vertical ±1 SD bar (only where at least
    two knees share that size).
    Returns the figure and a table of n / mean / sd of BA per scheme and knee size."""
    labels = list(knees)
    palette = ["tab:purple", "tab:green", "tab:blue", "tab:orange"]
    colours = {lab: palette[i % len(palette)] for i, lab in enumerate(labels)}
    shapes = ["o", "s", "^", "D"]
    markers = {lab: shapes[i % len(shapes)] for i, lab in enumerate(labels)}
    offsets = {lab: (i - (len(labels) - 1) / 2) * 2 * dodge for i, lab in enumerate(labels)}
    rng = np.random.default_rng(0)

    fig, ax = plt.subplots(figsize=(7.2, 4.6), layout="constrained")
    rows = []
    for lab in labels:
        d = knees[lab].copy()
        d["ba"] = 100 * d["holdout_ba"]
        c, o = colours[lab], offsets[lab]
        ax.scatter(d["k"] + o + rng.uniform(-dodge * 0.35, dodge * 0.35, len(d)), d["ba"],
                   s=16, color=c, alpha=0.4, marker=markers[lab], linewidths=0, zorder=2)
        s = d.groupby("k")["ba"].agg(["count", "mean", "std"]).reset_index()
        multi = s[s["count"] > 1]
        ax.errorbar(multi["k"] + o, multi["mean"], yerr=multi["std"], fmt="none",
                    ecolor=c, elinewidth=1.4, capsize=3, zorder=3)
        ax.scatter(s["k"] + o, s["mean"], s=60, color=c, marker=markers[lab],
                   edgecolors="black", linewidths=0.8, zorder=4)
        rows.append(s.rename(columns={"count": "n", "mean": "ba_mean", "std": "ba_sd"})
                     .assign(scheme=lab))

    allk = pd.concat([d["k"] for d in knees.values()])
    ax.set_xticks(range(int(allk.min()), int(allk.max()) + 1))
    ax.set_xlim(allk.min() - 0.6, allk.max() + 0.6)
    ax.set_xlabel("features in the knee subset")
    ax.set_ylabel("held-out BA at the knee (%)")
    ax.grid(axis="y", alpha=0.3)
    ax.set_axisbelow(True)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)

    n_seeds = max(d["seed"].nunique() for d in knees.values())
    n_folds = max(d["fold"].nunique() for d in knees.values())
    handles = ([Line2D([], [], color=colours[lab], marker=markers[lab], ls="none", ms=7,
                       mec="black", mew=0.8, label=lab) for lab in labels]
               + [Line2D([], [], color="grey", marker="o", ls="none", ms=4, alpha=0.5,
                         label=f"one fold knee ({n_folds} folds × {n_seeds} seeds)"),
                  Line2D([], [], color="grey", marker="o", ls="-", ms=7, mec="black", mew=0.8,
                         label="mean at that size (bar = ±1 SD)")])
    ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=2,
              frameon=False, fontsize=8.5)

    if out_dir is not None:
        os.makedirs(out_dir, exist_ok=True)
        base = os.path.join(out_dir, name)
        fig.savefig(f"{base}.png", dpi=300, bbox_inches="tight")
        fig.savefig(f"{base}.pdf", bbox_inches="tight")
    table = pd.concat(rows, ignore_index=True)[["scheme", "k", "n", "ba_mean", "ba_sd"]]
    return fig, table