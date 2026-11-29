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