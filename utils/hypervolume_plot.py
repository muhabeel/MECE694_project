import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter


def plot_hv_evolution(hvs, band="sd", band_style="lines", relative=True, title=None,
                      spread_over="folds", out_dir=None, name="hypervolume_evolution"):
    """Mean hypervolume per generation over the runs (folds / subjects) of each scheme.

    hvs      : {label: dataframe with columns run, gen, hypervolume}
    band     : spread over runs: "sd" (mean ± 1 SD), "minmax", or None.
               Schemes with a single run (e.g. final LOSO) get a line only.
    band_style : "lines" draws the spread as thin dashed lines in the scheme's colour
                 (stays readable when spreads overlap); "fill" shades it lightly.
    title    : optional title; None leaves it off so it can go in the report caption.
    spread_over : what the runs are, used in the legend ("folds", "seeds", ...).
    relative : plot the gain over generation 0 (HV - HV at gen 0, per run) instead of
               the raw HV (default True). The schemes score fronts on different data,
               so their raw HV levels are not directly comparable, but their gains are.
    Returns the figure and a table of mean / sd / min / max / n per scheme and generation."""
    colours = plt.rcParams["axes.prop_cycle"].by_key()["color"]
    markers = ["o", "s", "^", "D", "v"]
    fig, ax = plt.subplots(figsize=(7, 4.4), layout="constrained")
    tables = []
    for i, (label, d) in enumerate(hvs.items()):
        d = d.sort_values(["run", "gen"]).copy()
        if relative:
            d["hypervolume"] -= d.groupby("run")["hypervolume"].transform("first")
        s = d.groupby("gen")["hypervolume"].agg(["mean", "std", "min", "max", "count"])
        s = s.rename(columns={"count": "n"})
        c = colours[i % len(colours)]
        n = d["run"].nunique()
        ax.plot(s.index, s["mean"], color=c, lw=1.3, alpha=0.9,
                marker=markers[i % len(markers)], ms=5, mec="white", mew=0.7,
                markevery=max(1, len(s) // 25),
                label=f"{label} (mean of {n} {spread_over})" if n > 1 else label)
        if band and n > 1:
            lo, hi = ((s["mean"] - s["std"], s["mean"] + s["std"]) if band == "sd"
                      else (s["min"], s["max"]))
            if band_style == "fill":
                ax.fill_between(s.index, lo, hi, color=c, alpha=0.12, linewidth=0)
            else:
                for bound in (lo, hi):
                    ax.plot(s.index, bound, color=c, lw=0.9, ls="--", alpha=0.7)
        tables.append(s.assign(scheme=label).reset_index())

    ax.set_xlabel("generation")
    ax.set_ylabel("hypervolume gain over generation 0 (pp)" if relative else "hypervolume (%)")
    ax.yaxis.set_major_formatter(PercentFormatter(xmax=1, decimals=0 if not relative else 1,
                                                  symbol="" if relative else "%"))
    if relative:
        ax.axhline(0, color="#999", lw=0.8)
    if title:
        ax.set_title(title, loc="left", fontsize=11)
    ax.grid(alpha=0.3)
    ax.set_axisbelow(True)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    from matplotlib.lines import Line2D
    handles, labels = ax.get_legend_handles_labels()
    if band and any(d["run"].nunique() > 1 for d in hvs.values()):
        what = "±1 SD" if band == "sd" else "min–max"
        handles.append(Line2D([], [], color="grey", lw=0.9, ls="--") if band_style != "fill"
                       else plt.Rectangle((0, 0), 1, 1, color="grey", alpha=0.25))
        labels.append(f"{what} over {spread_over}")
    ax.legend(handles, labels, frameon=False, fontsize=9, loc="lower right")

    if out_dir is not None:
        os.makedirs(out_dir, exist_ok=True)
        base = os.path.join(out_dir, name)
        fig.savefig(f"{base}.png", dpi=300, bbox_inches="tight")
        fig.savefig(f"{base}.pdf", bbox_inches="tight")
    table = pd.concat(tables, ignore_index=True)[["scheme", "gen", "mean", "std", "min", "max", "n"]]
    return fig, table


def plot_hv_final(hvs, ylim=(0.0, 1.0), spread_over="folds", out_dir=None,
                  name="hypervolume_initial_vs_final"):
    """Raw hypervolume at generation 0 vs the last generation, per validation scheme.

    Each scheme gets two bars in its colour: initial (light, hatched) and final (solid).
    Nested schemes: bar = mean over folds, error bar = ±1 SD, dots = individual folds.
    Single-run schemes (final LOSO): bars only.
    ylim : y-axis range; default 0–1, the full range of the normalised hypervolume.
    spread_over : what the runs are, used in the tick labels ("folds", "seeds", ...).
    Returns the figure and a table with mean / sd / n of the initial and final HV."""
    colours = plt.rcParams["axes.prop_cycle"].by_key()["color"]
    rows = []
    for label, d in hvs.items():
        d = d.sort_values(["run", "gen"])
        g = d.groupby("run")["hypervolume"]
        for stage, v in (("initial", g.first()), ("final", g.last())):
            rows.append({"scheme": label, "stage": stage, "values": v.to_numpy(),
                         "mean": v.mean(), "sd": v.std() if len(v) > 1 else np.nan, "n": len(v)})
    t = pd.DataFrame(rows)

    rng = np.random.default_rng(0)
    schemes = list(hvs)
    w = 0.36
    fig, ax = plt.subplots(figsize=(1.9 * len(schemes) + 2.2, 4.2), layout="constrained")
    for i, s in enumerate(schemes):
        c = colours[i % len(colours)]
        for j, stage in enumerate(("initial", "final")):
            r = t[(t.scheme == s) & (t.stage == stage)].iloc[0]
            x = i + (j - 0.5) * w
            if stage == "initial":
                ax.bar(x, r["mean"], width=w * 0.92, facecolor="white", edgecolor=c,
                       hatch="///", linewidth=1.2)
            else:
                ax.bar(x, r["mean"], width=w * 0.92, color=c, alpha=0.85, edgecolor=c)
            top = r["mean"]
            if r["n"] > 1:
                ax.errorbar(x, r["mean"], yerr=r["sd"], color="#333", capsize=3, lw=1)
                ax.scatter(x + rng.uniform(-w * 0.2, w * 0.2, r["n"]), r["values"], s=12,
                           color="#222", alpha=0.7, zorder=3, linewidths=0)
                top = max(r["mean"] + r["sd"], r["values"].max())
            ax.text(x, top + 0.01, f"{r['mean']:.3f}", ha="center", va="bottom", fontsize=7.5)

    labels = [f"{s}\n(mean of {n} {spread_over})" if n > 1 else s
              for s, n in zip(schemes, [t[t.scheme == s].n.iloc[0] for s in schemes])]
    ax.set_xticks(range(len(schemes)), labels, fontsize=9)
    ax.set_ylabel("hypervolume")
    ax.set_ylim(*ylim)
    ax.grid(axis="y", alpha=0.3)
    ax.set_axisbelow(True)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(facecolor="white", edgecolor="grey", hatch="///", label="generation 0"),
                       Patch(facecolor="grey", alpha=0.85, label="final generation")],
              loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=2, frameon=False, fontsize=9)

    if out_dir is not None:
        os.makedirs(out_dir, exist_ok=True)
        base = os.path.join(out_dir, name)
        fig.savefig(f"{base}.png", dpi=300, bbox_inches="tight")
        fig.savefig(f"{base}.pdf", bbox_inches="tight")
    return fig, t.drop(columns="values")

# ---------- seeded runs: average folds within each seed, then compare across seeds ----------

def average_folds_per_seed(df):
    """Collapse the folds of each seed into one curve: mean hypervolume over folds per
    seed and generation. Returns columns run ("seed <s>"), gen, hypervolume, so it plugs
    straight into plot_hv_evolution / plot_hv_final. The spread across the returned runs
    is then seed-to-seed variation, not differences in fold difficulty."""
    m = df.groupby(["seed", "gen"], as_index=False)["hypervolume"].mean()
    m["run"] = "seed " + m["seed"].astype(str)
    return m[["run", "gen", "hypervolume"]]


def plot_hv_evolution_seeds(hvs, **kwargs):
    """plot_hv_evolution for seeded runs. hvs: {label: dataframe with run, gen,
    hypervolume, seed}. Each seed's folds are averaged first; the line is the mean over
    seeds and the dashed lines ±1 SD over seeds. Other arguments as plot_hv_evolution."""
    kwargs.setdefault("name", "hypervolume_evolution_seeds")
    return plot_hv_evolution({k: average_folds_per_seed(d) for k, d in hvs.items()},
                             spread_over="seeds", **kwargs)


def plot_hv_final_seeds(hvs, **kwargs):
    """plot_hv_final for seeded runs: initial vs final hypervolume per scheme, bars =
    mean over seeds (each seed averaged over its folds), dots = seeds."""
    kwargs.setdefault("name", "hypervolume_initial_vs_final_seeds")
    return plot_hv_final({k: average_folds_per_seed(d) for k, d in hvs.items()},
                         spread_over="seeds", **kwargs)