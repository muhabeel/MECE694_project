import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


def plot_runtime(dfs, pm="1/P", out_dir=None, name="runtime_by_scheme"):
    """Mean runtime per validation scheme over the pc settings (at one pm).

    dfs : {label: grid-search dataframe with columns pc, pm, runtime_s}
    pm  : keep only this mutation rate; None keeps all.
    Bar = mean over settings, error bar = ±1 SD, dots = individual settings (one per pc).
    Uses minutes if any runtime exceeds 10 minutes, otherwise seconds.
    Returns the figure and a table of mean / sd / min / max / n per scheme."""
    colours = plt.rcParams["axes.prop_cycle"].by_key()["color"]
    data = {}
    for label, d in dfs.items():
        d = d.copy()
        d["pm"] = d["pm"].astype(str)
        if pm is not None:
            d = d[d["pm"] == str(pm)]
        data[label] = d

    allrt = pd.concat([d["runtime_s"] for d in data.values()])
    minutes = allrt.max() > 600
    scale, unit = (60, "min") if minutes else (1, "s")

    rows = []
    rng = np.random.default_rng(0)
    fig, ax = plt.subplots(figsize=(1.5 * len(data) + 2.2, 4), layout="constrained")
    for i, (label, d) in enumerate(data.items()):
        v = d["runtime_s"].to_numpy() / scale
        c = colours[i % len(colours)]
        ax.bar(i, v.mean(), width=0.6, color=c, alpha=0.8, edgecolor=c)
        top = v.mean()
        if len(v) > 1:
            ax.errorbar(i, v.mean(), yerr=v.std(ddof=1), color="#333", capsize=4, lw=1)
            ax.scatter(i + rng.uniform(-0.12, 0.12, len(v)), v, s=16, color="#222",
                       alpha=0.7, zorder=3, linewidths=0)
            top = max(v.mean() + v.std(ddof=1), v.max())
        ax.text(i, top * 1.02, f"{v.mean():.1f}", ha="center", va="bottom", fontsize=8.5)
        rows.append({"scheme": label, "mean": v.mean(), "sd": v.std(ddof=1) if len(v) > 1 else np.nan,
                     "min": v.min(), "max": v.max(), "n": len(v), "unit": unit})

    ax.set_xticks(range(len(data)), list(data), fontsize=9)
    ax.set_ylabel(f"runtime per grid setting ({unit})")
    ax.grid(axis="y", alpha=0.3)
    ax.set_axisbelow(True)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)

    if out_dir is not None:
        os.makedirs(out_dir, exist_ok=True)
        base = os.path.join(out_dir, name)
        fig.savefig(f"{base}.png", dpi=300, bbox_inches="tight")
        fig.savefig(f"{base}.pdf", bbox_inches="tight")
    return fig, pd.DataFrame(rows)