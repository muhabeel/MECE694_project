import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D


def plot_day_pairs(dfs, chance=0.5, tasks=None, gap=0.8, width=0.26,
                   out_dir=None, name="day_pair_classification"):
    """Day-pair classification BA per scheme, one dot per subject, on a single axis.

    dfs   : {label: dataframe with columns task, pair, subject, ba}
            within: one row per subject and pair; outer-CV schemes: one row per held-out
            subject and pair. Either way, one value per subject per pair.
    chance: chance level drawn as a dashed line (0.5 for two days).
    Groups along x: task (block, with header) -> day pair -> scheme (side by side).
    Larger marker = mean over subjects, bar = ±1 SD.
    Returns the figure and a table of n / mean / sd per scheme, task and pair."""
    labels = list(dfs)
    palette = ["tab:red", "tab:purple", "tab:green", "tab:blue"]
    colours = {lab: palette[i % len(palette)] for i, lab in enumerate(labels)}
    shapes = ["D", "o", "s", "^"]
    markers = {lab: shapes[i % len(shapes)] for i, lab in enumerate(labels)}
    offsets = {lab: (i - (len(labels) - 1) / 2) * width for i, lab in enumerate(labels)}

    allr = pd.concat(dfs.values())
    tasks = list(tasks or dict.fromkeys(allr["task"]))
    pairs = sorted(allr["pair"].unique())
    block = len(pairs) + gap
    pos = {(t, p): ti * block + pi for ti, t in enumerate(tasks) for pi, p in enumerate(pairs)}
    rng = np.random.default_rng(0)

    fig, ax = plt.subplots(figsize=(1.25 * len(tasks) * len(pairs) + 2.2, 4.6),
                           layout="constrained")
    ax.axhline(100 * chance, ls="--", lw=0.9, color="grey", zorder=1)
    rows = []
    for lab in labels:
        d = dfs[lab]
        d = d[d["task"].isin(tasks)]
        # one value per subject and pair (averages duplicates, e.g. several seeds)
        d = d.groupby(["task", "pair", "subject"], as_index=False)["ba"].mean()
        c, o = colours[lab], offsets[lab]
        for (t, p), g in d.groupby(["task", "pair"]):
            x = pos[(t, p)] + o
            v = 100 * g["ba"].to_numpy()
            ax.scatter(x + rng.uniform(-width * 0.25, width * 0.25, len(v)), v, s=14,
                       color=c, alpha=0.4, marker=markers[lab], linewidths=0, zorder=2)
            ax.errorbar(x, v.mean(), yerr=v.std(ddof=1) if len(v) > 1 else None,
                        fmt=markers[lab], color=c, mec="black", mew=0.8, ms=7,
                        elinewidth=1.4, capsize=3, zorder=4)
            rows.append({"scheme": lab, "task": t, "pair": p, "n": len(v),
                         "ba_mean": v.mean(), "ba_sd": v.std(ddof=1) if len(v) > 1 else np.nan})

    ax.set_xticks([pos[(t, p)] for t in tasks for p in pairs], [p for t in tasks for p in pairs])
    for ti, t in enumerate(tasks):
        x0 = ti * block
        ax.text(x0 + (len(pairs) - 1) / 2, 1.01, t.upper(), transform=ax.get_xaxis_transform(),
                ha="center", va="bottom", fontsize=10)
        if ti:
            ax.axvline(x0 - gap / 2 - 0.5, color="#bbb", lw=0.8)
    ax.set_xlim(-0.6, (len(tasks) - 1) * block + len(pairs) - 0.4)
    ax.set_ylim(0, 102)
    ax.set_xlabel("day pair")
    ax.set_ylabel("balanced accuracy (%)")
    ax.grid(axis="y", alpha=0.3)
    ax.set_axisbelow(True)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)

    handles = ([Line2D([], [], color=colours[lab], marker=markers[lab], ls="none", ms=7,
                       mec="black", mew=0.8, label=lab) for lab in labels]
               + [Line2D([], [], color="grey", marker="o", ls="none", ms=4, alpha=0.5,
                         label="one subject"),
                  Line2D([], [], color="grey", marker="o", ls="-", ms=6, mec="black", mew=0.8,
                         label="mean over subjects (bar = ±1 SD)"),
                  Line2D([], [], color="grey", ls="--", lw=0.9, label=f"chance ({100 * chance:.0f}%)")])
    ax.legend(handles=handles, loc="center left", bbox_to_anchor=(1.01, 0.5),
              frameon=False, fontsize=8.5)

    if out_dir is not None:
        os.makedirs(out_dir, exist_ok=True)
        base = os.path.join(out_dir, name)
        fig.savefig(f"{base}.png", dpi=300, bbox_inches="tight")
        fig.savefig(f"{base}.pdf", bbox_inches="tight")
    return fig, pd.DataFrame(rows)