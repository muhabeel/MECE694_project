"""Aggregate sparse_lr_baseline.py runs over seeds: a tab:l1-style table and a sparse_lr_vs_nsga2-style
figure, one panel per group (e.g. without / with --pvt-detrend).

Each group is a folder holding seed-<s>/ subfolders written by sparse_lr_baseline.py (knee_points.csv,
curve.csv, meta.json). Per seed the numbers are as in that script (mean over its outer folds of each
fold's mean over the held-out subjects); here they are averaged over seeds (+- SD over seeds).

Outputs (--out): table.csv, table.tex (booktabs rows), per_seed.csv, sparse_lr_vs_nsga2_seeds.png/.pdf

Usage:  python experiments/summarize_sparse_lr.py --group "no detrend=results/sparse_lr/session" \\
            --group "PVT detrend=results/sparse_lr/session_detrend" --out results/sparse_lr/session_seeds
"""
import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from utils.plotting.plotting import CATEGORICAL, DOUBLE, INK2, finish, line_handle, percent_axis, save_figure

METHODS = ["NSGA-II (LDA fitness)", "L1 selection + LDA", "L1 logistic regression"]
TABLE_KS = (1, 3, 10)


def load_group(folder):
    """{seed: {"meta", "knees", "curve"}} for the seed-* folders of one group."""
    runs = {}
    for d in sorted(Path(folder).glob("seed-*")):
        if not (d / "meta.json").exists():
            continue
        meta = json.loads((d / "meta.json").read_text(encoding="utf-8"))
        runs[meta["seed"]] = {"meta": meta, "knees": pd.read_csv(d / "knee_points.csv"),
                              "curve": pd.read_csv(d / "curve.csv")}
    if not runs:
        raise SystemExit(f"no seed-*/meta.json under {folder}")
    return runs


def per_seed_rows(group, runs):
    rows = []
    for seed, r in runs.items():
        n_folds = r["meta"]["n_folds"]
        for method in METHODS:
            kp = r["knees"][r["knees"].method == method]
            if kp.empty:
                continue
            c = r["curve"][(r["curve"].method == method) & (r["curve"]["count"] == n_folds)].set_index("k")["mean"]
            rows.append({"group": group, "seed": seed, "method": method, "knee_k_median": kp.k.median(),
                         "knee_ba": kp.ba.mean(), **{f"k<={k}": c.get(k, np.nan) for k in TABLE_KS}})
        rows.append({"group": group, "seed": seed, "method": "All 52 features (LDA)",
                     "knee_k_median": 52, "knee_ba": r["meta"]["all_ba"]})
    return rows


def table(per_seed):
    out = []
    order = METHODS + ["All 52 features (LDA)"]
    for (group, method), g in per_seed.groupby(["group", "method"], sort=False):
        out.append({"group": group, "method": method, "n_seeds": len(g),
                    "knee_k_median": float(g.knee_k_median.median()),
                    "knee_ba_mean": g.knee_ba.mean(), "knee_ba_sd": g.knee_ba.std(ddof=1),
                    **{f"k<={k}": g[f"k<={k}"].mean() for k in TABLE_KS if f"k<={k}" in g}})
    t = pd.DataFrame(out)
    t["_o"] = t.method.map(order.index)
    groups = list(dict.fromkeys(per_seed.group))
    t["_g"] = t.group.map(groups.index)
    return t.sort_values(["_g", "_o"]).drop(columns=["_o", "_g"]).reset_index(drop=True)


def tex(t):
    fmt = lambda v: "" if pd.isna(v) else f"{v:.3f}"
    lines = [r"\begin{tabular}{@{}llcc" + "c" * len(TABLE_KS) + "@{}}", r"\toprule",
             "Features & Selector & Knee size (median) & BA at knee & "
             + " & ".join(f"$k\\le{k}$" for k in TABLE_KS) + r" \\", r"\midrule"]
    for i, (group, g) in enumerate(t.groupby("group", sort=False)):
        if i:
            lines.append(r"\midrule")
        for j, (_, r) in enumerate(g.iterrows()):
            row = r.to_dict()
            ba = f"${r.knee_ba_mean:.3f}\\pm{r.knee_ba_sd:.3f}$" if r.n_seeds > 1 else fmt(r.knee_ba_mean)
            ks = [fmt(row.get(f"k<={k}")) if r.method.startswith(("NSGA", "L1")) else "" for k in TABLE_KS]
            lines.append(" & ".join([group if j == 0 else "", r.method, f"{r.knee_k_median:g}", ba] + ks) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(lines) + "\n"


def plot(groups, path):
    n = len(groups)
    fig, axes = plt.subplots(1, n, figsize=(DOUBLE if n > 1 else DOUBLE * 0.75, 3.2), sharey=True, squeeze=False)
    chance = None
    present = []
    for ax, (group, runs) in zip(axes[0], groups.items()):
        seeds = sorted(runs)
        n_classes = runs[seeds[0]]["meta"]["n_classes"]
        chance = 100 / n_classes
        for i, method in enumerate(METHODS):
            curves = []
            for s in seeds:
                c = runs[s]["curve"]
                c = c[(c.method == method) & (c["count"] == runs[s]["meta"]["n_folds"])].set_index("k")["mean"]
                if len(c):
                    curves.append(c.rename(s))
            if len(curves) != len(seeds):
                continue
            present.append(method)
            m = pd.concat(curves, axis=1).dropna()          # k with every fold in every seed
            mean, sd = 100 * m.mean(axis=1), 100 * m.std(axis=1, ddof=1).fillna(0)
            ax.plot(mean.index, mean, color=CATEGORICAL[i], lw=1.6, zorder=3)
            ax.fill_between(mean.index, mean - sd, mean + sd, color=CATEGORICAL[i], alpha=0.15, lw=0, zorder=2)
            kps = [runs[s]["knees"][runs[s]["knees"].method == method] for s in seeds]
            seed_k = [kp.k.median() for kp in kps]
            seed_ba = [100 * kp.ba.mean() for kp in kps]
            ax.scatter(seed_k, seed_ba, color=CATEGORICAL[i], s=22, marker="D", edgecolor="white", lw=0.6, zorder=4)
            ax.scatter([np.median(seed_k)], [np.mean(seed_ba)], color=CATEGORICAL[i], s=110,
                       marker="*", edgecolor=INK2, lw=0.6, zorder=5)
        all_ba = 100 * np.mean([runs[s]["meta"]["all_ba"] for s in seeds])
        ax.axhline(all_ba, color=INK2, ls=(0, (4, 3)), lw=0.9)
        ax.text(0.98, all_ba, f"all 52: {all_ba:.1f}%", color=INK2, fontsize=7,
                ha="right", va="bottom", transform=ax.get_yaxis_transform())
        ax.axhline(chance, color=INK2, lw=0.6, alpha=0.5)
        ax.set_title(f"{group} ({len(seeds)} seeds)", fontsize=9, loc="left")
        ax.set_xlabel("number of selected features (k)")
    axes[0, 0].set_ylabel("held-out balanced accuracy")
    axes[0, 0].set_ylim(chance - 5, 90)
    percent_axis(axes[0, 0])
    handles = [line_handle(CATEGORICAL[i], m) for i, m in enumerate(METHODS) if m in present]
    handles += [line_handle(INK2, "seed knee", "D", ls="none"), line_handle(INK2, "mean knee", "*", ls="none"),
                line_handle(INK2, "all 52 features (LDA)", ls=(0, (4, 3)), lw=0.9)]
    save_figure(finish(fig, "NSGA-II vs sparse logistic regression as feature selector, over seeds",
                       "LSSO-5 outer folds (inner LSSO-3); the seed sets the fold assignment. Curves: mean over "
                       "seeds of the fold-mean held-out BA of each fold's best subset with at most k features "
                       "(selection score); band: +-SD over seeds. Diamonds: per-seed knee (median k, mean BA); "
                       "star: over seeds. Knees chosen on the selection subjects only.", handles, ncol=3), path)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--group", action="append", required=True, metavar="NAME=DIR",
                    help="a label and a folder of seed-* runs; repeat for several panels")
    ap.add_argument("--out", type=Path, default=PROJECT_ROOT / "results" / "sparse_lr" / "seeds")
    args = ap.parse_args()
    groups = {}
    for g in args.group:
        name, _, folder = g.partition("=")
        if not folder:
            ap.error(f"--group must be NAME=DIR, got {g!r}")
        groups[name] = load_group(folder)

    per_seed = pd.DataFrame([row for name, runs in groups.items() for row in per_seed_rows(name, runs)])
    t = table(per_seed)
    args.out.mkdir(parents=True, exist_ok=True)
    per_seed.to_csv(args.out / "per_seed.csv", index=False)
    t.to_csv(args.out / "table.csv", index=False)
    (args.out / "table.tex").write_text(tex(t), encoding="utf-8")
    plot(groups, args.out / "sparse_lr_vs_nsga2_seeds")
    with pd.option_context("display.width", 160, "display.max_columns", 20):
        print(t.round(3).to_string(index=False))
    print(f"\n-> {args.out}")


if __name__ == "__main__":
    main()
