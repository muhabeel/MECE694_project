import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D


def plot_ba_vs_k(curve_df, band="sd", mark_knee=True, knee_tol=0.01, kmax=None,
                 out_dir=None, name="ba_vs_k_methods"):
    """Mean BA against number of features k for every method x pvt_detrend combination.

    curve_df : columns method, k, mean (BA averaged over folds), seed, pvt_detrend
    Each curve is the mean over seeds; band = ±1 SD over seeds ("sd") or None.
    Colour = method, line style = PVT detrending (solid = off, dashed = on).
    mark_knee : mark each curve's knee, the smallest k whose mean BA is within
                `knee_tol` (0.01 = 1 point) of that curve's best.
    kmax      : cut the x-axis (useful when one method runs to many more features).
    Returns the figure and a summary table (best BA, k at best, knee k, BA at knee)."""
    d = curve_df.copy()
    d["pvt_detrend"] = d["pvt_detrend"].astype(bool)
    methods = list(dict.fromkeys(d["method"]))
    palette = ["tab:blue", "tab:orange", "tab:green", "tab:red", "tab:purple", "tab:brown"]
    colours = {m: palette[i % len(palette)] for i, m in enumerate(methods)}
    styles = {False: "-", True: "--"}
    markers = ["o", "s", "^", "D", "v", "P"]

    fig, ax = plt.subplots(figsize=(7.6, 4.8), layout="constrained")
    rows = []
    for i, m in enumerate(methods):
        for det in (False, True):
            g = d[(d.method == m) & (d.pvt_detrend == det)]
            if g.empty:
                continue
            s = g.groupby("k")["mean"].agg(["mean", "std", "count"]).sort_index()
            if kmax is not None:
                s = s[s.index <= kmax]
            c = colours[m]
            x, y = s.index.to_numpy(), 100 * s["mean"].to_numpy()
            ax.plot(x, y, color=c, ls=styles[det], lw=1.6, zorder=3)
            if band == "sd" and s["count"].max() > 1:
                sd = 100 * s["std"].fillna(0).to_numpy()
                ax.fill_between(x, y - sd, y + sd, color=c, alpha=0.08 if det else 0.12,
                                linewidth=0, zorder=1)
            best = s["mean"].max()
            knee_k = s.index[s["mean"] >= best - knee_tol][0]
            if mark_knee:
                ax.plot(knee_k, 100 * s.loc[knee_k, "mean"], marker=markers[i % len(markers)],
                        ms=8, color=c, mec="black", mew=0.9,
                        mfc=c if not det else "white", zorder=4)
            rows.append({"method": m, "pvt_detrend": det, "best_ba": best,
                         "k_at_best": s["mean"].idxmax(), "knee_k": knee_k,
                         "ba_at_knee": s.loc[knee_k, "mean"], "n_seeds": int(s["count"].max())})

    ax.set_xlabel("number of features (k)")
    ax.set_ylabel("held-out BA (%, mean over seeds)")
    ax.grid(alpha=0.3)
    ax.set_axisbelow(True)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)

    handles = [Line2D([], [], color=colours[m], lw=2, label=m) for m in methods]
    handles += [Line2D([], [], color="grey", ls="-", lw=1.6, label="no PVT detrending"),
                Line2D([], [], color="grey", ls="--", lw=1.6, label="PVT-detrended")]
    if mark_knee:
        handles += [Line2D([], [], color="grey", marker="o", ls="none", ms=7, mec="black",
                           label=f"knee (within {100 * knee_tol:g} pt of best)")]
    if band == "sd":
        handles.append(plt.Rectangle((0, 0), 1, 1, color="grey", alpha=0.2, label="±1 SD over seeds"))
    ax.legend(handles=handles, loc="center left", bbox_to_anchor=(1.01, 0.5),
              frameon=False, fontsize=8.5)

    if out_dir is not None:
        os.makedirs(out_dir, exist_ok=True)
        base = os.path.join(out_dir, name)
        fig.savefig(f"{base}.png", dpi=300, bbox_inches="tight")
        fig.savefig(f"{base}.pdf", bbox_inches="tight")
    return fig, pd.DataFrame(rows)


def plot_knee_efficiency(knee_points_df, out_dir=None, name="knee_efficiency_methods", seed=0):
    """Knee size vs held-out BA for every method x pvt_detrend combination.

    knee_points_df : columns method, fold, k, ba, seed, pvt_detrend (one row per fold knee)
    Small markers: every fold knee of every seed (k jittered slightly, since it is an integer).
    Large markers: mean over seeds (each seed averaged over its folds first), with ±1 SD
    over seeds in both directions. Colour = method (same colours as plot_ba_vs_k),
    filled = no PVT detrending, hollow = PVT-detrended. Up and to the left is better:
    higher accuracy with fewer features.
    Returns the figure, the per-seed table and the summary table."""
    rng = np.random.default_rng(seed)
    d = knee_points_df.copy()
    d["pvt_detrend"] = d["pvt_detrend"].astype(bool)
    d["ba_pct"] = 100 * d["ba"]
    methods = list(dict.fromkeys(d["method"]))
    palette = ["tab:blue", "tab:orange", "tab:green", "tab:red", "tab:purple", "tab:brown"]
    colours = {m: palette[i % len(palette)] for i, m in enumerate(methods)}
    shapes = ["o", "s", "^", "D", "v", "P"]
    markers = {m: shapes[i % len(shapes)] for i, m in enumerate(methods)}

    per_seed = (d.groupby(["method", "pvt_detrend", "seed"], sort=False)
                 .agg(k=("k", "mean"), ba=("ba_pct", "mean"), n_folds=("fold", "nunique"))
                 .reset_index())
    summary = (per_seed.groupby(["method", "pvt_detrend"], sort=False)
                       .agg(k_mean=("k", "mean"), k_sd=("k", "std"),
                            ba_mean=("ba", "mean"), ba_sd=("ba", "std"),
                            n_seeds=("seed", "nunique"))
                       .reset_index())

    fig, ax = plt.subplots(figsize=(7.4, 4.8), layout="constrained")
    for (m, det), g in d.groupby(["method", "pvt_detrend"], sort=False):
        c = colours[m]
        ax.scatter(g["k"] + rng.uniform(-0.25, 0.25, len(g)), g["ba_pct"], s=18,
                   marker=markers[m], facecolors="white" if det else c, edgecolors=c,
                   linewidths=0.8, alpha=0.35, zorder=2)
    for _, r in summary.iterrows():
        c = colours[r.method]
        ax.errorbar(r.k_mean, r.ba_mean, xerr=r.k_sd, yerr=r.ba_sd, fmt=markers[r.method],
                    ms=11, color=c, mfc="white" if r.pvt_detrend else c, mec="black",
                    mew=1.0, ecolor=c, elinewidth=1.6, capsize=4, zorder=4)

    ax.set_xlabel("features in the knee subset (k)")
    ax.set_ylabel("held-out BA at the knee (%)")
    ax.grid(alpha=0.3)
    ax.set_axisbelow(True)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)

    n_seeds = int(summary["n_seeds"].max())
    handles = [Line2D([], [], color=colours[m], marker=markers[m], ls="none", ms=8,
                      mec="black", label=m) for m in methods]
    handles += [Line2D([], [], color="grey", marker="o", ls="none", ms=8, mec="black",
                       label="no PVT detrending"),
                Line2D([], [], color="grey", marker="o", ls="none", ms=8, mfc="white",
                       mec="black", label="PVT-detrended"),
                Line2D([], [], color="grey", marker="o", ls="none", ms=4, alpha=0.4,
                       label="one fold knee"),
                Line2D([], [], color="grey", marker="o", ls="-", ms=8, mec="black",
                       label=f"mean of {n_seeds} seeds (±1 SD)")]
    ax.legend(handles=handles, loc="center left", bbox_to_anchor=(1.01, 0.5),
              frameon=False, fontsize=8.5)

    if out_dir is not None:
        os.makedirs(out_dir, exist_ok=True)
        base = os.path.join(out_dir, name)
        fig.savefig(f"{base}.png", dpi=300, bbox_inches="tight")
        fig.savefig(f"{base}.pdf", bbox_inches="tight")
    return fig, per_seed, summary


def plot_l1_knee_diagnostics(knees_df, out_dir=None, name="l1_knee_diagnostics", seed=0):
    """Three checks on the L1-logistic knees (one row per fold, seed and pvt_detrend):

    (a) held-out BA refitting LDA vs keeping the logistic model, on the same features.
        Points on the diagonal mean the classifier does not matter, so any gap to
        NSGA-II comes from which features were selected.
    (b) knee size against the chosen regularisation C (log scale): how stable L1's
        choice of subset size is across folds and seeds.
    (c) inner BA (used to choose C) against held-out BA: how well the inner score
        predicts the held-out result.
    Filled = no PVT detrending, hollow = PVT-detrended.
    Returns the figure and a summary table per pvt_detrend."""
    rng = np.random.default_rng(seed)
    d = knees_df.copy()
    d["pvt_detrend"] = d["pvt_detrend"].astype(bool)
    c = "tab:orange"
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.3), layout="constrained")

    def pts(ax, x, y, det, s=24):
        ax.scatter(x, y, s=s, facecolors="white" if det else c, edgecolors=c,
                   linewidths=0.9, alpha=0.75, zorder=3)

    # (a) LR vs LDA on the same subsets
    ax = axes[0]
    for det, g in d.groupby("pvt_detrend"):
        pts(ax, 100 * g.holdout_ba_lr, 100 * g.holdout_ba_lda, det)
    lo = 100 * min(d.holdout_ba_lr.min(), d.holdout_ba_lda.min()) - 2
    hi = 100 * max(d.holdout_ba_lr.max(), d.holdout_ba_lda.max()) + 2
    ax.plot([lo, hi], [lo, hi], color="grey", lw=0.9, ls="--", zorder=1)
    ax.set_xlim(lo, hi); ax.set_ylim(lo, hi); ax.set_aspect("equal")
    ax.set_xlabel("held-out BA, L1 logistic model (%)")
    ax.set_ylabel("held-out BA, LDA refit (%)")
    ax.set_title("(a) classifier on the same features", loc="left", fontsize=10)

    # (b) k vs C
    ax = axes[1]
    for det, g in d.groupby("pvt_detrend"):
        pts(ax, g.C * np.exp(rng.uniform(-0.06, 0.06, len(g))), g.k, det)
    ax.set_xscale("log")
    ax.set_xlabel("chosen C (log scale; larger = weaker penalty)")
    ax.set_ylabel("features in the knee subset (k)")
    ax.set_title("(b) chosen subset size", loc="left", fontsize=10)

    # (c) inner vs held-out
    ax = axes[2]
    for det, g in d.groupby("pvt_detrend"):
        pts(ax, 100 * g.inner_ba, 100 * g.holdout_ba_lda, det)
    lo = 100 * min(d.inner_ba.min(), d.holdout_ba_lda.min()) - 2
    hi = 100 * max(d.inner_ba.max(), d.holdout_ba_lda.max()) + 2
    ax.plot([lo, hi], [lo, hi], color="grey", lw=0.9, ls="--", zorder=1)
    ax.set_xlim(lo, hi); ax.set_ylim(lo, hi); ax.set_aspect("equal")
    ax.set_xlabel("inner BA used to choose C (%)")
    ax.set_ylabel("held-out BA, LDA refit (%)")
    ax.set_title("(c) inner score vs held-out", loc="left", fontsize=10)

    for ax in axes:
        ax.grid(alpha=0.3)
        ax.set_axisbelow(True)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
    handles = [Line2D([], [], color=c, marker="o", ls="none", ms=7, label="no PVT detrending"),
               Line2D([], [], color=c, marker="o", ls="none", ms=7, mfc="white", label="PVT-detrended"),
               Line2D([], [], color="grey", ls="--", lw=0.9, label="equal (diagonal)")]
    fig.legend(handles=handles, loc="outside lower center", ncol=3, frameon=False, fontsize=9)

    summary = (d.groupby("pvt_detrend")
                .apply(lambda g: pd.Series({
                    "n_knees": len(g),
                    "lda_minus_lr_mean": (g.holdout_ba_lda - g.holdout_ba_lr).mean(),
                    "k_median": g.k.median(), "k_min": g.k.min(), "k_max": g.k.max(),
                    "share_k_le_4": (g.k <= 4).mean(),
                    "inner_vs_holdout_r": np.corrcoef(g.inner_ba, g.holdout_ba_lda)[0, 1]}),
                       include_groups=False)
                .reset_index())

    if out_dir is not None:
        os.makedirs(out_dir, exist_ok=True)
        base = os.path.join(out_dir, name)
        fig.savefig(f"{base}.png", dpi=300, bbox_inches="tight")
        fig.savefig(f"{base}.pdf", bbox_inches="tight")
    return fig, summary


def plot_l1_path(path_df, ba_col="holdout_ba_lda", out_dir=None, name="l1_regularisation_path"):
    """The full L1 regularisation path (one row per C, fold, seed and pvt_detrend).

    Left : inner BA (what C is chosen on) and held-out BA along C, mean over folds and
           seeds. Where the two curves peak at different C, choosing C by the inner
           score lands on the wrong subset size.
    Right: number of selected features along C (median, band = 25th-75th percentile).
    Solid = no PVT detrending, dashed = PVT-detrended.
    Also returns a per-fold table comparing the C chosen by inner BA with the best C in
    hindsight (oracle, held-out) - the gap is what L1's choice of C costs. The oracle
    uses the test data, so it is a diagnostic, never a result to report as performance."""
    d = path_df.copy()
    d["pvt_detrend"] = d["pvt_detrend"].astype(bool)
    d["logC"] = np.round(np.log10(d["C"]), 3)     # shared grid, robust to float noise
    styles = {False: "-", True: "--"}
    c_in, c_out, c_k = "tab:grey", "tab:orange", "tab:orange"

    fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 4.4), layout="constrained")
    for det, g in d.groupby("pvt_detrend"):
        s = g.groupby("logC").agg(C=("C", "mean"), inner=("inner_ba", "mean"),
                                  held=(ba_col, "mean"), k_med=("k", "median"),
                                  k_lo=("k", lambda v: v.quantile(0.25)),
                                  k_hi=("k", lambda v: v.quantile(0.75)))
        a1.plot(s.C, 100 * s.inner, color=c_in, ls=styles[det], lw=1.6)
        a1.plot(s.C, 100 * s.held, color=c_out, ls=styles[det], lw=1.6)
        a2.plot(s.C, s.k_med, color=c_k, ls=styles[det], lw=1.6)
        a2.fill_between(s.C, s.k_lo, s.k_hi, color=c_k, alpha=0.08 if det else 0.15, linewidth=0)
    a1.axhline(50, color="grey", lw=0.8, ls=":")
    for ax in (a1, a2):
        ax.set_xscale("log")
        ax.set_xlabel("C (log scale; larger = weaker penalty, more features)")
        ax.grid(alpha=0.3)
        ax.set_axisbelow(True)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
    a1.set_ylabel("balanced accuracy (%, mean over folds and seeds)")
    a1.set_title("inner vs held-out BA along the path", loc="left", fontsize=10)
    a2.set_ylabel("features selected (median, band = IQR)")
    a2.set_title("subset size along the path", loc="left", fontsize=10)

    handles = [Line2D([], [], color=c_in, lw=2, label="inner BA (used to choose C)"),
               Line2D([], [], color=c_out, lw=2, label="held-out BA (LDA refit)" if ba_col.endswith("lda")
                      else "held-out BA"),
               Line2D([], [], color="black", ls="-", lw=1.6, label="no PVT detrending"),
               Line2D([], [], color="black", ls="--", lw=1.6, label="PVT-detrended")]
    fig.legend(handles=handles, loc="outside lower center", ncol=4, frameon=False, fontsize=9)

    # chosen (best inner) vs oracle (best held-out) per fold, seed and detrend setting
    rows = []
    for key, g in d.groupby(["pvt_detrend", "seed", "fold"]):
        ch = g.loc[g["inner_ba"].idxmax()]
        orc = g.loc[g[ba_col].idxmax()]
        rows.append({"pvt_detrend": key[0], "seed": key[1], "fold": key[2],
                     "k_chosen": ch.k, "ba_chosen": ch[ba_col],
                     "k_oracle": orc.k, "ba_oracle": orc[ba_col],
                     "selection_loss": orc[ba_col] - ch[ba_col]})
    sel = pd.DataFrame(rows)

    if out_dir is not None:
        os.makedirs(out_dir, exist_ok=True)
        base = os.path.join(out_dir, name)
        fig.savefig(f"{base}.png", dpi=300, bbox_inches="tight")
        fig.savefig(f"{base}.pdf", bbox_inches="tight")
    return fig, sel