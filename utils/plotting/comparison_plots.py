"""Cross-run comparison figures: classifiers, NSGA-II selectors and outlier tracks.
Same style as plotting.py (fixed colour + marker per classifier / track, PNG + PDF).

  plot_fronts_by_classifier   outer-CV Pareto fronts of NSGA-II run with each classifier
  plot_benchmark_ba           per-subject held-out BA per classifier (paired), per subset
  plot_selector_vs_evaluator  mean BA: feature-selection classifier x evaluating classifier
  plot_confusion_matrices     row-normalised confusion matrix per classifier
  plot_sensitivity_specificity  per-class sensitivity and specificity per classifier
  plot_accuracy_vs_cost       held-out BA vs fit time per classifier
  plot_outlier_tracks         outer-CV BA change from outlier removal, and hypervolume
  benchmark_figures(out)      all benchmark figures from a benchmark_classifiers output folder
"""
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from utils.plotting.plotting import (DATASET_LABELS, DOUBLE, INK, INK2, SEQUENTIAL_CMAP, SUBSET_LABELS, SUBSET_NOTE, SURFACE,
                      band_handle, chance_line, classifier_style, finish, front_by_k, header,
                      line_handle, percent_axis, save_figure, track_style)

SUBJECT_LINE = "#d9d8d3"


def _stars(p):
    return "***" if p < 0.001 else "**" if p < 0.01 else "*" if p < 0.05 else ""


def _ordered(values, order):
    present = list(dict.fromkeys(values))
    return [v for v in order if v in present] + [v for v in present if v not in order]


# --------------------------------------------------------------------------- #
# NSGA-II fronts across classifiers
# --------------------------------------------------------------------------- #
def plot_fronts_by_classifier(runs, n_classes=3, title=None):
    """runs: {classifier: results dict (run_nsga2.run / load_run)} on the same data.
    One line per classifier: mean outer-CV held-out BA per subset size, band = range
    across folds, hollow markers = size not found by every fold."""
    fig, ax = plt.subplots(figsize=(DOUBLE, 3.2))
    handles, n_feat = [], 0
    for clf, run in runs.items():
        st = classifier_style(clf)
        cv = front_by_k(run["outer"])
        n_folds = len(run["outer_folds"])
        n_feat = max(n_feat, len(run["feature_names"]))
        ax.fill_between(cv.index, cv.lo * 100, cv.hi * 100, color=st["color"], alpha=0.10, lw=0)
        ax.plot(cv.index, cv["mean"] * 100, color=st["color"], lw=1.6, zorder=3)
        full = cv.n_folds == n_folds
        ax.plot(cv.index[full], cv["mean"][full] * 100, st["marker"], color=st["color"], ms=4.5, zorder=4)
        ax.plot(cv.index[~full], cv["mean"][~full] * 100, st["marker"], color=st["color"], mfc=SURFACE,
                ms=4.5, zorder=4)
        knee = run["knee_k"]
        handles.append(line_handle(st["color"], f"{st['label']} (knee {knee})", st["marker"]))
    chance_line(ax, n_classes)
    ax.set_xlim(0, n_feat + 6)
    ax.set_xlabel("number of selected features")
    ax.set_ylabel("held-out balanced accuracy")
    percent_axis(ax)
    handles.append(band_handle(INK2, "range across outer folds", 0.12))
    return finish(fig, title, "NSGA-II run with each classifier inside its fitness. Accuracy on "
                  "outer-CV held-out subjects; hollow markers: size not found by every fold.",
                  handles, ncol=min(len(handles), 5))


# --------------------------------------------------------------------------- #
# Benchmark figures
# --------------------------------------------------------------------------- #
def _selector_rows(df, selector):
    """Rows of one selector plus the shared 'all features' rows (selector '-')."""
    return df[(df.selector == selector) | ((df.selector == "-") & (df.subset == "all"))]


def plot_benchmark_ba(per_subject, stats, selector, n_classes=3, classifiers=None, title=None):
    """Held-out BA of every subject for each classifier (dots joined by a grey line
    per subject), mean and 95% CI next to them, one panel per feature subset.
    Stars: classifier pairs that differ (paired Wilcoxon, Holm-corrected)."""
    df = _selector_rows(per_subject, selector)
    subsets = _ordered(df.subset, list(SUBSET_LABELS))
    classifiers = classifiers or list(dict.fromkeys(df.classifier))
    fig, axes = plt.subplots(1, len(subsets), figsize=(DOUBLE, 3.3), sharey=True, squeeze=False)
    axes = axes[0]
    x = np.arange(len(classifiers))
    for ax, subset in zip(axes, subsets):
        g = df[df.subset == subset]
        wide = g.pivot_table(index="subject", columns="classifier", values="ba")[classifiers] * 100
        for _, row in wide.iterrows():
            ax.plot(x, row.values, color=SUBJECT_LINE, lw=0.7, zorder=1)
        for i, clf in enumerate(classifiers):
            st = classifier_style(clf)
            v = wide[clf].dropna().values
            ax.scatter(np.full(len(v), i), v, s=9, color=st["color"], alpha=0.55, lw=0, zorder=2)
            mean, half = _mean_ci(v)
            ax.errorbar(i + 0.24, mean, yerr=half, fmt=st["marker"], color=st["color"], ms=5.5,
                        elinewidth=1.5, capsize=0, zorder=4, mec=SURFACE, mew=0.6)
            ax.annotate(f"{mean:.0f}", (i + 0.24, mean), xytext=(5, 0), textcoords="offset points",
                        va="center", ha="left", fontsize=7, color=INK)
        chance_line(ax, n_classes, label=ax is axes[-1])
        ax.set_xticks(x, [classifier_style(c)["label"].replace(" network", "\nnetwork") for c in classifiers])
        ax.set_xlim(-0.5, len(classifiers) - 0.2)
        ax.grid(axis="x", visible=False)
        k = g.k.mean()
        ax.set_title(f"{SUBSET_LABELS.get(subset, subset)}" + ("" if subset == "all" else f" · k ≈ {k:.0f}"),
                     fontsize=8)
        # significance brackets
        sel = "-" if subset == "all" else selector
        sig = stats[(stats.selector == sel) & (stats.subset == subset) & stats.significant] if len(stats) else stats
        top = np.nanmax(wide.values)
        for j, r in enumerate(sig.sort_values("p_holm").itertuples()):
            if r.a not in classifiers or r.b not in classifiers:
                continue
            a, b = sorted([classifiers.index(r.a), classifiers.index(r.b)])
            y = top + 3 + 4 * j
            ax.plot([a, a, b, b], [y - 1, y, y, y - 1], color=INK2, lw=0.8)
            ax.text((a + b) / 2, y, _stars(r.p_holm), ha="center", va="bottom", color=INK, fontsize=8)
    axes[0].set_ylabel("held-out balanced accuracy")
    percent_axis(axes[0])
    handles = [line_handle(SUBJECT_LINE, "one held-out subject", lw=0.9),
               line_handle(INK2, "mean ± 95% CI (number = mean %)", "o", ls="-", lw=1.5)]
    return finish(fig, title, f"Subsets selected by NSGA-II with {classifier_style(selector)['label']} and "
                  "hyperparameters tuned on other subjects. " + SUBSET_NOTE + "\n* / ** / ***: pair differs "
                  "(paired Wilcoxon over subjects, Holm-corrected p < .05 / .01 / .001).", handles)


def plot_selector_vs_evaluator(summary, subsets=("sparse", "min_error"), title=None):
    """Mean held-out BA for every (feature-selection classifier, evaluating classifier)
    pair, one heatmap per subset, shared colour scale."""
    s = summary[summary.subset.isin(subsets) & (summary.selector != "-")]
    subsets = [x for x in subsets if x in set(s.subset)]
    selectors = list(dict.fromkeys(s.selector))
    clfs = list(dict.fromkeys(s.classifier))
    vmin, vmax = np.floor(s.ba_mean.min() * 100 - 1), np.ceil(s.ba_mean.max() * 100 + 1)
    fig = plt.figure(figsize=(DOUBLE, 0.9 + 0.42 * len(selectors) + 0.6))
    gs = fig.add_gridspec(1, len(subsets) + 1, width_ratios=[1] * len(subsets) + [0.04], wspace=0.15)
    for i, subset in enumerate(subsets):
        ax = fig.add_subplot(gs[i])
        m = (s[s.subset == subset].pivot_table(index="selector", columns="classifier", values="ba_mean")
             .reindex(index=selectors, columns=clfs) * 100)
        im = ax.imshow(m.values, cmap=SEQUENTIAL_CMAP, vmin=vmin, vmax=vmax, aspect="auto")
        for (r, c), v in np.ndenumerate(m.values):
            if np.isfinite(v):
                ax.text(c, r, f"{v:.1f}", ha="center", va="center", fontsize=7.5,
                        color=SURFACE if (v - vmin) / (vmax - vmin) > 0.6 else INK)
        ax.set_xticks(range(len(clfs)), [classifier_style(c)["label"] for c in clfs])
        ax.set_yticks(range(len(selectors)), [classifier_style(c)["label"] for c in selectors] if i == 0
                      else [""] * len(selectors))
        ax.set_title(SUBSET_LABELS.get(subset, subset), fontsize=8)
        ax.set_xlabel("evaluated with")
        if i == 0:
            ax.set_ylabel("features selected with")
        ax.grid(False)
        for sp in ax.spines.values():
            sp.set_visible(False)
    cb = fig.colorbar(im, cax=fig.add_subplot(gs[-1]))
    cb.outline.set_visible(False)
    cb.set_label("held-out BA (%)", fontsize=7, color=INK2)
    cb.ax.tick_params(labelsize=6.5)
    h = fig.get_size_inches()[1]
    top_in = header(fig, title, "Mean held-out balanced accuracy. Wrapper selection is classifier-specific: "
                    "the diagonal is each classifier on its own subsets.") + 0.2
    fig.subplots_adjust(left=0.13, right=0.93, top=1 - top_in / h, bottom=0.42 / h)
    return fig


def plot_confusion_matrices(matrices, class_names, title=None, subtitle=None):
    """matrices: {classifier: (n, n) counts, rows = true class}. Row-normalised %,
    one panel per classifier, shared 0-100% colour scale."""
    clfs = list(matrices)
    n = len(class_names)
    names = list(class_names.values())
    fig = plt.figure(figsize=(DOUBLE, 2.15 + 0.12 * n))
    gs = fig.add_gridspec(1, len(clfs) + 1, width_ratios=[1] * len(clfs) + [0.05], wspace=0.12)
    for i, clf in enumerate(clfs):
        ax = fig.add_subplot(gs[i])
        cm = np.asarray(matrices[clf], float)
        pct = 100 * cm / np.maximum(cm.sum(1, keepdims=True), 1)
        im = ax.imshow(pct, cmap=SEQUENTIAL_CMAP, vmin=0, vmax=100)
        for (r, c), v in np.ndenumerate(pct):
            ax.text(c, r, f"{v:.0f}", ha="center", va="center", fontsize=7.5,
                    color=SURFACE if v > 55 else INK, fontweight="bold" if r == c else "normal")
        ax.set_xticks(range(n), names, rotation=30, ha="right", rotation_mode="anchor", fontsize=7)
        ax.set_yticks(range(n), names if i == 0 else [""] * n, fontsize=7)
        bal = np.mean(np.diag(pct))
        ax.set_title(f"{classifier_style(clf)['label']} · BA {bal:.0f}%", fontsize=8)
        ax.set_xlabel("predicted")
        if i == 0:
            ax.set_ylabel("true")
        ax.grid(False)
        for sp in ax.spines.values():
            sp.set_visible(False)
    cb = fig.colorbar(im, cax=fig.add_subplot(gs[-1]))
    cb.outline.set_visible(False)
    cb.set_label("% of true class", fontsize=7, color=INK2)
    cb.ax.tick_params(labelsize=6.5)
    h = fig.get_size_inches()[1]
    top_in = header(fig, title, subtitle or "Rows: true class (each row sums to 100%). Diagonal = "
                    "sensitivity. Summed over held-out subjects and both train/test directions.") + 0.25
    fig.subplots_adjust(left=0.12, right=0.93, top=1 - top_in / h, bottom=0.75 / h)
    return fig


def _mean_ci(v):
    from scipy.stats import t
    v = np.asarray(v, float)
    v = v[np.isfinite(v)]
    if len(v) < 2:
        return (v.mean() if len(v) else np.nan), 0.0
    return v.mean(), t.ppf(0.975, len(v) - 1) * v.std(ddof=1) / np.sqrt(len(v))


def plot_sensitivity_specificity(rows, class_names, classifiers=None, title=None, subtitle=None):
    """rows: per-subject benchmark rows of ONE selector and subset. Two panels on the
    same scale: per-class sensitivity and specificity, mean +- 95% CI over subjects."""
    classifiers = classifiers or list(dict.fromkeys(rows.classifier))
    names = list(class_names.values())
    fig, axes = plt.subplots(1, 2, figsize=(DOUBLE, 2.8), sharey=True)
    width = 0.7 / len(classifiers)
    for ax, (metric, label) in zip(axes, [("sens", "Sensitivity (recall of the class)"),
                                          ("spec", "Specificity (other classes rejected)")]):
        for j, clf in enumerate(classifiers):
            st = classifier_style(clf)
            g = rows[rows.classifier == clf]
            for i, name in enumerate(names):
                m, h = _mean_ci(g[f"{metric}_{name}"] * 100)
                xpos = i + (j - (len(classifiers) - 1) / 2) * width
                ax.errorbar(xpos, m, yerr=h, fmt=st["marker"], color=st["color"], ms=5, elinewidth=1.4,
                            capsize=0, mec=SURFACE, mew=0.6)
        ax.set_xticks(range(len(names)), names)
        ax.set_xlim(-0.6, len(names) - 0.4)
        ax.grid(axis="x", visible=False)
        for i in range(1, len(names)):
            ax.axvline(i - 0.5, color=GRID_SEP, lw=0.8)
        ax.set_title(label, fontsize=8)
        ax.set_ylim(0, 100)
    axes[0].set_ylabel("% (mean ± 95% CI over subjects)")
    percent_axis(axes[0])
    handles = [line_handle(classifier_style(c)["color"], classifier_style(c)["label"],
                           classifier_style(c)["marker"], ls="") for c in classifiers]
    return finish(fig, title, subtitle, handles)


GRID_SEP = "#d0cfca"


def plot_accuracy_vs_cost(summary, selector, title=None):
    """Held-out BA (mean +- 95% CI) against mean fit + predict time per split (log
    scale), one panel per feature subset."""
    s = _selector_rows(summary, selector)
    subsets = _ordered(s.subset, list(SUBSET_LABELS))
    fig, axes = plt.subplots(1, len(subsets), figsize=(DOUBLE, 2.7), sharey=True, sharex=True, squeeze=False)
    axes = axes[0]
    for ax, subset in zip(axes, subsets):
        g = s[s.subset == subset]
        for r in g.itertuples():
            st = classifier_style(r.classifier)
            ax.errorbar(r.fit_time_ms, r.ba_mean * 100, yerr=[[100 * (r.ba_mean - r.ba_ci_low)],
                                                              [100 * (r.ba_ci_high - r.ba_mean)]],
                        fmt=st["marker"], color=st["color"], ms=5.5, elinewidth=1.3, capsize=0,
                        mec=SURFACE, mew=0.6)
            ax.annotate(st["label"].replace(" network", ""), (r.fit_time_ms, r.ba_mean * 100), xytext=(6, 0),
                        textcoords="offset points", va="center", fontsize=7, color=INK)
        ax.set_xscale("log")
        ax.set_title(SUBSET_LABELS.get(subset, subset), fontsize=8)
        ax.set_xlabel("fit + predict time per split (ms, log)")
    axes[0].set_ylabel("held-out balanced accuracy")
    percent_axis(axes[0])
    lo, hi = axes[0].get_xlim()
    axes[0].set_xlim(lo, hi * 3)
    return finish(fig, title, "Upper left is better: accurate and cheap. Times include the fit on one "
                  "training session and prediction of the other.")


def benchmark_figures(out, fig_dir=None, title_prefix=None):
    """Render every benchmark figure from a benchmark_classifiers output folder."""
    out = Path(out)
    fig_dir = Path(fig_dir) if fig_dir else out / "figures"
    per_subject = pd.read_csv(out / "per_subject.csv")
    summary = pd.read_csv(out / "summary.csv")
    stats = pd.read_csv(out / "stats.csv") if (out / "stats.csv").stat().st_size > 1 else pd.DataFrame()
    with open(out / "config.json") as fh:
        cfg = json.load(fh)
    with open(out / "confusion.json") as fh:
        conf = json.load(fh)
    class_names = {int(k): v for k, v in cfg["class_names"].items()}
    n_classes = cfg["n_classes"]
    clfs = cfg["classifiers"]
    head = title_prefix or f"{DATASET_LABELS.get(cfg['dataset'], cfg['dataset'])} · outliers: {cfg['outliers']}"
    for sel in cfg["selectors"]:
        sel_label = classifier_style(sel)["label"]
        save_figure(plot_benchmark_ba(per_subject, stats, sel, n_classes, clfs,
                                      title=f"{head} · classifier benchmark"),
                    fig_dir / f"benchmark_ba_{sel}")
        save_figure(plot_accuracy_vs_cost(summary, sel, title=f"{head} · accuracy vs cost"),
                    fig_dir / f"accuracy_vs_cost_{sel}")
        for subset in ("sparse", "all"):
            key_sel = "-" if subset == "all" else sel
            mats = {c: conf["matrices"][f"{key_sel}|{subset}|{c}"] for c in clfs
                    if f"{key_sel}|{subset}|{c}" in conf["matrices"]}
            if not mats:
                continue
            what = "all features" if subset == "all" else f"sparse {sel_label}-selected subset"
            save_figure(plot_confusion_matrices(mats, class_names, title=f"{head} · confusion matrices, {what}"),
                        fig_dir / (f"confusion_all" if subset == "all" else f"confusion_sparse_{sel}"))
            rows = per_subject[(per_subject.selector == key_sel) & (per_subject.subset == subset)]
            save_figure(plot_sensitivity_specificity(
                rows, class_names, clfs, title=f"{head} · per-class performance, {what}",
                subtitle="One-vs-rest per class, held-out subjects."),
                fig_dir / (f"sens_spec_all" if subset == "all" else f"sens_spec_sparse_{sel}"))
    if len(cfg["selectors"]) > 1:
        save_figure(plot_selector_vs_evaluator(summary, title=f"{head} · selection vs evaluation classifier"),
                    fig_dir / "selector_vs_evaluator")
    return fig_dir


# --------------------------------------------------------------------------- #
# Outlier tracks (experiments/compare_outliers.py, part C)
# --------------------------------------------------------------------------- #
def plot_outlier_tracks(by_k, knees, n_seeds, title=None, hv_title="Final-run hypervolume"):
    """Left: change in outer-CV BA from removing outliers (track minus 'none') per
    subset size, band = SD over seeds of the track. Right: hypervolume per seed (dots,
    column 'final_hypervolume' of `knees`, one row per track x seed) and mean (bar)."""
    tracks = list(dict.fromkeys(knees.track))
    full = by_k[by_k["count"] == n_seeds]
    base = full[full.track == "none"].set_index("k")["mean"]
    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(DOUBLE, 3.0), gridspec_kw={"width_ratios": [2.3, 1]})
    ax.axhline(0, color=INK2, lw=1.0)
    labels = []
    for track in tracks:
        if track == "none":
            continue
        st = track_style(track)
        g = full[full.track == track].set_index("k")
        common = g.index.intersection(base.index)
        if not len(common):
            continue
        d = (g.loc[common, "mean"] - base.loc[common]) * 100
        sd = g.loc[common, "std"].fillna(0) * 100
        ax.fill_between(common, d - sd, d + sd, color=st["color"], alpha=0.12, lw=0)
        ax.plot(common, d, color=st["color"], marker=st["marker"], ms=3.5, lw=1.4)
        labels.append((common[-1], d.iloc[-1], st["label"]))
    ax.set_xlabel("number of selected features")
    ax.set_ylabel("Δ balanced accuracy vs. none (pp)")
    ax.set_title("Accuracy change vs. no removal")
    for i, track in enumerate(tracks):
        st = track_style(track)
        v = knees.loc[knees.track == track, "final_hypervolume"].values
        ax2.scatter(np.full(len(v), i), v, color=st["color"], marker=st["marker"], s=16, lw=0, alpha=0.8)
        ax2.hlines(v.mean(), i - 0.28, i + 0.28, color=INK, lw=1.6)
    ax2.set_xticks(range(len(tracks)), [track_style(t).get("short", t) for t in tracks], fontsize=6.5)
    ax2.set_xlim(-0.5, len(tracks) - 0.5)
    ax2.grid(axis="x", visible=False)
    ax2.set_title(hv_title)
    fig.tight_layout()
    handles = [line_handle(track_style(t)["color"], track_style(t)["label"], track_style(t)["marker"])
               for t in tracks if t != "none"]
    handles += [band_handle(INK2, f"± SD over {n_seeds} seeds", 0.15), line_handle(INK, "mean", lw=1.6)]
    return finish(fig, title, "Flagged epochs removed from training data only; test data identical across "
                  "tracks. Sizes found by every seed.", handles, ncol=3)
