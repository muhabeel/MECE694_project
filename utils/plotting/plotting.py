"""Shared figure style and the per-run NSGA-II figures. Importing this module applies
the style; cross-run comparison figures live in comparison_plots.py.

Style rules used by every figure in the project
  - Colour follows the entity, never its rank: every classifier, outlier track and
    class has one fixed colour (CLASSIFIER_STYLE, TRACK_STYLE, class_colors) taken in
    fixed order from a colour-blind-checked categorical palette; classifiers also
    have a fixed marker, so identity never relies on colour alone.
  - Ordered quantities (workload easy -> difficult, magnitudes in heatmaps) use one
    hue light -> dark; signed differences use a blue <-> red diverging scale with a
    grey midpoint.
  - One y-axis per panel; recessive grid; text in ink colours, not series colours;
    a legend whenever two or more series are drawn, plus direct labels at line ends.
  - save_figure writes PNG (200 dpi, for slides) and PDF (vector, for the report).
    Widths are sized for the report: SINGLE column 3.5 in, DOUBLE 7.1 in.
"""
import textwrap
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import FuncFormatter

# --------------------------------------------------------------------------- #
# Tokens
# --------------------------------------------------------------------------- #
INK, INK2, MUTED, GRID, SURFACE = "#0b0b0b", "#52514e", "#b5b4ae", "#e4e3df", "#ffffff"
# Categorical palette in its validated fixed order (blue, orange, aqua, yellow,
# magenta, green, violet, red). Adjacent pairs are CVD-safe; in scatter-like charts
# only the first three are safe all-pairs, so a 4th+ series also gets a marker.
CATEGORICAL = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
BLUE_RAMP = {100: "#cde2fb", 150: "#b7d3f6", 200: "#9ec5f4", 250: "#86b6ef", 300: "#6da7ec",
             350: "#5598e7", 400: "#3987e5", 450: "#2a78d6", 500: "#256abf", 550: "#1c5cab",
             600: "#184f95", 650: "#104281", 700: "#0d366b"}
RED, DIVERGING_MID = "#e34948", "#f0efec"
SEQUENTIAL_CMAP = LinearSegmentedColormap.from_list("seq_blue", ["#f4f8fd", *BLUE_RAMP.values()])
DIVERGING_CMAP = LinearSegmentedColormap.from_list("div_red_blue", [RED, DIVERGING_MID, BLUE_RAMP[500]])

SINGLE, DOUBLE = 3.5, 7.1          # report column widths (inches)

CLASSIFIER_STYLE = {               # key of utils.classifiers.CLASSIFIERS -> fixed identity
    "lda": {"color": CATEGORICAL[0], "marker": "o", "label": "LDA"},
    "mlp": {"color": CATEGORICAL[1], "marker": "s", "label": "MLP"},
    "svm": {"color": CATEGORICAL[2], "marker": "^", "label": "SVM"},
    "rbf": {"color": CATEGORICAL[3], "marker": "D", "label": "RBF network"},
}
TRACK_STYLE = {                    # outlier tracks; 'none' is the neutral reference
    "none": {"color": INK2, "marker": "o", "label": "no removal", "short": "none"},
    "mahalanobis_beta": {"color": CATEGORICAL[0], "marker": "s", "label": "Mahalanobis (Beta)",
                         "short": "Mahal.\nBeta"},
    "mahalanobis_chi2": {"color": CATEGORICAL[1], "marker": "^", "label": "Mahalanobis (χ²)",
                         "short": "Mahal.\nχ²"},
    "knn_top5": {"color": CATEGORICAL[2], "marker": "D", "label": "k-NN Oₖ (top 5%)", "short": "k-NN\ntop 5%"},
    "knn_gt1": {"color": CATEGORICAL[3], "marker": "v", "label": "k-NN Oₖ > 1", "short": "k-NN\nOₖ > 1"},
    "amplitude_top5": {"color": CATEGORICAL[6], "marker": "P", "label": "peak amplitude (top 5%)",
                       "short": "amplitude\ntop 5%"},
    "mahalanobis": {"color": CATEGORICAL[0], "marker": "s", "label": "Mahalanobis"},
    "knn": {"color": CATEGORICAL[2], "marker": "D", "label": "k-NN Oₖ"},
}
DATASET_LABELS = {"neuroergonomics": "MATB-II workload", "smartphone_interaction": "Smartphone vs video"}
SUBSET_LABELS = {"all": "All features", "sparse": "Sparse subset", "min_error": "Minimum-error subset",
                 "knee": "Knee subset"}
SUBSET_NOTE = ("Sparse = fewest features within 5% of the fold's minimum error; "
               "minimum-error = the fold's most accurate subset.")
BAND_SYMBOLS = {"delta": "δ", "theta": "θ", "alpha": "α", "beta": "β", "gamma": "γ"}
PHYSIO_LABELS = {"gsr_scl": "GSR level", "gsr_scr_rate": "GSR response rate",
                 "ppg_hr": "heart rate", "ppg_rmssd": "HRV (RMSSD)",
                 "ecg_hr": "heart rate (ECG)", "ecg_rmssd": "HRV (ECG RMSSD)"}

plt.rcParams.update({
    "figure.dpi": 110, "savefig.dpi": 200, "figure.facecolor": SURFACE, "axes.facecolor": SURFACE,
    "font.size": 8, "axes.titlesize": 8.5, "axes.titleweight": "bold", "axes.titlecolor": INK,
    "axes.titlelocation": "left", "axes.labelsize": 8, "axes.labelcolor": INK2,
    "axes.edgecolor": MUTED, "axes.linewidth": 0.8,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True,
    "xtick.color": INK2, "ytick.color": INK2, "xtick.labelsize": 7.5, "ytick.labelsize": 7.5,
    "xtick.major.size": 0, "ytick.major.size": 0,
    "lines.linewidth": 1.5, "lines.markersize": 5,
    "legend.frameon": False, "legend.fontsize": 7.5, "legend.handlelength": 1.8,
    "pdf.fonttype": 42, "ps.fonttype": 42,
})


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #
def save_figure(fig, path, formats=("png", "pdf")):
    """Save `fig` as path.png and path.pdf (any suffix on path is replaced)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    for ext in formats:
        fig.savefig(path.with_suffix(f".{ext}"), bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)


def percent_axis(ax, axis="y"):
    fmt = FuncFormatter(lambda v, _: f"{v:.0f}%")
    (ax.yaxis if axis == "y" else ax.xaxis).set_major_formatter(fmt)


def chance_line(ax, n_classes, label=True, scale=100):
    """Dashed horizontal line at chance level 1/n_classes (in % by default)."""
    level = scale / n_classes
    ax.axhline(level, color=INK2, ls=(0, (4, 3)), lw=0.9, zorder=1)
    if label:
        ax.annotate(f"chance {level:.0f}%" if scale == 100 else "chance", (0.995, level),
                    xycoords=("axes fraction", "data"), xytext=(0, 2), textcoords="offset points",
                    ha="right", va="bottom", color=INK2, fontsize=7)


def direct_labels(ax, items, x_pad=5, min_gap_pt=9, fontsize=7.5):
    """Label line ends: items = [(x, y, text), ...]; each text is drawn to the right
    of its (x, y) and nudged vertically so labels never overlap. Call after the
    axis limits are final."""
    if not items:
        return
    fig = ax.figure
    pix = np.array([ax.transData.transform((x, y)) for x, y, _ in items])
    order = np.argsort(pix[:, 1])
    gap = min_gap_pt * fig.dpi / 72
    placed = pix[order, 1].copy()
    for j in range(1, len(placed)):
        placed[j] = max(placed[j], placed[j - 1] + gap)
    placed -= (placed - pix[order, 1]).mean() / 2          # re-centre the stack a little
    for j, i in enumerate(order):
        x, y, text = items[i]
        dy = (placed[j] - pix[i, 1]) * 72 / fig.dpi
        ax.annotate(text, (x, y), xytext=(x_pad, dy), textcoords="offset points", ha="left",
                    va="center", color=INK, fontsize=fontsize, annotation_clip=False)


def wrap_subtitle(fig, subtitle, fontsize=7.5):
    """Wrap `subtitle` (keeping explicit line breaks) to the figure width."""
    if not subtitle:
        return subtitle
    width = int(fig.get_size_inches()[0] * 72 / (fontsize * 0.56))
    return "\n".join(textwrap.fill(line, width) for line in subtitle.split("\n"))


def header(fig, title=None, subtitle=None):
    """Draw a left-aligned title and (wrapped) subtitle at the top of `fig`; returns
    the height they take, in inches."""
    h = fig.get_size_inches()[1]
    subtitle = wrap_subtitle(fig, subtitle)
    if title:
        fig.text(0.008, 1 - 0.05 / h, title, ha="left", va="top", fontsize=9.5,
                 fontweight="bold", color=INK)
    if subtitle:
        fig.text(0.008, 1 - (0.27 if title else 0.05) / h, subtitle, ha="left", va="top",
                 fontsize=7.5, color=INK2, linespacing=1.3)
    n_lines = subtitle.count("\n") + 1 if subtitle else 0
    return (0.24 if title else 0.04) + 0.15 * n_lines + (0.04 if n_lines else 0)


def finish(fig, title=None, subtitle=None, handles=None, ncol=None, legend_rows=None):
    """Lay out `fig` with a left-aligned title/subtitle on top and a one-row (or
    `legend_rows`) legend centred below all panels."""
    w, h = fig.get_size_inches()
    sub = wrap_subtitle(fig, subtitle)
    n_lines = sub.count("\n") + 1 if sub else 0
    top_in = (0.24 if title else 0.04) + 0.15 * n_lines + (0.04 if n_lines else 0)
    if handles:
        ncol = ncol or len(handles)
        rows = legend_rows or int(np.ceil(len(handles) / ncol))
        bottom_in = 0.06 + 0.2 * rows
    else:
        bottom_in = 0.0
    fig.tight_layout(rect=(0, bottom_in / h, 1, 1 - top_in / h), w_pad=1.2, h_pad=1.0)
    header(fig, title, subtitle)
    if handles:
        fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, 0.0), ncol=ncol,
                   columnspacing=1.6, handletextpad=0.5)
    return fig


def line_handle(color, label, marker=None, ls="-", lw=1.5, mfc=None):
    return Line2D([], [], color=color, marker=marker, ls=ls, lw=lw, ms=5,
                  mfc=mfc or color, mec=color, label=label)


def band_handle(color, label, alpha=0.2):
    return Patch(facecolor=color, alpha=alpha, edgecolor="none", label=label)


def classifier_style(name):
    return CLASSIFIER_STYLE.get(name, {"color": INK2, "marker": "o", "label": name})


def track_style(name):
    return TRACK_STYLE.get(name, {"color": INK2, "marker": "o", "label": name})


def class_colors(class_names):
    """{label: colour}: an ordinal blue ramp for ordered workload levels, the
    categorical palette for unordered classes."""
    names = [str(n).lower() for n in class_names.values()]
    if names == ["easy", "medium", "difficult"]:
        return dict(zip(class_names, [BLUE_RAMP[250], BLUE_RAMP[450], BLUE_RAMP[650]]))
    return dict(zip(class_names, CATEGORICAL))


def pretty_feature(name):
    """'abs_frontal_beta' -> 'frontal β (abs)', 'gsr_scl' -> 'GSR level'."""
    if name[:4] in ("abs_", "rel_"):
        _, region, band = name.split("_", 2)
        return f"{region} {BAND_SYMBOLS.get(band, band)} ({name[:3]})"
    return PHYSIO_LABELS.get(name, name.replace("_", " "))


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


def front_by_k(outer, value="holdout_ba"):
    """Per subset size k of the outer-CV fronts: mean, min and max of `value`
    across folds, and how many folds found that size."""
    g = outer.groupby("k")[value]
    return pd.DataFrame({"mean": g.mean(), "lo": g.min(), "hi": g.max(),
                         "n_folds": outer.groupby("k").fold.nunique()})


# --------------------------------------------------------------------------- #
# Per-run NSGA-II figures
# --------------------------------------------------------------------------- #
def plot_pareto(results, n_classes=3, title=None, color=CATEGORICAL[0], subtitle=None):
    """Accuracy vs. number of features for one run, drawing whatever the run has.

    Left panel: the outer-CV estimate on held-out subjects (cv lsso / loso, the number to
    quote; band = range across folds; hollow markers = sizes not found by every fold),
    the optimistic final-run front (cv final) and random subsets of each size (cv
    baselines, or a results dict that has 'random_baseline').
    Right panel: fixed feature sets on the same y scale.
    """
    final, outer, rand = results["final"], results["outer"], results["random_baseline"]
    baselines, knee_k = results["baselines"], results["knee_k"]
    n_folds = len(results["outer_folds"])
    n_features = len(results["feature_names"])
    cv = front_by_k(outer) if outer is not None and len(outer) else None

    fig, (ax, axb) = plt.subplots(1, 2, figsize=(DOUBLE, 3.3), sharey=True,
                                  gridspec_kw={"width_ratios": [5, 1.5]})
    handles = []
    if cv is not None:
        ax.fill_between(cv.index, cv.lo * 100, cv.hi * 100, color=color, alpha=0.15, lw=0, zorder=2)
        ax.plot(cv.index, cv["mean"] * 100, color=color, lw=1.8, zorder=3)
        full = cv.n_folds == n_folds
        ax.plot(cv.index[full], cv["mean"][full] * 100, "o", color=color, ms=5, zorder=4)
        ax.plot(cv.index[~full], cv["mean"][~full] * 100, "o", color=color, mfc=SURFACE, ms=5, zorder=4)
        handles += [line_handle(color, f"held-out subjects (outer CV, mean of {n_folds} folds)", "o"),
                    band_handle(color, "range across folds", 0.15)]
    if final is not None:
        ax.plot(final.k, final.ba * 100, ls=(0, (3, 2)), color=INK2, lw=1.1, marker="o", ms=3,
                mfc=SURFACE, zorder=2)
        handles.append(line_handle(INK2, "final run, all subjects (optimistic)", "o", ls=(0, (3, 2)),
                                   lw=1.1, mfc=SURFACE))
    if rand is not None:
        ax.fill_between(rand.index, (rand["mean"] - rand["std"]) * 100, (rand["mean"] + rand["std"]) * 100,
                        color=MUTED, alpha=0.35, lw=0, zorder=1)
        ax.plot(rand.index, rand["mean"] * 100, color=MUTED, lw=1.0, zorder=1)
        handles.append(band_handle(MUTED, "random subsets of each size (mean ± SD)", 0.35))

    if knee_k is not None:
        if cv is not None:              # per-fold knees chosen on the selection subjects
            knee_ba = results.get("knee_holdout_ba")
            knee_ba = np.nan if knee_ba is None else knee_ba
            label = f"knee: median {knee_k} features\n{knee_ba:.1%} on held-out subjects (fold knees)"
        else:
            knee_ba = final.loc[final.k == knee_k, "ba"].iloc[0] if final is not None else np.nan
            label = f"knee: {knee_k} features\n{knee_ba:.1%} all subjects"
        ax.axvline(knee_k, color=INK2, lw=0.8, ls=":", zorder=1)
        ax.annotate(label if np.isfinite(knee_ba)
                    else f"knee: {knee_k} features", (knee_k, 0.1), xycoords=("data", "axes fraction"),
                    xytext=(4, 0), textcoords="offset points", ha="left", va="bottom", color=INK, fontsize=7.5)
    chance_line(ax, n_classes)
    ax.set_xlim(0, n_features + 1)
    ax.set_xlabel("number of selected features")
    ax.set_ylabel("balanced accuracy")
    percent_axis(ax)
    ax.set_title("Pareto front" if cv is not None or final is not None else "Random subsets")

    names = list(baselines)
    vals = [baselines[n][1] * 100 for n in names]
    axb.scatter(range(len(names)), vals, marker="D", s=26, color=INK, zorder=3)
    for i, v in enumerate(vals):
        axb.annotate(f"{v:.0f}%", (i, v), xytext=(0, 6), textcoords="offset points", ha="center",
                     fontsize=7, color=INK2)
    def tick(name):                     # 'all 50' / '25 absolute' -> 'all\n(50)' / 'absolute\n(25)'
        words = name.split()
        count = next((w for w in words if w.isdigit()), "")
        word = " ".join(w for w in words if not w.isdigit())
        word = {"absolute": "abs.", "relative": "rel.", "physiological": "physio"}.get(word, word)
        return f"{word}\n({count})" if count else word
    axb.set_xticks(range(len(names)), [tick(n) for n in names], fontsize=6.5)
    axb.set_xlim(-0.6, max(len(names), 1) - 0.4)
    axb.grid(axis="x", visible=False)
    axb.tick_params(axis="y", labelleft=False)
    axb.set_title("Fixed sets")
    chance_line(axb, n_classes, label=False)

    subtitle = subtitle or ("Outer CV: features selected on some subjects, accuracy measured on the others. "
                            "Hollow markers: size not found by every fold.")
    return finish(fig, title, subtitle, handles, ncol=2)


def plot_convergence(hv, title=None):
    """Normalised hypervolume of the NSGA-II population per generation for each run."""
    fig, ax = plt.subplots(figsize=(SINGLE + 1.2, 2.6))
    runs = list(dict.fromkeys(hv.run))
    labels = []
    for run in runs:
        g = hv[hv.run == run]
        is_final = run.startswith("final")
        ax.plot(g.gen, g.hypervolume, color=CATEGORICAL[0] if is_final else MUTED,
                lw=1.8 if is_final else 1.1, zorder=3 if is_final else 2)
        labels.append((g.gen.iloc[-1], g.hypervolume.iloc[-1], "final (all subjects)" if is_final else run))
    ax.set_xlabel("generation")
    ax.set_ylabel("hypervolume (normalised)")
    ax.margins(x=0.02)
    fig.tight_layout()
    direct_labels(ax, labels)
    handles = ([line_handle(CATEGORICAL[0], "final run, all subjects")] if any(r.startswith("final") for r in runs)
               else []) + ([line_handle(MUTED, "outer-CV folds", lw=1.1)]
                           if any(not r.startswith("final") for r in runs) else [])
    return finish(fig, title, "Higher = better front; a flat curve means the search has converged.",
                  handles)


def selection_frequency(final, outer, feature_names):
    """Share of all Pareto solutions (outer folds and / or final run) containing each feature."""
    every = [s for df in (outer, final) if df is not None for s in df.features]
    return pd.Series([np.mean([f in s for s in every]) for f in feature_names], feature_names)


def plot_feature_selection(final, outer, feature_names, regions, bands, title=None, top=12):
    """Which features NSGA-II keeps: region x band heatmaps of selection frequency
    (absolute | relative power) and the most often selected features overall."""
    freq = selection_frequency(final, outer, feature_names) * 100
    regions, bands = list(regions), list(bands)
    fig = plt.figure(figsize=(DOUBLE, 3.1))
    gs = fig.add_gridspec(1, 5, width_ratios=[1, 1, 0.055, 0.75, 1.15], wspace=0.12)
    axes = [fig.add_subplot(gs[0]), fig.add_subplot(gs[1])]
    for ax, (kind, prefix) in zip(axes, [("absolute power", "abs"), ("relative power", "rel")]):
        grid = np.array([[freq.get(f"{prefix}_{r}_{b}", np.nan) for b in bands] for r in regions])
        im = ax.imshow(grid, cmap=SEQUENTIAL_CMAP, vmin=0, vmax=100)
        ax.set_xticks(range(len(bands)), [BAND_SYMBOLS.get(b, b) for b in bands], fontsize=8.5)
        ax.set_yticks(range(len(regions)), regions if ax is axes[0] else [""] * len(regions))
        for i in range(grid.shape[0]):
            for j in range(grid.shape[1]):
                if np.isfinite(grid[i, j]):
                    ax.text(j, i, f"{grid[i, j]:.0f}", ha="center", va="center", fontsize=6.5,
                            color=SURFACE if grid[i, j] > 55 else INK)
        ax.set_title(kind)
        ax.grid(False)
        for s in ax.spines.values():
            s.set_visible(False)
    cax = fig.add_subplot(gs[2])
    cb = fig.colorbar(im, cax=cax)
    cb.outline.set_visible(False)
    cb.set_label("% of Pareto solutions", color=INK2, fontsize=7)
    cb.ax.tick_params(labelsize=6.5, length=0)

    axb = fig.add_subplot(gs[4])
    top_f = freq.sort_values(ascending=True).tail(top)
    colors = [CATEGORICAL[0] if f[:4] in ("abs_", "rel_") else CATEGORICAL[1] for f in top_f.index]
    axb.barh(range(len(top_f)), top_f.values, color=colors, height=0.68)
    axb.set_yticks(range(len(top_f)), [pretty_feature(f) for f in top_f.index], fontsize=7)
    axb.set_xlim(0, 100)
    percent_axis(axb, "x")
    axb.grid(axis="y", visible=False)
    axb.set_title(f"Top {top} features")
    handles = [band_handle(CATEGORICAL[0], "EEG band power", 1.0)]
    if any(c == CATEGORICAL[1] for c in colors):
        handles.append(band_handle(CATEGORICAL[1], "physiological", 1.0))
    n_outer = 0 if outer is None else len(outer)
    n_final = 0 if final is None else len(final)
    source = ("outer-CV folds + final run" if n_outer and n_final else
              "outer-CV folds" if n_outer else "final run")
    subtitle = (f"Share of the {n_outer + n_final} Pareto solutions ({source}) "
                "that contain each feature. δ θ α β γ = delta … gamma band.")
    w, h = fig.get_size_inches()
    top_in = header(fig, title, subtitle) + 0.24
    bottom_in = 0.32 if len(handles) > 1 else 0.05
    fig.subplots_adjust(left=0.1, right=0.985, top=1 - top_in / h, bottom=(0.35 + bottom_in) / h)
    if len(handles) > 1:
        fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, 0.0), ncol=len(handles))
    return fig


# --------------------------------------------------------------------------- #
# Projections (used by experiments/compare_outliers.py, part D)
# --------------------------------------------------------------------------- #
CLASS_COLORS = CATEGORICAL     # kept for backwards compatibility


def plot_projections(projections, y, class_names, path, title=None, ncols=None):
    """Grid of 2-D scatter plots, one panel per projection.

    projections : {panel title: (n_samples, 2) array}, all rows aligned with y.
    class_names : {label: name}, e.g. {0: "easy", 1: "medium", 2: "difficult"}.
    ncols       : panels per row (default: all in one row).
    """
    n = len(projections)
    ncols = ncols or n
    nrows = -(-n // ncols)
    colors = class_colors(class_names)
    fig, axes = plt.subplots(nrows, ncols, figsize=(2.3 * ncols, 2.3 * nrows), squeeze=False)
    for ax in axes.flat[n:]:
        ax.set_visible(False)
    for ax, (name, Z) in zip(axes.flat, projections.items()):
        for label in class_names:
            pts = Z[y == label]
            ax.scatter(pts[:, 0], pts[:, 1] if Z.shape[1] > 1 else np.zeros(len(pts)),
                       s=6, alpha=0.6, color=colors[label], lw=0)
        ax.set_title(name, fontsize=7.5)
        ax.set_xticks([]); ax.set_yticks([])
        ax.set_xlabel("component 1", fontsize=7); ax.set_ylabel("component 2", fontsize=7)
    handles = [line_handle(colors[k], v, "o", ls="") for k, v in class_names.items()]
    finish(fig, title, None, handles)
    save_figure(fig, path)
