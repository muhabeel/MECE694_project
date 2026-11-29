import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import spearmanr


# ---------- reading a Pareto-front dataframe ----------

def to_front(df):
    """Standardise a Pareto-front dataframe to columns unit, k, ba, features (frozenset).
    Works for all three layouts:
      outer CV (lsso/...) : fold, k, selection_ba, holdout_ba, features
      within              : subject, k, val_ba, features
      final (loso)        : k, ba, ..., features   (one front, unit = 'all')"""
    if "fold" in df:
        unit, ba = df["fold"], df["selection_ba"]
    elif "subject" in df:
        unit, ba = df["subject"], df["val_ba"]
    else:
        unit, ba = "all", df["ba"]
    out = pd.DataFrame({"unit": unit, "k": df["k"], "ba": ba,
                        "features": df["features"].fillna("").str.split().map(frozenset)})
    return out.sort_values(["unit", "k"]).reset_index(drop=True)


# ---------- agreement measures ----------

def _jaccard(a, b):
    return len(a & b) / len(a | b) if (a | b) else np.nan


def _chance_jaccard(a, b, P):
    """Expected Jaccard of two random subsets of sizes a and b out of P features."""
    i = a * b / P
    return i / (a + b - i)


def _kappa(j, jc):
    """Agreement beyond chance: 0 = random subsets, 1 = identical."""
    return (j - jc) / (1 - jc)


def _knee(front, tol=0.01):
    """Smallest subset within `tol` of the best BA on this front."""
    return front.loc[front.ba >= front.ba.max() - tol].iloc[0].features


def _freq(front, names):
    """Fraction of this front's subsets that contain each feature."""
    return np.array([np.mean([f in s for s in front.features]) for f in names])


def _compare(R, front, names, P, tol):
    """Agreement of each fold / subject of `front` with the reference front R."""
    ref_freq, ref_knee = _freq(R, names), _knee(R, tol)
    rows = []
    for unit, u in front.groupby("unit"):
        js, cs = [], []
        for r in R.itertuples():
            o = u.loc[(u.k - r.k).abs().idxmin()]
            js.append(_jaccard(r.features, o.features))
            cs.append(_chance_jaccard(r.k, o.k, P))
        knee = _knee(u, tol)
        jk, ck = _jaccard(ref_knee, knee), _chance_jaccard(len(ref_knee), len(knee), P)
        uf = _freq(u, names)
        rho = spearmanr(ref_freq, uf)[0] if uf.std() > 0 and ref_freq.std() > 0 else np.nan
        rows.append({"unit": unit, "freq_spearman": rho,
                     "kappa_k": _kappa(np.mean(js), np.mean(cs)),
                     "kappa_knee": _kappa(jk, ck),
                     "knee_k_ref": len(ref_knee), "knee_k": len(knee)})
    return rows


def _split(df, by):
    """{setting tuple: dataframe}, one entry per combination of the `by` columns."""
    if not by:
        return {(): df}
    return {(k if isinstance(k, tuple) else (k,)): g
            for k, g in df.groupby(by, dropna=False)}


def front_agreement(fronts, ref="loso", by=None, per="unit", feature_names=None, tol=0.01):
    """Compare every front in `fronts` with the `ref` front of the same setting.

    fronts        : {method name: Pareto-front dataframe}, must include `ref`
    by            : column(s) that identify a run, e.g. "pc" or ["pc", "pm"]. Each
                    run is compared only with the ref run of the same setting.
                    Needed whenever a dataframe holds several runs stacked together.
    per           : "unit"    one row per run and fold / subject
                    "setting" one row per run, averaged over its folds / subjects
                              (what the older grid-based code plotted)
    feature_names : all candidate features (sets P for the chance correction).
                    Default: every feature that appears on any front."""
    by = [by] if isinstance(by, str) else list(by or [])
    all_feats = set()
    for d in fronts.values():
        for s in d["features"].fillna("").str.split():
            all_feats.update(s)
    names = sorted(feature_names or all_feats)
    P = len(names)

    ref_runs = {key: to_front(d) for key, d in _split(fronts[ref], by).items()}
    rows = []
    for m, d in fronts.items():
        if m == ref:
            continue
        for key, run in _split(d, by).items():
            if key not in ref_runs:
                continue
            setting = dict(zip(by, key))
            for row in _compare(ref_runs[key], to_front(run), names, P, tol):
                rows.append({"method": m, **setting, **row})
    agr = pd.DataFrame(rows)
    if per == "setting" and len(agr):
        agr = (agr.drop(columns="unit")
                  .groupby(["method", *by], sort=False, dropna=False).mean().reset_index())
    return agr


# ---------- plotting, one figure per measure ----------

AGREEMENT_TITLES = {
    "freq_spearman": ("Selection-frequency rank correlation", "Spearman ρ"),
    "kappa_k": ("Subset overlap beyond chance (closest size, all front sizes)",
                "κ (0 = chance, 1 = identical)"),
    "kappa_knee": ("Knee-subset overlap beyond chance", "κ (0 = chance, 1 = identical)"),
}


def plot_agreement_measure(agr, col, ref="loso", hue=None, out_dir=None, name=None, seed=0):
    """Horizontal boxplot of one agreement measure. Each dot is one row of `agr`
    (a fold / subject, or a setting). hue: column to colour the dots by, e.g. "pc"."""
    title, xlabel = AGREEMENT_TITLES.get(col, (col, col))
    methods = list(dict.fromkeys(agr.method))[::-1]
    rng = np.random.default_rng(seed)

    fig, ax = plt.subplots(figsize=(6.5, 0.65 * len(methods) + 1.5), layout="constrained")
    ax.boxplot([agr.loc[agr.method == m, col].dropna() for m in methods],
               orientation="horizontal", widths=0.55, showfliers=False, patch_artist=True,
               boxprops=dict(facecolor="#e8eef7", edgecolor="#555"),
               medianprops=dict(color="black"))
    palette = plt.rcParams["axes.prop_cycle"].by_key()["color"]
    levels = sorted(agr[hue].dropna().unique()) if hue else []
    for i, m in enumerate(methods, 1):
        d = agr[(agr.method == m) & agr[col].notna()]
        colors = ([palette[levels.index(h) % len(palette)] for h in d[hue]] if hue
                  else "#2b5c8a")
        ax.scatter(d[col], i + rng.uniform(-0.15, 0.15, len(d)), s=18, c=colors,
                   alpha=0.8, zorder=3, linewidths=0)
    for j, h in enumerate(levels):
        ax.scatter([], [], s=20, color=palette[j % len(palette)], label=f"{hue} {h}")
    if levels:
        ax.legend(loc="center left", bbox_to_anchor=(1.01, 0.5), fontsize=8, frameon=False)
    ax.axvline(0, ls="--", lw=0.9, color="grey")

    ax.set_yticks(range(1, len(methods) + 1), [f"{m} vs {ref}" for m in methods])
    ax.set_xlabel(xlabel)
    ax.set_title(title, fontsize=10, loc="left")
    ax.grid(axis="x", alpha=0.3)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)

    if out_dir is not None:
        os.makedirs(out_dir, exist_ok=True)
        base = os.path.join(out_dir, name or f"front_agreement_vs_{ref}_{col}")
        fig.savefig(f"{base}.png", dpi=300, bbox_inches="tight")
        fig.savefig(f"{base}.pdf", bbox_inches="tight")
    return fig


def plot_agreement(agr, cols=("freq_spearman", "kappa_k", "kappa_knee"), ref="loso",
                   hue=None, out_dir=None):
    """One separate figure per agreement measure. Returns {col: fig}."""
    return {c: plot_agreement_measure(agr, c, ref=ref, hue=hue, out_dir=out_dir) for c in cols}


# ---------- selection frequency as head maps (EEG) and bars (ECG) ----------

import re
from matplotlib.patches import Circle, Polygon, Ellipse

BANDS = ("delta", "theta", "alpha", "beta", "gamma")

def selection_frequencies(fronts, by=None, feature_names=None):
    """Features x methods table: fraction of front subsets containing each feature,
    averaged over folds / subjects and, if `by` is given, over runs."""
    by = [by] if isinstance(by, str) else list(by or [])
    all_feats = set()
    for d in fronts.values():
        for s in d["features"].fillna("").str.split():
            all_feats.update(s)
    names = sorted(feature_names or all_feats)
    out = {}
    for m, d in fronts.items():
        per_run = []
        for _, run in _split(d, by).items():
            F = to_front(run)
            per_run.append(np.mean([_freq(u, names) for _, u in F.groupby("unit")], axis=0))
        out[m] = np.mean(per_run, axis=0)
    return pd.DataFrame(out, index=names)


# Virtual "sensor" position of each region on a unit-circle head (nose at the top).
# Temporal sits on both sides because the feature covers both hemispheres.
REGION_POS = {"frontal": [(0.0, 0.58)], "central": [(0.0, 0.08)],
              "temporal": [(-0.72, -0.05), (0.72, -0.05)],
              "parietal": [(0.0, -0.40)], "occipital": [(0.0, -0.74)]}


def _head_outline(ax):
    ax.add_patch(Circle((0, 0), 1, fill=False, edgecolor="#333", linewidth=1.2, zorder=5))
    ax.add_patch(Polygon([(-0.12, 0.99), (0, 1.15), (0.12, 0.99)], closed=False,
                         fill=False, edgecolor="#333", linewidth=1.2, zorder=5))
    for sx in (-1, 1):
        ax.add_patch(Ellipse((sx * 1.04, 0), 0.1, 0.32, fill=False, edgecolor="#333",
                             linewidth=1.2, zorder=5))
    ax.set_xlim(-1.2, 1.2)
    ax.set_ylim(-1.1, 1.22)
    ax.set_aspect("equal")
    ax.axis("off")


def _draw_head(ax, values, cmap, norm, annotate=False, power=3, res=200):
    """Smooth head map by inverse-distance weighting of the region values: colours blend
    between regions, each region's own position shows exactly its value, and the map
    never goes outside the range of the region values. Regions with no value are skipped.
    Higher `power` keeps each region's colour more local; lower gives smoother blending."""
    pts = [(p, values[r]) for r, ps in REGION_POS.items() for p in ps
           if r in values and not np.isnan(values[r])]
    if pts:
        xy = np.array([p for p, _ in pts])
        v = np.array([val for _, val in pts])
        g = np.linspace(-1, 1, res)
        X, Y = np.meshgrid(g, g)
        d2 = (X[..., None] - xy[:, 0]) ** 2 + (Y[..., None] - xy[:, 1]) ** 2
        w = 1.0 / np.maximum(d2, 1e-12) ** (power / 2)
        Z = (w * v).sum(-1) / w.sum(-1)
        Z[X ** 2 + Y ** 2 > 1] = np.nan
        head = Circle((0, 0), 1, transform=ax.transData)
        im = ax.imshow(Z, extent=(-1, 1, -1, 1), origin="lower", cmap=cmap, norm=norm,
                       interpolation="bilinear", zorder=1)
        im.set_clip_path(head)
        cs = ax.contour(X, Y, Z, levels=np.linspace(0.1, 0.9, 9), colors="#333",
                        linewidths=0.4, alpha=0.35, zorder=2)
        cs.set_clip_path(head)
        for r, ps in REGION_POS.items():
            if r not in values or np.isnan(values[r]):
                continue
            for (x, y) in ps:
                ax.plot(x, y, "o", ms=2.5, color="black", zorder=3)
                if annotate:
                    ax.text(x, y + 0.07, f"{values[r]:.2f}", ha="center", va="bottom",
                            fontsize=6, zorder=4,
                            color="white" if abs(norm(values[r]) - 0.5) > 0.3 else "black")
    else:
        ax.add_patch(Circle((0, 0), 1, facecolor="#dddddd", zorder=1))
    _head_outline(ax)


def plot_selection_topomaps(freq, kind="abs", methods=None, cmap="RdBu_r",
                            annotate=False, out_dir=None, name=None):
    """Grid of head maps: one row per method, one column per band, for `kind`
    'abs' or 'rel'. freq: output of selection_frequencies."""
    methods = list(methods or freq.columns)
    pat = re.compile(rf"^{kind}_([a-z]+)_([a-z]+)$")
    cell = {}
    for f in freq.index:
        mt = pat.match(f)
        if mt:
            cell[(mt.group(1), mt.group(2))] = f
    bands = [b for b in BANDS if any(bb == b for (_, bb) in cell)]
    cmap = plt.get_cmap(cmap)
    norm = plt.Normalize(0, 1)

    fig, axes = plt.subplots(len(methods), len(bands),
                             figsize=(1.75 * len(bands) + 1.3, 1.85 * len(methods) + 0.6),
                             squeeze=False, layout="constrained")
    for i, m in enumerate(methods):
        for j, b in enumerate(bands):
            vals = {r: freq.at[cell[(r, b)], m] for r in REGION_POS if (r, b) in cell}
            _draw_head(axes[i, j], vals, cmap, norm, annotate)
            if i == 0:
                axes[i, j].set_title(b, fontsize=10)
        axes[i, 0].text(-1.45, 0, m, rotation=90, ha="center", va="center", fontsize=10,
                        transform=axes[i, 0].transData)
    sm = plt.cm.ScalarMappable(norm=norm, cmap=cmap)
    fig.colorbar(sm, ax=axes, shrink=0.6, label="fraction of front subsets")
    label = {"abs": "absolute", "rel": "relative"}.get(kind, kind)
    fig.suptitle(f"Feature selection frequency, {label} band power", fontsize=11)

    if out_dir is not None:
        os.makedirs(out_dir, exist_ok=True)
        base = os.path.join(out_dir, name or f"selection_frequency_topomap_{kind}")
        fig.savefig(f"{base}.png", dpi=300, bbox_inches="tight")
        fig.savefig(f"{base}.pdf", bbox_inches="tight")
    return fig


def plot_selection_ecg(freq, methods=None, prefix="ecg_", out_dir=None, name=None):
    """Grouped horizontal bars of selection frequency for the ECG features."""
    methods = list(methods or freq.columns)
    ecg = freq.loc[[f for f in freq.index if f.startswith(prefix)], methods]
    palette = plt.rcParams["axes.prop_cycle"].by_key()["color"]
    n, h = len(methods), 0.8 / len(methods)

    fig, ax = plt.subplots(figsize=(6.5, 0.5 * len(ecg) * n * 0.45 + 1.4), layout="constrained")
    y = np.arange(len(ecg))
    for j, m in enumerate(methods):
        pos = y + (n - 1) / 2 * h - j * h
        ax.barh(pos, ecg[m], height=h * 0.9, color=palette[j % len(palette)], label=m)
        for p, v in zip(pos, ecg[m]):
            ax.text(v + 0.01, p, f"{v:.2f}", va="center", fontsize=7.5)
    ax.set_yticks(y, [f.removeprefix(prefix).upper() for f in ecg.index])
    ax.set_xlim(0, 1.08)
    ax.set_xlabel("fraction of front subsets")
    ax.set_title("Feature selection frequency, ECG features", fontsize=10, loc="left")
    ax.grid(axis="x", alpha=0.3)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.legend(loc="center left", bbox_to_anchor=(1.01, 0.5), fontsize=8, frameon=False)

    if out_dir is not None:
        os.makedirs(out_dir, exist_ok=True)
        base = os.path.join(out_dir, name or "selection_frequency_ecg")
        fig.savefig(f"{base}.png", dpi=300, bbox_inches="tight")
        fig.savefig(f"{base}.pdf", bbox_inches="tight")
    return fig


def plot_selection_maps(fronts, by=None, feature_names=None, methods=None, out_dir=None):
    """Absolute and relative head maps plus the ECG bar plot. Returns (freq, figs)."""
    freq = selection_frequencies(fronts, by=by, feature_names=feature_names)
    figs = {"abs": plot_selection_topomaps(freq, "abs", methods, out_dir=out_dir),
            "rel": plot_selection_topomaps(freq, "rel", methods, out_dir=out_dir),
            "ecg": plot_selection_ecg(freq, methods, out_dir=out_dir)}
    return freq, figs