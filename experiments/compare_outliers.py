"""Compare outlier-detection options on a dataset's features (--dataset, any entry of
data_preparation.DATASET_SPECS: neuroergonomics = MATB-II, smartphone_interaction).

Detection options (OPTIONS), all run per subject-session without labels on the
z-scored features (50 region x band EEG features, plus GSR/PPG for smartphone):
  mahalanobis_beta  d^2 above the exact in-sample Beta 95% quantile (default track)
  mahalanobis_chi2  d^2 above chi^2_{50, 0.95} (the textbook rule)
  knn_top5          local k-NN outlierness O_k, top 5% (k = 5)
  knn_gt1           O_k > 1 (the textbook rule; flags most epochs, detection only)
plus, in parts A and B, a raw-signal reference:
  amplitude_top5    top 5% of epochs by peak |amplitude| (no features involved)

Parts (results/outliers/<dataset>/<part>/):
  A_detection    flag rates overall / per condition / per subject-session; pairwise
                 agreement (both, only one, neither, Jaccard, Cohen's kappa); d^2 vs O_k.
  B_injection    synthetic artifacts (blink, muscle, flat channels) at three severities
                 injected into a known random 5% of raw epochs per subject-session; features
                 recomputed; precision / recall / F1 of every detector.
  C_nsga2        NSGA-II (experiments/run_nsga2.run) for each track in NSGA_TRACKS x seeds.
                 Flagged epochs leave the TRAINING part only (session / half); test parts are fixed.
                 Outer-CV BA per k and final-run hypervolume, mean +- SD over seeds.
  D_dimensionality  PCA / Kernel PCA / LDA fitted on the (cleaned) training part and
                 applied to the fixed test part, all features vs each seed's NSGA-II
                 knee subset. Separability: 2-D held-out BA (nearest class mean) and
                 Fisher ratio. Uses part C's knees (re-read from disk if C is not rerun).

Usage (from the project root or experiments/):
  python experiments/compare_outliers.py                       # all parts, MATB, defaults below
  python experiments/compare_outliers.py --dataset smartphone_interaction
  python experiments/compare_outliers.py --parts A B           # detection only (minutes)
  python experiments/compare_outliers.py --parts C D --seeds 5 --pop 100 --gen 100
  python experiments/compare_outliers.py --subjects 1 2 3 --seeds 1 --pop 12 --gen 3  # smoke test
"""
import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import argparse
import json
import sys
import time
from itertools import combinations
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from data_preparation import (DATASET_SPECS, EPOCH_SAMPLES, FEATURE_SFREQ, build_splits,
                              detect_outliers, log_band_power)
from dimensionality import PCA, LDA, KernelPCA, fisher_ratio
from experiments.run_nsga2 import run
from features import BANDS, REGIONS, workload_features
from metrics import balanced_accuracy
from plotting import CLASS_COLORS, INK, INK2, MUTED, plot_projections
from preprocessing import bandpass_filter, knn_outlierness, mahalanobis_distance

OUT = PROJECT_ROOT / "results" / "outliers"

OPTIONS = {                       # name -> (data_preparation.DETECTORS key, overrides)
    "mahalanobis_beta": ("mahalanobis", {"reference": "beta"}),
    "mahalanobis_chi2": ("mahalanobis", {"reference": "chi2"}),
    "knn_top5": ("knn", {"quantile": 0.95}),
    "knn_gt1": ("knn", {"quantile": None, "threshold": 1.0}),
}
NSGA_TRACKS = ["none", "mahalanobis_beta", "mahalanobis_chi2", "knn_top5"]
RATE = 0.05                       # injected fraction, and amplitude_top5 rejection rate
ARTIFACTS = ("blink", "muscle", "flat")
# blink/muscle: amplitude in multiples of each channel's SD; flat: number of channels
SEVERITIES = {"low": 2, "medium": 4, "high": 8}


# --------------------------------------------------------------------------- #
# Synthetic artifacts (applied to one preprocessed epoch, n_channels x n_times, µV)
# --------------------------------------------------------------------------- #
T = np.arange(EPOCH_SAMPLES) / FEATURE_SFREQ
FRONTAL_WEIGHTS = {"Fp1": 1.0, "Fp2": 1.0, "AF7": 0.7, "AF3": 0.7, "AFz": 0.7, "AF4": 0.7,
                   "AF8": 0.7, "F7": 0.4, "F5": 0.4, "F3": 0.4, "F1": 0.4, "Fz": 0.4,
                   "F2": 0.4, "F4": 0.4, "F6": 0.4, "F8": 0.4}
TEMPORAL = ("FT9", "FT7", "T7", "TP7", "FT10", "FT8", "T8", "TP8")


def add_blink(epoch, ch_std, severity, rng, channels, good):
    """Eye blink: ~200 ms Gaussian bump, largest at Fp1/Fp2 and decaying backwards."""
    w = np.zeros(len(channels))
    for ch, v in FRONTAL_WEIGHTS.items():
        w[channels.index(ch)] = v
    pulse = np.exp(-0.5 * ((T - rng.uniform(0.3, 1.7)) / 0.08) ** 2)
    return epoch + severity * (w * ch_std)[:, None] * pulse[None, :]


def add_muscle(epoch, ch_std, severity, rng, channels, good):
    """Muscle: 0.8 s burst of 20-40 Hz noise on the temporal channels."""
    temporal = [channels.index(c) for c in TEMPORAL]
    noise = bandpass_filter(rng.standard_normal((len(temporal), EPOCH_SAMPLES)), FEATURE_SFREQ, 20, 40)
    noise /= noise.std(axis=1, keepdims=True)
    t0 = rng.uniform(0.2, 1.0)
    envelope = np.where((T >= t0) & (T < t0 + 0.8), np.sin(np.pi * (T - t0) / 0.8) ** 2, 0.0)
    out = epoch.copy()
    out[temporal] += severity * ch_std[temporal, None] * noise * envelope
    return out


def add_flat(epoch, ch_std, severity, rng, channels, good):
    """Signal loss: `severity` random good channels attenuated to 1% for the whole epoch."""
    out = epoch.copy()
    out[rng.choice(good, int(severity), replace=False)] *= 0.01
    return out


INJECT = {"blink": add_blink, "muscle": add_muscle, "flat": add_flat}


# --------------------------------------------------------------------------- #
# Data
# --------------------------------------------------------------------------- #
def raw_pass(dataset, subjects, inject, seed=0):
    """One pass over the dataset's preprocessed EEG epochs (data_preparation epoch source).

    Returns meta, channels, extra (non-EEG) features, clean log band power and clean peak
    |amplitude| per epoch (good EEG channels) and, if `inject`, the injected truth mask
    plus band power / amplitude for every (artifact, severity), where only a random RATE
    of each subject-session's epochs (the same ones for every artifact) differ from the
    clean data. Artifacts are added to the EEG only; extra features are unchanged.
    """
    rng = np.random.default_rng(seed)
    metas, extras, bp_clean, amp_clean, truth, channels = [], [], [], [], [], None
    bp_inj = {(a, s): [] for a in ARTIFACTS for s in SEVERITIES}
    amp_inj = {key: [] for key in bp_inj}
    for item in DATASET_SPECS[dataset]["epochs"](subjects):
        epochs, channels, meta, bad_idx = item["epochs"], list(item["channels"]), item["meta"], item["bad"]
        good = [i for i in range(len(channels)) if i not in bad_idx]

        def band_power(e):
            bp = log_band_power(e)
            bp[:, bad_idx, :] = np.nan                     # skipped in the region averages
            return bp

        def peak(e):
            return np.abs(e[:, good]).max(axis=(1, 2))

        bp, amp = band_power(epochs), peak(epochs)
        metas.append(meta); extras.append(item["extra"]); bp_clean.append(bp); amp_clean.append(amp)
        if inject:
            chosen = rng.choice(len(epochs), max(1, round(RATE * len(epochs))), replace=False)
            mask = np.zeros(len(epochs), bool); mask[chosen] = True
            truth.append(mask)
            ch_std = np.full(len(channels), epochs[:, good].std())
            ch_std[good] = epochs[:, good].std(axis=(0, 2))
            for (artifact, sev_name), bps in bp_inj.items():
                bad_epochs = np.stack([INJECT[artifact](epochs[i], ch_std, SEVERITIES[sev_name], rng,
                                                        channels, good) for i in chosen])
                b, a = bp.copy(), amp.copy()
                b[chosen], a[chosen] = band_power(bad_epochs), peak(bad_epochs)
                bps.append(b); amp_inj[(artifact, sev_name)].append(a)
        subject, session = meta[["subject", "session"]].iloc[0]
        print(f"  subject {subject} session {session}: {len(epochs)} epochs"
              + (f", {int(truth[-1].sum())} injected" if inject else ""), flush=True)
    out = {"meta": pd.concat(metas, ignore_index=True), "channels": channels,
           "bp": np.concatenate(bp_clean), "amp": np.concatenate(amp_clean),
           "extra": None if extras[0] is None else pd.concat(extras, ignore_index=True)}
    if inject:
        out |= {"truth": np.concatenate(truth),
                "bp_inj": {k: np.concatenate(v) for k, v in bp_inj.items()},
                "amp_inj": {k: np.concatenate(v) for k, v in amp_inj.items()}}
    return out


def features_of(bp, raw):
    """z-scored features (EEG region x band + any extra features) from log band power."""
    return workload_features({"bp": bp, "meta": raw["meta"]}, channels=raw["channels"],
                             extra=raw["extra"])[1]


def option_flags(features, meta, option):
    """(flags, report) of one detection option; 'none' flags nothing."""
    if option == "none":
        return np.zeros(len(meta), bool), None
    method, overrides = OPTIONS[option]
    return detect_outliers(features, meta, method, overrides)


def amplitude_flags(amp, meta):
    """Top RATE of epochs by peak |amplitude| within each subject-session."""
    flags = np.zeros(len(meta), bool)
    for idx in meta.groupby(["subject", "session"]).indices.values():
        flags[idx] = amp[idx] > np.quantile(amp[idx], 1 - RATE)
    return flags


# --------------------------------------------------------------------------- #
# A. Detection statistics and agreement
# --------------------------------------------------------------------------- #
def agreement(a, b):
    both, only_a, only_b = int((a & b).sum()), int((a & ~b).sum()), int((~a & b).sum())
    neither = len(a) - both - only_a - only_b
    union = both + only_a + only_b
    pa, pb, po = a.mean(), b.mean(), (both + neither) / len(a)
    pe = pa * pb + (1 - pa) * (1 - pb)
    return {"both": both, "only_a": only_a, "only_b": only_b, "neither": neither,
            "jaccard": both / union if union else np.nan,
            "cohen_kappa": (po - pe) / (1 - pe) if pe < 1 else np.nan}


def part_a(features, meta, amp, out):
    out.mkdir(parents=True, exist_ok=True)
    flags = {o: option_flags(features, meta, o)[0] for o in OPTIONS}
    flags["amplitude_top5"] = amplitude_flags(amp, meta)

    rates = []
    for o, f in flags.items():
        row = {"option": o, "n_flagged": int(f.sum()), "pct_flagged": 100 * f.mean()}
        row |= {f"pct_{c}": 100 * f[meta.condition == c].mean() for c in meta.condition.unique()}
        rates.append(row)
    rates = pd.DataFrame(rates)
    per_session = pd.concat([meta[["subject", "session"]].assign(option=o, flagged=f)
                             for o, f in flags.items()])
    per_session = (per_session.groupby(["option", "subject", "session"]).flagged.mean() * 100
                   ).rename("pct_flagged").reset_index()
    pairs = pd.DataFrame([{"a": a, "b": b, **agreement(flags[a], flags[b])}
                          for a, b in combinations(flags, 2)])
    rates.to_csv(out / "flag_rates.csv", index=False)
    per_session.to_csv(out / "flag_rates_per_session.csv", index=False)
    pairs.to_csv(out / "agreement.csv", index=False)
    pd.DataFrame(flags).assign(**meta[["subject", "session", "condition", "epoch"]]).to_csv(
        out / "flags_per_epoch.csv", index=False)

    # Figure 1: flag rate per subject-session for each option
    fig, ax = plt.subplots(figsize=(9, 3.8))
    for i, o in enumerate(flags):
        v = per_session.loc[per_session.option == o, "pct_flagged"]
        ax.scatter(np.full(len(v), i) + np.random.default_rng(i).uniform(-0.15, 0.15, len(v)), v,
                   s=14, color=CLASS_COLORS[i % len(CLASS_COLORS)], alpha=0.7, lw=0)
        ax.hlines(v.mean(), i - 0.3, i + 0.3, color=INK, lw=1.5)
    ax.axhline(100 * RATE, color=INK2, ls="--", lw=1)
    ax.set_xticks(range(len(flags)), list(flags), rotation=15)
    ax.set_ylabel("% epochs flagged per subject-session"); ax.set_title("Flag rates (bar = mean)")
    fig.tight_layout(); fig.savefig(out / "flag_rates.png", bbox_inches="tight"); plt.close(fig)

    # Figure 2: Jaccard agreement matrix
    names = list(flags)
    J = np.eye(len(names))
    for r in pairs.itertuples():
        i, j = names.index(r.a), names.index(r.b)
        J[i, j] = J[j, i] = r.jaccard
    fig, ax = plt.subplots(figsize=(5.6, 4.8))
    im = ax.imshow(J, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(len(names)), names, rotation=35, ha="right"); ax.set_yticks(range(len(names)), names)
    for i in range(len(names)):
        for j in range(len(names)):
            ax.text(j, i, f"{J[i, j]:.2f}", ha="center", va="center",
                    color="white" if J[i, j] > 0.6 else INK, fontsize=8)
    ax.grid(False); fig.colorbar(im, ax=ax, shrink=0.8, label="Jaccard index")
    ax.set_title("Agreement between detectors")
    fig.tight_layout(); fig.savefig(out / "agreement_jaccard.png", bbox_inches="tight"); plt.close(fig)

    # Figure 3: Mahalanobis d^2 vs k-NN O_k, coloured by which detector flags the epoch
    X = features.to_numpy()
    d2, ok = np.empty(len(X)), np.empty(len(X))
    for idx in meta.groupby(["subject", "session"]).indices.values():
        d2[idx], ok[idx] = mahalanobis_distance(X[idx]), knn_outlierness(X[idx], k=5)
    m, k = flags["mahalanobis_beta"], flags["knn_top5"]
    fig, ax = plt.subplots(figsize=(6.4, 4.8))
    for sel, name, col in [(~m & ~k, "neither", MUTED), (m & ~k, "Mahalanobis only", CLASS_COLORS[0]),
                           (~m & k, "k-NN only", CLASS_COLORS[1]), (m & k, "both", INK)]:
        ax.scatter(d2[sel], ok[sel], s=7, alpha=0.6, color=col, lw=0, label=f"{name} ({sel.sum()})")
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlabel("Mahalanobis d² (within subject-session)"); ax.set_ylabel("k-NN outlierness O_k (k=5)")
    ax.set_title("mahalanobis_beta vs knn_top5"); ax.legend(markerscale=2)
    fig.tight_layout(); fig.savefig(out / "d2_vs_Ok.png", bbox_inches="tight"); plt.close(fig)

    print("\n[A] flag rates:\n" + rates.round(2).to_string(index=False))
    print("\n[A] agreement:\n" + pairs.round(3).to_string(index=False))
    return flags


# --------------------------------------------------------------------------- #
# B. Synthetic artifact injection
# --------------------------------------------------------------------------- #
def part_b(raw, out):
    out.mkdir(parents=True, exist_ok=True)
    meta, truth = raw["meta"], raw["truth"]
    rows = []
    for (artifact, sev), bp in raw["bp_inj"].items():
        feats = features_of(bp, raw)
        dets = {o: option_flags(feats, meta, o)[0] for o in OPTIONS}
        dets["amplitude_top5"] = amplitude_flags(raw["amp_inj"][(artifact, sev)], meta)
        for o, f in dets.items():
            tp = int((f & truth).sum())
            precision = tp / f.sum() if f.sum() else np.nan
            recall = tp / truth.sum()
            rows.append({"artifact": artifact, "severity": sev, "detector": o,
                         "n_flagged": int(f.sum()), "n_injected": int(truth.sum()), "tp": tp,
                         "precision": precision, "recall": recall,
                         "f1": 2 * precision * recall / (precision + recall) if tp else 0.0})
    res = pd.DataFrame(rows)
    res.to_csv(out / "injection_detection.csv", index=False)

    detectors = list(dict.fromkeys(res.detector))
    fig, axes = plt.subplots(3, len(ARTIFACTS), figsize=(4.2 * len(ARTIFACTS), 9), sharey="row")
    for j, artifact in enumerate(ARTIFACTS):
        for i, metric in enumerate(["recall", "precision", "f1"]):
            ax = axes[i, j]
            for d, col in zip(detectors, CLASS_COLORS):
                r = res[(res.artifact == artifact) & (res.detector == d)].set_index("severity").loc[list(SEVERITIES)]
                ax.plot(list(SEVERITIES), r[metric], "-o", color=col, ms=4, label=d)
            ax.set_ylim(-0.03, 1.03)
            if i == 0:
                ax.set_title(f"{artifact}")
            if j == 0:
                ax.set_ylabel(metric)
    axes[0, 0].legend(fontsize=7)
    fig.suptitle(f"Detection of injected artifacts ({100 * RATE:.0f}% of epochs per subject-session); "
                 "severity: blink/muscle = x channel SD, flat = channels", x=0.01, ha="left", fontweight="bold")
    fig.tight_layout(); fig.savefig(out / "injection_detection.png", bbox_inches="tight"); plt.close(fig)
    print("\n[B] F1 by detector, artifact and severity:\n"
          + res.pivot_table(index="detector", columns=["artifact", "severity"], values="f1").round(2).to_string())
    return res


# --------------------------------------------------------------------------- #
# C. NSGA-II per track x seed
# --------------------------------------------------------------------------- #
def part_c(dataset, features, meta, subjects, tracks, seeds, pop, gen, workers, out):
    out.mkdir(parents=True, exist_ok=True)
    spec = DATASET_SPECS[dataset]
    base = {"feature_names": list(features.columns), "n_classes": len(spec["class_names"]),
            "class_names": spec["class_names"], "regions": REGIONS, "bands": BANDS}
    fronts, outer, hv, knees, reports = [], [], [], [], []
    for track in tracks:
        flags, report = option_flags(features, meta, track)
        if report is not None:
            reports.append(report.assign(track=track))
        data = base | {"splits": build_splits(features, meta, flags, subjects, spec["split_col"]),
                       "flags": flags, "outlier_report": report}
        method, overrides = (None, None) if track == "none" else OPTIONS[track]
        for seed in seeds:
            t0 = time.time()
            r = run(dataset, pop=pop, gen=gen, seed=seed, workers=workers, outliers=method,
                    detector_kwargs=overrides, data=data, save=False, verbose=False)
            tag = {"track": track, "seed": seed}
            fronts.append(r["final"].assign(**tag, features=r["final"].features.map(" ".join)))
            outer.append(r["outer"].assign(**tag, features=r["outer"].features.map(" ".join)))
            h = r["hypervolume"]
            hv.append(h.assign(**tag))
            final_hv = h.loc[h.run == "final (all)", "hypervolume"].iloc[-1]
            knee_row = r["final"].loc[r["final"].k == r["knee_k"]].iloc[0]
            knees.append({**tag, "knee_k": r["knee_k"], "knee_ba": knee_row.ba,
                          "knee_outer_cv_ba": knee_row.outer_cv_ba, "final_hypervolume": final_hv,
                          "knee_features": " ".join(r["knee_features"])})
            print(f"  [C] {track:17s} seed {seed}: knee {r['knee_k']:2d} features, outer-CV BA "
                  f"{knee_row.outer_cv_ba:.3f}, HV {final_hv:.4f} ({time.time() - t0:.0f}s)", flush=True)

    fronts, outer, hv, knees = (pd.concat(fronts), pd.concat(outer), pd.concat(hv), pd.DataFrame(knees))
    fronts.to_csv(out / "final_fronts.csv", index=False)
    outer.to_csv(out / "outer_cv_fronts.csv", index=False)
    hv.to_csv(out / "hypervolume.csv", index=False)
    knees.to_csv(out / "knees.csv", index=False)
    if reports:
        pd.concat(reports).to_csv(out / "outlier_reports.csv", index=False)

    # Outer-CV BA per k: mean over folds within a seed, then mean +- SD over seeds
    per_seed = (outer.groupby(["track", "seed", "k"]).holdout_ba.mean().rename("outer_cv_ba").reset_index())
    by_k = per_seed.groupby(["track", "k"]).outer_cv_ba.agg(["mean", "std", "count"]).reset_index()
    by_k.to_csv(out / "outer_cv_ba_by_k.csv", index=False)
    summary = knees.groupby("track", sort=False).agg(
        knee_k_mean=("knee_k", "mean"), knee_k_sd=("knee_k", "std"),
        knee_outer_cv_ba_mean=("knee_outer_cv_ba", "mean"), knee_outer_cv_ba_sd=("knee_outer_cv_ba", "std"),
        # seeds whose knee size was also found by an outer fold (NaN otherwise, skipped above)
        knee_outer_cv_n=("knee_outer_cv_ba", "count"),
        final_hv_mean=("final_hypervolume", "mean"), final_hv_sd=("final_hypervolume", "std"))
    summary.to_csv(out / "summary.csv")

    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(13, 4.6), gridspec_kw={"width_ratios": [2.2, 1]})
    for track, col in zip(tracks, CLASS_COLORS):
        g = by_k[(by_k.track == track) & (by_k["count"] == len(seeds))]
        ax.plot(g.k, g["mean"] * 100, "-o", ms=3.5, color=col, label=track)
        ax.fill_between(g.k, (g["mean"] - g["std"].fillna(0)) * 100, (g["mean"] + g["std"].fillna(0)) * 100,
                        color=col, alpha=0.15, lw=0)
    ax.axhline(100 / base["n_classes"], color=INK2, ls="--", lw=1)
    ax.set_xlabel("number of selected features"); ax.set_ylabel("outer-CV balanced accuracy (%)")
    ax.set_title(f"Outer-CV Pareto fronts (mean ± SD over {len(seeds)} seeds; sizes found by every seed)")
    ax.legend()
    for i, (track, col) in enumerate(zip(tracks, CLASS_COLORS)):
        v = knees.loc[knees.track == track, "final_hypervolume"]
        ax2.scatter(np.full(len(v), i), v, color=col, s=22, lw=0)
        ax2.hlines(v.mean(), i - 0.3, i + 0.3, color=INK, lw=1.5)
    ax2.set_xticks(range(len(tracks)), tracks, rotation=20)
    ax2.set_ylabel("final-run hypervolume"); ax2.set_title("Hypervolume per seed (bar = mean)")
    fig.tight_layout(); fig.savefig(out / "nsga2_tracks.png", bbox_inches="tight"); plt.close(fig)
    print("\n[C] summary per track:\n" + summary.round(4).to_string())
    return knees


# --------------------------------------------------------------------------- #
# D. Dimensionality reduction before vs after NSGA-II
# --------------------------------------------------------------------------- #
def nearest_mean_ba(Ztr, ytr, Zte, yte, n_classes):
    classes = np.unique(ytr)
    means = np.stack([Ztr[ytr == c].mean(axis=0) for c in classes])
    pred = classes[((Zte[:, None, :] - means[None]) ** 2).sum(-1).argmin(axis=1)]
    return balanced_accuracy(yte, pred, n_classes)


def project(method, Xtr, ytr, Xte):
    k = min(2, Xtr.shape[1])
    model = {"PCA": PCA(k), "KPCA": KernelPCA(2), "LDA": LDA(2)}[method]
    model.fit(Xtr, ytr) if method == "LDA" else model.fit(Xtr)
    return model.transform(Xtr), model.transform(Xte)


def part_d(dataset, features, meta, subjects, knees, out, example_subject=None):
    out.mkdir(parents=True, exist_ok=True)
    spec = DATASET_SPECS[dataset]
    n_classes, split_col = len(spec["class_names"]), spec["split_col"]
    X, y = features.to_numpy(), meta.label.to_numpy()
    sessions = meta.groupby(["subject", split_col]).indices          # training / test parts
    names = list(features.columns)
    all_name = f"all {len(names)}"
    rows = []
    for track, tk in knees.groupby("track", sort=False):
        flags = option_flags(features, meta, track)[0]
        feature_sets = [(all_name, None, list(range(len(names))))]
        feature_sets += [("NSGA-II knee", int(r.seed), [names.index(f) for f in r.knee_features.split()])
                         for r in tk.itertuples()]
        for fs_name, seed, cols in feature_sets:
            for s in subjects:
                for tr, te in [(1, 2), (2, 1)]:
                    itr = sessions[(s, tr)][~flags[sessions[(s, tr)]]]       # cleaned training part
                    ite = sessions[(s, te)]                                   # fixed test part
                    for method in ("PCA", "KPCA", "LDA"):
                        Ztr, Zte = project(method, X[itr][:, cols], y[itr], X[ite][:, cols])
                        rows.append({"track": track, "feature_set": fs_name, "seed": seed,
                                     "n_features": len(cols), "subject": s, "train_session": tr,
                                     "method": method, "ba_2d": nearest_mean_ba(Ztr, y[itr], Zte, y[ite], n_classes),
                                     "fisher_ratio": fisher_ratio(Zte, y[ite])})
    res = pd.DataFrame(rows)
    res.to_csv(out / "dr_separability_all.csv", index=False)
    summary = res.groupby(["track", "method", "feature_set"], sort=False).agg(
        ba_2d_mean=("ba_2d", "mean"), ba_2d_sd=("ba_2d", "std"),
        fisher_mean=("fisher_ratio", "mean"), fisher_sd=("fisher_ratio", "std"),
        n_features_mean=("n_features", "mean")).reset_index()
    summary.to_csv(out / "dr_separability_summary.csv", index=False)

    # Summary figure: held-out 2-D BA and Fisher ratio, all features vs knee, per method and track
    tracks = list(dict.fromkeys(summary.track))
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.2))
    for ax, metric, label in [(axes[0], "ba_2d", "held-out 2-D balanced accuracy"),
                              (axes[1], "fisher", "held-out Fisher ratio")]:
        width = 0.8 / len(tracks)
        for i, (track, col) in enumerate(zip(tracks, CLASS_COLORS)):
            for j, fs in enumerate([all_name, "NSGA-II knee"]):
                g = summary[(summary.track == track) & (summary.feature_set == fs)].set_index("method").loc[["PCA", "KPCA", "LDA"]]
                x = np.arange(3) * 2 + j + i * width - 0.4
                ax.bar(x, g[f"{metric}_mean"], width, yerr=g[f"{metric}_sd"], color=col,
                       alpha=0.45 if j == 0 else 1.0, error_kw={"lw": 0.6}, label=track if j else None)
        ax.set_xticks([0.5, 2.5, 4.5], ["PCA", "KPCA", "LDA"])
        ax.set_ylabel(label); ax.grid(axis="x", visible=False)
        ax.set_title(f"{label}  (light = {all_name}, solid = knee)")
        if metric == "ba_2d":
            ax.axhline(1 / n_classes, color=INK2, ls="--", lw=1)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="upper center", ncol=len(tracks),
               bbox_to_anchor=(0.5, 1.07), fontsize=9)
    fig.tight_layout(); fig.savefig(out / "dr_separability.png", bbox_inches="tight"); plt.close(fig)

    # Example scatter grids: one subject, train S1 -> test S2, first seed's knee
    s = example_subject or subjects[0]
    for track, tk in knees.groupby("track", sort=False):
        flags = option_flags(features, meta, track)[0]
        itr = sessions[(s, 1)][~flags[sessions[(s, 1)]]]
        ite = sessions[(s, 2)]
        knee_cols = [names.index(f) for f in tk.iloc[0].knee_features.split()]
        panels = {}
        for fs_name, cols in [(all_name, list(range(len(names)))), (f"knee ({len(knee_cols)})", knee_cols)]:
            for method in ("PCA", "KPCA", "LDA"):
                panels[f"{method}, {fs_name}"] = project(method, X[itr][:, cols], y[itr], X[ite][:, cols])[1]
        plot_projections(panels, y[ite], spec["class_names"], out / f"projections_S{s:02d}_{track}.png",
                         ncols=3, title=f"Subject {s}, {track}: fitted on {split_col} 1 (cleaned), "
                                        f"{split_col} 2 projected")
    print("\n[D] separability summary:\n" + summary.round(3).to_string(index=False))
    return res


# --------------------------------------------------------------------------- #
def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--dataset", default="neuroergonomics", choices=sorted(DATASET_SPECS))
    ap.add_argument("--parts", nargs="+", default=["A", "B", "C", "D"], choices=list("ABCD"))
    ap.add_argument("--subjects", nargs="+", type=int, default=None, help="default: all of the dataset's")
    ap.add_argument("--tracks", nargs="+", default=NSGA_TRACKS, choices=["none", *OPTIONS])
    ap.add_argument("--seeds", type=int, default=5, help="NSGA-II seeds 0..N-1 per track")
    ap.add_argument("--pop", type=int, default=100)
    ap.add_argument("--gen", type=int, default=100)
    ap.add_argument("--workers", type=int, default=os.cpu_count())
    ap.add_argument("--out", type=Path, default=None, help="default: results/outliers/<dataset>")
    args = ap.parse_args()
    args.subjects = args.subjects or list(DATASET_SPECS[args.dataset]["subjects"])
    args.out = args.out or OUT / args.dataset
    parts, out, t0 = set(args.parts), args.out, time.time()
    out.mkdir(parents=True, exist_ok=True)
    with open(out / f"config_{'_'.join(sorted(parts))}.json", "w") as fh:
        json.dump({k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}, fh, indent=2)

    print(f"{args.dataset}: loading {len(args.subjects)} subjects"
          + (" and injecting artifacts" if "B" in parts else ""))
    raw = raw_pass(args.dataset, args.subjects, inject="B" in parts)
    meta, features = raw["meta"], features_of(raw["bp"], raw)
    print(f"{len(meta)} epochs, {features.shape[1]} features ({time.time() - t0:.0f}s)")

    if "A" in parts:
        part_a(features, meta, raw["amp"], out / "A_detection")
    if "B" in parts:
        part_b(raw, out / "B_injection")
    knees = None
    if "C" in parts:
        knees = part_c(args.dataset, features, meta, args.subjects, args.tracks, range(args.seeds),
                       args.pop, args.gen, args.workers, out / "C_nsga2")
    if "D" in parts:
        if knees is None:
            path = out / "C_nsga2" / "knees.csv"
            if not path.exists():
                sys.exit(f"Part D needs part C's knees ({path}); run with --parts C D first.")
            knees = pd.read_csv(path)
            knees = knees[knees.track.isin(args.tracks)]
        part_d(args.dataset, features, meta, args.subjects, knees, out / "D_dimensionality")
    print(f"\ndone in {time.time() - t0:.0f}s -> {out}")


if __name__ == "__main__":
    main()
