"""Confusion matrices of the outer-fold knee subsets of saved run_nsga2 runs (cv lsso / loso).

The runs save held-out balanced accuracies, not predictions. This script rebuilds the predictions
exactly from what each run saved: config.json (target, sessions, classifier and its parameters,
subjects, outer folds) and outer_cv_knees.csv (each fold's knee features). Per outer fold, the
classifier is refitted on the selection subjects with the knee features and predicts every held-out
subject (as run_nsga2's outer{k} splits); the counts are summed over held-out subjects, folds and
seeds. Sanity check: the recomputed held-out BA (mean over folds of each fold's mean per-subject BA)
must equal the run's knee_holdout_ba.

Outputs (--out, default results/classifier_comparison/confusion/):
  confusion.csv                     target x classifier x seed x true x predicted: count
  confusion_<target>.png/.pdf/.svg  one panel per classifier, row-normalised (% of the true class)
  confusion_matrices.png/.pdf/.svg  both targets in one figure (rows: proficiency, difficulty; columns:
                                    classifiers), no title, horizontal tick labels
  (confusion_matrices.svg/.png also copied to --fig-copy, default notebooks/presentation_report_figures/)

Usage:  python experiments/knee_confusion.py [RUN_DIR ...] [--out DIR] [--fig-copy DIR]
        (default RUN_DIRs: every run folder under results/classifier_comparison)
"""
import argparse
import json
import shutil
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from utils.classifiers import fit_predict
from utils.data_preparation import prepare_cog_bci, restrict_data, select_features
from utils.data_splits import subject_splits
from utils.metrics import compute_metrics, confusion_matrix
from utils.plotting.comparison_plots import plot_confusion_matrices
from utils.plotting.plotting import INK, INK2, SEQUENTIAL_CMAP, SURFACE, classifier_style, save_figure

RUNS_DIR = PROJECT_ROOT / "results" / "classifier_comparison"
TARGET_LABELS = {"session": "proficiency", "difficulty": "difficulty"}

_DATA = {}


def load_data(cfg):
    """prepare_cog_bci as run_nsga2.run() calls it (no outliers), cached per data setting."""
    key = (cfg["task"], tuple(cfg["sessions"]), cfg.get("target") or "session", tuple(cfg["subjects"]),
           cfg["stimulus_epochs_only"], tuple(cfg["conditions"] or ()), bool(cfg.get("rel_power")))
    if key not in _DATA:
        if cfg["outliers"] != "none" or cfg.get("pvt_detrend"):
            raise SystemExit("only runs without --outliers / --pvt-detrend are supported")
        data = prepare_cog_bci(cfg["subjects"], None, None, task=cfg["task"], conditions=cfg["conditions"],
                               sessions=tuple(cfg["sessions"]), stimulus_epochs_only=cfg["stimulus_epochs_only"],
                               target=key[2])
        _DATA[key] = restrict_data(data, columns=select_features(data["feature_names"], cfg.get("rel_power")))
    return _DATA[key]


def run_confusion(run_dir):
    cfg = json.loads((run_dir / "config.json").read_text())
    knees = pd.read_csv(run_dir / "outer_cv_knees.csv")
    reported = json.loads((run_dir / "nsga2_results.json").read_text())["knee_holdout_ba"]
    data = load_data(cfg)
    X, y = data["features"].to_numpy(), data["meta"]["label"].to_numpy()
    names, n_classes = list(data["feature_names"]), data["n_classes"]
    cm = np.zeros((n_classes, n_classes), int)
    fold_bas = []
    for k, fold in enumerate(cfg["outer_folds"]):
        mask = np.isin(names, knees.loc[knees.fold == k, "features"].iloc[0].split())
        held = fold["held_out"]
        splits = subject_splits(data, [(fold["selection"], [h]) for h in held], keys=held, as_indices=True)
        subj_bas = []
        for h in held:
            (tr, te), = splits[h]
            pred = fit_predict(cfg["classifier"], cfg["classifier_params"], X[tr][:, mask], y[tr], X[te][:, mask])
            cm += confusion_matrix(y[te], pred, n_classes)
            subj_bas.append(compute_metrics(y[te], pred, n_classes)["balanced_accuracy"])
        fold_bas.append(np.mean(subj_bas))
    ba = float(np.mean(fold_bas))
    ok = abs(ba - reported) < 1e-9
    print(f"{cfg['classifier']:>3} {cfg.get('target') or 'session':>10} seed {cfg['seed']}: held-out BA "
          f"{ba:.4f} (reported {reported:.4f}) {'OK' if ok else 'MISMATCH'}", flush=True)
    return cfg, cm, data["class_names"], ok


def plot_combined(sums, class_names):
    """Rows: proficiency (session) then difficulty; columns: classifiers. Row-normalised %, no title,
    horizontal tick labels (two-word class names wrap onto two lines)."""
    targets = [t for t in ("session", "difficulty") if t in sums]
    clfs = sorted({c for t in targets for c in sums[t]})
    fig = plt.figure(figsize=(3.1 * len(clfs) + 0.9, 2.9 * len(targets)))
    gs = fig.add_gridspec(len(targets), len(clfs) + 1, width_ratios=[1] * len(clfs) + [0.06],
                          wspace=0.35, hspace=0.55, left=0.17, right=0.92, top=0.95, bottom=0.08)
    for r, target in enumerate(targets):
        names = [n.replace(" (", "\n(") for n in class_names[target].values()]
        n = len(names)
        for c, clf in enumerate(clfs):
            ax = fig.add_subplot(gs[r, c])
            cm = np.asarray(sums[target][clf], float)
            pct = 100 * cm / np.maximum(cm.sum(1, keepdims=True), 1)
            im = ax.imshow(pct, cmap=SEQUENTIAL_CMAP, vmin=0, vmax=100)
            for (i, j), v in np.ndenumerate(pct):
                ax.text(j, i, f"{v:.0f}", ha="center", va="center", fontsize=10,
                        color=SURFACE if v > 55 else INK, fontweight="bold" if i == j else "normal")
            ax.set_xticks(range(n), names, rotation=0, ha="center", fontsize=8.5)
            ax.set_yticks(range(n), names if c == 0 else [""] * n, rotation=0, fontsize=8.5)
            ax.set_title(f"{classifier_style(clf)['label']} · BA {np.mean(np.diag(pct)):.0f}%", fontsize=10)
            ax.set_xlabel("predicted", fontsize=9)
            if c == 0:
                ax.set_ylabel("true", fontsize=9)
                box = ax.get_position()
                fig.text(0.02, (box.y0 + box.y1) / 2, TARGET_LABELS[target].capitalize(), rotation=90,
                         va="center", ha="center", fontsize=11, fontweight="bold", color=INK)
            ax.grid(False)
            for sp in ax.spines.values():
                sp.set_visible(False)
        cb = fig.colorbar(im, cax=fig.add_subplot(gs[r, -1]))
        cb.outline.set_visible(False)
        cb.set_label("% of true class", fontsize=8, color=INK2)
        cb.ax.tick_params(labelsize=7.5)
    return fig


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("runs", nargs="*", type=Path)
    ap.add_argument("--out", type=Path, default=RUNS_DIR / "confusion")
    ap.add_argument("--fig-copy", type=Path, default=PROJECT_ROOT / "notebooks" / "presentation_report_figures")
    args = ap.parse_args()
    runs = args.runs or sorted(d for d in RUNS_DIR.iterdir() if (d / "outer_cv_knees.csv").exists())

    rows, sums, class_names, n_seeds, all_ok = [], {}, {}, {}, True
    for run in runs:
        cfg, cm, cnames, ok = run_confusion(run)
        all_ok &= ok
        target = cfg.get("target") or "session"
        class_names[target] = cnames
        sums.setdefault(target, {}).setdefault(cfg["classifier"], np.zeros_like(cm))
        sums[target][cfg["classifier"]] += cm
        n_seeds.setdefault((target, cfg["classifier"]), set()).add(cfg["seed"])
        rows += [{"target": target, "classifier": cfg["classifier"], "seed": cfg["seed"],
                  "true": cnames[t], "predicted": cnames[p], "count": int(cm[t, p])}
                 for t in range(len(cm)) for p in range(len(cm))]

    args.out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(args.out / "confusion.csv", index=False)
    for target, mats in sums.items():
        mats = {c: mats[c] for c in sorted(mats)}
        seeds = sorted(set.union(*(n_seeds[target, c] for c in mats)))
        label = TARGET_LABELS.get(target, target)
        fig = plot_confusion_matrices(
            mats, class_names[target], title=f"Held-out confusion matrices: {label} (NSGA-II knee subsets)",
            subtitle=f"Rows: true class (each row sums to 100%); diagonal = sensitivity. Summed over held-out "
                     f"subjects, {len(runs) and len(json.loads((runs[0] / 'config.json').read_text())['outer_folds'])}"
                     f" outer folds and seeds {', '.join(map(str, seeds))}.")
        path = args.out / f"confusion_{label}"
        save_figure(fig, path, formats=("png", "pdf", "svg"))
        if args.fig_copy:
            args.fig_copy.mkdir(parents=True, exist_ok=True)
        for clf, m in mats.items():
            print(f"\n{label}, {clf} (rows true, cols predicted; {list(class_names[target].values())}):\n{m}")
    path = args.out / "confusion_matrices"
    save_figure(plot_combined(sums, class_names), path, formats=("png", "pdf", "svg"))
    if args.fig_copy:
        for ext in ("png", "svg"):
            shutil.copy(path.with_suffix(f".{ext}"), args.fig_copy / f"confusion_matrices.{ext}")
    print(f"\n-> {args.out}" + ("" if all_ok else "\nWARNING: some recomputed BAs differ from the saved runs"))


if __name__ == "__main__":
    main()
