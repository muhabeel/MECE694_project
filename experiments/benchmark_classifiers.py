"""Stage 4: benchmark the classifiers (utils.classifiers.CLASSIFIERS) on NSGA-II feature subsets.

Reads finished NSGA-II runs (experiments/run_nsga2.py) and evaluates every classifier
on feature subsets taken from each outer-CV fold's Pareto front, so that no subject is
ever used both to choose features / hyperparameters and to report accuracy:

  for every NSGA-II run ("selector" = the classifier that was inside its fitness)
    for every outer fold f (selection subjects S_f, held-out subjects H_f):
      subsets   all        every feature (no selection; shared by all selectors)
                min_error  fold f's Pareto solution with the best selection BA
                sparse     fold f's smallest subset whose error (1 - BA) is within 5% of
                           that minimum (project plan, section 5.3, operating point b)
      tuning    every point of the classifier's grid is scored on S_f (mean
                cross-session BA, same splits as NSGA-II); the best is kept
      testing   the tuned classifier is trained and tested on every subject of H_f
                (train session 1 -> test session 2 and back); per-subject BA, accuracy,
                per-class sensitivity / specificity, confusion matrix and fit time

Outputs (results/benchmark/<dataset>/<outliers>/):
  per_subject.csv     one row per selector x subset x classifier x held-out subject
  grid_search.csv     selection BA of every grid point, per fold and subset
  summary.csv         mean, SD and 95% CI over subjects, sensitivity, specificity, fit time
  stats.csv           paired Wilcoxon signed-rank tests between classifiers over subjects,
                      per selector and subset, Holm-corrected
  confusion.json      confusion matrices summed over held-out subjects and splits
  summary_table.md / summary_table.tex   BA mean +- SD, ready for the report
  config.json, figures/

Usage (from the project root or experiments/):
  python experiments/benchmark_classifiers.py --dataset neuroergonomics
  python experiments/benchmark_classifiers.py --dataset neuroergonomics --selectors lda svm \
         --classifiers lda mlp svm rbf --outliers none --seed 0
Requires results/nsga2/<dataset>/<outliers>/<selector>_seed<seed>/ for every selector.
"""
import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import argparse
import json
import multiprocessing as mp
import sys
import time
from contextlib import nullcontext
from itertools import combinations
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
for p in (PROJECT_ROOT, PROJECT_ROOT / "experiments"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import numpy as np
import pandas as pd
from scipy.stats import t as student_t, wilcoxon

from utils.classifiers import CLASSIFIERS, param_grid
from utils.data_preparation import DATASET_SPECS, prepare
from utils.evaluation import score_splits
from run_nsga2 import RESULTS_DIR as NSGA2_DIR, load_run

OUT_DIR = PROJECT_ROOT / "results" / "benchmark"
SUBSETS = ("all", "sparse", "min_error")
SPARSE_TOLERANCE = 0.05          # relative: error <= 1.05 x minimum error

_STATE = {}


def init_worker(splits, n_classes):
    _STATE.update(splits=splits, n_classes=n_classes)


def _grid_task(task):
    """Mean cross-session BA on the selection subjects for one grid point."""
    key, classifier, params, mask, subjects = task
    ba = score_splits(_STATE["splits"], subjects, mask, classifier, params, _STATE["n_classes"])
    return key, classifier, params, float(ba.mean())


def _test_task(task):
    """Detailed held-out scores of the tuned classifier, one dict per subject."""
    key, classifier, params, mask, subjects = task
    return key, classifier, params, score_splits(_STATE["splits"], subjects, mask, classifier,
                                                 params, _STATE["n_classes"], detail=True)


# --------------------------------------------------------------------------- #
# Subsets from the outer-CV Pareto fronts
# --------------------------------------------------------------------------- #
def fold_subsets(outer_fold):
    """{'min_error': features, 'sparse': features} from one fold's Pareto front."""
    err = 1 - outer_fold.selection_ba
    best = outer_fold.loc[err == err.min()].sort_values("k").iloc[0]
    sparse = outer_fold.loc[err <= err.min() * (1 + SPARSE_TOLERANCE)].sort_values("k").iloc[0]
    return {"min_error": list(best.features), "sparse": list(sparse.features)}


def build_subsets(runs, feature_names, outer_folds):
    """[(key, mask)] with key = (selector, fold, subset). 'all' is shared by every
    selector and stored once with selector '-'."""
    index = {f: i for i, f in enumerate(feature_names)}
    to_mask = lambda feats: np.isin(np.arange(len(feature_names)), [index[f] for f in feats])
    items = [(("-", fold, "all"), np.ones(len(feature_names), bool)) for fold in range(len(outer_folds))]
    for selector, run in runs.items():
        for fold in range(len(outer_folds)):
            for subset, feats in fold_subsets(run["outer"][run["outer"].fold == fold]).items():
                items.append(((selector, fold, subset), to_mask(feats)))
    return items


# --------------------------------------------------------------------------- #
# Statistics and tables
# --------------------------------------------------------------------------- #
def holm(p):
    """Holm-Bonferroni adjusted p-values."""
    p = np.asarray(p, float)
    order = np.argsort(p)
    adj = np.empty_like(p)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, (len(p) - rank) * p[i])
        adj[i] = min(running, 1.0)
    return adj


def summarise(per_subject, class_names):
    rows = []
    for (sel, subset, clf), g in per_subject.groupby(["selector", "subset", "classifier"], sort=False):
        n = g.subject.nunique()
        sd = g.ba.std(ddof=1) if n > 1 else np.nan
        half = student_t.ppf(0.975, n - 1) * sd / np.sqrt(n) if n > 1 else np.nan
        row = {"selector": sel, "subset": subset, "classifier": clf, "n_subjects": n,
               "k_mean": g.k.mean(), "ba_mean": g.ba.mean(), "ba_sd": sd,
               "ba_ci_low": g.ba.mean() - half, "ba_ci_high": g.ba.mean() + half,
               "accuracy_mean": g.accuracy.mean(), "fit_time_ms": g.fit_time_ms.mean()}
        for c in class_names.values():
            row[f"sens_{c}"] = g[f"sens_{c}"].mean()
            row[f"spec_{c}"] = g[f"spec_{c}"].mean()
        rows.append(row)
    return pd.DataFrame(rows)


def pairwise_tests(per_subject):
    rows = []
    for (sel, subset), g in per_subject.groupby(["selector", "subset"], sort=False):
        wide = g.pivot_table(index="subject", columns="classifier", values="ba")
        pairs = list(combinations(wide.columns, 2))
        block = []
        for a, b in pairs:
            d = (wide[a] - wide[b]).dropna()
            if len(d) < 2 or np.allclose(d, 0):
                stat, p = np.nan, 1.0
            else:
                stat, p = wilcoxon(d)
            block.append({"selector": sel, "subset": subset, "a": a, "b": b, "n_subjects": len(d),
                          "mean_diff": d.mean(), "statistic": stat, "p": p})
        if block:
            adj = holm([r["p"] for r in block])
            for r, pa in zip(block, adj):
                r["p_holm"], r["significant"] = pa, bool(pa < 0.05)
        rows += block
    return pd.DataFrame(rows)


def write_tables(summary, out):
    """BA mean +- SD (%) per classifier (rows) and selector / subset (columns)."""
    def col_name(sel, subset):
        return "all features" if subset == "all" else f"{subset.replace('_', ' ')} ({sel.upper()}-selected)"
    cols = list(dict.fromkeys(zip(summary.selector, summary.subset)))
    clfs = list(dict.fromkeys(summary.classifier))
    cell = {}
    for r in summary.itertuples():
        cell[(r.classifier, (r.selector, r.subset))] = f"{100 * r.ba_mean:.1f} ± {100 * r.ba_sd:.1f}"
    k = {(r.selector, r.subset): r.k_mean for r in summary.itertuples()}
    header = ["classifier"] + [f"{col_name(*c)}, k≈{k[c]:.0f}" for c in cols]
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    for clf in clfs:
        lines.append("| " + " | ".join([CLASSIFIERS[clf].label] + [cell.get((clf, c), "") for c in cols]) + " |")
    (out / "summary_table.md").write_text(
        "Held-out balanced accuracy (%), mean ± SD over subjects (outer-CV held-out subjects).\n\n"
        + "\n".join(lines) + "\n")
    tex = [r"\begin{tabular}{l" + "c" * len(cols) + "}", r"\toprule",
           " & ".join(["Classifier"] + [col_name(*c).replace("_", r"\_") + f" ($k\\approx{k[c]:.0f}$)"
                                        for c in cols]) + r" \\", r"\midrule"]
    for clf in clfs:
        tex.append(" & ".join([CLASSIFIERS[clf].label] +
                              [cell.get((clf, c), "").replace("±", r"$\pm$") for c in cols]) + r" \\")
    tex += [r"\bottomrule", r"\end{tabular}"]
    (out / "summary_table.tex").write_text("\n".join(tex) + "\n")


# --------------------------------------------------------------------------- #
# Main protocol
# --------------------------------------------------------------------------- #
def benchmark(dataset="neuroergonomics", selectors=("lda",), classifiers=None, outliers="none",
              seed=0, workers=None, out_dir=None, nsga2_dir=None, figures=True, verbose=True):
    classifiers = list(classifiers or CLASSIFIERS)
    workers = os.cpu_count() if workers is None else workers
    t0 = time.time()

    runs = {}
    for sel in selectors:
        run_dir = Path(nsga2_dir or NSGA2_DIR) / dataset / outliers / f"{sel}_seed{seed}"
        if not (run_dir / "nsga2_results.json").exists():
            raise FileNotFoundError(f"no NSGA-II run at {run_dir}; run experiments/run_nsga2.py "
                                    f"--dataset {dataset} --classifier {sel} --outliers {outliers} "
                                    f"--seed {seed} first")
        runs[sel] = load_run(run_dir)
    ref = runs[selectors[0]]
    cfg = ref["config"]
    outer_folds = [list(f) for f in ref["outer_folds"]]
    for sel, run in runs.items():
        if [list(f) for f in run["outer_folds"]] != outer_folds or run["feature_names"] != ref["feature_names"]:
            raise ValueError(f"run {sel} uses different outer folds or features than {selectors[0]}")
    subjects = sorted(s for f in outer_folds for s in f)

    data = prepare(dataset, subjects=subjects, outliers=None if outliers == "none" else outliers,
                   detector_kwargs=cfg.get("detector_kwargs") or None)
    if data["feature_names"] != ref["feature_names"]:
        raise ValueError("prepared features differ from the NSGA-II run's features")
    class_names = data["class_names"]
    init_worker(data["splits"], data["n_classes"])

    subsets = build_subsets(runs, data["feature_names"], outer_folds)
    selection = {f: [s for s in subjects if s not in held] for f, held in enumerate(outer_folds)}
    for f, held in enumerate(outer_folds):
        assert not set(held) & set(selection[f]), "held-out subject used for selection"
    if verbose:
        print(f"{dataset} / outliers {outliers}: {len(subjects)} subjects, {len(outer_folds)} folds, "
              f"selectors {list(selectors)}, classifiers {classifiers}, {len(subsets)} subsets "
              f"(data ready in {time.time() - t0:.0f}s)", flush=True)

    grid_tasks = [(key, clf, params, mask, selection[key[1]])
                  for key, mask in subsets for clf in classifiers for params in param_grid(clf)]
    pool_cm = (nullcontext() if workers == 1 else
               mp.get_context("spawn").Pool(workers, initializer=init_worker,
                                            initargs=(data["splits"], data["n_classes"])))
    with pool_cm as pool:
        map_fn = map if pool is None else pool.imap_unordered
        grid_rows = []
        for key, clf, params, ba in map_fn(_grid_task, grid_tasks):
            grid_rows.append({"selector": key[0], "fold": key[1], "subset": key[2], "classifier": clf,
                              "params": json.dumps(params, sort_keys=True), "selection_ba": ba})
        grid = pd.DataFrame(grid_rows)
        if verbose:
            print(f"grid search: {len(grid_tasks)} fits of the selection subjects done "
                  f"({time.time() - t0:.0f}s)", flush=True)
        best = (grid.sort_values("selection_ba", ascending=False, kind="stable")
                .groupby(["selector", "fold", "subset", "classifier"], sort=False).head(1))
        best_params = {(r.selector, r.fold, r.subset, r.classifier): json.loads(r.params)
                       for r in best.itertuples()}
        masks = dict(subsets)
        test_tasks = [(key, clf, best_params[(*key, clf)], masks[key], outer_folds[key[1]])
                      for key, _ in subsets for clf in classifiers]
        rows, confusion = [], {}
        for key, clf, params, scores in map_fn(_test_task, test_tasks):
            sel, fold, subset = key
            for sc in scores:
                assert sc["subject"] not in selection[fold]
                row = {"selector": sel, "fold": fold, "subset": subset, "classifier": clf,
                       "k": int(masks[key].sum()), "params": json.dumps(params, sort_keys=True),
                       "subject": sc["subject"], "ba": sc["ba"], "accuracy": sc["accuracy"],
                       "fit_time_ms": 1000 * sc["fit_time"],
                       "features": " ".join(np.asarray(data["feature_names"])[masks[key]])}
                for c, name in class_names.items():
                    row[f"sens_{name}"] = sc["sensitivity"][c]
                    row[f"spec_{name}"] = sc["specificity"][c]
                rows.append(row)
                cm_key = f"{sel}|{subset}|{clf}"
                confusion[cm_key] = confusion.get(cm_key, 0) + sc["confusion_matrix"]

    order = {"selector": ["-", *selectors], "subset": list(SUBSETS), "classifier": classifiers}
    per_subject = pd.DataFrame(rows)
    for col, cats in order.items():
        per_subject[col] = pd.Categorical(per_subject[col], cats, ordered=True)
    per_subject = per_subject.sort_values(["selector", "subset", "classifier", "subject"]).reset_index(drop=True)
    for col in order:
        per_subject[col] = per_subject[col].astype(str)
    summary = summarise(per_subject, class_names)
    stats = pairwise_tests(per_subject)

    out = Path(out_dir) if out_dir else OUT_DIR / dataset / outliers
    out.mkdir(parents=True, exist_ok=True)
    per_subject.to_csv(out / "per_subject.csv", index=False)
    grid.sort_values(["selector", "fold", "subset", "classifier"]).to_csv(out / "grid_search.csv", index=False)
    summary.to_csv(out / "summary.csv", index=False)
    stats.to_csv(out / "stats.csv", index=False)
    with open(out / "confusion.json", "w") as fh:
        json.dump({"class_names": {str(k): v for k, v in class_names.items()},
                   "matrices": {k: np.asarray(v).tolist() for k, v in confusion.items()}}, fh, indent=1)
    with open(out / "config.json", "w") as fh:
        json.dump({"dataset": dataset, "outliers": outliers, "seed": seed, "selectors": list(selectors),
                   "classifiers": classifiers, "subsets": list(SUBSETS),
                   "sparse_tolerance": SPARSE_TOLERANCE, "outer_folds_held_out": outer_folds,
                   "n_classes": data["n_classes"], "class_names": {str(k): v for k, v in class_names.items()},
                   "grids": {c: CLASSIFIERS[c].grid for c in classifiers},
                   "nsga2_runs": {s: str(r["path"]) for s, r in runs.items()}}, fh, indent=2)
    write_tables(summary, out)
    if figures:
        from utils.plotting.comparison_plots import benchmark_figures
        benchmark_figures(out)
    if verbose:
        pd.set_option("display.width", 220)
        cols = ["selector", "subset", "classifier", "k_mean", "ba_mean", "ba_sd", "fit_time_ms"]
        print("\n" + summary[cols].round(3).to_string(index=False))
        sig = stats[stats.significant] if len(stats) else stats
        print(f"\n{len(sig)} of {len(stats)} classifier pairs differ (Wilcoxon, Holm p < 0.05)")
        print(f"saved to {out} ({time.time() - t0:.0f}s)")
    return {"per_subject": per_subject, "summary": summary, "stats": stats, "grid": grid, "out": out}


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--dataset", default="neuroergonomics", choices=sorted(DATASET_SPECS))
    ap.add_argument("--selectors", nargs="+", default=["lda"], choices=list(CLASSIFIERS),
                    help="NSGA-II runs (by fitness classifier) to take feature subsets from")
    ap.add_argument("--classifiers", nargs="+", default=list(CLASSIFIERS), choices=list(CLASSIFIERS))
    ap.add_argument("--outliers", default="none", help="outlier track of the NSGA-II runs")
    ap.add_argument("--seed", type=int, default=0, help="seed of the NSGA-II runs")
    ap.add_argument("--workers", type=int, default=os.cpu_count())
    ap.add_argument("--out", type=Path, default=None, help="default: results/benchmark/<dataset>/<outliers>")
    ap.add_argument("--nsga2-dir", type=Path, default=None, help="root of the NSGA-II runs (default: results/nsga2)")
    ap.add_argument("--no-figures", action="store_true")
    args = ap.parse_args()
    benchmark(args.dataset, args.selectors, args.classifiers, args.outliers, args.seed, args.workers,
              args.out, nsga2_dir=args.nsga2_dir, figures=not args.no_figures)


if __name__ == "__main__":
    main()
