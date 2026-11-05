"""Stage 3: NSGA-II feature selection for mental-workload classification.

Objectives (both minimised):
  f1 = 1 - balanced accuracy, averaged over each subject's train/test splits
       (neuroergonomics: train session 1 -> test session 2 and 2 -> 1;
        smartphone_interaction: first half of each condition -> second half and back)
  f2 = number of selected features (50 region x band EEG features, plus 4 GSR/PPG
       features for smartphone_interaction)

Classifier inside the fitness: any entry of classifiers.CLASSIFIERS (--classifier),
default shrinkage LDA (fast and robust; MATLAB equivalent: fitcdiscr with Gamma
regularisation). Each classifier runs with its fixed default parameters, and its
default NSGA-II budget (pop, gen) scales with its cost; the selected subsets are
specific to that classifier (wrapper selection).

Protocol
  1. Outer 3-fold CV over subjects: NSGA-II runs on two thirds of the subjects, and
     each Pareto subset is re-scored on the subjects it never saw. This gives an
     unbiased estimate of how well "NSGA-II-selected k features" generalise.
  2. Final run on all subjects -> the Pareto front and feature subsets to use
     downstream (Stage 4). Its accuracies are optimistic; quote the outer-CV numbers.
  3. Baselines on all subjects: random subsets of the same size, all features,
     absolute-power only, relative-power only.

Datasets are registered in DATASETS in data_preparation.py: each entry loads its data
with dataloader.py, computes features and defines the per-subject train/test splits.

Outlier tracks: --outliers mahalanobis|knn removes flagged epochs from the training
sessions only (test sessions are never touched); 'none' keeps every epoch.

Usage (from the project root or from experiments/):
         python experiments/run_nsga2.py --dataset neuroergonomics [--classifier lda|mlp|svm|rbf]
                [--outliers none|mahalanobis|knn] [--pop P] [--gen G] [--seed 0] [--subjects 1 2 3]
Python:  from experiments.run_nsga2 import run; results = run("neuroergonomics", classifier="svm")
Outputs: results/nsga2/<dataset>/<outliers>/<classifier>_seed<seed>/ in the project root
         (CSV/JSON tables + figures/)
"""
import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import argparse
import json
import sys
import time
from contextlib import nullcontext
from functools import partial
import multiprocessing as mp
from pathlib import Path

# The project modules (algorithms, dataloader, ...) live in the project root, one
# level up; make them importable wherever this script is run from.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import pandas as pd

from algorithms import nsga2, pareto_front
from classifiers import CLASSIFIERS, get_spec
from data_preparation import DATASETS, DETECTORS, prepare
from evaluation import score_splits
from metrics import hypervolume_2d
from plotting import DATASET_LABELS, plot_convergence, plot_feature_selection, plot_pareto, save_figure

RESULTS_DIR = PROJECT_ROOT / "results" / "nsga2"
N_OUTER_FOLDS = 3


# --------------------------------------------------------------------------- #
# Fitness. The splits live in a module global set by init_worker, both in this
# process and (via the Pool initializer) once in every 'spawn' worker.
# --------------------------------------------------------------------------- #
_STATE = {}


def init_worker(splits, n_classes, classifier="lda", params=None):
    _STATE.update(splits=splits, n_classes=n_classes, classifier=classifier, params=params or {})


def subject_scores(mask, subjects):
    """Balanced accuracy per subject (mean over its splits) using the features in mask
    and the classifier set by init_worker."""
    return score_splits(_STATE["splits"], subjects, mask, _STATE["classifier"],
                        _STATE["params"], _STATE["n_classes"])


def _scores_task(task):
    mask, subjects = task
    return subject_scores(mask, subjects)


def fitness(mask, subjects):
    return 1.0 - subject_scores(mask, subjects).mean(), mask.sum()


def _search(subjects, n_features, pop, gen, seed, map_fn, tag, verbose):
    ref = np.array([1.0, n_features + 1.0])
    hv, t0 = [], time.time()

    def log(g, X, F):
        hv.append({"run": tag, "gen": g, "hypervolume": hypervolume_2d(F, ref) / ref.prod()})
        if verbose and g % 50 == 0:
            print(f"  [{tag}] gen {g:3d}  best BA {1 - F[:, 0].min():.3f}  "
                  f"HV {hv[-1]['hypervolume']:.4f}  ({time.time() - t0:.0f}s)", flush=True)

    X, F, history = nsga2(partial(fitness, subjects=subjects), n_features, pop_size=pop,
                          n_gen=gen, seed=seed, map_fn=map_fn, callback=log)
    return X, F, history, hv


# --------------------------------------------------------------------------- #
def run(dataset="neuroergonomics", classifier="lda", pop=None, gen=None, seed=0, workers=None,
        outliers=None, detector_kwargs=None, data=None, subjects=None, classifier_params=None,
        out_dir=None, save=True, verbose=True):
    """Run the full protocol on one dataset and return the results.

    classifier : key of classifiers.CLASSIFIERS used inside the fitness, with its
                 defaults overridden by classifier_params.
    pop, gen   : NSGA-II population and generations (default: the classifier's
                 nsga_budget).
    subjects   : subset of the dataset's subjects (default all), e.g. for smoke tests.

    workers  : number of processes (default: all cores); 1 runs in this process.
    outliers : None, 'mahalanobis' or 'knn' (see data_preparation.DETECTORS);
               detector_kwargs override the detector's defaults.
    data     : an already prepared dataset (DATASETS[dataset](...) output), to reuse
               it across seeds; outliers/detector_kwargs are then taken as given.
    save     : write tables and figures to out_dir (default
               results/nsga2/<dataset>/<outliers or 'none'>/<classifier>_seed<seed>).

    Returns a dict with DataFrames 'final' (Pareto front, all subjects, with the
    outer-CV estimate), 'outer' (per-fold fronts), 'cv' (outer CV per k),
    'random_baseline' and 'hypervolume'; plus 'baselines' {name: (k, BA)},
    'knee_k', 'knee_features', 'history' (final run), 'feature_names',
    'outer_folds', 'outlier_report' and 'config'.
    """
    if dataset not in DATASETS:
        raise ValueError(f"unknown dataset {dataset!r}; choose from {sorted(DATASETS)}")
    spec = get_spec(classifier)
    pop = spec.nsga_budget[0] if pop is None else pop
    gen = spec.nsga_budget[1] if gen is None else gen
    clf_params = spec.defaults | (classifier_params or {})
    workers = os.cpu_count() if workers is None else workers
    config = {"dataset": dataset, "classifier": classifier, "classifier_params": clf_params,
              "pop": pop, "gen": gen, "seed": seed, "workers": workers,
              "outliers": outliers or "none", "detector_kwargs": detector_kwargs or {}}
    t0 = time.time()

    if data is None:
        data = prepare(dataset, subjects=subjects, outliers=outliers, detector_kwargs=detector_kwargs)
    feature_names = data["feature_names"]
    n_features = len(feature_names)
    subjects = sorted(data["splits"])
    outer_folds = [subjects[i::N_OUTER_FOLDS] for i in range(N_OUTER_FOLDS)]
    init_worker(data["splits"], data["n_classes"], classifier, clf_params)
    names = lambda mask: [f for f, m in zip(feature_names, mask) if m]
    if verbose:
        print(f"{dataset} / {spec.label} {clf_params}: {len(subjects)} subjects, "
              f"{n_features} features, pop {pop}, "
              f"{gen} generations, seed {seed} (data ready in {time.time() - t0:.0f}s)")
        if data["outlier_report"] is not None:
            rep = data["outlier_report"]
            print(f"outliers ({config['outliers']}): {int(rep.n_flagged.sum())} of {int(rep.n_epochs.sum())} "
                  f"epochs flagged ({100 * rep.n_flagged.sum() / rep.n_epochs.sum():.1f}%), "
                  "removed from training sessions only")

    hv_all, outer_rows = [], []
    # 'spawn' (not fork): forked workers can inherit a held lock and deadlock
    pool_cm = (nullcontext() if workers == 1 else
               mp.get_context("spawn").Pool(workers, initializer=init_worker,
                                            initargs=(data["splits"], data["n_classes"],
                                                      classifier, clf_params)))
    with pool_cm as pool:
        map_fn = map if pool is None else pool.map
        search = partial(_search, n_features=n_features, pop=pop, gen=gen, seed=seed,
                         map_fn=map_fn, verbose=verbose)
        # 1. Outer CV over subjects
        for fold, held_out in enumerate(outer_folds):
            selection = [s for s in subjects if s not in held_out]
            if verbose:
                print(f"outer fold {fold}: held-out subjects {held_out}")
            X, F, _, hv = search(selection, tag=f"fold {fold}")
            hv_all += hv
            front_X, front_F = pareto_front(X, F)
            held_scores = map_fn(_scores_task, [(mask, held_out) for mask in front_X])
            for mask, f, sc in zip(front_X, front_F, held_scores):
                outer_rows.append({"fold": fold, "k": int(f[1]), "selection_ba": 1 - f[0],
                                   "holdout_ba": sc.mean(), "features": names(mask)})
        # 2. Final run on all subjects
        if verbose:
            print(f"final run: all {len(subjects)} subjects")
        X, F, history, hv = search(subjects, tag="final (all)")
        hv_all += hv
        front_X, front_F = pareto_front(X, F)
        final_scores = list(map_fn(_scores_task, [(mask, subjects) for mask in front_X]))

        # 3. Baselines (no label-based selection involved, so all subjects are fair game):
        # 30 random subsets per front size, all features, and each feature group.
        rng = np.random.default_rng(seed)
        rand_masks = []
        for f in front_F:
            for _ in range(30):
                mask = np.zeros(n_features, bool); mask[rng.choice(n_features, int(f[1]), replace=False)] = True
                rand_masks.append(mask)
        is_abs = np.array([f.startswith("abs_") for f in feature_names])
        is_rel = np.array([f.startswith("rel_") for f in feature_names])
        groups = {"absolute": is_abs, "relative": is_rel, "physiological": ~(is_abs | is_rel)}
        fixed = {f"all {n_features}": np.ones(n_features, bool)}
        fixed |= {f"{m.sum()} {name}": m for name, m in groups.items() if m.any()}
        all_scores = list(map_fn(_scores_task, [(m, subjects) for m in rand_masks + list(fixed.values())]))
        if verbose:
            print(f"baselines done ({time.time() - t0:.0f}s)")

    outer = pd.DataFrame(outer_rows)
    cv = outer.groupby("k").agg(holdout_ba=("holdout_ba", "mean"), selection_ba=("selection_ba", "mean"),
                                n_folds=("fold", "size"))
    final_rows = []
    for mask, f, per_subject in zip(front_X, front_F, final_scores):
        final_rows.append({"k": int(f[1]), "ba": 1 - f[0], "ba_sd_subjects": per_subject.std(),
                           "outer_cv_ba": cv.holdout_ba.get(int(f[1]), np.nan), "features": names(mask)})
    final = pd.DataFrame(final_rows)

    # Knee: smallest subset within 1 percentage point of the best accuracy on the final front
    knee_k = int(final.loc[final.ba >= final.ba.max() - 0.01, "k"].min())

    rand_acc = np.array([sc.mean() for sc in all_scores[:len(rand_masks)]]).reshape(len(front_F), 30)
    rand = pd.DataFrame({"mean": rand_acc.mean(1), "std": rand_acc.std(1)}, index=final.k.values)
    baselines = {name: (int(m.sum()), sc.mean())
                 for (name, m), sc in zip(fixed.items(), all_scores[len(rand_masks):])}

    results = {
        "final": final, "outer": outer, "cv": cv, "random_baseline": rand,
        "hypervolume": pd.DataFrame(hv_all), "baselines": baselines, "knee_k": knee_k,
        "knee_features": final.loc[final.k == knee_k, "features"].iloc[0],
        "history": history, "feature_names": feature_names, "outer_folds": outer_folds,
        "outlier_report": data["outlier_report"], "config": config,
    }
    results["subjects"] = subjects
    if save:
        save_results(results, data, Path(out_dir) if out_dir else
                     RESULTS_DIR / dataset / config["outliers"] / f"{classifier}_seed{seed}")
    if verbose:
        print_summary(results)
        print(f"done in {time.time() - t0:.0f}s")
    return results


def save_results(results, data, out):
    """Write the tables, the JSON summary and the four figures to `out`."""
    (out / "figures").mkdir(parents=True, exist_ok=True)
    final, outer = results["final"], results["outer"]
    final.assign(features=final.features.map(" ".join)).to_csv(out / "pareto_front_final.csv", index=False)
    outer.assign(features=outer.features.map(" ".join)).to_csv(out / "pareto_front_outer_cv.csv", index=False)
    results["random_baseline"].rename_axis("k").to_csv(out / "random_subset_baseline.csv")
    results["hypervolume"].to_csv(out / "hypervolume.csv", index=False)
    if results["outlier_report"] is not None:
        results["outlier_report"].to_csv(out / "outlier_report.csv", index=False)
    with open(out / "nsga2_results.json", "w") as fh:
        json.dump({
            "config": results["config"] | {"outer_folds_held_out": results["outer_folds"],
                                           "subjects": results["subjects"]},
            "feature_names": results["feature_names"],
            "knee_k": results["knee_k"],
            "knee_features": results["knee_features"],
            "pareto_subsets": {str(r.k): r.features for r in final.itertuples()},
            "baselines_ba": {k: v[1] for k, v in results["baselines"].items()},
            "baselines": {k: [int(v[0]), float(v[1])] for k, v in results["baselines"].items()},
            "n_classes": data["n_classes"],
            "class_names": {str(k): v for k, v in data["class_names"].items()},
        }, fh, indent=2)

    fig_dir = out / "figures"
    cfg = results["config"]
    title = (f"{DATASET_LABELS.get(cfg['dataset'], cfg['dataset'])} · NSGA-II with "
             f"{CLASSIFIERS[cfg['classifier']].label} · outliers: {cfg['outliers']}")
    save_figure(plot_pareto(results, n_classes=data["n_classes"], title=title), fig_dir / "pareto_front")
    save_figure(plot_convergence(results["hypervolume"], title=title), fig_dir / "convergence")
    save_figure(plot_feature_selection(results["final"], results["outer"], results["feature_names"],
                                       data["regions"], data["bands"], title=title),
                fig_dir / "feature_selection")


def load_run(run_dir):
    """Re-read a saved run (save_results output) as a results-like dict, enough to
    redraw its figures or compare it with other runs."""
    run_dir = Path(run_dir)
    with open(run_dir / "nsga2_results.json") as fh:
        info = json.load(fh)
    split = lambda s: s.split() if isinstance(s, str) else []
    final = pd.read_csv(run_dir / "pareto_front_final.csv")
    outer = pd.read_csv(run_dir / "pareto_front_outer_cv.csv")
    final["features"], outer["features"] = final.features.map(split), outer.features.map(split)
    rand = pd.read_csv(run_dir / "random_subset_baseline.csv", index_col="k")
    baselines = info.get("baselines") or {
        name: (int(name.split()[0]), ba) for name, ba in info["baselines_ba"].items()}
    return {
        "final": final, "outer": outer, "random_baseline": rand,
        "hypervolume": pd.read_csv(run_dir / "hypervolume.csv"),
        "baselines": {k: tuple(v) for k, v in baselines.items()},
        "knee_k": info["knee_k"], "knee_features": info["knee_features"],
        "feature_names": info["feature_names"], "outer_folds": info["config"]["outer_folds_held_out"],
        "config": info["config"], "n_classes": info.get("n_classes"),
        "class_names": {int(k): v for k, v in info.get("class_names", {}).items()} or None,
        "path": run_dir,
    }


def print_summary(results):
    final = results["final"]
    pd.set_option("display.width", 250)
    short = lambda f: ", ".join(f) if len(f) <= 5 else f"{len(f)} features"
    print("\nFinal Pareto front (all subjects) with outer-CV estimate:")
    print(final.assign(features=final.features.map(short)).round(3).to_string(index=False))
    print("\nOuter CV per k:\n", results["cv"].round(3).to_string())
    print(f"\nknee: {results['knee_k']} features -> {results['knee_features']}")
    print("baselines:", {k: round(v[1], 3) for k, v in results["baselines"].items()})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="neuroergonomics", choices=sorted(DATASETS))
    ap.add_argument("--classifier", default="lda", choices=list(CLASSIFIERS),
                    help="classifier inside the fitness (see classifiers.py)")
    ap.add_argument("--pop", type=int, default=None, help="default: the classifier's nsga_budget")
    ap.add_argument("--gen", type=int, default=None, help="default: the classifier's nsga_budget")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--workers", type=int, default=os.cpu_count())
    ap.add_argument("--outliers", default="none", choices=["none", *sorted(DETECTORS)],
                    help="remove outlier epochs from training sessions (test sessions are kept whole)")
    ap.add_argument("--subjects", nargs="+", type=int, default=None, help="default: all of the dataset's")
    ap.add_argument("--out", type=Path, default=None,
                    help="default: results/nsga2/<dataset>/<outliers>/<classifier>_seed<seed>")
    args = ap.parse_args()
    run(args.dataset, classifier=args.classifier, pop=args.pop, gen=args.gen, seed=args.seed,
        workers=args.workers, outliers=None if args.outliers == "none" else args.outliers,
        subjects=args.subjects, out_dir=args.out)


if __name__ == "__main__":
    main()
