"""Stage 3: NSGA-II feature selection for mental-workload classification.

Objectives (both minimised):
  f1 = 1 - balanced accuracy, averaged over each subject's train/test splits
       (neuroergonomics: train session 1 -> test session 2 and 2 -> 1)
  f2 = number of selected features (out of 50 region x band EEG features)

Classifier inside the fitness: shrinkage LDA (fast and robust; MATLAB equivalent:
fitcdiscr with Gamma regularisation).

Protocol
  1. Outer 3-fold CV over subjects: NSGA-II runs on two thirds of the subjects, and
     each Pareto subset is re-scored on the subjects it never saw. This gives an
     unbiased estimate of how well "NSGA-II-selected k features" generalise.
  2. Final run on all subjects -> the Pareto front and feature subsets to use
     downstream (Stage 4). Its accuracies are optimistic; quote the outer-CV numbers.
  3. Baselines on all subjects: random subsets of the same size, all features,
     absolute-power only, relative-power only.

Datasets are registered in DATASETS: each entry loads its data with dataloader.py,
computes features and defines the per-subject train/test splits.

Usage (from the project root or from experiments/):
         python experiments/run_nsga2.py --dataset neuroergonomics [--pop 100] [--gen 200] [--seed 0]
         python run_nsga2.py --dataset neuroergonomics ...
Python:  from experiments.run_nsga2 import run; results = run("neuroergonomics", pop=50, gen=50)
Outputs: results/nsga2/<dataset>/ in the project root  (CSV/JSON tables + figures/)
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
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis

from algorithms import nsga2, pareto_front
from dataloader import CONDITIONS, EPOCH_SAMPLES, SUBJECTS, load_neuroergonomics_data
from features import BANDS, REGIONS, band_power, compute_psd, workload_features
from metrics import balanced_accuracy, hypervolume_2d
from plotting import plot_convergence, plot_pareto, plot_region_band, plot_selection_matrix

RESULTS_DIR = PROJECT_ROOT / "results" / "nsga2"
N_OUTER_FOLDS = 3


# --------------------------------------------------------------------------- #
# Datasets: name -> prepare function returning
#   feature_names  list of str, absolute-power features first, then relative
#   splits         {subject: [(X_train, y_train, X_test, y_test), ...]}
#   n_classes, regions, bands
# --------------------------------------------------------------------------- #
def prepare_neuroergonomics(subjects=SUBJECTS):
    """MATB-II easy/medium/difficult, sessions 1-2. Features: log absolute and
    relative band power for 5 regions x 5 bands, z-scored per subject-session.
    Splits: train session 1 -> test session 2, and 2 -> 1."""
    rows, bps = [], []
    for subject in subjects:
        for session in (1, 2):
            data = load_neuroergonomics_data(subject, session, conditions=list(CONDITIONS),
                                             dtype=np.float64)
            for condition, ts in data["time_series"].items():
                epochs = ts.reshape(ts.shape[0], -1, EPOCH_SAMPLES).transpose(1, 0, 2)
                freqs, psd = compute_psd(epochs)
                bps.append(np.log10(band_power(psd, freqs)).astype(np.float32))
                rows.append(pd.DataFrame({
                    "subject": subject, "session": session, "condition": condition,
                    "label": CONDITIONS[condition], "epoch": np.arange(len(epochs)),
                }))
    meta = pd.concat(rows, ignore_index=True)
    meta, features = workload_features({"bp": np.concatenate(bps), "meta": meta})

    by_session = {key: (features.loc[idx].to_numpy(), meta.loc[idx, "label"].to_numpy())
                  for key, idx in meta.groupby(["subject", "session"]).groups.items()}
    splits = {s: [(*by_session[(s, 1)], *by_session[(s, 2)]),
                  (*by_session[(s, 2)], *by_session[(s, 1)])] for s in subjects}
    return {"feature_names": list(features.columns), "splits": splits,
            "n_classes": len(CONDITIONS), "regions": REGIONS, "bands": BANDS}


DATASETS = {
    "neuroergonomics": prepare_neuroergonomics,
}


# --------------------------------------------------------------------------- #
# Fitness. The splits live in a module global set by init_worker, both in this
# process and (via the Pool initializer) once in every 'spawn' worker.
# --------------------------------------------------------------------------- #
_STATE = {}


def init_worker(splits, n_classes):
    _STATE["splits"], _STATE["n_classes"] = splits, n_classes


def subject_scores(mask, subjects):
    """Balanced accuracy per subject (mean over its splits) using the features in mask."""
    scores = []
    for s in subjects:
        accs = []
        for Xtr, ytr, Xte, yte in _STATE["splits"][s]:
            clf = LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto")
            clf.fit(Xtr[:, mask], ytr)
            accs.append(balanced_accuracy(yte, clf.predict(Xte[:, mask]), _STATE["n_classes"]))
        scores.append(np.mean(accs))
    return np.array(scores)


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
def run(dataset="neuroergonomics", pop=100, gen=200, seed=0, workers=None,
        out_dir=None, save=True, verbose=True):
    """Run the full protocol on one dataset and return the results.

    workers : number of processes (default: all cores); 1 runs in this process.
    save    : write tables and figures to out_dir (default results/nsga2/<dataset>).

    Returns a dict with DataFrames 'final' (Pareto front, all subjects, with the
    outer-CV estimate), 'outer' (per-fold fronts), 'cv' (outer CV per k),
    'random_baseline' and 'hypervolume'; plus 'baselines' {name: (k, BA)},
    'knee_k', 'knee_features', 'history' (final run), 'feature_names',
    'outer_folds' and 'config'.
    """
    if dataset not in DATASETS:
        raise ValueError(f"unknown dataset {dataset!r}; choose from {sorted(DATASETS)}")
    workers = os.cpu_count() if workers is None else workers
    config = {"dataset": dataset, "pop": pop, "gen": gen, "seed": seed, "workers": workers}
    t0 = time.time()

    data = DATASETS[dataset]()
    feature_names = data["feature_names"]
    n_features = len(feature_names)
    subjects = sorted(data["splits"])
    outer_folds = [subjects[i::N_OUTER_FOLDS] for i in range(N_OUTER_FOLDS)]
    init_worker(data["splits"], data["n_classes"])
    names = lambda mask: [f for f, m in zip(feature_names, mask) if m]
    if verbose:
        print(f"{dataset}: {len(subjects)} subjects, {n_features} features, pop {pop}, "
              f"{gen} generations, seed {seed} (data ready in {time.time() - t0:.0f}s)")

    hv_all, outer_rows = [], []
    # 'spawn' (not fork): forked workers can inherit a held lock and deadlock
    pool_cm = (nullcontext() if workers == 1 else
               mp.get_context("spawn").Pool(workers, initializer=init_worker,
                                            initargs=(data["splits"], data["n_classes"])))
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
            for mask, f in zip(*pareto_front(X, F)):
                outer_rows.append({"fold": fold, "k": int(f[1]), "selection_ba": 1 - f[0],
                                   "holdout_ba": subject_scores(mask, held_out).mean(),
                                   "features": names(mask)})
        # 2. Final run on all subjects
        if verbose:
            print(f"final run: all {len(subjects)} subjects")
        X, F, history, hv = search(subjects, tag="final (all)")
        hv_all += hv

    outer = pd.DataFrame(outer_rows)
    cv = outer.groupby("k").agg(holdout_ba=("holdout_ba", "mean"), selection_ba=("selection_ba", "mean"),
                                n_folds=("fold", "size"))
    final_rows = []
    for mask, f in zip(*pareto_front(X, F)):
        per_subject = subject_scores(mask, subjects)
        final_rows.append({"k": int(f[1]), "ba": 1 - f[0], "ba_sd_subjects": per_subject.std(),
                           "outer_cv_ba": cv.holdout_ba.get(int(f[1]), np.nan), "features": names(mask)})
    final = pd.DataFrame(final_rows)

    # Knee: smallest subset within 1 percentage point of the best accuracy on the final front
    knee_k = int(final.loc[final.ba >= final.ba.max() - 0.01, "k"].min())

    # 3. Baselines (no label-based selection involved, so all subjects are fair game)
    rng = np.random.default_rng(seed)
    rand = {}
    for k in final.k:
        accs = []
        for _ in range(30):
            mask = np.zeros(n_features, bool); mask[rng.choice(n_features, k, replace=False)] = True
            accs.append(subject_scores(mask, subjects).mean())
        rand[k] = {"mean": np.mean(accs), "std": np.std(accs)}
    rand = pd.DataFrame(rand).T
    is_abs = np.array([f.startswith("abs_") for f in feature_names])
    baselines = {
        f"all {n_features}": (n_features, subject_scores(np.ones(n_features, bool), subjects).mean()),
        f"{is_abs.sum()} absolute": (int(is_abs.sum()), subject_scores(is_abs, subjects).mean()),
        f"{(~is_abs).sum()} relative": (int((~is_abs).sum()), subject_scores(~is_abs, subjects).mean()),
    }

    results = {
        "final": final, "outer": outer, "cv": cv, "random_baseline": rand,
        "hypervolume": pd.DataFrame(hv_all), "baselines": baselines, "knee_k": knee_k,
        "knee_features": final.loc[final.k == knee_k, "features"].iloc[0],
        "history": history, "feature_names": feature_names, "outer_folds": outer_folds,
        "config": config,
    }
    if save:
        save_results(results, data, Path(out_dir) if out_dir else RESULTS_DIR / dataset)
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
    with open(out / "nsga2_results.json", "w") as fh:
        json.dump({
            "config": results["config"] | {"outer_folds_held_out": results["outer_folds"]},
            "feature_names": results["feature_names"],
            "knee_k": results["knee_k"],
            "knee_features": results["knee_features"],
            "pareto_subsets": {str(r.k): r.features for r in final.itertuples()},
            "baselines_ba": {k: v[1] for k, v in results["baselines"].items()},
        }, fh, indent=2)

    fig_dir = out / "figures"
    feature_names = results["feature_names"]
    plot_pareto(final, outer, results["cv"], results["random_baseline"], results["baselines"],
                results["knee_k"], len(feature_names), len(results["outer_folds"]),
                fig_dir / "pareto_front.png")
    plot_convergence(results["history"], results["hypervolume"], fig_dir / "convergence.png")
    plot_selection_matrix(final, outer, feature_names, fig_dir / "selection_matrix.png")
    plot_region_band(final, outer, feature_names, data["regions"], data["bands"],
                     fig_dir / "region_band_frequency.png")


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
    ap.add_argument("--pop", type=int, default=100)
    ap.add_argument("--gen", type=int, default=200)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--workers", type=int, default=os.cpu_count())
    args = ap.parse_args()
    run(args.dataset, pop=args.pop, gen=args.gen, seed=args.seed, workers=args.workers)


if __name__ == "__main__":
    main()
