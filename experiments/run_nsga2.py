"""Stage 3: NSGA-II feature selection with cross-subject validation.

Objectives (both minimised):
  f1 = 1 - balanced accuracy of the inner cross-subject CV on the selection subjects
       (classifier trained on other people, tested on unseen people)
  f2 = number of selected features (50 region x band EEG features + physiological extras)

Modes (--cv); each does one job, subjects are never split across train and test:
  lsso / loso  Outer CV only (--n-folds groups of subjects, or one subject per fold). For
               each fold, NSGA-II runs on the selection subjects only, with the inner CV
               (--inner-cv loso, or lsso with --inner-folds) as fitness. Each Pareto subset
               is then re-scored on the outer test: trained on all selection subjects,
               tested on every held-out subject separately. The held-out subjects are never
               used for selection or training (no calibration session), so `outer_cv_ba` is
               the number to quote. Also scores all features on the same outer folds
               ('held-out <P>'). Knee = smallest k whose mean held-out BA is within 1 point
               of the best. No final front.
  final        Only the all-subject search, with LOSO over all subjects as fitness -> the
               Pareto front and subsets for downstream use (optimistic). It does not depend
               on the outer CV, so one 'final' run serves every outer setting.
  baselines    Random search with NSGA-II's budget (no evolution): on the same LSSO outer
               folds and inner CV as --cv lsso (same --seed, --n-folds, --inner-cv,
               --inner-folds), each fold draws pop x (gen + 1) masks (NSGA-II's evaluation
               calls) as NSGA-II draws its first population (density ~ U(0.05, 0.5)), scores
               them with the inner CV, and its Pareto front, knee and held-out scoring follow
               exactly as in lsso. Compared with the NSGA-II run of the same seed, the gap is
               what the evolutionary search adds. Also scores all features and the
               absolute / relative / physiological groups on the same outer folds.
  within       One NSGA-II per subject on that subject's own data: fitness = mean BA of
               half 1 -> half 2 and half 2 -> half 1 (first / second half in time of every
               run). Reported: each subject's best validation BA, averaged over subjects
               (within_ba). No cross-subject search, so no final front or knee.
--inner-cv only applies to lsso / loso.

Outliers (--outliers none|knn|mahalanobis|both): flagged epochs (both = union of the two
detectors) are removed from the TRAINING side only; test subjects keep every epoch.

Every option is recorded in config.json and in the run folder name, key-value pairs
joined by '_', e.g.
  results/nsga2/classifier-lda_outliers-both_dataset-cog_bci_task-matb_conditions-diff_
                sessions-1+3_cv-lsso5_inner-loso_pop-100_gen-100_pc-0.9_pm-1overP_seed-0/

Usage (from the project root or from experiments/):
  python experiments/run_nsga2.py --dataset cog_bci --task matb --conditions diff --sessions 1 3 \\
         --classifier lda --outliers both --cv lsso --n-folds 5 --inner-cv loso --pop 100 --gen 100
  python experiments/run_nsga2.py --dataset cog_bci --task pvt --cv loso        # PVT control
Python:  from experiments.run_nsga2 import run; results = run("cog_bci", conditions="diff")
Outputs: CSV/JSON tables, config.json and figures/ in the run folder.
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

# The project modules (utils/) live in the project root, one
# level up; make them importable wherever this script is run from.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import pandas as pd

from utils import dataloader as dl
from utils.algorithms import nsga2, pareto_front, repair_empty
from utils.classifiers import CLASSIFIERS, get_spec
from utils.data_preparation import (DATASETS, DETECTORS, TARGETS, prepare, prepare_cog_bci, restrict_data,
                                    select_features)
from utils.data_splits import (loso_folds, loso_splits, lsso_folds, lsso_splits, subject_splits,
                               within_splits)
from utils.evaluation import day_direction, score_index_splits
from utils.metrics import hypervolume_2d
from utils.plotting.plotting import DATASET_LABELS, plot_convergence, plot_feature_selection, plot_pareto, save_figure

RESULTS_DIR = PROJECT_ROOT / "results" / "nsga2"
COGBCI_DATASETS = {"cog_bci": "matb", "cog_bci_pvt": "pvt"}       # dataset -> default task
OUTLIER_CHOICES = ["none", *sorted(DETECTORS), "both"]
CV_CHOICES = ["lsso", "loso", "final", "within", "baselines"]   # only lsso / loso use an inner CV
INNER_CHOICES = ["lsso", "loso"]
_LEVEL_SHORT = {"MATBeasy": "easy", "MATBmed": "med", "MATBdiff": "diff"}


# --------------------------------------------------------------------------- #
# Fitness. Workers hold one copy of the features (X, y) and named sets of index
# splits, set by init_worker in this process and (via the Pool initializer) in
# every 'spawn' worker. A task names the split set it is scored on.
# --------------------------------------------------------------------------- #
_STATE = {}


def init_worker(X, y, split_sets, n_classes, classifier="lda", params=None, split_dirs=None):
    _STATE.update(X=X, y=y, sets=split_sets, n_classes=n_classes, classifier=classifier,
                  params=params or {}, dirs=split_dirs)


def set_scores(mask, set_name):
    """Balanced accuracy per key of the split set `set_name` with the features in mask
    (with --pvt-detrend each split's rows are first projected off its PVT day direction)."""
    splits = _STATE["sets"][set_name]
    dirs = _STATE["dirs"][set_name] if _STATE.get("dirs") else None
    return score_index_splits(_STATE["X"], _STATE["y"], splits, list(splits), mask,
                              _STATE["classifier"], _STATE["params"], _STATE["n_classes"],
                              directions=dirs)


def _scores_task(task):
    mask, set_name = task
    return set_scores(mask, set_name)


def fitness(mask, set_name):
    return 1.0 - set_scores(mask, set_name).mean(), mask.sum()


def _search(set_name, n_features, pop, gen, seed, map_fn, tag, verbose, pc=0.9, pm=None):
    ref = np.array([1.0, n_features + 1.0])
    hv, t0 = [], time.time()

    def log(g, X, F):
        hv.append({"run": tag, "gen": g, "hypervolume": hypervolume_2d(F, ref) / ref.prod()})
        if verbose and g % 50 == 0:
            print(f"  [{tag}] gen {g:3d}  best BA {1 - F[:, 0].min():.3f}  "
                  f"HV {hv[-1]['hypervolume']:.4f}  ({time.time() - t0:.0f}s)", flush=True)

    X, F, history = nsga2(partial(fitness, set_name=set_name), n_features, pop_size=pop,
                          n_gen=gen, pc=pc, pm=pm, seed=seed, map_fn=map_fn, callback=log)
    return X, F, history, hv


def _random_search(set_name, n_features, pop, gen, seed, map_fn, tag, verbose, pc=None, pm=None,
                   init_density=(0.05, 0.5)):
    """cv baselines: _search without the evolution. Draws pop * (gen + 1) masks (NSGA-II's number
    of evaluation calls: the first population plus pop children per generation), each as NSGA-II
    draws its first population (bits on with a density ~ U(init_density), empty masks repaired),
    and scores them with the same fitness. Hypervolume of everything drawn so far is logged after
    every pop draws (gen 0..gen), so it lines up with NSGA-II's curve. pc / pm are ignored.
    Returns (X, F, None, hv) over all draws; the caller takes their Pareto front."""
    ref = np.array([1.0, n_features + 1.0])
    rng = np.random.default_rng(seed)
    t0 = time.time()
    n = pop * (gen + 1)
    density = rng.uniform(*init_density, size=(n, 1))
    X = repair_empty(rng.random((n, n_features)) < density, rng)
    _, first, inverse = np.unique(np.packbits(X, axis=1), axis=0, return_index=True, return_inverse=True)
    F_unique = np.array(list(map_fn(partial(fitness, set_name=set_name), list(X[first]))), dtype=float)
    F = F_unique[np.ravel(inverse)]
    hv = []
    for g in range(gen + 1):
        hv.append({"run": tag, "gen": g, "hypervolume": hypervolume_2d(F[:pop * (g + 1)], ref) / ref.prod()})
        if verbose and g % 50 == 0:
            print(f"  [{tag}] {pop * (g + 1):5d} random masks  best BA {1 - F[:pop * (g + 1), 0].min():.3f}  "
                  f"HV {hv[-1]['hypervolume']:.4f}", flush=True)
    if verbose:
        print(f"  [{tag}] random search: {n} masks ({len(first)} distinct) in {time.time() - t0:.0f}s", flush=True)
    return X, F, None, hv


# --------------------------------------------------------------------------- #
# Configuration -> folder name
# --------------------------------------------------------------------------- #
def _join(values):
    return "+".join(str(v) for v in values)


def _params_tag(params):
    return "".join(f"{k}{v}" for k, v in sorted(params.items())).replace(" ", "")


def run_name(config):
    """Folder name spelling out the experiment: key-value pairs joined by '_'."""
    parts = [("classifier", config["classifier"]), ("outliers", config["outliers"]),
             ("dataset", config["dataset"])]
    if config.get("task"):
        parts.append(("task", config["task"]))
        if config["task"] == "matb":
            parts.append(("conditions", _join(config["conditions"]) if config["conditions"] else "all"))
        parts.append(("sessions", _join(config["sessions"])))
        if config.get("target", "session") != "session":       # absent / session: old names unchanged
            parts.append(("target", config["target"]))
        if config["task"] == "pvt" and not config["stimulus_epochs_only"]:
            parts.append(("epochs", "all"))
    cv = config["cv"] + (str(config["n_folds"]) if config["cv"] in ("lsso", "baselines") else "")
    parts.append(("cv", cv))
    if config.get("inner_cv"):                      # None for cv final / within
        parts.append(("inner", config["inner_cv"] + (str(config["inner_folds"])
                                                     if config["inner_cv"] == "lsso" else "")))
    if config["cv"] == "baselines":                # random search: the budget only, no pc / pm
        parts += [("pop", config["pop"]), ("gen", config["gen"]), ("seed", config["seed"])]
    else:
        pm = config.get("pm", "1/P")
        parts += [("pop", config["pop"]), ("gen", config["gen"]),
                  ("pc", config.get("pc", 0.9)), ("pm", "1overP" if pm == "1/P" else pm),
                  ("seed", config["seed"])]
    if config.get("rel_power"):                    # day-robust options (absent = off)
        parts.append(("feat", "rel"))
    if config.get("pvt_detrend"):
        parts.append(("pvt", "detrend"))
    if config.get("subjects_requested"):
        parts.append(("subjects", _join(config["subjects_requested"])))
    if config.get("classifier_params_given"):
        parts.append(("clf", _params_tag(config["classifier_params_given"])))
    if config.get("detector_kwargs"):
        parts.append(("det", _params_tag({k: _params_tag(v) if isinstance(v, dict) else v
                                          for k, v in config["detector_kwargs"].items()})))
    return "_".join(f"{k}-{v}" for k, v in parts)


def _cv_text(config):
    if config["cv"] == "final":
        return "none (final run only)", "LOSO on all subjects"
    if config["cv"] == "within":
        return "within subject", "half 1 <-> half 2 of each subject's runs"
    outer = (f"{config['n_folds']}-fold leave-several-subjects-out" if config["cv"] in ("lsso", "baselines")
             else "leave-one-subject-out")
    if config["cv"] == "baselines":
        outer += " (random search, NSGA-II budget)"
    inner = (f"{config['inner_folds']}-fold LSSO" if config["inner_cv"] == "lsso" else "LOSO")
    return outer, inner


# --------------------------------------------------------------------------- #
def run(dataset="cog_bci", classifier="lda", classifier_params=None, outliers=None,
        detector_kwargs=None, cv="lsso", n_folds=5, inner_cv="loso", inner_folds=5,
        task=None, conditions=None, sessions=None, stimulus_epochs_only=True,
        pop=None, gen=None, pc=0.9, pm=None, seed=0, workers=None, subjects=None, data=None,
        out_dir=None, save=True, figures=True, verbose=True,
        rel_power=False, pvt_detrend=False, pvt_data=None, target="session"):
    """Run one mode (see the module docstring) and return the results.

    dataset            : key of DATASETS.
    classifier         : key of utils.classifiers.CLASSIFIERS used inside the fitness, its
                         defaults overridden by classifier_params (dict).
    outliers           : None, 'knn', 'mahalanobis' or 'both' (union); detector_kwargs
                         override the detector defaults (keyed by detector for 'both').
    cv, n_folds        : 'lsso' (outer CV, n_folds groups of subjects) or 'loso' (outer CV,
                         one subject per fold); 'final' (only the all-subject search, LOSO
                         fitness); 'baselines' (random search with NSGA-II's budget pop x
                         (gen + 1) on the lsso folds, no evolution); 'within' (one search per
                         subject, half 1 <-> half 2).
    inner_cv, inner_folds : NSGA-II (or random-search) fitness CV on the selection subjects, 'loso' or 'lsso'.
    task, conditions, sessions, stimulus_epochs_only : cog_bci only (see prepare_cog_bci);
                         task defaults to 'matb' ('pvt' for cog_bci_pvt), sessions to (1, 3).
    pop, gen           : NSGA-II population / generations (default: classifier's budget).
    pc, pm             : NSGA-II crossover probability and per-bit mutation probability
                         (pm=None: 1 / number of features).
    subjects           : subset of the dataset's subjects (default all on disk).
    data               : an already prepared dataset to reuse (prepare output); outliers etc.
                         are then taken as given.
    save / out_dir     : write everything to out_dir/<run_name> (default out_dir: results/nsga2).
    figures            : also draw the three figures when saving.
    rel_power          : cog_bci; use only the relative band powers, without frontal gamma
                         (data_preparation.select_features): no absolute power, no ECG.
    target             : cog_bci, what the label is: 'session' (default; the sessions, S1 vs S3)
                         or 'difficulty' (MATB only: the MATB level of the epoch's run, easy /
                         medium / difficult among --conditions; sessions default to 1 2 3 so
                         every session contributes every level). See prepare_cog_bci.
    pvt_detrend        : cog_bci MATB, cross-subject modes; for every split, learn the PVT
                         session-1-vs-3 shift (mean over the split's training subjects of each
                         subject's PVT session-mean difference, utils.evaluation.day_direction)
                         and project it out of the MATB train and test features before
                         classifying. pvt_data: a prepared PVT dataset to
                         reuse (default: prepared here for the same subjects / sessions).

    Returns a dict with the same keys in every mode, None where a mode produces nothing:
    'final' (Pareto front, all subjects; cv final), 'outer' (per-fold fronts),
    'outer_by_subject', 'cv' (outer CV per k; cv lsso / loso / baselines), 'random_baseline'
    (always None; kept for older callers), 'hypervolume'; plus 'baselines' {name: (k, BA)}, 'knee_k', 'knee_features'
    (None in lsso / loso: each fold has its own subsets), 'history', 'feature_names',
    'outer_folds', 'outlier_report', 'config' and 'out_dir'. With cv='within': 'within'
    (per-subject fronts), 'within_cv' (per k), 'within_best' (best BA per subject) and
    'within_ba' (its mean).
    """
    if dataset not in DATASETS:
        raise ValueError(f"unknown dataset {dataset!r}; choose from {sorted(DATASETS)}")
    if cv not in CV_CHOICES or inner_cv not in INNER_CHOICES:
        raise ValueError(f"cv must be one of {CV_CHOICES} and inner_cv one of {INNER_CHOICES}")
    if cv in ("final", "within"):
        inner_cv = inner_folds = None          # not used
    if outliers == "none":
        outliers = None
    is_cogbci = dataset in COGBCI_DATASETS
    if not is_cogbci and (task or conditions or sessions or not stimulus_epochs_only):
        raise ValueError(f"task / conditions / sessions / all-epochs only apply to "
                         f"{sorted(COGBCI_DATASETS)}, not {dataset!r}")
    if target not in TARGETS:
        raise ValueError(f"target must be one of {TARGETS}, got {target!r}")
    if target != "session" and not is_cogbci:
        raise ValueError("--target difficulty only applies to cog_bci")
    if is_cogbci:
        task = task or COGBCI_DATASETS[dataset]
        if target == "difficulty" and task != "matb":
            raise ValueError("--target difficulty needs task matb (the PVT has no difficulty levels)")
        if target == "difficulty" and pvt_detrend:
            raise ValueError("--pvt-detrend removes the session shift; it only applies to --target session")
        sessions = tuple(sorted(sessions or ((1, 2, 3) if target == "difficulty" else (1, 3))))
        if task == "pvt" and conditions:
            raise ValueError("--conditions only applies to task matb")
        conditions = (None if conditions is None else
                      [_LEVEL_SHORT[c] for c in dl._cog_bci_conditions(conditions)])
    spec = get_spec(classifier)
    pop = spec.nsga_budget[0] if pop is None else pop
    gen = spec.nsga_budget[1] if gen is None else gen
    clf_params = spec.defaults | (classifier_params or {})
    workers = os.cpu_count() if workers is None else workers
    t0 = time.time()

    if data is None:
        if is_cogbci:
            data = prepare_cog_bci(subjects, outliers, detector_kwargs, task=task, conditions=conditions,
                                   sessions=sessions, stimulus_epochs_only=stimulus_epochs_only,
                                   target=target)
        else:
            data = prepare(dataset, subjects, outliers, detector_kwargs)
    if (rel_power or pvt_detrend) and not is_cogbci:
        raise ValueError("--rel-power / --pvt-detrend only apply to cog_bci")
    if pvt_detrend and (task != "matb" or cv == "within"):
        raise ValueError("--pvt-detrend needs task matb and a cross-subject cv "
                         "(lsso, loso, final or baselines)")
    columns = select_features(data["feature_names"], rel_power)
    data = restrict_data(data, columns=columns)
    if pvt_detrend:
        if pvt_data is None:
            pvt_data = prepare_cog_bci(data["subjects"], None, None, task="pvt", sessions=sessions,
                                       stimulus_epochs_only=True)
        pvt_data = restrict_data(pvt_data, columns=columns)
        common = [s for s in data["subjects"] if s in set(pvt_data["subjects"])]
        if common != list(data["subjects"]):
            print(f"  --pvt-detrend: subjects without PVT data left out: "
                  f"{sorted(set(data['subjects']) - set(common))}", flush=True)
            data = restrict_data(data, subjects=common)
    subjects = sorted(data["subjects"])
    feature_names = data["feature_names"]
    n_features = len(feature_names)
    X = data["features"].to_numpy()
    y = data["meta"]["label"].to_numpy()

    # Outer folds and every split set the workers need (row indices only)
    folds = (lsso_folds(subjects, n_folds, seed) if cv in ("lsso", "baselines") else
             loso_folds(subjects) if cv == "loso" else [])
    outer_folds = [held for _, held in folds]

    def inner_splits(subs):
        if inner_cv == "loso":
            if len(subs) < 2:
                raise ValueError(f"inner LOSO needs >= 2 selection subjects, got {subs}; "
                                 "use fewer outer folds or more subjects")
            return loso_splits(data, subjects=subs, as_indices=True)
        if inner_folds > len(subs):
            raise ValueError(f"inner LSSO with {inner_folds} folds needs >= {inner_folds} selection "
                             f"subjects, got {len(subs)} ({subs}); use --inner-cv loso or fewer "
                             "--inner-folds")
        return lsso_splits(data, n_folds=inner_folds, subjects=subs, seed=seed, as_indices=True)

    if cv == "within":
        split_sets = {f"within{s}": within_splits(data, s) for s in subjects}
    elif cv == "final":
        split_sets = {"final": loso_splits(data, subjects=subjects, as_indices=True)}
    else:                                      # lsso / loso / baselines: outer folds only
        split_sets = {}
    for k, (selection, held) in enumerate(folds):
        split_sets[f"inner{k}"] = inner_splits(selection)
        split_sets[f"outer{k}"] = subject_splits(data, [(selection, [h]) for h in held], keys=held,
                                                 as_indices=True)

    # --pvt-detrend: one PVT day direction per split, from that split's training subjects only
    split_dirs = None
    if pvt_detrend:
        subj_rows = data["meta"]["subject"].to_numpy()
        Xp = pvt_data["features"].to_numpy()
        yp = pvt_data["meta"]["label"].to_numpy()
        sp = pvt_data["meta"]["subject"].to_numpy()
        cache = {}

        def direction(train_idx):
            key = frozenset(np.unique(subj_rows[train_idx]).tolist())
            if key not in cache:
                cache[key] = day_direction(Xp, yp, sp, key)
            return cache[key]

        split_dirs = {name: {key: [direction(tr) for tr, _ in pairs] for key, pairs in sets.items()}
                      for name, sets in split_sets.items()}

    config = {"dataset": dataset, "classifier": classifier, "classifier_params": clf_params,
              "classifier_params_given": classifier_params or {},
              "outliers": outliers or "none", "detector_kwargs": detector_kwargs or {},
              "cv": cv, "n_folds": (n_folds if cv in ("lsso", "baselines") else len(subjects) if cv == "loso"
                                    else None),
              "inner_cv": inner_cv, "inner_folds": inner_folds if inner_cv == "lsso" else None,
              "task": task, "conditions": conditions if is_cogbci else None,
              "sessions": list(sessions) if is_cogbci else None,
              "target": target if is_cogbci else None,
              "stimulus_epochs_only": stimulus_epochs_only,
              "rel_power": bool(rel_power), "pvt_detrend": bool(pvt_detrend),
              "pop": pop, "gen": gen, "pc": pc, "pm": "1/P" if pm is None else pm,
              "seed": seed, "workers": workers,
              "subjects": subjects, "subjects_requested": None,
              "excluded_subjects": {str(k): v for k, v in data.get("excluded_subjects", {}).items()},
              "outer_folds": [{"selection": list(sel), "held_out": list(held)} for sel, held in folds],
              "n_classes": data["n_classes"],
              "class_names": {str(k): v for k, v in data["class_names"].items()}}
    # subjects asked for = used + excluded (empty EEG region): an automatic exclusion must not
    # change the run name (it would add a long '_subjects-...' part to every folder)
    requested = sorted(subjects + [int(s) for s in data.get("excluded_subjects", {})])
    if requested != sorted(_dataset_subjects(dataset)):
        config["subjects_requested"] = requested
    names = lambda mask: [f for f, m in zip(feature_names, mask) if m]
    outer_text, inner_text = _cv_text(config)
    if verbose:
        search_text = (f"random search, {pop * (gen + 1)} masks per fold (pop {pop} x (gen {gen} + 1))"
                       if cv == "baselines" else f"pop {pop}, gen {gen}")
        print(f"{run_name(config)}\n{len(subjects)} subjects, {n_features} features, "
              f"outer {outer_text}, inner {inner_text}, {search_text} "
              f"(data ready in {time.time() - t0:.0f}s)")
        if data["outlier_report"] is not None:
            rep = data["outlier_report"]
            print(f"outliers ({config['outliers']}): {int(rep.n_flagged.sum())} of {int(rep.n_epochs.sum())} "
                  f"epochs flagged ({100 * rep.n_flagged.sum() / rep.n_epochs.sum():.1f}%), "
                  "removed from training only")

    init_worker(X, y, split_sets, data["n_classes"], classifier, clf_params, split_dirs)
    # 'spawn' (not fork): forked workers can inherit a held lock and deadlock
    pool_cm = (nullcontext() if workers == 1 else
               mp.get_context("spawn").Pool(workers, initializer=init_worker,
                                            initargs=(X, y, split_sets, data["n_classes"],
                                                      classifier, clf_params, split_dirs)))
    with pool_cm as pool:
        map_fn = map if pool is None else pool.map
        search = partial(_random_search if cv == "baselines" else _search, n_features=n_features,
                         pop=pop, gen=gen, seed=seed, map_fn=map_fn, verbose=verbose, pc=pc, pm=pm)
        if cv == "within":
            results = _run_within(search, map_fn, subjects, n_features, names, verbose, t0)
        elif cv == "final":
            results = _run_final(search, map_fn, n_features, names, verbose, t0)
        elif cv == "baselines":
            results = _run_random_search(search, map_fn, folds, n_features, names, verbose, t0)
        else:
            results = _run_outer(search, map_fn, folds, n_features, names, verbose, t0)
    results |= {"feature_names": feature_names, "outer_folds": outer_folds,
                "outlier_report": data["outlier_report"], "config": config, "subjects": subjects}
    out = Path(out_dir or RESULTS_DIR) / run_name(config)
    results["out_dir"] = out
    if save:
        save_results(results, data, out, figures=figures)
    if verbose:
        print_summary(results)
        print(f"done in {time.time() - t0:.0f}s" + (f" -> {out}" if save else ""))
    return results



_OUTER_COLUMNS = ["fold", "k", "selection_ba", "holdout_ba", "features"]


KNEE_TOL = 0.01


def outer_knee_summary(outer, tol=KNEE_TOL):
    """Knee and per-size curve of the outer-CV fronts, with no choice based on held-out scores.

    Per fold, the knee is the smallest subset whose selection BA (inner CV on the fold's
    selection subjects) is within `tol` of that fold's best; its held-out BA is then read once.
    Choosing k by the held-out BA instead, averaged over only the folds whose front happens to
    contain that k, is optimistic: the size is picked on the test data, often from one fold.

    Returns (fold_knees, cv, knee_k, knee_holdout_ba):
      fold_knees      one row per fold: fold, k, selection_ba, holdout_ba (+ features if present)
      cv              per k = 1..largest front size: mean over the folds of each fold's front
                      member with the most features <= k (on a Pareto front also the one with the
                      best selection BA): holdout_ba, selection_ba, n_folds (folds with such a member)
      knee_k          median of the fold knees (int)
      knee_holdout_ba mean held-out BA of the fold knees: the estimate to report
    """
    ks = np.arange(1, int(outer.k.max()) + 1)
    knees, curves = [], []
    for fold, g in outer.groupby("fold"):
        g = g.sort_values("k")
        knees.append(g[g.selection_ba >= g.selection_ba.max() - tol].iloc[0])
        idx = np.searchsorted(g.k.to_numpy(), ks, side="right") - 1
        ok, idx = idx >= 0, np.maximum(idx, 0)
        curves.append(pd.DataFrame({
            "k": ks, "fold": fold,
            "holdout_ba": np.where(ok, g.holdout_ba.to_numpy()[idx], np.nan),
            "selection_ba": np.where(ok, g.selection_ba.to_numpy()[idx], np.nan)}))
    fold_knees = pd.DataFrame(knees).reset_index(drop=True)
    fold_knees["fold"] = fold_knees["fold"].astype(int)
    fold_knees["k"] = fold_knees["k"].astype(int)
    cv = (pd.concat(curves).groupby("k")
          .agg(holdout_ba=("holdout_ba", "mean"), selection_ba=("selection_ba", "mean"),
               n_folds=("holdout_ba", "count")))
    return fold_knees, cv, int(np.median(fold_knees.k)), float(fold_knees.holdout_ba.mean())


def _empty_result():
    """Every key a mode can return, None / empty where the mode produces nothing."""
    return {"final": None, "outer": None, "outer_by_subject": None, "cv": None,
            "random_baseline": None, "hypervolume": pd.DataFrame(columns=["run", "gen", "hypervolume"]),
            "baselines": {}, "knee_k": None, "knee_features": None, "history": None,
            "outer_knees": None, "knee_holdout_ba": None}


def _run_outer(search, map_fn, folds, n_features, names, verbose, t0):
    """cv lsso / loso: NSGA-II on each fold's selection subjects, its front re-scored on the
    fold's held-out subjects, plus all features on the same folds. No final run."""
    hv_all, outer_rows, subject_rows = [], [], []
    for k, (selection, held) in enumerate(folds):
        if verbose:
            print(f"outer fold {k}: held-out subjects {held}, selection {selection}")
        Xf, Ff, _, hv = search(f"inner{k}", tag=f"fold {k}")
        hv_all += hv
        front_X, front_F = pareto_front(Xf, Ff)
        held_scores = list(map_fn(_scores_task, [(mask, f"outer{k}") for mask in front_X]))
        for mask, f, sc in zip(front_X, front_F, held_scores):
            outer_rows.append({"fold": k, "k": int(f[1]), "selection_ba": 1 - f[0],
                               "holdout_ba": sc.mean(), "features": names(mask)})
            subject_rows += [{"fold": k, "k": int(f[1]), "subject": s, "holdout_ba": b}
                             for s, b in zip(held, sc)]
    # all features on the same outer folds (trained on selection, tested on held-out subjects)
    all_outer = list(map_fn(_scores_task, [(np.ones(n_features, bool), f"outer{k}")
                                           for k in range(len(folds))]))
    if verbose:
        print(f"outer folds done ({time.time() - t0:.0f}s)")

    outer = pd.DataFrame(outer_rows, columns=_OUTER_COLUMNS)
    outer_by_subject = pd.DataFrame(subject_rows, columns=["fold", "k", "subject", "holdout_ba"])
    # Knee per fold, chosen on the selection subjects only; reported: its held-out BA, mean over folds
    fold_knees, cv_table, knee_k, knee_holdout_ba = outer_knee_summary(outer)
    return _empty_result() | {
        "outer": outer, "outer_by_subject": outer_by_subject, "cv": cv_table,
        "hypervolume": pd.DataFrame(hv_all), "knee_k": knee_k,
        "outer_knees": fold_knees, "knee_holdout_ba": knee_holdout_ba,
        "baselines": {f"held-out {n_features}": (n_features, float(np.mean(np.concatenate(all_outer))))},
    }


def _run_final(search, map_fn, n_features, names, verbose, t0):
    """cv final: one NSGA-II on all subjects (LOSO fitness); its front, knee and history."""
    if verbose:
        print("final run: all subjects")
    Xf, Ff, history, hv = search("final", tag="final (all)")
    front_X, front_F = pareto_front(Xf, Ff)
    final_scores = list(map_fn(_scores_task, [(mask, "final") for mask in front_X]))
    if verbose:
        print(f"final run done ({time.time() - t0:.0f}s)")
    final = pd.DataFrame([{"k": int(f[1]), "ba": 1 - f[0], "ba_sd_folds": per_key.std(),
                           "outer_cv_ba": np.nan, "features": names(mask)}
                          for mask, f, per_key in zip(front_X, front_F, final_scores)])
    # Knee: smallest subset within 1 percentage point of the best accuracy on the final front
    knee_k = int(final.loc[final.ba >= final.ba.max() - 0.01, "k"].min())
    return _empty_result() | {
        "final": final, "outer": pd.DataFrame(columns=_OUTER_COLUMNS),
        "outer_by_subject": pd.DataFrame(columns=["fold", "k", "subject", "holdout_ba"]),
        "cv": pd.DataFrame(columns=["holdout_ba", "selection_ba", "n_folds"]),
        "hypervolume": pd.DataFrame(hv), "knee_k": knee_k,
        "knee_features": final.loc[final.k == knee_k, "features"].iloc[0], "history": history,
    }


def _run_random_search(search, map_fn, folds, n_features, names, verbose, t0):
    """cv baselines: _run_outer with `search` = _random_search (same folds, fitness, front, knee
    rule and held-out scoring as cv lsso), plus the absolute / relative / physiological feature
    groups scored on the same outer folds."""
    results = _run_outer(search, map_fn, folds, n_features, names, verbose, t0)
    feature_names = np.array(names(np.ones(n_features, bool)))
    is_abs = np.char.startswith(feature_names, "abs_")
    is_rel = np.char.startswith(feature_names, "rel_")
    groups = {name: m for name, m in {"absolute": is_abs, "relative": is_rel,
                                      "physiological": ~(is_abs | is_rel)}.items()
              if m.any() and m.sum() < n_features}
    for name, mask in groups.items():
        sc = list(map_fn(_scores_task, [(mask, f"outer{k}") for k in range(len(folds))]))
        results["baselines"][f"held-out {int(mask.sum())} {name}"] = (int(mask.sum()),
                                                                     float(np.mean(np.concatenate(sc))))
    return results


def _run_within(search, map_fn, subjects, n_features, names, verbose, t0):
    """cv within: one search per subject on its own half 1 <-> half 2 splits. The reported
    accuracy (within_ba) is each subject's best validation BA, averaged over subjects."""
    hv_all, rows = [], []
    for s in subjects:
        if verbose:
            print(f"subject {s}: within-subject search")
        Xf, Ff, _, hv = search(f"within{s}", tag=f"subject {s}")
        hv_all += hv
        front_X, front_F = pareto_front(Xf, Ff)
        rows += [{"subject": s, "k": int(f[1]), "val_ba": 1 - f[0], "features": names(m)}
                 for m, f in zip(front_X, front_F)]
    within = pd.DataFrame(rows)
    within_cv = within.groupby("k").agg(val_ba=("val_ba", "mean"), n_subjects=("subject", "size"))
    best = within.loc[within.groupby("subject").val_ba.idxmax(), ["subject", "k", "val_ba"]]
    all_feat = list(map_fn(_scores_task, [(np.ones(n_features, bool), f"within{s}") for s in subjects]))
    baselines = {f"all {n_features}": (n_features, float(np.mean([sc.mean() for sc in all_feat])))}
    if verbose:
        print(f"within-subject searches done ({time.time() - t0:.0f}s)")
    return _empty_result() | {
        "within": within, "within_cv": within_cv, "within_best": best.reset_index(drop=True),
        "within_ba": float(best.val_ba.mean()),
        "hypervolume": pd.DataFrame(hv_all), "baselines": baselines,
        "knee_k": None, "knee_features": None, "history": None,
    }


def _dataset_subjects(dataset):
    """All subjects of a dataset (as prepare would use without a subject list)."""
    from utils.data_preparation import DATASET_SPECS
    return list(DATASET_SPECS[dataset]["subjects"])


def save_results(results, data, out, figures=True):
    """Write the tables, config.json, the JSON summary and (if figures) the figures to `out`."""
    out.mkdir(parents=True, exist_ok=True)
    final, outer, within = results["final"], results["outer"], results.get("within")
    joined = lambda df: df.assign(features=df.features.map(" ".join))
    if final is not None:
        joined(final).to_csv(out / "pareto_front_final.csv", index=False)
    if results["random_baseline"] is not None:
        results["random_baseline"].rename_axis("k").to_csv(out / "random_subset_baseline.csv")
    if outer is not None and len(outer):
        joined(outer).to_csv(out / "pareto_front_outer_cv.csv", index=False)
        results["outer_by_subject"].to_csv(out / "pareto_front_outer_cv_by_subject.csv", index=False)
        if results.get("outer_knees") is not None:
            joined(results["outer_knees"]).to_csv(out / "outer_cv_knees.csv", index=False)
    if within is not None:
        joined(within).to_csv(out / "pareto_front_within.csv", index=False)
        results["within_cv"].to_csv(out / "within_cv.csv")
        results["within_best"].to_csv(out / "within_best_by_subject.csv", index=False)
    if len(results["hypervolume"]):
        results["hypervolume"].to_csv(out / "hypervolume.csv", index=False)
    if results["outlier_report"] is not None:
        results["outlier_report"].to_csv(out / "outlier_report.csv", index=False)
    cfg = results["config"]
    with open(out / "config.json", "w") as fh:
        json.dump(cfg | {"run_name": run_name(cfg)}, fh, indent=2)
    with open(out / "nsga2_results.json", "w") as fh:
        json.dump({
            "config": cfg | {"outer_folds_held_out": results["outer_folds"]},
            "feature_names": results["feature_names"],
            "knee_k": results["knee_k"],
            "knee_features": results["knee_features"],
            "knee_holdout_ba": results.get("knee_holdout_ba"),
            "knee_k_folds": (None if results.get("outer_knees") is None else
                             [int(k) for k in results["outer_knees"].k]),
            "pareto_subsets": ({} if final is None else
                               {str(r.k): r.features for r in final.itertuples()}),
            "within_ba": results.get("within_ba"),
            "within_best_by_subject": (None if within is None else
                                       {str(r.subject): r.val_ba for r in results["within_best"].itertuples()}),
            "baselines_ba": {k: v[1] for k, v in results["baselines"].items()},
            "baselines": {k: [int(v[0]), float(v[1])] for k, v in results["baselines"].items()},
            "n_classes": data["n_classes"],
            "class_names": {str(k): v for k, v in data["class_names"].items()},
        }, fh, indent=2)

    if not figures:
        return
    fig_dir = out / "figures"
    fig_dir.mkdir(exist_ok=True)
    outer_text, inner_text = _cv_text(cfg)
    what = cfg["dataset"] if not cfg.get("task") else (
        f"{cfg['task']}" + (f" {'+'.join(cfg['conditions'])}" if cfg.get("conditions") else "")
        + f", sessions {'+'.join(map(str, cfg['sessions']))}")
    title = (f"{DATASET_LABELS.get(cfg['dataset'], cfg['dataset'])} ({what}) · NSGA-II with "
             f"{CLASSIFIERS[cfg['classifier']].label} · outliers: {cfg['outliers']}")
    if len(results["hypervolume"]):
        save_figure(plot_convergence(results["hypervolume"], title=title), fig_dir / "convergence")
    has_outer = outer is not None and len(outer) > 0
    if within is not None or not (has_outer or final is not None or results["random_baseline"] is not None):
        return                                         # within: no cross-subject front
    subtitle = (f"Outer CV: {outer_text}; features selected with {inner_text} on the other subjects, "
                "accuracy on held-out subjects. Hollow markers: size not found by every fold." if has_outer
                else "Final run: all subjects, LOSO fitness (optimistic)." if final is not None
                else "Random subsets of each size (mean ± SD) and fixed feature sets, LOSO over all subjects.")
    save_figure(plot_pareto(results, n_classes=data["n_classes"], title=title, subtitle=subtitle),
                fig_dir / ("baselines" if final is None and not has_outer else "pareto_front"))
    if has_outer or final is not None:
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
    read = lambda name, **kw: (pd.read_csv(run_dir / name, **kw) if (run_dir / name).exists() else None)
    final, outer, within = (read("pareto_front_final.csv"), read("pareto_front_outer_cv.csv"),
                            read("pareto_front_within.csv"))
    for df in (final, outer, within):
        if df is not None:
            df["features"] = df.features.map(split)
    if outer is None and final is not None:          # cv final: no outer folds
        outer = pd.DataFrame(columns=_OUTER_COLUMNS)
    rand = read("random_subset_baseline.csv", index_col="k")
    baselines = info.get("baselines") or {
        name: (int(name.split()[0]), ba) for name, ba in info["baselines_ba"].items()}
    by_subject = run_dir / "pareto_front_outer_cv_by_subject.csv"
    knee_k, cv, fold_knees, knee_holdout_ba = info["knee_k"], None, None, info.get("knee_holdout_ba")
    if outer is not None and len(outer):              # recomputed, so older runs get the same rule
        fold_knees, cv, knee_k, knee_holdout_ba = outer_knee_summary(outer)
    return {
        "cv": cv, "outer_knees": fold_knees, "knee_holdout_ba": knee_holdout_ba,
        "final": final, "outer": outer, "random_baseline": rand,
        "outer_by_subject": pd.read_csv(by_subject) if by_subject.exists() else None,
        "within": within, "within_cv": read("within_cv.csv", index_col="k"),
        "within_best": read("within_best_by_subject.csv"), "within_ba": info.get("within_ba"),
        "hypervolume": read("hypervolume.csv") if (run_dir / "hypervolume.csv").exists()
                       else pd.DataFrame(columns=["run", "gen", "hypervolume"]),
        "baselines": {k: tuple(v) for k, v in baselines.items()},
        "knee_k": knee_k, "knee_features": info["knee_features"],
        "feature_names": info["feature_names"], "outer_folds": info["config"]["outer_folds_held_out"],
        "config": info["config"], "n_classes": info.get("n_classes"),
        "class_names": {int(k): v for k, v in info.get("class_names", {}).items()} or None,
        "path": run_dir,
    }


def print_summary(results):
    final = results["final"]
    pd.set_option("display.width", 250)
    short = lambda f: ", ".join(f) if len(f) <= 5 else f"{len(f)} features"
    baselines = {k: round(v[1], 3) for k, v in results["baselines"].items()}
    if results["random_baseline"] is not None:         # cv baselines
        print("\nRandom subsets per size k (mean, SD over the repetitions):\n",
              results["random_baseline"].round(3).to_string())
        print("fixed sets:", baselines)
        return
    if final is None and results["cv"] is not None:    # cv lsso / loso
        print("\nOuter CV per k (each fold's best subset with at most k features; held-out subjects):\n",
              results["cv"].round(3).to_string())
        knees = results["outer_knees"]
        print("\nKnee per fold (chosen on the selection subjects, then tested once on the held-out ones):\n",
              knees.drop(columns="features", errors="ignore").round(3).to_string(index=False))
        print(f"\nknee: median {results['knee_k']} features; held-out BA at the fold knees "
              f"{results['knee_holdout_ba']:.3f} (mean over folds)")
        print("baselines:", baselines)
        return
    if final is None:                                  # cv within
        print("\nWithin-subject validation BA per k (mean over the subjects with that size):\n",
              results["within_cv"].round(3).to_string())
        print("\nBest validation BA per subject:\n",
              results["within_best"].round(3).to_string(index=False))
        print(f"\nwithin-subject BA (mean of the subjects' best): {results['within_ba']:.3f}")
        print("baselines:", baselines)
        return
    print("\nFinal Pareto front (all subjects):")
    print(final.drop(columns="outer_cv_ba").assign(features=final.features.map(short))
          .round(3).to_string(index=False))
    print(f"\nknee: {results['knee_k']} features -> {results['knee_features']}")


def add_common_arguments(ap):
    """Data, cog_bci, model and cross-validation options plus --seed / --workers, shared
    with experiments/grid_search.py."""
    g = ap.add_argument_group("data")
    g.add_argument("--subjects", nargs="+", type=int, default=None, help="default: all on disk")
    g = ap.add_argument_group("cog_bci only")
    g.add_argument("--task", choices=["matb", "pvt"], default=None,
                   help="default: matb (pvt for --dataset cog_bci_pvt)")
    g.add_argument("--conditions", nargs="+", default=None,
                   help="MATB levels, e.g. diff or easy diff (default: all three)")
    g.add_argument("--sessions", nargs="+", type=int, default=None,
                   help="sessions (= classes, in time order); default 1 3")
    g.add_argument("--all-epochs", action="store_true",
                   help="PVT: keep the epochs without a stimulus (default: stimulus epochs only)")
    g.add_argument("--target", choices=list(TARGETS), default="session",
                   help="label: session (S1 vs S3, default) or difficulty (MATB level of the run: easy / "
                        "medium / difficult among --conditions; sessions default to 1 2 3)")
    g.add_argument("--rel-power", action="store_true",
                   help="use only the relative band powers, without frontal gamma (no absolute "
                        "power, no ECG): 24 features, less sensitive to day-to-day amplitude changes")
    g.add_argument("--pvt-detrend", action="store_true",
                   help="MATB, cross-subject cv: for every split, learn the PVT session-1-vs-3 shift on "
                        "the split's training subjects and project it out of the MATB features")
    g = ap.add_argument_group("model")
    g.add_argument("--classifier", default="lda", choices=list(CLASSIFIERS),
                   help="classifier inside the fitness (see utils/classifiers.py)")
    g.add_argument("--classifier-params", type=json.loads, default=None,
                   help='JSON overrides of the classifier defaults, e.g. \'{"C": 10}\'')
    g.add_argument("--outliers", default="none", choices=OUTLIER_CHOICES,
                   help="remove flagged epochs from training only; both = union of the detectors")
    g.add_argument("--detector-params", type=json.loads, default=None,
                   help='JSON detector overrides, e.g. \'{"alpha": 0.01}\' or, with both, '
                        '\'{"knn": {"k": 10}}\'')
    g = ap.add_argument_group("cross-validation")
    g.add_argument("--cv", default="lsso", choices=CV_CHOICES,
                   help="lsso / loso = outer CV only; final = only the all-subject search (LOSO "
                        "fitness); baselines = random search with NSGA-II's budget on the lsso folds "
                        "(no evolution); within = "
                        "one search per subject (half 1 <-> half 2)")
    g.add_argument("--n-folds", type=int, default=5, help="outer LSSO folds (cv lsso / baselines)")
    g.add_argument("--inner-cv", default="loso", choices=INNER_CHOICES,
                   help="NSGA-II fitness CV (cv lsso / loso / baselines)")
    g.add_argument("--inner-folds", type=int, default=5, help="inner LSSO folds")
    g = ap.add_argument_group("NSGA-II and run")
    g.add_argument("--seed", type=int, default=0, help="NSGA-II, LSSO fold assignment, random baselines")
    g.add_argument("--workers", type=int, default=os.cpu_count())
    return g


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--dataset", default="cog_bci", choices=sorted(DATASETS))
    g = add_common_arguments(ap)
    g.add_argument("--pop", type=int, default=None, help="default: the classifier's nsga_budget")
    g.add_argument("--gen", type=int, default=None, help="default: the classifier's nsga_budget")
    g.add_argument("--pc", type=float, default=0.9, help="crossover probability")
    g.add_argument("--pm", type=float, default=None, help="per-bit mutation probability (default: 1/P)")
    g.add_argument("--out", type=Path, default=None,
                   help="parent folder; the run is saved in OUT/<run name> (default: results/nsga2)")
    g.add_argument("--no-save", action="store_true")
    args = ap.parse_args()
    run(args.dataset, classifier=args.classifier, classifier_params=args.classifier_params,
        outliers=args.outliers, detector_kwargs=args.detector_params,
        cv=args.cv, n_folds=args.n_folds, inner_cv=args.inner_cv, inner_folds=args.inner_folds,
        task=args.task, conditions=args.conditions, sessions=args.sessions,
        stimulus_epochs_only=not args.all_epochs, pop=args.pop, gen=args.gen, pc=args.pc, pm=args.pm,
        seed=args.seed, rel_power=args.rel_power, pvt_detrend=args.pvt_detrend, target=args.target,
        workers=args.workers, subjects=args.subjects, out_dir=args.out, save=not args.no_save)


if __name__ == "__main__":
    main()
