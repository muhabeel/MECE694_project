"""Grid search over the NSGA-II hyperparameters (pc, pm, population, generations) on cog_bci.

Every combination is one full run_nsga2.run() (outer cross-subject folds + final run), with
every other option set exactly as in run_nsga2.py (task, conditions, sessions, classifier,
outliers, outer / inner CV, seed, ...). The data are prepared once and shared by all runs.

Grid (defaults, each overridable with a list):
  --pc   0.1 0.3 0.5 0.7 0.9           crossover probability
  --pm   0.1 0.3 0.5 0.7 0.9 1/P       per-bit mutation probability (1/P = 1 / number of features)
  --pop  50 100                        population size
  --gen  100                           generations
  (5 x 6 x 2 x 1 = 60 runs)

Outputs, in <out>/<grid name>/ (grid name = the run name without pop / gen / pc / pm):
  grid_config.json                     the options and the value lists
  grid_summary.csv                     one row per finished combination (appended after each run)
  <run name>/                          the tables of that run (as run_nsga2, without figures)

Parallelism (--parallel):
  combos (default)  whole combinations run in parallel, --workers of them at a time, each on
                    one core (run(workers=1), no pool inside). The data are prepared once and
                    sent to every worker; the most expensive combinations (pop x gen) start
                    first. Results are identical to running them one by one.
  runs              one combination at a time, with a --workers pool inside it (the old
                    behaviour; only useful for a grid of one or two very large runs).
Only the main process writes grid_summary.csv (one row as each combination finishes).
Re-running the same command skips the combinations already in grid_summary.csv, so the grid
can be stopped and resumed.

--cv lsso / loso runs only the outer folds per combination; final columns are NaN. Each fold's
knee is chosen on its selection subjects (smallest subset within 0.01 of the fold's best
selection BA): knee_k_folds lists them, knee_k is their median and outer_cv_ba_knee the mean
held-out BA of the fold knees (no size is picked on held-out scores). cv_holdout_mean averages,
over k, the held-out BA of each fold's best subset with at most k features.
--resummarise DIR rebuilds the grid_summary.csv files under DIR from the saved runs with these
rules (no NSGA-II); the previous file is kept as grid_summary_old.csv.
--cv final runs only the all-subject search
(no outer folds; one final grid serves every outer setting); --cv within runs one search per
subject (column within_best_mean). Baselines are not part of the grid: run them once with
run_nsga2.py --cv baselines.

Usage (from the project root):
  python experiments/grid_search.py --task matb --conditions diff --sessions 1 3 --cv loso
  python experiments/grid_search.py --task matb --conditions diff --sessions 1 3 --cv loso \\
         --pc 0.5 0.9 --pm 0.1 1/P --pop 10 100 --gen 10          # a smaller grid
  python experiments/grid_search.py --cv lsso --pop 5 --workers 20  # 20 combinations at once
"""
import os

# One BLAS thread per process, set before numpy is imported (here and in every spawned
# worker, which re-imports this module first): the parallelism comes from the processes.
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import argparse
import itertools
import json
import multiprocessing as mp
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
for p in (PROJECT_ROOT, PROJECT_ROOT / "experiments"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import numpy as np
import pandas as pd

from run_nsga2 import (_LEVEL_SHORT, _dataset_subjects, add_common_arguments, dl,  # noqa: E402
                       load_run, prepare_cog_bci, run, run_name)

GRID_DIR = PROJECT_ROOT / "results" / "grid_search"
DEFAULT_PC = [0.3, 0.5, 0.7]
DEFAULT_PM = [str(v) for v in DEFAULT_PC] + ["1/P"]
DEFAULT_POP = [10, 50, 100]
DEFAULT_GEN = [10]
SUMMARY = "grid_summary.csv"


def _pm_value(token):
    """'1/P' -> None (run_nsga2's default), otherwise a float in (0, 1]."""
    if str(token).upper() == "1/P":
        return None
    value = float(token)
    if not 0 < value <= 1:
        raise argparse.ArgumentTypeError(f"pm must be in (0, 1] or 1/P, got {token}")
    return value


def _pc_value(token):
    value = float(token)
    if not 0 <= value <= 1:
        raise argparse.ArgumentTypeError(f"pc must be in [0, 1], got {token}")
    return value


def _label(value):
    """Label of a pc / pm value in the summary: '1/P' or the number as written (0.1, 0.25)."""
    return "1/P" if value is None else f"{value:g}"


def _name_config(args, subjects_requested, pop, gen, pc, pm):
    """The fields run_nsga2.run_name needs, resolved the way run() resolves them."""
    task = args.task or "matb"
    conditions = (None if args.conditions is None else
                  [_LEVEL_SHORT[c] for c in dl._cog_bci_conditions(args.conditions)])
    return {"classifier": args.classifier, "outliers": args.outliers, "dataset": "cog_bci",
            "task": task, "conditions": conditions,
            "sessions": sorted(args.sessions or _default_sessions(args)), "target": args.target,
            "stimulus_epochs_only": not args.all_epochs,
            "cv": args.cv, "n_folds": args.n_folds,
            "inner_cv": None if args.cv in ("final", "within") else args.inner_cv,
            "inner_folds": args.inner_folds, "pop": pop, "gen": gen, "pc": pc,
            "pm": "1/P" if pm is None else pm, "seed": args.seed,
            "subjects_requested": subjects_requested,
            "classifier_params_given": args.classifier_params or {},
            "detector_kwargs": args.detector_params or {},
            "rel_power": args.rel_power, "pvt_detrend": args.pvt_detrend}


def _default_sessions(args):
    return (1, 2, 3) if args.target == "difficulty" else (1, 3)


def grid_name(args, subjects_requested):
    """The run name without the grid parameters (pop, gen, pc, pm)."""
    probe = _name_config(args, subjects_requested, 0, 0, 0.0, None)
    return run_name(probe).replace("_pop-0_gen-0_pc-0.0_pm-1overP", "")


def summarise(results, pc, pm, pop, gen, seconds):
    """One grid_summary.csv row from a run() result. Columns a cv mode does not produce
    are NaN (outer columns for cv final; final / outer columns for cv within)."""
    final, cv, hv = results["final"], results["cv"], results["hypervolume"]
    knee = results["knee_k"]
    last_hv = hv.sort_values("gen").groupby("run").hypervolume.last() if len(hv) else pd.Series(dtype=float)
    folds = last_hv[last_hv.index.astype(str).str.startswith(("fold", "subject"))]
    has_cv = cv is not None and len(cv) > 0
    fold_knees = results.get("outer_knees")
    held_out = [v[1] for k, v in results["baselines"].items() if k.startswith("held-out")]
    return {
        "pc": _label(pc), "pm": _label(pm), "pop": pop, "gen": gen,
        "seed": results["config"]["seed"],
        "run_name": results["out_dir"].name, "runtime_s": round(seconds, 1),
        "knee_k": knee if knee is not None else np.nan,
        "final_best_ba": final.ba.max() if final is not None and len(final) else np.nan,
        # outer CV: each fold's knee chosen on its selection subjects, held-out BA averaged over folds
        "outer_cv_ba_knee": (results["knee_holdout_ba"] if has_cv and results.get("knee_holdout_ba") is not None
                             else np.nan),
        "knee_k_folds": ("/".join(str(int(k)) for k in fold_knees.k) if fold_knees is not None else ""),
        "cv_holdout_mean": cv.holdout_ba.mean() if has_cv else np.nan,
        "within_best_mean": results.get("within_ba", np.nan),
        "n_front_final": len(final) if final is not None and len(final) else np.nan,
        "hv_final": last_hv.get("final (all)", np.nan),
        "hv_folds_mean": folds.mean() if len(folds) else np.nan,
        "held_out_all": held_out[0] if held_out else np.nan,
    }


def resummarise(root):
    """Rebuild every grid_summary.csv under `root` from its saved run folders (no NSGA-II):
    the summary is recomputed with the current rules (e.g. the per-fold knee). The previous
    file is kept as grid_summary_old.csv (not overwritten if that already exists)."""
    paths = sorted(Path(root).rglob(SUMMARY))
    if not paths:
        raise SystemExit(f"no {SUMMARY} under {root}")
    for path in paths:
        prev = pd.read_csv(path, dtype={"pc": str, "pm": str})
        rows, missing = [], 0
        for r in prev.itertuples():
            run_dir = path.parent / r.run_name
            if not (run_dir / "nsga2_results.json").exists():
                missing += 1
                continue
            results = load_run(run_dir) | {"out_dir": run_dir}
            row = summarise(results, None, None, int(r.pop), int(r.gen), r.runtime_s)
            rows.append(row | {"pc": r.pc, "pm": r.pm, "runtime_s": r.runtime_s})
        old = path.with_name("grid_summary_old.csv")
        if not old.exists():
            path.replace(old)
        pd.DataFrame(rows).to_csv(path, index=False)
        print(f"{path}: {len(rows)} rows rebuilt" + (f", {missing} without a run folder skipped" if missing else "")
              + (f" (previous file kept as {old.name})" if old.exists() else ""))


# --------------------------------------------------------------------------- #
# Combination-level workers (--parallel combos): each holds the prepared data once and
# runs whole combinations single-process.
# --------------------------------------------------------------------------- #
_GRID = {}


def _init_grid(data, run_kwargs, grid_dir, pvt_data=None):
    _GRID.update(data=data, run_kwargs=run_kwargs, grid_dir=grid_dir, pvt_data=pvt_data)


def _run_combo(combo, workers=1, data=None, run_kwargs=None, grid_dir=None, pvt_data=None):
    """Run one (pop, gen, pc, pm) combination and return its grid_summary.csv row."""
    pop, gen, pc, pm = combo
    data = _GRID["data"] if data is None else data
    run_kwargs = _GRID["run_kwargs"] if run_kwargs is None else run_kwargs
    grid_dir = _GRID["grid_dir"] if grid_dir is None else grid_dir
    pvt_data = _GRID.get("pvt_data") if pvt_data is None else pvt_data
    t = time.time()
    results = run("cog_bci", **run_kwargs, pop=pop, gen=gen, pc=pc, pm=pm, workers=workers,
                  data=data, pvt_data=pvt_data, out_dir=grid_dir, figures=False, verbose=False)
    return summarise(results, pc, pm, pop, gen, time.time() - t)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    g = add_common_arguments(ap)
    g = ap.add_argument_group("grid")
    g.add_argument("--pc", nargs="+", type=_pc_value, default=DEFAULT_PC, help="crossover probabilities")
    g.add_argument("--pm", nargs="+", type=_pm_value, default=[_pm_value(v) for v in DEFAULT_PM],
                   help="per-bit mutation probabilities; 1/P = 1 / number of features")
    g.add_argument("--pop", nargs="+", type=int, default=DEFAULT_POP, help="population sizes")
    g.add_argument("--gen", nargs="+", type=int, default=DEFAULT_GEN, help="generation counts")
    g.add_argument("--parallel", choices=["combos", "runs"], default="combos",
                   help="combos: --workers combinations at a time, one core each (default); "
                        "runs: one combination at a time with a --workers pool inside")
    g.add_argument("--out", type=Path, default=GRID_DIR,
                   help="parent folder; the grid is saved in OUT/<grid name> (default: results/grid_search)")
    g.add_argument("--resummarise", type=Path, metavar="DIR",
                   help="only rebuild every grid_summary.csv under DIR from the saved runs (no NSGA-II), "
                        "with the current summary rules; the old file is kept as grid_summary_old.csv")
    args = ap.parse_args()
    if args.resummarise:
        resummarise(args.resummarise)
        return
    if args.cv == "baselines":
        ap.error("--cv baselines has no NSGA-II parameters to grid over; run it once with "
                 "experiments/run_nsga2.py --cv baselines")

    t0 = time.time()
    task = args.task or "matb"
    if task == "pvt" and args.conditions:
        ap.error("--conditions only applies to --task matb")
    if args.target == "difficulty" and (task != "matb" or args.pvt_detrend):
        ap.error("--target difficulty needs --task matb and no --pvt-detrend")
    data = prepare_cog_bci(args.subjects, None if args.outliers == "none" else args.outliers,
                           args.detector_params, task=task, conditions=args.conditions,
                           sessions=tuple(sorted(args.sessions or _default_sessions(args))),
                           stimulus_epochs_only=not args.all_epochs, target=args.target)
    pvt_data = None
    if args.pvt_detrend:
        if task != "matb" or args.cv == "within":
            ap.error("--pvt-detrend needs --task matb and a cross-subject --cv")
        pvt_data = prepare_cog_bci(data["subjects"], None, None, task="pvt",
                                   sessions=tuple(sorted(args.sessions or (1, 3))), stimulus_epochs_only=True)
    subjects = sorted(data["subjects"])
    excluded = data.get("excluded_subjects", {})
    requested = sorted(subjects + [int(s) for s in excluded])     # automatic exclusions do not rename
    subjects_requested = requested if requested != sorted(_dataset_subjects("cog_bci")) else None
    grid_dir = args.out / grid_name(args, subjects_requested)
    grid_dir.mkdir(parents=True, exist_ok=True)
    print(f"data ready in {time.time() - t0:.0f}s: {len(subjects)} subjects, "
          f"{len(data['feature_names'])} features -> {grid_dir}")

    with open(grid_dir / "grid_config.json", "w") as fh:
        json.dump({k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()}
                  | {"pm": [_label(v) for v in args.pm], "pc": [_label(v) for v in args.pc],
                     "excluded_subjects": {str(k): v for k, v in excluded.items()}},
                  fh, indent=2)

    summary_path = grid_dir / SUMMARY
    done = set()
    if summary_path.exists():
        prev = pd.read_csv(summary_path, dtype={"pc": str, "pm": str})
        done = {(r.pc, r.pm, int(r.pop), int(r.gen)) for r in prev.itertuples()
                if (grid_dir / r.run_name / "nsga2_results.json").exists()}

    combos = sorted(itertools.product(args.pop, args.gen, args.pc, args.pm),
                    key=lambda c: (c[0] * c[1], c[0], c[1]))
    todo = [c for c in combos if (_label(c[2]), _label(c[3]), c[0], c[1]) not in done]
    print(f"{len(combos)} combinations, {len(combos) - len(todo)} already done, {len(todo)} to run")

    run_kwargs = dict(classifier=args.classifier, classifier_params=args.classifier_params,
                      outliers=args.outliers, detector_kwargs=args.detector_params,
                      cv=args.cv, n_folds=args.n_folds, inner_cv=args.inner_cv,
                      inner_folds=args.inner_folds, task=task, conditions=args.conditions,
                      sessions=args.sessions, stimulus_epochs_only=not args.all_epochs,
                      seed=args.seed, subjects=args.subjects, rel_power=args.rel_power,
                      pvt_detrend=args.pvt_detrend, target=args.target)

    def record(row, i):
        new = pd.DataFrame([row])
        if summary_path.exists():                  # keep an older file's column order
            new = new.reindex(columns=pd.read_csv(summary_path, nrows=0).columns)
        new.to_csv(summary_path, mode="a", index=False, header=not summary_path.exists())
        score = (f"within BA {row['within_best_mean']:.3f}" if args.cv == "within" else
                 f"final best BA {row['final_best_ba']:.3f}" if args.cv == "final" else
                 f"knee {row['knee_k']}, held-out BA at knee {row['outer_cv_ba_knee']:.3f}")
        print(f"[{i}/{len(todo)}] pc {row['pc']} pm {row['pm']} pop {row['pop']} gen {row['gen']}: "
              f"{row['runtime_s']:.0f}s, {score}  (grid {time.time() - t0:.0f}s)", flush=True)

    n_procs = min(args.workers, len(todo))
    if args.parallel == "combos" and n_procs > 1:
        # most expensive first, so no core is left alone with a big run at the end
        order = sorted(todo, key=lambda c: (c[0] * c[1], c[0], c[1]), reverse=True)
        print(f"running {n_procs} combinations at a time, one core each", flush=True)
        # 'spawn' (not fork): forked workers can inherit a held lock and deadlock
        with mp.get_context("spawn").Pool(n_procs, initializer=_init_grid,
                                          initargs=(data, run_kwargs, grid_dir, pvt_data)) as pool:
            for i, row in enumerate(pool.imap_unordered(_run_combo, order, chunksize=1), 1):
                record(row, i)
    else:
        for i, combo in enumerate(todo, 1):
            record(_run_combo(combo, workers=args.workers, data=data, run_kwargs=run_kwargs,
                              grid_dir=grid_dir, pvt_data=pvt_data), i)
    print(f"grid done in {time.time() - t0:.0f}s -> {summary_path}")


if __name__ == "__main__":
    main()
