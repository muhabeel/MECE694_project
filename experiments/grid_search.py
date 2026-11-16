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

Combinations run from the cheapest (pop x gen) to the most expensive. Re-running the same
command skips the combinations already in grid_summary.csv, so the grid can be stopped and resumed.

--cv final runs only the all-subject search per combination (no outer folds; one final grid
serves every outer setting); --cv within runs one search per subject (column within_best_mean).

Usage (from the project root):
  python experiments/grid_search.py --task matb --conditions diff --sessions 1 3 --cv loso
  python experiments/grid_search.py --task matb --conditions diff --sessions 1 3 --cv loso \\
         --pc 0.5 0.9 --pm 0.1 1/P --pop 10 100 --gen 10          # a smaller grid
"""
import argparse
import itertools
import json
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
                       prepare_cog_bci, run, run_name)

GRID_DIR = PROJECT_ROOT / "results" / "grid_search"
DEFAULT_PC = [0.3, 0.9]
DEFAULT_PM = [str(v) for v in DEFAULT_PC] + ["1/P"]
DEFAULT_POP = [5, 15, 30]
DEFAULT_GEN = [10, 30]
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
            "sessions": sorted(args.sessions or (1, 3)),
            "stimulus_epochs_only": not args.all_epochs,
            "cv": args.cv, "n_folds": args.n_folds,
            "inner_cv": None if args.cv in ("final", "within") else args.inner_cv,
            "inner_folds": args.inner_folds, "pop": pop, "gen": gen, "pc": pc,
            "pm": "1/P" if pm is None else pm, "seed": args.seed,
            "subjects_requested": subjects_requested,
            "classifier_params_given": args.classifier_params or {},
            "detector_kwargs": args.detector_params or {}}


def grid_name(args, subjects_requested):
    """The run name without the grid parameters (pop, gen, pc, pm)."""
    probe = _name_config(args, subjects_requested, 0, 0, 0.0, None)
    return run_name(probe).replace("_pop-0_gen-0_pc-0.0_pm-1overP", "")


def summarise(results, pc, pm, pop, gen, seconds):
    """One grid_summary.csv row from a run() result. Columns a cv mode does not produce
    are NaN (outer columns for cv final; final / outer columns for cv within)."""
    final, cv, hv = results["final"], results["cv"], results["hypervolume"]
    knee = results["knee_k"]
    last_hv = hv.sort_values("gen").groupby("run").hypervolume.last()
    folds = last_hv[last_hv.index.str.startswith(("fold", "subject"))]
    has_cv = cv is not None and len(cv) > 0
    held_out = [v[1] for k, v in results["baselines"].items() if k.startswith("held-out")]
    return {
        "pc": _label(pc), "pm": _label(pm), "pop": pop, "gen": gen,
        "seed": results["config"]["seed"],
        "run_name": results["out_dir"].name, "runtime_s": round(seconds, 1),
        "knee_k": knee if knee is not None else np.nan,
        "final_best_ba": final.ba.max() if final is not None else np.nan,
        "outer_cv_ba_knee": final.loc[final.k == knee, "outer_cv_ba"].iloc[0] if final is not None else np.nan,
        "cv_holdout_mean": cv.holdout_ba.mean() if has_cv else np.nan,
        "cv_holdout_max": cv.holdout_ba.max() if has_cv else np.nan,
        "within_best_mean": results.get("within_ba", np.nan),
        "n_front_final": len(final) if final is not None else np.nan,
        "hv_final": last_hv.get("final (all)", np.nan),
        "hv_folds_mean": folds.mean() if len(folds) else np.nan,
        "held_out_all": held_out[0] if held_out else np.nan,
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    g = add_common_arguments(ap)
    g = ap.add_argument_group("grid")
    g.add_argument("--pc", nargs="+", type=_pc_value, default=DEFAULT_PC, help="crossover probabilities")
    g.add_argument("--pm", nargs="+", type=_pm_value, default=[_pm_value(v) for v in DEFAULT_PM],
                   help="per-bit mutation probabilities; 1/P = 1 / number of features")
    g.add_argument("--pop", nargs="+", type=int, default=DEFAULT_POP, help="population sizes")
    g.add_argument("--gen", nargs="+", type=int, default=DEFAULT_GEN, help="generation counts")
    g.add_argument("--out", type=Path, default=GRID_DIR,
                   help="parent folder; the grid is saved in OUT/<grid name> (default: results/grid_search)")
    args = ap.parse_args()

    t0 = time.time()
    task = args.task or "matb"
    if task == "pvt" and args.conditions:
        ap.error("--conditions only applies to --task matb")
    data = prepare_cog_bci(args.subjects, None if args.outliers == "none" else args.outliers,
                           args.detector_params, task=task, conditions=args.conditions,
                           sessions=tuple(sorted(args.sessions or (1, 3))),
                           stimulus_epochs_only=not args.all_epochs)
    subjects = sorted(data["subjects"])
    subjects_requested = subjects if subjects != sorted(_dataset_subjects("cog_bci")) else None
    grid_dir = args.out / grid_name(args, subjects_requested)
    grid_dir.mkdir(parents=True, exist_ok=True)
    print(f"data ready in {time.time() - t0:.0f}s: {len(subjects)} subjects, "
          f"{len(data['feature_names'])} features -> {grid_dir}")

    with open(grid_dir / "grid_config.json", "w") as fh:
        json.dump({k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()}
                  | {"pm": [_label(v) for v in args.pm], "pc": [_label(v) for v in args.pc]},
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

    for i, (pop, gen, pc, pm) in enumerate(todo, 1):
        t = time.time()
        results = run("cog_bci", classifier=args.classifier, classifier_params=args.classifier_params,
                      outliers=args.outliers, detector_kwargs=args.detector_params,
                      cv=args.cv, n_folds=args.n_folds, inner_cv=args.inner_cv,
                      inner_folds=args.inner_folds, task=task, conditions=args.conditions,
                      sessions=args.sessions, stimulus_epochs_only=not args.all_epochs,
                      pop=pop, gen=gen, pc=pc, pm=pm, seed=args.seed, workers=args.workers,
                      subjects=args.subjects, data=data, out_dir=grid_dir, figures=False,
                      verbose=False)
        row = summarise(results, pc, pm, pop, gen, time.time() - t)
        new = pd.DataFrame([row])
        if summary_path.exists():                  # keep an older file's column order
            new = new.reindex(columns=pd.read_csv(summary_path, nrows=0).columns)
        new.to_csv(summary_path, mode="a", index=False, header=not summary_path.exists())
        score = (f"within BA {row['within_best_mean']:.3f}" if args.cv == "within" else
                 f"final best BA {row['final_best_ba']:.3f}" if args.cv == "final" else
                 f"knee {row['knee_k']}, held-out BA at knee {row['outer_cv_ba_knee']:.3f}")
        print(f"[{i}/{len(todo)}] pc {row['pc']} pm {row['pm']} pop {pop} gen {gen}: "
              f"{row['runtime_s']:.0f}s, {score}", flush=True)
    print(f"grid done in {time.time() - t0:.0f}s -> {summary_path}")


if __name__ == "__main__":
    main()
