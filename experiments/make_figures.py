"""Re-render every figure from saved results; nothing is recomputed.

For each dataset it looks under results/ and draws whatever is there:
  results/nsga2/<dataset>/<outliers>/<classifier>_seed<s>/   per-run figures (in that run's figures/)
                                                            + fronts_by_classifier_<outliers>_seed<s>
  results/benchmark/<dataset>/<outliers>/                   benchmark figures (benchmark_ba, confusion,
                                                            sens_spec, accuracy_vs_cost, selector_vs_evaluator)
  results/outliers/<dataset>/C_nsga2/<classifier>/          outlier_tracks_<classifier>
Cross-run figures are written to results/figures/<dataset>/ (PNG + PDF).

Usage (from the project root or experiments/):
  python experiments/make_figures.py                         # every dataset found
  python experiments/make_figures.py --dataset neuroergonomics --results path/to/results
"""
import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
for p in (PROJECT_ROOT, PROJECT_ROOT / "experiments"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import pandas as pd

from utils.classifiers import CLASSIFIERS
from utils.plotting.comparison_plots import benchmark_figures, plot_fronts_by_classifier, plot_outlier_tracks
from utils.features import BANDS, REGIONS
from utils.plotting.plotting import (DATASET_LABELS, classifier_style, plot_convergence, plot_feature_selection,
                      plot_pareto, save_figure)
from run_nsga2 import load_run


def nsga2_figures(results_root, dataset, fig_dir, per_run=True):
    root = results_root / "nsga2" / dataset
    groups = {}
    for run_dir in sorted(root.glob("*/*_seed*")):
        if not (run_dir / "nsga2_results.json").exists():
            continue
        run = load_run(run_dir)
        cfg = run["config"]
        clf = cfg.get("classifier", "lda")
        title = (f"{DATASET_LABELS.get(dataset, dataset)} · NSGA-II with {classifier_style(clf)['label']} · "
                 f"outliers: {cfg['outliers']}")
        if per_run:
            save_figure(plot_pareto(run, run["n_classes"] or 3, title=title), run_dir / "figures" / "pareto_front")
            save_figure(plot_convergence(run["hypervolume"], title=title), run_dir / "figures" / "convergence")
            save_figure(plot_feature_selection(run["final"], run["outer"], run["feature_names"], REGIONS, BANDS,
                                               title=title), run_dir / "figures" / "feature_selection")
        groups.setdefault((cfg["outliers"], cfg["seed"]), {})[clf] = run
        print(f"  run {run_dir.relative_to(results_root)}")
    for (outliers, seed), runs in groups.items():
        runs = {c: runs[c] for c in CLASSIFIERS if c in runs}
        n_classes = next(iter(runs.values()))["n_classes"] or 3
        save_figure(plot_fronts_by_classifier(
            runs, n_classes, title=f"{DATASET_LABELS.get(dataset, dataset)} · Pareto fronts by classifier · "
                                   f"outliers: {outliers}"),
            fig_dir / f"fronts_by_classifier_{outliers}_seed{seed}")
        print(f"  fronts_by_classifier_{outliers}_seed{seed}: {list(runs)}")


def benchmark_all(results_root, dataset, fig_dir):
    for out in sorted((results_root / "benchmark" / dataset).glob("*")):
        if (out / "per_subject.csv").exists():
            benchmark_figures(out, fig_dir / f"benchmark_{out.name}")
            benchmark_figures(out)
            print(f"  benchmark {out.relative_to(results_root)}")


def outlier_figures(results_root, dataset, fig_dir):
    for c_dir in sorted((results_root / "outliers" / dataset / "C_nsga2").glob("*")):
        if not (c_dir / "outer_cv_ba_by_k.csv").exists():
            continue
        by_k, knees = pd.read_csv(c_dir / "outer_cv_ba_by_k.csv"), pd.read_csv(c_dir / "knees.csv")
        n_seeds = knees.seed.nunique()
        title = (f"{DATASET_LABELS.get(dataset, dataset)} · outlier removal before NSGA-II "
                 f"({classifier_style(c_dir.name)['label']})")
        save_figure(plot_outlier_tracks(by_k, knees, n_seeds, title=title), fig_dir / f"outlier_tracks_{c_dir.name}")
        print(f"  outlier tracks {c_dir.relative_to(results_root)}")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--dataset", nargs="+", default=None, help="default: every dataset with results")
    ap.add_argument("--results", type=Path, default=PROJECT_ROOT / "results")
    ap.add_argument("--no-per-run", action="store_true", help="skip redrawing each NSGA-II run's own figures")
    args = ap.parse_args()
    root = args.results
    datasets = args.dataset or sorted({p.name for sub in ("nsga2", "benchmark", "outliers")
                                       for p in (root / sub).glob("*") if p.is_dir()})
    for ds in datasets:
        fig_dir = root / "figures" / ds
        print(f"{ds} -> {fig_dir}")
        nsga2_figures(root, ds, fig_dir, per_run=not args.no_per_run)
        benchmark_all(root, ds, fig_dir)
        outlier_figures(root, ds, fig_dir)


if __name__ == "__main__":
    main()
