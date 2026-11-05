"""Train/test scoring of a classifier on a feature subset, shared by NSGA-II
(experiments/run_nsga2.py) and the classifier benchmark
(experiments/benchmark_classifiers.py).

splits: {subject: [(X_train, y_train, X_test, y_test), ...]} as built by
data_preparation.build_splits (MATB: session 1 -> 2 and 2 -> 1).
"""
import time

import numpy as np

from classifiers import fit_predict
from metrics import compute_metrics


def score_splits(splits, subjects, mask, classifier="lda", params=None, n_classes=3, detail=False):
    """Balanced accuracy of every subject (mean over its splits) using the features
    selected by the boolean `mask`.

    detail=False : returns an array (n_subjects,) of balanced accuracies.
    detail=True  : returns a list of dicts, one per subject, with 'subject', 'ba',
                   'accuracy', 'sensitivity' and 'specificity' (per class, mean over
                   splits), 'confusion_matrix' (summed over splits) and 'fit_time'
                   (seconds per fit + predict, mean over splits).
    """
    mask = np.asarray(mask, dtype=bool)
    rows = []
    for s in subjects:
        per_split = []
        for X_tr, y_tr, X_te, y_te in splits[s]:
            t0 = time.perf_counter()
            pred = fit_predict(classifier, params, X_tr[:, mask], y_tr, X_te[:, mask])
            m = compute_metrics(y_te, pred, n_classes)
            m["fit_time"] = time.perf_counter() - t0
            per_split.append(m)
        if not detail:
            rows.append(np.mean([m["balanced_accuracy"] for m in per_split]))
            continue
        rows.append({
            "subject": s,
            "ba": float(np.mean([m["balanced_accuracy"] for m in per_split])),
            "accuracy": float(np.mean([m["accuracy"] for m in per_split])),
            "sensitivity": np.mean([m["sensitivity"] for m in per_split], axis=0),
            "specificity": np.mean([m["specificity"] for m in per_split], axis=0),
            "confusion_matrix": np.sum([m["confusion_matrix"] for m in per_split], axis=0),
            "fit_time": float(np.mean([m["fit_time"] for m in per_split])),
        })
    return rows if detail else np.array(rows)
