"""Train/test scoring of a classifier on a feature subset, shared by NSGA-II
(experiments/run_nsga2.py) and the classifier benchmark
(experiments/benchmark_classifiers.py).

splits: {key: [(X_train, y_train, X_test, y_test), ...]}, one balanced accuracy per key.
Cross-subject: utils.data_splits.loso_splits (key = held-out subject) / lsso_splits
(key = fold). Old within-subject scheme: utils.data_preparation.build_splits.
"""
import time

import numpy as np

from utils.classifiers import fit_predict
from utils.metrics import compute_metrics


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


def score_index_splits(X, y, splits, keys, mask, classifier="lda", params=None, n_classes=3):
    """Balanced accuracy per key for index splits {key: [(train_idx, test_idx), ...]}
    (utils.data_splits with as_indices=True), slicing the one shared X / y on the fly.
    Same numbers as score_splits on the equivalent array splits."""
    mask = np.asarray(mask, dtype=bool)
    out = []
    for key in keys:
        bas = []
        for tr, te in splits[key]:
            pred = fit_predict(classifier, params, X[tr][:, mask], y[tr], X[te][:, mask])
            bas.append(compute_metrics(y[te], pred, n_classes)["balanced_accuracy"])
        out.append(np.mean(bas))
    return np.array(out)
