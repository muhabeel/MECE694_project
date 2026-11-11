"""Evaluation metrics: classification metrics and the 2-D hypervolume indicator
for Pareto fronts. NumPy only."""
import numpy as np

from utils.algorithms import fast_non_dominated_sort


# --------------------------------------------------------------------------- #
# Classification
# --------------------------------------------------------------------------- #
def confusion_matrix(y_true, y_pred, n_classes):
    cm = np.zeros((n_classes, n_classes), dtype=int)
    np.add.at(cm, (y_true, y_pred), 1)
    return cm


def compute_metrics(y_true, y_pred, n_classes=3):
    """Accuracy, per-class one-vs-rest sensitivity/specificity, balanced accuracy."""
    cm = confusion_matrix(y_true, y_pred, n_classes)
    tp = np.diag(cm)
    fn = cm.sum(1) - tp
    fp = cm.sum(0) - tp
    tn = cm.sum() - tp - fn - fp
    sens = tp / np.maximum(tp + fn, 1)
    spec = tn / np.maximum(tn + fp, 1)
    return {
        "accuracy": tp.sum() / cm.sum(),
        "balanced_accuracy": sens.mean(),
        "sensitivity": sens,
        "specificity": spec,
        "confusion_matrix": cm,
    }


def balanced_accuracy(y_true, y_pred, n_classes=3):
    return compute_metrics(y_true, y_pred, n_classes)["balanced_accuracy"]


# --------------------------------------------------------------------------- #
# Multi-objective optimisation
# --------------------------------------------------------------------------- #
def hypervolume_2d(F, ref):
    """Area dominated by the non-dominated points of F (minimisation) up to ref."""
    P = F[np.all(F < ref, axis=1)]
    if not len(P):
        return 0.0
    P = P[fast_non_dominated_sort(P)[0]]
    P = P[np.argsort(P[:, 0])]
    hv, prev_y = 0.0, ref[1]
    for x, y in P:
        hv += (ref[0] - x) * (prev_y - y)
        prev_y = y
    return hv
