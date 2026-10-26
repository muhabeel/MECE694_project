"""From-scratch algorithms for the project: NSGA-II for binary feature selection
(Deb et al., 2002) and classification metrics. NumPy only."""
import numpy as np


# --------------------------------------------------------------------------- #
# Metrics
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
# NSGA-II building blocks (all objectives are minimised)
# --------------------------------------------------------------------------- #
def dominates(a, b):
    return np.all(a <= b) and np.any(a < b)


def fast_non_dominated_sort(F):
    """F: (n, m) objective matrix. Returns a list of fronts (arrays of indices),
    front 0 being the non-dominated set."""
    n = len(F)
    # le[i, j]: i is no worse than j in every objective; lt[i, j]: strictly better in one
    le = np.all(F[:, None, :] <= F[None, :, :], axis=2)
    lt = np.any(F[:, None, :] < F[None, :, :], axis=2)
    dom = le & lt                                   # dom[i, j]: i dominates j
    n_dominated_by = dom.sum(0)                     # how many solutions dominate j
    fronts, current = [], np.flatnonzero(n_dominated_by == 0)
    while current.size:
        fronts.append(current)
        n_dominated_by = n_dominated_by - dom[current].sum(0)
        n_dominated_by[current] = -1                # mark as assigned
        current = np.flatnonzero(n_dominated_by == 0)
    return fronts


def crowding_distance(F):
    """Crowding distance of each solution within one front. Boundary points get inf."""
    n, m = F.shape
    d = np.zeros(n)
    if n <= 2:
        return np.full(n, np.inf)
    for k in range(m):
        order = np.argsort(F[:, k], kind="stable")
        span = F[order[-1], k] - F[order[0], k]
        d[order[0]] = d[order[-1]] = np.inf
        if span > 0:
            d[order[1:-1]] += (F[order[2:], k] - F[order[:-2], k]) / span
    return d


def rank_and_crowding(F):
    rank = np.empty(len(F), dtype=int)
    crowd = np.empty(len(F))
    for r, front in enumerate(fast_non_dominated_sort(F)):
        rank[front] = r
        crowd[front] = crowding_distance(F[front])
    return rank, crowd


def binary_tournament(rank, crowd, n, rng):
    """Crowded-comparison tournament: lower rank wins, ties broken by larger crowding."""
    a, b = rng.integers(len(rank), size=(2, n))
    a_wins = (rank[a] < rank[b]) | ((rank[a] == rank[b]) & (crowd[a] > crowd[b]))
    return np.where(a_wins, a, b)


def uniform_crossover(p1, p2, pc, rng):
    c1, c2 = p1.copy(), p2.copy()
    do = rng.random(len(p1)) < pc
    swap = (rng.random(p1.shape) < 0.5) & do[:, None]
    c1[swap], c2[swap] = p2[swap], p1[swap]
    return c1, c2


def bit_flip_mutation(X, pm, rng):
    return X ^ (rng.random(X.shape) < pm)


def repair_empty(X, rng):
    """A feature subset must contain at least one feature."""
    empty = ~X.any(1)
    X[empty, rng.integers(X.shape[1], size=empty.sum())] = True
    return X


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


# --------------------------------------------------------------------------- #
# NSGA-II main loop
# --------------------------------------------------------------------------- #
def nsga2(evaluate, n_bits, pop_size=100, n_gen=100, pc=0.9, pm=None,
          init_density=(0.05, 0.5), seed=0, map_fn=map, callback=None):
    """NSGA-II over binary chromosomes (feature masks).

    evaluate : mask (bool array, n_bits) -> tuple of objectives to minimise.
    map_fn   : map-like function used to evaluate a batch (e.g. Pool.map).
    init_density : each initial chromosome switches bits on with a probability drawn
                   uniformly from this range, so the first population spans many subset sizes.
    callback : called as callback(gen, X, F) after each generation.

    Returns (X, F, history): final population, its objectives and per-generation
    records of all evaluated (unique) solutions.
    """
    rng = np.random.default_rng(seed)
    pm = 1.0 / n_bits if pm is None else pm
    cache = {}

    def evaluate_batch(X):
        new = {x.tobytes(): x for x in X if x.tobytes() not in cache}
        for key, f in zip(new, map_fn(evaluate, list(new.values()))):
            cache[key] = np.asarray(f, dtype=float)
        return np.stack([cache[x.tobytes()] for x in X])

    def unique_rows(X):
        _, idx = np.unique(np.packbits(X, axis=1), axis=0, return_index=True)
        return X[np.sort(idx)]

    density = rng.uniform(*init_density, size=(pop_size, 1))
    X = repair_empty(rng.random((pop_size, n_bits)) < density, rng)
    F = evaluate_batch(X)
    history = [{"gen": 0, "X": X.copy(), "F": F.copy()}]
    if callback:
        callback(0, X, F)

    for gen in range(1, n_gen + 1):
        rank, crowd = rank_and_crowding(F)
        parents = binary_tournament(rank, crowd, pop_size, rng)
        p1, p2 = X[parents[0::2]], X[parents[1::2]]
        c1, c2 = uniform_crossover(p1, p2, pc, rng)
        children = repair_empty(bit_flip_mutation(np.vstack([c1, c2]), pm, rng), rng)

        # (mu + lambda) elitist survival on the merged, de-duplicated population
        merged = unique_rows(np.vstack([X, children]))
        Fm = evaluate_batch(merged)
        rank, crowd = rank_and_crowding(Fm)
        order = np.lexsort((-crowd, rank))[:pop_size]
        X, F = merged[order], Fm[order]

        history.append({"gen": gen, "X": X.copy(), "F": F.copy()})
        if callback:
            callback(gen, X, F)

    return X, F, history
