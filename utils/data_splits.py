"""Cross-subject train/test splits for a prepare() result (utils.data_preparation).

Two cross-subject schemes, both holding whole subjects out (plus within_splits, one
subject's first half -> second half and back, for the within-subject reference):
  LOSO  leave-one-subject-out: one fold per subject, trained on all the others.
        Most training data per fold; the standard for small numbers of subjects.
  LSSO  leave-several-subjects-out: subjects shuffled (seeded) and dealt into k groups,
        each held out once. Fewer fits (cheaper NSGA-II fitness), lower variance with
        many subjects, and a test of generalisation from less training data.

Why cross-subject rather than within-subject (build_splits, first half -> second half):
  - session/day effects (cap placement, impedance, arousal) differ in direction between
    people, so a classifier trained on other people can only use changes shared across
    subjects -- what a learning effect should look like;
  - train and test never come from the same recording, so slow drift and noise shared
    within a recording cannot leak;
  - the held-out person needs no labelled calibration session.
Caveat: prepare() z-scores features per subject on all of that subject's epochs (no
labels), so the held-out subject's own unlabelled data is used for its normalisation.

Output, as before: {key: [(X_train, y_train, X_test, y_test)]}, one split per key, so
utils.evaluation.score_splits works unchanged (one balanced accuracy per key). Outlier-
flagged epochs (data["flags"]) are dropped from the training side only; rows with
label < 0 (sessions without a class) are left out of both sides.

    from utils.data_preparation import prepare_cog_bci
    from utils.data_splits import loso_splits, lsso_splits, lsso_folds
    d = prepare_cog_bci([1, 2, 3])
    splits = loso_splits(d)                 # {1: [...], 2: [...], 3: [...]}
    splits = lsso_splits(d, n_folds=2)      # {0: [...], 1: [...]}
    lsso_folds(d["subjects"], n_folds=2)    # which subjects each LSSO fold holds out
"""
import numpy as np


def loso_folds(subjects):
    """[(train_subjects, test_subjects), ...]: one fold per subject, held out alone."""
    subjects = list(subjects)
    if len(subjects) < 2:
        raise ValueError(f"LOSO needs at least 2 subjects, got {subjects}")
    return [([s for s in subjects if s != held], [held]) for held in subjects]


def lsso_folds(subjects, n_folds=5, seed=0):
    """[(train_subjects, test_subjects), ...]: subjects shuffled with `seed` and dealt
    into n_folds near-equal groups, each held out once (2 <= n_folds <= n subjects).
    Deterministic for a given subject list, n_folds and seed."""
    subjects = sorted(subjects)
    if not 2 <= n_folds <= len(subjects):
        raise ValueError(f"n_folds must be between 2 and the number of subjects "
                         f"({len(subjects)}), got {n_folds}")
    order = np.random.default_rng(seed).permutation(len(subjects))
    groups = [sorted(subjects[i] for i in g) for g in np.array_split(order, n_folds)]
    return [([s for s in subjects if s not in held], held) for held in groups]


def subject_splits(data, folds, keys=None, as_indices=False):
    """Train/test splits of a prepare() result for the given folds.

    folds : [(train_subjects, test_subjects), ...] (loso_folds / lsso_folds).
    keys  : one key per fold (default 0..n-1).
    as_indices : False -> {key: [(X_train, y_train, X_test, y_test)]};
                 True  -> {key: [(train_idx, test_idx)]}, row positions into
                 data["features"] (no copies; score with
                 utils.evaluation.score_index_splits).
    Train = epochs of the training subjects minus the flagged ones; test = all epochs of
    the held-out subjects.
    """
    meta, flags = data["meta"], np.asarray(data["flags"], dtype=bool)
    X_all = data["features"].to_numpy()
    y_all = meta["label"].to_numpy()
    subj = meta["subject"].to_numpy()
    labelled = y_all >= 0
    known = set(np.unique(subj).tolist())
    keys = list(range(len(folds))) if keys is None else list(keys)
    if len(keys) != len(folds):
        raise ValueError(f"{len(keys)} keys for {len(folds)} folds")

    splits = {}
    for key, (train_subjects, test_subjects) in zip(keys, folds):
        unknown = (set(train_subjects) | set(test_subjects)) - known
        if unknown:
            raise ValueError(f"fold {key}: subjects {sorted(unknown)} are not in the data")
        overlap = set(train_subjects) & set(test_subjects)
        if overlap:
            raise ValueError(f"fold {key}: subjects {sorted(overlap)} in both train and test")
        train = np.isin(subj, list(train_subjects)) & labelled & ~flags
        test = np.isin(subj, list(test_subjects)) & labelled
        missing = set(np.unique(y_all[test])) - set(np.unique(y_all[train]))
        if missing:
            raise ValueError(f"fold {key}: classes {sorted(missing)} are in the test set "
                             "but not in the training set")
        if as_indices:
            splits[key] = [(np.flatnonzero(train), np.flatnonzero(test))]
        else:
            splits[key] = [(X_all[train], y_all[train], X_all[test], y_all[test])]
    return splits


def loso_splits(data, subjects=None, as_indices=False):
    """Leave-one-subject-out splits of a prepare() result, keyed by the held-out subject
    (so score_splits gives one balanced accuracy per held-out subject).
    subjects : restrict to these subjects (default data["subjects"])."""
    subjects = list(data["subjects"] if subjects is None else subjects)
    return subject_splits(data, loso_folds(subjects), keys=subjects, as_indices=as_indices)


def lsso_splits(data, n_folds=5, subjects=None, seed=0, as_indices=False):
    """Leave-several-subjects-out splits of a prepare() result, keyed by fold index
    (0..n_folds-1). lsso_folds(subjects, n_folds, seed) tells which subjects each fold
    holds out. subjects : restrict to these subjects (default data["subjects"])."""
    subjects = list(data["subjects"] if subjects is None else subjects)
    return subject_splits(data, lsso_folds(subjects, n_folds, seed), as_indices=as_indices)


def within_splits(data, subject, split_col="half"):
    """Within-subject train/validation splits of one subject, as row indices:
    {0: [(train_idx, val_idx)], 1: [...]} = split_col 1 -> 2 and 2 -> 1 (for cog_bci,
    the first / second half in time of every run, so both classes are on both sides).
    Train drops the outlier-flagged epochs; rows with label < 0 are left out of both."""
    meta, flags = data["meta"], np.asarray(data["flags"], dtype=bool)
    y = meta["label"].to_numpy()
    part = meta[split_col].to_numpy()
    rows = (meta["subject"].to_numpy() == subject) & (y >= 0)
    splits = {}
    for key, (a, b) in enumerate([(1, 2), (2, 1)]):
        train = np.flatnonzero(rows & (part == a) & ~flags)
        val = np.flatnonzero(rows & (part == b))
        missing = set(np.unique(y[val])) - set(np.unique(y[train]))
        if len(val) == 0 or missing:
            raise ValueError(f"subject {subject}: {split_col} {a} -> {b} has no validation rows "
                             f"or classes {sorted(missing)} missing from training")
        splits[key] = [(train, val)]
    return splits
