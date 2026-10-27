"""Per-dataset preparation for the experiments: load a dataset with dataloader.py,
compute its feature matrix with features.py and build the per-subject train/test splits.

Every dataset has one prepare function, registered by name in DATASETS, returning
  feature_names   list of str, absolute-power features first, then relative
  splits          {subject: [(X_train, y_train, X_test, y_test), ...]}
  n_classes, regions, bands
  meta, features  one row per epoch (DataFrames, same index)
  flags           (n_epochs,) bool, epochs flagged as outliers (all False if none)
  outlier_report  DataFrame, flagged epochs per subject-session (None if no detection)

Outlier removal (`outliers=`) only ever drops epochs from the TRAINING side of a
split; every test set keeps all its epochs, so results are comparable across tracks.
"""
import numpy as np
import pandas as pd

from dataloader import CONDITIONS, EPOCH_SAMPLES, SUBJECTS, load_neuroergonomics_data
from features import BANDS, REGIONS, band_power, compute_psd, workload_features
from preprocessing import knn_outliers, mahalanobis_outliers, outliers_per_group

# Outlier detectors and their default settings: both reject ~5% of each subject-session.
DETECTORS = {
    "mahalanobis": (mahalanobis_outliers, {"alpha": 0.05, "reference": "beta"}),
    "knn": (knn_outliers, {"k": 5, "quantile": 0.95}),
}


def detect_outliers(features, meta, outliers=None, detector_kwargs=None):
    """Flag outlier epochs separately within each subject-session, without labels.

    outliers : None, or a key of DETECTORS. detector_kwargs override its defaults.
    Returns (flags, report): a bool mask aligned with the rows of `features`, and
    a per subject-session DataFrame of epoch and flagged counts (None if outliers is None).
    """
    if outliers is None:
        return np.zeros(len(meta), dtype=bool), None
    if outliers not in DETECTORS:
        raise ValueError(f"unknown outlier detector {outliers!r}; choose from {sorted(DETECTORS)}")
    detector, defaults = DETECTORS[outliers]
    flags = outliers_per_group(features.to_numpy(), meta[["subject", "session"]], detector,
                               **{**defaults, **(detector_kwargs or {})})

    flagged = meta.assign(flagged=flags)
    report = flagged.groupby(["subject", "session"]).agg(
        n_epochs=("flagged", "size"), n_flagged=("flagged", "sum"))
    report["pct_flagged"] = 100 * report.n_flagged / report.n_epochs
    per_condition = flagged[flags].groupby(["subject", "session", "condition"]).size()
    report = report.join(per_condition.unstack(fill_value=0).add_prefix("flagged_"))
    return flags, report.fillna(0).reset_index()


def log_band_power(epochs):
    """log10 band power (n_epochs, n_channels, n_bands) of epochs (n_epochs, n_channels, n_times)."""
    freqs, psd = compute_psd(epochs)
    return np.log10(band_power(psd, freqs)).astype(np.float32)


def build_splits(features, meta, flags, subjects):
    """Per-subject splits (train session 1 -> test 2, and 2 -> 1). Flagged epochs are
    dropped from the training session only; test sessions keep every epoch."""
    sessions = meta.groupby(["subject", "session"]).groups

    def session_data(key, train):
        idx = sessions[key]
        if train:
            idx = idx[~flags[idx]]
        return features.loc[idx].to_numpy(), meta.loc[idx, "label"].to_numpy()

    return {s: [(*session_data((s, 1), True), *session_data((s, 2), False)),
                (*session_data((s, 2), True), *session_data((s, 1), False))] for s in subjects}


def prepare_neuroergonomics(subjects=SUBJECTS, outliers=None, detector_kwargs=None):
    """MATB-II easy/medium/difficult, sessions 1-2. Features: log absolute and
    relative band power for 5 regions x 5 bands, z-scored per subject-session.
    Splits: train session 1 -> test session 2, and 2 -> 1.

    outliers : None (keep every epoch), 'mahalanobis' or 'knn'. Flagged epochs
    are removed from the training session of each split only."""
    rows, bps = [], []
    for subject in subjects:
        for session in (1, 2):
            data = load_neuroergonomics_data(subject, session, conditions=list(CONDITIONS),
                                             dtype=np.float64)
            for condition, ts in data["time_series"].items():
                epochs = ts.reshape(ts.shape[0], -1, EPOCH_SAMPLES).transpose(1, 0, 2)
                bps.append(log_band_power(epochs))
                rows.append(pd.DataFrame({
                    "subject": subject, "session": session, "condition": condition,
                    "label": CONDITIONS[condition], "epoch": np.arange(len(epochs)),
                }))
    meta = pd.concat(rows, ignore_index=True)
    meta, features = workload_features({"bp": np.concatenate(bps), "meta": meta})
    flags, report = detect_outliers(features, meta, outliers, detector_kwargs)
    return {"feature_names": list(features.columns),
            "splits": build_splits(features, meta, flags, subjects),
            "n_classes": len(CONDITIONS), "regions": REGIONS, "bands": BANDS,
            "meta": meta, "features": features, "flags": flags, "outlier_report": report}


DATASETS = {
    "neuroergonomics": prepare_neuroergonomics,
}
