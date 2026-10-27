"""Per-dataset preparation for the experiments: load a dataset with dataloader.py,
compute its feature matrix with features.py and build the per-subject train/test splits.

Every dataset has one prepare function, registered by name in DATASETS, returning
  feature_names  list of str, absolute-power features first, then relative
  splits         {subject: [(X_train, y_train, X_test, y_test), ...]}
  n_classes, regions, bands
"""
import numpy as np
import pandas as pd

from dataloader import CONDITIONS, EPOCH_SAMPLES, SUBJECTS, load_neuroergonomics_data
from features import BANDS, REGIONS, band_power, compute_psd, workload_features


def prepare_neuroergonomics(subjects=SUBJECTS):
    """MATB-II easy/medium/difficult, sessions 1-2. Features: log absolute and
    relative band power for 5 regions x 5 bands, z-scored per subject-session.
    Splits: train session 1 -> test session 2, and 2 -> 1."""
    rows, bps = [], []
    for subject in subjects:
        for session in (1, 2):
            data = load_neuroergonomics_data(subject, session, conditions=list(CONDITIONS),
                                             dtype=np.float64)
            for condition, ts in data["time_series"].items():
                epochs = ts.reshape(ts.shape[0], -1, EPOCH_SAMPLES).transpose(1, 0, 2)
                freqs, psd = compute_psd(epochs)
                bps.append(np.log10(band_power(psd, freqs)).astype(np.float32))
                rows.append(pd.DataFrame({
                    "subject": subject, "session": session, "condition": condition,
                    "label": CONDITIONS[condition], "epoch": np.arange(len(epochs)),
                }))
    meta = pd.concat(rows, ignore_index=True)
    meta, features = workload_features({"bp": np.concatenate(bps), "meta": meta})

    by_session = {key: (features.loc[idx].to_numpy(), meta.loc[idx, "label"].to_numpy())
                  for key, idx in meta.groupby(["subject", "session"]).groups.items()}
    splits = {s: [(*by_session[(s, 1)], *by_session[(s, 2)]),
                  (*by_session[(s, 2)], *by_session[(s, 1)])] for s in subjects}
    return {"feature_names": list(features.columns), "splits": splits,
            "n_classes": len(CONDITIONS), "regions": REGIONS, "bands": BANDS}


DATASETS = {
    "neuroergonomics": prepare_neuroergonomics,
}
