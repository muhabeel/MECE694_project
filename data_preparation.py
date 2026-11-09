"""Per-dataset preparation for the experiments: load a dataset with dataloader.py,
preprocess it into 2 s EEG epochs (plus optional extra per-epoch features), compute
the feature matrix with features.py and build the per-subject train/test splits.

Every dataset is described in DATASET_SPECS by an epoch source (a generator over
subjects, see neuroergonomics_epochs) and how its splits are formed. prepare(name)
turns any of them into
  feature_names   list of str: abs_* EEG features, rel_* EEG features, then extras
  splits          {subject: [(X_train, y_train, X_test, y_test), ...]}
  n_classes, class_names, regions, bands
  meta, features  one row per epoch (DataFrames, same index)
  flags           (n_epochs,) bool, epochs flagged as outliers (all False if none)
  outlier_report  DataFrame, flagged epochs per subject-session (None if no detection)
DATASETS maps each name to a prepare function, as used by experiments/run_nsga2.py.

Outlier removal (`outliers=`) only ever drops epochs from the TRAINING side of a
split; every test set keeps all its epochs, so results are comparable across tracks.
"""
from functools import partial

import numpy as np
import pandas as pd

import dataloader as dl
from features import (BANDS, REGIONS, band_power, compute_psd, ecg_epoch_features,
                      gsr_epoch_features, ppg_epoch_features, workload_features)
from preprocessing import (bandpass_filter, find_bad_channels, knn_outliers, mahalanobis_outliers,
                           notch_filter, outliers_per_group, rereference, resample)

FEATURE_SFREQ = 250.0                 # every source delivers EEG epochs at this rate
EPOCH_SAMPLES = dl.EPOCH_SAMPLES      # 2 s at FEATURE_SFREQ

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
    """log10 band power (n_epochs, n_channels, n_bands) of epochs (n_epochs, n_channels,
    n_times) sampled at FEATURE_SFREQ."""
    freqs, psd = compute_psd(epochs, FEATURE_SFREQ)
    return np.log10(band_power(psd, freqs)).astype(np.float32)


def build_splits(features, meta, flags, subjects, split_col="session"):
    """Per-subject splits: train on split_col == 1 -> test on 2, and 2 -> 1
    (sessions for MATB, halves of each condition for smartphone_interaction).
    Flagged epochs are dropped from the training part only; test parts keep every epoch."""
    parts = meta.groupby(["subject", split_col]).groups

    def part_data(key, train):
        idx = parts[key]
        if train:
            idx = idx[~flags[idx]]
        return features.loc[idx].to_numpy(), meta.loc[idx, "label"].to_numpy()

    return {s: [(*part_data((s, 1), True), *part_data((s, 2), False)),
                (*part_data((s, 2), True), *part_data((s, 1), False))] for s in subjects}


# --------------------------------------------------------------------------- #
# Epoch sources. Each yields, per subject (and session), a dict with
#   meta      DataFrame: subject, session, condition, label, epoch (+ split columns)
#   epochs    (n, n_channels, EPOCH_SAMPLES) EEG at FEATURE_SFREQ, µV
#   channels  channel names of the epochs' channel axis
#   bad       channel indices to leave out of the region averages
#   extra     DataFrame of extra per-epoch features aligned with meta, or None
# --------------------------------------------------------------------------- #
def neuroergonomics_epochs(subjects):
    """MATB-II easy/medium/difficult, sessions 1-2, already preprocessed (250 Hz)."""
    for subject in subjects:
        for session in (1, 2):
            data = dl.load_neuroergonomics_data(subject, session, conditions=list(dl.CONDITIONS),
                                                dtype=np.float64)
            rows, epochs = [], []
            for condition, ts in data["time_series"].items():
                e = ts.reshape(ts.shape[0], -1, EPOCH_SAMPLES).transpose(1, 0, 2)
                epochs.append(e)
                rows.append(pd.DataFrame({"subject": subject, "session": session,
                                          "condition": condition, "label": dl.CONDITIONS[condition],
                                          "epoch": np.arange(len(e))}))
            yield {"meta": pd.concat(rows, ignore_index=True), "epochs": np.concatenate(epochs),
                   "channels": dl.CHANNELS, "bad": [], "extra": None}


SMARTPHONE_LABELS = {"smartphone_use": 0, "video_viewing": 1}
SMARTPHONE_SUBJECTS = list(range(1, 24))


def smartphone_epochs(subjects, physio=True):
    """smartphone_interaction: raw 1000 Hz EEG preprocessed to match MATB, plus GSR/PPG.

    EEG: 50 Hz notch, 1-40 Hz band-pass, bad channels found per subject (variance
    outliers, excluding the flat online reference Cz), average reference over the good
    channels (Cz included as zero), resampling to 250 Hz, 2 s non-overlapping epochs.
    Each condition is split into halves (column 'half', 1 = first) for the train/test
    splits. GSR / PPG features are computed per half on the raw 1000 Hz signals
    (windows never cross a half), missing values filled with the subject's median.
    """
    sfreq = dl.SMARTPHONE_SFREQ
    for subject in subjects:
        data = dl.load_smartphone_interaction(subject, dtype=np.float64)
        names = data["electrode"]
        eeg = [i for i, n in names.items() if n.startswith("EEG_")]
        channels = [names[i][4:] for i in eeg]
        cz = channels.index("Cz")
        gsr = next(i for i, n in names.items() if n.startswith("GSR_"))
        ppg = next(i for i, n in names.items() if n.startswith("PPG_"))

        filtered = {c: bandpass_filter(notch_filter(ts[eeg], sfreq, 50.0, harmonics=False), sfreq, 1.0, 40.0)
                    for c, ts in data["time_series"].items()}
        others = [i for i in range(len(channels)) if i != cz]
        bad = [others[i] for i in find_bad_channels(
            np.concatenate([x[others] for x in filtered.values()], axis=1))]
        reference = [i for i in range(len(channels)) if i not in bad]          # includes Cz (zero)

        rows, epochs, extra = [], [], []
        for condition, x in filtered.items():
            x = resample(rereference(x, ref=reference), sfreq, FEATURE_SFREQ)
            n = x.shape[-1] // EPOCH_SAMPLES
            epochs.append(x[:, :n * EPOCH_SAMPLES].reshape(len(channels), n, EPOCH_SAMPLES).transpose(1, 0, 2))
            half = np.where(np.arange(n) < n // 2, 1, 2)
            rows.append(pd.DataFrame({"subject": subject, "session": 1, "condition": condition,
                                      "label": SMARTPHONE_LABELS[condition], "epoch": np.arange(n),
                                      "half": half}))
            if physio:
                raw = data["time_series"][condition]
                per_epoch = int(round(2.0 * sfreq))
                for h in (1, 2):
                    n_h = int((half == h).sum())
                    first = 0 if h == 1 else n // 2
                    seg = slice(first * per_epoch, (first + n_h) * per_epoch)
                    extra.append(pd.concat([gsr_epoch_features(raw[gsr, seg], sfreq, n_h),
                                            ppg_epoch_features(raw[ppg, seg], sfreq, n_h)], axis=1))
        extra = pd.concat(extra, ignore_index=True) if physio else None
        if extra is not None:
            extra = extra.fillna(extra.median()).fillna(0.0)   # 0: feature missing for the whole subject
        yield {"meta": pd.concat(rows, ignore_index=True), "epochs": np.concatenate(epochs),
               "channels": channels, "bad": bad, "extra": extra}


COGBCI_LABELS = {1: 0, 3: 1}           # session 1 = novice, session 3 = proficient; others -1


def cog_bci_epochs(subjects, sessions=(1, 3), physio=True):
    """cog_bci: MATB easy/medium/difficult in sessions 1 and 3 (a week of practice apart),
    raw 500 Hz EEG + ECG preprocessed to match MATB-II.

    EEG, per recording: 50 Hz notch, 1-40 Hz band-pass, resampling to 250 Hz. Bad
    channels are found per session (variance outliers) and their union over the
    subject's sessions is left out of the region averages, so every session uses the
    same channels (a channel lost in one session only must not look like a class
    difference). Average reference over the good channels, 2 s non-overlapping epochs.
    Each MATB run is split into halves (column 'half', 1 = first) for the train/test
    splits. label = COGBCI_LABELS[session] (-1 for sessions without a label, e.g. 2).
    meta column 'tracking_error' = mean joystick-tracking error (hypot of the logged
    target offset) within the epoch: a performance measure for validating the labels,
    never a feature. ECG features (heart rate, RMSSD) are computed per half on the raw
    500 Hz ECG (windows never cross a half), missing values filled with the subject's median.
    """
    sfreq = dl.COGBCI_SFREQ
    n_eeg = len(dl.COGBCI_CHANNELS)
    per_epoch = int(round(2.0 * sfreq))             # 2 s at the raw rate
    for subject in subjects:
        runs, bad = {}, set()
        for session in sessions:
            data = dl.load_cog_bci(subject, session, dtype=np.float64)
            for condition, ts in data["time_series"].items():
                eeg = bandpass_filter(notch_filter(ts[:n_eeg], sfreq, 50.0, harmonics=False), sfreq, 1.0, 40.0)
                runs[session, condition] = (resample(eeg, sfreq, FEATURE_SFREQ), ts[n_eeg],
                                            data["tracking"][condition])
            bad |= set(find_bad_channels(np.concatenate(
                [runs[session, c][0] for c in data["time_series"]], axis=1)).tolist())
        bad = sorted(bad)
        reference = [i for i in range(n_eeg) if i not in bad]

        rows, epochs, extra = [], [], []
        for (session, condition), (x, ecg, track) in runs.items():
            x = rereference(x, ref=reference)
            n = x.shape[-1] // EPOCH_SAMPLES
            epochs.append(x[:, :n * EPOCH_SAMPLES].reshape(n_eeg, n, EPOCH_SAMPLES).transpose(1, 0, 2))
            half = np.where(np.arange(n) < n // 2, 1, 2)
            k = (track["time"].to_numpy() // 2.0).astype(int)          # epoch of each tracking sample
            err = pd.Series(np.hypot(track["x"], track["y"]).to_numpy())[k < n].groupby(k[k < n]).mean()
            rows.append(pd.DataFrame({"subject": subject, "session": session,
                                      "condition": dl.COGBCI_LEVELS[condition],
                                      "label": COGBCI_LABELS.get(session, -1), "epoch": np.arange(n),
                                      "half": half,
                                      "tracking_error": err.reindex(np.arange(n)).to_numpy()}))
            if physio:
                for h in (1, 2):
                    n_h = int((half == h).sum())
                    first = 0 if h == 1 else n // 2
                    extra.append(ecg_epoch_features(ecg[first * per_epoch:(first + n_h) * per_epoch],
                                                    sfreq, n_h))
        extra = pd.concat(extra, ignore_index=True) if physio else None
        if extra is not None:
            extra = extra.fillna(extra.median()).fillna(0.0)
        yield {"meta": pd.concat(rows, ignore_index=True), "epochs": np.concatenate(epochs),
               "channels": dl.COGBCI_CHANNELS, "bad": bad, "extra": extra}


DATASET_SPECS = {
    "neuroergonomics": {"epochs": neuroergonomics_epochs, "subjects": dl.SUBJECTS,
                        "class_names": dict(dl.CONDITION_NAMES), "split_col": "session"},
    "smartphone_interaction": {"epochs": smartphone_epochs, "subjects": SMARTPHONE_SUBJECTS,
                               "class_names": {0: "smartphone use", 1: "video viewing"},
                               "split_col": "half"},
    # classes are sessions, so features are z-scored per subject, not per session
    "cog_bci": {"epochs": cog_bci_epochs, "subjects": dl.cog_bci_subjects(),
                "class_names": {0: "novice (S1)", 1: "proficient (S3)"},
                "split_col": "half", "zscore_by": ("subject",)},
}


def prepare(dataset, subjects=None, outliers=None, detector_kwargs=None, verbose=False):
    """Load, preprocess and featurise a dataset from DATASET_SPECS (see module docstring).

    outliers : None (keep every epoch), 'mahalanobis' or 'knn'. Flagged epochs are
    removed from the training part of each split only."""
    spec = DATASET_SPECS[dataset]
    subjects = list(spec["subjects"] if subjects is None else subjects)
    metas, bps, extras, bad_channels, channels = [], [], [], {}, None
    for item in spec["epochs"](subjects):
        bp = log_band_power(item["epochs"])
        if item["bad"]:
            bp[:, item["bad"], :] = np.nan                     # skipped in the region averages
        channels = item["channels"]
        metas.append(item["meta"]); bps.append(bp); extras.append(item["extra"])
        sessions = sorted(item["meta"]["session"].unique())     # cog_bci: one item = all sessions
        key = (item["meta"]["subject"].iloc[0],
               sessions[0] if len(sessions) == 1 else "+".join(map(str, sessions)))
        bad_channels[key] = [channels[i] for i in item["bad"]]
        if verbose:
            print(f"  {dataset} subject {key[0]} session {key[1]}: {len(bp)} epochs"
                  + (f", bad channels {bad_channels[key]}" if item["bad"] else ""), flush=True)
    meta = pd.concat(metas, ignore_index=True)
    extra = None if extras[0] is None else pd.concat(extras, ignore_index=True)
    meta, features = workload_features({"bp": np.concatenate(bps), "meta": meta},
                                       channels=channels, extra=extra,
                                       zscore_by=spec.get("zscore_by", ("subject", "session")))
    flags, report = detect_outliers(features, meta, outliers, detector_kwargs)
    return {"feature_names": list(features.columns),
            "splits": build_splits(features, meta, flags, subjects, spec["split_col"]),
            "n_classes": len(spec["class_names"]), "class_names": spec["class_names"],
            "regions": REGIONS, "bands": BANDS, "split_col": spec["split_col"],
            "meta": meta, "features": features, "flags": flags, "outlier_report": report,
            "bad_channels": bad_channels}


def prepare_neuroergonomics(subjects=dl.SUBJECTS, outliers=None, detector_kwargs=None):
    """MATB-II easy/medium/difficult, sessions 1-2: 50 region x band EEG features,
    z-scored per subject-session; splits session 1 -> 2 and 2 -> 1."""
    return prepare("neuroergonomics", subjects, outliers, detector_kwargs)


def prepare_smartphone_interaction(subjects=SMARTPHONE_SUBJECTS, outliers=None, detector_kwargs=None):
    """smartphone_interaction phone use vs video viewing, within subject: 50 region x
    band EEG features + 4 GSR/PPG features, z-scored per subject; splits first half
    of each condition -> second half, and second -> first."""
    return prepare("smartphone_interaction", subjects, outliers, detector_kwargs)


def prepare_cog_bci(subjects=None, outliers=None, detector_kwargs=None):
    """cog_bci novice (session 1) vs proficient (session 3), within subject: 50 region x
    band EEG features + 2 ECG features, z-scored per subject; splits first half of each
    MATB run -> second half, and second -> first. Subjects default to those on disk."""
    return prepare("cog_bci", subjects, outliers, detector_kwargs)


DATASETS = {
    "neuroergonomics": prepare_neuroergonomics,
    "smartphone_interaction": prepare_smartphone_interaction,
    "cog_bci": prepare_cog_bci,
}
