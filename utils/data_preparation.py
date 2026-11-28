"""Per-dataset preparation for the experiments: load a dataset with utils/dataloader.py,
preprocess it into 2 s EEG epochs (plus optional extra per-epoch features), compute
the feature matrix with utils/features.py. Train/test splits are NOT built here: the
validation scheme (cross-subject LOSO / leave-several-subjects-out) is still to be
decided; build_splits (the old within-subject scheme) is kept but no longer called.

Every dataset is described in DATASET_SPECS by an epoch source (a generator over
subjects, see neuroergonomics_epochs) and its labels/grouping. prepare(name) turns any
of them into
  feature_names   list of str: abs_* EEG features, rel_* EEG features, then extras
  n_classes, class_names, regions, bands
  subjects        the subjects prepared
  split_col       the within-subject grouping column of meta ('session' or 'half')
  meta, features  one row per epoch (DataFrames, same index)
  flags           (n_epochs,) bool, epochs flagged as outliers (all False if none)
  outlier_report  DataFrame, flagged epochs per subject-session (None if no detection)
DATASETS maps each name to a prepare function, as used by experiments/run_nsga2.py.
prepare_cog_bci also selects the task (MATB or PVT), the MATB levels and the sessions
(= classes); prepare passes such options to the epochs function via epoch_kwargs.

Outlier detection (`outliers=`) only flags epochs (`flags`); nothing is dropped here.
The intent is to drop flagged epochs from the training side of a split only, so every
test set keeps all its epochs.
"""
from functools import partial

import numpy as np
import pandas as pd

from utils import dataloader as dl
from utils.features import (BANDS, REGIONS, band_power, compute_psd, ecg_epoch_features,
                      gsr_epoch_features, ppg_epoch_features, workload_features)
from utils.preprocessing import (bandpass_filter, find_bad_channels, knn_outliers, mahalanobis_outliers,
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

    outliers : None, a key of DETECTORS, or 'both' (an epoch is flagged if any detector
        flags it: the union). detector_kwargs override the defaults; with 'both' it is
        keyed by detector name, e.g. {"knn": {"k": 10}}.
    Returns (flags, report): a bool mask aligned with the rows of `features`, and
    a per subject-session DataFrame of epoch and flagged counts (None if outliers is None).
    With 'both' the report also has n_flagged_<detector> for each detector.
    """
    if outliers is None:
        return np.zeros(len(meta), dtype=bool), None
    if outliers != "both" and outliers not in DETECTORS:
        raise ValueError(f"unknown outlier detector {outliers!r}; choose from {sorted(DETECTORS) + ['both']}")
    names = sorted(DETECTORS) if outliers == "both" else [outliers]
    per_detector = {}
    for name in names:
        detector, defaults = DETECTORS[name]
        overrides = (detector_kwargs or {}).get(name, {}) if outliers == "both" else (detector_kwargs or {})
        per_detector[name] = outliers_per_group(features.to_numpy(), meta[["subject", "session"]],
                                                detector, **{**defaults, **overrides})
    flags = np.logical_or.reduce(list(per_detector.values()))

    flagged = meta.assign(flagged=flags)
    report = flagged.groupby(["subject", "session"]).agg(
        n_epochs=("flagged", "size"), n_flagged=("flagged", "sum"))
    if outliers == "both":
        for name, f in per_detector.items():
            report[f"n_flagged_{name}"] = meta.assign(f=f).groupby(["subject", "session"]).f.sum()
    report["pct_flagged"] = 100 * report.n_flagged / report.n_epochs
    per_condition = flagged[flags].groupby(["subject", "session", "condition"]).size()
    report = report.join(per_condition.unstack(fill_value=0).add_prefix("flagged_"))
    return flags, report.fillna(0).reset_index()


def empty_regions(channels, bad):
    """Regions of features.REGIONS whose channels are all bad (indices `bad` into
    `channels`): their region features would be NaN, so prepare() excludes the subject."""
    bad_names = {channels[i] for i in bad}
    return [region for region, chs in REGIONS.items() if all(c in bad_names for c in chs)]


def log_band_power(epochs):
    """log10 band power (n_epochs, n_channels, n_bands) of epochs (n_epochs, n_channels,
    n_times) sampled at FEATURE_SFREQ."""
    freqs, psd = compute_psd(epochs, FEATURE_SFREQ)
    return np.log10(band_power(psd, freqs)).astype(np.float32)


def build_splits(features, meta, flags, subjects, split_col="session"):
    """Per-subject splits: train on split_col == 1 -> test on 2, and 2 -> 1
    (sessions for MATB, halves of each condition for smartphone_interaction).
    Flagged epochs are dropped from the training part only; test parts keep every epoch.
    No longer called by prepare (kept for experiments/compare_outliers.py)."""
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
# Per-task behaviour summarised per epoch: trials column giving the event time within the
# run (s), the value averaged per epoch, and the meta columns (value, binned level) + cutoffs.
_COGBCI_BEHAVIOUR = {
    "matb": ("run_time", "error", "tracking_error", "tracking_accuracy_level",
             dl.COGBCI_TRACKING_CUTOFFS),
    "pvt": ("stimulus", "rt", "reaction_time", "reaction_speed_level", dl.COGBCI_PVT_CUTOFFS),
}


def _epoch_mean(times, values, n, epoch_s=2.0):
    """Mean of the values whose event time (s) falls in each of n consecutive epochs (NaN
    for epochs without an event)."""
    k = (np.asarray(times) // epoch_s).astype(int)
    keep = (k >= 0) & (k < n)
    return pd.Series(np.asarray(values)[keep]).groupby(k[keep]).mean().reindex(np.arange(n)).to_numpy()


def _epoch_count(times, n, epoch_s=2.0):
    """Number of events (times in s) in each of n consecutive epochs."""
    k = (np.asarray(times) // epoch_s).astype(int)
    return np.bincount(k[(k >= 0) & (k < n)], minlength=n)


def cog_bci_epochs(subjects, sessions=(1, 3), physio=True, task="matb", conditions=None,
                   stimulus_epochs_only=True, labels=None):
    """cog_bci: one task (task='matb': MATB easy/medium/difficult; task='pvt': psychomotor
    vigilance task) in sessions 1 and 3 (a week of practice apart), raw 500 Hz EEG + ECG
    preprocessed to match MATB-II. The PVT is not learned, so S1 vs S3 on the PVT is a
    control for the MATB novice/proficient classification (session vs learning effects).

    conditions : task='matb' only, the MATB levels to use, e.g. 'diff' or ['easy', 'diff']
        (see dl.load_cog_bci; default all three). Bad channels are then found on those
        levels only.
    labels : {session: label}; default COGBCI_LABELS (S1 = 0, S3 = 1). Sessions missing
        from it get label -1.
    stimulus_epochs_only : task='pvt' only. True (default): keep only the epochs in which a
        PVT stimulus appeared (~90 per session, one per trial), so every epoch has a
        reaction time. Halves and ECG features are computed on the full run first, so
        the kept epochs keep their place in time ('epoch' = index in the full run).

    EEG, per recording: 50 Hz notch, 1-40 Hz band-pass, resampling to 250 Hz. Bad
    channels are found per session (variance outliers) and their union over the
    subject's sessions is left out of the region averages, so every session uses the
    same channels (a channel lost in one session only must not look like a class
    difference). Average reference over the good channels, 2 s non-overlapping epochs.
    The loader joins the three MATB runs into one array; each run is sliced back out
    with its ``runs`` boundaries so filtering and epochs never cross a junction.
    Each run (each MATB level, or the PVT run, condition 'pvt') is split into halves
    (column 'half', 1 = first) for the train/test splits. label = labels[session]
    (-1 for sessions without a label, e.g. 2 with the default labels). Behaviour per epoch, in meta only (never
    features), for validating the labels:
      matb: 'tracking_error' = mean joystick-tracking error (hypot of the logged target
            offset) within the epoch, 'tracking_accuracy_level' = that error binned with
            dl.COGBCI_TRACKING_CUTOFFS (high / moderate / low);
      pvt:  'reaction_time' = mean RT of the stimuli shown in the epoch (NaN for the
            epochs without one, unless stimulus_epochs_only drops them),
            'reaction_speed_level' = binned with dl.COGBCI_PVT_CUTOFFS (a stimulus
            without a response counts as low). ECG features (heart rate, RMSSD) are computed per half on the raw
    500 Hz ECG (windows never cross a half), missing values filled with the subject's median.
    """
    if task == "pvt" and conditions is not None:
        raise ValueError("conditions only applies to task='matb' (the PVT has no levels)")
    time_col, value_col, value_name, level_name, cutoffs = _COGBCI_BEHAVIOUR[task]
    drop_empty = task == "pvt" and stimulus_epochs_only
    labels = COGBCI_LABELS if labels is None else labels
    sfreq = dl.COGBCI_SFREQ
    n_eeg = len(dl.COGBCI_CHANNELS)
    per_epoch = int(round(2.0 * sfreq))             # 2 s at the raw rate
    for subject in subjects:
        runs, bad = {}, set()
        for session in sessions:
            data = dl.load_cog_bci(subject, session, dtype=np.float64, task=task,
                                   conditions=conditions)
            trials = data["trials"]
            if task == "pvt":
                session_runs = {"pvt": (data["time_series"]["PVT"], trials)}
            else:
                joined = data["time_series"]["MATB"]
                session_runs = {level: (joined[:, start:stop], trials[trials["condition"] == level])
                                for level, (start, stop) in data["runs"].items()}
            for level, (ts, behaviour) in session_runs.items():
                eeg = bandpass_filter(notch_filter(ts[:n_eeg], sfreq, 50.0, harmonics=False), sfreq, 1.0, 40.0)
                runs[session, level] = (resample(eeg, sfreq, FEATURE_SFREQ), ts[n_eeg], behaviour)
            bad |= set(find_bad_channels(np.concatenate(
                [runs[session, level][0] for level in session_runs], axis=1)).tolist())
        bad = sorted(bad)
        reference = [i for i in range(n_eeg) if i not in bad]

        rows, epochs, extra, keep = [], [], [], []
        for (session, level), (x, ecg, behaviour) in runs.items():
            x = rereference(x, ref=reference)
            n = x.shape[-1] // EPOCH_SAMPLES
            epochs.append(x[:, :n * EPOCH_SAMPLES].reshape(n_eeg, n, EPOCH_SAMPLES).transpose(1, 0, 2))
            half = np.where(np.arange(n) < n // 2, 1, 2)
            value = _epoch_mean(behaviour[time_col], behaviour[value_col], n)
            has_event = _epoch_count(behaviour[time_col], n) > 0
            level_values = pd.Series(dl.performance_level(value, cutoffs))
            if task == "pvt":
                level_values[has_event & np.isnan(value)] = "low"        # no response = lapse
            keep.append(has_event if drop_empty else np.ones(n, dtype=bool))
            rows.append(pd.DataFrame({"subject": subject, "session": session, "condition": level,
                                      "label": labels.get(session, -1), "epoch": np.arange(n),
                                      "half": half, value_name: value,
                                      level_name: level_values}))
            if physio:
                for h in (1, 2):
                    n_h = int((half == h).sum())
                    first = 0 if h == 1 else n // 2
                    extra.append(ecg_epoch_features(ecg[first * per_epoch:(first + n_h) * per_epoch],
                                                    sfreq, n_h))
        keep = np.concatenate(keep)
        extra = pd.concat(extra, ignore_index=True) if physio else None
        if extra is not None:                         # median over the full runs, then drop
            extra = extra.fillna(extra.median()).fillna(0.0)[keep].reset_index(drop=True)
        yield {"meta": pd.concat(rows, ignore_index=True)[keep].reset_index(drop=True),
               "epochs": np.concatenate(epochs)[keep],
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
    # control: the same S1 vs S3 classification on the (unlearned) PVT
    "cog_bci_pvt": {"epochs": partial(cog_bci_epochs, task="pvt"), "subjects": dl.cog_bci_subjects(),
                    "class_names": {0: "week 1 (S1)", 1: "week 3 (S3)"},
                    "split_col": "half", "zscore_by": ("subject",)},
}


def prepare(dataset, subjects=None, outliers=None, detector_kwargs=None, verbose=False,
            epoch_kwargs=None, class_names=None):
    """Load, preprocess and featurise a dataset from DATASET_SPECS (see module docstring).

    Returns features, meta and descriptive information (no train/test splits).
    outliers : None (flag nothing), 'mahalanobis', 'knn' or 'both' (union): flags outlier
        epochs per subject-session in "flags" / "outlier_report"; nothing is removed.
    epoch_kwargs : dict of extra arguments for the dataset's epochs function, e.g. for
        cog_bci {"task": "pvt", "sessions": (1, 2), "conditions": "diff", "labels": ...}
        (see cog_bci_epochs; prepare_cog_bci builds these for you).
    class_names : {label: name}, overrides the spec's (needed when epoch_kwargs change the
        labels); n_classes = len(class_names).
    A subject with a region whose channels are all bad (its region features would be NaN)
    is left out with a printed warning; returned in "excluded_subjects" {subject: regions}
    and missing from "subjects"."""
    spec = DATASET_SPECS[dataset]
    class_names = spec["class_names"] if class_names is None else class_names
    subjects = list(spec["subjects"] if subjects is None else subjects)
    items, bad_channels, excluded, channels = [], {}, {}, None
    for item in spec["epochs"](subjects, **(epoch_kwargs or {})):
        bp = log_band_power(item["epochs"])
        if item["bad"]:
            bp[:, item["bad"], :] = np.nan                     # skipped in the region averages
        channels = item["channels"]
        subject = item["meta"]["subject"].iloc[0]
        sessions = sorted(item["meta"]["session"].unique())     # cog_bci: one item = all sessions
        key = (subject, sessions[0] if len(sessions) == 1 else "+".join(map(str, sessions)))
        bad_channels[key] = [channels[i] for i in item["bad"]]
        empty = empty_regions(channels, item["bad"])
        if empty:
            excluded.setdefault(subject, set()).update(empty)
        items.append((subject, item["meta"], bp, item["extra"]))
        if verbose:
            print(f"  {dataset} subject {key[0]} session {key[1]}: {len(bp)} epochs"
                  + (f", bad channels {bad_channels[key]}" if item["bad"] else ""), flush=True)

    # A subject with a region that has no good channel would get NaN region features;
    # it is left out entirely (all its sessions, which are paired).
    excluded = {s: sorted(r) for s, r in excluded.items()}
    for s, regions in excluded.items():
        bad = sorted({c for (subj, _), chans in bad_channels.items() if subj == s for c in chans})
        print(f"  {dataset}: subject {s} excluded, no good channel in region(s) "
              f"{', '.join(regions)} (bad channels: {', '.join(bad)})", flush=True)
    items = [it for it in items if it[0] not in excluded]
    subjects = [s for s in subjects if s not in excluded]
    if not items:
        raise ValueError(f"{dataset}: every subject was excluded (empty EEG regions): {excluded}")
    metas = [it[1] for it in items]
    bps = [it[2] for it in items]
    extras = [it[3] for it in items]
    meta = pd.concat(metas, ignore_index=True)
    extra = None if extras[0] is None else pd.concat(extras, ignore_index=True)
    meta, features = workload_features({"bp": np.concatenate(bps), "meta": meta},
                                       channels=channels, extra=extra,
                                       zscore_by=spec.get("zscore_by", ("subject", "session")))
    flags, report = detect_outliers(features, meta, outliers, detector_kwargs)
    return {"feature_names": list(features.columns),
            "n_classes": len(class_names), "class_names": class_names,
            "regions": REGIONS, "bands": BANDS, "split_col": spec["split_col"], "subjects": subjects,
            "meta": meta, "features": features, "flags": flags, "outlier_report": report,
            "bad_channels": bad_channels, "excluded_subjects": excluded}


def prepare_neuroergonomics(subjects=dl.SUBJECTS, outliers=None, detector_kwargs=None):
    """MATB-II easy/medium/difficult, sessions 1-2: 50 region x band EEG features,
    z-scored per subject-session; grouping column 'session'."""
    return prepare("neuroergonomics", subjects, outliers, detector_kwargs)


def prepare_smartphone_interaction(subjects=SMARTPHONE_SUBJECTS, outliers=None, detector_kwargs=None):
    """smartphone_interaction phone use vs video viewing, within subject: 50 region x
    band EEG features + 4 GSR/PPG features, z-scored per subject; grouping column
    'half' (first / second half of each condition)."""
    return prepare("smartphone_interaction", subjects, outliers, detector_kwargs)


TARGETS = ("session", "difficulty")
# MATB levels in difficulty order (values of meta["condition"] for task='matb')
COGBCI_LEVEL_ORDER = ("easy", "medium", "difficult")


def prepare_cog_bci(subjects=None, outliers=None, detector_kwargs=None, task="matb",
                    conditions=None, sessions=(1, 3), stimulus_epochs_only=True, verbose=False,
                    target="session"):
    """cog_bci classification: 50 region x band EEG features + 2 ECG features, z-scored per
    subject; grouping column 'half' (first / second half of each run). Subjects default to
    those on disk.

    target : what the label is.
        'session'    (default) each session (= week) is a class, in time order (label 0 =
                     earliest); at least two sessions. Default (1, 3): novice (S1) vs
                     proficient (S3).
        'difficulty' task='matb' only: the MATB level of the epoch's run, in difficulty order
                     among the chosen conditions (easy 0, medium 1, difficult 2 with all three;
                     at least two levels). Every chosen session contributes every level, so the
                     day is balanced across the classes; one session is allowed.
    task : 'matb' (default) or 'pvt' (the control: a task without a learning component).
    conditions : task='matb' only, MATB levels to use, e.g. 'diff' or ['easy', 'diff']
        (default all three).
    sessions : the sessions to use.
    stimulus_epochs_only : task='pvt' only, keep only the epochs with a PVT stimulus.
    """
    if target not in TARGETS:
        raise ValueError(f"target must be one of {TARGETS}, got {target!r}")
    sessions = sorted(set(sessions))
    if target == "difficulty":
        if task != "matb":
            raise ValueError("target='difficulty' needs task='matb' (the PVT has no difficulty levels)")
        levels = [dl.COGBCI_LEVELS[c] for c in dl._cog_bci_conditions(conditions)]
        if len(levels) < 2:
            raise ValueError(f"target='difficulty' needs at least two MATB levels, got {levels}")
        epoch_kwargs = {"task": task, "conditions": conditions, "sessions": tuple(sessions),
                        "labels": {s: 0 for s in sessions}, "stimulus_epochs_only": stimulus_epochs_only}
        data = prepare("cog_bci", subjects, outliers, detector_kwargs, verbose=verbose,
                       epoch_kwargs=epoch_kwargs, class_names={i: lv for i, lv in enumerate(levels)})
        order = {lv: i for i, lv in enumerate(levels)}
        data["meta"]["label"] = data["meta"]["condition"].map(order).astype(int)
        return data
    if len(sessions) < 2:
        raise ValueError(f"need at least two sessions to classify, got {sessions}")
    labels = {s: i for i, s in enumerate(sessions)}
    if task == "matb" and sessions == [1, 3]:
        class_names = dict(DATASET_SPECS["cog_bci"]["class_names"])
    else:
        class_names = {i: f"week {s} (S{s})" for s, i in labels.items()}
    epoch_kwargs = {"task": task, "conditions": conditions, "sessions": tuple(sessions),
                    "labels": labels, "stimulus_epochs_only": stimulus_epochs_only}
    return prepare("cog_bci", subjects, outliers, detector_kwargs, verbose=verbose,
                   epoch_kwargs=epoch_kwargs, class_names=class_names)


def prepare_cog_bci_pvt(subjects=None, outliers=None, detector_kwargs=None, sessions=(1, 3),
                        stimulus_epochs_only=True, verbose=False):
    """Control for prepare_cog_bci: the same session classification on the PVT, a task
    without a learning component, with the same features, z-scoring and halves. By
    default only the epochs containing a PVT stimulus are used (~90 per session)."""
    return prepare_cog_bci(subjects, outliers, detector_kwargs, task="pvt", sessions=sessions,
                           stimulus_epochs_only=stimulus_epochs_only, verbose=verbose)


# --------------------------------------------------------------------------- #
# Day-robust options (cog_bci): feature filter and subject restriction
# --------------------------------------------------------------------------- #
# --rel-power: relative band power only (ratios cancel overall amplitude changes from
# impedance / cap placement between days), without the EMG-prone frontal gamma.
REL_POWER_EXCLUDE = ("rel_frontal_gamma",)


def select_features(names, rel_power=False):
    """Feature columns to use: all, or with rel_power only the relative band powers
    (no absolute power, no ECG) minus REL_POWER_EXCLUDE. Idempotent."""
    names = list(names)
    if not rel_power:
        return names
    return [n for n in names if n.startswith("rel_") and n not in REL_POWER_EXCLUDE]


def restrict_data(data, columns=None, subjects=None):
    """A prepare() result restricted to the given feature columns and / or subjects
    (rows of the other subjects dropped; meta, flags and features stay aligned)."""
    out = dict(data)
    if columns is not None and list(columns) != list(data["feature_names"]):
        out["features"] = data["features"][list(columns)]
        out["feature_names"] = list(columns)
    if subjects is not None and sorted(subjects) != sorted(data["subjects"]):
        rows = data["meta"]["subject"].isin(subjects).to_numpy()
        out["features"] = out["features"][rows].reset_index(drop=True)
        out["meta"] = data["meta"][rows].reset_index(drop=True)
        out["flags"] = np.asarray(data["flags"], dtype=bool)[rows]
        out["subjects"] = [s for s in data["subjects"] if s in set(subjects)]
    return out


DATASETS = {
    "neuroergonomics": prepare_neuroergonomics,
    "smartphone_interaction": prepare_smartphone_interaction,
    "cog_bci": prepare_cog_bci,
    "cog_bci_pvt": prepare_cog_bci_pvt,
}
