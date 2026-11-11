"""Data loaders for the project datasets. Feature extraction lives in utils/features.py.

neuroergonomics: Neuroergonomics 2021 passive-BCI MATB-II EEG dataset
(Hinss et al., 2021). load_neuroergonomics_data / load_epochs / load_array.

Layout on disk: datasets/neuroergonomics_val/P{01..15}/S{1,2,3}/eeg/*.set
(Zenodo 5055046, fetched by scripts/download_datasets.sh / .ps1)
  S1, S2 : alldata_sbjXX_sessN_{MATBeasy,MATBmed,MATBdiff,RS,RSraw}.set
  S3     : testset_sbjXX_sess3.set (unlabelled) + RS/RSraw

All epoched files are 2 s, 250 Hz, 61 channels, already cleaned (1-40 Hz,
SOBI/ICLabel, average reference). Session 3 stores FT8/FT10 in swapped
positions, so channels are always re-ordered to CHANNELS by name.

smartphone_interaction: load_smartphone_interaction (raw EEG + GSR + PPG, 1000 Hz).

cog_bci: COG-BCI raw EEG + ECG (500 Hz, 3 sessions a week apart), load_cog_bci:
task='matb' -> the three MATB runs joined into one array, with a per-tracking-sample table
(level, sample index, x, y, error, tracking_accuracy_level) and the run boundaries;
task='pvt' -> PVT run with a per-trial table (reaction time, reaction_speed_level) built
from the EEG triggers. load_cog_bci_trials: those trials tables for many subjects and
sessions at once, without reading the EEG.
Behavioural MATB .mat files: load_cog_bci_behavior.
Layout: datasets/cog_bci/sub-XX/ses-S{1,2,3}/{eeg/{MATB{easy,med,diff},PVT}.set, behavioral/}
"""
import warnings
from pathlib import Path

import mne
import numpy as np
import pandas as pd

mne.set_log_level("ERROR")

DATASETS_DIR = Path(__file__).resolve().parents[1] / "datasets"

# ---------------------------------------------------------------------------
# neuroergonomics (MATB-II, Zenodo 4917218 / 5055046)
# ---------------------------------------------------------------------------

DATA_DIR = DATASETS_DIR / "neuroergonomics_val"

SUBJECTS = list(range(1, 16))
SESSIONS = [1, 2, 3]
CONDITIONS = {"MATBeasy": 0, "MATBmed": 1, "MATBdiff": 2}
CONDITION_NAMES = {0: "easy", 1: "medium", 2: "difficult"}
SFREQ = 250.0
EPOCH_SAMPLES = 500  # every epoch is 2 s at 250 Hz

# Canonical channel order (sessions 1-2). No Cz; TP10 (right mastoid) was the
# recording reference and is only present in the RSraw files.
CHANNELS = [
    "Fp1", "Fz", "F3", "F7", "FT9", "FC5", "FC1", "C3", "T7", "CP5", "CP1", "Pz",
    "P3", "P7", "O1", "Oz", "O2", "P4", "P8", "CP6", "CP2", "FCz", "C4", "T8",
    "FT8", "FC6", "FC2", "F4", "F8", "Fp2", "AF7", "AF3", "AFz", "F1", "F5",
    "FT7", "FC3", "C1", "C5", "TP7", "CP3", "P1", "P5", "PO7", "PO3", "POz",
    "PO4", "PO8", "P6", "P2", "CPz", "CP4", "TP8", "C6", "C2", "FC4", "FT10",
    "F6", "AF8", "AF4", "F2",
]


def file_path(subject, session, condition):
    """condition: 'MATBeasy' | 'MATBmed' | 'MATBdiff' | 'RS' | 'RSraw' | 'test'."""
    folder = DATA_DIR / f"P{subject:02d}" / f"S{session}" / "eeg"
    if condition == "test":
        return folder / f"testset_sbj{subject:02d}_sess{session}.set"
    return folder / f"alldata_sbj{subject:02d}_sess{session}_{condition}.set"


def recordings():
    """All epoched recordings available on disk as (subject, session, condition)."""
    out = []
    for s in SUBJECTS:
        for sess in SESSIONS:
            conds = ["test", "RS"] if sess == 3 else [*CONDITIONS, "RS"]
            out += [(s, sess, c) for c in conds if file_path(s, sess, c).exists()]
    return out


def load_epochs(subject, session, condition):
    """Load an epoched .set file as mne.Epochs in the canonical channel order."""
    epochs = mne.read_epochs_eeglab(file_path(subject, session, condition))
    epochs.reorder_channels(CHANNELS)
    epochs.set_montage("standard_1005")
    return epochs


def load_array(subject, session, condition):
    """(n_epochs, n_channels, n_times) array in microvolts."""
    return load_epochs(subject, session, condition).get_data() * 1e6


def load_neuroergonomics_data(subject, session, conditions=None, dtype=np.float32):
    """Load one subject-session as continuous time series per condition.

    Parameters
    ----------
    subject : int
        Subject number, 1 to 15.
    session : int
        Session number, 1 to 3.
    conditions : list of str, optional
        Conditions to load: 'MATBeasy', 'MATBmed', 'MATBdiff', 'RS' (sessions 1-2)
        or 'test', 'RS' (session 3). Defaults to every one of these on disk.
    dtype : numpy dtype
        dtype of the returned arrays.

    Returns
    -------
    dict
        ``time_series``: ``{condition: array of shape (N_electrodes, T_condition)}``.
            The 2 s epochs (EPOCH_SAMPLES = 500 at 250 Hz) are concatenated in
            recording order, so ``data.reshape(N, -1, EPOCH_SAMPLES)`` recovers
            them as (N_electrodes, n_epochs, EPOCH_SAMPLES).
        ``electrode``: ``{row_index: "EEG_<channel>"}`` in ``CHANNELS`` order.

    Notes
    -----
    Data are already preprocessed (1-40 Hz, artifact-cleaned, average reference),
    in µV. Epoch boundaries are discontinuities: filter before concatenating, not
    after. RSraw is excluded because it has a different channel set.
    """
    if conditions is None:
        conditions = ["test", "RS"] if session == 3 else [*CONDITIONS, "RS"]
        conditions = [c for c in conditions if file_path(subject, session, c).exists()]
    if not conditions:
        raise FileNotFoundError(f"no recordings for P{subject:02d} S{session} under {DATA_DIR}")

    time_series = {}
    for condition in conditions:
        epochs = load_epochs(subject, session, condition)
        onsets = epochs.events[:, 0]
        if np.any(np.diff(onsets) < len(epochs.times)):
            warnings.warn(f"P{subject:02d} S{session} {condition}: epochs overlap, so the "
                          "concatenated series repeats samples", stacklevel=2)
        data = epochs.get_data() * 1e6                      # (n_epochs, N, n_times)
        data = data.transpose(1, 0, 2).reshape(len(CHANNELS), -1)
        time_series[condition] = data.astype(dtype, copy=False)

    electrode = {i: f"EEG_{ch}" for i, ch in enumerate(CHANNELS)}
    return {"time_series": time_series, "electrode": electrode}


# ---------------------------------------------------------------------------
# smartphone_interaction (NEMAR on007537 / OpenNeuro ds007537)
# ---------------------------------------------------------------------------

SMARTPHONE_ROOT = DATASETS_DIR / "smartphone_interaction"
SMARTPHONE_SFREQ = 1000.0  # Hz, all channels in the BrainVision file

# Condition name -> (onset code, offset code), as defined in the dataset README.
# Each condition runs from the first onset marker to the first offset marker
# (~601 s for smartphone use, ~301 s for video viewing).
SMARTPHONE_EVENTS = {
    "smartphone_use": (12, 13),
    "video_viewing": (22, 23),
}

# GSR and PPG are recorded on the amplifier's auxiliary inputs. The file calls
# them "GSR"/"PPG"; the electrode names below are their placement sites from the
# paper (Mishra et al., 2026).
_AUX_CHANNELS = {
    "GSR": "GSR_LeftRingLittleFinger",
    "PPG": "PPG_LeftMiddleFinger",
}


def load_smartphone_interaction(subject, root=SMARTPHONE_ROOT, dtype=np.float32):
    """Extract one subject's EEG, GSR and PPG for each experimental condition.

    Parameters
    ----------
    subject : int or str
        Subject number (``1`` to ``23``) or BIDS label (``"sub-01"``).
    root : path-like
        Root of the BIDS dataset.
    dtype : numpy dtype
        dtype of the returned arrays. float32 halves memory (~240 MB per
        subject instead of ~480 MB).

    Returns
    -------
    dict
        ``time_series``: ``{event_name: array of shape (N_electrodes, T_event)}``
            with event names ``"smartphone_use"`` and ``"video_viewing"``.
        ``electrode``: ``{row_index: "<data_type>_<electrode_name>"}``, e.g.
            ``{0: "EEG_Fp1", ..., 63: "GSR_LeftRingLittleFinger", ...}``. Row
            ``i`` of every array is electrode ``i``.

    Notes
    -----
    - Sampling rate is 1000 Hz for every channel (``SMARTPHONE_SFREQ``).
    - Units: EEG in µV, GSR in µS, PPG in arbitrary units.
    - Data are raw: EEG is referenced to Cz and DC-coupled (large offsets), so
      high-pass filter before analysis. ``EEG_Cz`` is the online reference and
      is all zeros; keep it if you re-reference (e.g. to the average).
    """
    root = Path(root)
    sub = subject if str(subject).startswith("sub-") else f"sub-{int(subject):02d}"
    eeg_dir = root / sub / "eeg"
    stem = f"{sub}_task-phoneuse"

    raw = mne.io.read_raw_brainvision(
        eeg_dir / f"{stem}_eeg.vhdr", preload=False, verbose="error"
    )

    electrode = {}
    scales = np.ones(len(raw.ch_names))
    for i, (name, ch_type) in enumerate(zip(raw.ch_names, raw.get_channel_types())):
        if ch_type == "eeg":
            electrode[i] = f"EEG_{name}"
            scales[i] = 1e6  # MNE returns volts -> µV
        elif name in _AUX_CHANNELS:
            electrode[i] = _AUX_CHANNELS[name]
        else:
            raise ValueError(f"{sub}: unexpected channel {name!r} ({ch_type})")

    events = np.genfromtxt(
        eeg_dir / f"{stem}_events.tsv",
        delimiter="\t",
        names=True,
        dtype=None,
        encoding="utf-8",
        usecols=("value", "sample"),
    )

    time_series = {}
    for event_name, (onset_code, offset_code) in SMARTPHONE_EVENTS.items():
        onsets = events["sample"][events["value"] == onset_code]
        offsets = events["sample"][events["value"] == offset_code]
        if len(onsets) == 0 or len(offsets) == 0:
            raise ValueError(f"{sub}: missing markers for {event_name}")
        start, stop = int(onsets.min()), int(offsets.min())
        data = raw.get_data(start=start, stop=stop) * scales[:, None]
        time_series[event_name] = data.astype(dtype, copy=False)

    return {"time_series": time_series, "electrode": electrode}


# ---------------------------------------------------------------------------
# cog_bci (COG-BCI database, Hinss et al. 2023, Zenodo 7413650)
# ---------------------------------------------------------------------------

COGBCI_ROOT = DATASETS_DIR / "cog_bci"
COGBCI_SFREQ = 500.0
COGBCI_SESSIONS = [1, 2, 3]                 # one week apart
COGBCI_LEVELS = {"MATBeasy": "easy", "MATBmed": "medium", "MATBdiff": "difficult"}
_COGBCI_BEHAVIOR = {"MATBeasy": "MATB_Easy", "MATBmed": "MATB_Med", "MATBdiff": "MATB_Diff"}
# 62 EEG channels = the MATB montage + TP10. Cz exists only from subject 10 on and is
# dropped so that every subject has the same montage. ECG1 is the ECG lead (left
# fifth intercostal space), recorded on EEG input 10.
COGBCI_CHANNELS = CHANNELS + ["TP10"]
COGBCI_ECG = "ECG1"


# PVT reaction-speed cutoffs in s: high < 0.300 <= moderate < 0.500 <= low (500 ms = lapse).
COGBCI_PVT_CUTOFFS = (0.300, 0.500)
COGBCI_PVT_CODES = {"11": "trial_start", "12": "early_press", "13": "stimulus",
                    "14": "response", "15": "end"}
# MATB tracking-accuracy cutoffs on the tracking error hypot(x, y) (MATB screen units):
# high accuracy < 1.0 <= moderate < 2.0 <= low.
COGBCI_TRACKING_CUTOFFS = (1.0, 2.0)
_COGBCI_TASKS = ("matb", "pvt")
# Accepted names for the MATB levels (case-insensitive) -> file stem.
_COGBCI_ALIASES = {"easy": "MATBeasy", "med": "MATBmed", "medium": "MATBmed",
                   "diff": "MATBdiff", "difficult": "MATBdiff",
                   **{c.lower(): c for c in COGBCI_LEVELS}}


def _cog_bci_conditions(conditions):
    """MATB file stems for conditions: None = all three; a name or a list of names among
    easy | med | medium | diff | difficult | MATBeasy | MATBmed | MATBdiff (any case).
    Returned in the order easy, med, diff, without duplicates."""
    if conditions is None:
        return tuple(COGBCI_LEVELS)
    if isinstance(conditions, str):
        conditions = [conditions]
    unknown = [c for c in conditions if str(c).lower() not in _COGBCI_ALIASES]
    if unknown or not conditions:
        raise ValueError(f"unknown MATB condition(s) {unknown}; choose from "
                         f"{sorted(set(_COGBCI_ALIASES) - {c.lower() for c in COGBCI_LEVELS})}")
    chosen = {_COGBCI_ALIASES[str(c).lower()] for c in conditions}
    return tuple(c for c in COGBCI_LEVELS if c in chosen)


def cog_bci_subjects(root=COGBCI_ROOT):
    """Subject numbers present on disk (sub-XX folders), so new downloads are picked up."""
    return sorted(int(p.name[4:]) for p in Path(root).glob("sub-[0-9][0-9]") if p.is_dir())


def _read_cog_bci_run(path, names, is_end, dtype, label, load_data=True):
    """Read one .set file: (data in µV, rows = names, cropped at the first annotation for
    which is_end(description) is true, or None if not load_data; annotations; sfreq;
    number of samples after the crop)."""
    raw = mne.io.read_raw_eeglab(path, preload=False)
    missing = [n for n in names if n not in raw.ch_names]
    if missing:
        raise ValueError(f"{label}: missing channels {missing}")
    sfreq = raw.info["sfreq"]
    ann = raw.annotations
    ends = [o for o, d in zip(ann.onset, ann.description) if is_end(d)]
    stop = min(int(round(ends[0] * sfreq)), raw.n_times) if ends else raw.n_times
    if not load_data:
        return None, ann, sfreq, stop
    data = raw.get_data(picks=[raw.ch_names.index(n) for n in names], stop=stop) * 1e6
    return data.astype(dtype, copy=False), ann, sfreq, stop


def performance_level(values, cutoffs):
    """Bin values into an ordered high / moderate / low categorical: high < cutoffs[0] <=
    moderate < cutoffs[1] <= low (smaller is better: reaction time, tracking error)."""
    return pd.cut(values, [-np.inf, cutoffs[0], cutoffs[1], np.inf], right=False,
                  labels=["high", "moderate", "low"], ordered=True)


def _tag(trials, subject, session):
    """Prepend subject and session (= week) columns to a trials table."""
    trials.insert(0, "subject", subject)
    trials.insert(1, "session", session)
    return trials


def _pvt_trials(ann, rt_cutoffs):
    """Per-trial PVT table from the EEG triggers (see COGBCI_PVT_CODES). An early press (12)
    does not start a new trial: the stimulus (13) still follows within the same trial."""
    trials, current = [], None
    for onset, desc in zip(ann.onset, ann.description):
        code = COGBCI_PVT_CODES.get(desc.strip())
        if code == "trial_start":
            if current is not None and "stimulus" in current:
                trials.append(current)                      # stimulus without a response
            current = {"trial_start": onset, "early_press": False}
        elif current is None:
            continue
        elif code == "early_press":
            current["early_press"] = True
        elif code == "stimulus":
            current["stimulus"] = onset
        elif code == "response" and "stimulus" in current:
            current["response"] = onset
            trials.append(current)
            current = None
        elif code == "end":
            break
    if current is not None and "stimulus" in current:
        trials.append(current)

    df = pd.DataFrame(trials, columns=["trial_start", "stimulus", "response", "early_press"])
    df.insert(0, "trial", np.arange(len(df)))
    df["early_press"] = df["early_press"].astype(bool)
    df["isi"] = df["stimulus"] - df["trial_start"]
    df["rt"] = df["response"] - df["stimulus"]
    df["reaction_speed_level"] = performance_level(df["rt"], rt_cutoffs).fillna("low")  # no response = lapse
    return df


def load_cog_bci(subject, session, conditions=None, root=COGBCI_ROOT, dtype=np.float32,
                 task="matb", rt_cutoffs=COGBCI_PVT_CUTOFFS, error_cutoffs=COGBCI_TRACKING_CUTOFFS):
    """Load one subject-session of the COG-BCI recordings (raw, 500 Hz): the MATB runs
    joined into one array with a per-tracking-sample table, or the PVT run with its trials.

    Parameters
    ----------
    subject : int
        Subject number (1 to 29).
    session : int
        Session number, 1 to 3 (one week apart).
    conditions : str or sequence of str, optional
        task='matb' only: MATB levels to load (5 min each): 'easy', 'med'/'medium',
        'diff'/'difficult' (or 'MATBeasy', 'MATBmed', 'MATBdiff'; any case). Always
        joined in the order easy, medium, difficult. Default: all three.
    task : {'matb', 'pvt'}
        'matb': multitasking runs + tracking log. 'pvt': psychomotor vigilance task
        (90 trials, random 2-10 s wait, ~10 min).
    rt_cutoffs : (float, float)
        task='pvt' only: reaction-time bounds in s for reaction_speed_level,
        high = rt < rt_cutoffs[0] <= moderate < rt_cutoffs[1] <= low.
    error_cutoffs : (float, float)
        task='matb' only: tracking-error bounds for tracking_accuracy_level,
        high = error < error_cutoffs[0] <= moderate < error_cutoffs[1] <= low.

    Returns
    -------
    dict
        ``time_series``: ``{"MATB" | "PVT": array (N_electrodes, T)}``. MATB: the
            runs in ``conditions`` order, each cropped at its ``MATB<level>end`` marker,
            then joined in time. PVT: cropped at the PVT end trigger (15).
        ``electrode``: ``{row_index: "EEG_<channel>"}`` in ``COGBCI_CHANNELS`` order,
            then ``"ECG_LeftFifthIntercostal"`` as the last row.
        ``trials`` (both tasks) starts with ``subject`` and ``session`` columns;
            session = week, the sessions being exactly one week apart.
        task='matb' -> ``trials``: DataFrame, one row per joystick-tracking sample
            (~0.51 s apart): ``trial``, ``condition`` ('easy' | 'medium' | 'difficult'),
            ``run_time`` (s from the start of that run's recording), ``sample`` (column
            index into ``time_series["MATB"]``, for epoching), ``time`` (= sample / sfreq,
            s on the joined clock), ``x``, ``y`` (target offset), ``error`` (=
            hypot(x, y)) and ``tracking_accuracy_level`` (ordered categorical high /
            moderate / low; low error = high accuracy).
            ``runs``: ``{condition: (start_sample, stop_sample)}``, each run's span in
            the joined array. The joins are discontinuities: filter each run separately.
        task='pvt' -> ``trials``: DataFrame, one row per trial: ``trial``,
            ``trial_start``, ``stimulus``, ``response`` (s, same clock as
            ``time_series``), ``early_press`` (pressed during the wait), ``isi`` (wait,
            s), ``rt`` (reaction time, s; NaN if no response) and
            ``reaction_speed_level`` (ordered categorical high / moderate / low; a
            missing response counts as low).

    Notes
    -----
    Raw data in µV: DC offsets of several mV and no re-referencing (the online
    reference is not documented), so high-pass filter and re-reference before use.
    PVT trials come from the EEG triggers, not ``behavioral/PVT.mat``: that file is
    the same placeholder in every subject/session folder and does not match the EEG.
    """
    return _load_cog_bci_session(subject, session, conditions, root, dtype, task,
                                 rt_cutoffs, error_cutoffs, load_data=True)


def _load_cog_bci_session(subject, session, conditions, root, dtype, task, rt_cutoffs,
                          error_cutoffs, load_data):
    """load_cog_bci; with load_data=False only the trials table is built (no EEG read)."""
    if task not in _COGBCI_TASKS:
        raise ValueError(f"task must be one of {_COGBCI_TASKS}, got {task!r}")
    folder = Path(root) / f"sub-{subject:02d}" / f"ses-S{session}" / "eeg"
    names = COGBCI_CHANNELS + [COGBCI_ECG]
    electrode = {i: f"EEG_{ch}" for i, ch in enumerate(COGBCI_CHANNELS)}
    electrode[len(COGBCI_CHANNELS)] = "ECG_LeftFifthIntercostal"
    label = f"sub-{subject:02d} S{session}"

    if task == "pvt":
        data, ann, _, _ = _read_cog_bci_run(folder / "PVT.set", names, lambda d: d.strip() == "15",
                                            dtype, f"{label} PVT", load_data)
        return {"time_series": {"PVT": data}, "electrode": electrode,
                "trials": _tag(_pvt_trials(ann, rt_cutoffs), subject, session)}

    chunks, rows, runs, offset = [], [], {}, 0
    for condition in _cog_bci_conditions(conditions):
        data, ann, sfreq, n = _read_cog_bci_run(
            folder / f"{condition}.set", names,
            lambda d: d.startswith("MATB") and d.endswith("end"), dtype, f"{label} {condition}",
            load_data)
        level = COGBCI_LEVELS[condition]
        for onset, desc in zip(ann.onset, ann.description):
            parts = desc.split()
            if len(parts) == 5 and parts[1] == "TRACKING":
                k = int(round(onset * sfreq))
                if k < n:                                       # drop samples after the end crop
                    rows.append((level, onset, offset + k, float(parts[3]), float(parts[4])))
        chunks.append(data)
        runs[level] = (offset, offset + n)
        offset += n

    trials = pd.DataFrame(rows, columns=["condition", "run_time", "sample", "x", "y"])
    trials.insert(0, "trial", np.arange(len(trials)))
    trials.insert(4, "time", trials["sample"] / sfreq)
    trials["error"] = np.hypot(trials["x"], trials["y"])
    trials["tracking_accuracy_level"] = performance_level(trials["error"], error_cutoffs)
    joined = np.concatenate(chunks, axis=1) if load_data else None
    return {"time_series": {"MATB": joined}, "electrode": electrode,
            "trials": _tag(trials, subject, session), "runs": runs}


def load_cog_bci_trials(subjects=None, sessions=tuple(COGBCI_SESSIONS), task="matb",
                        conditions=None, root=COGBCI_ROOT, rt_cutoffs=COGBCI_PVT_CUTOFFS,
                        error_cutoffs=COGBCI_TRACKING_CUTOFFS):
    """The ``trials`` tables of load_cog_bci for several subjects and sessions, combined
    into one DataFrame (rows tagged by its ``subject`` and ``session`` columns). Reads
    only the file headers and triggers, not the EEG, so it is fast.

    subjects : sequence of int, optional. Default: every subject on disk.
    sessions : sequence of int. Default: 1, 2, 3 (= weeks 1-3).
    task, conditions, rt_cutoffs, error_cutoffs : as in load_cog_bci.
    For MATB, ``sample`` / ``time`` index that session's joined array, i.e. what
    load_cog_bci(subject, session) returns.
    """
    subjects = cog_bci_subjects(root) if subjects is None else subjects
    return pd.concat([_load_cog_bci_session(subject, session, conditions, root, None, task,
                                            rt_cutoffs, error_cutoffs, load_data=False)["trials"]
                      for subject in subjects for session in sessions], ignore_index=True)


def load_cog_bci_behavior(subject, session, condition, root=COGBCI_ROOT):
    """MATB behavioural log of one run: ``{"TRACK": (n, 2) x/y target offset at 2 Hz,
    "SYSMON": (n, 2) alarm id / reaction time (s), ...}`` (RESMAN, COMM when present).
    condition: 'MATBeasy' | 'MATBmed' | 'MATBdiff'."""
    from scipy.io import loadmat
    path = (Path(root) / f"sub-{subject:02d}" / f"ses-S{session}" / "behavioral"
            / f"{_COGBCI_BEHAVIOR[condition]}.mat")
    m = loadmat(path, squeeze_me=True, struct_as_record=False)
    out = m.get("output")
    if out is None:                                    # MATB_Diff.mat nests it: MATB_diff.output
        out = next(v for k, v in m.items() if not k.startswith("__")).output
    return {f: getattr(out, f) for f in out._fieldnames}
