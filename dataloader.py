"""Data loaders for the project datasets. Feature extraction lives in features.py.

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

cog_bci: COG-BCI MATB runs (raw EEG + ECG, 500 Hz, 3 sessions a week apart) with the
joystick-tracking log, load_cog_bci; behavioural .mat files, load_cog_bci_behavior.
Layout: datasets/cog_bci/sub-XX/ses-S{1,2,3}/{eeg/MATB{easy,med,diff}.set, behavioral/}
"""
import warnings
from pathlib import Path

import mne
import numpy as np
import pandas as pd

mne.set_log_level("ERROR")

DATASETS_DIR = Path(__file__).resolve().parent / "datasets"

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


def cog_bci_subjects(root=COGBCI_ROOT):
    """Subject numbers present on disk (sub-XX folders), so new downloads are picked up."""
    return sorted(int(p.name[4:]) for p in Path(root).glob("sub-[0-9][0-9]") if p.is_dir())


def load_cog_bci(subject, session, conditions=tuple(COGBCI_LEVELS), root=COGBCI_ROOT,
                 dtype=np.float32):
    """Load one subject-session of the COG-BCI MATB recordings (raw, 500 Hz).

    Parameters
    ----------
    subject : int
        Subject number (1 to 29).
    session : int
        Session number, 1 to 3 (one week apart).
    conditions : sequence of str
        MATB levels to load: 'MATBeasy', 'MATBmed', 'MATBdiff' (5 min each).

    Returns
    -------
    dict
        ``time_series``: ``{condition: array (N_electrodes, T_condition)}``, cropped at
            the recording's ``MATB<level>end`` marker.
        ``electrode``: ``{row_index: "EEG_<channel>"}`` in ``COGBCI_CHANNELS`` order,
            then ``"ECG_LeftFifthIntercostal"`` as the last row.
        ``tracking``: ``{condition: DataFrame(time, x, y)}``, the joystick-tracking
            target offset logged at ~2 Hz (time in s from the start of the recording,
            same clock as ``time_series``). ``hypot(x, y)`` is the tracking error.

    Notes
    -----
    Raw data in µV: DC offsets of several mV and no re-referencing (the online
    reference is not documented), so high-pass filter and re-reference before use.
    """
    folder = Path(root) / f"sub-{subject:02d}" / f"ses-S{session}" / "eeg"
    names = COGBCI_CHANNELS + [COGBCI_ECG]
    time_series, tracking = {}, {}
    for condition in conditions:
        raw = mne.io.read_raw_eeglab(folder / f"{condition}.set", preload=False)
        missing = [n for n in names if n not in raw.ch_names]
        if missing:
            raise ValueError(f"sub-{subject:02d} S{session} {condition}: missing channels {missing}")
        sfreq = raw.info["sfreq"]
        ann = raw.annotations
        ends = [o for o, d in zip(ann.onset, ann.description) if d.startswith("MATB") and d.endswith("end")]
        stop = min(int(round(ends[0] * sfreq)), raw.n_times) if ends else raw.n_times
        data = raw.get_data(picks=[raw.ch_names.index(n) for n in names], stop=stop) * 1e6
        time_series[condition] = data.astype(dtype, copy=False)

        rows = []
        for onset, desc in zip(ann.onset, ann.description):
            parts = desc.split()
            if len(parts) == 5 and parts[1] == "TRACKING":
                rows.append((onset, float(parts[3]), float(parts[4])))
        tracking[condition] = pd.DataFrame(rows, columns=["time", "x", "y"])

    electrode = {i: f"EEG_{ch}" for i, ch in enumerate(COGBCI_CHANNELS)}
    electrode[len(COGBCI_CHANNELS)] = "ECG_LeftFifthIntercostal"
    return {"time_series": time_series, "electrode": electrode, "tracking": tracking}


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
