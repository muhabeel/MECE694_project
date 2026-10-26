"""Data loading for the Neuroergonomics 2021 passive-BCI MATB-II EEG dataset
(Hinss et al., 2021). Feature extraction lives in features.py.

Layout on disk: data/P{01..15}/S{1,2,3}/eeg/*.set
  S1, S2 : alldata_sbjXX_sessN_{MATBeasy,MATBmed,MATBdiff,RS,RSraw}.set
  S3     : testset_sbjXX_sess3.set (unlabelled) + RS/RSraw

All epoched files are 2 s, 250 Hz, 61 channels, already cleaned (1-40 Hz,
SOBI/ICLabel, average reference). Session 3 stores FT8/FT10 in swapped
positions, so channels are always re-ordered to CHANNELS by name.
"""
import warnings
from pathlib import Path

import mne
import numpy as np

mne.set_log_level("ERROR")

DATA_DIR = Path(__file__).resolve().parent / "data"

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
