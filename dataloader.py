"""Data loaders for the project datasets."""

from pathlib import Path

import mne
import numpy as np

DATASETS_DIR = Path(__file__).resolve().parent / "datasets"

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


if __name__ == "__main__":
    result = load_smartphone_interaction(1)
    for event_name, data in result["time_series"].items():
        print(f"{event_name}: {data.shape} ({data.shape[1] / SMARTPHONE_SFREQ:.1f} s)")
    print(result["electrode"])
