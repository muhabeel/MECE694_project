"""Data loading and spectral feature extraction for the Neuroergonomics 2021
passive-BCI MATB-II EEG dataset (Hinss et al., 2021).

Layout on disk: data/P{01..15}/S{1,2,3}/eeg/*.set
  S1, S2 : alldata_sbjXX_sessN_{MATBeasy,MATBmed,MATBdiff,RS,RSraw}.set
  S3     : testset_sbjXX_sess3.set (unlabelled) + RS/RSraw

All epoched files are 2 s, 250 Hz, 61 channels, already cleaned (1-40 Hz,
SOBI/ICLabel, average reference). Session 3 stores FT8/FT10 in swapped
positions, so channels are always re-ordered to CHANNELS by name.
"""
from pathlib import Path

import mne
import numpy as np
import pandas as pd
from scipy.signal import welch

mne.set_log_level("ERROR")

DATA_DIR = Path(__file__).resolve().parent / "data"
CACHE_PATH = Path(__file__).resolve().parent / "eda" / "cache" / "spectral_features.npz"

SUBJECTS = list(range(1, 16))
SESSIONS = [1, 2, 3]
CONDITIONS = {"MATBeasy": 0, "MATBmed": 1, "MATBdiff": 2}
CONDITION_NAMES = {0: "easy", 1: "medium", 2: "difficult"}
SFREQ = 250.0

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

REGIONS = {
    "frontal": ["Fp1", "Fp2", "AF7", "AF3", "AFz", "AF4", "AF8", "F7", "F5",
                "F3", "F1", "Fz", "F2", "F4", "F6", "F8"],
    "central": ["FC5", "FC3", "FC1", "FCz", "FC2", "FC4", "FC6", "C5", "C3",
                "C1", "C2", "C4", "C6"],
    "temporal": ["FT9", "FT7", "T7", "TP7", "FT10", "FT8", "T8", "TP8"],
    "parietal": ["CP5", "CP3", "CP1", "CPz", "CP2", "CP4", "CP6", "P7", "P5",
                 "P3", "P1", "Pz", "P2", "P4", "P6", "P8"],
    "occipital": ["PO7", "PO3", "POz", "PO4", "PO8", "O1", "Oz", "O2"],
}

BANDS = {
    "delta": (1, 4),
    "theta": (4, 8),
    "alpha": (8, 13),
    "beta": (13, 30),
    "gamma": (30, 40),
}

# Welch: 1 s windows, 50% overlap -> 3 segments per 2 s epoch, 1 Hz resolution.
WELCH_NPERSEG = 250
FMIN, FMAX = 1.0, 40.0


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


def compute_psd(X, sfreq=SFREQ):
    """Welch PSD per epoch and channel, in uV^2/Hz, restricted to FMIN-FMAX."""
    freqs, psd = welch(X, fs=sfreq, nperseg=WELCH_NPERSEG, axis=-1)
    keep = (freqs >= FMIN) & (freqs <= FMAX)
    return freqs[keep], psd[..., keep]


def band_power(psd, freqs, bands=BANDS):
    """Mean PSD within each band -> (..., n_bands). Upper edge exclusive."""
    return np.stack(
        [psd[..., (freqs >= lo) & (freqs < hi)].mean(-1) for lo, hi in bands.values()],
        axis=-1,
    )


def _extract(subject, session, condition):
    X = load_array(subject, session, condition)
    freqs, psd = compute_psd(X)
    region_idx = [[CHANNELS.index(c) for c in chs] for chs in REGIONS.values()]
    return {
        "freqs": freqs,
        "bp": np.log10(band_power(psd, freqs)).astype(np.float32),
        "region_psd": np.stack([psd[:, idx].mean(1) for idx in region_idx], 1).astype(np.float32),
        "ptp": np.ptp(X, axis=-1).astype(np.float32),
        "rms": X.std(axis=-1).astype(np.float32),
    }


def build_feature_cache(path=CACHE_PATH, force=False, verbose=True):
    """Extract per-epoch spectral features for every recording and cache them.

    Returns a dict with:
      meta       DataFrame, one row per epoch (subject, session, condition, label, epoch)
      bp         (N, 61, 5)  log10 band power per channel/band
      region_psd (N, 5, F)   PSD averaged within each region (uV^2/Hz)
      ptp, rms   (N, 61)     peak-to-peak and RMS amplitude per channel (uV)
      freqs      (F,)
    """
    path = Path(path)
    if path.exists() and not force:
        return load_feature_cache(path)

    parts, rows = [], []
    for subject, session, condition in recordings():
        if verbose:
            print(f"P{subject:02d} S{session} {condition}", flush=True)
        f = _extract(subject, session, condition)
        n = len(f["bp"])
        parts.append(f)
        rows.append(pd.DataFrame({
            "subject": subject,
            "session": session,
            "condition": condition,
            "label": CONDITIONS.get(condition, -1),
            "epoch": np.arange(n),
        }))

    meta = pd.concat(rows, ignore_index=True)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        path,
        freqs=parts[0]["freqs"],
        **{k: np.concatenate([p[k] for p in parts]) for k in ("bp", "region_psd", "ptp", "rms")},
        **{f"meta_{c}": meta[c].to_numpy(dtype=str if c == "condition" else None)
           for c in meta.columns},
    )
    return load_feature_cache(path)


def load_feature_cache(path=CACHE_PATH):
    z = np.load(path, allow_pickle=False)
    meta = pd.DataFrame({k[5:]: z[k] for k in z.files if k.startswith("meta_")})
    out = {k: z[k] for k in z.files if not k.startswith("meta_")}
    out["meta"] = meta
    return out


def region_band_features(bp):
    """Average log band power within each region -> DataFrame of 25 features
    named '<region>_<band>' (e.g. 'frontal_theta')."""
    cols = {}
    for region, chs in REGIONS.items():
        idx = [CHANNELS.index(c) for c in chs]
        for b, band in enumerate(BANDS):
            cols[f"{region}_{band}"] = bp[:, idx, b].mean(1)
    return pd.DataFrame(cols)


def zscore_per_session(F, meta):
    """z-score every feature within each subject-session, using that session's
    task (or test) epochs only. Needs no labels, so it also applies to session 3."""
    out = F.copy()
    for _, idx in meta.groupby(["subject", "session"]).groups.items():
        task = idx[meta.loc[idx, "condition"].to_numpy() != "RS"]
        out.loc[idx] = (F.loc[idx] - F.loc[task].mean()) / F.loc[task].std()
    return out


def workload_features(data=None):
    """The 50 candidate features used for feature selection: log absolute and log
    relative power for 5 regions x 5 bands ('abs_frontal_theta', 'rel_parietal_alpha',
    ...), z-scored per session. Returns (meta, features DataFrame)."""
    data = load_feature_cache() if data is None else data
    bp = data["bp"].astype(np.float64)
    lin = 10 ** bp
    rel = np.log10(lin / lin.sum(-1, keepdims=True))
    F = pd.concat([region_band_features(bp).add_prefix("abs_"),
                   region_band_features(rel).add_prefix("rel_")], axis=1)
    return data["meta"], zscore_per_session(F, data["meta"])


if __name__ == "__main__":
    data = build_feature_cache(force=True)
    print(data["meta"].groupby(["session", "condition"]).size())
