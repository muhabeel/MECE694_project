"""Spectral feature extraction for the MATB-II EEG dataset: Welch PSD, band power,
region x band features, per-session z-scoring and an on-disk feature cache.

Data loading lives in dataloader.py. The on-disk feature cache is kept in the
OLD_PIPELINE section at the bottom; experiments/run_nsga2.py no longer uses it.
"""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.signal import welch

from dataloader import CHANNELS, CONDITIONS, SFREQ, load_array, recordings  # load_array, recordings: OLD_PIPELINE only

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
    ...), z-scored per session. Returns (meta, features DataFrame).

    data=None falls back to the old on-disk cache (see OLD_PIPELINE)."""
    data = load_feature_cache() if data is None else data
    bp = data["bp"].astype(np.float64)
    lin = 10 ** bp
    rel = np.log10(lin / lin.sum(-1, keepdims=True))
    F = pd.concat([region_band_features(bp).add_prefix("abs_"),
                   region_band_features(rel).add_prefix("rel_")], axis=1)
    return data["meta"], zscore_per_session(F, data["meta"])


# --------------------------------------------------------------------------- #
# OLD_PIPELINE: on-disk feature cache (not used by experiments/run_nsga2.py).
# Until commit 7500da9, `python features.py` built the cache and run_nsga2.py
# read it through workload_features(). data_preparation.prepare_neuroergonomics now
# computes the band power in memory; the cache remains for EDA (eda/eda.ipynb).
# --------------------------------------------------------------------------- #
# Old pipeline: where build_feature_cache writes and load_feature_cache reads.
CACHE_PATH = Path(__file__).resolve().parent / "eda" / "cache" / "spectral_features.npz"


def _extract(subject, session, condition):
    """Per-epoch features of one recording, for build_feature_cache.

    Old pipeline: its 'bp' part now lives inline in
    data_preparation.prepare_neuroergonomics; 'region_psd', 'ptp' and 'rms' were only
    ever used for EDA."""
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

    Old pipeline: this was README step 1 (`python features.py`), and run_nsga2.py
    read the resulting .npz through workload_features() until commit 7500da9.
    data_preparation.prepare_neuroergonomics now computes the same 'bp' (sessions 1-2,
    MATB conditions only) in memory, so the cache is only used for EDA.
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
    """Load the cache written by build_feature_cache.

    Old pipeline: read by workload_features() when called without data, which
    is how run_nsga2.py got its features before commit 7500da9."""
    z = np.load(path, allow_pickle=False)
    meta = pd.DataFrame({k[5:]: z[k] for k in z.files if k.startswith("meta_")})
    out = {k: z[k] for k in z.files if not k.startswith("meta_")}
    out["meta"] = meta
    return out


if __name__ == "__main__":
    data = build_feature_cache(force=True)
    print(data["meta"].groupby(["session", "condition"]).size())
