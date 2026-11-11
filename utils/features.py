"""Feature extraction: Welch PSD, band power, region x band EEG features,
per-session z-scoring, physiological (GSR / PPG) epoch features and an on-disk
feature cache (MATB only).

EEG functions default to the MATB channel order (utils.dataloader.CHANNELS); pass
`channels=` for other montages. Channels whose band power is NaN (e.g. bad
channels) are left out of the region averages.

Data loading lives in utils/dataloader.py. The on-disk feature cache is kept in the
OLD_PIPELINE section at the bottom; experiments/run_nsga2.py no longer uses it.
"""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.signal import find_peaks, welch

from utils.dataloader import CHANNELS, CONDITIONS, SFREQ, load_array, recordings  # load_array, recordings: OLD_PIPELINE only
from utils.preprocessing import bandpass_filter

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


def region_band_features(bp, channels=CHANNELS):
    """Average log band power within each region -> DataFrame of 25 features
    named '<region>_<band>' (e.g. 'frontal_theta'). `channels` names the channel
    axis of bp; NaN channels (e.g. bad channels) are skipped in the average."""
    cols = {}
    for region, chs in REGIONS.items():
        idx = [channels.index(c) for c in chs]
        for b, band in enumerate(BANDS):
            vals = bp[:, idx, b]
            cols[f"{region}_{band}"] = np.nanmean(vals, 1) if np.isnan(vals).any() else vals.mean(1)
    return pd.DataFrame(cols)


def zscore_per_session(F, meta, by=("subject", "session")):
    """z-score every feature within each subject-session (or each group of the meta
    columns `by`), using that group's task (or test) epochs only. Needs no labels, so
    it also applies to session 3. A feature that is constant within a group (e.g. no
    skin-conductance responses at all) becomes 0 there instead of NaN.
    Use by=("subject",) when the classes are sessions (cog_bci): z-scoring each
    session separately would remove the very difference between classes."""
    out = F.copy()
    for _, idx in meta.groupby(list(by)).groups.items():
        task = idx[meta.loc[idx, "condition"].to_numpy() != "RS"]
        std = F.loc[task].std()
        out.loc[idx] = (F.loc[idx] - F.loc[task].mean()) / std.where(std > 0, 1.0)
    return out


def workload_features(data=None, channels=CHANNELS, extra=None, zscore_by=("subject", "session")):
    """The 50 EEG candidate features used for feature selection: log absolute and log
    relative power for 5 regions x 5 bands ('abs_frontal_theta', 'rel_parietal_alpha',
    ...), plus any `extra` per-epoch features (DataFrame aligned with data["meta"],
    e.g. physiological ones), all z-scored per session (per group of the meta columns
    `zscore_by`, see zscore_per_session). Returns (meta, features).

    data=None falls back to the old on-disk cache (see OLD_PIPELINE)."""
    data = load_feature_cache() if data is None else data
    bp = data["bp"].astype(np.float64)
    lin = 10 ** bp
    rel = np.log10(lin / lin.sum(-1, keepdims=True))
    F = pd.concat([region_band_features(bp, channels).add_prefix("abs_"),
                   region_band_features(rel, channels).add_prefix("rel_")], axis=1)
    if extra is not None:
        F = pd.concat([F, extra.reset_index(drop=True).set_axis(F.index)], axis=1)
    return data["meta"], zscore_per_session(F, data["meta"], zscore_by)


# --------------------------------------------------------------------------- #
# Physiological epoch features (GSR / PPG), dataset-independent
# --------------------------------------------------------------------------- #
def _epoch_windows(n_epochs, epoch_samples, window_samples, n_samples):
    """(start, stop) of a window centred on every epoch, clipped to [0, n_samples)."""
    centre = np.arange(n_epochs) * epoch_samples + epoch_samples // 2
    start = np.clip(centre - window_samples // 2, 0, n_samples)
    return start, np.clip(start + window_samples, 0, n_samples)


def gsr_epoch_features(gsr, sfreq, n_epochs, epoch_s=2.0, window_s=20.0):
    """Skin-conductance features for consecutive epochs of a GSR segment (µS).

    gsr is low-pass filtered (2 Hz). gsr_scl = mean tonic level within each epoch;
    gsr_scr_rate = skin-conductance responses per minute in a window_s window centred
    on the epoch (clipped to the segment). SCRs are detected on the phasic component
    (0.05-2 Hz, slow tonic drift removed) as peaks above mean + 0.02 SD of the segment
    (Mishra et al., 2026), at least 1 s apart and with >= 0.01 µS prominence (the usual
    minimum SCR amplitude).
    """
    raw = np.asarray(gsr, dtype=float)
    x = bandpass_filter(raw, sfreq, h_freq=2.0, order=2)
    phasic = bandpass_filter(raw, sfreq, 0.05, 2.0, order=2)
    n_ep = int(round(epoch_s * sfreq))
    scl = x[:n_epochs * n_ep].reshape(n_epochs, n_ep).mean(1)
    peaks, _ = find_peaks(phasic, height=phasic.mean() + 0.02 * phasic.std(),
                          distance=int(sfreq), prominence=0.01)
    start, stop = _epoch_windows(n_epochs, n_ep, int(round(window_s * sfreq)), len(x))
    count = np.searchsorted(peaks, stop) - np.searchsorted(peaks, start)
    return pd.DataFrame({"gsr_scl": scl, "gsr_scr_rate": count / ((stop - start) / sfreq / 60)})


def ppg_epoch_features(ppg, sfreq, n_epochs, epoch_s=2.0, window_s=20.0):
    """Cardiac features for consecutive epochs of a PPG segment.

    ppg is band-passed (0.5-8 Hz) and systolic peaks are detected (>= 0.33 s apart,
    i.e. <= 180 bpm). In a window_s window centred on each epoch (clipped to the
    segment): ppg_hr = 60 / mean inter-beat interval (bpm) and ppg_rmssd = RMS of
    successive inter-beat-interval differences (ms). Intervals outside 0.33-1.5 s are
    discarded; windows with too few beats get NaN.
    """
    x = bandpass_filter(np.asarray(ppg, dtype=float), sfreq, 0.5, 8.0, order=2)
    peaks, _ = find_peaks(x, distance=int(0.33 * sfreq), prominence=0.3 * x.std())
    hr, rmssd = _hr_rmssd(peaks, sfreq, n_epochs, len(x), epoch_s, window_s)
    return pd.DataFrame({"ppg_hr": hr, "ppg_rmssd": rmssd})


def ecg_epoch_features(ecg, sfreq, n_epochs, epoch_s=2.0, window_s=20.0):
    """Cardiac features for consecutive epochs of an ECG segment (µV).

    ecg is band-passed (5-30 Hz, the QRS band) and its polarity set so that R-peaks
    point up (sign of the larger of |max| and |min|). R-peaks: >= 0.33 s apart and
    prominence >= 1.5 SD. Then as ppg_epoch_features, in a window_s window centred on
    each epoch (clipped to the segment): ecg_hr (bpm) and ecg_rmssd (ms).
    """
    x = bandpass_filter(np.asarray(ecg, dtype=float), sfreq, 5.0, 30.0, order=2)
    if np.abs(x.min()) > np.abs(x.max()):
        x = -x
    peaks, _ = find_peaks(x, distance=int(0.33 * sfreq), prominence=1.5 * x.std())
    hr, rmssd = _hr_rmssd(peaks, sfreq, n_epochs, len(x), epoch_s, window_s)
    return pd.DataFrame({"ecg_hr": hr, "ecg_rmssd": rmssd})


def _hr_rmssd(peaks, sfreq, n_epochs, n_samples, epoch_s, window_s):
    """Heart rate (bpm) and RMSSD (ms) from beat positions (samples), in a window_s
    window centred on each epoch. Inter-beat intervals outside 0.33-1.5 s are discarded;
    windows with too few beats get NaN."""
    ibi = np.diff(peaks) / sfreq                        # interval ending at peaks[1:]
    ok = (ibi >= 0.33) & (ibi <= 1.5)
    beat_t = peaks[1:]
    n_ep = int(round(epoch_s * sfreq))
    start, stop = _epoch_windows(n_epochs, n_ep, int(round(window_s * sfreq)), n_samples)
    hr, rmssd = np.full(n_epochs, np.nan), np.full(n_epochs, np.nan)
    for i in range(n_epochs):
        sel = (beat_t >= start[i]) & (beat_t < stop[i])
        w = ibi[sel & ok]
        if len(w) >= 2:
            hr[i] = 60.0 / w.mean()
        consecutive = ibi[sel][1:][ok[sel][1:] & ok[sel][:-1]] - ibi[sel][:-1][ok[sel][1:] & ok[sel][:-1]]
        if len(consecutive) >= 2:
            rmssd[i] = 1000 * np.sqrt(np.mean(consecutive ** 2))
    return hr, rmssd


# --------------------------------------------------------------------------- #
# OLD_PIPELINE: on-disk feature cache (not used by experiments/run_nsga2.py).
# Until commit 7500da9, `python features.py` (now `python -m utils.features`) built the cache and run_nsga2.py
# read it through workload_features(). utils.data_preparation.prepare_neuroergonomics now
# computes the band power in memory; the cache remains for EDA (eda/eda.ipynb).
# --------------------------------------------------------------------------- #
# Old pipeline: where build_feature_cache writes and load_feature_cache reads.
CACHE_PATH = Path(__file__).resolve().parents[1] / "eda" / "cache" / "spectral_features.npz"


def _extract(subject, session, condition):
    """Per-epoch features of one recording, for build_feature_cache.

    Old pipeline: its 'bp' part now lives inline in
    utils.data_preparation.prepare_neuroergonomics; 'region_psd', 'ptp' and 'rms' were only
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

    Old pipeline: this was README step 1 (`python -m utils.features`), and run_nsga2.py
    read the resulting .npz through workload_features() until commit 7500da9.
    utils.data_preparation.prepare_neuroergonomics now computes the same 'bp' (sessions 1-2,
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
