"""Dataset-independent signal preprocessing functions. NumPy/SciPy only.

Every function takes plain arrays whose last two axes are (n_channels, n_times),
so it works on continuous data (n_channels, n_times) and on epochs
(n_epochs, n_channels, n_times) alike. Filters are zero-phase (forward-backward).
Dataset-specific pipelines are composed from these in notebooks or scripts.
"""
import numpy as np
from scipy.signal import butter, filtfilt, iirnotch, sosfiltfilt


# --------------------------------------------------------------------------- #
# Filtering
# --------------------------------------------------------------------------- #
def bandpass_filter(x, sfreq, l_freq=None, h_freq=None, order=4):
    """Zero-phase Butterworth filter along the last axis.

    l_freq only -> high-pass, h_freq only -> low-pass, both -> band-pass.
    """
    if l_freq is None and h_freq is None:
        raise ValueError("give l_freq, h_freq or both")
    if l_freq is None:
        sos = butter(order, h_freq, btype="lowpass", fs=sfreq, output="sos")
    elif h_freq is None:
        sos = butter(order, l_freq, btype="highpass", fs=sfreq, output="sos")
    else:
        sos = butter(order, [l_freq, h_freq], btype="bandpass", fs=sfreq, output="sos")
    return sosfiltfilt(sos, x, axis=-1)


def notch_filter(x, sfreq, freq=50.0, harmonics=True, quality=30.0):
    """Remove power-line noise at `freq` (and its harmonics below Nyquist)."""
    freqs = np.arange(freq, sfreq / 2, freq) if harmonics else [freq]
    for f in freqs:
        b, a = iirnotch(f, quality, fs=sfreq)
        x = filtfilt(b, a, x, axis=-1)
    return x


# --------------------------------------------------------------------------- #
# Referencing and channels
# --------------------------------------------------------------------------- #
def rereference(x, ref="average"):
    """Re-reference across channels (axis -2).

    ref: "average" for the common average, or channel index / list of indices
    whose mean becomes the new reference (e.g. linked mastoids).
    """
    if isinstance(ref, str):
        if ref != "average":
            raise ValueError(f"unknown reference {ref!r}")
        reference = x.mean(axis=-2, keepdims=True)
    else:
        reference = x[..., np.atleast_1d(ref), :].mean(axis=-2, keepdims=True)
    return x - reference


def find_bad_channels(x, z_thresh=3.0):
    """Indices of channels whose variance is an outlier (|robust z| > z_thresh).

    x: (n_channels, n_times). The z-score uses the median and MAD of log-variance,
    so a few very noisy channels do not mask each other. Flat channels are flagged.
    """
    var = x.var(axis=-1)
    flat = var <= np.finfo(float).tiny
    log_var = np.log(np.where(flat, np.nan, var))
    med = np.nanmedian(log_var)
    mad = 1.4826 * np.nanmedian(np.abs(log_var - med))
    z = (log_var - med) / mad if mad > 0 else np.zeros_like(log_var)
    return np.flatnonzero(flat | (np.abs(np.nan_to_num(z)) > z_thresh))


# --------------------------------------------------------------------------- #
# Epoching and artifact rejection
# --------------------------------------------------------------------------- #
def make_epochs(x, sfreq, length, starts=None, step=None):
    """Cut continuous data (..., n_channels, n_times) into fixed-length epochs.

    length : epoch length in seconds.
    starts : epoch start samples (e.g. trigger samples). If None, consecutive
             windows are taken every `step` seconds (default: `length`, no overlap).
    Returns (n_epochs, ..., n_channels, n_samples); epochs running past the end
    of the data are dropped.
    """
    n = int(round(length * sfreq))
    if starts is None:
        hop = n if step is None else int(round(step * sfreq))
        starts = np.arange(0, x.shape[-1] - n + 1, hop)
    starts = [int(s) for s in starts if 0 <= s and s + n <= x.shape[-1]]
    return np.stack([x[..., s:s + n] for s in starts]) if starts else np.empty((0, *x.shape[:-1], n))


def reject_epochs(epochs, threshold):
    """Boolean mask of epochs to keep: no sample in any channel exceeds
    |threshold| (same units as the data, e.g. 300 for ±300 µV)."""
    return np.abs(epochs).reshape(len(epochs), -1).max(axis=1) <= threshold


# --------------------------------------------------------------------------- #
# Normalisation
# --------------------------------------------------------------------------- #
def zscore(x, axis=-1):
    """Standardise to zero mean and unit variance along `axis` (constant -> 0)."""
    mean = x.mean(axis=axis, keepdims=True)
    std = x.std(axis=axis, keepdims=True)
    return (x - mean) / np.where(std > 0, std, 1.0)
