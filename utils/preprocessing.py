"""Dataset-independent signal preprocessing functions. NumPy/SciPy only.

Signal functions (filtering, referencing, epoching, rejection, z-scoring) take
plain arrays whose last two axes are (n_channels, n_times), so they work on
continuous data (n_channels, n_times) and on epochs (n_epochs, n_channels,
n_times) alike. Filters are zero-phase (forward-backward).

Outlier-detection functions take a feature matrix (n_samples, n_features), e.g.
one row per epoch, and use no labels. Apply them per subject-session with
outliers_per_group.

Dataset-specific pipelines are composed from these in notebooks or scripts.
"""
import numpy as np
from math import gcd

from scipy.signal import butter, filtfilt, iirnotch, resample_poly, sosfiltfilt
from scipy.stats import beta, chi2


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


def resample(x, sfreq, new_sfreq):
    """Resample along the last axis from sfreq to new_sfreq (polyphase FIR with
    built-in anti-aliasing low-pass). Both rates must be integers."""
    up, down = int(new_sfreq), int(sfreq)
    g = gcd(up, down)
    return resample_poly(x, up // g, down // g, axis=-1)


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


# --------------------------------------------------------------------------- #
# Outlier detection (feature matrices, no labels)
# --------------------------------------------------------------------------- #
def mahalanobis_distance(X):
    """Squared Mahalanobis distance of every row of X (n_samples, n_features)
    to the sample mean:  d_i^2 = (x_i - mu)^T Sigma^-1 (x_i - mu).

    mu and Sigma are the classical estimates from X itself (so strong outliers
    also inflate Sigma; see the report's limitations). The pseudo-inverse keeps a
    near-singular Sigma (e.g. collinear features) from failing.
    """
    X = np.asarray(X, dtype=float)
    centred = X - X.mean(axis=0)
    cov = centred.T @ centred / (len(X) - 1)
    return np.einsum("ij,jk,ik->i", centred, np.linalg.pinv(cov), centred)


def mahalanobis_outliers(X, alpha=0.05, reference="beta"):
    """Boolean mask of rows whose d^2 exceeds the (1 - alpha) quantile of a
    reference distribution (P = n_features, n = n_samples).

    reference="beta" (default) : the exact in-sample distribution,
        n d^2 / (n-1)^2 ~ Beta(P/2, (n-P-1)/2) (Gnanadesikan & Kettenring, 1972),
        which flags alpha of clean Gaussian rows at any n.
    reference="chi2" : d^2 > chi^2_{P, 1-alpha}, the textbook rule. It assumes mu and
        Sigma are known; estimated from X itself with n not >> P, d^2 is bounded
        by (n-1)^2/n and the rule flags fewer than alpha of clean rows
        (about 3.9% instead of 5% for n=450, P=50; about 0.9% for n=120).
    """
    X = np.asarray(X, dtype=float)
    n, p = X.shape
    if reference == "chi2":
        threshold = chi2.ppf(1 - alpha, df=p)
    elif reference == "beta":
        threshold = (n - 1) ** 2 / n * beta.ppf(1 - alpha, p / 2, (n - p - 1) / 2)
    else:
        raise ValueError(f"reference must be 'chi2' or 'beta', got {reference!r}")
    return mahalanobis_distance(X) > threshold


def knn_outlierness(X, k=5):
    """Local k-NN outlierness O_k of every row of X (n_samples, n_features).

    D_k(x_i) = mean Euclidean distance from x_i to its k nearest neighbours
    N_k(x_i) (excluding itself);  O_k(x_i) = D_k(x_i) / mean_{x_j in N_k(x_i)} D_k(x_j).
    O_k ~ 1 inside a cluster and >> 1 for a point more isolated than its
    neighbours. Distances depend on feature scale, so standardise X first.
    """
    X = np.asarray(X, dtype=float)
    if not 1 <= k < len(X):
        raise ValueError(f"k must be between 1 and n_samples - 1 ({len(X) - 1}), got {k}")
    sq = (X ** 2).sum(axis=1)
    dist = np.sqrt(np.maximum(sq[:, None] + sq[None, :] - 2 * X @ X.T, 0.0))
    np.fill_diagonal(dist, np.inf)                              # exclude the point itself
    neighbours = np.argpartition(dist, k - 1, axis=1)[:, :k]    # indices of N_k(x_i)
    d_k = np.take_along_axis(dist, neighbours, axis=1).mean(axis=1)
    return d_k / d_k[neighbours].mean(axis=1)


def knn_outliers(X, k=5, threshold=1.0, quantile=None):
    """Boolean mask of rows with O_k > threshold.

    threshold=1.0 is the textbook rule ("more isolated than its neighbours"),
    but by construction it flags roughly half of ordinary data, so it suits
    flagging for review rather than rejection.
    quantile : if given (e.g. 0.95), the threshold is that quantile of O_k in X
               instead, so the top (1 - quantile) of rows are rejected, e.g. to
               match the 5% rate of mahalanobis_outliers(alpha=0.05).
    """
    o = knn_outlierness(X, k)
    if quantile is not None:
        threshold = np.quantile(o, quantile)
    return o > threshold


def outliers_per_group(X, groups, detector, **kwargs):
    """Run an outlier detector separately within each group (e.g. each
    subject-session) and return one mask aligned with the rows of X.

    groups   : (n_samples,) group label of every row, or (n_samples, n_keys)
               for compound keys, e.g. meta[["subject", "session"]].
    detector : e.g. mahalanobis_outliers or knn_outliers; kwargs are passed on.
    """
    X = np.asarray(X, dtype=float)
    _, group_idx = np.unique(np.asarray(groups), axis=0, return_inverse=True)
    group_idx = group_idx.ravel()
    mask = np.zeros(len(X), dtype=bool)
    for g in np.unique(group_idx):
        rows = group_idx == g
        mask[rows] = detector(X[rows], **kwargs)
    return mask
