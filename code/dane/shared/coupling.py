"""Correlation and coherence of two traces on one grid, with circular-shift nulls; lick rate and
lick-bout masks.

Moved here in the 2026-12 reorganization from three places that each had a copy or a variant:

* ``analysis.signal_correlation`` (M-4): :func:`xcorr_shift_null`, :func:`coherence_shift_null`
  and its per-session measures (``pair_measures``, now :func:`pair_measures` with the shifts
  passed in, so any random scheme can feed it).
* ``docs/dane_ports/m14_effectors_raw.py`` (M-14): :func:`masked_circular_r`, the masked
  measures, :func:`lick_rate`, :func:`bout_masks`; ``m14_gocue_check.py``: :func:`cue_mask`.
* ``docs/dane_ports/m17_contralateral_raw.py`` (M-17) used M-4's ``pair_measures``.

Used by ``analysis.signal_relations`` and ``analysis.signal_relations_supp``. The lick rate every stage uses is
``shared.movement_kernel.lick_rate`` (review L-1: 40 ms refractory, per 50 ms bin, smoothing causal only);
:func:`lick_rate` here (all licks, Gaussian, acausal) is kept for the old modules only.

Conventions
-----------
* ``(a, b)``: + lag = ``a`` later than ``b``. The null shifts one trace circularly against the
  other by at least ``min_shift_s`` (``shared.signal.circular_shifts``), which keeps each trace's
  autocorrelation and removes their alignment.
* Masks select samples by the time of ``b``: the masked r at lag ``k`` is the Pearson r of
  ``(a[t + k], b[t])`` over ``t`` in the mask.
* ``r0`` (zero-lag r) is the primary measure. ``peak_r`` is the largest |r| within +-``maxlag_s``
  with its sign; it flips sign in sessions with weak coupling, and its lag is not interpretable
  under the 3 Hz zero-phase filter of the FIP traces (kept for sensitivity and legacy tables).
"""

from typing import Dict, Optional, Sequence, Tuple

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from scipy import signal as sps
from scipy.ndimage import gaussian_filter1d

from shared.signal import circular_shifts, circular_xcorr, norm_xcorr
from shared.stats import shift_p, shift_z

__all__ = ["session_seed", "xcorr_shift_null", "coherence_shift_null", "masked_circular_r",
           "pair_measures", "lick_rate", "bout_masks", "cue_mask", "MEASURES_R", "MEASURES_COH"]

#: per-mask measures of :func:`pair_measures`
MEASURES_R = ["r0", "peak_r", "peak_lag", "null_peak", "peak_effect", "p_peak", "r0_null_sd",
              "r0_effect", "p_r0"]
#: coherence measures (the "all" row only)
MEASURES_COH = ["coh_band", "coh_null", "coh_effect", "p_coh", "z_coh"]


def session_seed(seed: int, subject_id, ses_idx: str) -> list:
    """Seed of a session's own generator (M-14's): ``[seed, subject, yyyymmdd]``, so a session's
    null does not depend on which other sessions are selected or their order."""
    return [int(seed), int(subject_id), int(str(ses_idx)[-10:].replace("-", ""))]


# --------------------------------------------------------------------------------------
# cross-correlation and coherence nulls (M-4)
# --------------------------------------------------------------------------------------
def xcorr_shift_null(a, b, fs, maxlag=3.0, n_shift=200, min_shift_s=60.0, rng=None, shifts=None):
    """:func:`shared.signal.norm_xcorr` plus a circular-shift null of the whole curve (``b``
    shifted). ``shifts`` (samples) overrides the draw from ``rng``.

    Returns ``(lags_s, r, null)`` with ``null`` of shape ``(n_shift, len(lags_s))``.
    """
    lags, r = norm_xcorr(a, b, fs, maxlag)
    circ = circular_xcorr(a, b)
    n = len(circ)
    lag_i = np.round(lags * fs).astype(np.int64)
    if shifts is None:
        shifts = circular_shifts(n, fs, n_shift, min_shift_s, rng)
    return lags, r, circ[(np.asarray(shifts)[:, None] + lag_i[None, :]) % n]


def _welch_ffts(x, nperseg):
    """FFT of each Welch segment (Hann window, constant detrend, 50% overlap), as
    ``scipy.signal.coherence`` with its defaults takes them."""
    step = nperseg // 2
    nseg = (len(x) - nperseg) // step + 1
    seg = sliding_window_view(np.asarray(x, float), nperseg)[::step][:nseg]
    seg = seg - seg.mean(1, keepdims=True)
    return np.fft.rfft(seg * sps.get_window("hann", nperseg), axis=1)


def _segments_ok(x, nperseg):
    """Welch segments of :func:`_welch_ffts` that hold no missing (NaN) sample."""
    step = nperseg // 2
    nseg = (len(x) - nperseg) // step + 1
    bad = ~np.isfinite(np.asarray(x, float))
    return ~sliding_window_view(bad, nperseg)[::step][:nseg].any(1)


def coherence_shift_null(a, b, fs, nperseg=1024, n_shift=200, min_shift_s=60.0, rng=None,
                         shifts=None, method="fft"):
    """Magnitude-squared coherence (Welch) plus a circular-shift null (``b`` rolled).

    ``method="scipy"`` is M-4's loop (one ``scipy.signal.coherence`` per shift; null float32).
    ``method="fft"`` takes the segment FFTs once per shift and reuses ``a``'s: the same numbers
    to ~1e-15, about 15x faster (null float64).

    Missing samples (NaN; review F-1 / IMP-2): a Welch segment that holds one, in ``a`` or in the
    (shifted) ``b``, is left out of the averages (``method="fft"`` only). Without NaN nothing changes.

    Returns ``(f, coh, null)`` with ``null`` of shape ``(n_shift, len(f))``.
    """
    a = np.asarray(a, float)
    b = np.asarray(b, float)
    if shifts is None:
        shifts = circular_shifts(len(b), fs, n_shift, min_shift_s, rng)
    if not (np.isfinite(a).all() and np.isfinite(b).all()):
        f = np.fft.rfftfreq(nperseg, 1.0 / fs)
        oka = _segments_ok(a, nperseg)
        fa = _welch_ffts(np.nan_to_num(a), nperseg)        # segments with a NaN are not used below

        def coh_nan(y):
            ok = oka & _segments_ok(y, nperseg)
            if not ok.any():
                return np.full(len(f), np.nan)
            fb = _welch_ffts(np.nan_to_num(y), nperseg)[ok]
            fa_ = fa[ok]
            return (np.abs((np.conj(fa_) * fb).mean(0)) ** 2
                    / ((np.abs(fa_) ** 2).mean(0) * (np.abs(fb) ** 2).mean(0)))

        coh = coh_nan(b)
        null = np.empty((len(shifts), len(f)))
        for i, s in enumerate(shifts):
            null[i] = coh_nan(np.roll(b, s))
        return f, coh, null
    if method == "scipy":
        f, coh = sps.coherence(a, b, fs=fs, nperseg=nperseg)
        null = np.empty((len(shifts), len(f)), np.float32)
        for i, s in enumerate(shifts):
            null[i] = sps.coherence(a, np.roll(b, s), fs=fs, nperseg=nperseg)[1]
        return f, coh, null
    f = np.fft.rfftfreq(nperseg, 1.0 / fs)
    fa = _welch_ffts(a, nperseg)
    paa = (np.abs(fa) ** 2).mean(0)

    def coh_of(y):
        fb = _welch_ffts(y, nperseg)
        return np.abs((np.conj(fa) * fb).mean(0)) ** 2 / (paa * (np.abs(fb) ** 2).mean(0))

    coh = coh_of(b)
    null = np.empty((len(shifts), len(f)))
    for i, s in enumerate(shifts):
        null[i] = coh_of(np.roll(b, s))
    return f, coh, null


# --------------------------------------------------------------------------------------
# masked correlation (M-14)
# --------------------------------------------------------------------------------------
def _cc(x, y):
    """sum_t x[t + k] y[t] for every circular k."""
    n = len(x)
    return np.fft.irfft(np.fft.rfft(x) * np.conj(np.fft.rfft(y)), n)


def masked_circular_r(a, b, m):
    """Pearson r of (a[t + k], b[t]) over t with m[t], for every circular shift k of ``a``.
    All NaN when ``b`` is constant in the mask (e.g. lick rate outside lick bouts).

    Missing samples (NaN; review F-1 / IMP-2): at each shift only the pairs with both values present
    count (exact Pearson r over those pairs). Without NaN the computation is unchanged."""
    a = np.asarray(a, float)
    b = np.asarray(b, float)
    m = np.asarray(m, float)
    va, vb = np.isfinite(a), np.isfinite(b)
    if not (va.all() and vb.all()):
        a0, b0 = np.where(va, a, 0.0), np.where(vb, b, 0.0)
        va = va.astype(float)
        mb = m * vb
        N = np.rint(_cc(va, mb))
        Sa, Saa = _cc(a0, mb), _cc(a0 * a0, mb)
        Sb, Sbb, Sab = _cc(va, mb * b0), _cc(va, mb * b0 * b0), _cc(a0, mb * b0)
        with np.errstate(invalid="ignore", divide="ignore"):
            var_a = Saa - Sa ** 2 / N
            var_b = Sbb - Sb ** 2 / N
            r = (Sab - Sa * Sb / N) / np.sqrt(np.clip(var_a * var_b, 1e-300, None))
        bad = (N < 3) | (var_b <= 1e-9 * np.maximum(Sbb, 1e-300)) | (var_a <= 1e-9 * np.maximum(Saa, 1e-300))
        return np.where(bad, np.nan, r)
    N = m.sum()
    Sb, Sbb = (m * b).sum(), (m * b * b).sum()
    Sa, Saa, Sab = _cc(a, m), _cc(a * a, m), _cc(a, m * b)
    num = Sab - Sa * Sb / N
    var_b = Sbb - Sb ** 2 / N
    if N < 3 or var_b <= 1e-9 * max(Sbb, 1e-300):
        return np.full(len(a), np.nan)
    den = np.sqrt(np.clip((Saa - Sa ** 2 / N) * var_b, 1e-300, None))
    return num / den


def _r_measures(xc, null, lags, k_lag):
    """M-14's per-mask measures from an observed curve and its null (rows = shifts)."""
    if not np.isfinite(xc).any():
        return {k: np.nan for k in MEASURES_R + ["null_peak_95", "z_peak"]}
    k = int(np.argmax(np.abs(xc)))
    null_peak = np.abs(null).max(1)
    null_r0 = null[:, k_lag]
    return dict(r0=xc[k_lag], peak_r=xc[k], peak_lag=lags[k],
                null_peak=np.median(null_peak), peak_effect=abs(xc[k]) - np.median(null_peak),
                p_peak=(1 + (null_peak >= abs(xc[k])).sum()) / (1 + len(null_peak)),
                r0_null_sd=null_r0.std(), r0_effect=xc[k_lag] - null_r0.mean(),
                p_r0=(1 + (np.abs(null_r0) >= abs(xc[k_lag])).sum()) / (1 + len(null_r0)),
                null_peak_95=np.percentile(null_peak, 95),
                z_peak=shift_z(abs(xc[k]), null_peak))


def pair_measures(a, b, fs, xc_shifts, coh_shifts=None, masks=None, coh_ab=None, maxlag_s=3.0,
                  nperseg=1024, band_hz=(0.02, 2.0), bands=None, coh_method="fft"):
    """Correlation (per mask) and coherence (all time) of one session and pair ``(a, b)``.

    Parameters
    ----------
    a, b : array_like
        Equal-length traces on one grid; + lag = ``a`` later.
    xc_shifts : array of int
        Circular shifts (samples) for the correlation null, the same for every mask.
    coh_shifts : array of int, optional
        Shifts for the coherence null; ``None`` skips coherence.
    masks : dict, optional
        ``{name: bool array or None}``; ``None`` (the ``"all"`` entry) uses
        :func:`xcorr_shift_null` (non-circular observed curve, as M-4), a mask uses
        :func:`masked_circular_r` (circular, as M-14). Default ``{"all": None}``.
    coh_ab : tuple, optional
        The pair for the coherence (second one rolled); default ``(a, b)``.
    band_hz, bands
        Coherence band tested (inclusive) and named bands ``{name: (lo, hi)}`` (``[lo, hi)``).

    Returns
    -------
    rows : dict
        ``{mask: measures}``: :data:`MEASURES_R` plus ``null_peak_95`` and ``z_peak``; the
        ``"all"`` entry (if present) adds :data:`MEASURES_COH` and per band ``coh[<b>]``,
        ``coh_effect[<b>]``, ``p_coh[<b>]`` when coherence is run.
    curves : dict
        ``xc[mask]``, ``xc_null[mask]`` (2.5 / 97.5 percentiles per lag), and with coherence
        ``f``, ``coh``, ``coh_null`` (95th percentile per frequency).
    """
    masks = {"all": None} if masks is None else masks
    n = len(a)
    k_lag = int(round(maxlag_s * fs))
    lag_i = np.arange(-k_lag, k_lag + 1)
    lags = lag_i / fs
    shifts = np.asarray(xc_shifts)
    rows, curves = {}, dict(xc={}, xc_null={})
    for name, m in masks.items():
        if m is None:
            _, xc, null = xcorr_shift_null(a, b, fs, maxlag_s, shifts=shifts)
        else:
            circ = masked_circular_r(a, b, m)
            xc = circ[lag_i % n]
            null = circ[(shifts[:, None] + lag_i[None, :]) % n]
        rows[name] = _r_measures(xc, null, lags, k_lag)
        curves["xc"][name] = xc
        curves["xc_null"][name] = (np.percentile(null, [2.5, 97.5], axis=0)
                                   if np.isfinite(null).any() else np.full((2, len(lags)), np.nan))
    if coh_shifts is not None:
        ca, cb = (a, b) if coh_ab is None else coh_ab
        f, coh, coh_null = coherence_shift_null(ca, cb, fs, nperseg, shifts=np.asarray(coh_shifts),
                                                method=coh_method)
        in_band = (f >= band_hz[0]) & (f <= band_hz[1])
        band_obs, band_null = coh[in_band].mean(), coh_null[:, in_band].mean(1)
        row = dict(coh_band=band_obs, coh_null=np.median(band_null),
                   coh_effect=band_obs - np.median(band_null), p_coh=shift_p(band_obs, band_null),
                   z_coh=shift_z(band_obs, band_null))
        for bname, (lo, hi) in (bands or {}).items():
            sel = (f >= lo - 1e-9) & (f < hi)
            b_obs, b_null = coh[sel].mean(), coh_null[:, sel].mean(1)
            row.update({f"coh[{bname}]": b_obs, f"coh_effect[{bname}]": b_obs - np.median(b_null),
                        f"p_coh[{bname}]": shift_p(b_obs, b_null)})
        rows.setdefault("all", {}).update(row)
        curves.update(f=f, coh=coh, coh_null=np.percentile(coh_null, 95, axis=0))
    return rows, curves


# --------------------------------------------------------------------------------------
# licks (M-14) and cue periods (M-14 go-cue check)
# --------------------------------------------------------------------------------------
def lick_rate(licks, t0: float, n: int, fs: float = 20.0, sigma_s: float = 0.1) -> np.ndarray:
    """Lick rate (Hz) on a grid of ``n`` samples from ``t0``: licks per bin x ``fs``, Gaussian
    smoothing with SD ``sigma_s`` (zero beyond the grid). Old modules only: the stages use
    ``shared.movement_kernel.lick_rate`` (review L-1; this one is acausal and keeps every lick)."""
    k = np.floor((np.asarray(licks, float) - t0) * fs + 0.5).astype(np.int64)
    k = k[(k >= 0) & (k < n)]
    counts = np.bincount(k, minlength=n).astype(float) * fs
    return gaussian_filter1d(counts, sigma_s * fs, mode="constant")


def bout_masks(licks, t, gap_s: float = 0.7, pad_s: float = 0.025, guard_s: float = 0.5):
    """Inside / outside lick bouts on the sample times ``t``.

    Licks split into bouts at gaps > ``gap_s``. Inside = a bout's span +- ``pad_s`` (a one-lick
    bout keeps its bin); outside = more than ``guard_s`` from any bout; the guard is in neither.
    Returns ``(inside, outside, n_bouts)``.
    """
    licks = np.sort(np.asarray(licks, float))
    t = np.asarray(t, float)
    inside = np.zeros(len(t), bool)
    near = np.zeros(len(t), bool)
    if len(licks) == 0:
        return inside, ~near, 0
    breaks = np.where(np.diff(licks) > gap_s)[0]
    on = np.r_[licks[0], licks[breaks + 1]]
    off = np.r_[licks[breaks], licks[-1]]
    for a, b in zip(on, off):
        inside |= (t >= a - pad_s) & (t <= b + pad_s)
        near |= (t >= a - guard_s) & (t <= b + guard_s)
    return inside, ~near, len(on)


def cue_mask(cues, t, pre_s: float = 0.5, post_s: float = 3.0) -> np.ndarray:
    """True outside ``[cue - pre_s, cue + post_s)`` of every go cue (``t`` sorted)."""
    cues = np.asarray(cues, float)
    cues = cues[np.isfinite(cues)]
    t = np.asarray(t, float)
    near = np.zeros(len(t), bool)
    for a, b in zip(np.searchsorted(t, cues - pre_s), np.searchsorted(t, cues + post_s)):
        near[a:b] = True
    return ~near
