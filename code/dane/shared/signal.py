"""Generic time-series helpers on a uniform grid (numpy; scipy.signal for the band filters).

Copied unchanged from ``signal_utils`` on the ``movement-da-ne`` branch; only the functions
the movement analyses use. Nothing here knows about FIP, motion energy or the task.

Two kinds of input:

* **Irregular samples** ``(t, y)``: :func:`threshold_onsets`, :func:`bin_to_grid`.
* **A uniform grid** ``x`` with sample ``i`` at ``t0 + i / fs``: :func:`grid_index`,
  :func:`peri_event_grid`, :func:`window_mean_grid`.

Event times: :func:`nearest_partner`, :func:`near_any`.

Per-trial sequences (M-12, copied unchanged from the flat ``signal_utils``):
:func:`rank_corr_shift_null` (Spearman r with a circular-shift null) and
:func:`running_median_detrend`.

Correlation with circular-shift nulls (S-9, moved here from ``analysis.signal_correlation`` and
``analysis.residual_coupling``, where they were identical copies of the flat ``signal_utils``
ones): :func:`norm_xcorr`, :func:`circular_xcorr`, :func:`circular_shifts`,
:func:`band_corr_with_null`. One lag convention: ``norm_xcorr(a, b)`` peaks at **+ lag when
``a`` is later** (``a`` follows ``b``).

``peri_event_grid`` does not censor at neighbouring events unless given ``censor_after``.
"""

from __future__ import annotations

from typing import List, Optional, Sequence, Tuple

import numpy as np
import scipy.fft as _sfft
from scipy import signal as sps

from shared import config as _cfg

__all__ = [
    "zscore", "floor_scale", "threshold_onsets", "bin_to_grid", "grid_index",
    "peri_event_grid", "window_mean_grid", "nearest_partner", "near_any", "norm_xcorr",
    "circular_xcorr", "circular_shifts", "band_corr_with_null", "band_corr_multitaper", "longest_common_run",
    "sosfiltfilt_even_runs", "rank_corr_shift_null",
    "running_median_detrend", "in_gaps", "sosfiltfilt_runs", "finite_runs",
]


def zscore(y, ddof: int = 1) -> np.ndarray:
    """Z-score a 1-D array, ignoring NaNs.

    ``ddof=1`` matches ``aind_dynamic_foraging_data_utils.enrich_dfs.zscore_fip``
    (``scipy.stats.zscore(x, ddof=1, nan_policy='omit')``), so a trace z-scored here and the
    same trace's ``data_z`` column agree. Returns the mean-centred array when the SD is zero or
    not finite.
    """
    y = np.asarray(y, float)
    sd = np.nanstd(y, ddof=ddof)
    if not np.isfinite(sd) or sd == 0:
        return y - np.nanmean(y)
    return (y - np.nanmean(y)) / sd


def floor_scale(y, floor_pct: float = 1.0, ddof: int = 1) -> np.ndarray:
    """SDs above a low percentile, clipped at 0: ``max(0, y - percentile(y, floor_pct)) / SD``.

    For a non-negative signal whose quiet level sits well below its mean (e.g. motion energy),
    this puts the quiet level near 0 instead of below it, with the same divisor as
    :func:`zscore`: within one series it is the z-score shifted by a constant (and clipped for the
    lowest ``floor_pct`` %). NaNs are ignored and kept.
    """
    y = np.asarray(y, float)
    return np.clip(y - np.nanpercentile(y, floor_pct), 0, None) / np.nanstd(y, ddof=ddof)


def threshold_onsets(
    t,
    y,
    z_thresh: float = 2.5,
    refractory: float = 0.5,
    min_run: int = 1,
    already_z: bool = False,
    min_run_s: Optional[float] = None,
) -> np.ndarray:
    """Causal upward threshold crossings of a z-scored trace (no smoothing).

    An onset is the first sample that rises above ``z_thresh`` SD and then stays above for at
    least ``min_run`` samples. That rejects single-sample spikes without smoothing or shifting
    timing. ``refractory`` (s) keeps one onset per bout.

    The refractory rule is a bout rule, not a minimum spacing: a crossing is reported only when
    the previous *crossing* (reported or not) is more than ``refractory`` earlier. A chain of
    crossings each closer than ``refractory`` to the one before gives a single onset however
    long it lasts (crossings every 0.3 s for 3 s with ``refractory=0.5``: one onset). Reported
    onsets are therefore always more than ``refractory`` apart, and usually further.

    Parameters
    ----------
    t, y : array_like
        Timestamps and signal. ``y`` is z-scored here unless ``already_z``.
    z_thresh : float
        Threshold in SD.
    refractory : float
        Gap, s, from the previous crossing that a crossing needs to count as a new onset (see
        above).
    min_run : int
        Samples that must stay above threshold.
    already_z : bool
        True when ``y`` is already z-scored (e.g. a ``data_z`` column).
    min_run_s : float, optional
        The run length in seconds instead, converted with the median sample interval of ``t``;
        overrides ``min_run``.

    Returns
    -------
    numpy.ndarray
        Onset times, in ``t``'s units.
    """
    z = np.asarray(y, float) if already_z else zscore(y)
    if min_run_s is not None:
        min_run = max(1, int(round(min_run_s / np.median(np.diff(np.asarray(t, float))))))
    above = z > z_thresh  # NaN compares False -> below threshold
    idx = np.where((~above[:-1]) & above[1:])[0] + 1
    if min_run > 1 and len(idx):
        idx = np.array(
            [i for i in idx if i + min_run <= len(above) and above[i:i + min_run].all()],
            dtype=int,
        )
    times = np.asarray(t, float)[idx]
    if len(times):
        times = times[np.insert(np.diff(times) > refractory, 0, True)]
    return times


def bin_to_grid(t: np.ndarray, y: np.ndarray, t0: float, fs: float, n: int) -> np.ndarray:
    """Average ``y`` within each bin of a uniform grid; NaN where a bin has no samples.

    Bin ``i`` is centred on ``t0 + i / fs`` and spans ``1 / fs``, so taking a fast signal onto a
    slower grid averages it rather than sampling it (500 Hz motion energy onto 20 Hz averages 25
    frames per bin, where ``np.interp`` would keep one and alias the rest).
    """
    k = np.floor((np.asarray(t, float) - t0) * fs + 0.5).astype(np.int64)
    y = np.asarray(y, float)
    ok = (k >= 0) & (k < n) & np.isfinite(y)
    total = np.bincount(k[ok], weights=y[ok], minlength=n)
    count = np.bincount(k[ok], minlength=n)
    with np.errstate(invalid="ignore", divide="ignore"):
        out = total / count
    out[count == 0] = np.nan
    return out


def grid_index(times, t0: float, fs: float) -> np.ndarray:
    """Nearest grid sample of each time (may fall outside the grid)."""
    return np.round((np.asarray(times, dtype=float) - t0) * fs).astype(np.int64)


def peri_event_grid(x: np.ndarray, t0: float, fs: float, times, lags_s,
                    censor_after=None) -> np.ndarray:
    """Event-aligned segments of a grid signal, shape ``(len(times), len(lags_s))``.

    Samples off the grid, and rows for NaN times, are NaN; a window that runs past either end is
    kept in part.

    Parameters
    ----------
    x : numpy.ndarray
        Signal on the grid.
    t0, fs : float
        Time of sample 0, and sampling rate.
    times : array_like
        Event times.
    lags_s : array_like
        Offsets from each event, s.
    censor_after : array_like, optional
        One time per event; samples at or after it are NaN (e.g. the next go cue, so a cue window
        does not run into the next trial).
    """
    x = np.asarray(x)
    times = np.asarray(times, dtype=float)
    lags_s = np.asarray(lags_s, float)
    lag_i = np.round(lags_s * fs).astype(np.int64)
    out = np.full((len(times), len(lag_i)), np.nan)
    ok = np.isfinite(times)
    if not ok.any():
        return out
    idx = grid_index(times[ok], t0, fs)[:, None] + lag_i
    inside = (idx >= 0) & (idx < len(x))
    seg = np.full(idx.shape, np.nan)
    seg[inside] = x[idx[inside]]
    out[ok] = seg
    if censor_after is not None:
        c = np.asarray(censor_after, float)[:, None]
        with np.errstate(invalid="ignore"):
            out[(times[:, None] + lags_s[None, :]) >= c] = np.nan
    return out


def window_mean_grid(x: np.ndarray, t0: float, fs: float, times, a, b) -> np.ndarray:
    """Mean of a grid signal over ``[time + a, time + b)`` for each time.

    ``a`` and ``b`` are scalars, or one value per time (e.g. ``b`` = each trial's response time
    for a go cue → first lick window). NaN samples inside the window are skipped. The result is
    NaN when the time or a bound is NaN, the window runs off the grid, or fewer than
    :data:`shared.config.MIN_WINDOW_COVERAGE` of its samples are finite (before 2026-12-19: none).
    """
    x = np.asarray(x, float)
    times = np.asarray(times, dtype=float)
    a = np.broadcast_to(np.asarray(a, float), times.shape)
    b = np.broadcast_to(np.asarray(b, float), times.shape)
    out = np.full(len(times), np.nan)
    ok = np.isfinite(times) & np.isfinite(a) & np.isfinite(b)
    i0 = grid_index(times[ok] + a[ok], t0, fs)
    i1 = grid_index(times[ok] + b[ok], t0, fs)
    finite = np.isfinite(x)
    c = np.r_[0.0, np.cumsum(np.where(finite, x, 0.0))]
    cn = np.r_[0, np.cumsum(finite)]
    valid = (i0 >= 0) & (i1 <= len(x)) & (i1 > i0)
    vals = np.full(ok.sum(), np.nan)
    n = cn[i1[valid]] - cn[i0[valid]]
    with np.errstate(invalid="ignore", divide="ignore"):
        full = (n > 0) & (n >= _cfg.MIN_WINDOW_COVERAGE * (i1[valid] - i0[valid]))
        vals[valid] = np.where(full, (c[i1[valid]] - c[i0[valid]]) / n, np.nan)
    out[ok] = vals
    return out


def nearest_partner(t_a, t_b) -> Tuple[np.ndarray, np.ndarray]:
    """For each time in ``t_a``, the index of and signed lag to the nearest time in sorted ``t_b``.

    Returns
    -------
    idx : numpy.ndarray of int
        -1 when ``t_b`` is empty.
    lag : numpy.ndarray
        ``t_b[idx] - t_a`` (positive: the partner comes later); inf when ``t_b`` is empty.
    """
    t_a = np.asarray(t_a, float)
    t_b = np.asarray(t_b, float)
    if len(t_b) == 0:
        return np.full(len(t_a), -1), np.full(len(t_a), np.inf)
    j = np.searchsorted(t_b, t_a)
    lo = np.clip(j - 1, 0, len(t_b) - 1)
    hi = np.clip(j, 0, len(t_b) - 1)
    pick = np.where(np.abs(t_b[hi] - t_a) < np.abs(t_b[lo] - t_a), hi, lo)
    return pick, t_b[pick] - t_a


def near_any(times, refs, lo: float, hi: float) -> np.ndarray:
    """True for each time with at least one ref in ``[time + lo, time + hi]``."""
    refs = np.sort(np.asarray(refs, float))
    times = np.asarray(times, float)
    a = np.searchsorted(refs, times + lo, side="left")
    b = np.searchsorted(refs, times + hi, side="right")
    return b > a


# --------------------------------------------------------------------------------------
# correlation with circular-shift nulls
# --------------------------------------------------------------------------------------
def norm_xcorr(a, b, fs: float, maxlag: float = 3.0) -> Tuple[np.ndarray, np.ndarray]:
    """Normalised cross-correlation of two equal-length signals on one uniform grid.

    ``out[lag] = mean_t(a[t + lag] * b[t])`` with ``a``, ``b`` z-scored (:func:`zscore`), over
    the overlap at each lag (NaN samples skipped). A peak at **positive lag means ``a`` follows
    ``b``** (``a`` is later).

    Returns
    -------
    tuple of numpy.ndarray
        ``(lags_s, r)``.
    """
    a, b = zscore(a), zscore(b)
    n = len(a)
    k = int(round(maxlag * fs))
    lags = np.arange(-k, k + 1)
    out = np.empty(len(lags), float)
    for i, lag in enumerate(lags):
        if lag >= 0:
            out[i] = np.nanmean(a[lag:] * b[:n - lag])
        else:
            out[i] = np.nanmean(a[:n + lag] * b[-lag:])
    return lags / float(fs), out


def circular_xcorr(a, b) -> np.ndarray:
    """Circular normalised cross-correlation at every shift (FFT).

    ``out[k] = mean_t(a[t + k] * b[t])``, indices mod ``n``, with ``a`` and ``b`` z-scored
    (ddof 0), so index ``k`` matches :func:`norm_xcorr`'s lag ``k``. ``out[0]`` is the zero-lag
    Pearson r, and ``out[s]`` is that r after shifting ``b`` back by ``s`` samples.

    Missing samples (NaN; review F-1 / IMP-2): each trace is z-scored over its finite samples and
    the mean at shift ``k`` is over the pairs where both are finite (NaN where none is), as
    :func:`norm_xcorr` skips them. Without NaN the result is the plain FFT formula, unchanged.
    """
    a = np.asarray(a, float)
    b = np.asarray(b, float)
    n = len(a)
    fa, fb = np.isfinite(a), np.isfinite(b)
    if fa.all() and fb.all():
        a = (a - a.mean()) / a.std()
        b = (b - b.mean()) / b.std()
        return np.fft.irfft(np.fft.rfft(a) * np.conj(np.fft.rfft(b)), n) / n
    a = np.where(fa, (a - np.nanmean(a)) / np.nanstd(a), 0.0)
    b = np.where(fb, (b - np.nanmean(b)) / np.nanstd(b), 0.0)
    num = np.fft.irfft(np.fft.rfft(a) * np.conj(np.fft.rfft(b)), n)
    cnt = np.rint(np.fft.irfft(np.fft.rfft(fa.astype(float)) * np.conj(np.fft.rfft(fb.astype(float))), n))
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(cnt > 0, num / np.where(cnt > 0, cnt, 1.0), np.nan)


def in_gaps(t, t_samples, max_gap_s: float) -> np.ndarray:
    """True for each time in ``t`` that lies strictly inside a gap longer than ``max_gap_s`` between
    consecutive (sorted, finite) ``t_samples``. Times outside the samples' span are not in a gap.

    Used to mark grid samples that interpolation would bridge with a straight line as missing
    (review F-1, IMP-3)."""
    t = np.asarray(t, float)
    ts = np.asarray(t_samples, float)
    ts = ts[np.isfinite(ts)]
    out = np.zeros(len(t), bool)
    if len(ts) < 2:
        return out
    k = np.flatnonzero(np.diff(ts) > max_gap_s)
    for i in k:
        out |= (t > ts[i]) & (t < ts[i + 1])
    return out


def finite_runs(x) -> List[Tuple[int, int]]:
    """``[(start, stop), ...]`` of the runs of finite samples of ``x`` (stop exclusive)."""
    f = np.isfinite(np.asarray(x, float)).astype(np.int8)
    d = np.diff(np.r_[0, f, 0])
    return list(zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1)))


def sosfiltfilt_runs(sos, x) -> np.ndarray:
    """``scipy.signal.sosfiltfilt`` of ``x``; with missing samples (NaN), of each finite run on its
    own, so no filter runs across a gap (review F-1). A run too short for the filter's padding stays
    NaN. Without NaN this is ``sosfiltfilt(sos, x)``."""
    x = np.asarray(x, float)
    if np.isfinite(x).all():
        return sps.sosfiltfilt(sos, x)
    out = np.full(len(x), np.nan)
    pad = 3 * (2 * len(sos) + 1 - min((sos[:, 2] == 0).sum(), (sos[:, 5] == 0).sum()))
    for a, z in finite_runs(x):
        if z - a > pad:
            out[a:z] = sps.sosfiltfilt(sos, x[a:z])
    return out


def circular_shifts(n: int, fs: float, n_shift: int, min_shift_s: float,
                    rng: Optional[np.random.Generator] = None) -> np.ndarray:
    """``n_shift`` circular shifts (samples) of an ``n``-sample signal, each at least
    ``min_shift_s`` either way: uniform integers in ``[lo, n - lo)``, ``lo = round(min_shift_s
    * fs)``. ``rng`` defaults to ``np.random.default_rng(0)``. Raises ``ValueError`` when the
    signal is too short for the minimum shift.
    """
    rng = rng if rng is not None else np.random.default_rng(0)
    lo = int(round(min_shift_s * fs))
    if n - 2 * lo < 1:
        raise ValueError("signal of %d samples is too short for a %.0f-s minimum shift"
                         % (n, min_shift_s))
    return rng.integers(lo, n - lo, size=n_shift)


def band_corr_with_null(a, b, fs: float, bands: Sequence[Tuple[float, float]],
                        min_shift_s: float = 120.0, n_null: int = 200,
                        rng: Optional[np.random.Generator] = None, shifts=None
                        ) -> Tuple[np.ndarray, np.ndarray]:
    """Zero-lag correlation of two signals within each frequency band, with a shift null.

    .. warning:: Legacy (review BAND-1, 2026-12-19). ``sosfiltfilt``'s default padding pivots on the single edge
       sample, so below about 1/30 Hz the start-up transient (1-3.5 z for minutes) dominates the band and r moves
       with one sample at either edge. Since 2026-12-21 (Matt) it is again stage 3's estimator for the main bands
       (30 s-2 min and faster; ``encoding_model.Settings.band_estimator``), with :func:`band_corr_multitaper` as the
       control for this edge dependence; also kept, with its signature, for ``analysis/residual_coupling.py``.

    Each band ``(f_lo, f_hi)`` (Hz) is a zero-phase 2nd-order Butterworth band-pass. The null
    circularly shifts ``b`` by at least ``min_shift_s`` either way, which keeps each
    band-passed signal's autocorrelation.

    ``shifts`` (samples) may be drawn beforehand, e.g. so sessions can run in parallel with the
    draws of a serial run; ``n_null`` is then ``len(shifts)`` and ``rng`` is not used. Otherwise
    they are drawn here with :func:`circular_shifts` (``n_null`` of them, from ``rng``).

    Returns
    -------
    r : numpy.ndarray, shape (n_bands,)
    null : numpy.ndarray, shape (n_bands, n_null)
    """
    if shifts is None:
        shifts = circular_shifts(len(a), fs, n_null, min_shift_s, rng)
    n_null = len(shifts)
    r = np.full(len(bands), np.nan)
    null = np.full((len(bands), n_null), np.nan)
    for k, (f_lo, f_hi) in enumerate(bands):
        sos = sps.butter(2, [f_lo, f_hi], btype="band", fs=fs, output="sos")
        cc = circular_xcorr(sosfiltfilt_runs(sos, a), sosfiltfilt_runs(sos, b))
        r[k] = cc[0]
        null[k] = cc[shifts]
    return r, null


#: multitaper band correlation (review BAND-1): DPSS time-half-bandwidth and number of tapers
MT_NW = 2.5
MT_K = 4
_DPSS_CACHE: dict = {}


def _dpss(n: int, nw: float, k: int) -> np.ndarray:
    from scipy.signal.windows import dpss
    key = (n, nw, k)
    if key not in _DPSS_CACHE:
        if len(_DPSS_CACHE) > 8:
            _DPSS_CACHE.clear()
        _DPSS_CACHE[key] = dpss(n, nw, k)
    return _DPSS_CACHE[key]


def longest_common_run(a, b) -> Tuple[int, int]:
    """``(start, stop)`` of the longest run of samples where ``a`` and ``b`` are both finite (``(0, 0)`` if none)."""
    ok = np.isfinite(np.asarray(a, float)) & np.isfinite(np.asarray(b, float))
    runs = finite_runs(np.where(ok, 0.0, np.nan))
    if not runs:
        return 0, 0
    return max(runs, key=lambda r: (r[1] - r[0], -r[0]))


def band_corr_multitaper(a, b, fs: float, bands: Sequence[Tuple[float, float]],
                         min_shift_s: float = 120.0, n_null: int = 200,
                         rng: Optional[np.random.Generator] = None, shifts=None,
                         nw: float = MT_NW, k: int = MT_K) -> Tuple[np.ndarray, np.ndarray]:
    """Zero-lag correlation of two signals within each frequency band, multitaper (review BAND-1), with a shift null.

    Both signals are linearly detrended and tapered with ``k`` DPSS tapers (time-half-bandwidth ``nw``); with
    ``A``, ``B`` their tapered Fourier transforms, ``S_ab = mean over tapers of Re(A conj(B))`` and
    ``r = sum_band S_ab / sqrt(sum_band S_aa * sum_band S_bb)`` over the bins with ``f_lo <= f < f_hi``. No filter, so
    no edge transient. The null rolls ``b`` circularly by each shift (``np.roll(b, shift % n)``) before its detrend
    and taper. Same arguments and returns as :func:`band_corr_with_null`; the estimator of the band-edge
    investigation (``scratch/dane/review_fixes/band_edges/be_est.py``, ``mt``).

    Missing samples (NaN): the estimate uses the longest run where both signals are present
    (:func:`longest_common_run`); samples outside it are left out, not filled. Edge runs (the lags off the grid,
    review IMP-1) are the usual case; with an interior gap (an F-1 FIP gap) the shorter side is left out rather than
    combining per-run spectra, since a run shorter than the slowest band's period carries no estimate of it. The
    shifts apply to that run's length: drawn here, they are drawn against it; given (``shifts``, drawn against the
    whole record), a shift whose ``shift % n`` lies within ``min_shift_s`` of no shift either way is rejected (its null
    column is NaN), so every null draw used is at least the minimum shift from the observation (review CHK2-6). A run
    too short for the minimum shift (``n - 2 * min_shift < 1``) gives NaN r and an all-NaN null.

    Returns
    -------
    r : numpy.ndarray, shape (n_bands,)
    null : numpy.ndarray, shape (n_bands, n_null)
        NaN columns for rejected shifts (count them with ``np.isnan(null[0])``).
    """
    a, b = np.asarray(a, float), np.asarray(b, float)
    s0, s1 = longest_common_run(a, b)
    a, b = a[s0:s1], b[s0:s1]
    n = len(a)
    lo = int(round(min_shift_s * fs))
    too_short = n < 2 or n - 2 * lo < 1
    if shifts is None:
        shifts = np.zeros(n_null, int) if too_short else circular_shifts(n, fs, n_null, min_shift_s, rng)
    shifts = np.asarray(shifts)
    if too_short:
        return np.full(len(bands), np.nan), np.full((len(bands), len(shifts)), np.nan)
    eff = shifts.astype(np.int64) % n
    ok = (eff >= lo) & (eff < n - lo)
    W = _dpss(n, nw, k)
    f = np.fft.rfftfreq(n, 1 / fs)
    masks = [(f >= lo) & (f < hi) for lo, hi in bands]
    A = _sfft.rfft(W * sps.detrend(a, type="linear")[None, :], axis=1)
    Saa = (np.abs(A) ** 2).mean(0)

    def one(bb):
        Bf = _sfft.rfft(W * sps.detrend(bb, type="linear")[None, :], axis=1)
        Sbb = (np.abs(Bf) ** 2).mean(0)
        Sab = (A * np.conj(Bf)).real.mean(0)
        return np.array([Sab[m].sum() / np.sqrt(Saa[m].sum() * Sbb[m].sum()) for m in masks])

    r = one(b)
    null = np.full((len(bands), len(shifts)), np.nan)
    for j in np.flatnonzero(ok):
        null[:, j] = one(np.roll(b, int(eff[j])))
    return r, null


def sosfiltfilt_even_runs(sos, x, pad_s: float, fs: float) -> np.ndarray:
    """Zero-phase filter of each finite run of ``x`` (NaN between runs), each run demeaned and extended by its mirror
    image (``padtype="even"``) ``pad_s`` s long (review BAND-1: one period of the lowest cutoff, so the start-up
    transient decays on the mirror image instead of pivoting on one edge sample). A run shorter than ``pad_s`` (or
    than 2 samples) stays NaN: it carries no estimate of the lowest band (review CHK2-7)."""
    x = np.asarray(x, float)
    out = np.full(len(x), np.nan)
    L0 = int(round(pad_s * fs))
    for a, z in finite_runs(x):
        if z - a < max(2, L0):
            continue
        seg = x[a:z] - x[a:z].mean()
        out[a:z] = sps.sosfiltfilt(sos, seg, padtype="even", padlen=min(L0, z - a - 1))
    return out


def rank_corr_shift_null(a, b, n_shift: int = 500, min_shift: int = 20,
                         rng: Optional[np.random.Generator] = None) -> Tuple[float, float, np.ndarray]:
    """Spearman r of two sequences, with a two-sided p from circular shifts of ``b``.

    For per-trial series that drift (spike counts, reaction times): shifting ``b`` by at least
    ``min_shift`` samples keeps each series' own autocorrelation and removes only their alignment,
    so slow co-drift does not count as coupling. Pearson r of the ranks at every shift comes from
    :func:`circular_xcorr`; the shifts from :func:`circular_shifts` (``fs`` = 1). For a partial
    correlation, residualise both series on the controls first.

    Returns
    -------
    r : float
        Spearman r at zero shift.
    p : float
        ``(1 + #{|null| >= |r|}) / (1 + n_shift)``.
    null : numpy.ndarray
        r at each of the ``n_shift`` shifts.

    Raises
    ------
    ValueError
        When ``a`` or ``b`` holds a non-finite value. Drop those trials first: with a NaN the
        ranks are NaN, r is NaN and no null value compares ``>=``, so p would come out as its
        minimum, ``1 / (1 + n_shift)`` (review issue S-1).
    """
    from scipy.stats import rankdata
    a, b = np.asarray(a, float), np.asarray(b, float)
    if not (np.isfinite(a).all() and np.isfinite(b).all()):
        raise ValueError("rank_corr_shift_null: inputs must be finite (drop NaN trials first)")
    ra, rb = rankdata(a), rankdata(b)
    circ = circular_xcorr(ra, rb)
    null = circ[circular_shifts(len(circ), 1.0, n_shift, float(min_shift), rng)]
    r = float(circ[0])
    return r, (1 + int(np.sum(np.abs(null) >= abs(r)))) / (1.0 + n_shift), null


def running_median_detrend(x, window: int = 50) -> np.ndarray:
    """``x`` minus its centred running median over ``window`` samples (NaN where fewer than
    ``window // 5`` samples are available). Removes slow drift from a per-trial sequence."""
    import pandas as pd
    s = pd.Series(np.asarray(x, float))
    return (s - s.rolling(window, center=True, min_periods=max(window // 5, 1)).median()).to_numpy()
