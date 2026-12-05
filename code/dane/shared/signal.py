"""Generic time-series helpers on a uniform grid (numpy only).

Copied unchanged from ``signal_utils`` on the ``movement-da-ne`` branch; only the functions
the movement analyses use. Nothing here knows about FIP, motion energy or the task.

Two kinds of input:

* **Irregular samples** ``(t, y)``: :func:`threshold_onsets`, :func:`bin_to_grid`.
* **A uniform grid** ``x`` with sample ``i`` at ``t0 + i / fs``: :func:`grid_index`,
  :func:`peri_event_grid`, :func:`window_mean_grid`.

Event times: :func:`nearest_partner`, :func:`near_any`.

``peri_event_grid`` does not censor at neighbouring events unless given ``censor_after``.
"""

from __future__ import annotations

from typing import Optional, Tuple

import numpy as np

__all__ = [
    "zscore", "floor_scale", "threshold_onsets", "bin_to_grid", "grid_index",
    "peri_event_grid", "window_mean_grid", "nearest_partner", "near_any",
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

    Parameters
    ----------
    t, y : array_like
        Timestamps and signal. ``y`` is z-scored here unless ``already_z``.
    z_thresh : float
        Threshold in SD.
    refractory : float
        Minimum spacing between reported onsets, s.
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
    NaN when the time or a bound is NaN, the window runs off the grid, or it holds no finite sample.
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
        vals[valid] = np.where(n > 0, (c[i1[valid]] - c[i0[valid]]) / n, np.nan)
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
