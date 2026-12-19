"""Movement around the reward tail: per-trial movement measures after an outcome, stillness flags, and a lagged
movement design before each go cue (stage 6, supporting section T10 ``tail_movement``).

Generic helpers on a session's lick times and a sampled trace (bottom-camera ME on the 20 Hz session grid): counts and
means in windows, the "reward-free" mask (no reward in the preceding ``window_s``), within-group thirds, a lagged
design of lick counts and mean ME in lag bins before reference times, and circular shifts of times and traces. No
analysis choices live here; the windows and bins are ``precue_state_supp.Settings`` fields.

Usage
-----
::

    from shared import tail_movement as tmv
    n = tmv.window_counts(lick_times, a, b)                     # licks in [a, b) per row
    m = tmv.window_means(me, t0, fs, a, b)                      # mean of the samples in [a, b) per row
    free = tmv.reward_free(lick_times, reward_times, 15.0)      # no reward in the 15 s before each lick
    L, M = tmv.lag_design(cue, lick_times, me, t0, fs, edges)   # cues x lag bins, licks and mean ME
    low = tmv.lowest_fraction(x, groups, 1 / 3)                 # within-group lowest third
"""
from __future__ import annotations

from typing import Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from shared import config as cfg

__all__ = ["window_counts", "window_last", "window_means", "reward_free", "lag_design", "lowest_fraction",
           "within_thirds", "shift_times", "shift_trace"]


def window_counts(times: np.ndarray, a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Number of (sorted) ``times`` in ``[a, b)`` per row; NaN where ``a`` or ``b`` is not finite."""
    t = np.sort(np.asarray(times, float))
    a, b = np.asarray(a, float), np.asarray(b, float)
    ok = np.isfinite(a) & np.isfinite(b)
    lo = np.searchsorted(t, np.where(ok, a, 0), "left")
    hi = np.searchsorted(t, np.where(ok, b, 0), "left")
    return np.where(ok, np.maximum(hi - lo, 0), np.nan).astype(float)


def window_last(times: np.ndarray, a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """The last of the (sorted) ``times`` in ``[a, b)`` per row; NaN when there is none."""
    t = np.sort(np.asarray(times, float))
    a, b = np.asarray(a, float), np.asarray(b, float)
    ok = np.isfinite(a) & np.isfinite(b)
    lo = np.searchsorted(t, np.where(ok, a, 0), "left")
    hi = np.searchsorted(t, np.where(ok, b, 0), "left")
    has = ok & (hi > lo)
    out = np.full(len(a), np.nan)
    out[has] = t[hi[has] - 1]
    return out


def window_means(x: np.ndarray, t0: float, fs: float, a: np.ndarray, b: np.ndarray,
                 keep: Optional[np.ndarray] = None) -> np.ndarray:
    """Mean of the samples of ``x`` (sample ``i`` at ``t0 + i / fs``) with times in ``[a, b)`` per row, NaN
    samples left out; NaN unless at least :data:`shared.config.MIN_WINDOW_COVERAGE` of the window's samples (on the
    grid or not) are present (before 2026-12-19: unless none). With ``keep`` (bool per sample) the samples
    not kept count as 0 (they stay in the denominator), i.e. the window mean of ``x * keep``."""
    x = np.asarray(x, float)
    fin = np.isfinite(x)
    v = np.where(fin, x, 0.0)
    if keep is not None:
        v = np.where(np.asarray(keep, bool), v, 0.0)
    cs = np.r_[0.0, np.cumsum(v)]
    cn = np.r_[0, np.cumsum(fin)]
    a, b = np.asarray(a, float), np.asarray(b, float)
    ok = np.isfinite(a) & np.isfinite(b)
    j0 = np.ceil((np.where(ok, a, t0) - t0) * fs - 1e-9).astype(int)
    j1 = np.ceil((np.where(ok, b, t0) - t0) * fs - 1e-9).astype(int)
    n_int = np.maximum(j1 - j0, 0)                       # the window's samples, on the grid or not
    i0 = np.clip(j0, 0, len(x))
    i1 = np.maximum(np.clip(j1, 0, len(x)), i0)
    n = cn[i1] - cn[i0]
    with np.errstate(invalid="ignore", divide="ignore"):
        out = (cs[i1] - cs[i0]) / n
    return np.where(ok & (n > 0) & (n >= cfg.MIN_WINDOW_COVERAGE * n_int), out, np.nan)


def reward_free(times: np.ndarray, reward_times: np.ndarray, window_s: float, tol: float = 0.005) -> np.ndarray:
    """True where no reward lies in ``(t - window_s, t + tol]`` (``tol`` so that a lick 1 ms before the reward time
    it triggered counts as after the reward)."""
    t = np.asarray(times, float)
    r = np.sort(np.asarray(reward_times, float)[np.isfinite(reward_times)])
    if not len(r):
        return np.ones(len(t), bool)
    j = np.searchsorted(r, t + tol, "right") - 1
    last = np.where(j >= 0, r[np.clip(j, 0, None)], -np.inf)
    return (t - last) > window_s


def lag_design(ref: np.ndarray, lick_times: np.ndarray, x: Optional[np.ndarray], t0: float, fs: float,
               edges: Sequence[float], lick_keep: Optional[np.ndarray] = None,
               x_keep: Optional[np.ndarray] = None) -> Tuple[np.ndarray, np.ndarray]:
    """Lick counts and mean trace in lag bins before each reference time.

    Bin ``k`` covers ``[ref - edges[k+1], ref - edges[k])``. ``lick_keep`` keeps a subset of the licks (the others
    are not counted); ``x_keep`` sets the samples not kept to 0 (:func:`window_means`). A bin without a finite
    sample of ``x`` (no video, or before the grid) is missing (NaN; review IMP-2, until 2026-12-19 it was 0): the
    caller removes those rows from its fits. A lick count of a bin without licks is a true 0; it is NaN only where
    the reference time is. Returns ``(licks, means)``, each ``len(ref) x (len(edges) - 1)``."""
    ref = np.asarray(ref, float)
    lt = np.asarray(lick_times, float)
    if lick_keep is not None:
        lt = lt[np.asarray(lick_keep, bool)]
    nb = len(edges) - 1
    L = np.zeros((len(ref), nb))
    M = np.zeros((len(ref), nb))
    for k in range(nb):
        a, b = ref - edges[k + 1], ref - edges[k]
        L[:, k] = window_counts(lt, a, b)
        if x is not None:
            M[:, k] = window_means(x, t0, fs, a, b, x_keep)
    return L, M


def lowest_fraction(x: np.ndarray, groups: np.ndarray, frac: float) -> np.ndarray:
    """True for rows whose ``x`` ranks (first) in the lowest ``frac`` of their group; NaN ``x`` is False."""
    s = pd.Series(np.asarray(x, float))
    g = pd.Series(np.asarray(groups))
    r = s.groupby(g).rank(method="first", pct=True)
    return (r <= frac).to_numpy() & s.notna().to_numpy()


def within_thirds(x: np.ndarray, groups: np.ndarray, n: int = 3) -> np.ndarray:
    """Within-group bin (1..n) of ``x`` in equal counts (ranks first); NaN where ``x`` is NaN."""
    s = pd.Series(np.asarray(x, float))
    r = s.groupby(pd.Series(np.asarray(groups))).rank(method="first", pct=True)
    return np.where(s.notna(), np.ceil(r * n - 1e-12).clip(1, n), np.nan)


def shift_times(t: np.ndarray, shift: float, start: float, length: float) -> np.ndarray:
    """Times moved by ``shift`` s and wrapped circularly into ``[start, start + length)``."""
    return start + np.mod(np.asarray(t, float) - start + shift, length)


def shift_trace(x: np.ndarray, shift: float, fs: float) -> np.ndarray:
    """A sampled trace moved later by ``shift`` s, circularly (the sample-grid counterpart of :func:`shift_times`)."""
    return np.roll(np.asarray(x, float), int(round(shift * fs)))
