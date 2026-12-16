"""The free-shape impulse model's primitives: the tent basis, within-group demeaning, the ridge-stabilised
least squares, the session fold rule, and tent sums over past events.

Stage 6 (``analysis/precue_state.py``) models the pre-cue level as a sum over past outcomes of a kernel of the
seconds since each one, on a tent (piecewise-linear) basis; its supporting file (``precue_state_supp.py``) builds
the same model from lick and ME-onset times. Both import these functions from here (no analysis file imports
another). ``tent``, ``demean``, ``lsq`` and ``folds`` were moved here unchanged from ``analysis/precue_state.py``
(2026-12-16); the equivalence check is ``docs/dane_reorg/equiv_stage6_wip.py`` (bit-identical on random input).

Usage
-----
::

    from shared import impulse_basis as ib
    W = ib.tent(lags, knots)                                   # ... x knots weights
    X = ib.event_tent_sums(ref, cutoff, ev_t, ev_c, knots, lmax, n_types=3)   # trials x (types x knots)
    y_dm = ib.demean(y, codes, n_groups)[:, 0]
    b = ib.lsq(A, y)
    fold = ib.folds(session_column, 5)
"""
from __future__ import annotations

import numpy as np
import pandas as pd

__all__ = ["tent", "demean", "lsq", "folds", "event_tent_sums"]


def tent(lag, knots):
    """... x knots piecewise-linear weights; lags below the first knot count at it, beyond the last: 0."""
    knots = np.asarray(knots, float)
    lag = np.where(np.isfinite(lag), np.maximum(lag, knots[0]), np.nan)
    W = np.zeros(lag.shape + (len(knots),))
    for k in range(len(knots)):
        w = np.zeros(lag.shape)
        if k > 0:
            lo = knots[k - 1]
            m = (lag >= lo) & (lag <= knots[k])
            w[m] = (lag[m] - lo) / (knots[k] - lo)
        if k < len(knots) - 1:
            hi = knots[k + 1]
            m = (lag >= knots[k]) & (lag < hi)
            w[m] = (hi - lag[m]) / (hi - knots[k])
        if k == 0:
            w[lag == knots[0]] = 1.0
        W[..., k] = np.nan_to_num(w)
    return W


def demean(A, codes, ng):
    """Columns of ``A`` minus their mean within group ``codes``."""
    A = np.asarray(A, float).reshape(len(A), -1)
    cnt = np.bincount(codes, minlength=ng).astype(float)
    out = np.empty_like(A)
    for k in range(A.shape[1]):
        out[:, k] = A[:, k] - (np.bincount(codes, A[:, k], minlength=ng) / cnt)[codes]
    return out


def lsq(A, b):
    """Least squares with a tiny per-column ridge (1e-4 of each column's sum of squares), so a nearly
    empty knot in a training fold cannot blow up."""
    G = A.T @ A
    d = np.diag(G).copy()
    d[d <= 0] = 1e-12
    return np.linalg.solve(G + 1e-4 * np.diag(d) + 1e-12 * np.eye(len(d)), A.T @ b)


def folds(session_col, nfold=5):
    """Fold per row: ``nfold`` folds by session (``default_rng(0)`` permutation of the sorted sessions)."""
    sessions = pd.unique(np.sort(np.asarray(session_col)))
    rng = np.random.default_rng(0)
    fold_of = dict(zip(sessions, rng.permutation(len(sessions)) % nfold))
    return pd.Series(session_col).map(fold_of).to_numpy()


def event_tent_sums(ref, cutoff, ev_t, ev_c, knots, lmax, n_types, min_lag=None):
    """Per reference time: for each event type, the sum over events of the tent weights of their lag.

    An event at ``ev_t`` (type ``ev_c`` in ``0..n_types-1``) counts for reference ``i`` when
    ``ev_t < cutoff[i]`` and ``ref[i] - ev_t <= lmax`` (and ``> min_lag`` if given). Lags below the first
    knot count at it (:func:`tent`). Returns ``len(ref) x (n_types * len(knots))``, type-major. Events need
    not be sorted; non-finite events and references are skipped (their rows are 0).
    """
    knots = np.asarray(knots, float)
    ref, cutoff = np.asarray(ref, float), np.asarray(cutoff, float)
    ev_t, ev_c = np.asarray(ev_t, float), np.asarray(ev_c, int)
    ok = np.isfinite(ev_t)
    ev_t, ev_c = ev_t[ok], ev_c[ok]
    order = np.argsort(ev_t, kind="stable")
    ev_t, ev_c = ev_t[order], ev_c[order]
    nk = len(knots)
    out = np.zeros((len(ref), n_types * nk))
    for i in range(len(ref)):
        if not (np.isfinite(ref[i]) and np.isfinite(cutoff[i])):
            continue
        a = np.searchsorted(ev_t, ref[i] - lmax, "left")
        b = np.searchsorted(ev_t, cutoff[i], "left")
        if b <= a:
            continue
        lag = ref[i] - ev_t[a:b]
        c = ev_c[a:b]
        if min_lag is not None:
            keep = lag > min_lag
            lag, c = lag[keep], c[keep]
        W = tent(lag, knots)
        for k in range(n_types):
            out[i, k * nk:(k + 1) * nk] = W[c == k].sum(0)
    return out
