"""M-12 leftovers: shared pieces of the three follow-up scripts (``m12_leftovers.md``).

Past-event matrices with lag in seconds *and* in trials, a tent basis with any knots, within-group demeaning,
the impulse model's tiny-ridge least squares and its fold rule (5 folds by session, ``default_rng(0)`` permutation
of the sorted sessions, as ``m12_impulse.fit_mouse``).
"""
from __future__ import annotations

import os

import numpy as np
import pandas as pd

CACHE = "/root/capsule/scratch/dane/m12/leftovers/cache"
SITE_TRIALS = "/root/capsule/scratch/dane/m12/precue_state/site_trials.parquet"
M12_TRIALS = "/root/capsule/scratch/dane/m12/precue_state/trials.parquet"
S4 = "/root/capsule/scratch/dane/s4/trial_table"
OUT = "/root/capsule/scratch/dane/m12/leftovers"
#: seconds knots of the impulse model (m12_impulse.KNOTS)
KNOTS_S = np.array([5, 6, 7, 8.5, 10, 12.5, 15, 20, 27, 36, 50, 70, 100, 140, 200, 300], float)
LMAX_S = 300.0
#: trials-back knots (13 knots up to 40 trials ~ 300 s at the median 7.5 s per trial)
KNOTS_N = np.array([1, 2, 3, 4, 5, 6, 8, 10, 13, 17, 22, 30, 40], float)
NMAX = 40
MAXEV = 80
NFOLD = 5
TYPES = ["R", "U", "N"]
TCOL = {"R": "#E69F00", "U": "#999999", "N": "#56B4E9"}


def load_cache(ses):
    z = np.load(f"{CACHE}/{ses}.npz")
    return {k: z[k] for k in z.files}


def events(ses, ref="precue", ref_times=None):
    """Past-event matrices for every trial of a session (trials x MAXEV, most recent first).

    ``ref="precue"``: reference time T_i = go cue - 0.5 s, events before go cue - 1 s (the impulse model).
    ``ref_times``: an array of reference times per trial instead (events strictly before the trial's own go cue,
    i.e. earlier trials only). Returns ``trial, Ls (lag s), Ln (trials back), C (type), P (type of the event
    before)``; missing entries NaN / -1.
    """
    z = load_cache(ses)
    cue, ev_t, ev_c = z["go_cue"], z["ev_t"], z["ev_c"]
    n = len(cue)
    prev = np.r_[-1, ev_c[:-1]]
    T = cue - 0.5 if ref_times is None else np.asarray(ref_times, float)
    Ls = np.full((n, MAXEV), np.nan)
    Ln = np.full((n, MAXEV), np.nan)
    C = np.full((n, MAXEV), -1, int)
    P = np.full((n, MAXEV), -1, int)
    for i in range(n):
        if not np.isfinite(T[i]):
            continue
        j = np.arange(i)[::-1][:MAXEV]
        lag = T[i] - ev_t[j]
        ok = (ev_t[j] < cue[i] - 1.0) & (lag <= 600.0) & np.isfinite(lag)
        k = ok.sum()
        Ls[i, :k], Ln[i, :k], C[i, :k], P[i, :k] = lag[ok], (i - j)[ok], ev_c[j][ok], prev[j][ok]
    return z["trial"], Ls, Ln, C, P


def tent(lag, knots):
    """... x knots piecewise-linear weights; lags below the first knot count at it, beyond the last: 0."""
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


def fir_block(lag, C, knots, lmax):
    """Types x knots columns: sum over past events of a tent basis in ``lag`` (events with lag <= lmax)."""
    W = tent(np.where(lag <= lmax, lag, np.nan), knots)
    return np.concatenate([(W * (C == c)[..., None]).sum(1) for c in range(3)], 1)


def exp_block(lag, C, tau, lmax=np.inf):
    e = np.nan_to_num(np.exp(-np.where(lag <= lmax, lag, np.nan) / tau))
    return np.column_stack([(e * (C == c)).sum(1) for c in range(3)])


def demean(A, codes, ng):
    A = np.asarray(A, float).reshape(len(A), -1)
    cnt = np.bincount(codes, minlength=ng).astype(float)
    out = np.empty_like(A)
    for k in range(A.shape[1]):
        out[:, k] = A[:, k] - (np.bincount(codes, A[:, k], minlength=ng) / cnt)[codes]
    return out


def lsq(A, b):
    """Least squares with the impulse model's tiny per-column ridge (1e-4 of each column's sum of squares)."""
    G = A.T @ A
    d = np.diag(G).copy()
    d[d <= 0] = 1e-12
    return np.linalg.solve(G + 1e-4 * np.diag(d) + 1e-12 * np.eye(len(d)), A.T @ b)


def folds(session_col):
    """Fold per row: 5 folds by session, the impulse model's rule (rng 0, sorted sessions)."""
    sessions = pd.unique(np.sort(np.asarray(session_col)))
    rng = np.random.default_rng(0)
    fold_of = dict(zip(sessions, rng.permutation(len(sessions)) % NFOLD))
    return pd.Series(session_col).map(fold_of).to_numpy()


def cv_r2(X, y, fold, trend=None):
    """Held-out R2 of a demeaned design (trend appended if given). Returns (r2, held-out prediction)."""
    A = X if trend is None else np.column_stack([X, trend])
    p = np.full(len(y), np.nan)
    for f in range(NFOLD):
        tr, te = fold != f, fold == f
        if te.sum() == 0:
            continue
        p[te] = A[te] @ lsq(A[tr], y[tr])
    return 1 - ((y - p) ** 2).sum() / (y ** 2).sum(), p


def session_events_all(sessions, ref_fn=None, n_jobs=8):
    """{session: (trial, Ls, Ln, C, P)} in parallel."""
    from concurrent.futures import ProcessPoolExecutor
    with ProcessPoolExecutor(n_jobs) as ex:
        res = list(ex.map(events, sessions, chunksize=4))
    return dict(zip(sessions, res))


def stack_rows(d, mats, key="session"):
    """Event matrices aligned to the rows of ``d`` (columns ``session, trial``)."""
    parts = {k: [] for k in ("Ls", "Ln", "C", "P")}
    idx = np.empty(len(d), int)
    offs, cat, off = {}, [], 0
    for s in pd.unique(d[key]):
        tr = mats[s][0]
        offs[s] = (off, dict(zip(tr, range(len(tr)))))
        for k, m in zip(("Ls", "Ln", "C", "P"), mats[s][1:]):
            parts[k].append(m)
        off += len(tr)
    full = {k: np.concatenate(v) for k, v in parts.items()}
    for i, (s, t) in enumerate(zip(d[key].to_numpy(), d.trial.to_numpy())):
        o, m = offs[s]
        idx[i] = o + m[t]
    return {k: v[idx] for k, v in full.items()}


os.makedirs(OUT, exist_ok=True)
