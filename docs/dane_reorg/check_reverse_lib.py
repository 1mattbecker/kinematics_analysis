"""Checker's own reverse-model implementation (written from scratch; uses only the session record, the
builder's `select` for roles and `filtered_licks` for the lick times)."""
import os, sys, pickle
os.environ.setdefault("OMP_NUM_THREADS", "1")
sys.path.insert(0, "/root/capsule/.claude/worktrees/agent-a319c68ec54405839/code/dane")
import numpy as np, pandas as pd
from analysis import encoding_model as em

FS = 20.0
CACHE = "/root/capsule/scratch/dane/r_reverse_model/encoding_model/cache/records_session_da1de8da.pkl"
OUT = "/root/capsule/scratch/dane/r_check_reverse"
BUILD = "/root/capsule/scratch/dane/r_reverse_model/encoding_model"
SET = em.Settings()
RIDGE = 1e-3


def load_recs():
    recs = pickle.load(open(CACHE, "rb"))
    return {r["ses_idx"]: r for r in recs}


def grid_idx(times, t0, n):
    i = np.floor((np.asarray(times, float) - t0) * FS + 0.5).astype(int)
    return i[(i >= 0) & (i < n)]


def fir(idx, n, lags):
    """dense FIR: column j has 1 at idx + lag_j."""
    X = np.zeros((n, len(lags)))
    for j, k in enumerate(lags):
        ii = idx + k
        ii = ii[(ii >= 0) & (ii < n)]
        X[ii, j] = 1.0
    return X


def build_E_L(rec, licks):
    """E: go cue, rewarded outcome, unrewarded outcome; L: licks; kernels -1..+4 s end exclusive."""
    n, t0 = rec["n"], rec["t0"]
    tr = rec["trials"]
    resp = (tr["animal_response"] < 2).to_numpy()
    rew = tr["earned_reward"].astype(bool).to_numpy() & resp
    cue = tr["goCue_start_time_in_session"].to_numpy(float)
    out = tr["reward_outcome_time_in_session"].to_numpy(float)
    lags = np.arange(-20, 80)
    ev = [cue[np.isfinite(cue)], out[rew & np.isfinite(out)], out[resp & ~rew & np.isfinite(out)]]
    E = np.hstack([fir(grid_idx(e, t0, n), n, lags) for e in ev])
    L = fir(grid_idx(licks, t0, n), n, lags)
    return E, L


def lagged(x, lo=-80, hi=20):
    """column for lag k: value at row t = x[t-k]; k in lo..hi (k<0: future signal)."""
    x = np.nan_to_num(np.asarray(x, float))
    n = len(x)
    X = np.zeros((n, hi - lo + 1))
    for j, k in enumerate(range(lo, hi + 1)):
        if k >= 0:
            X[k:, j] = x[:n - k]
        else:
            X[:n + k, j] = x[-k:]
    return X


def folds(n, K=5):
    e = np.linspace(0, n, K + 1).astype(int)
    return list(zip(e[:-1], e[1:]))


class CV:
    """Contiguous-block K-fold on the rows in `rows` (default all) with an optional guard (samples dropped from
    TRAINING on both sides of each test block; with test_trim also dropped from the test block's edges).
    Fold Grams are computed once on the superset X; any column subset is then a sub-matrix solve."""

    def __init__(self, X, y, K=5, guard=0, rows=None, test_trim=False, ridge=RIDGE):
        n = len(y)
        self.X, self.y, self.ridge = X, y, ridge
        use = np.ones(n, bool) if rows is None else rows.copy()
        self.use = use
        ridx = np.flatnonzero(use)
        ar = np.arange(n)
        Xu = X[use]
        self.G = Xu.T @ Xu
        self.b = Xu.T @ y[use]
        self.folds = []
        for a, z in folds(len(ridx), K):
            te = ridx[a:z]
            lo, hi = te[0], te[-1]
            ex = use & (ar >= lo - guard) & (ar <= hi + guard)
            Xe = X[ex]
            tr = use & ~ex
            if test_trim and guard:
                te = te[(te >= lo + guard) & (te <= hi - guard)]
            self.folds.append((te, Xe.T @ Xe, Xe.T @ y[ex], y[tr].mean()))

    def r2(self, cols):
        sse = sst = 0.0
        I = self.ridge * np.eye(len(cols))
        for te, Ge, be, ym in self.folds:
            G = (self.G - Ge)[np.ix_(cols, cols)] + I
            beta = np.linalg.solve(G, (self.b - be)[cols])
            e = self.y[te] - self.X[te][:, cols] @ beta
            sse += float(e @ e)
            sst += float(((self.y[te] - ym) ** 2).sum())
        return 1.0 - sse / sst


def session_design(rec, roles, licks):
    E, L = build_E_L(rec, licks)
    D = lagged(rec["z"][roles[0]])
    N = lagged(rec["z"][roles[1]])
    n = rec["n"]
    X = np.hstack([E, L, np.ones((n, 1)), D, N])
    ne, nl = E.shape[1], L.shape[1]
    g = dict(E=np.arange(ne), L=ne + np.arange(nl), I=np.array([ne + nl]),
             D=ne + nl + 1 + np.arange(D.shape[1]), N=ne + nl + 1 + D.shape[1] + np.arange(N.shape[1]))
    return X, g


def cols_of(g, toks):
    return np.sort(np.concatenate([g[t] for t in toks] + [g["I"]]))
