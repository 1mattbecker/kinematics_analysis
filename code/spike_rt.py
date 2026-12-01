"""
spike_rt.py — does spike count or spike timing predict when a movement starts? (``eph_11``)

Imported as ``srt``. Reaction time (RT) is the time from the go cue to movement onset, so it is treated as
a time-to-event: a discrete-time hazard model asks, for each 5 ms step after the cue, whether the movement
starts in that step given the unit's spikes up to the step minus a guard. Only spikes before
``onset − guard`` enter, so the movement cannot add spikes to any covariate, and every trial is used up to
its own onset (no RT cut-offs).

Candidate models and the covariates that stand for them:

- count (accumulator): ``cum`` (spikes since the cue) and ``recent`` (spikes in the last ``RECENT_W``)
- timing (trigger): ``first_*`` (time since the first post-cue spike, in pieces)
- tonic state: ``tonic`` (spikes in the second before the cue)
- population timing: ``sync_cum`` (the unit's spikes within ``SYNC_TOL`` of another unit's spike)

Nulls pair each trial's spikes with another trial's behaviour by a circular shift of the trial order,
which keeps both series' slow drift and the truncation at onset, and removes only their alignment.

Also: firing rates aligned to the cue and to onset on fast and slow trials (``aligned_rates``), a cue- vs
movement-locked Poisson GLM (``cue_move_design``), a count-preserving spike jitter with a null jittered the
same way (``jitter_spikes``, ``jitter_test``), and unit-level summaries with leave-one-mouse-out
(``unit_summary``, ``lomo``). numpy/pandas/scipy only.

For ``eph_12`` (one rule, one statistic): spike counts in fixed windows relative to the cue
(``window_counts``, ``first_spike_latency``), the trials a window may use (``eligible``: movement onset
after window end + guard), the per-unit statistic (``rt_corr``: detrended Spearman r with a circular-shift
p, optionally given other series), cue-aligned rates cut at each trial's onset − guard (``cue_rates``),
held-out R² by contiguous folds (``cv_r2``) and a one-line unit-level summary (``summary_line``).
"""

from __future__ import annotations

from typing import Dict, List, Optional, Sequence

import numpy as np
import pandas as pd
from scipy import stats

DT = 0.005                    # hazard time step (s)
T_START = 0.05                # risk set starts here; trials need RT >= T_START
RT_MAX = 1.0
BASE_EDGES = np.array([0.05, 0.07, 0.09, 0.11, 0.13, 0.16, 0.20, 0.30, 0.50, 1.0001])
RECENT_W = 0.05               # window of the recent count, ending at the cut-off
FIRST_EDGES = np.array([0.0, 0.025, 0.05, 0.10, np.inf])   # time since the first post-cue spike
PRE_WINDOW = (-1.0, 0.0)      # tonic window
SYNC_TOL = 0.005
LAG_W = 0.010                 # lag-kernel bin
N_LAGS = 20                   # lag kernel covers 0-200 ms before the step
TRIAL_WINDOW = (-1.0, 1.2)    # spikes kept per trial, relative to the cue

GROUPS = {
    "tonic": ["tonic"],
    "count": ["recent", "cum"],
    "timing": [f"first_{i}" for i in range(len(FIRST_EDGES) - 1)],
    "sync": ["sync_cum"],
}


# ── Spikes per trial ──────────────────────────────────────────────────────────

def trial_spikes(spike_times, cue_times, window=TRIAL_WINDOW) -> List[np.ndarray]:
    """Spike times relative to each cue, within ``window``.

    Parameters
    ----------
    spike_times : array-like
        One unit's spike times on the session clock.
    cue_times : array-like
        Go-cue times on the same clock, one per trial.
    window : tuple of float
        Kept range relative to the cue (s).

    Returns
    -------
    list of ndarray, one per trial, sorted.
    """
    st = np.sort(np.asarray(spike_times, float))
    cue = np.asarray(cue_times, float)
    lo = np.searchsorted(st, cue + window[0])
    hi = np.searchsorted(st, cue + window[1])
    return [st[a:b] - c for a, b, c in zip(lo, hi, cue)]


def sync_flags(unit_trials: Sequence[np.ndarray], other_trials: Sequence[np.ndarray],
               tol: float = SYNC_TOL) -> List[np.ndarray]:
    """Per trial, whether each of the unit's spikes lies within ``tol`` of another unit's spike."""
    out = []
    for s, o in zip(unit_trials, other_trials):
        if len(s) == 0 or len(o) == 0:
            out.append(np.zeros(len(s), bool))
            continue
        i = np.clip(np.searchsorted(o, s), 1, len(o) - 1) if len(o) > 1 else np.zeros(len(s), int)
        d = np.minimum(np.abs(s - o[i]), np.abs(s - o[np.maximum(i - 1, 0)]))
        out.append(d <= tol)
    return out


def merge_trials(trial_lists: Sequence[Sequence[np.ndarray]]) -> List[np.ndarray]:
    """Merge several units' per-trial spike lists into one sorted list per trial."""
    if not trial_lists:
        return []
    n = len(trial_lists[0])
    return [np.sort(np.concatenate([tl[i] for tl in trial_lists])) if trial_lists else np.array([])
            for i in range(n)]


# ── Hazard design ─────────────────────────────────────────────────────────────

def _count_before(s: np.ndarray, t: np.ndarray, start: float = 0.0) -> np.ndarray:
    return np.searchsorted(s, t, side="left") - np.searchsorted(s, start, side="left")


def hazard_design(spikes: Sequence[np.ndarray], rt: np.ndarray, guard: float, *,
                  sync: Optional[Sequence[np.ndarray]] = None,
                  others: Optional[Sequence[np.ndarray]] = None,
                  trial_covs: Optional[pd.DataFrame] = None,
                  lags: bool = False) -> Dict[str, np.ndarray]:
    """Discrete-time hazard rows: one per trial and ``DT`` step from ``T_START`` to the onset step.

    Parameters
    ----------
    spikes : list of ndarray
        The unit's spikes per trial, relative to the cue (paired with ``rt`` by position).
    rt : ndarray
        RT per trial (s); trials need ``T_START <= rt < RT_MAX``.
    guard : float
        Spikes enter a step's covariates only before ``step start − guard``.
    sync : list of ndarray of bool, optional
        Per-spike synchrony flags (paired with ``spikes``), for ``sync_cum``.
    others : list of ndarray, optional
        Other units' merged spikes per trial (paired with ``spikes``), for ``other_cum``.
    trial_covs : DataFrame, optional
        Behavioural covariates per trial (paired with ``rt``), repeated over the trial's steps.
    lags : bool
        Add the lag kernel ``lag_j``: spikes in ``[t − (j+1)·LAG_W, t − j·LAG_W)`` with no guard.

    Returns
    -------
    dict of column name → ndarray, with ``y`` (onset in this step), ``trial`` (row position of the
    trial), ``t`` (step start) and ``base_*`` (baseline-hazard pieces).
    """
    cols: Dict[str, list] = {k: [] for k in ["y", "trial", "t", "tonic", "recent", "cum", *GROUPS["timing"]]}
    if sync is not None:
        cols["sync_cum"] = []
    if others is not None:
        cols["other_cum"] = []
    if lags:
        for j in range(N_LAGS):
            cols[f"lag_{j}"] = []
    for i, (s, r) in enumerate(zip(spikes, rt)):
        n_steps = int(np.floor((r - T_START) / DT)) + 1
        t = T_START + DT * np.arange(n_steps)
        cut = t - guard
        y = np.zeros(n_steps)
        y[-1] = 1.0
        post = s[s >= 0]
        cols["y"].append(y)
        cols["trial"].append(np.full(n_steps, i))
        cols["t"].append(t)
        cols["tonic"].append(np.full(n_steps, float(np.sum((s >= PRE_WINDOW[0]) & (s < PRE_WINDOW[1])))))
        cols["cum"].append(_count_before(post, cut).astype(float))
        cols["recent"].append((np.searchsorted(post, cut) - np.searchsorted(post, cut - RECENT_W)).astype(float))
        since = cut - post[0] if len(post) else np.full(n_steps, -1.0)
        for k in range(len(FIRST_EDGES) - 1):
            cols[f"first_{k}"].append(((since >= FIRST_EDGES[k]) & (since < FIRST_EDGES[k + 1])).astype(float))
        if sync is not None:
            fl = sync[i][s >= 0]
            cols["sync_cum"].append(_count_before(post[fl], cut).astype(float))
        if others is not None:
            o = others[i]
            cols["other_cum"].append(_count_before(o[o >= 0], cut).astype(float))
        if lags:
            for j in range(N_LAGS):
                cols[f"lag_{j}"].append((np.searchsorted(s, t - j * LAG_W)
                                         - np.searchsorted(s, t - (j + 1) * LAG_W)).astype(float))
    out = {k: np.concatenate(v) for k, v in cols.items()}
    piece = np.clip(np.searchsorted(BASE_EDGES, out["t"], side="right") - 1, 0, len(BASE_EDGES) - 2)
    for k in range(len(BASE_EDGES) - 1):
        out[f"base_{k}"] = (piece == k).astype(float)
    if trial_covs is not None:
        for c in trial_covs.columns:
            out[c] = trial_covs[c].to_numpy(float)[out["trial"]]
    return out


def base_cols(design: Dict[str, np.ndarray]) -> List[str]:
    """Baseline-hazard columns that have at least one row."""
    return [k for k in design if k.startswith("base_") and design[k].any()]


# ── GLM fitting (Newton / IRLS, small ridge) ──────────────────────────────────

def fit_glm(X: np.ndarray, y: np.ndarray, family: str = "binomial", ridge: float = 1e-3,
            max_iter: int = 50, tol: float = 1e-8):
    """Logistic or Poisson regression by Newton's method with a small ridge.

    Parameters
    ----------
    X : ndarray (n, p)
        Design (no intercept added).
    y : ndarray (n,)
    family : {"binomial", "poisson"}
    ridge : float
        L2 penalty on all coefficients (keeps empty pieces finite).

    Returns
    -------
    beta : ndarray (p,)
    loglik : float
        Log-likelihood at ``beta`` (binomial: Bernoulli; Poisson: without the log y! term).
    """
    n, p = X.shape
    beta = np.zeros(p)
    if family == "poisson":
        beta[:] = 0.0
    for _ in range(max_iter):
        eta = np.clip(X @ beta, -30, 30)
        if family == "binomial":
            mu = 1.0 / (1.0 + np.exp(-eta))
            w = mu * (1 - mu)
        else:
            mu = np.exp(eta)
            w = mu
        grad = X.T @ (y - mu) - ridge * beta
        H = (X * w[:, None]).T @ X + ridge * np.eye(p)
        try:
            step = np.linalg.solve(H, grad)
        except np.linalg.LinAlgError:
            step = np.linalg.lstsq(H, grad, rcond=None)[0]
        beta += step
        if np.max(np.abs(step)) < tol:
            break
    return beta, loglik(X, y, beta, family)


def loglik(X: np.ndarray, y: np.ndarray, beta: np.ndarray, family: str = "binomial") -> float:
    """Log-likelihood of ``beta`` on ``(X, y)``."""
    eta = np.clip(X @ beta, -30, 30)
    if family == "binomial":
        return float(np.sum(y * eta - np.logaddexp(0, eta)))
    return float(np.sum(y * eta - np.exp(eta)))


def zscore_cols(design: Dict[str, np.ndarray], cols: Sequence[str]) -> np.ndarray:
    """Columns stacked and z-scored (a constant column becomes zeros)."""
    X = np.column_stack([design[c] for c in cols]) if cols else np.zeros((len(design["y"]), 0))
    sd = X.std(axis=0)
    return np.where(sd > 0, (X - X.mean(axis=0)) / np.where(sd > 0, sd, 1), 0.0)


def fit_terms(design: Dict[str, np.ndarray], terms: Sequence[str], family: str = "binomial"):
    """Fit baseline pieces + z-scored ``terms``; returns (coefficients of ``terms``, log-likelihood)."""
    base = base_cols(design)
    X = np.column_stack([np.column_stack([design[c] for c in base]), zscore_cols(design, terms)])
    beta, ll = fit_glm(X, design["y"], family)
    return dict(zip(terms, beta[len(base):])), ll


# ── Contrasts and the trial-shift null ────────────────────────────────────────

def expand(groups: Sequence[str], available: Sequence[str]) -> List[str]:
    """Columns of the named term groups (or single columns) present in ``available``."""
    out = []
    for g in groups:
        out += [c for c in GROUPS.get(g, [g]) if c in available]
    return out


def contrast_stats(design: Dict[str, np.ndarray], contrasts: Dict[str, tuple]) -> Dict[str, float]:
    """Likelihood-ratio statistic (2 × Δ log-likelihood) of each contrast.

    ``contrasts`` maps a name to ``(tested groups, other groups in both models)``. Models are fitted
    once per distinct term set. Coefficients of the full model are returned as ``coef_<column>``.
    """
    avail = list(design)
    cache: Dict[tuple, tuple] = {}

    def fit(groups):
        cols = tuple(expand(groups, avail))
        if cols not in cache:
            cache[cols] = fit_terms(design, cols)
        return cache[cols]

    out = {}
    for name, (tested, others) in contrasts.items():
        coef_full, ll_full = fit(list(tested) + list(others))
        _, ll_red = fit(list(others))
        out[name] = 2 * (ll_full - ll_red)
        for c, b in coef_full.items():
            out[f"{name}:coef_{c}"] = b
    return out


def gamma_p(obs: float, null: np.ndarray) -> float:
    """Upper-tail p of ``obs`` under a gamma distribution fitted to ``null`` (shifted to start below its
    minimum). Continuous, so it can pass FDR when the empirical p sits at its floor of 1 / (n_shift + 1)."""
    v = np.asarray(null, float)
    v = v[np.isfinite(v)]
    if len(v) < 10 or not np.isfinite(obs) or np.std(v) == 0:
        return np.nan
    loc = min(v.min(), 0.0) - 1e-6
    try:
        a, _, scale = stats.gamma.fit(v - loc, floc=0)
        return float(stats.gamma.sf(obs - loc, a, scale=scale))
    except Exception:
        return np.nan


def _null_summary(name: str, obs: float, null: np.ndarray) -> Dict[str, float]:
    """Null mean and SD, empirical one-sided p (null ≥ observed) and the gamma-fitted p."""
    v = np.asarray(null, float)
    if not len(v):
        return {f"{name}:null_mean": np.nan, f"{name}:null_sd": np.nan, f"{name}:p": np.nan, f"{name}:p_gamma": np.nan}
    return {f"{name}:null_mean": float(v.mean()), f"{name}:null_sd": float(v.std()),
            f"{name}:p": float((1 + np.sum(v >= obs)) / (1 + len(v))), f"{name}:p_gamma": gamma_p(obs, v)}


def shifts(n: int, n_shift: int, min_shift: int, rng: np.random.Generator) -> np.ndarray:
    """Circular shifts of the trial order, at least ``min_shift`` from 0 either way."""
    allowed = np.arange(min_shift, n - min_shift + 1)
    if len(allowed) == 0:
        return np.array([], int)
    return rng.choice(allowed, size=min(n_shift, len(allowed)), replace=False)


def shift_test(spike_side: Dict[str, list], rt: np.ndarray, guard: float, contrasts: Dict[str, tuple],
               *, trial_covs: Optional[pd.DataFrame] = None, n_shift: int = 100, min_shift: int = 20,
               rng: Optional[np.random.Generator] = None) -> Dict[str, float]:
    """Contrast statistics on the real pairing and their trial-shift null.

    Parameters
    ----------
    spike_side : dict
        ``spikes`` (required), and optionally ``sync`` and ``others``: per-trial lists that move together.
    rt, guard, trial_covs
        Behaviour side, as in :func:`hazard_design`.
    contrasts : dict
        As in :func:`contrast_stats`.

    Returns
    -------
    dict with each contrast's statistic, its null mean and SD, a one-sided empirical p (null ≥ observed),
    a gamma-fitted p for FDR (:func:`gamma_p`) and the full model's coefficients; ``n_shift`` used.
    """
    rng = rng or np.random.default_rng(0)

    def run(order):
        side = {k: [v[j] for j in order] for k, v in spike_side.items()}
        d = hazard_design(side["spikes"], rt, guard, sync=side.get("sync"), others=side.get("others"),
                          trial_covs=trial_covs)
        return contrast_stats(d, contrasts)

    n = len(rt)
    obs = run(np.arange(n))
    null = [run((np.arange(n) + k) % n) for k in shifts(n, n_shift, min_shift, rng)]
    out = dict(obs)
    for name in contrasts:
        out.update(_null_summary(name, obs[name], np.array([r[name] for r in null])))
    out["n_shift"] = len(null)
    return out


def cv_loglik(design: Dict[str, np.ndarray], models: Dict[str, Sequence[str]], n_folds: int = 5) -> Dict[str, float]:
    """Held-out log-likelihood (bits per trial) of each model, contiguous blocks of trials as folds."""
    trials = design["trial"]
    n_tr = trials.max() + 1
    fold = np.minimum((trials * n_folds) // n_tr, n_folds - 1)
    avail = list(design)
    base = base_cols(design)
    out = {}
    for name, groups in models.items():
        cols = expand(groups, avail)
        X = np.column_stack([np.column_stack([design[c] for c in base]), zscore_cols(design, cols)])
        ll = 0.0
        for f in range(n_folds):
            tr, te = fold != f, fold == f
            beta, _ = fit_glm(X[tr], design["y"][tr])
            ll += loglik(X[te], design["y"][te], beta)
        out[name] = ll / np.log(2) / n_tr
    return out


# ── Count-preserving jitter ───────────────────────────────────────────────────

def jitter_spikes(spikes: Sequence[np.ndarray], rt: np.ndarray, guard: float, width: float,
                  rng: np.random.Generator) -> List[np.ndarray]:
    """Move each post-cue spike before ``rt − guard`` by U(−width, width), reflected into ``[0, rt − guard)``.

    The number of spikes before the cut-off is unchanged; pre-cue spikes and spikes after the cut-off
    are left as they are.
    """
    out = []
    for s, r in zip(spikes, rt):
        b = r - guard
        inside = (s >= 0) & (s < b)
        x = s[inside] + rng.uniform(-width, width, inside.sum())
        if b > 0 and len(x):
            period = 2 * b
            x = np.mod(x, period)
            x = np.where(x >= b, period - x, x)
            x = np.clip(x, 0, np.nextafter(b, 0))
        out.append(np.sort(np.concatenate([s[~inside], x])))
    return out


def jitter_test(spikes: Sequence[np.ndarray], rt: np.ndarray, guard: float, contrasts: Dict[str, tuple],
                widths: Sequence[float], *, n_rep: int = 10, n_shift: int = 10, min_shift: int = 20,
                rng: Optional[np.random.Generator] = None) -> pd.DataFrame:
    """Contrast statistics after count-preserving jitter (:func:`jitter_spikes`), on the real pairing and on
    shifted pairings jittered the same way.

    Jitter keeps each spike inside its trial's ``[0, rt − guard)``, so wide jitter spreads a trial's spikes
    over an interval whose length is set by RT, which by itself relates the spikes to RT. Shifted pairings
    get the same treatment, so ``real − null`` is what survives of the real pairing.

    Returns
    -------
    DataFrame, one row per width: each contrast's mean statistic over ``n_rep`` jitters of the real pairing
    (``<name>``) and over ``n_shift`` jittered shifted pairings (``<name>:null``).
    """
    rng = rng or np.random.default_rng(0)
    n = len(rt)
    ks = shifts(n, n_shift, min_shift, rng)
    rows = []
    for w in widths:
        real = [contrast_stats(hazard_design(jitter_spikes(spikes, rt, guard, w, rng), rt, guard), contrasts)
                for _ in range(n_rep)]
        null = [contrast_stats(hazard_design(jitter_spikes([spikes[j] for j in (np.arange(n) + k) % n], rt, guard, w, rng),
                                             rt, guard), contrasts) for k in ks]
        row = {"width": w}
        for name in contrasts:
            row[name] = float(np.mean([r[name] for r in real]))
            row[f"{name}:null"] = float(np.mean([r[name] for r in null])) if null else np.nan
        rows.append(row)
    return pd.DataFrame(rows)


# ── Cue- vs movement-locked firing (Poisson GLM) ──────────────────────────────

RATE_BIN = 0.010
RATE_CUE_SPAN = (-0.3, 0.5)   # s from the cue
RATE_MOVE_SPAN = (-0.3, 0.3)  # s from movement onset


def aligned_rates(spikes: Sequence[np.ndarray], rt: np.ndarray) -> pd.DataFrame:
    """Firing rate (Hz) aligned to the cue and to movement onset, on fast and slow trials (split at the
    median RT).

    Firing tied to the cue lines up across fast and slow trials when aligned to the cue; firing tied to the
    movement lines up when aligned to onset.

    Returns
    -------
    DataFrame with ``align`` ("cue" / "move"), ``rt_group`` ("fast" / "slow"), ``t`` (bin centre, s),
    ``rate`` and ``median_rt`` (the group's median RT, s).
    """
    rt = np.asarray(rt, float)
    fast = rt <= np.median(rt)
    rows = []
    for align, span in [("cue", RATE_CUE_SPAN), ("move", RATE_MOVE_SPAN)]:
        edges = np.round(np.arange(span[0], span[1] + 1e-9, RATE_BIN), 4)
        centres = edges[:-1] + RATE_BIN / 2
        for group, mask in [("fast", fast), ("slow", ~fast)]:
            idx = np.flatnonzero(mask)
            counts = sum(np.histogram(spikes[i] - (rt[i] if align == "move" else 0.0), edges)[0] for i in idx)
            rate = np.asarray(counts, float) / (len(idx) * RATE_BIN)
            rows.append(pd.DataFrame({"align": align, "rt_group": group, "t": centres, "rate": rate,
                                      "median_rt": float(np.median(rt[idx]))}))
    return pd.concat(rows, ignore_index=True)


CUE_EDGES = np.round(np.arange(-0.2, 0.6001, 0.02), 3)    # cue kernel pieces (s from the cue)
MOVE_SPAN = (-0.3, 0.3)       # movement kernel range (s from onset)
MOVE_PIECE = 0.02
GLM_BIN = 0.010


def move_edges(guard: float) -> np.ndarray:
    """Movement-kernel piece edges over ``MOVE_SPAN`` with ``−guard`` on an edge, so every piece lies
    wholly before or wholly after the guard."""
    k = np.arange(np.ceil((MOVE_SPAN[0] + guard) / MOVE_PIECE - 1e-9), np.floor((MOVE_SPAN[1] + guard) / MOVE_PIECE + 1e-9) + 1)
    return np.round(-guard + MOVE_PIECE * k, 4)


def cue_move_design(spikes: Sequence[np.ndarray], rt: np.ndarray, guard: float) -> Dict[str, np.ndarray]:
    """Spike counts in ``GLM_BIN`` bins from −0.2 to 0.6 s around the cue, with cue-kernel indicators
    (``cue_k``) and movement-kernel indicators (``move_k``, time from onset, edges :func:`move_edges`) per bin."""
    edges = move_edges(guard)
    edges = np.round(np.arange(CUE_EDGES[0], CUE_EDGES[-1] + 1e-9, GLM_BIN), 4)
    centres = edges[:-1] + GLM_BIN / 2
    y, rel_cue, rel_move = [], [], []
    for s, r in zip(spikes, rt):
        y.append(np.histogram(s, edges)[0])
        rel_cue.append(centres)
        rel_move.append(centres - r)
    y = np.concatenate(y).astype(float)
    rel_cue, rel_move = np.concatenate(rel_cue), np.concatenate(rel_move)
    out = {"y": y, "rel_move": rel_move}
    ci = np.searchsorted(CUE_EDGES, rel_cue, side="right") - 1
    for k in range(len(CUE_EDGES) - 1):
        out[f"cue_{k}"] = (ci == k).astype(float)
    mi = np.searchsorted(edges, rel_move, side="right") - 1
    inside = (rel_move >= edges[0]) & (rel_move < edges[-1])
    for k in range(len(edges) - 1):
        out[f"move_{k}"] = ((mi == k) & inside).astype(float)
    return out


def move_cols(design: Dict[str, np.ndarray], guard: float, before: Optional[float] = None,
              after: Optional[float] = None) -> List[str]:
    """Movement-kernel columns whose piece ends at or before ``before`` / starts at or after ``after``."""
    edges = move_edges(guard)
    cols = []
    for k in range(len(edges) - 1):
        lo, hi = edges[k], edges[k + 1]
        if (before is not None and hi <= before + 1e-9) or (after is not None and lo >= after - 1e-9):
            cols.append(f"move_{k}")
    return cols


def cue_move_stats(spikes: Sequence[np.ndarray], rt: np.ndarray, guard: float, *, n_shift: int = 50,
                   min_shift: int = 20, rng: Optional[np.random.Generator] = None) -> Dict[str, float]:
    """Is firing locked to movement onset beyond the cue, before onset and after it?

    Poisson GLMs on :func:`cue_move_design` (indicator kernels, small ridge): ``move_pre`` tests the
    movement-kernel pieces ending by ``−guard`` given the cue kernel; ``move_post`` tests the pieces from
    ``−guard`` on given the cue kernel and ``move_pre``. Statistics are 2 × Δ log-likelihood with a
    trial-shift null (spikes of one trial, RT of another). Also returns the full model's movement-kernel
    coefficients (``mk_<k>``).
    """
    rng = rng or np.random.default_rng(0)

    def stat(sp):
        d = cue_move_design(sp, rt, guard)
        cue = [c for c in d if c.startswith("cue_")]
        pre = [c for c in move_cols(d, guard, before=-guard) if d[c].any()]
        post = [c for c in move_cols(d, guard, after=-guard) if d[c].any()]
        X = lambda cols: np.column_stack([d[c] for c in cols])
        _, ll_c = fit_glm(X(cue), d["y"], "poisson")
        _, ll_cp = fit_glm(X(cue + pre), d["y"], "poisson")
        b, ll_full = fit_glm(X(cue + pre + post), d["y"], "poisson")
        mk = dict(zip(pre + post, b[len(cue):]))
        return 2 * (ll_cp - ll_c), 2 * (ll_full - ll_cp), mk

    n = len(rt)
    pre_obs, post_obs, mk = stat(list(spikes))
    null = np.array([stat([spikes[j] for j in (np.arange(n) + k) % n])[:2]
                     for k in shifts(n, n_shift, min_shift, rng)])
    out = {"move_pre": pre_obs, "move_post": post_obs}
    for i, name in enumerate(["move_pre", "move_post"]):
        out.update(_null_summary(name, out[name], null[:, i] if len(null) else np.array([])))
    for k in range(len(move_edges(guard)) - 1):
        out[f"mk_{k}"] = mk.get(f"move_{k}", np.nan)
    return out


# ── Unit-level summaries ──────────────────────────────────────────────────────

def unit_summary(res: pd.DataFrame, p_col: str, effect_col: Optional[str] = None, alpha: float = 0.05,
                 fdr_col: Optional[str] = None) -> Dict[str, float]:
    """Units significant at ``alpha`` (and by sign of ``effect_col``), binomial test against ``alpha``,
    units at FDR q < 0.05 (BH on ``fdr_col`` if given, else on ``p_col``), and, with ``effect_col``, the
    median effect and its Wilcoxon p across units."""
    r = res[np.isfinite(res[p_col])]
    p = r[p_col].to_numpy()
    sig = p < alpha
    out = {"units": len(r), "mice": r["mouse"].nunique() if "mouse" in r else np.nan,
           "sig": int(sig.sum()), "sig_frac": float(sig.mean()) if len(r) else np.nan,
           "binom_p": float(stats.binomtest(int(sig.sum()), len(r), alpha, alternative="greater").pvalue) if len(r) else np.nan}
    from statsmodels.stats.multitest import multipletests
    pf = r[fdr_col].to_numpy(float) if fdr_col is not None and fdr_col in r else p
    pf = pf[np.isfinite(pf)]
    out["fdr_sig"] = int(multipletests(pf, method="fdr_bh")[0].sum()) if len(pf) else 0
    if effect_col is not None and len(r):
        e = r[effect_col].to_numpy(float)
        out["sig_pos"] = int((sig & (e > 0)).sum())
        out["sig_neg"] = int((sig & (e < 0)).sum())
        out["median_effect"] = float(np.nanmedian(e))
        ok = np.isfinite(e)
        out["wilcoxon_p"] = float(stats.wilcoxon(e[ok]).pvalue) if ok.sum() >= 5 else np.nan
    return out


def lomo(res: pd.DataFrame, p_col: str, effect_col: Optional[str] = None, alpha: float = 0.05,
         fdr_col: Optional[str] = None) -> pd.DataFrame:
    """:func:`unit_summary` with each mouse left out in turn (one row per left-out mouse), plus ``all``."""
    rows = {"all": unit_summary(res, p_col, effect_col, alpha, fdr_col)}
    for m in sorted(res["mouse"].unique()):
        rows[f"−{m}"] = unit_summary(res[res["mouse"] != m], p_col, effect_col, alpha, fdr_col)
    return pd.DataFrame(rows).T


# ── eph_12: one rule, one statistic ───────────────────────────────────────────

GUARD = 0.025                 # s; a window [a, b] is used only on trials with RT >= b + GUARD
DETREND_WIN = 50              # trials in the running median removed from each series
MIN_ELIGIBLE = 80             # eligible trials a unit needs for a window


def window_counts(spikes: Sequence[np.ndarray], windows: Sequence[tuple]) -> np.ndarray:
    """Spike counts per trial in each window ``[a, b)`` relative to the cue.

    Parameters
    ----------
    spikes : list of ndarray
        Sorted spike times per trial, relative to the cue (:func:`trial_spikes`).
    windows : sequence of (a, b)
        Windows in s from the cue.

    Returns
    -------
    ndarray (n_trials, n_windows) of int.
    """
    w = np.asarray(windows, float)
    out = np.empty((len(spikes), len(w)), int)
    for i, s in enumerate(spikes):
        out[i] = np.searchsorted(s, w[:, 1], side="left") - np.searchsorted(s, w[:, 0], side="left")
    return out


def first_spike_latency(spikes: Sequence[np.ndarray], window: tuple) -> np.ndarray:
    """Time of each trial's first spike in ``[a, b)`` relative to the cue; NaN when there is none."""
    a, b = window
    out = np.full(len(spikes), np.nan)
    for i, s in enumerate(spikes):
        j = np.searchsorted(s, a, side="left")
        if j < len(s) and s[j] < b:
            out[i] = s[j]
    return out


def eligible(rt, window_end: float, guard: float = GUARD) -> np.ndarray:
    """Trials a window ending at ``window_end`` may use: movement onset at or after ``window_end + guard``."""
    return np.asarray(rt, float) >= window_end + guard - 1e-12


def _resid(y: np.ndarray, controls: np.ndarray) -> np.ndarray:
    """``y`` minus its least-squares fit on ``controls`` (columns) and an intercept."""
    X = np.column_stack([np.ones(len(y)), controls])
    return y - X @ np.linalg.lstsq(X, y, rcond=None)[0]


def rt_corr(x, log_rt, given=None, *, detrend: bool = True, detrend_win: int = DETREND_WIN,
            n_shift: int = 1000, min_shift: int = 20, min_trials: int = MIN_ELIGIBLE,
            rng: Optional[np.random.Generator] = None) -> Dict[str, object]:
    """The per-unit statistic: Spearman r between a per-trial spike measure and RT.

    Both series are taken in trial order over the eligible trials only (the caller selects them), each
    minus its ``detrend_win``-trial running median (``su.running_median_detrend``). With ``given``, the
    ranks of both are residualised on the ranks of each (equally detrended) control first. The p-value
    is two-sided, from ``n_shift`` circular shifts of the trial order of at least ``min_shift`` trials
    (``su.rank_corr_shift_null``), which keep each series' autocorrelation.

    Parameters
    ----------
    x : array-like
        Spike count (or first-spike latency) per eligible trial, in trial order.
    log_rt : array-like
        log RT of the same trials.
    given : array-like (n,) or (n, k), optional
        Controls per trial.
    detrend : bool
        Remove the running median (False: raw series, for the robustness check).

    Returns
    -------
    dict with ``r`` (r > 0: more spikes / later first spike with a slower response), ``p``, ``n``
    (trials used) and ``null`` (r at each shift); NaN when fewer than ``min_trials`` trials or a series
    is constant.
    """
    import signal_utils as su

    cols = [np.asarray(x, float), np.asarray(log_rt, float)]
    if given is not None:
        g = np.asarray(given, float)
        cols += list(g.T) if g.ndim == 2 else [g]
    if detrend:
        cols = [su.running_median_detrend(c, detrend_win) for c in cols]
    ok = np.all(np.isfinite(np.column_stack(cols)), axis=1)
    out = {"r": np.nan, "p": np.nan, "n": int(ok.sum()), "null": np.array([])}
    if ok.sum() < min_trials:
        return out
    ranks = [stats.rankdata(c[ok]) for c in cols]
    a, b = ranks[0], ranks[1]
    if len(ranks) > 2:
        G = np.column_stack(ranks[2:])
        a, b = _resid(a, G), _resid(b, G)
    if np.std(a) == 0 or np.std(b) == 0:
        return out
    r, p, null = su.rank_corr_shift_null(a, b, n_shift, min_shift, rng)
    out.update(r=r, p=p, null=null)
    return out


def cue_rates(spikes: Sequence[np.ndarray], edges: np.ndarray, rt: Optional[np.ndarray] = None,
              guard: Optional[float] = None):
    """Firing rate (Hz) in bins aligned to the cue, optionally cut at each trial's ``rt − guard``.

    With ``rt`` and ``guard``, a trial contributes to a bin only if the bin ends by its ``rt − guard``,
    so the rate at each time comes from trials that have not yet moved.

    Returns
    -------
    rate : ndarray (n_bins,)
        NaN where no trial contributes.
    n : ndarray (n_bins,)
        Trials contributing to each bin.
    """
    edges = np.asarray(edges, float)
    counts = np.array([np.histogram(s, edges)[0] for s in spikes], float).reshape(len(spikes), len(edges) - 1)
    if rt is not None and guard is not None:
        keep = edges[None, 1:] <= (np.asarray(rt, float)[:, None] - guard + 1e-12)
    else:
        keep = np.ones_like(counts, bool)
    n = keep.sum(axis=0)
    with np.errstate(invalid="ignore", divide="ignore"):
        rate = np.where(n > 0, (counts * keep).sum(axis=0) / (n * np.diff(edges)), np.nan)
    return rate, n


def cv_r2(y, X, n_folds: int = 5) -> float:
    """Held-out R² of ordinary least squares (with intercept), ``n_folds`` contiguous blocks of trials.

    Predictions for each block come from a fit on the other blocks; R² = 1 − Σ(y − ŷ)² / Σ(y − ȳ)² over
    all held-out predictions, so it is negative when the predictors do worse than the mean.
    """
    y = np.asarray(y, float)
    X = np.asarray(X, float).reshape(len(y), -1)
    fold = np.minimum(np.arange(len(y)) * n_folds // len(y), n_folds - 1)
    pred = np.empty(len(y))
    A = np.column_stack([np.ones(len(y)), X])
    for f in range(n_folds):
        tr, te = fold != f, fold == f
        beta = np.linalg.lstsq(A[tr], y[tr], rcond=None)[0]
        pred[te] = A[te] @ beta
    return float(1 - np.sum((y - pred) ** 2) / np.sum((y - y.mean()) ** 2))


def summary_line(res: pd.DataFrame, label: str, p_col: str = "p", effect_col: str = "r",
                 alpha: float = 0.05) -> str:
    """One line for a test across units: units at p < ``alpha`` against chance (binomial), the sign split,
    FDR, the median r with a Wilcoxon signed-rank p, and the range of the unit count with each mouse left
    out (:func:`unit_summary`, :func:`lomo`). ``res`` needs ``mouse``, ``p_col`` and ``effect_col``."""
    from stats_utils import fmt_p

    s = unit_summary(res, p_col, effect_col, alpha)
    if not s["units"]:
        return f"{label}: no units"
    lo = lomo(res, p_col, effect_col, alpha).drop(index="all")
    lo["sig_frac"] = lo["sig_frac"].astype(float)
    weakest = str(lo["sig_frac"].idxmin()).lstrip("−")
    return (f"{label}: {s['sig']}/{s['units']} units at p < {alpha} ({s['sig_frac']:.0%}; chance 5%, "
            f"binomial p {fmt_p(s['binom_p'])}), {s['sig_pos']} slower / {s['sig_neg']} faster, FDR {s['fdr_sig']}; "
            f"median r {s['median_effect']:+.3f} (signed-rank p {fmt_p(s['wilcoxon_p'])}); "
            f"each mouse left out: {lo['sig_frac'].min():.0%}–{lo['sig_frac'].max():.0%} of units "
            f"(lowest without {weakest}), binomial p up to {fmt_p(lo['binom_p'].max())}")


def trial_measures(spikes: Sequence[np.ndarray], windows: Dict[str, tuple],
                   latency_window: Optional[tuple] = None) -> pd.DataFrame:
    """Per-trial spike counts in each named window (:func:`window_counts`) and, with ``latency_window``,
    the first-spike latency in it (column ``latency``; :func:`first_spike_latency`)."""
    out = pd.DataFrame(window_counts(spikes, list(windows.values())), columns=list(windows))
    if latency_window is not None:
        out["latency"] = first_spike_latency(spikes, latency_window)
    return out


def unit_tests(units: Sequence[dict], x: str, end: float, *, given: Sequence[str] = (),
               keep: Optional[str] = None, guard: float = GUARD, detrend: bool = True, n_shift: int = 1000,
               min_shift: int = 20, min_trials: int = MIN_ELIGIBLE, seed: int = 0,
               keep_null: bool = False) -> pd.DataFrame:
    """:func:`rt_corr` of column ``x`` for every unit, on the trials eligible for a window ending at ``end``.

    Parameters
    ----------
    units : list of dict
        Each with ``session``, ``unit_id``, ``mouse`` and ``trials``: a DataFrame in trial order with
        ``rt``, ``log_rt``, ``x``, the ``given`` columns and the ``keep`` column.
    x : str
        Per-trial measure (a window's count, or ``latency``).
    end : float
        End of the window ``x`` was counted in (s from the cue); trials need RT >= ``end + guard``.
    given : sequence of str
        Columns to control for (ranks residualised out of both series).
    keep : str, optional
        Boolean column: use only these trials as well.
    seed : int
        Seed of each unit's shifts, so the same unit, window and trials always give the same p.
    keep_null : bool
        Keep each unit's shift-null r values (column ``null``).

    Returns
    -------
    DataFrame, one row per unit: ``session``, ``unit_id``, ``mouse``, ``r``, ``p``, ``n``.
    """
    rows = []
    for u in units:
        d = u["trials"]
        use = eligible(d["rt"], end, guard)
        if keep is not None:
            use &= d[keep].to_numpy(bool)
        d = d[use]
        # the rule: no trial used for this window has its movement start before end + guard
        assert (d["rt"].to_numpy() >= end + guard - 1e-9).all()
        res = rt_corr(d[x], d["log_rt"], d[list(given)] if given else None, detrend=detrend,
                      n_shift=n_shift, min_shift=min_shift, min_trials=min_trials, rng=np.random.default_rng(seed))
        row = {"session": u["session"], "unit_id": u["unit_id"], "mouse": u["mouse"],
               "r": res["r"], "p": res["p"], "n": res["n"]}
        if keep_null:
            row["null"] = res["null"]
        rows.append(row)
    return pd.DataFrame(rows)


def half_r(x, log_rt, detrend_win: int = DETREND_WIN):
    """Spearman r on odd and on even trials, after detrending each series over all the trials."""
    import signal_utils as su

    a = su.running_median_detrend(np.asarray(x, float), detrend_win)
    b = su.running_median_detrend(np.asarray(log_rt, float), detrend_win)
    out = []
    for start in (0, 1):
        aa, bb = a[start::2], b[start::2]
        ok = np.isfinite(aa) & np.isfinite(bb)
        out.append(stats.spearmanr(aa[ok], bb[ok])[0] if np.std(aa[ok]) > 0 else np.nan)
    return tuple(out)


def quantile_means(x, by, n_bins: int = 5):
    """Mean and SEM of ``x`` in each of ``n_bins`` equal-count bins of ``by`` (lowest ``by`` first).

    Returns
    -------
    mean, sem : ndarray (n_bins,)
    """
    x, by = np.asarray(x, float), np.asarray(by, float)
    ok = np.isfinite(x) & np.isfinite(by)
    bins = np.minimum((stats.rankdata(by[ok], method="ordinal") - 1) * n_bins // ok.sum(), n_bins - 1).astype(int)
    groups = [x[ok][bins == k] for k in range(n_bins)]
    return (np.array([g.mean() for g in groups]),
            np.array([g.std(ddof=1) / np.sqrt(len(g)) if len(g) > 1 else np.nan for g in groups]))
