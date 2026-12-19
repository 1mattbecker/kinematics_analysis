"""Task model: FIR event regressors, lagged covariates, task residuals and per-trial RPE terms.

Ported from the flat ``fip_utils`` (``kinematics_analysis`` ``code/``), where the
``fip_13``-``fip_16`` notebooks use them: :func:`task_events`, :func:`event_design`,
:func:`lagged_columns`, :func:`task_residuals`, :func:`trial_measures`, :func:`fit_rpe_terms`,
:func:`residualize`. Signatures and results are the same. Two changes: helpers come from
:mod:`shared.signal`, and :func:`task_events` builds only the events it is asked for (the flat
version built all seven, so a session without ``Q_sum`` / ``RPE_earned`` failed even for the
plain events). With ``rng`` (the shuffled-value null) it still draws the permutations in the
flat order, Q_sum then the two RPE events, so a seed gives the flat code's null exactly.

The session ``pair``
--------------------
Every function that works on a session takes the flat code's ``pair`` dict::

    da, ne      signals on the session grid (z-scored inside; dF/F or z both give the same)
    t0, fs      sample ``i`` sits at ``t0 + i / fs`` s on the session clock
    trials      df_trials (``goCue_start_time_in_session``, ``reward_outcome_time_in_session``,
                ``animal_response``, ``earned_reward``; ``Q_sum`` / ``RPE_earned`` for the
                value-weighted events and :func:`fit_rpe_terms`)
    licks       lick times, s
    subject, session

:func:`as_pair` builds it from a :func:`shared.fip_sessions.load_sessions` record and the
session's DA / NE channel roles (``{"da": channel, "ne": channel}``, as
:func:`shared.pairs.pair_filter` assigns them). A site-rule analysis with one signal can pass
the same channel as both roles.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix, hstack

from shared import behavior as bh
from shared import signal as su

#: Event regressors :func:`task_events` can build. The first four are :func:`event_design`'s
#: default task model. The ``×`` ones are parametric: the event's times, each weighted by a trial
#: value centred within the session over the trials it applies to, so their kernel is the response
#: per unit of the value on top of the plain event's kernel.
TASK_EVENTS = ("go cue", "rewarded outcome", "unrewarded outcome", "lick",
               "go cue × Q_sum", "rewarded outcome × RPE", "unrewarded outcome × RPE")


def as_pair(rec: dict, roles: Dict[str, str]) -> dict:
    """The flat code's ``pair`` dict from a :func:`shared.fip_sessions.load_sessions` record.

    Parameters
    ----------
    rec : dict
        One session record.
    roles : dict
        ``{"da": channel, "ne": channel}`` (channel names as in ``rec["z"]``).

    Returns
    -------
    dict
        ``da``, ``ne`` (the record's z-scored traces), ``t0``, ``fs``, ``trials``, ``licks``,
        ``subject``, ``session``, and ``me`` (the record's ME, or None).
    """
    return {"da": rec["z"][roles["da"]], "ne": rec["z"][roles["ne"]], "t0": rec["t0"],
            "fs": rec["fs"], "trials": rec["trials"], "licks": rec["licks"],
            "subject": rec["subject_id"], "session": rec["ses_idx"], "me": rec.get("me")}


# ── per-trial measures ────────────────────────────────────────────────────────

def trial_measures(pair: dict, windows: Dict[str, Tuple[float, float]],
                   baseline: Tuple[float, float] = (-1.0, 0.0),
                   latency_window: Tuple[float, float] = (0.0, 1.5)) -> pd.DataFrame:
    """Per-trial baseline, outcome-response and peak-latency measures for DA and NE.

    Each signal is z-scored over the session grid first. Response windows are aligned to
    ``reward_outcome_time_in_session`` and baseline-subtracted (``baseline`` is relative to the
    go cue, so the pre-trial level is removed from the response). Peak latency is the time of the
    maximum within ``latency_window`` after the go cue.

    Parameters
    ----------
    pair : dict
        A session (module docstring).
    windows : dict
        ``{name: (a, b)}`` response windows in s relative to the outcome.
    baseline : tuple
        Pre-cue baseline window relative to the go cue.
    latency_window : tuple
        Window after the go cue searched for the peak.

    Returns
    -------
    pandas.DataFrame
        ``pair['trials']`` plus ``{sig}_pre``, ``{sig}_{window}``, ``{sig}_lat``, ``{sig}_peak``
        for ``sig`` in ``da``, ``ne``; ``trial_frac`` (position in session, 0-1); ``rewarded``,
        ``responded``, ``subject``, ``session``.
    """
    tr = pair["trials"].copy()
    t0, fs = pair["t0"], pair["fs"]
    cue = tr["goCue_start_time_in_session"].to_numpy()
    out = tr["reward_outcome_time_in_session"].to_numpy()
    lags = np.arange(int(round(latency_window[0] * fs)), int(round(latency_window[1] * fs))) / fs
    for sig in ("da", "ne"):
        x = su.zscore(pair[sig])
        pre = su.window_mean_grid(x, t0, fs, cue, *baseline)
        tr[f"{sig}_pre"] = pre
        for name, (a, b) in windows.items():
            tr[f"{sig}_{name}"] = su.window_mean_grid(x, t0, fs, out, a, b) - pre
        seg = su.peri_event_grid(x, t0, fs, cue, lags)
        good = np.isfinite(seg).all(axis=1)
        lat = np.full(len(tr), np.nan)
        peak = np.full(len(tr), np.nan)
        lat[good] = lags[np.argmax(seg[good], axis=1)]
        peak[good] = seg[good].max(axis=1) - pre[good]
        tr[f"{sig}_lat"] = lat
        tr[f"{sig}_peak"] = peak
    tr["responded"] = tr["animal_response"] < 2
    tr["rewarded"] = bh.reward_delivered(tr) & tr["responded"].to_numpy()   # water delivered (review H-1)
    tr["trial_frac"] = np.arange(len(tr)) / max(len(tr) - 1, 1)
    tr["subject"] = pair["subject"]
    tr["session"] = pair["session"]
    return tr


def fit_rpe_terms(df: pd.DataFrame, y: str, rpe_col: str = "RPE_earned",
                  covariates: Sequence[str] = ()) -> pd.Series:
    """OLS of a response on reward and on RPE separately within each outcome.

    ``y ~ 1 + rewarded + RPE·rewarded + RPE·(1 − rewarded)``. Within an outcome class RPE is
    ``1 − Q_chosen`` (rewarded) or ``−Q_chosen`` (unrewarded), so the two slopes ask whether the
    response scales with how expected that outcome was. A signed-RPE signal has a positive slope in
    both classes; a pure outcome signal has zero slopes; an unsigned surprise signal has a positive
    slope for rewards and a negative one for omissions.

    Parameters
    ----------
    df : pandas.DataFrame
        Responded trials with ``rewarded``, ``rpe_col`` and column ``y``.
    y : str
        Response column.
    rpe_col : str
        RPE column (default ``RPE_earned``, Rachel's convention).
    covariates : sequence of str
        Extra nuisance columns (e.g. ``response_time``).

    Returns
    -------
    pandas.Series
        ``intercept, reward, rpe_rew, rpe_unrew`` (units of ``y`` per unit RPE), one coefficient
        per covariate under its column name, and ``n``.
    """
    d = df[["rewarded", rpe_col, y, *covariates]].dropna()
    r = d["rewarded"].to_numpy(float)
    rpe = d[rpe_col].to_numpy(float)
    X = np.c_[np.ones(len(d)), r, rpe * r, rpe * (1 - r), d[list(covariates)].to_numpy(float)]
    beta, *_ = np.linalg.lstsq(X, d[y].to_numpy(float), rcond=None)
    return pd.Series(dict(intercept=beta[0], reward=beta[1], rpe_rew=beta[2], rpe_unrew=beta[3],
                          **dict(zip(covariates, beta[4:])), n=len(d)))


def residualize(df: pd.DataFrame, y: str, covariates: Sequence[str],
                group: Optional[str] = "session") -> pd.Series:
    """Residual of ``y`` after OLS on ``covariates``, fit separately within each ``group``.

    Parameters
    ----------
    df : pandas.DataFrame
    y : str
    covariates : sequence of str
        Numeric columns (booleans are cast to float). Interactions are passed as precomputed columns.
    group : str or None
        Fit within each level (default per session, which also removes session means).

    Returns
    -------
    pandas.Series
        Aligned to ``df.index``; NaN where ``y`` or any covariate is missing, and for groups with
        no more rows than ``len(covariates) + 2``.
    """
    out = pd.Series(np.nan, index=df.index)
    groups = [(None, df)] if group is None else df.groupby(group)
    for _, g in groups:
        g = g[[y, *covariates]].dropna()
        if len(g) <= len(covariates) + 2:
            continue
        X = np.c_[np.ones(len(g)), g[list(covariates)].to_numpy(float)]
        beta, *_ = np.linalg.lstsq(X, g[y].to_numpy(float), rcond=None)
        out.loc[g.index] = g[y].to_numpy(float) - X @ beta
    return out


# ── task model on the session grid ────────────────────────────────────────────

def task_events(pair: dict, names: Sequence[str] = TASK_EVENTS[:4],
                rng: Optional[np.random.Generator] = None,
                missing_value: str = "zero") -> List[Tuple[np.ndarray, Optional[np.ndarray]]]:
    """Event times (and weights) for :func:`event_design`, by name.

    Parameters
    ----------
    pair : dict
        A session (module docstring).
    names : sequence of str
        From :data:`TASK_EVENTS`. ``go cue × Q_sum`` weights each go cue by that trial's
        ``Q_sum`` (no-response trials, where the model leaves it NaN, get the session mean, i.e.
        weight 0). ``rewarded/unrewarded outcome × RPE`` weight each outcome by ``RPE_earned``,
        centred within that outcome class. Rewarded = water delivered (:func:`shared.behavior.reward_delivered`,
        review TM-1): an auto-water trial's outcome is a rewarded outcome, at :func:`shared.behavior.reward_event_times`
        (the outcome time, or the water's time without a response); its RPE weight is 0 (``RPE_earned`` is the
        earned reward's error, not the auto water's).
    rng : numpy.random.Generator, optional
        If given, the trial values of the ``×`` events are permuted among their trials (a null
        that keeps event times and the value distribution and breaks the pairing).
    missing_value : {"zero", "nan"}
        A ``×`` event without a model value (auto water; any NaN ``RPE_earned`` / ``Q_sum``). ``"zero"``
        (the old behaviour): weight 0 after centring, i.e. "at the class mean". ``"nan"`` (review CHK-5,
        2026-12-19): the weight stays NaN, centring and the shuffle use the finite values only (the NaN
        events keep their places), and the caller removes the samples those events reach
        (:func:`value_design`).

    Returns
    -------
    list of (times, weights)
        ``weights`` is None for plain events.
    """
    tr = pair["trials"]
    responded = (tr["animal_response"] < 2).to_numpy()
    rewarded = bh.reward_delivered(tr)                      # water delivered, responded or not (review TM-1)
    auto = pd.to_numeric(tr["extra_reward"], errors="coerce").fillna(0).to_numpy(float) > 0
    cue = tr["goCue_start_time_in_session"].to_numpy()
    out = bh.reward_event_times(tr)
    rpe = tr["RPE_earned"].to_numpy(float).copy() if "RPE_earned" in tr else None
    if rpe is not None:
        rpe[auto] = np.nan                                  # weight 0 after centring

    if missing_value not in ("zero", "nan"):
        raise ValueError(f"missing_value must be 'zero' or 'nan', not {missing_value!r}")

    def centred(v, keep):
        v = np.asarray(v, float)[keep]
        if missing_value == "zero":
            v = np.nan_to_num(v - np.nanmean(v)) if np.isfinite(v).any() else np.zeros(len(v))
            return rng.permutation(v) if rng is not None else v
        fin = np.isfinite(v)                                # review CHK-5: missing stays missing
        v = v - np.nanmean(v) if fin.any() else v
        if rng is not None:
            v = v.copy()
            v[fin] = rng.permutation(v[fin])
        return v

    every = np.ones(len(tr), bool)
    # built lazily so a session without Q_sum / RPE_earned still gets the plain events
    builders = {
        "go cue": lambda: (cue, None),
        "rewarded outcome": lambda: (out[rewarded], None),
        "unrewarded outcome": lambda: (out[responded & ~rewarded], None),
        "lick": lambda: (pair["licks"], None),
        "go cue × Q_sum": lambda: (cue, centred(tr["Q_sum"], every)),
        "rewarded outcome × RPE": lambda: (out[rewarded], centred(rpe, rewarded)),
        "unrewarded outcome × RPE": lambda: (out[responded & ~rewarded], centred(rpe, responded & ~rewarded)),
    }
    if rng is None:
        return [builders[nm]() for nm in names]
    # With a shuffle, draw the permutations in fip_utils' order (all × events, as in TASK_EVENTS),
    # whichever are requested, so a seed gives the same null as the flat code. A × event whose
    # column is absent still consumes its draw (permutation of the same length).
    drawn = {}
    for nm in TASK_EVENTS[4:]:
        col = "Q_sum" if nm == "go cue × Q_sum" else "RPE_earned"
        if col in tr:
            drawn[nm] = builders[nm]()
        else:
            n_draw = {"go cue × Q_sum": len(tr), "rewarded outcome × RPE": int(rewarded.sum()),
                      "unrewarded outcome × RPE": int((responded & ~rewarded).sum())}[nm]
            rng.permutation(n_draw)
    return [drawn[nm] if nm in drawn else builders[nm]() for nm in names]


def event_design(pair: dict, kernel_s: Tuple[float, float] = (-1.0, 4.0),
                 events: Optional[Sequence[Tuple[np.ndarray, Optional[np.ndarray]]]] = None):
    """Sparse FIR design matrix of task events for one session.

    One boxcar regressor per lag in ``kernel_s`` for each event (default: go cue, outcome on
    rewarded trials, outcome on unrewarded trials, every lick), plus an intercept. Kernels are
    shared across trials, so trial-to-trial amplitude variation (RPE, noise) stays in the residual.

    Parameters
    ----------
    pair : dict
        A session (module docstring); only ``da`` (for the length), ``t0``, ``fs`` and what
        :func:`task_events` needs are read.
    kernel_s : tuple
        Kernel span relative to each event, s (end exclusive).
    events : sequence of (times, weights), optional
        Event regressors, e.g. from :func:`task_events`; ``weights`` (one per time, or None for 1)
        set the regressor's value at each event. Default: the four above.

    Returns
    -------
    scipy.sparse.csr_matrix
        ``(n_samples, n_events * n_lags + 1)``; the intercept is the last column.
    """
    n = len(pair["da"])
    fs, t0 = pair["fs"], pair["t0"]
    if events is None:
        events = task_events(pair)
    lag_i = np.arange(int(round(kernel_s[0] * fs)), int(round(kernel_s[1] * fs)))
    rows, cols, vals = [], [], []
    for e, (times, weights) in enumerate(events):
        times = np.asarray(times, float)
        weights = np.ones(len(times)) if weights is None else np.asarray(weights, float)
        ok = np.isfinite(times)
        idx, w = su.grid_index(times[ok], t0, fs), weights[ok]
        for j, k in enumerate(lag_i):
            ii = idx + k
            on = (ii >= 0) & (ii < n)
            rows.append(ii[on])
            cols.append(np.full(on.sum(), e * len(lag_i) + j))
            vals.append(w[on])
    n_col = len(events) * len(lag_i)
    rows.append(np.arange(n))
    cols.append(np.full(n, n_col))
    vals.append(np.ones(n))
    rows = np.concatenate(rows)
    cols = np.concatenate(cols)
    return csr_matrix((np.concatenate(vals), (rows, cols)), shape=(n, n_col + 1))


def value_design(pair: dict, kernel_s: Tuple[float, float],
                 events: Sequence[Tuple[np.ndarray, Optional[np.ndarray]]]):
    """:func:`event_design` for events whose weights may be NaN (``task_events(..., missing_value="nan")``,
    review CHK-5): the NaN-weight events enter with weight 0 and every sample their kernel reaches is
    returned as missing, for the caller to drop from its fits.

    Returns
    -------
    S : scipy.sparse.csr_matrix
        As :func:`event_design`.
    missing : numpy.ndarray of bool
        ``(n_samples,)``: samples reached (within ``kernel_s``) by an event with a non-finite weight.
    n_events : int
        Events with a non-finite weight (finite time).
    """
    n = len(pair["da"])
    fs, t0 = pair["fs"], pair["t0"]
    lag_i = np.arange(int(round(kernel_s[0] * fs)), int(round(kernel_s[1] * fs)))
    missing = np.zeros(n, bool)
    clean, n_events = [], 0
    for times, weights in events:
        if weights is None:
            clean.append((times, None))
            continue
        times = np.asarray(times, float)
        weights = np.asarray(weights, float)
        bad = ~np.isfinite(weights) & np.isfinite(times)
        n_events += int(bad.sum())
        for k in su.grid_index(times[bad], t0, fs):
            ii = k + lag_i
            missing[ii[(ii >= 0) & (ii < n)]] = True
        clean.append((times, np.where(np.isfinite(weights), weights, 0.0)))
    return event_design(pair, kernel_s, clean), missing, n_events


def lagged_columns(x: np.ndarray, fs: float, lags_s: Tuple[float, float],
                   fill: Optional[float] = None) -> np.ndarray:
    """Lagged copies of a grid signal as regressor columns.

    Column ``j`` holds ``x`` delayed by ``lag_j`` (row ``t`` is ``x[t - lag_j]``), for every
    sample lag from ``lags_s[0]`` to ``lags_s[1]`` s inclusive. A positive lag lets the response
    follow ``x``; a negative one lets it come first.

    Missing values (review IMP-1 / IMP-2, Matt 2026-12-18): a lag that reaches off the grid, and a
    NaN sample of ``x``, are NaN, so the caller drops those rows from its fits and scores (rows with
    any non-finite regressor). ``fill=0.0`` gives the old behaviour (both set to 0, which with a
    centred ``x`` means "at its mean"); only the legacy modules outside the stages pass it.

    Returns
    -------
    numpy.ndarray
        ``(len(x), n_lags)``.
    """
    x = np.asarray(x, float)
    if fill is not None:
        x = np.nan_to_num(x, nan=fill)
    n = len(x)
    lags = np.arange(int(round(lags_s[0] * fs)), int(round(lags_s[1] * fs)) + 1)
    out = np.full((n, len(lags)), np.nan if fill is None else float(fill))
    for j, k in enumerate(lags):
        if k >= 0:
            out[k:, j] = x[:n - k]
        else:
            out[:n + k, j] = x[-k:]
    return out


def task_residuals(pair: dict, kernel_s: Tuple[float, float] = (-1.0, 4.0),
                   ridge: float = 1e-3, extra: Optional[np.ndarray] = None,
                   task: bool = True, events=None) -> dict:
    """Split each z-scored signal into a task-evoked fit and a residual.

    Parameters
    ----------
    pair : dict
        A session (module docstring).
    kernel_s : tuple
        Kernel span relative to each event, s.
    ridge : float
        Small ridge on the normal equations, for overlapping-lick collinearity.
    extra : numpy.ndarray, optional
        ``(n_samples, k)`` further regressors fit with the task events, e.g. lagged motion
        energy from :func:`lagged_columns`.
    task : bool
        Include the task events. ``task=False`` with ``extra`` fits ``extra`` and an intercept only.
    events : sequence of (times, weights), optional
        Passed to :func:`event_design` (default: its four task events).

    Returns
    -------
    dict
        ``{sig: z, sig + '_fit': fitted, sig + '_res': residual, sig + '_r2': fraction explained,
        sig + '_beta': coefficients}`` for ``sig`` in ``da``, ``ne``. With ``task``, ``beta`` holds
        the event kernels (event ``e``, lag ``j`` at ``e * n_lags + j``; events in
        :func:`event_design` order), then the intercept, then one weight per ``extra`` column;
        without, the intercept and then ``extra``.
    """
    n = len(pair["da"])
    ex_ok = np.ones(n, bool) if extra is None else np.isfinite(np.asarray(extra, float)).all(1)
    ys = {sig: su.zscore(pair[sig]) for sig in ("da", "ne")}
    ok = ex_ok & np.isfinite(ys["da"]) & np.isfinite(ys["ne"])
    if not ok.all():
        # missing samples (review IMP-1 / IMP-2): the masked fit on the samples present; fit and residual
        # are NaN where a sample or a regressor is missing
        out = task_residuals_masked(pair, kernel_s, ridge, None if extra is None else np.nan_to_num(extra),
                                    task, events, mask=ok)
        for sig in ("da", "ne"):
            out[sig + "_fit"] = np.where(ok, out[sig + "_fit"], np.nan)
            out[sig + "_res"] = np.where(ok, out[sig + "_res"], np.nan)
        out["n_missing"] = int((~ok).sum())
        return out
    blocks = [event_design(pair, kernel_s, events)] if task else [csr_matrix(np.ones((n, 1)))]
    if extra is not None:
        blocks.append(csr_matrix(np.asarray(extra, float)))
    X = hstack(blocks, format="csr")
    XtX = (X.T @ X).toarray()
    XtX[np.diag_indices_from(XtX)] += ridge
    out = {}
    for sig in ("da", "ne"):
        y = ys[sig]
        beta = np.linalg.solve(XtX, X.T @ y)
        fit = X @ beta
        out[sig] = y
        out[sig + "_fit"] = fit
        out[sig + "_res"] = y - fit
        out[sig + "_r2"] = 1.0 - np.var(y - fit) / np.var(y)
        out[sig + "_beta"] = beta
    return out


# ── added 2026-12 (reorganization R-0): masked fits and the raised-cosine basis ─────────────
# Append-only: the functions above keep their signatures and outputs.

def raised_cosine_basis(fs: float = 20.0, centres: Tuple[float, float] = (-1.0, 3.0),
                        n: int = 12) -> Tuple[np.ndarray, np.ndarray]:
    """Raised cosines with linearly spaced centres, half-width = spacing (M-9 step 2).

    ``B[:, j] = 0.5 (1 + cos(pi (lag - c_j) / d))`` for ``|lag - c_j| < d``; the bumps sum to 1
    between the first and last centre and taper to 0 one spacing beyond them.

    Parameters
    ----------
    fs : float
        Grid rate, Hz.
    centres : tuple
        First and last centre, s.
    n : int
        Number of bumps.

    Returns
    -------
    (lags_s, B)
        ``lags_s`` the sample lags the basis spans (s, ``(centres[0] - d, centres[1] + d)`` on
        the grid); ``B`` ``(len(lags_s), n)``. ``lagged_columns(x, fs, (lags_s[0], lags_s[-1])) @ B``
        is the design of a kernel on this basis.
    """
    c = np.linspace(centres[0], centres[1], n)
    d = c[1] - c[0]
    k = np.arange(int(np.ceil((centres[0] - d) * fs)), int(np.floor((centres[1] + d) * fs)) + 1)
    lags = k / fs
    u = (lags[:, None] - c[None, :]) / d
    B = np.where(np.abs(u) < 1, 0.5 * (1 + np.cos(np.pi * u)), 0.0)
    return lags, B


def ridge_fit(X: np.ndarray, Y: np.ndarray, rows: Optional[np.ndarray] = None,
              ridge: float = 1e-3) -> np.ndarray:
    """Ridge-stabilized least squares on a subset of samples (dense normal equations).

    ``beta = (X_r' X_r + ridge I)^-1 X_r' Y_r`` with ``X_r``, ``Y_r`` the rows in ``rows``
    (boolean mask or indices; all rows if None). The prediction ``X @ beta`` then covers every
    sample, also those not fit (M-9's ``fit``).

    Returns
    -------
    numpy.ndarray
        ``(n_columns,)`` or ``(n_columns, Y.shape[1])``.
    """
    X = np.asarray(X, float)
    Y = np.asarray(Y, float)
    Xs, Ys = (X, Y) if rows is None else (X[rows], Y[rows])
    G = Xs.T @ Xs
    return np.linalg.solve(G + ridge * np.eye(G.shape[0]), Xs.T @ Ys)


def task_residuals_masked(pair: dict, kernel_s: Tuple[float, float] = (-1.0, 4.0),
                          ridge: float = 1e-3, extra: Optional[np.ndarray] = None,
                          task: bool = True, events=None, mask: Optional[np.ndarray] = None) -> dict:
    """:func:`task_residuals` with the fit restricted to the samples in ``mask``.

    The design is :func:`task_residuals`' (task events, ``extra`` columns, intercept); the
    coefficients come from the samples where ``mask`` is True, and the fit and residual cover
    the whole session. ``mask=None`` fits every sample and returns :func:`task_residuals`'
    result (same normal equations). ``*_r2`` is over the masked samples.

    Returns
    -------
    dict
        As :func:`task_residuals`, plus ``mask``.
    """
    n = len(pair["da"])
    blocks = [event_design(pair, kernel_s, events)] if task else [csr_matrix(np.ones((n, 1)))]
    if extra is not None:
        blocks.append(csr_matrix(np.asarray(extra, float)))
    X = hstack(blocks, format="csr")
    m = np.ones(n, bool) if mask is None else np.asarray(mask, bool)
    Xm = X if mask is None else X[np.flatnonzero(m)]
    XtX = (Xm.T @ Xm).toarray()
    XtX[np.diag_indices_from(XtX)] += ridge
    out = {"mask": m}
    for sig in ("da", "ne"):
        y = su.zscore(pair[sig])
        beta = np.linalg.solve(XtX, Xm.T @ y[m])
        fit = X @ beta
        out[sig] = y
        out[sig + "_fit"] = fit
        out[sig + "_res"] = y - fit
        out[sig + "_r2"] = 1.0 - np.var(y[m] - fit[m]) / np.var(y[m])
        out[sig + "_beta"] = beta
    return out
