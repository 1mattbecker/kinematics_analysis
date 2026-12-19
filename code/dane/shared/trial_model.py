"""The trial-level model of stages 4, 5 and 6: one fit, one summary.

One OLS per cell (site x session by default) of trial responses on task terms, nuisance terms and
movement covariates, with the pre-cue level handled by one of three conventions, then the
session -> site -> mouse summary with a Wilcoxon test over mice.

Generalizes, with one code path, the fits of ``shared.task_model.fit_rpe_terms`` (M-7),
``analysis.rpe_coding.site_rpe_terms`` / ``table_me_terms`` (M-7 step 2),
``analysis.reward_history_movement.fit_kernels`` / ``fit_rpe`` (M-8),
``analysis.rpe_slope_timecourse._fit_columns`` (M-10 (d), the by-lag fit) and
``docs/dane_ports/c1_ne_precue_check.py`` (E1, E2). Equivalence: ``docs/dane_reorg/equiv_shared.py``.

Task terms (:class:`Model`)
---------------------------
``outcome``  ``y ~ [1] + rewarded + X·rewarded + X·(1 − rewarded) + nuisance + covariates``,
             X = ``expectation`` (default ``RPE_earned``). Coefficients ``reward``,
             ``<label>_rew``, ``<label>_unrew`` (default ``rpe_rew``, ``rpe_unrew``).
``history``  ``y ~ [1] + R0 + R1 + ... + Rk + nuisance + covariates`` (``lags``; R0 = the current
             outcome). Adds ``hist_sum`` = R1 + ... + Rk.

Fit separately by current outcome (``by_outcome=True``), the terms constant within an outcome
are dropped: ``reward`` and the other outcome's slope (outcome model), ``R0`` (history model).

Baseline conventions (``conventions``)
--------------------------------------
``pre``       the pre-cue level itself as the response
``post``      the response column as given (raw post-outcome level, or a value already
              baseline-subtracted upstream)
``change``    post − pre
``post_adj``  post with the pre-cue level as a covariate (its coefficient is ``g_pre``)

All four come out of one call, so a caller gets the pre / post / change triple together.
``post_adj`` is "post level = task + g × pre" with g estimated; ``post`` fixes g = 0 and
``change`` g = 1 (``docs/dane_consolidation.md``, "Baseline handling").

Missing values
--------------
``nan="columns"`` (default): each response column is fit on the rows where it and the design
are finite, exactly as a separate ``dropna`` + OLS per column would; columns with the same
finite-row pattern share one least-squares solve (one factorization per design and pattern,
so a trial x lag matrix costs one solve per pattern, not one per lag). ``nan="rows"``: only
rows finite in every response column (``rpe_coding.grid_timecourse``'s rule).

Checks per fit (each failing column gives NaN coefficients): ``min_trials`` rows;
``min_per_outcome`` rows of each outcome; ``min_sd`` within-outcome SD (ddof 1) of the
expectation column in each outcome; ``check_rank`` full column rank.

Usage
-----
::

    from shared import trial_model as trm
    # d: one row per site x session x trial with subject, site, ses_idx, rewarded, RPE_earned,
    #    trial_frac, pre (pre-cue level), full_0_2 (raw post level), me_post, me_pre
    fits = trm.fit_sessions(d, ["full_0_2"], trm.OUTCOME, nuisance=["trial_frac"],
                            covariates=["me_post", "me_pre"], pre="pre",
                            conventions=("pre", "post", "change", "post_adj"),
                            min_trials=50, min_per_outcome=1)
    out = trm.summarise(fits, ["convention", "response"], ["reward", "rpe_rew", "rpe_unrew"])
    out["summary"]          # mean, sem, p (Wilcoxon over mice), n_mice, n_pos, n_sites, n_sessions
    ident = trm.decompose(d, ["full_0_2"], trm.OUTCOME, ["trial_frac"], ["me_post", "me_pre"],
                          pre="pre", conventions=("change",), min_trials=50, min_per_outcome=1)
    # history kernel, pooled and by current outcome:
    d = trm.add_reward_lags(d, 6)
    k = trm.fit_sessions(d, ["full_0_2"], trm.HISTORY, pre="pre", conventions=("change",),
                         by_outcome=True, min_trials=50, min_trials_split=30)
    # by lag: Y = trials x lags for one cell
    rows = trm.fit_cell(cell_trials, Y, lags, trm.OUTCOME, ["trial_frac"], pre=pre,
                        conventions=("post", "change"), min_per_outcome=10, min_sd=0.05,
                        check_rank=True)
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from shared import stats as st

__all__ = ["Model", "OUTCOME", "HISTORY", "CELL", "CONVENTIONS", "add_trial_frac", "add_reward_lags",
           "design", "lstsq_columns", "fit_cell", "fit_sessions", "decompose", "summarise",
           "paired_change"]

#: default cell of one fit, and the levels of the summary
CELL = ("region", "subject", "site", "ses_idx")
CONVENTIONS = ("pre", "post", "change", "post_adj")
#: coefficient name of the pre-cue level in ``post_adj``
G_PRE = "g_pre"


@dataclass(frozen=True)
class Model:
    """Task terms of the trial model.

    Parameters
    ----------
    task : {"outcome", "history"}
        Outcome + expectation within outcome, or lagged rewards.
    expectation : str
        Expectation column of the outcome model (``RPE_earned``; ``Q_chosen`` etc.).
    label : str
        Prefix of the within-outcome slopes (``<label>_rew``, ``<label>_unrew``).
    outcome : str
        Boolean current-outcome column.
    lags : tuple of str
        Reward-lag columns of the history model, current outcome first (:func:`add_reward_lags`).
    intercept : bool
        Include an intercept (Rachel's history regression has none).
    """
    task: str = "outcome"
    expectation: str = "RPE_earned"
    label: str = "rpe"
    outcome: str = "rewarded"
    lags: Tuple[str, ...] = tuple(f"R{k}" for k in range(7))
    intercept: bool = True

    def task_names(self, outcome_value: Optional[bool] = None) -> List[str]:
        """Task coefficient names, pooled (``None``) or within one outcome."""
        if self.task == "outcome":
            rew, unrew = f"{self.label}_rew", f"{self.label}_unrew"
            if outcome_value is None:
                return ["reward", rew, unrew]
            return [rew] if outcome_value else [unrew]
        if self.task == "history":
            return list(self.lags) if outcome_value is None else list(self.lags[1:])
        raise ValueError(f"unknown task {self.task!r}")

    def required(self) -> List[str]:
        """Trial columns the task terms read."""
        if self.task == "outcome":
            return [self.outcome, self.expectation]
        return [self.outcome] + list(self.lags)


OUTCOME = Model()
HISTORY = Model(task="history")


# --------------------------------------------------------------------------------------
# trial columns
# --------------------------------------------------------------------------------------
def add_trial_frac(trials: pd.DataFrame, session: str = "ses_idx", trial: str = "trial") -> pd.DataFrame:
    """``trial_frac``: position in the session over every trial of the table, 0-1.

    As ``rpe_coding.load_table`` and ``reward_history_movement.load_s4``: sorted by session and
    trial, ``k / max(n - 1, 1)``. Call it on the whole trial table, before any filter.
    """
    t = trials.sort_values([session, trial]).reset_index(drop=True)
    k = t.groupby(session).cumcount()
    n = t.groupby(session)[trial].transform("size")
    t["trial_frac"] = k / np.maximum(n - 1, 1)
    return t


def add_reward_lags(trials: pd.DataFrame, n_lags: int = 6, outcome: str = "rewarded",
                    session: str = "ses_idx", trial: str = "trial", prefix: str = "R") -> pd.DataFrame:
    """``R0 .. R<n_lags>``: the outcome of trial t, t-1, ... within the session (float; NaN for the
    first trials). As M-8's ``load_s4``: over the full trial sequence, so ignored trials count as 0; with the
    default ``outcome="rewarded"`` (water delivered, review H-1 since 2026-12-19) an auto-water trial, responded or
    not, counts as 1 (before: 0, the earned reward only). Call it on the whole trial table, before any filter."""
    t = trials.sort_values([session, trial]).reset_index(drop=True)
    r = t[outcome].astype(float)
    for j in range(n_lags + 1):
        t[f"{prefix}{j}"] = r.groupby(t[session]).shift(j)
    return t


# --------------------------------------------------------------------------------------
# design and solver
# --------------------------------------------------------------------------------------
def design(trials: pd.DataFrame, model: Model = OUTCOME, nuisance: Sequence[str] = (),
           covariates: Sequence[str] = (), outcome_value: Optional[bool] = None
           ) -> Tuple[np.ndarray, List[str]]:
    """Design matrix of one cell.

    Column order: intercept (if ``model.intercept``), task terms, ``nuisance``, ``covariates``.
    For the outcome model this is ``fit_rpe_terms``'s order.

    Parameters
    ----------
    trials : pandas.DataFrame
        The cell's trials.
    model : Model
    nuisance, covariates : sequence of str
        Trial columns.
    outcome_value : bool, optional
        Fit within one outcome: drop the terms constant there (module docstring).

    Returns
    -------
    (X, names)
    """
    n = len(trials)
    cols, names = [], []
    if model.intercept:
        cols.append(np.ones(n))
        names.append("intercept")
    if model.task == "outcome":
        r = trials[model.outcome].astype(float).to_numpy()
        x = trials[model.expectation].to_numpy(float)
        if outcome_value is None:
            cols += [r, x * r, x * (1 - r)]
        else:
            cols.append(x)
    else:
        lags = model.lags if outcome_value is None else model.lags[1:]
        cols += [trials[c].to_numpy(float) for c in lags]
    names += model.task_names(outcome_value)
    for c in list(nuisance) + list(covariates):
        cols.append(trials[c].to_numpy(float))
        names.append(c)
    X = np.column_stack(cols) if cols else np.empty((n, 0))
    return X, names


def lstsq_columns(X: np.ndarray, Y: np.ndarray, nan: str = "columns",
                  outcome: Optional[np.ndarray] = None, expectation: Optional[np.ndarray] = None,
                  min_trials: int = 0, min_per_outcome: int = 0, min_sd: float = 0.0,
                  check_rank: bool = False) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """OLS of every column of ``Y`` on ``X``, one solve per finite-row pattern.

    Parameters
    ----------
    X : (n, p) array
    Y : (n, m) array
    nan : {"columns", "rows"}
        Module docstring.
    outcome : (n,) bool array, optional
        For ``min_per_outcome`` / ``min_sd`` and the per-outcome counts.
    expectation : (n,) array, optional
        For ``min_sd``.
    min_trials, min_per_outcome, min_sd, check_rank
        Checks per pattern (module docstring); a column failing one is NaN.

    Returns
    -------
    (B, n, n_out)
        ``B`` (p, m) coefficients; ``n`` (m,) rows used; ``n_out`` (2, m) rows used with
        ``outcome`` True / False (zeros without ``outcome``).
    """
    X = np.asarray(X, float)
    Y = np.asarray(Y, float)
    if Y.ndim == 1:
        Y = Y[:, None]
    p, m = X.shape[1], Y.shape[1]
    B = np.full((p, m), np.nan)
    n_used = np.zeros(m, int)
    n_out = np.zeros((2, m), int)
    xok = np.isfinite(X).all(1)
    F = np.isfinite(Y) & xok[:, None]
    if nan == "rows":
        F[:] = F.all(1)[:, None]
    elif nan != "columns":
        raise ValueError(f"nan must be 'columns' or 'rows', not {nan!r}")
    if m == 0:
        return B, n_used, n_out
    if m == 1 or (F == F[:, :1]).all():                 # one pattern (the usual case)
        groups = [(F[:, 0], np.arange(m))]
    else:                                               # columns with the same finite rows
        by_pat: Dict[bytes, list] = {}
        for j in range(m):
            by_pat.setdefault(np.packbits(F[:, j]).tobytes(), []).append(j)
        groups = [(F[:, c[0]], np.array(c)) for c in by_pat.values()]
    rew = None if outcome is None else np.asarray(outcome, bool)
    for pat, cols in groups:
        n_used[cols] = pat.sum()
        if rew is not None:
            n_out[0, cols] = (pat & rew).sum()
            n_out[1, cols] = (pat & ~rew).sum()
        if pat.sum() == 0 or pat.sum() < min_trials:
            continue
        if rew is not None and min_per_outcome > 0:
            if (pat & rew).sum() < min_per_outcome or (pat & ~rew).sum() < min_per_outcome:
                continue
        if rew is not None and expectation is not None and min_sd > 0:
            # as rpe_slope_timecourse._fit_columns: a NaN SD does not fail the check
            if np.std(expectation[pat & rew], ddof=1) < min_sd or \
                    np.std(expectation[pat & ~rew], ddof=1) < min_sd:
                continue
        Xp = X[pat]
        if check_rank and np.linalg.matrix_rank(Xp) < p:
            continue
        b, *_ = np.linalg.lstsq(Xp, Y[pat][:, cols], rcond=None)
        B[:, cols] = b
    return B, n_used, n_out


# --------------------------------------------------------------------------------------
# one cell
# --------------------------------------------------------------------------------------
def _responses(trials, responses):
    if isinstance(responses, dict):
        names = list(responses)
        Y = np.column_stack([trials[c].to_numpy(float) for c in responses.values()])
    else:
        names = list(responses)
        Y = np.column_stack([trials[c].to_numpy(float) for c in names])
    return Y, names


def fit_cell(trials: pd.DataFrame, Y, names: Sequence, model: Model = OUTCOME,
             nuisance: Sequence[str] = (), covariates: Sequence[str] = (),
             pre=None, conventions: Sequence[str] = ("post",), outcome_value: Optional[bool] = None,
             min_trials: int = 0, min_per_outcome: int = 0, min_sd: float = 0.0,
             check_rank: bool = False, nan: str = "columns") -> pd.DataFrame:
    """Fit every response of one cell under every convention.

    Parameters
    ----------
    trials : pandas.DataFrame
        The cell's trials (design columns).
    Y : (n, m) array
        Responses, rows aligned with ``trials`` (e.g. trial x lag).
    names : sequence
        One name per column of ``Y`` (window names, lags).
    model, nuisance, covariates
        :func:`design`.
    pre : (n,) array or str, optional
        Pre-cue level (array, or a column of ``trials``); needed for every convention but
        ``post``.
    conventions : sequence of str
        From :data:`CONVENTIONS`.
    outcome_value : bool, optional
        Fit within one outcome (the caller passes that outcome's trials).
    min_trials, min_per_outcome, min_sd, check_rank, nan
        :func:`lstsq_columns`. ``min_per_outcome`` / ``min_sd`` apply to pooled fits only.

    Returns
    -------
    pandas.DataFrame
        One row per convention x response: ``convention``, ``response``, ``n``, ``n_rew``,
        ``n_unrew``, then one column per coefficient (:func:`design` names; ``g_pre`` for the
        pre-cue level in ``post_adj``; ``hist_sum`` for the history model). For ``pre`` the
        response is ``"pre"``.
    """
    blocks, task = _fit_blocks(trials, Y, names, model, nuisance, covariates, pre, conventions,
                               outcome_value, min_trials, min_per_outcome, min_sd, check_rank, nan)
    res = pd.DataFrame(_records(blocks, {}))
    return res


def _fit_blocks(trials, Y, names, model, nuisance, covariates, pre, conventions, outcome_value,
                min_trials, min_per_outcome, min_sd, check_rank, nan):
    """The solves of :func:`fit_cell`: a list of ``(convention, names, B, n, n_out, xnames)`` in
    the order of ``conventions``, and the task names."""
    Y = np.asarray(Y, float)
    if Y.ndim == 1:
        Y = Y[:, None]
    names = list(names)
    bad = set(conventions) - set(CONVENTIONS)
    if bad:
        raise ValueError(f"unknown conventions {sorted(bad)}")
    if isinstance(pre, str):
        pre = trials[pre].to_numpy(float)
    if pre is None and set(conventions) - {"post"}:
        raise ValueError("conventions other than 'post' need `pre`")
    X, xnames = design(trials, model, nuisance, covariates, outcome_value)
    pooled = outcome_value is None
    out = trials[model.outcome].astype(float).to_numpy() > 0 if model.outcome in trials else None
    expe = trials[model.expectation].to_numpy(float) \
        if (model.task == "outcome" and model.expectation in trials) else None
    kw = dict(nan=nan, outcome=out, expectation=expe, min_trials=min_trials,
              min_per_outcome=min_per_outcome if pooled else 0, min_sd=min_sd if pooled else 0.0,
              check_rank=check_rank)
    shared = []                         # (convention, names, Y) fit on X in one solve
    for conv in conventions:
        if conv == "post":
            shared.append((conv, names, Y))
        elif conv == "change":
            shared.append((conv, names, Y - pre[:, None]))
        elif conv == "pre":
            shared.append((conv, ["pre"], pre[:, None]))
    res = {}
    if shared:
        B, n, no = lstsq_columns(X, np.column_stack([b[2] for b in shared]), **kw)
        j = 0
        for conv, nm, y in shared:
            k = y.shape[1]
            res[conv] = (conv, nm, B[:, j:j + k], n[j:j + k], no[:, j:j + k], xnames)
            j += k
    if "post_adj" in conventions:
        B, n, no = lstsq_columns(np.c_[X, pre], Y, **kw)
        res["post_adj"] = ("post_adj", names, B, n, no, xnames + [G_PRE])
    hist = list(model.lags[1:]) if model.task == "history" else None
    return [res[c] + (hist,) for c in conventions], model.task_names(outcome_value)


def _records(blocks, base, task=None):
    """Row dicts of :func:`_fit_blocks`' output; with ``task``, rows whose task terms are all NaN
    (failed checks) are left out."""
    out = []
    for conv, names, B, n, no, xnames, hist in blocks:
        ti = [xnames.index(t) for t in task] if task else []
        hi = [xnames.index(h) for h in hist] if hist else []
        for j, nm in enumerate(names):
            b = B[:, j]
            if ti and not np.isfinite(b[ti]).any():
                continue
            r = dict(base, convention=conv, response=nm, n=int(n[j]), n_rew=int(no[0, j]),
                     n_unrew=int(no[1, j]))
            r.update(zip(xnames, b.tolist()))
            if hist is not None:
                r["hist_sum"] = float(b[hi].sum()) if hi else np.nan
            out.append(r)
    return out


# --------------------------------------------------------------------------------------
# every cell
# --------------------------------------------------------------------------------------
def fit_sessions(df: pd.DataFrame, responses, model: Model = OUTCOME, nuisance: Sequence[str] = (),
                 covariates: Sequence[str] = (), pre: Optional[str] = None,
                 conventions: Sequence[str] = ("post",), cell: Sequence[str] = CELL,
                 by_outcome: bool = False, pooled: bool = True, min_trials: int = 0,
                 min_trials_split: Optional[int] = None, min_per_outcome: int = 0,
                 min_sd: float = 0.0, check_rank: bool = False, nan: str = "columns") -> pd.DataFrame:
    """:func:`fit_cell` on every cell of a trial table.

    Parameters
    ----------
    df : pandas.DataFrame
        One row per cell x trial.
    responses : list of str or dict
        Response columns (``{name: column}`` to rename them in the output).
    model, nuisance, covariates, pre, conventions
        :func:`fit_cell` (``pre`` a column name).
    cell : sequence of str
        Columns that define one fit (default site x session, :data:`CELL`).
    by_outcome : bool
        Also fit within each current outcome (``split`` = ``rewarded`` / ``unrewarded``).
    pooled : bool
        Fit on both outcomes together (``split`` = ``pooled``).
    min_trials : int
        Rows a cell needs before any fit (all its rows), and rows a pooled fit needs (rows
        used). ``min_trials_split``: rows a within-outcome fit needs (default ``min_trials``).
        Fits that fail a check are left out of the table (as the modules this replaces skip
        them).
    min_per_outcome, min_sd, check_rank, nan
        :func:`lstsq_columns`.

    Returns
    -------
    pandas.DataFrame
        ``cell`` columns, ``split``, then :func:`fit_cell`'s columns.
    """
    cell = list(cell)
    min_split = min_trials if min_trials_split is None else min_trials_split
    rows = []
    for key, g in df.groupby(cell, sort=True):
        key = key if isinstance(key, tuple) else (key,)
        if len(g) < min_trials:         # the cell gate (c1's rule): no pooled or split fit
            continue
        Y, names = _responses(g, responses)
        pre_v = None if pre is None else g[pre].to_numpy(float)
        splits = [("pooled", None, g, Y, pre_v)] if pooled else []
        if by_outcome:
            r = g[model.outcome].astype(float).to_numpy() > 0
            for name, val in (("rewarded", True), ("unrewarded", False)):
                m = r == val
                splits.append((name, val, g[m], Y[m], None if pre_v is None else pre_v[m]))
        for split, val, gg, YY, pp in splits:
            if len(gg) == 0:
                continue
            blocks, task = _fit_blocks(gg, YY, names, model, nuisance, covariates, pp, conventions, val,
                                       min_trials if val is None else min_split, min_per_outcome,
                                       min_sd, check_rank, nan)
            rows += _records(blocks, dict(zip(cell, key), split=split), task)
    return pd.DataFrame(rows)


def decompose(df: pd.DataFrame, responses, model: Model = OUTCOME, nuisance: Sequence[str] = (),
              covariates: Sequence[str] = (), pre: Optional[str] = None,
              conventions: Sequence[str] = ("change",), cell: Sequence[str] = CELL,
              min_trials: int = 0, min_per_outcome: int = 0, min_sd: float = 0.0) -> pd.DataFrame:
    """The identity behind every movement control, per cell, exact.

    Adding covariates ``m_k`` to a model with task terms ``T`` changes each task coefficient by
    ``change_T = − Σ_k gain_k × slope_{k,T}``, where ``gain_k`` is ``m_k``'s coefficient in the
    model with covariates and ``slope_{k,T}`` the coefficient of ``T`` when ``m_k`` itself is the
    response of the model without covariates (same regressors, same rows).

    The three fits use the rows where the response, the design and every covariate are finite,
    so the sum is exact per fit (``resid`` ~ 1e-15). Conventions as :func:`fit_cell` (``pre`` is
    not one: it has no covariate step of its own; ``post_adj`` keeps ``g_pre`` in both fits).

    Returns
    -------
    pandas.DataFrame
        ``cell`` columns, ``convention``, ``response``, ``n``, ``cov``, ``task_term``, ``gain``,
        ``cov_slope``, ``product`` (= − gain × cov_slope), ``change`` (with − without), and
        ``resid`` (Σ_k product − change, over the covariates of the fit).
    """
    cell = list(cell)
    covariates = list(covariates)
    terms = model.task_names()
    rows = []
    for key, g in df.groupby(cell, sort=True):
        key = key if isinstance(key, tuple) else (key,)
        Y, names = _responses(g, responses)
        out = g[model.outcome].astype(float).to_numpy() > 0
        expe = g[model.expectation].to_numpy(float) if model.task == "outcome" else None
        X0, n0 = design(g, model, nuisance, (), None)
        C = g[covariates].to_numpy(float)
        p_v = None if pre is None else g[pre].to_numpy(float)
        for conv in conventions:
            if conv == "post_adj":
                Xb, YY = np.c_[X0, p_v], Y
            elif conv == "change":
                Xb, YY = X0, Y - p_v[:, None]
            elif conv == "post":
                Xb, YY = X0, Y
            else:
                raise ValueError(f"decompose: convention {conv!r} not supported")
            for j, name in enumerate(names):
                y = YY[:, j]
                ok = np.isfinite(y) & np.isfinite(Xb).all(1) & np.isfinite(C).all(1)
                if ok.sum() == 0 or ok.sum() < min_trials:
                    continue
                if min_per_outcome and ((ok & out).sum() < min_per_outcome or (ok & ~out).sum() < min_per_outcome):
                    continue
                if min_sd and expe is not None and (np.std(expe[ok & out], ddof=1) < min_sd or
                                                    np.std(expe[ok & ~out], ddof=1) < min_sd):
                    continue
                Xo = Xb[ok]
                X1 = np.c_[Xo, C[ok]]
                b0 = np.linalg.lstsq(Xo, y[ok], rcond=None)[0]
                b1 = np.linalg.lstsq(X1, y[ok], rcond=None)[0]
                gam = np.linalg.lstsq(Xo, C[ok], rcond=None)[0]
                if gam.ndim == 1:
                    gam = gam[:, None]
                nb = Xo.shape[1]
                for ti, term in enumerate(terms):
                    i = n0.index(term)
                    change = b1[i] - b0[i]
                    prods = [-b1[nb + k] * gam[i, k] for k in range(len(covariates))]
                    for k, c in enumerate(covariates):
                        rows.append(dict(zip(cell, key), convention=conv, response=name, n=int(ok.sum()),
                                         cov=c, task_term=term, gain=b1[nb + k], cov_slope=gam[i, k],
                                         product=prods[k], change=change, resid=sum(prods) - change))
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------------------
# summary
# --------------------------------------------------------------------------------------
def summarise(sessions: pd.DataFrame, keys: Sequence[str], cols: Sequence[str],
              subject: str = "subject", site: str = "site", session: str = "ses_idx") -> Dict[str, pd.DataFrame]:
    """session -> site -> mouse means; mean over mice, SEM, median, Wilcoxon p, mice positive.

    Each site counts once within its mouse and each mouse once (NaN-skipping means, as every
    module this replaces). Tests: :func:`shared.stats.wilcoxon_animals` on the finite mouse
    values.

    Parameters
    ----------
    sessions : pandas.DataFrame
        One row per cell (e.g. :func:`fit_sessions`).
    keys : sequence of str
        Grouping columns of the summary (e.g. region, window, convention, covset).
    cols : sequence of str
        Value columns.

    Returns
    -------
    dict
        ``site`` and ``mouse`` (tidy, ``keys`` + subject [+ site] + ``cols``) and ``summary``:
        ``keys``, ``term``, ``mean``, ``sem``, ``median``, ``p``, ``n_mice``, ``n_pos``,
        ``n_sites``, ``n_sessions`` (sites and cells with a finite value), ``n_rows``.
    """
    keys, cols = list(keys), list(cols)
    site_t = sessions.groupby(keys + [subject, site])[cols].mean()
    mouse_t = site_t.groupby(level=keys + [subject]).mean()
    rows = []
    sess_n = sessions.groupby(keys)[cols].count()
    site_n = site_t.groupby(level=keys)[cols].count()
    for k, g in mouse_t.groupby(level=keys):
        k = k if isinstance(k, tuple) else (k,)
        for c in cols:
            v = g[c].to_numpy(float)
            m, p, n = st.wilcoxon_animals(v)
            f = v[np.isfinite(v)]
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                sem = float(np.std(f, ddof=1) / np.sqrt(n)) if n > 1 else np.nan
                med = float(np.median(f)) if n else np.nan
            rows.append(dict(zip(keys, k), term=c, mean=m, sem=sem, median=med, p=p, n_mice=n,
                             n_pos=int((f > 0).sum()), n_sites=int(site_n.loc[k if len(k) > 1 else k[0], c]),
                             n_sessions=int(sess_n.loc[k if len(k) > 1 else k[0], c])))
    return dict(site=site_t.reset_index(), mouse=mouse_t.reset_index(), summary=pd.DataFrame(rows))


def paired_change(mouse: pd.DataFrame, keys: Sequence[str], cols: Sequence[str], by: str,
                  ref, subject: str = "subject") -> pd.DataFrame:
    """Per mouse, each level of ``by`` minus its ``ref`` level (e.g. covset vs ``"none"``);
    Wilcoxon over mice (M-8's ``change_vs_none``).

    Parameters
    ----------
    mouse : pandas.DataFrame
        :func:`summarise`'s ``mouse`` table.
    keys : sequence of str
        Grouping columns other than ``by``.
    cols : sequence of str
    by : str
        Column whose levels are compared with ``ref``.

    Returns
    -------
    pandas.DataFrame
        ``keys``, ``by``, ``term``, ``ref`` (mean of the reference over the paired mice),
        ``with_cov`` (mean of the level), ``change`` (mean difference), ``p_change``, ``n_mice``,
        ``ratio`` (with_cov / ref).
    """
    keys, cols = [k for k in keys if k != by], list(cols)
    base = mouse[mouse[by] == ref].set_index(keys + [subject])
    rows = []
    for lev, g in mouse[mouse[by] != ref].groupby(by):
        g = g.set_index(keys + [subject])
        j = g[cols].join(base[cols], rsuffix="_ref", how="inner")
        for grp, h in j.groupby(level=keys):
            grp = grp if isinstance(grp, tuple) else (grp,)
            for c in cols:
                diff = (h[c] - h[f"{c}_ref"]).to_numpy(float)
                mm, p, n = st.wilcoxon_animals(diff)
                rows.append(dict(zip(keys, grp), **{by: lev}, term=c, ref=h[f"{c}_ref"].mean(),
                                 with_cov=h[c].mean(), change=mm, p_change=p, n_mice=n,
                                 ratio=h[c].mean() / h[f"{c}_ref"].mean()))
    return pd.DataFrame(rows)
