"""The between-trial movement kernel: a movement -> signal mapping fit where no outcome occurs,
and its prediction of the trial-window values.

Stage 3 fits it (``analysis/encoding_model.py``); stage 4 tests the within-outcome RPE slope on
its residual (``analysis/outcome_coding.py``). Moved from ``analysis.iti_kernel_prediction``
(M-9 step 1: masks, raw-lag design, ridge fit, R², CV R², window values), ``iti_kernel_step2``
(raised-cosine design, lick rate, kernel shapes, the window operator, non-outcome samples) and
``iti_kernel_step3`` (the default: ME + lick rate on the ITI span, ITI licks kept). Results are
the old modules' to 1e-10 (``docs/dane_reorg/equiv_shared.py``); nothing here imports an
analysis file.

The session record
------------------
A dict as M-9's ``_read`` builds it from :func:`shared.fip_sessions.load_sessions`: ``t0``,
``n``, ``fs``, ``z`` (``{channel: trace}``), ``me`` (ME on the grid), ``licks`` (s),
``trials`` (df_trials with :data:`shared.trial_table.TRIAL_COLS`), ``ses_idx``, ``subject``.

Samples (:func:`session_masks`)
-------------------------------
``iti_span``  from the outcome + ``ITI_AFTER_S`` (go cue + ``ITI_AFTER_S`` without a response) to
              the next go cue − ``ITI_BEFORE_CUE_S``; the step-3 default fit set
``iti``       ``iti_span`` without samples near a lick (``[t − LICK_BEFORE_S, t + LICK_AFTER_S]``);
              steps 1-2
``nonout``    every sample except [outcome, outcome + ``NONOUT_GAP_S``) of responded trials
``task``      go cue to outcome + ``ITI_AFTER_S`` of responded trials
``outcome``   outcome to + 2 s (cut at the next go cue) of kept trials
``valid``     every lag of the kernel lies on the grid (all other masks are ANDed with it, except
              ``task``)

Usage
-----
::

    from shared import movement_kernel as mk
    fl, masks = mk.session_masks(rec, span=mk.COS_SPAN)
    lick = mk.lick_rate(rec, keep_choice=True)[0]
    X = mk.design([rec["me"], lick], "cos")
    Y = np.column_stack([rec["z"][c] for c in chans])
    ok = mk.finite_rows(X, Y)                                 # missing samples out (review IMP-1 / IMP-2)
    B = mk.fit(X, Y, masks["iti_span"] & ok)                  # one kernel per channel
    pred = X @ B
    me_kernel, lick_kernel = mk.kernel_of(B[:, 0], "cos", 2)  # on the 50-ms lag grid
    ops = mk.window_operator(rec, fl)                          # window values = A @ trace
    rows, kernels, preds = mk.session_fits(rec, fl, masks, traces=[rec["me"], lick], form="cos",
                                           fit_set="iti_span")
"""

from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from scipy import sparse

from shared import config as cfg
from shared import task_model as tm
from shared import trial_table as s4

__all__ = ["FS", "ME_LAGS_S", "COS_LAGS", "COS_B", "COS_SPAN", "ranges_mask", "session_masks",
           "lick_rate", "design", "finite_rows", "kernel_of", "fit", "r2", "blocks", "cv_r2", "session_fits",
           "window_values", "window_operator", "window_terms"]

FS = 20.0
#: ITI: from the outcome (go cue without a response) + this, s
ITI_AFTER_S = 3.0
#: ITI: up to the next go cue - this, s
ITI_BEFORE_CUE_S = 0.5
#: lick-free ITI: no lick in [t - LICK_BEFORE_S, t + LICK_AFTER_S]
LICK_BEFORE_S, LICK_AFTER_S = 2.0, 0.5
#: raw-lag kernel span, s (signal follows ME by up to 3 s, leads it by up to 1 s)
ME_LAGS_S = (-1.0, 3.0)
RIDGE = 1e-3
N_BLOCKS = 5
#: outcome period for the transfer R², s from the outcome
OUTCOME_PERIOD_S = (0.0, 2.0)
#: post-outcome samples left out of the non-outcome fit set, s
NONOUT_GAP_S = 3.0
#: lick refractory (S-4 v2), s
LICK_REFRACTORY_S = 0.040
N_BASIS = 12
BASIS_CENTRES_S = (-1.0, 3.0)
COS_LAGS, COS_B = tm.raised_cosine_basis(FS, BASIS_CENTRES_S, N_BASIS)
COS_SPAN = (COS_LAGS[0], COS_LAGS[-1])
#: S-4 windows whose values the kernel's prediction is evaluated in
WINDOWS = ["early_0_0.5", "late_0.5_2", "full_0_2", "rachel_0.33_1"]


# --------------------------------------------------------------------------------------
# samples
# --------------------------------------------------------------------------------------
def ranges_mask(n: int, t0: float, fs: float, starts, stops) -> np.ndarray:
    """Boolean grid mask of the half-open spans [start, stop) (sample ``i`` at ``t0 + i / fs``)."""
    m = np.zeros(n + 1, int)
    a = np.clip(np.ceil((np.asarray(starts) - t0) * fs - 1e-9).astype(int), 0, n)
    b = np.clip(np.ceil((np.asarray(stops) - t0) * fs - 1e-9).astype(int), 0, n)
    ok = b > a
    np.add.at(m, a[ok], 1)
    np.add.at(m, b[ok], -1)
    return np.cumsum(m)[:n] > 0


def session_masks(rec: dict, span: Tuple[float, float] = ME_LAGS_S, iti_after_s: float = ITI_AFTER_S,
                  iti_before_cue_s: float = ITI_BEFORE_CUE_S,
                  lick_before_s: float = LICK_BEFORE_S, lick_after_s: float = LICK_AFTER_S,
                  outcome_period_s: Tuple[float, float] = OUTCOME_PERIOD_S,
                  nonout_gap_s: float = NONOUT_GAP_S) -> Tuple[pd.DataFrame, Dict[str, np.ndarray]]:
    """S-4 trial flags and the grid masks of the module docstring.

    Parameters
    ----------
    rec : dict
        Session record (module docstring).
    span : tuple
        Kernel lag span, s (:data:`ME_LAGS_S` for raw lags, :data:`COS_SPAN` for the cosines);
        sets ``valid``.

    Returns
    -------
    (flags, masks)
        ``flags`` from :func:`shared.trial_table.trial_flags`; ``masks`` with ``iti_span``,
        ``iti``, ``nonout``, ``task``, ``outcome``, ``valid``.
    """
    n, t0, fs = rec["n"], rec["t0"], rec["fs"]
    fl = s4.trial_flags(rec["trials"])
    ref = np.where(fl["responded"] & np.isfinite(fl["outcome"]), fl["outcome"], fl["go_cue"])
    stop = np.where(np.isfinite(fl["next_cue"]), fl["next_cue"] - iti_before_cue_s, t0 + n / fs)
    span_m = ranges_mask(n, t0, fs, ref + iti_after_s, stop)
    licks = np.asarray(rec["licks"], float)
    near_lick = ranges_mask(n, t0, fs, licks - lick_after_s, licks + lick_before_s + 1e-9)
    valid = np.zeros(n, bool)
    valid[int(round(span[1] * fs)):n - int(round(-span[0] * fs))] = True
    resp = fl["responded"].to_numpy() & np.isfinite(fl["outcome"].to_numpy())
    task = ranges_mask(n, t0, fs, fl["go_cue"][resp], fl["outcome"][resp] + iti_after_s)
    kept = fl["kept"].to_numpy() & resp
    out = ranges_mask(n, t0, fs, fl["outcome"][kept] + outcome_period_s[0],
                      np.minimum(fl["outcome"][kept] + outcome_period_s[1], fl["next_cue"][kept]))
    post = ranges_mask(n, t0, fs, fl["outcome"][resp], fl["outcome"][resp] + nonout_gap_s)
    return fl, dict(iti_span=span_m & valid, iti=span_m & ~near_lick & valid, nonout=valid & ~post,
                    task=task, outcome=out & valid, valid=valid)


def lick_rate(rec: dict, refractory_s: float = LICK_REFRACTORY_S, keep_choice: bool = True,
              fs: float = FS, smooth_samples: int = 0) -> Tuple[np.ndarray, int, int]:
    """The one lick rate (review L-1, Matt 2026-12-18): licks/s per bin of the session grid (50 ms at 20 Hz),
    both spouts, the licks of :func:`shared.trial_table.kept_licks` (``refractory_s`` refractory, each trial's choice
    lick kept with ``keep_choice``). Each lick goes to the nearest grid sample, so the rate is causal at the 50 ms bin
    level: a sample's bin holds licks up to half a bin (25 ms) after it. ``smooth_samples`` > 1: a causal running mean
    over that many bins (the bin and the ones before it; no later bin). Returns ``(rate, n_licks, n_kept)``."""
    t = np.asarray(rec["licks"], float)
    k = s4.kept_licks(t, rec["trials"], refractory_s, keep_choice)
    idx = np.floor((k - rec["t0"]) * fs + 0.5).astype(int)
    idx = idx[(idx >= 0) & (idx < rec["n"])]
    rate = np.bincount(idx, minlength=rec["n"]).astype(float) * fs
    return causal_mean(rate, smooth_samples), int(len(t)), int(len(k))


def causal_mean(x: np.ndarray, k: int) -> np.ndarray:
    """Running mean over the current sample and the ``k - 1`` before it (fewer at the start); ``k`` <= 1: ``x``.
    The only smoothing allowed for licks (review L-1: causal at the 50 ms bin level, as :func:`lick_rate`'s bins)."""
    x = np.asarray(x, float)
    if k is None or k <= 1:
        return x
    return pd.Series(x).rolling(int(k), min_periods=1).mean().to_numpy()


# --------------------------------------------------------------------------------------
# design and fit
# --------------------------------------------------------------------------------------
def design(traces: Sequence[np.ndarray], form: str = "cos", fs: float = FS,
           lags_s: Tuple[float, float] = ME_LAGS_S, basis: Optional[Tuple[np.ndarray, np.ndarray]] = None
           ) -> np.ndarray:
    """Intercept, then each trace's lagged copies: raw sample lags over ``lags_s`` (``form="raw"``)
    or projected on the raised cosines (``form="cos"``; ``basis`` = ``(lags, B)``, default
    :data:`COS_LAGS`, :data:`COS_B`). A row whose lags reach off the grid or a missing (NaN) sample is NaN
    (``task_model.lagged_columns``, review IMP-1 / IMP-2); drop it with :func:`finite_rows`."""
    cols = [np.ones(len(traces[0]))]
    lags, B = (COS_LAGS, COS_B) if basis is None else basis
    for x in traces:
        if form == "raw":
            cols.append(tm.lagged_columns(x, fs, lags_s))
        elif form == "cos":
            cols.append(tm.lagged_columns(x, fs, (lags[0], lags[-1])) @ B)
        else:
            raise ValueError(f"form must be 'raw' or 'cos', not {form!r}")
    return np.column_stack(cols)


def finite_rows(X: np.ndarray, *ys: np.ndarray) -> np.ndarray:
    """Rows where the design ``X`` and every signal in ``ys`` (1-D or 2-D) are finite: the samples a fit and a
    score may use (review IMP-1 / IMP-2: missing samples are removed, not set to 0)."""
    ok = np.isfinite(np.asarray(X, float)).all(1)
    for y in ys:
        y = np.asarray(y, float)
        ok &= np.isfinite(y).all(1) if y.ndim == 2 else np.isfinite(y)
    return ok


def kernel_of(b: np.ndarray, form: str, n_traces: int, basis: Optional[Tuple[np.ndarray, np.ndarray]] = None
              ) -> np.ndarray:
    """Per-trace kernels on the lag grid from the coefficients of :func:`design` (intercept
    dropped): ``(n_traces, n_lags)``."""
    w = np.asarray(b)[1:].reshape(n_traces, -1)
    if form == "raw":
        return w
    B = COS_B if basis is None else basis[1]
    return w @ B.T


def fit(X: np.ndarray, y: np.ndarray, rows, ridge: float = RIDGE) -> np.ndarray:
    """Ridge fit on the samples in ``rows`` (:func:`shared.task_model.ridge_fit`)."""
    return tm.ridge_fit(X, y, rows, ridge)


def r2(y: np.ndarray, yhat: np.ndarray, ref=None) -> float:
    """``1 - SS_res / SS_tot`` around ``ref`` (default the mean of ``y``)."""
    ref = y.mean() if ref is None else ref
    return 1.0 - np.sum((y - yhat) ** 2) / np.sum((y - ref) ** 2)


def blocks(idx, k: int = N_BLOCKS) -> List[np.ndarray]:
    """Sample indices (time order) split into ``k`` contiguous blocks."""
    return np.array_split(np.asarray(idx), k)


def cv_r2(X: np.ndarray, y: np.ndarray, rows, groups: Optional[np.ndarray] = None, k: int = N_BLOCKS,
          ridge: float = RIDGE) -> float:
    """Held-out R² over the samples in ``rows``, by ``k`` contiguous blocks of samples (or of
    ``groups``, e.g. trials); pooled over the held-out blocks."""
    rows = np.flatnonzero(rows)
    if groups is None:
        parts = blocks(rows, k)
    else:
        g = groups[rows]
        ug = np.unique(g)
        parts = [rows[np.isin(g, gb)] for gb in np.array_split(ug, k)]
    pred, obs = [], []
    for p in parts:
        train = np.zeros(len(y), bool)
        train[rows] = True
        train[p] = False
        b = fit(X, y, train, ridge)
        pred.append(X[p] @ b)
        obs.append(y[p])
    return r2(np.concatenate(obs), np.concatenate(pred))


def session_fits(rec: dict, fl: pd.DataFrame, masks: Dict[str, np.ndarray],
                 traces: Optional[Sequence[np.ndarray]] = None, form: str = "raw",
                 fit_set: str = "iti", channels: Optional[Sequence[str]] = None,
                 ridge: float = RIDGE, k: int = N_BLOCKS) -> Tuple[list, dict, dict]:
    """The kernel of every channel of a session, its R² and its whole-session prediction.

    Parameters
    ----------
    rec, fl, masks
        Session record, :func:`session_masks` (with the ``span`` of ``form``). Samples where the design
        or the channel is missing are left out of every fit and score (review IMP-1 / IMP-2) and counted
        in ``missing_fit`` / ``missing_outcome`` / ``missing_task`` (samples of those masks dropped).
    traces : sequence of arrays
        Movement regressors (default ``[rec["me"]]``).
    form : {"raw", "cos"}
    fit_set : str
        Mask the kernel is fit on (``iti``, ``iti_span``, ``nonout``).
    channels : sequence of str, optional
        Channels of ``rec["z"]`` (default all).

    Returns
    -------
    (rows, kernels, preds)
        ``rows``: one dict per channel with ``fit_s``, ``r2_fit_in``, ``r2_fit_cv`` (blocks of
        samples), ``r2_iti_in``, ``r2_transfer`` (outcome period), ``r2_transfer_shape``
        (squared r there), ``offset_outcome``, ``r2_outcome_cv`` (kernel fit on the outcome
        period itself, held out by blocks of trials); ``kernels`` / ``preds``: coefficients and
        prediction per channel. M-9 step 1's ``iti_s``, ``r2_iti_cv`` are ``fit_s``,
        ``r2_fit_cv`` with ``fit_set="iti"``.
    """
    traces = [rec["me"]] if traces is None else list(traces)
    X = design(traces, form)
    okX = finite_rows(X)
    tt = rec["t0"] + np.arange(rec["n"]) / rec["fs"]
    trial_of = np.searchsorted(fl["go_cue"].to_numpy(), tt, side="right")
    rows, kernels, preds = [], {}, {}
    chans = list(rec["z"]) if channels is None else list(channels)
    fs = rec["fs"]
    for ch in chans:
        y = np.asarray(rec["z"][ch], float)
        ok = okX & np.isfinite(y)
        it, out, iti = masks[fit_set] & ok, masks["outcome"] & ok, masks["iti"] & ok
        b = fit(X, y, it, ridge)
        yhat = X @ b
        yo = y[out]
        rows.append(dict(
            subject=rec["subject"], session=rec["ses_idx"], channel=ch,
            site=cfg.site_id(rec["subject"], ch), region=cfg.region_of(ch),
            fit_s=it.sum() / fs, outcome_s=out.sum() / fs,
            r2_fit_in=r2(y[it], yhat[it]), r2_fit_cv=cv_r2(X, y, it, k=k, ridge=ridge),
            r2_iti_in=r2(y[iti], yhat[iti]),
            r2_transfer=r2(yo, yhat[out]),
            r2_transfer_shape=np.corrcoef(yo, yhat[out])[0, 1] ** 2,
            offset_outcome=float(np.mean(yo - yhat[out])),
            r2_outcome_cv=cv_r2(X, y, out, groups=trial_of, k=k, ridge=ridge),
            missing_fit=int((masks[fit_set] & ~ok).sum()), missing_outcome=int((masks["outcome"] & ~ok).sum()),
            missing_task=int((masks["task"] & ~ok).sum()),
        ))
        kernels[ch] = b
        preds[ch] = yhat
    return rows, kernels, preds


# --------------------------------------------------------------------------------------
# trial-window values of a trace
# --------------------------------------------------------------------------------------
def window_values(x: np.ndarray, rec: dict, fl: pd.DataFrame, windows: Sequence[str] = WINDOWS
                  ) -> pd.DataFrame:
    """S-4's window values of one trace: ``trial``, ``baseline_precue`` and, per window, the
    window mean from the outcome (cut at the next go cue) minus ``baseline_precue``."""
    t0, fs = rec["t0"], rec["fs"]
    m = s4.peri(x, t0, fs, fl["outcome"].to_numpy(), fl["next_cue"].to_numpy())
    io = s4.window_intended(fl["outcome"].to_numpy(), fl["next_cue"].to_numpy())
    lp = np.arange(s4.BASELINE_PRECUE[0], s4.BASELINE_PRECUE[1] + 1e-9, 1 / fs)
    pre = s4.peri(x, t0, fs, fl["go_cue"].to_numpy(), np.full(len(fl), np.inf), lp)
    ip = s4.window_intended(fl["go_cue"].to_numpy(), np.full(len(fl), np.inf), lp)
    d = pd.DataFrame(dict(trial=fl["trial"].to_numpy(),
                          baseline_precue=s4._window_mean(pre, lp, *s4.BASELINE_PRECUE, intended=ip)))
    for w in windows:          # coverage rule (cfg.MIN_WINDOW_COVERAGE) on both parts
        d[w] = s4._window_mean(m, s4.LAGS, *s4.WINDOWS[w], intended=io) - d["baseline_precue"]
    return d


def _mean_matrix(n, t0, times, stops, lags, a, b, fs):
    sel = (lags >= a - 1e-9) & (lags < b - 1e-9)
    lg = lags[sel]
    tt = np.asarray(times, float)[:, None] + lg[None, :]
    idx = np.round((np.where(np.isfinite(tt), tt, 0) - t0) * fs).astype(int)
    intended = np.isfinite(tt) & (tt < np.asarray(stops, float)[:, None])
    ok = intended & (idx >= 0) & (idx < n)
    cnt = ok.sum(1)
    r, c = np.nonzero(ok)
    w = 1.0 / cnt[r]
    # coverage rule (cfg.MIN_WINDOW_COVERAGE): a window with fewer of its samples on the grid is empty
    short = (cnt == 0) | (cnt < cfg.MIN_WINDOW_COVERAGE * intended.sum(1))
    return sparse.csr_matrix((w, (r, idx[r, c])), shape=(len(tt), n)), short


def window_operator(rec: dict, fl: pd.DataFrame, windows: Sequence[str] = WINDOWS
                    ) -> Dict[str, Tuple[sparse.csr_matrix, np.ndarray]]:
    """``{window: (A, empty)}``: ``A @ x`` is :func:`window_values`' baseline-subtracted value per
    trial for any trace ``x`` (``empty`` marks trials without samples). Linear, so the values of
    the prediction and of the residual are ``A @ pred`` and ``A @ (y - pred)``."""
    n, t0, fs = rec["n"], rec["t0"], rec["fs"]
    lp = np.arange(s4.BASELINE_PRECUE[0], s4.BASELINE_PRECUE[1] + 1e-9, 1 / fs)
    Ab, eb = _mean_matrix(n, t0, fl["go_cue"].to_numpy(), np.full(len(fl), np.inf), lp,
                          *s4.BASELINE_PRECUE, fs)
    out = {}
    for w in windows:
        Aw, ew = _mean_matrix(n, t0, fl["outcome"].to_numpy(), fl["next_cue"].to_numpy(),
                              s4.LAGS, *s4.WINDOWS[w], fs)
        out[w] = ((Aw - Ab).tocsr(), ew | eb)
    return out


def window_terms(ops: dict, positions: np.ndarray, P: np.ndarray, x: np.ndarray,
                 windows: Sequence[str] = WINDOWS, rec: Optional[dict] = None,
                 fl: Optional[pd.DataFrame] = None) -> np.ndarray:
    """Terms of a linear trial model of the window values of trace ``x``: ``P @ v`` with ``v``
    the trials' window values (rows ``positions`` of :func:`window_operator`'s output) and ``P``
    rows of the pseudo-inverse of the trial design (e.g. ``pinv(X)[1:4]`` for reward, rpe_rew,
    rpe_unrew). Returns ``(P.shape[0], len(windows))`` (M-9 step 2's ``_terms``).

    With missing samples in ``x`` (review IMP-1 / IMP-2) and ``rec`` / ``fl`` given, the trials' values are
    :func:`window_values`' means over the samples present (the linear operator would turn one missing sample into a
    missing trial value); without ``rec`` / ``fl`` a missing sample makes the trial's value missing."""
    return P @ window_trial_values(ops, positions, x, windows, rec, fl)


def window_trial_values(ops: dict, positions: np.ndarray, x: np.ndarray, windows: Sequence[str] = WINDOWS,
                        rec: Optional[dict] = None, fl: Optional[pd.DataFrame] = None) -> np.ndarray:
    """``(len(positions), len(windows))`` baseline-subtracted window values of trace ``x`` for the trials at
    ``positions`` (:func:`window_terms`' ``v``): the linear operator when ``x`` is complete, else (``rec`` / ``fl``
    given) :func:`window_values`' means over the samples present, missing for a trial without samples."""
    x = np.asarray(x, float)
    if rec is not None and fl is not None and not np.isfinite(x).all():
        wv = window_values(x, rec, fl, windows)
        return np.column_stack([wv[w].to_numpy(float)[positions] for w in windows])
    return np.column_stack([ops[w][0][positions] @ x for w in windows])
