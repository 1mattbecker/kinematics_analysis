"""Regret licks, workstream B (WIP, to be folded into ``analysis/regret_licks.py``): which time window after an
unrewarded outcome predicts a switch of choice on the next answered trial.

"Predict" means ADDED held-out prediction: a logistic regression of ``switch_next`` with a baseline of outcome
history and the behavioural model's values (B2), plus one term "a lick on the other (or chosen) spout in window w",
scored on sessions held out from the fit, per mouse, and summarised over mice (Wilcoxon against 0, mice positive).
Nothing here separates an early expression of an already decided switch from a cause; the results are about where
in time the information sits.

Sections (each ``section_<name>(events, licks, settings, design=None) -> dict[str, DataFrame]``, no plotting):

``raw`` (primary)           counts at every filter per mouse; P(switch next) with vs without a lick in each window
                            (from the choice lick, counted back from the next cue, by task period), failure and
                            success rows, per mouse.
``baselines`` (primary)     held-out prediction of B1 (history) and B2 (history + model) over B0; calibration of B2
                            for trials with vs without a regret lick; observed vs B2-predicted switch rates.
``windows`` (primary)       added prediction of one window term over B2, other-spout and chosen-spout licks, failure
                            and success rows.
``full`` (primary)          all choice-aligned windows together (a partition of the interval) and leave-one-window-out.
``conditional`` (primary)   the early class given late + "last lick before the cue on the other spout", and the reverse.
                            After the sections, ``strength_tables`` puts failures and successes side by side per window
                            with a per-lick strength (coefficient; held-out bits per trial with the lick) and paired
                            Wilcoxon tests across mice (early vs late after failure; failure vs success).
``sliding`` (primary)       0.5 s windows from the choice lick and counted back from the next cue, over B2.
``variants`` (sensitivity)  early / late / any under the strict identity rule, two or more other-spout licks, the
                            very next trial answered, and over B1 instead of B2.

The regret lick and the trial sets come only from :mod:`shared.regret_events` (``trial_sets``, ``first_other_lick``,
``licks_in_window``), with the definitions held in :class:`PredictSettings`.
"""
from __future__ import annotations

import dataclasses
import json
import os
import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
from scipy.special import expit
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold

from shared import regret_events as rev
from shared import stats as sst

OUT_DIR = os.path.join(rev._paths.SCRATCH, "predict")

#: Okabe-Ito colours (no signal is drawn here): spout identity and outcome rows
COLOR = {"other": "#009E73", "chosen": "#333333", "failure": "#7f7f7f", "success": "#E69F00",
         "B1": "#56B4E9", "B2": "#0072B2", "none": "#999999"}


@dataclass(frozen=True)
class PredictSettings:
    """Every analytic choice of workstream B.

    Attributes
    ----------
    trial_set_rule : rev.TrialSetRule
        Which answered trials are failures / successes (auto water, the trial after it, reward-delay sessions).
    definition : rev.RegretDefinition
        The event lick (identity rule, latency, periods, run requirement). Window terms intersect its latency window
        and periods with the window's.
    variants : tuple of (label, RegretDefinition)
        Other definitions for the ``variants`` section.
    early_late_s : float
        Early / late boundary, s from the choice lick (1.0 s, fixed from the data by workstream A: the failure-specific
        hazard of a first other-spout lick returns to the success level at 1.0 s).
    early_late_alt_s : float
        The earlier provisional boundary, kept as a second early / late pair (``early_1.5``, ``late_1.5``).
    choice_edges_s : tuple
        Window edges from the choice lick for the single-window ladder; the last window runs from the last edge to the
        next cue.
    full_last_edge_s : float
        In the full model, the last window runs from this edge to the next cue, so the windows partition every
        interval (every interval is >= ~5 s).
    full_groups_s : tuple of (a, b)
        Groups of those windows left out together (``leave group out``): what early (< 1 s), middle and late (to the
        cue) licking add beyond the other groups. Neighbouring windows are redundant (one bout spans several), so the
        single-window leave-one-out understates a period's unique share.
    cue_windows_s : tuple of (a, b)
        Windows counted back from the next go cue, (a, b] s before the cue.
    periods : tuple
        Task periods tested as windows.
    sliding_width_s, sliding_step_s, sliding_max_s : float
        Sliding window (both alignments).
    sliding_chosen : bool
        Also run the sliding scan for chosen-spout licks (failure rows).
    history_lags : int
        Previous answered trials in the history baseline (rows without that many earlier answered trials in the
        session are left out and counted).
    next_trial : {"next_answered", "very_next"}
        Target: the next answered trial whatever lies between, or only rows whose very next trial was answered.
    l2_lambda : float
        Ridge penalty on the standardised coefficients (intercept unpenalised), in units of the summed log-likelihood
        (lambda = 1 is sklearn's C = 1).
    max_folds : int
        Folds of whole sessions per mouse: min(max_folds, sessions); leave-one-session-out when sessions <= max_folds.
    min_sessions, min_switches : int
        A mouse enters the models only with at least this many sessions and switches on the model rows.
    min_event_trials : int
        A window term is scored for a mouse only if at least this many rows have the lick (and this many lack it).
    calib_bins : int
        Quantile bins of the B2 prediction for the calibration table.
    """
    trial_set_rule: rev.TrialSetRule = field(default_factory=rev.TrialSetRule)
    definition: rev.RegretDefinition = field(default_factory=rev.RegretDefinition)
    variants: tuple = (("strict", rev.RegretDefinition(name="strict", rule="strict")),
                       ("min2", rev.RegretDefinition(name="min2", min_other_licks=2)))
    early_late_s: float = 1.0
    early_late_alt_s: float = 1.5
    choice_edges_s: tuple = (0.0, 0.25, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)
    full_last_edge_s: float = 4.0
    full_groups_s: tuple = ((0.0, 1.0), (1.0, 4.0), (4.0, float("inf")))
    cue_windows_s: tuple = ((0.0, 1.0), (1.0, 1.5), (1.5, 2.0), (2.0, 3.0), (3.0, 4.0), (4.0, 6.0))
    periods: tuple = ("consumption", "iti", "delay")
    sliding_width_s: float = 0.5
    sliding_step_s: float = 0.5
    sliding_max_s: float = 8.0
    sliding_chosen: bool = True
    history_lags: int = 5
    next_trial: str = "next_answered"
    l2_lambda: float = 1.0
    max_folds: int = 5
    min_sessions: int = 5
    min_switches: int = 30
    min_event_trials: int = 10
    calib_bins: int = 10


ROWSETS = ("failure", "success")
B1_BASE = ["switch_cur", "unrewarded_run", "trial_frac", "log_time_programmed"]
B2_EXTRA = ["Q_chosen", "Q_unchosen", "Q_diff", "RPE_earned", "logit_p_other_next"]


def _log(msg: str, path: Optional[str] = None) -> None:
    line = f"{time.strftime('%H:%M:%S')} {msg}"
    print(line, flush=True)
    if path:
        with open(path, "a") as fh:
            fh.write(line + "\n")


# --------------------------------------------------------------------------------------
# design: trial rows, baselines and window indicators
# --------------------------------------------------------------------------------------
def _fmt(x: float) -> str:
    return "cue" if not np.isfinite(x) else f"{x:g}"


def _window_def(base: rev.RegretDefinition, a: float, b: float, periods=None) -> rev.RegretDefinition:
    """``base`` restricted to latency [a, b) (and ``periods``): the intersection with the base definition."""
    per = tuple(p for p in base.periods if periods is None or p in periods)
    return dataclasses.replace(base, lat_min_s=max(base.lat_min_s, a), lat_max_s=min(base.lat_max_s, b), periods=per)


def _history(trials: pd.DataFrame, lags: int) -> pd.DataFrame:
    """Reward x choice history over the previous ``lags`` answered trials of the session (all answered rows of the
    event table, in trial order): ``same_k`` (that trial's choice = this choice), ``rew_same_k`` / ``rew_other_k``
    (water on that trial and it was on this / the other side). NaN where the session has fewer earlier trials."""
    t = trials[["ses_idx", "trial", "choice", "rewarded"]].copy()
    t["_i"] = np.arange(len(t))
    t = t.sort_values(["ses_idx", "trial"], kind="stable")
    g = t.groupby("ses_idx", sort=False)
    out = {}
    ch = t["choice"].to_numpy(float)
    for k in range(1, lags + 1):
        pc = g["choice"].shift(k).to_numpy(float)
        pr = g["rewarded"].shift(k).astype(float).to_numpy()
        same = np.where(np.isfinite(pc), (pc == ch).astype(float), np.nan)
        out[f"same_{k}"] = same
        out[f"rew_same_{k}"] = pr * same
        out[f"rew_other_{k}"] = pr * (1 - same)
    h = pd.DataFrame(out, index=t["_i"].to_numpy()).sort_index()
    h.index = trials.index
    return h


def _last_lick_other(trials: pd.DataFrame, licks: pd.DataFrame, rule: str) -> pd.Series:
    """1 if the last kept lick (identity ``rule``) before the next cue was on the other spout; 0 otherwise (including
    when no lick followed the choice lick, then the choice lick is the last). NaN on a session's last trial."""
    m = licks["trial"].notna().to_numpy() & ~licks["is_choice_lick"].to_numpy(bool) & licks[f"kept_{rule}"].to_numpy(bool)
    l = licks.loc[m, ["ses_idx", "trial", "time", "same_spout"]].sort_values(["ses_idx", "trial", "time"])
    last = l.groupby(["ses_idx", "trial"]).tail(1)
    s = pd.Series((~last["same_spout"].astype(bool)).astype(float).to_numpy(),
                  index=pd.MultiIndex.from_frame(last[["ses_idx", "trial"]].astype({"trial": "int64"})))
    keys = pd.MultiIndex.from_frame(trials[["ses_idx", "trial"]].astype({"trial": "int64"}))
    out = pd.Series(s.reindex(keys).fillna(0.0).to_numpy(), index=trials.index)
    out[~np.isfinite(trials["next_cue"].to_numpy(float))] = np.nan
    return out


def window_specs(settings: PredictSettings) -> pd.DataFrame:
    """Every window term: family (choice / cue / period / last_lick / class), label, bounds and availability rule."""
    rows = []
    e = list(settings.choice_edges_s)
    for a, b in zip(e[:-1], e[1:]):
        rows.append(dict(family="choice", window=f"{a:g}-{b:g}", a=a, b=b, need_s=b))
    rows.append(dict(family="choice", window=f"{e[-1]:g}-cue", a=e[-1], b=np.inf, need_s=e[-1]))
    for a, b in settings.cue_windows_s:
        rows.append(dict(family="cue", window=f"{a:g}-{b:g}", a=a, b=b, need_s=b))
    for p in settings.periods:
        rows.append(dict(family="period", window=p, a=0.0, b=np.inf, need_s=0.0))
    rows.append(dict(family="last_lick", window="last lick other", a=np.nan, b=np.nan, need_s=0.0))
    el = settings.early_late_s
    rows += [dict(family="class", window="early", a=0.0, b=el, need_s=el),
             dict(family="class", window="late", a=el, b=np.inf, need_s=el),
             dict(family="class", window="any", a=0.0, b=np.inf, need_s=0.0)]
    al = settings.early_late_alt_s
    rows += [dict(family="class", window=f"early_{al:g}", a=0.0, b=al, need_s=al),
             dict(family="class", window=f"late_{al:g}", a=al, b=np.inf, need_s=al)]
    return pd.DataFrame(rows)


def _indicator(trials, licks, definition, family, a, b, spout, window):
    """0/1 per trial: a lick (``spout``) of ``definition`` in the window; NaN on a session's last trial."""
    if family in ("choice", "class"):
        ev = rev.first_other_lick(trials, licks, _window_def(definition, a, b), spout=spout)
    elif family == "period":
        ev = rev.first_other_lick(trials, licks, _window_def(definition, 0.0, np.inf, periods=(window,)), spout=spout)
    elif family == "cue":
        # counted back from the cue: identity rule of the definition only (licks_in_window has no run requirement)
        n = rev.licks_in_window(trials, licks, a, b, spout=spout, rule=definition.rule, align="next_cue")
        return (n > 0).astype(float).where(n.notna())
    elif family == "last_lick":
        if spout != "other":
            return None
        return _last_lick_other(trials, licks, definition.rule)
    else:
        raise ValueError(family)
    x = ev["has_event"].astype(float)
    x[~ev["has_next_cue"].to_numpy()] = np.nan
    return x


def build_design(events: pd.DataFrame, licks: pd.DataFrame, settings: PredictSettings,
                 definition: Optional[rev.RegretDefinition] = None, sliding: bool = True,
                 log_path: Optional[str] = None) -> dict:
    """Rows, baseline columns, window indicators and availability for the failure and success trials.

    Returns
    -------
    dict
        ``rows``: DataFrame (index = event-table index) of every failure / success trial with ``rowset``, target,
        baseline columns, flags of each filter step; ``ind``: DataFrame of indicator columns ``<spout>|<family>|<window>``;
        ``avail``: DataFrame of the same columns, True where the window is available on the trial; ``specs``: window
        specs (with the sliding windows).
    """
    d = definition or settings.definition
    t0 = time.time()
    sets = rev.trial_sets(events, settings.trial_set_rule)
    keep = sets["failure"] | sets["success"]
    tr = events.loc[keep].copy()
    tr["rowset"] = np.where(sets.loc[keep, "failure"], "failure", "success")
    hist = _history(events, settings.history_lags).loc[keep]
    tr = pd.concat([tr, hist], axis=1)
    tr["switch_cur"] = tr["switch"].astype(float)
    tr["unrewarded_run"] = tr["unrewarded_run"].astype(float)
    # time available, as programmed (choice lick -> end of the first delay window): licking cannot change it,
    # unlike censor_s, which grows with every delay-window lick (a reset postpones the cue)
    choice_t = tr["choice_lick_time"].fillna(tr["choice_time"])
    prog = tr["next_delay_start"] + tr["next_delay_duration"] - choice_t
    tr["time_programmed_s"] = prog
    tr["log_time_programmed"] = np.log(prog.where(prog > 0))
    q_c, q_u = tr["Q_chosen"].astype(float), tr["Q_unchosen"].astype(float)
    tr["Q_diff"] = q_c - q_u
    p = tr["p_other_next_model"].astype(float).clip(1e-4, 1 - 1e-4)
    tr["logit_p_other_next"] = np.log(p / (1 - p))
    tr["y"] = tr["switch_next"].astype(float)
    hist_cols = list(hist.columns)
    b1 = hist_cols + B1_BASE
    b2 = b1 + B2_EXTRA
    # filter flags (in order)
    tr["f_next_answered"] = tr["y"].notna()
    tr["f_very_next"] = tr["f_next_answered"] & tr["next_trial_answered"].astype(bool)
    tr["f_target"] = tr["f_very_next"] if settings.next_trial == "very_next" else tr["f_next_answered"]
    tr["f_history"] = tr["f_target"] & np.isfinite(tr[b1].to_numpy(float)).all(1)
    tr["f_model"] = tr["f_history"] & ~tr["poor_model_fit"].astype(bool) & np.isfinite(tr[b2].to_numpy(float)).all(1)

    specs = window_specs(settings)
    if sliding:
        w, st, mx = settings.sliding_width_s, settings.sliding_step_s, settings.sliding_max_s
        starts = np.round(np.arange(0.0, mx - w + 1e-9, st), 6)
        sl = [dict(family="slide_choice", window=f"{a:g}-{a + w:g}", a=a, b=a + w, need_s=a + w) for a in starts]
        sl += [dict(family="slide_cue", window=f"{a:g}-{a + w:g}", a=a, b=a + w, need_s=a + w) for a in starts]
        specs = pd.concat([specs, pd.DataFrame(sl)], ignore_index=True)
    ind, avail = {}, {}
    censor = tr["censor_s"].to_numpy(float)
    for _, s in specs.iterrows():
        fam = s["family"]
        base_fam = {"slide_choice": "choice", "slide_cue": "cue"}.get(fam, fam)
        for spout in ("other", "chosen"):
            if fam.startswith("slide") and spout == "chosen" and not settings.sliding_chosen:
                continue
            x = _indicator(events, licks, d, base_fam, s["a"], s["b"], spout, s["window"])
            if x is None:
                continue
            col = f"{spout}|{fam}|{s['window']}"
            ind[col] = x.loc[keep].to_numpy(float)
            avail[col] = censor >= s["need_s"] - 1e-9
    ind = pd.DataFrame(ind, index=tr.index)
    avail = pd.DataFrame(avail, index=tr.index)
    _log(f"design ({d.name}, rule {d.rule}, min_other_licks {d.min_other_licks}): {len(tr)} rows, "
         f"{ind.shape[1]} indicators, {time.time() - t0:.0f} s", log_path)
    return dict(rows=tr, ind=ind, avail=avail, specs=specs, b1=b1, b2=b2, definition=d)


# --------------------------------------------------------------------------------------
# fitting: ridge logistic regression, cross-validated over whole sessions within a mouse
# --------------------------------------------------------------------------------------
def _ridge_logit(X: np.ndarray, y: np.ndarray, lam: float, iters: int = 100) -> np.ndarray:
    """Newton fit (with step halving on the penalised log-likelihood) of a logistic regression with intercept (first
    returned value, unpenalised) and L2 ``lam`` on the other coefficients."""
    n, k = X.shape
    A = np.c_[np.ones(n), X]
    w = np.zeros(k + 1)
    ybar = np.clip(y.mean(), 1e-4, 1 - 1e-4)
    w[0] = np.log(ybar / (1 - ybar))
    P = np.full(k + 1, lam)
    P[0] = 0.0

    def objective(v):
        eta = A @ v
        return float(np.sum(y * eta - np.logaddexp(0.0, eta)) - 0.5 * np.sum(P * v * v))

    f = objective(w)
    for _ in range(iters):
        mu = expit(A @ w)
        g = A.T @ (y - mu) - P * w
        H = (A * (mu * (1 - mu))[:, None]).T @ A + np.diag(P) + 1e-9 * np.eye(k + 1)
        try:
            step = np.linalg.solve(H, g)
        except np.linalg.LinAlgError:
            step = np.linalg.lstsq(H, g, rcond=None)[0]
        t = 1.0
        while t > 1e-8:
            f_new = objective(w + t * step)
            if f_new >= f - 1e-12:
                break
            t *= 0.5
        w = w + t * step
        converged = abs(f_new - f) < 1e-10 * (1 + abs(f)) or np.max(np.abs(t * step)) < 1e-8
        f = f_new
        if converged:
            break
    return w


def _folds(groups: np.ndarray, max_folds: int):
    n_g = len(np.unique(groups))
    return list(GroupKFold(n_splits=min(max_folds, n_g)).split(np.zeros(len(groups)), groups=groups))


def _cv(X: np.ndarray, y: np.ndarray, folds, lam: float):
    """Out-of-fold probabilities and the term coefficients (last column, per unit of X) averaged over folds."""
    p = np.empty(len(y))
    coefs = []
    for tr_i, te_i in folds:
        if X.shape[1]:
            mu, sd = X[tr_i].mean(0), X[tr_i].std(0)
            sd[sd < 1e-9] = 1.0
            Z = (X - mu) / sd
        else:
            Z, sd = X, np.ones(0)
        w = _ridge_logit(Z[tr_i], y[tr_i], lam)
        p[te_i] = expit(w[0] + Z[te_i] @ w[1:])
        coefs.append(w[1:] / sd if X.shape[1] else w[1:])
    return p, np.mean(coefs, 0)


def _ll_bits(y: np.ndarray, p: np.ndarray) -> np.ndarray:
    """Per-trial held-out log-likelihood, bits."""
    p = np.clip(p, 1e-9, 1 - 1e-9)
    return y * np.log2(p) + (1 - y) * np.log2(1 - p)


def _bits(y: np.ndarray, p: np.ndarray) -> float:
    return float(np.mean(_ll_bits(y, p)))


def _auc(y: np.ndarray, p: np.ndarray) -> float:
    return float(roc_auc_score(y, p)) if 0 < y.sum() < len(y) else np.nan


class _MouseFits:
    """Per (rowset, mouse): the model rows, folds and a cache of baseline predictions keyed by row mask."""

    def __init__(self, design: dict, settings: PredictSettings, rowset: str, subject, base: str = "B2"):
        r = design["rows"]
        self.m = ((r["rowset"] == rowset) & (r["subject"] == subject) & r["f_model"]).to_numpy()
        self.rows = r[self.m]
        self.y = self.rows["y"].to_numpy(float)
        self.ses = self.rows["ses_idx"].to_numpy()
        self.Xb = self.rows[design["b2"] if base == "B2" else design["b1"]].to_numpy(float)
        self.settings = settings
        self.cache = {}

    def baseline(self, sub: np.ndarray):
        key = sub.tobytes()
        if key not in self.cache:
            folds = _folds(self.ses[sub], self.settings.max_folds)
            p, _ = _cv(self.Xb[sub], self.y[sub], folds, self.settings.l2_lambda)
            self.cache[key] = (folds, p)
        return self.cache[key]

    def added(self, terms: np.ndarray, sub: np.ndarray, base_cols: Optional[np.ndarray] = None) -> dict:
        """Held-out score of baseline (+ ``base_cols``) + ``terms`` minus baseline (+ ``base_cols``) on rows ``sub``."""
        y = self.y[sub]
        if base_cols is None:
            folds, p0 = self.baseline(sub)
            X0 = self.Xb[sub]
        else:
            X0 = np.c_[self.Xb[sub], base_cols[sub]]
            folds = _folds(self.ses[sub], self.settings.max_folds)
            p0, _ = _cv(X0, y, folds, self.settings.l2_lambda)
        T = terms[sub] if terms.ndim == 2 else terms[sub][:, None]
        p1, coef = _cv(np.c_[X0, T], y, folds, self.settings.l2_lambda)
        # per-lick strength: held-out gain per trial WITH the lick (any term column 1); independent of how often
        ev = T.sum(1) > 0
        gain = _ll_bits(y, p1) - _ll_bits(y, p0)
        return dict(d_bits=_bits(y, p1) - _bits(y, p0), d_auc=_auc(y, p1) - _auc(y, p0),
                    coef=float(coef[-1]), bits_base=_bits(y, p0),
                    d_bits_event=float(gain[ev].mean()) if ev.any() else np.nan,
                    d_bits_noevent=float(gain[~ev].mean()) if (~ev).any() else np.nan)


def eligible_mice(design: dict, settings: PredictSettings, rowset: str) -> pd.DataFrame:
    """Mice with enough sessions and switches on the model rows of ``rowset`` (others listed with the reason)."""
    r = design["rows"]
    r = r[(r["rowset"] == rowset) & r["f_model"]]
    g = r.groupby("subject").agg(sessions=("ses_idx", "nunique"), rows=("y", "size"), switches=("y", "sum"))
    g["eligible"] = (g["sessions"] >= settings.min_sessions) & (g["switches"] >= settings.min_switches)
    g["reason"] = np.where(g["sessions"] < settings.min_sessions, f"sessions < {settings.min_sessions}",
                           np.where(g["switches"] < settings.min_switches, f"switches < {settings.min_switches}", ""))
    g["rowset"] = rowset
    return g.reset_index()


def summarise(per_mouse: pd.DataFrame, keys: List[str], cols=("d_bits", "d_auc", "coef", "d_bits_event")
              ) -> pd.DataFrame:
    """One row per ``keys``: mice, mean, SD and median of each score, mice positive, Wilcoxon p against 0."""
    out = []
    for k, g in per_mouse.groupby(keys, sort=False, dropna=False):
        row = dict(zip(keys, k if isinstance(k, tuple) else (k,)))
        for c in cols:
            if c not in g:
                continue
            v = g[c].to_numpy(float)
            v = v[np.isfinite(v)]
            mean, p, n = sst.wilcoxon_animals(v)
            row.update({f"{c}_n_mice": n, f"{c}_mean": mean, f"{c}_sd": float(np.std(v, ddof=1)) if n > 1 else np.nan,
                        f"{c}_median": float(np.median(v)) if n else np.nan,
                        f"{c}_pos": int((v > 0).sum()), f"{c}_p": p})
        for c in ("n_rows", "n_event"):
            if c in g:
                row[c] = int(g[c].sum())
        out.append(row)
    return pd.DataFrame(out)


# --------------------------------------------------------------------------------------
# sections
# --------------------------------------------------------------------------------------
def _design(events, licks, settings, design):
    return design if design is not None else build_design(events, licks, settings)


def section_raw(events: pd.DataFrame, licks: pd.DataFrame, settings: PredictSettings = PredictSettings(),
                design: Optional[dict] = None) -> Dict[str, pd.DataFrame]:
    """Counts at every filter and P(switch next) with vs without a lick in each window, per mouse (no model).

    Rows here are the target rows (``f_target``, the next answered trial exists); a trial counts in a window only
    where the whole window lies before the next cue."""
    D = _design(events, licks, settings, design)
    r, ind, av = D["rows"], D["ind"], D["avail"]
    # counts per filter step
    sets = rev.trial_sets(events, settings.trial_set_rule)
    cnt = []
    for rowset in ROWSETS:
        base = events[sets[rowset]]
        rr = r[r["rowset"] == rowset]
        stp = [(f"{rowset} (trial set)", base),
               ("next answered trial exists", rr[rr["f_next_answered"]]),
               ("very next trial answered", rr[rr["f_very_next"]]),
               (f"target rows ({settings.next_trial})", rr[rr["f_target"]]),
               (f"{settings.history_lags} earlier answered trials (B1 rows)", rr[rr["f_history"]]),
               ("model latents, not poor fit (B2 rows)", rr[rr["f_model"]])]
        for i, (name, d) in enumerate([("answered trials", events)] + stp if rowset == "failure" else stp):
            per = d.groupby("subject").agg(trials=("trial", "size"), sessions=("ses_idx", "nunique"))
            if "y" in d:
                per["switches"] = d.groupby("subject")["y"].sum()
            for subj, x in per.iterrows():
                cnt.append(dict(rowset=rowset, step=name, subject=subj, **x.to_dict()))
            cnt.append(dict(rowset=rowset, step=name, subject="all", trials=len(d), sessions=d["ses_idx"].nunique(),
                            mice=d["subject"].nunique(), switches=float(d["y"].sum()) if "y" in d else np.nan))
    counts = pd.DataFrame(cnt)
    # raw P(switch)
    out = []
    tgt = r["f_target"].to_numpy()
    for col in ind.columns:
        spout, fam, win = col.split("|")
        if fam.startswith("slide"):
            continue
        x = ind[col].to_numpy(float)
        a = av[col].to_numpy() & tgt & np.isfinite(x)
        df = pd.DataFrame(dict(rowset=r["rowset"].to_numpy()[a], subject=r["subject"].to_numpy()[a],
                               x=x[a], y=r["y"].to_numpy(float)[a]))
        for (rs, subj), g in df.groupby(["rowset", "subject"]):
            e, ne = g[g["x"] == 1], g[g["x"] == 0]
            out.append(dict(rowset=rs, subject=subj, spout=spout, family=fam, window=win,
                            n_available=len(g), n_total=int(((r["rowset"] == rs) & (r["subject"] == subj)
                                                             & r["f_target"]).sum()),
                            n_event=len(e), switch_event=e["y"].sum(), switch_noevent=ne["y"].sum(),
                            p_switch_event=e["y"].mean() if len(e) else np.nan,
                            p_switch_noevent=ne["y"].mean() if len(ne) else np.nan))
    raw = pd.DataFrame(out)
    raw["frac_available"] = raw["n_available"] / raw["n_total"]
    raw["d_p_switch"] = raw["p_switch_event"] - raw["p_switch_noevent"]
    pooled = raw.groupby(["rowset", "spout", "family", "window"], sort=False).agg(
        mice=("subject", "nunique"), n_available=("n_available", "sum"), n_total=("n_total", "sum"),
        n_event=("n_event", "sum"), switch_event=("switch_event", "sum"), switch_noevent=("switch_noevent", "sum"),
        mean_p_event=("p_switch_event", "mean"), mean_p_noevent=("p_switch_noevent", "mean"),
        mean_d_p=("d_p_switch", "mean"), mice_d_pos=("d_p_switch", lambda v: int((v > 0).sum()))).reset_index()
    pooled["p_switch_event_pooled"] = pooled["switch_event"] / pooled["n_event"]
    pooled["p_switch_noevent_pooled"] = pooled["switch_noevent"] / (pooled["n_available"] - pooled["n_event"])
    return dict(counts=counts, raw_windows=raw, raw_pooled=pooled)


def section_baselines(events: pd.DataFrame, licks: pd.DataFrame, settings: PredictSettings = PredictSettings(),
                      design: Optional[dict] = None) -> Dict[str, pd.DataFrame]:
    """Held-out B1 and B2 over B0 (B2 rows; B1 also on all B1 rows), calibration of B2 by regret lick, and observed vs
    B2-predicted switch rates with vs without a lick (early / late / any)."""
    D = _design(events, licks, settings, design)
    r, ind = D["rows"], D["ind"]
    lam = settings.l2_lambda
    scores, cal, rem, elig = [], [], [], []
    for rowset in ROWSETS:
        el = eligible_mice(D, settings, rowset)
        elig.append(el)
        for subj in el.loc[el["eligible"], "subject"]:
            for rows_name, flag in (("B2 rows", "f_model"), ("B1 rows", "f_history")):
                m = ((r["rowset"] == rowset) & (r["subject"] == subj) & r[flag]).to_numpy()
                rr = r[m]
                y = rr["y"].to_numpy(float)
                folds = _folds(rr["ses_idx"].to_numpy(), settings.max_folds)
                p0, _ = _cv(np.zeros((len(y), 0)), y, folds, lam)
                preds = {"B0": p0}
                for name, cols in (("B1", D["b1"]), ("B2", D["b2"])):
                    if name == "B2" and rows_name == "B1 rows":
                        continue
                    preds[name], _ = _cv(rr[cols].to_numpy(float), y, folds, lam)
                for name, p in preds.items():
                    scores.append(dict(rowset=rowset, rows=rows_name, subject=subj, model=name, n_rows=len(y),
                                       n_sessions=rr["ses_idx"].nunique(), switches=y.sum(), bits=_bits(y, p),
                                       auc=_auc(y, p), d_bits=_bits(y, p) - _bits(y, p0)))
                if rows_name != "B2 rows":
                    continue
                pb2 = preds["B2"]
                for cls in ("early", "late", "any"):
                    x = ind.loc[rr.index, f"other|class|{cls}"].to_numpy(float)
                    for val in (1.0, 0.0):
                        s = x == val
                        rem.append(dict(rowset=rowset, subject=subj, window=cls, lick=bool(val), n=int(s.sum()),
                                        observed=y[s].mean() if s.any() else np.nan,
                                        predicted_B2=pb2[s].mean() if s.any() else np.nan,
                                        predicted_B0=p0[s].mean() if s.any() else np.nan))
                x = ind.loc[rr.index, "other|class|any"].to_numpy(float)
                cal.append(pd.DataFrame(dict(rowset=rowset, subject=subj, p_B2=pb2, y=y, lick=x == 1)))
    scores = pd.DataFrame(scores)
    rem = pd.DataFrame(rem)
    cal = pd.concat(cal, ignore_index=True)
    # calibration: quantile bins of the B2 prediction (per rowset, pooled over mice), by regret lick
    calib = []
    for rowset, g in cal.groupby("rowset"):
        edges = np.unique(np.quantile(g["p_B2"], np.linspace(0, 1, settings.calib_bins + 1)))
        g = g.assign(bin=np.clip(np.searchsorted(edges, g["p_B2"], "right") - 1, 0, len(edges) - 2))
        for (b, lick), h in g.groupby(["bin", "lick"]):
            calib.append(dict(rowset=rowset, bin=b, lick=lick, n=len(h), mice=h["subject"].nunique(),
                              predicted=h["p_B2"].mean(), observed=h["y"].mean()))
    calib = pd.DataFrame(calib)
    summ = summarise(scores[scores["model"] != "B0"], ["rowset", "rows", "model"], cols=("d_bits", "auc"))
    # per mouse: raw difference (lick - no lick) observed, and after B2 (observed - predicted)
    w = rem.pivot_table(index=["rowset", "subject", "window"], columns="lick",
                        values=["observed", "predicted_B2", "n"]).reset_index()
    w.columns = ["_".join(str(c) for c in col if c != "") for col in w.columns]
    w["d_observed"] = w["observed_True"] - w["observed_False"]
    w["d_predicted_B2"] = w["predicted_B2_True"] - w["predicted_B2_False"]
    w["d_residual_B2"] = w["d_observed"] - w["d_predicted_B2"]
    rem_sum = summarise(w.assign(coef=np.nan), ["rowset", "window"], cols=("d_observed", "d_predicted_B2",
                                                                          "d_residual_B2"))
    return dict(eligible=pd.concat(elig, ignore_index=True), baseline_scores=scores, baseline_summary=summ,
                calibration=calib, remaining=rem, remaining_mouse=w, remaining_summary=rem_sum)


_JOB = {}
N_JOBS = 1        # worker processes over mice (set by main / the caller; not an analytic choice)


def _map_mice(fn, tasks):
    """``fn(task)`` for each task, in a fork pool of ``N_JOBS`` workers (state passed through ``_JOB``)."""
    if N_JOBS <= 1 or len(tasks) < 2:
        return [fn(t) for t in tasks]
    import multiprocessing as mp
    with mp.get_context("fork").Pool(N_JOBS) as pool:
        return pool.map(fn, tasks, chunksize=1)


def _term_scores_mouse(task) -> list:
    rowset, subj = task
    D, settings, cols, base, variant = (_JOB[k] for k in ("D", "settings", "cols", "base", "variant"))
    out = []
    mf = _MouseFits(D, settings, rowset, subj, base=base)
    idx = mf.rows.index
    for col in cols:
        spout, fam, win = col.split("|")
        x = D["ind"].loc[idx, col].to_numpy(float)
        sub = D["avail"].loc[idx, col].to_numpy() & np.isfinite(x)
        n_ev = int(np.nansum(x[sub]))
        row = dict(rowset=rowset, subject=subj, spout=spout, family=fam, window=win, variant=variant,
                   base=base, n_rows=int(sub.sum()), n_event=n_ev, n_model_rows=len(x),
                   p_switch_event=mf.y[sub][x[sub] == 1].mean() if n_ev else np.nan,
                   p_switch_noevent=mf.y[sub][x[sub] == 0].mean() if sub.sum() > n_ev else np.nan)
        ok = (n_ev >= settings.min_event_trials and sub.sum() - n_ev >= settings.min_event_trials
              and len(np.unique(mf.ses[sub])) >= 2 and 0 < mf.y[sub].sum() < sub.sum())
        if ok:
            row.update(mf.added(x, sub))
        else:
            row.update(d_bits=np.nan, d_auc=np.nan, coef=np.nan, bits_base=np.nan, d_bits_event=np.nan,
                       d_bits_noevent=np.nan)
        out.append(row)
    return out


def _term_scores(D, settings, cols, rowsets=ROWSETS, base="B2", variant="default") -> pd.DataFrame:
    """Added held-out score of each single indicator column over the baseline, per eligible mouse. A term is scored
    for a mouse only with >= ``min_event_trials`` rows with and without the lick, in >= 2 sessions."""
    tasks = []
    for rowset in rowsets:
        el = eligible_mice(D, settings, rowset)
        tasks += [(rowset, subj) for subj in el.loc[el["eligible"], "subject"]]
    _JOB.update(D=D, settings=settings, cols=list(cols), base=base, variant=variant)
    res = _map_mice(_term_scores_mouse, tasks)
    return pd.DataFrame([row for part in res for row in part])


def section_windows(events: pd.DataFrame, licks: pd.DataFrame, settings: PredictSettings = PredictSettings(),
                    design: Optional[dict] = None) -> Dict[str, pd.DataFrame]:
    """Added prediction of one window term over B2 (each on the rows where the window is available)."""
    D = _design(events, licks, settings, design)
    cols = [c for c in D["ind"].columns if not c.split("|")[1].startswith("slide")]
    pm = _term_scores(D, settings, cols)
    return dict(window_scores=pm, window_summary=summarise(pm, ["rowset", "spout", "family", "window"]))


def _full_mouse(task) -> list:
    rowset, subj = task
    D, settings, X, names = (_JOB[k] for k in ("D", "settings", "X", "names"))
    mf = _MouseFits(D, settings, rowset, subj)
    sub = np.ones(len(mf.y), bool)
    out = []
    for spout in ("other", "chosen"):
        T = X[spout][mf.m]
        full = mf.added(T, sub)
        out.append(dict(rowset=rowset, subject=subj, spout=spout, test="all windows", window="all",
                        n_rows=len(mf.y), n_event=int((T.sum(1) > 0).sum()), **full))
        for j, nm in enumerate(names):
            keep_cols = np.delete(np.arange(T.shape[1]), j)
            # leave-one-out: (baseline + all) - (baseline + all but j)
            res = mf.added(T[:, [j]], sub, base_cols=T[:, keep_cols])
            out.append(dict(rowset=rowset, subject=subj, spout=spout, test="leave one out", window=nm,
                            n_rows=len(mf.y), n_event=int(T[:, j].sum()), **res))
        for ga, gb in settings.full_groups_s:
            cols_in = [j for j, (a, b) in enumerate(_JOB["wins"]) if a >= ga - 1e-9 and b <= gb + 1e-9]
            keep_cols = [j for j in range(T.shape[1]) if j not in cols_in]
            res = mf.added(T[:, cols_in], sub, base_cols=T[:, keep_cols])
            out.append(dict(rowset=rowset, subject=subj, spout=spout, test="leave group out",
                            window=f"group {ga:g}-{_fmt(gb)}", n_rows=len(mf.y),
                            n_event=int((T[:, cols_in].sum(1) > 0).sum()), **res))
    return out


def section_full(events: pd.DataFrame, licks: pd.DataFrame, settings: PredictSettings = PredictSettings(),
                 design: Optional[dict] = None) -> Dict[str, pd.DataFrame]:
    """All other-spout choice-aligned windows together (a partition of every interval: the ladder up to
    ``full_last_edge_s``, then that edge to the cue) over B2, and leave-one-window-out (the full model minus the model
    without one window: what that window carries that the others do not). Failure and success rows."""
    D = _design(events, licks, settings, design)
    d = D["definition"]
    e = [x for x in settings.choice_edges_s if x <= settings.full_last_edge_s]
    wins = [(a, b) for a, b in zip(e[:-1], e[1:])] + [(e[-1], np.inf)]
    names = [f"{a:g}-{_fmt(b)}" for a, b in wins]
    r = D["rows"]
    X = {}
    for spout in ("other", "chosen"):
        X[spout] = np.column_stack([
            rev.first_other_lick(events, licks, _window_def(d, a, b), spout=spout)["has_event"]
            .astype(float).loc[r.index].to_numpy() for a, b in wins])
    tasks = []
    for rowset in ROWSETS:
        el = eligible_mice(D, settings, rowset)
        tasks += [(rowset, subj) for subj in el.loc[el["eligible"], "subject"]]
    _JOB.update(D=D, settings=settings, X=X, names=names, wins=wins)
    out = [row for part in _map_mice(_full_mouse, tasks) for row in part]
    pm = pd.DataFrame(out)
    return dict(full_scores=pm, full_summary=summarise(pm, ["rowset", "spout", "test", "window"]))


CONDITIONAL_TESTS = (
    # (label, term columns, columns already in the model besides B2)
    ("early | late + last lick other", ["early"], ["late", "last"]),
    ("late + last lick other | early", ["late", "last"], ["early"]),
    ("late | early + last lick other", ["late"], ["early", "last"]),
    ("last lick other | early + late", ["last"], ["early", "late"]),
    ("early | late", ["early"], ["late"]),
    ("late | early", ["late"], ["early"]),
)
_COND_COLS = {"early": "other|class|early", "late": "other|class|late", "last": "other|last_lick|last lick other"}


def _conditional_mouse(task) -> list:
    rowset, subj = task
    D, settings, variant = (_JOB[k] for k in ("D", "settings", "variant"))
    mf = _MouseFits(D, settings, rowset, subj)
    idx = mf.rows.index
    X = {k: D["ind"].loc[idx, c].to_numpy(float) for k, c in _COND_COLS.items()}
    sub = np.isfinite(np.column_stack(list(X.values()))).all(1)
    out = []
    for label, terms, given in CONDITIONAL_TESTS:
        T = np.column_stack([X[k] for k in terms])
        G = np.column_stack([X[k] for k in given])
        n_ev = int((T[sub].sum(1) > 0).sum())
        row = dict(rowset=rowset, subject=subj, variant=variant, test=label, n_rows=int(sub.sum()), n_event=n_ev)
        if n_ev >= settings.min_event_trials:
            row.update(mf.added(T, sub, base_cols=G))
        out.append(row)
    return out


def _conditional_scores(D, settings, variant="default") -> pd.DataFrame:
    tasks = []
    for rowset in ROWSETS:
        el = eligible_mice(D, settings, rowset)
        tasks += [(rowset, subj) for subj in el.loc[el["eligible"], "subject"]]
    _JOB.update(D=D, settings=settings, variant=variant)
    return pd.DataFrame([row for part in _map_mice(_conditional_mouse, tasks) for row in part])


def section_conditional(events: pd.DataFrame, licks: pd.DataFrame, settings: PredictSettings = PredictSettings(),
                        design: Optional[dict] = None) -> Dict[str, pd.DataFrame]:
    """Does the early (< ``early_late_s``) other-spout lick add anything once "any late other-spout lick" and "the last
    lick before the cue was on the other spout" are in the model (over B2), and the reverse; failure and success rows.
    The coefficient of a two-column term is that of its last column."""
    D = _design(events, licks, settings, design)
    pm = _conditional_scores(D, settings)
    return dict(conditional_scores=pm, conditional_summary=summarise(pm, ["rowset", "test"]))


def strength_tables(window_scores: pd.DataFrame, variant_scores: Optional[pd.DataFrame] = None
                    ) -> Dict[str, pd.DataFrame]:
    """Failures and successes side by side per window (other-spout lick), with the added bits per trial and the
    per-lick strength (log-odds coefficient of the indicator; held-out bits per trial with the lick); and paired
    Wilcoxon tests across mice of the per-lick strength: early-after-failure vs late-after-failure and vs
    early-after-success (late vs late too), for the default definition and each variant."""
    ws = window_scores[(window_scores["spout"] == "other")
                       & window_scores["family"].isin(["choice", "cue", "class", "last_lick", "period"])]
    side = summarise(ws, ["family", "window", "rowset"], cols=("d_bits", "coef", "d_bits_event"))
    vals = [c for c in side.columns if c.endswith(("_mean", "_pos", "_p", "_n_mice"))] + ["n_event"]
    side = side.pivot_table(index=["family", "window"], columns="rowset", values=vals, sort=False)
    side.columns = [f"{rs}_{c}" for c, rs in side.columns]
    side = side.reset_index()
    parts = [ws.assign(variant="default")]
    if variant_scores is not None:
        parts.append(variant_scores[(variant_scores["spout"] == "other") & (variant_scores["base"] == "B2")])
    allv = pd.concat(parts, ignore_index=True)
    allv = allv[allv["family"] == "class"]
    pairs = [("early failure vs late failure", ("failure", "early"), ("failure", "late")),
             ("early failure vs early success", ("failure", "early"), ("success", "early")),
             ("late failure vs late success", ("failure", "late"), ("success", "late")),
             ("early_1.5 failure vs late_1.5 failure", ("failure", "early_1.5"), ("failure", "late_1.5")),
             ("early_1.5 failure vs early_1.5 success", ("failure", "early_1.5"), ("success", "early_1.5"))]
    rows = []
    for variant, g in allv.groupby("variant", sort=False):
        for label, (ra, wa), (rb, wb) in pairs:
            a = g[(g["rowset"] == ra) & (g["window"] == wa)].set_index("subject")
            b = g[(g["rowset"] == rb) & (g["window"] == wb)].set_index("subject")
            if a.empty or b.empty:
                continue
            for measure in ("coef", "d_bits_event", "d_bits"):
                d = (a[measure] - b[measure]).dropna()
                mean, p, n = sst.wilcoxon_animals(d.to_numpy())
                rows.append(dict(variant=variant, comparison=label, measure=measure, n_mice=n,
                                 mean_a=float(a.loc[d.index, measure].mean()),
                                 mean_b=float(b.loc[d.index, measure].mean()), mean_diff=mean,
                                 median_diff=float(d.median()) if n else np.nan,
                                 mice_a_greater=int((d > 0).sum()), p_wilcoxon=p))
    return dict(side_by_side=side, strength_tests=pd.DataFrame(rows))


def section_sliding(events: pd.DataFrame, licks: pd.DataFrame, settings: PredictSettings = PredictSettings(),
                    design: Optional[dict] = None) -> Dict[str, pd.DataFrame]:
    """Sliding 0.5 s windows from the choice lick and counted back from the next cue, each over B2 on the rows where
    the window is available; with the fraction of model rows that keep it."""
    D = _design(events, licks, settings, design)
    cols = [c for c in D["ind"].columns if c.split("|")[1].startswith("slide")]
    pm = _term_scores(D, settings, cols)
    pm = pm[~((pm["rowset"] == "success") & (pm["spout"] == "chosen"))]
    pm["frac_available"] = pm["n_rows"] / pm["n_model_rows"]
    pm["frac_event"] = pm["n_event"] / pm["n_rows"]
    summ = summarise(pm, ["rowset", "spout", "family", "window"])
    extra = pm.groupby(["rowset", "spout", "family", "window"], sort=False)[["frac_available", "frac_event"]] \
        .mean().reset_index()
    summ = summ.merge(extra, on=["rowset", "spout", "family", "window"])
    summ["start_s"] = summ["window"].str.split("-").str[0].astype(float)
    return dict(sliding_scores=pm, sliding_summary=summ)


def section_variants(events: pd.DataFrame, licks: pd.DataFrame, settings: PredictSettings = PredictSettings(),
                     design: Optional[dict] = None, log_path: Optional[str] = None) -> Dict[str, pd.DataFrame]:
    """Early / late / any (other and chosen spout) under each variant definition, with the very next trial answered,
    and over B1 instead of B2."""
    D = _design(events, licks, settings, design)
    cols = [f"{s}|class|{w}" for s in ("other", "chosen") for w in ("early", "late", "any", "early_1.5", "late_1.5")]
    keep = set(cols) | set(_COND_COLS.values())
    parts = [_term_scores(D, settings, cols, base="B1", variant="default, over B1")]
    conds = []
    for label, vd in settings.variants:
        Dv = build_design(events, licks, settings, definition=vd, sliding=False, log_path=log_path)
        Dv["ind"] = Dv["ind"][[c for c in Dv["ind"].columns if c in keep]]
        parts.append(_term_scores(Dv, settings, cols, variant=label))
        conds.append(_conditional_scores(Dv, settings, variant=label))
    s_vn = dataclasses.replace(settings, next_trial="very_next")
    Dn = build_design(events, licks, s_vn, sliding=False, log_path=log_path)
    parts.append(_term_scores(Dn, s_vn, cols, variant="very next trial answered"))
    pm = pd.concat(parts, ignore_index=True)
    cm = pd.concat(conds, ignore_index=True)
    return dict(variant_scores=pm, variant_summary=summarise(pm, ["variant", "rowset", "spout", "window"]),
                variant_conditional=cm, variant_conditional_summary=summarise(cm, ["variant", "rowset", "test"]))


# --------------------------------------------------------------------------------------
# plots
# --------------------------------------------------------------------------------------
def _ax(ax):
    import matplotlib.pyplot as plt
    if ax is None:
        _, ax = plt.subplots(figsize=(6, 4))
    return ax


def _xpos(windows):
    return {w: i for i, w in enumerate(dict.fromkeys(windows))}


def plot_raw(tables, family="choice", rowset="failure", ax=None):
    """P(switch next) with vs without an other-spout lick per window, per mouse (thin) and mean over mice."""
    ax = _ax(ax)
    raw = tables["raw_windows"]
    d = raw[(raw["family"] == family) & (raw["rowset"] == rowset) & (raw["spout"] == "other")]
    pos = _xpos(d["window"])
    for lab, col, c in (("lick", "p_switch_event", COLOR["other"]), ("no lick", "p_switch_noevent", COLOR["none"])):
        for _, g in d.groupby("subject"):
            ax.plot([pos[w] for w in g["window"]], g[col], color=c, lw=0.5, alpha=0.35)
        m = d.groupby("window", sort=False)[col].agg(["mean", "sem"]).reindex(pos)
        ax.errorbar(np.arange(len(pos)), m["mean"], m["sem"], color=c, lw=2, marker="o", ms=4,
                    label=f"{lab} in window")
    ax.set_xticks(range(len(pos)), list(pos), rotation=45, ha="right", fontsize=7)
    xl = "window from choice lick (s)" if family == "choice" else \
        "window before next go cue (s)" if family == "cue" else "window"
    ax.set_xlabel(xl)
    ax.set_ylabel("P(switch on next trial)")
    ax.set_title(f"{rowset}, other-spout lick ({d['subject'].nunique()} mice)", fontsize=9)
    ax.legend(fontsize=7, frameon=False)
    return ax


def plot_added(tables, families=("choice",), rowset="failure", ax=None, table="window_scores"):
    """Added held-out bits per trial over B2 per window, other vs chosen spout, mice as dots, mean +- SEM."""
    ax = _ax(ax)
    pm = tables[table]
    d = pm[pm["family"].isin(families) & (pm["rowset"] == rowset)]
    pos = _xpos(d["family"] + ":" + d["window"])
    rng = np.random.default_rng(0)
    for k, spout in enumerate(("other", "chosen")):
        g = d[d["spout"] == spout]
        x = np.array([pos[f + ":" + w] for f, w in zip(g["family"], g["window"])]) + (k - 0.5) * 0.3
        ax.scatter(x + rng.uniform(-0.05, 0.05, len(x)), g["d_bits"] * 1000, s=6, color=COLOR[spout], alpha=0.4,
                   lw=0)
        m = g.groupby(g["family"] + ":" + g["window"], sort=False)["d_bits"].agg(["mean", "sem"]).reindex(pos) * 1000
        ax.errorbar(np.arange(len(pos)) + (k - 0.5) * 0.3, m["mean"], m["sem"], color=COLOR[spout], marker="o",
                    ms=4, lw=0, elinewidth=1.5, label=f"{spout}-spout lick")
    ax.axhline(0, color="k", lw=0.6)
    ax.set_xticks(range(len(pos)), [p.split(":", 1)[1] for p in pos], rotation=45, ha="right", fontsize=7)
    ax.set_ylabel("added held-out log-lik. (mbit / trial)")
    ax.set_title(f"{rowset} rows: {'/'.join(families)} ({d['subject'].nunique()} mice)", fontsize=9)
    ax.legend(fontsize=7, frameon=False)
    return ax


def plot_sliding(tables, family="slide_choice", ax=None):
    """Added held-out bits of a 0.5 s window over B2, sliding; lower inset: fraction of trials keeping the window."""
    ax = _ax(ax)
    s = tables["sliding_summary"]
    d = s[s["family"] == family]
    for (rowset, spout), g in d.groupby(["rowset", "spout"]):
        g = g.sort_values("start_s")
        x = g["start_s"] + 0.25
        c = COLOR[spout] if rowset == "failure" else COLOR["success"]
        ls = "-" if rowset == "failure" else "--"
        sem = g["d_bits_sd"] / np.sqrt(g["d_bits_n_mice"])
        ax.plot(x, g["d_bits_mean"] * 1000, color=c, ls=ls, lw=1.6,
                label=f"{spout} lick, {rowset} rows (n mice {int(g.loc[g['d_bits_n_mice'] > 0, 'd_bits_n_mice'].min())}"
                      f"-{int(g['d_bits_n_mice'].max())})")
        ax.fill_between(x, (g["d_bits_mean"] - sem) * 1000, (g["d_bits_mean"] + sem) * 1000, color=c, alpha=0.2, lw=0)
    ax.axhline(0, color="k", lw=0.6)
    ax.set_ylabel("added held-out log-lik. (mbit / trial)")
    if family == "slide_cue":
        ax.invert_xaxis()
        ax.set_xlabel("time before next go cue (s, window centre)")
    else:
        ax.set_xlabel("time from choice lick (s, window centre)")
    ax2 = ax.twinx()
    g = d[(d["rowset"] == "failure") & (d["spout"] == "other")].sort_values("start_s")
    ax2.plot(g["start_s"] + 0.25, g["frac_available"], color="0.5", lw=1, ls=":")
    ax2.plot(g["start_s"] + 0.25, g["frac_event"] * 5, color=COLOR["other"], lw=1, ls=":")
    ax2.set_ylim(0, 1.05)
    ax2.set_ylabel("dotted: frac. trials with window (grey);\n5 x frac. with other lick (green)", fontsize=7)
    ax.legend(fontsize=6, frameon=False, loc="upper right")
    return ax


def plot_side_by_side(tables, family="choice", measure="coef", ax=None, ylabel=None):
    """Other-spout lick terms per window, failure vs success rows side by side: one measure per mouse (dots) and the
    mean +- SEM over mice."""
    ax = _ax(ax)
    pm = tables["window_scores"]
    d = pm[(pm["family"] == family) & (pm["spout"] == "other")]
    pos = _xpos(d["window"])
    rng = np.random.default_rng(1)
    scale = 1000 if measure.startswith("d_bits") else 1
    for k, rowset in enumerate(ROWSETS):
        g = d[d["rowset"] == rowset]
        x = np.array([pos[w] for w in g["window"]]) + (k - 0.5) * 0.3
        ax.scatter(x + rng.uniform(-0.05, 0.05, len(x)), g[measure] * scale, s=7, color=COLOR[rowset], alpha=0.45,
                   lw=0)
        m = g.groupby("window", sort=False)[measure].agg(["mean", "sem", "count"]).reindex(pos)
        cnt = m["count"][m["count"] > 0]
        ax.errorbar(np.arange(len(pos)) + (k - 0.5) * 0.3, m["mean"] * scale, m["sem"] * scale, color=COLOR[rowset],
                    marker="o", ms=5, lw=0, elinewidth=1.5,
                    label=f"after {rowset} (n mice {int(cnt.min())}-{int(cnt.max())})")
    ax.axhline(0, color="k", lw=0.6)
    ax.set_xticks(range(len(pos)), list(pos), rotation=45, ha="right", fontsize=8)
    ax.set_xlabel({"choice": "window from choice lick (s)", "cue": "window before next go cue (s)",
                   "class": "class (early < 1 s from choice lick)"}[family])
    ax.set_ylabel(ylabel or measure, fontsize=8)
    ax.legend(fontsize=7, frameon=False)
    return ax


def plot_full(tables, rowset="failure", ax=None):
    """Full model (all windows) and leave-one-window-out added bits, other vs chosen spout, mice as dots."""
    ax = _ax(ax)
    pm = tables["full_scores"]
    d = pm[pm["rowset"] == rowset].copy()
    d["family"] = d["test"]
    return plot_added({"_t": d}, ("all windows", "leave group out", "leave one out"), rowset, ax=ax, table="_t")


def plot_baselines(tables, ax=None):
    """Held-out bits per trial of B1 and B2 over B0, per mouse, failure and success rows (B2 rows)."""
    ax = _ax(ax)
    s = tables["baseline_scores"]
    s = s[(s["rows"] == "B2 rows") & (s["model"] != "B0")]
    rng = np.random.default_rng(0)
    for i, (rowset, model) in enumerate([(a, b) for a in ROWSETS for b in ("B1", "B2")]):
        v = s[(s["rowset"] == rowset) & (s["model"] == model)]["d_bits"] * 1000
        ax.scatter(i + rng.uniform(-0.1, 0.1, len(v)), v, s=10, color=COLOR[model], alpha=0.6, lw=0)
        ax.errorbar(i + 0.25, v.mean(), v.sem(), color=COLOR[model], marker="o")
    ax.set_xticks(range(4), ["failure B1", "failure B2", "success B1", "success B2"], fontsize=8)
    ax.axhline(0, color="k", lw=0.6)
    ax.set_ylabel("held-out log-lik. over B0 (mbit / trial)")
    ax.set_title(f"baselines ({s['subject'].nunique()} mice)", fontsize=9)
    return ax


def plot_calibration(tables, rowset="failure", ax=None):
    """Observed switch rate against the B2 prediction (quantile bins), trials with vs without an other-spout lick."""
    ax = _ax(ax)
    c = tables["calibration"]
    c = c[c["rowset"] == rowset]
    for lick, col, lab in ((True, COLOR["other"], "other-spout lick"), (False, COLOR["none"], "no other-spout lick")):
        g = c[c["lick"] == lick]
        ax.plot(g["predicted"], g["observed"], marker="o", color=col, label=f"{lab} (n {g['n'].sum()})")
    mx = max(c["predicted"].max(), c["observed"].max()) * 1.05
    ax.plot([0, mx], [0, mx], color="k", lw=0.6, ls="--")
    ax.set_xlabel("B2 held-out predicted P(switch)")
    ax.set_ylabel("observed P(switch)")
    ax.set_title(f"calibration of B2, {rowset} rows (pooled, quantile bins)", fontsize=9)
    ax.legend(fontsize=7, frameon=False)
    return ax


# --------------------------------------------------------------------------------------
# main
# --------------------------------------------------------------------------------------
def _jsonable(x):
    if isinstance(x, float) and not np.isfinite(x):
        return str(x)
    if isinstance(x, dict):
        return {k: _jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_jsonable(v) for v in x]
    return x


def main(out_dir: str = OUT_DIR, settings: PredictSettings = PredictSettings(), sections=None, n_jobs: int = 1) -> dict:
    """Run the sections, write tables (parquet + CSV) to ``out_dir``, figures to ``out_dir/fig`` and settings.json.
    ``n_jobs``: worker processes over mice (fork; one BLAS thread each)."""
    global N_JOBS
    N_JOBS = n_jobs
    import matplotlib.pyplot as plt
    os.makedirs(os.path.join(out_dir, "fig"), exist_ok=True)
    log_path = os.path.join(out_dir, "log.txt")
    with open(os.path.join(out_dir, "settings.json"), "w") as fh:
        json.dump(_jsonable(dataclasses.asdict(settings)), fh, indent=1)
    tabs = rev.load_tables(which=("trials", "licks"))
    events, licks = tabs["trials"], tabs["licks"]
    design = build_design(events, licks, settings, log_path=log_path)
    sections = sections or ["raw", "baselines", "windows", "full", "conditional", "sliding", "variants"]
    tables = {}
    for name in sections:
        t0 = time.time()
        fn = globals()[f"section_{name}"]
        kw = dict(log_path=log_path) if name == "variants" else {}
        res = fn(events, licks, settings, design=design, **kw)
        for k, v in res.items():
            v.to_parquet(os.path.join(out_dir, f"{k}.parquet"))
            v.to_csv(os.path.join(out_dir, f"{k}.csv"), index=False)
        tables.update(res)
        _log(f"section {name}: {time.time() - t0:.0f} s", log_path)
    if "window_scores" in tables:
        res = strength_tables(tables["window_scores"], tables.get("variant_scores"))
        for k, v in res.items():
            v.to_parquet(os.path.join(out_dir, f"{k}.parquet"))
            v.to_csv(os.path.join(out_dir, f"{k}.csv"), index=False)
        tables.update(res)
    fig_dir = os.path.join(out_dir, "fig")
    if "window_scores" in tables:
        fig, axs = plt.subplots(3, 3, figsize=(16, 12), gridspec_kw=dict(width_ratios=[1.6, 1.1, 1]))
        measures = (("d_bits", "added held-out log-lik.\n(mbit / trial, all trials)"),
                    ("coef", "per-lick strength:\nlog-odds coefficient of the lick"),
                    ("d_bits_event", "per-lick strength: held-out gain\n(mbit per trial WITH the lick)"))
        for j, (measure, lab) in enumerate(measures):
            for i, fam in enumerate(("choice", "cue", "class")):
                plot_side_by_side(tables, fam, measure, ax=axs[j, i], ylabel=lab)
        fig.suptitle("Other-spout lick and a switch on the next trial, beyond B2 (history + model) on held-out sessions: "
                     "after failures vs after successes (dots = mice; mean +- SEM)", fontsize=11)
        fig.tight_layout()
        fig.savefig(os.path.join(fig_dir, "6_failure_vs_success_strength.png"), dpi=130)
        plt.close(fig)
    if "raw_windows" in tables:
        fig, axs = plt.subplots(2, 3, figsize=(14, 8))
        for i, rowset in enumerate(ROWSETS):
            for j, fam in enumerate(("choice", "cue", "period")):
                plot_raw(tables, fam, rowset, ax=axs[i, j])
        fig.suptitle("Raw: P(switch on next trial) with vs without an other-spout lick in a window "
                     "(trials where the whole window lies before the next cue)", fontsize=10)
        fig.tight_layout(); fig.savefig(os.path.join(fig_dir, "1_raw_switch_by_window.png"), dpi=130); plt.close(fig)
    if "window_scores" in tables:
        fig, axs = plt.subplots(2, 2, figsize=(14, 8), gridspec_kw=dict(width_ratios=[1.2, 1]))
        for i, rowset in enumerate(ROWSETS):
            plot_added(tables, ("choice",), rowset, ax=axs[i, 0])
            plot_added(tables, ("cue", "period", "last_lick", "class"), rowset, ax=axs[i, 1])
        fig.suptitle("Added held-out prediction of switching over B2 (history + model), per window; "
                     "dots = mice", fontsize=10)
        fig.tight_layout(); fig.savefig(os.path.join(fig_dir, "2_added_by_window.png"), dpi=130); plt.close(fig)
    if "sliding_summary" in tables:
        fig, axs = plt.subplots(1, 2, figsize=(13, 4.5))
        plot_sliding(tables, "slide_choice", ax=axs[0])
        plot_sliding(tables, "slide_cue", ax=axs[1])
        fig.suptitle("Time-resolved added prediction (0.5 s windows) over B2; mean +- SEM over mice", fontsize=10)
        fig.tight_layout(); fig.savefig(os.path.join(fig_dir, "3_sliding.png"), dpi=130); plt.close(fig)
    if "baseline_scores" in tables:
        fig, axs = plt.subplots(1, 3, figsize=(15, 4.5))
        plot_baselines(tables, ax=axs[0])
        plot_calibration(tables, "failure", ax=axs[1])
        plot_calibration(tables, "success", ax=axs[2])
        fig.tight_layout(); fig.savefig(os.path.join(fig_dir, "4_baselines_calibration.png"), dpi=130); plt.close(fig)
    if "full_scores" in tables:
        fig, axs = plt.subplots(1, 2, figsize=(13, 4.5))
        for ax, rowset in zip(axs, ROWSETS):
            plot_full(tables, rowset, ax=ax)
        fig.suptitle("All choice-aligned windows together over B2, and what each window adds to all the others",
                     fontsize=10)
        fig.tight_layout(); fig.savefig(os.path.join(fig_dir, "5_full_leave_one_out.png"), dpi=130); plt.close(fig)
    return tables


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default=OUT_DIR)
    ap.add_argument("--sections", nargs="*", default=None)
    ap.add_argument("--n-jobs", type=int, default=1)
    a = ap.parse_args()
    main(a.out_dir, sections=a.sections, n_jobs=a.n_jobs)
