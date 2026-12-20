"""Regret licks, supporting module of ``analysis/regret_licks.py``: trial-level tests of the DA / NE dip around regret
licks (Phase 2, workstream D2).

A *regret lick* is the first lick on the spout NOT chosen after an unrewarded choice, before the next go cue
(``shared.regret_events``). Early = first other-spout lick < 1.0 s after the choice lick; late = 1.0 s or later.
Matt's prediction (fixed in section 0 of ``docs/dane_results/regret_licks_report.md``): DA (``latNAcc``) or NE (``PL``)
shows a very large negative reward prediction error around regret licks. Builder D1 fits the joint event model
(``regret_licks_supp.py``); this file holds the trial-level tests of brief ``P2D_controls.md``:

``section5``  Late other-spout licks: is the post-lick DA trough about the other spout, or about any lick that starts a
              bout between trials? Bout starts (no lick on either spout in the preceding 1 s) of four types: other /
              chosen spout after failures (>= 1 s after the choice lick) and after successes (>= 3 s), each against
              pseudo-events at the same latency in trials of the same session and outcome without a lick around that
              time, matched on prediction-error tercile, previous outcome and session third. Full lick-aligned time
              course, trough depth and time per mouse, ME and lick rate alongside, ME-adjusted trough.
``section2``  Is the dip larger than the model's prediction error predicts? Failure trials, response in a window that
              ends before any other-spout lick, regressed (session intercepts, per site) on indicators "an early / a
              late regret lick follows", the pre-cue level, the model's RPE, the other spout's value, time in session,
              and (video sessions) chosen-spout licks and ME in the window.
``section3``  Does the dip predict a regret lick? Discrete-time hazard per site (0.25 s bins): early (bins 0.40-1.0 s,
              signal in the 0.25 s before each bin, from 0.15 s on) and late (1.0 s to the next cue, signal in the 0.5 s
              before each bin); covariates chosen-spout licks and ME in the same window, RPE, value difference, time in
              session; on failures and on successes (control); cause-specific for two-or-more vs single-contact events.
              And the simple version: the early dip (0.2-0.7 s) predicting an other-spout lick later than 0.7 s.
``section6``  Is the DA dip at a floor? Dip by RPE tercile, single-trial minima against the session's lowest values,
              dip against the starting level, and the level at early / late lick times against the floor.
``sectionA``  Early regret licks: is anything locked to the lick or to the outcome? Choice-lick-aligned traces of
              failures with the first other-spout lick in latency bins (0.2-0.4 ... 0.8-1.0 s, plus 0-0.2 and 1.0-1.5 s)
              against matched failures without one; minimum / maximum of each bin's difference within 0-2.5 s, the slope
              of their time against the bin's lick latency (1 = locked to the lick, 0 = to the outcome), and which
              alignment (choice or lick) makes the bins' difference traces agree (mean squared deviation between bins).
``sectionB``  Early other-spout licks after a SUCCESS against matched rewarded trials without one: reward response,
              chosen-spout licking (did the mouse drink?), where the other-spout lick sits in the train, ME; also
              matched on the number of chosen-spout licks before the lick.
``sectionD``  NE and movement: raw and ME-adjusted values for late other-spout bout starts and regret trials.
``section4``  A second omission? The lick-aligned R+ minus matched R- difference (after window 0 to +1 s) split by the
              other spout's model value (``Q_unchosen``) and, because that value is near 0 on most trials under the
              forgetting model, by how recently the other spout last paid; and by the number of other-spout licks.
``hazard_bout`` Control for report section 4.6 (run on its own: ``--hazard-bout`` / :func:`main_hazard_bout`, reads the
              stored extraction, writes ``controls/hazard_bout``): competing-risks bout-start hazard in the late
              period. Section 3's late bins with no raw lick in the 1 s before the bin (from 1 s after the choice lick
              on failures, 3 s on successes); cause-specific fits of an other-spout and a chosen-spout bout start,
              same predictors without the chosen-lick covariate; their per-mouse difference by outcome; section 3's
              stored hazard rerun (reproduction) and its event refitted on the bout-start bins (bridge).
Section 8 (variants) runs throughout: ``default`` (first other-spout lick), ``min2`` (``RegretDefinition(
min_other_licks=2)``) and ``single`` (default event that is a single contact) side by side; in the hazard the
two-or-more / single split is cause-specific (``multi`` / ``single``).

Data rules: 20 Hz z-scores exactly as recorded (no smoothing, filtering or interpolation); missing samples stay NaN and
a window value needs ``min_coverage`` of its samples; every trace is cut at the trial's next go cue; every "before"
measure uses only samples strictly before the event or bin it predicts. Mice are the unit: session -> site -> mouse,
Wilcoxon signed-rank across mice, mice negative / n, t-interval.

Usage (from ``code/dane`` with the job's environment variables)::

    from analysis import regret_licks_supp_trials as tt
    out = tt.main()                      # writes tables, fig/*.png and settings.json to controls/trialtests/
"""
from __future__ import annotations

import dataclasses
import json
import os
import pickle
import time
import warnings
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from scipy import stats
from scipy.special import expit

from shared import config as cfg
from shared import regret_events as rev
from shared import stats as sst
from shared import style as sty

OUT_DIR = os.path.join(rev._paths.SCRATCH, "controls", "trialtests")
VERSION = "trialtests 2026-12-20 v2: sections A, B, D; pre-lick and min2 bout starts"
SIGNAL_NAME = {"latNAcc": "DA latNAcc", "PL": "NE PL"}
KINDS = ("default", "min2", "single")


@dataclass(frozen=True)
class TrialTestSettings:
    """Every analytic choice of workstream D2.

    Attributes
    ----------
    trial_rule, sensitivity_rule : TrialSetRule
        Default failure / success sets; the sensitivity set puts auto-water trials and the trial after one back
        (sections 2 and 3 only).
    regret, min2 : RegretDefinition
        The event lick (first kept other-spout lick, default identity rule) and the two-or-more variant.
    early_max_s : float
        Early regret lick: latency < this; late: >= this.
    signals : tuple
        DA ``latNAcc``, NE ``PL``.
    min_sessions : int
        Sessions a site (mouse, channel) needs (signal-only rule, every session record with the channel).
    min_coverage : float
        Share of a window's samples that must be present.
    precue_s, preoutcome_s : tuple
        Pre-cue level (s from the go cue) and pre-outcome level (s from the choice lick).
    s2_windows : tuple
        Section 2 response windows, s from the choice lick, [a, b). Trials with any other-spout lick before b are left
        out; "early follows" = first other-spout lick in [b, early_max_s), "late follows" = >= max(b, early_max_s).
    s2_min_events, s2_min_trials : int
        A site's indicator needs this many trials with it (else its coefficient is missing); a site fit needs this
        many trials.
    haz_bin_s, haz_early_starts, haz_early_window_s, haz_late_start_s, haz_late_window_s, haz_late_edges : ...
        Hazard bins (0.25 s), the early scheme's bin starts (the last bin ends at ``early_max_s``) and predictor
        window (the 0.25 s before the bin: 0.15-0.40 s for the first), the late scheme from 1.0 s with a 0.5 s window,
        and the late baseline's piecewise-constant segments (s from the choice lick).
    haz_min_events : int
        A site enters a hazard fit with at least this many events; a mouse with no such site is left out.
    haz_ridge : float
        Ridge on every logistic coefficient (numerical only).
    simple_window, simple_exposure_s : tuple, float
        Simple version: the dip in this window predicting a first other-spout lick in [window end, exposure).
    after_margin_s, rpe_bins, time_bins, q_bins : ...
        Section 4 matching (report section 0): R+ needs the next cue later than L + margin; R- = failures of the same
        session with no other-spout lick and no cue before L + margin, same RPE tercile (within session x outcome),
        previous outcome and session third; ``full_q`` / ``full_h`` add the tercile of the other spout's value /
        of its reward recency.
    windows : tuple
        Lick-aligned before / after windows (report section 0).
    follow_window_s : float
        Other-spout licks counted in [L, L + this) after the event (the event lick included).
    bout_quiet_s, bout_min_lat_fail_s, bout_min_lat_succ_s, bout_min_to_cue_s, pseudo_quiet_s : ...
        Section 5 bout starts: no raw lick on either spout in the preceding ``bout_quiet_s``; latency from the choice
        lick >= 1 s (failures) / >= 3 s (successes, after the drinking); next cue >= 1.5 s later. Pseudo-events at the
        same latency in trials of the same session and outcome with no raw lick in [L - 1, L + 1) and the next cue
        >= L + 1.5 s.
    bout_lags_s, trough_search_s, trough_window_s, peak_window_s : tuple
        Section 5 view (s from the lick), the per-mouse trough search range, the fixed trough window (around Phase 1's
        0.55 s trough) and the pre-lick peak window.
    max_candidates : int
        At most this many pseudo-event trials per event (nearest in trial number).
    dip_window_s, min_window_s : tuple
        Section 6 dip mean and single-trial minimum windows (s from the choice lick).
    floor_pcts : tuple
        Session percentiles of the whole trace used as "the session's lowest values".
    outcome_lags_s : tuple
        Outcome-aligned trace for the floor figure.
    a_lat_edges, a_main_bins, a_choice_lags_s, a_lick_lags_s : tuple
        Section A latency bins (s from the choice lick; bins 1-4 = 0.2-1.0 s are the main ones, 0 and 5 extra rows) and
        the choice- and lick-aligned views.
    a_extreme_window_s, a_msd_choice_window_s, a_msd_lick_window_s : tuple
        Section A: where the difference's minimum / maximum is sought (from the choice lick), and the windows over
        which the bins' difference traces are compared under each alignment (equal length, 2.5 s).
    a_min_trials : int
        A mouse x bin enters the extremes and the slope with at least this many regret trials; a mouse enters the
        slope with at least three main bins and the alignment comparison with at least two.
    b_bout_gap_s, b_train_s : float
        Section B: the first chosen-spout bout ends at a gap longer than this; an other-spout lick is "inside a
        train" with a chosen-spout lick within ``b_train_s`` before AND after it.
    pre_rise_window_s : tuple
        Section 5 (C): the pre-lick window of the rise.
    n_jobs : int
        Worker processes (2: the machine is shared).
    ci : float
    fs : float
    """
    trial_rule: rev.TrialSetRule = field(default_factory=rev.TrialSetRule)
    sensitivity_rule: rev.TrialSetRule = field(
        default_factory=lambda: rev.TrialSetRule(auto_water="include", after_auto_water="include"))
    regret: rev.RegretDefinition = field(default_factory=lambda: rev.RegretDefinition(name="any"))
    min2: rev.RegretDefinition = field(default_factory=lambda: rev.RegretDefinition(name="min2", min_other_licks=2))
    early_max_s: float = 1.0
    signals: tuple = ("latNAcc", "PL")
    min_sessions: int = cfg.MIN_SESSIONS
    min_coverage: float = cfg.MIN_WINDOW_COVERAGE
    precue_s: tuple = (-1.0, 0.0)
    preoutcome_s: tuple = (-0.2, 0.0)
    s2_windows: tuple = ((0.15, 0.5), (0.2, 0.7), (0.5, 1.0), (0.5, 1.5))
    s2_min_events: int = 10
    s2_min_trials: int = 50
    haz_bin_s: float = 0.25
    haz_early_starts: tuple = (0.40, 0.65, 0.90)
    haz_early_window_s: float = 0.25
    haz_late_start_s: float = 1.0
    haz_late_window_s: float = 0.5
    haz_late_edges: tuple = (1.0, 1.5, 2.0, 3.0, 4.0, 5.0, 7.0, np.inf)
    haz_min_events: int = 20
    haz_ridge: float = 1e-4
    simple_window: tuple = (0.2, 0.7)
    simple_exposure_s: float = 5.0
    after_margin_s: float = 1.0
    rpe_bins: int = 3
    time_bins: int = 3
    q_bins: int = 3
    windows: tuple = (("before", -0.5, 0.0), ("after", 0.0, 1.0))
    follow_window_s: float = 1.0
    bout_quiet_s: float = 1.0
    bout_min_lat_fail_s: float = 1.0
    bout_min_lat_succ_s: float = 3.0
    bout_min_to_cue_s: float = 1.5
    pseudo_quiet_s: tuple = (-1.0, 1.0)
    bout_lags_s: tuple = (-2.0, 3.0)
    trough_search_s: tuple = (0.2, 1.0)
    trough_window_s: tuple = (0.4, 0.7)
    peak_window_s: tuple = (-0.5, 0.0)
    max_candidates: int = 40
    dip_window_s: tuple = (0.5, 1.5)
    min_window_s: tuple = (0.2, 2.0)
    floor_pcts: tuple = (1.0, 5.0)
    outcome_lags_s: tuple = (-1.0, 6.0)
    a_lat_edges: tuple = (0.0, 0.2, 0.4, 0.6, 0.8, 1.0, 1.5)
    a_main_bins: tuple = (1, 2, 3, 4)
    a_choice_lags_s: tuple = (-1.0, 4.0)
    a_lick_lags_s: tuple = (-1.5, 2.5)
    a_extreme_window_s: tuple = (0.0, 2.5)
    a_msd_choice_window_s: tuple = (0.0, 2.5)
    a_msd_lick_window_s: tuple = (-0.5, 2.0)
    a_min_trials: int = 5
    b_bout_gap_s: float = 0.7
    b_train_s: float = 0.25
    pre_rise_window_s: tuple = (-0.3, 0.0)
    n_jobs: int = 2
    ci: float = 0.95
    fs: float = 20.0


#: section 5 event types: name -> (outcome, spout, min latency or None, first other-spout lick only, two or more
#: licks on the event's spout within min2.run_window_s)
BOUT_TYPES = {
    "fail_other": ("failure", "other", None, False, False),
    "fail_chosen": ("failure", "chosen", None, False, False),
    "succ_other": ("success", "other", None, False, False),
    "succ_chosen": ("success", "chosen", None, False, False),
    "fail_other_first": ("failure", "other", None, True, False),
    "fail_other_3s": ("failure", "other", 3.0, False, False),
    "fail_chosen_3s": ("failure", "chosen", 3.0, False, False),
    "fail_other_min2": ("failure", "other", None, False, True),
    "succ_other_min2": ("success", "other", None, False, True),
}
MAIN_BOUT_TYPES = ("fail_other", "fail_chosen", "succ_other", "succ_chosen")


# --------------------------------------------------------------------------------------
# small helpers
# --------------------------------------------------------------------------------------
def _lags(a: float, b: float, fs: float) -> np.ndarray:
    """Lags a, a + 1/fs, ..., b (inclusive), rounded."""
    return np.round(np.arange(int(round(a * fs)), int(round(b * fs)) + 1) / fs, 6)


def _wlags(a: float, b: float, fs: float) -> np.ndarray:
    """Lags of the window [a, b): a, ..., b - 1/fs."""
    return np.round(np.arange(int(round(a * fs)), int(round(b * fs))) / fs, 6)


def _wm(m: np.ndarray, lags: np.ndarray, a: float, b: float, cov: float) -> np.ndarray:
    """Row means of ``m`` over lags in [a, b); NaN unless ``cov`` of the window's samples are present."""
    sel = (lags >= a - 1e-9) & (lags < b - 1e-9)
    x = m[:, sel]
    n = np.isfinite(x).sum(1)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        mu = np.nanmean(x, axis=1)
    return np.where(n >= cov * sel.sum(), mu, np.nan)


def _nanmean0(m: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return np.nanmean(m, axis=0), np.isfinite(m).sum(0)


def _group_mean(m: np.ndarray, group: np.ndarray, n_groups: int) -> np.ndarray:
    """NaN-aware row means of ``m`` within group ids 0..n_groups-1."""
    fin = np.isfinite(m)
    sm = np.zeros((n_groups, m.shape[1]))
    ct = np.zeros((n_groups, m.shape[1]))
    np.add.at(sm, group, np.where(fin, m, 0.0))
    np.add.at(ct, group, fin)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(ct > 0, sm / ct, np.nan)


def _count(t: np.ndarray, a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Number of sorted ``t`` in [a, b)."""
    return (np.searchsorted(t, b, "left") - np.searchsorted(t, a, "left")).astype(float)


def _spout_count(tsp: Tuple[np.ndarray, np.ndarray], side: np.ndarray, a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Licks on spout ``side`` (per row) in [a, b)."""
    out = np.zeros(len(side))
    for sp in (0, 1):
        m = side == sp
        if m.any():
            out[m] = _count(tsp[sp], a[m], b[m])
    return out


def _is_signal(src: str) -> bool:
    return not (src == "ME" or src.startswith("lick_"))


def _sig(x) -> np.ndarray:
    """Boolean array: which sources are signals (safe on an empty column)."""
    return np.array([_is_signal(c) for c in x], bool)


def mouse_test(v: np.ndarray, ci: float = 0.95) -> dict:
    """Mean, t-interval, Wilcoxon signed-rank p against 0, mice negative / n over finite mouse values."""
    v = np.asarray(v, float)
    v = v[np.isfinite(v)]
    n = len(v)
    mean, p, _ = sst.wilcoxon_animals(v)
    h = stats.t.ppf(0.5 + ci / 2, n - 1) * v.std(ddof=1) / np.sqrt(n) if n >= 2 else np.nan
    return dict(n_mice=n, mean=mean, ci_lo=mean - h, ci_hi=mean + h, p=p, n_neg=int((v < 0).sum()))


def summarize(mouse: pd.DataFrame, by: Sequence[str], value: str = "value", ci: float = 0.95) -> pd.DataFrame:
    """Tests across mice per ``by`` group of a mouse-level table."""
    rows = []
    for key, g in mouse.groupby(list(by), sort=False, dropna=False):
        key = key if isinstance(key, tuple) else (key,)
        r = dict(zip(by, key), **mouse_test(g[value].to_numpy(), ci))
        for c in ("n_trials", "n_events", "n_sessions", "n_sites"):
            if c in g:
                r[c] = int(np.nansum(g[c]))
        rows.append(r)
    return pd.DataFrame(rows)


def trials_to_mouse(df: pd.DataFrame, value: str, by: Sequence[str]) -> pd.DataFrame:
    """Per-trial values (``subject, channel, ses_idx``) -> session -> site -> mouse means."""
    d = df[np.isfinite(df[value].to_numpy(float))]
    by = list(by)
    sess = d.groupby(by + ["subject", "channel", "ses_idx"])[value].agg(["mean", "count"]).reset_index()
    site = sess.groupby(by + ["subject", "channel"]).agg(v=("mean", "mean"), n_trials=("count", "sum"),
                                                         n_sessions=("ses_idx", "nunique")).reset_index()
    return site.groupby(by + ["subject"]).agg(value=("v", "mean"), n_trials=("n_trials", "sum"),
                                              n_sessions=("n_sessions", "sum"),
                                              n_sites=("channel", "nunique")).reset_index()


def sites_to_mouse(df: pd.DataFrame, value: str, by: Sequence[str]) -> pd.DataFrame:
    """Per-site values -> mouse means (sites averaged within mouse)."""
    d = df[np.isfinite(df[value].to_numpy(float))]
    agg = dict(value=(value, "mean"), n_sites=("channel", "nunique"))
    for c in ("n_trials", "n_events", "n_sessions"):
        if c in d:
            agg[c] = (c, "sum")
    return d.groupby(list(by) + ["subject"]).agg(**agg).reset_index()


# --------------------------------------------------------------------------------------
# fits
# --------------------------------------------------------------------------------------
def ols_fe(y: np.ndarray, X: np.ndarray, group: np.ndarray) -> np.ndarray:
    """OLS of ``y`` on ``X`` with one intercept per ``group`` (within-group demeaning); rows finite only."""
    ok = np.isfinite(y) & np.isfinite(X).all(1)
    y, X, g = y[ok], X[ok], group[ok]
    if len(y) <= X.shape[1] + 2:
        return np.full(X.shape[1], np.nan)
    df = pd.DataFrame(np.c_[y, X])
    dm = df - df.groupby(g).transform("mean")
    A = dm.to_numpy()
    yy, XX = A[:, 0], A[:, 1:]
    if np.linalg.matrix_rank(XX) < XX.shape[1]:
        return np.full(X.shape[1], np.nan)
    return np.linalg.lstsq(XX, yy, rcond=None)[0]


def logit_fit(X: np.ndarray, y: np.ndarray, ridge: float = 1e-4, max_iter: int = 100) -> Tuple[np.ndarray, bool]:
    """Logistic regression by Newton steps with step halving and a small ridge (no separate intercept: give one)."""
    n, k = X.shape
    b = np.zeros(k)

    def nll(bb):
        eta = X @ bb
        return float(np.sum(np.logaddexp(0, eta) - y * eta) + 0.5 * ridge * bb @ bb)
    f = nll(b)
    for _ in range(max_iter):
        p = expit(X @ b)
        g = X.T @ (y - p) - ridge * b
        H = X.T @ (X * (p * (1 - p))[:, None]) + ridge * np.eye(k)
        try:
            step = np.linalg.solve(H, g)
        except np.linalg.LinAlgError:
            return np.full(k, np.nan), False
        t = 1.0
        while t > 1e-6:
            fn = nll(b + t * step)
            if fn <= f + 1e-12:
                break
            t /= 2
        b = b + t * step
        conv = abs(f - fn) < 1e-8 * max(1.0, abs(f))
        f = fn
        if conv or np.max(np.abs(t * step)) < 1e-8:
            return b, True
    return b, False


def _std(x: np.ndarray) -> np.ndarray:
    sd = np.nanstd(x)
    return (x - np.nanmean(x)) / sd if sd > 0 else x * np.nan


# --------------------------------------------------------------------------------------
# inputs
# --------------------------------------------------------------------------------------
def select_sites(index: pd.DataFrame, s: TrialTestSettings) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Sites (mouse, channel) of the signals with at least ``min_sessions`` session records with the channel."""
    rows = [(r.ses_idx, str(r.subject), c) for r in index.itertuples() for c in r.channels.split(";") if c]
    tab = pd.DataFrame(rows, columns=["ses_idx", "subject", "channel"])
    tab["region"] = [cfg.region_of(c) for c in tab["channel"]]
    tab = tab[tab.region.isin(s.signals)]
    sites = tab.groupby(["subject", "channel", "region"])["ses_idx"].nunique().rename("n_sessions").reset_index()
    sites["kept"] = sites["n_sessions"] >= s.min_sessions
    cnt = []
    for reg in s.signals:
        a, sa, sk = tab[tab.region == reg], sites[sites.region == reg], sites[(sites.region == reg) & sites.kept]
        cnt += [dict(region=reg, step="session records with the channel", sessions=a.ses_idx.nunique(),
                     sites=len(sa), mice=sa.subject.nunique()),
                dict(region=reg, step=f"sites with >= {s.min_sessions} sessions",
                     sessions=a.merge(sk[["subject", "channel"]]).ses_idx.nunique(), sites=len(sk),
                     mice=sk.subject.nunique())]
    return sites, pd.DataFrame(cnt)


def _other_recency(trials: pd.DataFrame) -> np.ndarray:
    """Responded trials since the OTHER spout (of each trial's choice) last delivered earned water (NaN before)."""
    out = np.full(len(trials), np.nan)
    d = trials[["ses_idx", "trial", "choice", "earned", "auto_water"]].copy()
    d["pos"] = np.arange(len(d))
    for _, g in d.sort_values(["ses_idx", "trial"]).groupby("ses_idx", sort=False):
        last = {0: np.nan, 1: np.nan}
        for k, (pos, ch, ea, au) in enumerate(zip(g.pos.to_numpy(), g.choice.to_numpy(), g.earned.to_numpy(bool),
                                                  g.auto_water.to_numpy(bool))):
            out[pos] = k - last[1 - int(ch)]
            if ea and not au:
                last[int(ch)] = k
    return out


def trial_frame(trials: pd.DataFrame, licks: pd.DataFrame, s: TrialTestSettings) -> pd.DataFrame:
    """Failure and success trials (default or sensitivity set) with event latencies and matching variables.

    Columns added: ``outcome``, ``in_default``, ``in_sens``, ``t_choice``, ``anyL`` (first kept other-spout lick, inf if
    none), ``L_default``, ``L_min2``, ``L_single`` (event latency of each kind, NaN if none), ``multi`` (the default
    event starts a run of two or more), ``rpe`` / ``q_other`` / ``q_chosen`` / ``q_diff`` (NaN in poor-fit sessions),
    ``other_recency``, ``rpe_bin``, ``q_bin``, ``h_bin`` (-1 = missing), ``prev``, ``tbin``.
    """
    d0 = rev.trial_sets(trials, s.trial_rule)
    d1 = rev.trial_sets(trials, s.sensitivity_rule)
    ev = rev.first_other_lick(trials, licks, s.regret)
    ev2 = rev.first_other_lick(trials, licks, s.min2)
    recency = _other_recency(trials)
    keep = (d0.failure | d0.success | d1.failure | d1.success).to_numpy()
    cols = ["subject", "ses_idx", "trial", "choice", "choice_lick_time", "choice_time", "go_cue", "next_cue",
            "censor_s", "trial_frac", "prev1_rewarded", "RPE_earned", "Q_chosen", "Q_unchosen", "poor_model_fit",
            "me_bottom_ok", "rewarded", "auto_water", "after_auto_water"]
    tf = trials.loc[keep, cols].copy()
    tf["subject"] = tf["subject"].astype(str)
    tf["outcome"] = np.where(tf["rewarded"].to_numpy(bool), "success", "failure")
    tf["in_default"] = (d0.failure | d0.success).to_numpy()[keep]
    tf["in_sens"] = (d1.failure | d1.success).to_numpy()[keep]
    tf["t_choice"] = tf["choice_lick_time"].fillna(tf["choice_time"])
    L = ev.loc[keep, "event_lat"].to_numpy(float)
    tf["anyL"] = np.where(np.isfinite(L), L, np.inf)
    tf["L_default"] = L
    tf["L_min2"] = ev2.loc[keep, "event_lat"].to_numpy(float)
    multi = np.isfinite(L) & (np.abs(ev.loc[keep, "event_time"].to_numpy(float)
                                     - ev2.loc[keep, "event_time"].to_numpy(float)) < 1e-9)
    tf["multi"] = multi
    tf["L_single"] = np.where(np.isfinite(L) & ~multi, L, np.nan)
    poor = tf["poor_model_fit"].to_numpy(bool)
    tf["rpe"] = np.where(poor, np.nan, tf["RPE_earned"].to_numpy(float))
    tf["q_other"] = np.where(poor, np.nan, tf["Q_unchosen"].to_numpy(float))
    tf["q_chosen"] = np.where(poor, np.nan, tf["Q_chosen"].to_numpy(float))
    tf["q_diff"] = tf["q_other"] - tf["q_chosen"]
    tf["other_recency"] = recency[keep]
    dflt = tf["in_default"].to_numpy()

    def tercile(col):
        x = tf[col].where(dflt)
        r = x.groupby([tf["ses_idx"], tf["outcome"]]).rank(method="first")
        n = x.groupby([tf["ses_idx"], tf["outcome"]]).transform("count")
        return np.where(x.notna(), np.minimum(s.rpe_bins * (r - 1) // n.clip(lower=1), s.rpe_bins - 1), -1).astype(int)
    tf["rpe_bin"] = tercile("rpe")
    tf["q_bin"] = tercile("q_other")
    tf["h_bin"] = tercile("other_recency")
    tf["prev"] = tf["prev1_rewarded"].fillna(-1).astype(int)
    tf["tbin"] = np.minimum((tf["trial_frac"].to_numpy(float) * s.time_bins).astype(int), s.time_bins - 1)
    return tf.reset_index(drop=True)


# --------------------------------------------------------------------------------------
# per-session extraction (runs in the workers)
# --------------------------------------------------------------------------------------
def _matrix(src: str, rec: dict, ltk: Tuple[np.ndarray, np.ndarray], times, lags, stops, choice) -> np.ndarray:
    """Events x lags of a channel, ``ME`` or ``lick_chosen`` / ``lick_other`` (kept non-choice licks per 1/fs bin
    centred on each lag, Hz, relative to each row's ``choice``); NaN at or after ``stops`` (a lick bin: unless wholly
    before)."""
    times = np.asarray(times, float)
    stops = np.asarray(stops, float)
    fs = rec["fs"]
    if src.startswith("lick_"):
        half = 0.5 / fs
        edges = np.r_[lags - half, lags[-1] + half]
        side = np.asarray(choice, int) if src == "lick_chosen" else 1 - np.asarray(choice, int)
        out = np.zeros((len(times), len(lags)))
        for sp in (0, 1):
            m = side == sp
            if m.any():
                out[m] = np.diff(np.searchsorted(ltk[sp], times[m, None] + edges[None, :], "left"), axis=1)
        out *= fs
        tt = times[:, None] + lags[None, :]
        out[tt + half > stops[:, None]] = np.nan
        return out
    x = rec["me"] if src == "ME" else rec["z"][src]
    return rev.peri_event(x, rec["t0"], fs, times, lags, stops=stops)


def _w_s2(g, rec, ltk, chans, me, s):
    """Section 2 / 6 per-trial values on failure trials (default or sensitivity set)."""
    f = g[g.outcome == "failure"].reset_index(drop=True)
    if f.empty:
        return pd.DataFrame(), pd.DataFrame(), pd.DataFrame()
    tc, gc, nc, ch = f.t_choice.to_numpy(), f.go_cue.to_numpy(), f.next_cue.to_numpy(), f.choice.to_numpy(int)
    fs = rec["fs"]
    trial = pd.DataFrame(dict(ses_idx=f.ses_idx, trial=f.trial))
    wl = _lags(-0.2, 2.0, fs)
    for a, b in s.s2_windows:
        trial[f"lk_{a:g}_{b:g}"] = _spout_count(ltk, ch, tc + a, tc + b)
        trial[f"me_{a:g}_{b:g}"] = _wm(_matrix("ME", rec, ltk, tc, wl, nc, ch), wl, a, b, s.min_coverage) \
            if me else np.nan
    sig_rows, tr_rows = [], []
    ol = _lags(*s.outcome_lags_s, fs)
    none = np.isinf(f.anyL.to_numpy()) & f.in_default.to_numpy(bool)
    for c in chans:
        z = rec["z"][c]
        zs = np.sort(z[np.isfinite(z)])
        M = _matrix(c, rec, ltk, tc, wl, nc, ch)
        P = _matrix(c, rec, ltk, gc, _wlags(*s.precue_s, fs), nc, ch)
        d = pd.DataFrame(dict(ses_idx=f.ses_idx, trial=f.trial, channel=c,
                              precue=_wm(P, _wlags(*s.precue_s, fs), *s.precue_s, s.min_coverage),
                              preout=_wm(M, wl, *s.preoutcome_s, s.min_coverage)))
        for a, b in s.s2_windows:
            d[f"sig_{a:g}_{b:g}"] = _wm(M, wl, a, b, s.min_coverage)
        d["dip_mean"] = _wm(M, wl, *s.dip_window_s, s.min_coverage)
        sel = (wl >= s.min_window_s[0] - 1e-9) & (wl < s.min_window_s[1] - 1e-9)
        X = M[:, sel]
        okr = np.isfinite(X).sum(1) >= s.min_coverage * sel.sum()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            mn = np.nanmin(np.where(np.isfinite(X), X, np.inf), axis=1)
        mn = np.where(okr & np.isfinite(mn), mn, np.nan)
        am = np.argmin(np.where(np.isfinite(X), X, np.inf), axis=1)
        d["min_raw"] = mn
        d["min_t"] = np.where(np.isfinite(mn), wl[sel][am], np.nan)
        d["min_pct"] = np.where(np.isfinite(mn), 100.0 * np.searchsorted(zs, mn, "right") / max(len(zs), 1), np.nan)
        sig_rows.append(d)
        if none.any():
            O = _matrix(c, rec, ltk, tc[none], ol, nc[none], ch[none])
            mu, nl = _nanmean0(O)
            tr_rows.append(dict(ses_idx=f.ses_idx.iat[0], channel=c, n_trials=int(none.sum()),
                                trace=mu.astype(np.float32), n_lag=nl.astype(np.int32),
                                **{f"p{p:g}": float(np.percentile(zs, p)) for p in s.floor_pcts},
                                p50=float(np.percentile(zs, 50)), zmin=float(zs[0]) if len(zs) else np.nan))
    return trial, pd.concat(sig_rows, ignore_index=True), pd.DataFrame(tr_rows)


def _haz_bins(anyL: np.ndarray, censor: np.ndarray, scheme: str, s: TrialTestSettings):
    """(row index, bin start, bin end, event) of every at-risk bin."""
    if scheme == "early":
        st = np.asarray(s.haz_early_starts, float)
        en = np.r_[st[1:], s.early_max_s]
        i = np.repeat(np.arange(len(anyL)), len(st))
        a, b = np.tile(st, len(anyL)), np.tile(en, len(anyL))
    else:
        nb = np.floor((censor - s.haz_late_start_s) / s.haz_bin_s + 1e-9).astype(int)
        nb = np.maximum(nb, 0)
        i = np.repeat(np.arange(len(anyL)), nb)
        k = np.arange(nb.sum()) - np.repeat(np.cumsum(nb) - nb, nb)
        a = s.haz_late_start_s + k * s.haz_bin_s
        b = a + s.haz_bin_s
    risk = anyL[i] >= a - 1e-12
    i, a, b = i[risk], a[risk], b[risk]
    return i, a, b, (anyL[i] < b).astype(np.int8)


def _w_s3(g, rec, ltk, chans, me, s):
    """Hazard bins (failures and successes, default or sensitivity set) with the causal predictors."""
    out = []
    fs = rec["fs"]
    tc, nc, ch = g.t_choice.to_numpy(), g.next_cue.to_numpy(), g.choice.to_numpy(int)
    anyL, cens = g.anyL.to_numpy(float), g.censor_s.to_numpy(float)
    for scheme, w in (("early", s.haz_early_window_s), ("late", s.haz_late_window_s)):
        i, a, b, ev = _haz_bins(anyL, cens, scheme, s)
        if not len(i):
            continue
        t = tc[i] + a
        lg = _wlags(-w, 0.0, fs)
        base = pd.DataFrame(dict(ses_idx=g.ses_idx.to_numpy()[i], trial=g.trial.to_numpy()[i].astype(np.int32),
                                 scheme=scheme, start=a.astype(np.float32), event=ev,
                                 multi=(ev.astype(bool) & g.multi.to_numpy(bool)[i]).astype(np.int8),
                                 lk=_spout_count(ltk, ch[i], t - w, t).astype(np.float32)))
        base["me"] = (_wm(_matrix("ME", rec, ltk, t, lg, nc[i], ch[i]), lg, -w, 0.0, s.min_coverage)
                      if me else np.full(len(i), np.nan)).astype(np.float32)
        for c in chans:
            d = base.copy()
            d["channel"] = c
            d["sig"] = _wm(_matrix(c, rec, ltk, t, lg, nc[i], ch[i]), lg, -w, 0.0, s.min_coverage).astype(np.float32)
            out.append(d)
    return pd.concat(out, ignore_index=True) if out else pd.DataFrame()


def _w_s4(g, rec, ltk, chans, me, s):
    """Section 4 / 6: lick-aligned R+ and matched R- window values on default failures, per kind and matching."""
    f = g[(g.outcome == "failure") & g.in_default].reset_index(drop=True)
    if f.empty:
        return pd.DataFrame()
    fs = rec["fs"]
    lags = _lags(-0.5, 1.0 - 1.0 / fs, fs)
    tc, nc, ch = f.t_choice.to_numpy(), f.next_cue.to_numpy(), f.choice.to_numpy(int)
    anyL, cens = f.anyL.to_numpy(float), f.censor_s.to_numpy(float)
    rb, tb, pv = f.rpe_bin.to_numpy(), f.tbin.to_numpy(), f.prev.to_numpy()
    qb, hb = f.q_bin.to_numpy(), f.h_bin.to_numpy()
    srcs = list(chans) + (["ME"] if me else []) + ["lick_chosen", "lick_other"]
    rows = []
    for kind in KINDS:
        L = f[f"L_{kind}"].to_numpy(float)
        rp = np.where(np.isfinite(L) & (cens > L + s.after_margin_s))[0]
        if not len(rp):
            continue
        cands = {}
        for mt in ("full", "full_q", "full_h"):
            cl = []
            for i in rp:
                m = (anyL >= L[i] + s.after_margin_s) & (cens >= L[i] + s.after_margin_s) & (rb == rb[i]) \
                    & (tb == tb[i]) & (pv == pv[i]) & (rb[i] >= 0)
                if mt == "full_q":
                    m &= (qb == qb[i]) & (qb[i] >= 0)
                if mt == "full_h":
                    m &= (hb == hb[i]) & (hb[i] >= 0)
                m[i] = False
                cl.append(np.where(m)[0])
            cands[mt] = cl
        tev = tc[rp] + L[rp]
        nfol = _spout_count(ltk, 1 - ch[rp], tev, tev + s.follow_window_s)
        for src in srcs:
            A = _matrix(src, rec, ltk, tev, lags, nc[rp], ch[rp])
            vals = {}
            for wn, a, b in s.windows:
                vals[f"rp_{wn}"] = _wm(A, lags, a, b, s.min_coverage)
            at0 = A[:, np.argmin(np.abs(lags))]
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                mna = np.nanmin(A[:, lags >= 0], axis=1)
            for mt, cl in cands.items():
                has = np.array([len(c) > 0 for c in cl])
                rm = {f"rm_{wn}": np.full(len(rp), np.nan) for wn, _, _ in s.windows}
                if has.any():
                    ii = np.concatenate([np.full(len(c), k) for k, c in enumerate(cl)]).astype(int)
                    jj = np.concatenate(cl).astype(int)
                    B = _matrix(src, rec, ltk, tc[jj] + L[rp][ii], lags, nc[jj], ch[jj])
                    Bm = _group_mean(B, ii, len(rp))
                    for wn, a, b in s.windows:
                        rm[f"rm_{wn}"] = _wm(Bm, lags, a, b, s.min_coverage)
                rows.append(pd.DataFrame(dict(ses_idx=f.ses_idx.iat[0], trial=f.trial.to_numpy()[rp], kind=kind,
                                              matching=mt, source=src, L=L[rp], n_cand=[len(c) for c in cl],
                                              n_follow=nfol, rp_at0=at0, rp_minafter=mna, **vals, **rm)))
    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()


def _w_s5(g, rec, ltk, chans, me, s, lk_int: pd.DataFrame, raw_t: np.ndarray):
    """Section 5: bout starts of each type against pseudo-events, per matching; session-mean traces and per-event
    window values."""
    fs = rec["fs"]
    d = g[g.in_default].reset_index(drop=True)
    if d.empty or lk_int.empty:
        return pd.DataFrame(), pd.DataFrame()
    lags = _lags(*s.bout_lags_s, fs)
    pos = {int(t): k for k, t in enumerate(d.trial.to_numpy())}
    l = lk_int[lk_int.trial.isin(pos)].copy()
    l["pos"] = l.trial.map(pos).astype(int)
    out_c = d.outcome.to_numpy()[l.pos.to_numpy()]
    minlat = np.where(out_c == "failure", s.bout_min_lat_fail_s, s.bout_min_lat_succ_s)
    quiet = _count(raw_t, l.time.to_numpy() - s.bout_quiet_s, l.time.to_numpy()) == 0
    ok = (l.t_from_choice.to_numpy() >= minlat - 1e-12) & (l.t_to_next_cue.to_numpy() >= s.bout_min_to_cue_s) & quiet
    e = l[ok].sort_values("time").groupby(["pos", "same_spout"], sort=False).head(1)
    if e.empty:
        return pd.DataFrame(), pd.DataFrame()
    tc, nc, ch = d.t_choice.to_numpy(), d.next_cue.to_numpy(), d.choice.to_numpy(int)
    cens, anyL = d.censor_s.to_numpy(float), d.anyL.to_numpy(float)
    rb, tb, pv, outc = d.rpe_bin.to_numpy(), d.tbin.to_numpy(), d.prev.to_numpy(), d.outcome.to_numpy()
    srcs = list(chans) + (["ME"] if me else []) + ["lick_chosen", "lick_other"]
    ev_rows, tr_rows = [], []
    for base in MAIN_BOUT_TYPES:
        oc, sp = BOUT_TYPES[base][:2]
        eb = e[(outc[e.pos.to_numpy()] == oc) & (e.same_spout.to_numpy(bool) == (sp == "chosen"))]
        if eb.empty:
            continue
        ip = eb.pos.to_numpy()
        L = eb.t_from_choice.to_numpy()
        first = (sp == "other") & np.isclose(L, anyL[ip], atol=1e-9)
        side = ch[ip] if sp == "chosen" else 1 - ch[ip]
        run2 = _spout_count(ltk, side, tc[ip] + L, tc[ip] + L + s.min2.run_window_s) >= 2
        pool = np.where(outc == oc)[0]
        cands = {"full": [], "latency": []}
        for i, Li in zip(ip, L):
            q = tc[pool] + Li
            m = (cens[pool] >= Li + s.bout_min_to_cue_s) & (pool != i) & \
                (_count(raw_t, q + s.pseudo_quiet_s[0], q + s.pseudo_quiet_s[1]) == 0)
            c_lat = pool[m]
            c_lat = c_lat[np.argsort(np.abs(c_lat - i), kind="stable")][:s.max_candidates]
            mf = m & (rb[pool] == rb[i]) & (rb[i] >= 0) & (tb[pool] == tb[i]) & (pv[pool] == pv[i])
            c_full = pool[mf]
            c_full = c_full[np.argsort(np.abs(c_full - i), kind="stable")][:s.max_candidates]
            cands["full"].append(c_full)
            cands["latency"].append(c_lat)
        for src in srcs:
            A = _matrix(src, rec, ltk, tc[ip] + L, lags, nc[ip], ch[ip])
            for mt, cl in cands.items():
                has = np.array([len(c) > 0 for c in cl])
                if not has.any():
                    continue
                ii = np.concatenate([np.full(len(c), k) for k, c in enumerate(cl)]).astype(int)
                jj = np.concatenate(cl).astype(int)
                B = _matrix(src, rec, ltk, tc[jj] + L[ii], lags, nc[jj], ch[jj])
                Bm = _group_mean(B, ii, len(ip))
                D = A - Bm
                D[~has] = np.nan
                vals = dict(d_trough=_wm(D, lags, *s.trough_window_s, s.min_coverage),
                            d_after=_wm(D, lags, 0.0, 1.0, s.min_coverage),
                            d_before=_wm(D, lags, -0.5, 0.0, s.min_coverage),
                            d_pre03=_wm(D, lags, *s.pre_rise_window_s, s.min_coverage),
                            rp_after=_wm(A, lags, 0.0, 1.0, s.min_coverage),
                            rp_before=_wm(A, lags, -0.5, 0.0, s.min_coverage))
                ev_rows.append(pd.DataFrame(dict(ses_idx=d.ses_idx.iat[0], trial=d.trial.to_numpy()[ip], base=base,
                                                 matching=mt, source=src, L=L, first_other=first, run2=run2,
                                                 n_cand=[len(c) for c in cl], **vals)))
                for tname, (toc, tsp, tmin, tfirst, trun2) in BOUT_TYPES.items():
                    if toc != oc or tsp != sp:
                        continue
                    msk = has.copy()
                    if trun2:
                        msk &= run2
                    if tmin is not None:
                        msk &= L >= tmin
                    if tfirst:
                        msk &= first
                    if not msk.any():
                        continue
                    for knd, X in (("R+", A[msk]), ("R-", Bm[msk]), ("diff", D[msk])):
                        mu, nl = _nanmean0(X)
                        tr_rows.append(dict(ses_idx=d.ses_idx.iat[0], type=tname, matching=mt, source=src, kind=knd,
                                            n_events=int(msk.sum()), trace=mu.astype(np.float32),
                                            n_lag=nl.astype(np.int32)))
    return (pd.concat(ev_rows, ignore_index=True) if ev_rows else pd.DataFrame()), pd.DataFrame(tr_rows)


def _full_cands(i: int, Li: float, anyL, cens, rb, tb, pv, margin: float, extra=None) -> np.ndarray:
    """Matched comparison trials for trial ``i`` with event latency ``Li`` (report section 0): no other-spout lick
    and no cue before Li + margin, same RPE tercile (finite), session third and previous outcome; ``extra`` (bool
    array) narrows further."""
    m = (anyL >= Li + margin) & (cens >= Li + margin) & (rb == rb[i]) & (tb == tb[i]) & (pv == pv[i]) & (rb[i] >= 0)
    if extra is not None:
        m &= extra
    m[i] = False
    return np.where(m)[0]


def _pairs(cl: List[np.ndarray]) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    has = np.array([len(c) > 0 for c in cl], bool)
    if not has.any():
        return has, np.array([], int), np.array([], int)
    ii = np.concatenate([np.full(len(c), k) for k, c in enumerate(cl)]).astype(int)
    jj = np.concatenate(cl).astype(int)
    return has, ii, jj


def _wmax(m: np.ndarray, lags: np.ndarray, a: float, b: float, cov: float) -> np.ndarray:
    """Row maxima over lags in [a, b); NaN unless ``cov`` of the window's samples are present."""
    sel = (lags >= a - 1e-9) & (lags < b - 1e-9)
    x = m[:, sel]
    n = np.isfinite(x).sum(1)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        mx = np.nanmax(x, axis=1)
    return np.where(n >= cov * sel.sum(), mx, np.nan)


def _w_A(g, rec, ltk, chans, me, s):
    """Section A: failures with the event lick in latency bins (``a_lat_edges``) against matched failures without one;
    session-mean R+, R- and difference traces aligned to the choice lick and to the (pseudo-)lick."""
    f = g[(g.outcome == "failure") & g.in_default].reset_index(drop=True)
    if f.empty:
        return pd.DataFrame()
    fs = rec["fs"]
    tc, nc, ch = f.t_choice.to_numpy(), f.next_cue.to_numpy(), f.choice.to_numpy(int)
    anyL, cens = f.anyL.to_numpy(float), f.censor_s.to_numpy(float)
    rb, tb, pv = f.rpe_bin.to_numpy(), f.tbin.to_numpy(), f.prev.to_numpy()
    edges = np.asarray(s.a_lat_edges, float)
    lc, ll = _lags(*s.a_choice_lags_s, fs), _lags(*s.a_lick_lags_s, fs)
    srcs = list(chans) + (["ME"] if me else []) + ["lick_chosen", "lick_other"]
    rows = []
    for kind in ("default", "min2"):
        L = f[f"L_{kind}"].to_numpy(float)
        rp = np.where(np.isfinite(L) & (L < edges[-1]) & (cens > L + s.after_margin_s))[0]
        if not len(rp):
            continue
        cl = [_full_cands(i, L[i], anyL, cens, rb, tb, pv, s.after_margin_s) for i in rp]
        has, ii, jj = _pairs(cl)
        if not has.any():
            continue
        Lr = L[rp]
        bins = np.searchsorted(edges, Lr, "right") - 1
        for src in srcs:
            for align, lags, tA, tB in (("choice", lc, tc[rp], tc[jj]), ("lick", ll, tc[rp] + Lr, tc[jj] + Lr[ii])):
                A = _matrix(src, rec, ltk, tA, lags, nc[rp], ch[rp])
                Bm = _group_mean(_matrix(src, rec, ltk, tB, lags, nc[jj], ch[jj]), ii, len(rp))
                D = A - Bm
                for b in np.unique(bins):
                    msk = (bins == b) & has
                    if not msk.any():
                        continue
                    for which, X in (("R+", A[msk]), ("R-", Bm[msk]), ("diff", D[msk])):
                        mu, nl = _nanmean0(X)
                        rows.append(dict(ses_idx=f.ses_idx.iat[0], kind=kind, bin=int(b), aligned_to=align, source=src,
                                         which=which, n_events=int(msk.sum()), mean_L=float(Lr[msk].mean()),
                                         trace=mu.astype(np.float32), n_lag=nl.astype(np.int32)))
    return pd.DataFrame(rows)


def _lick_measures(tc, nc, ch, ltk, s) -> Dict[str, np.ndarray]:
    """Per trial: chosen-spout licks (kept, choice lick not counted) in [0, 1) and [0, 3) s from the choice lick, no
    chosen-spout lick within 1 s, and the time of the last lick of the first chosen-spout bout (from the choice lick,
    0 = only the choice lick; ends at a gap > ``b_bout_gap_s``; other-spout licks do not end it)."""
    n = len(tc)
    lk01 = _spout_count(ltk, ch, tc, tc + 1.0)
    lk03 = _spout_count(ltk, ch, tc, np.minimum(tc + 3.0, nc))
    bout_end = np.zeros(n)
    for k in range(n):
        arr = ltk[ch[k]]
        t = arr[np.searchsorted(arr, tc[k], "right"):np.searchsorted(arr, nc[k], "left")] - tc[k]
        last = 0.0
        for x in t:
            if x - last > s.b_bout_gap_s:
                break
            last = x
        bout_end[k] = last
    return dict(lk01=lk01, lk03=lk03, none1=(lk01 == 0).astype(float), bout_end=bout_end)


def _w_B(g, rec, ltk, chans, me, s):
    """Section B: rewarded trials with an early (< early_max_s) other-spout lick against matched rewarded trials
    without one (``full``), and also matched on the number of chosen-spout licks before the lick (``full_lk``).

    Returns (per R+ trial x kind x matching x source: lick measures, reward-response peaks and lick-aligned windows,
    R+ and mean R-), (session-mean traces aligned to the choice and to the lick)."""
    d = g[(g.outcome == "success") & g.in_default].reset_index(drop=True)
    if d.empty:
        return pd.DataFrame(), pd.DataFrame()
    fs = rec["fs"]
    tc, nc, ch = d.t_choice.to_numpy(), d.next_cue.to_numpy(), d.choice.to_numpy(int)
    anyL, cens = d.anyL.to_numpy(float), d.censor_s.to_numpy(float)
    rb, tb, pv = d.rpe_bin.to_numpy(), d.tbin.to_numpy(), d.prev.to_numpy()
    lc, ll = _lags(*s.a_choice_lags_s, fs), _lags(*s.a_lick_lags_s, fs)
    srcs = list(chans) + (["ME"] if me else []) + ["lick_chosen", "lick_other"]
    meas = _lick_measures(tc, nc, ch, ltk, s)
    C = {src: _matrix(src, rec, ltk, tc, lc, nc, ch) for src in srcs}
    tv = {src: dict(peak05=_wmax(C[src], lc, 0.0, 0.5, s.min_coverage), peak1=_wmax(C[src], lc, 0.0, 1.0, s.min_coverage),
                    mean01=_wm(C[src], lc, 0.0, 1.0, s.min_coverage)) for src in srcs}
    ev_rows, tr_rows = [], []
    for kind in ("default", "min2"):
        L = d[f"L_{kind}"].to_numpy(float)
        rp = np.where(np.isfinite(L) & (L < s.early_max_s) & (cens > L + s.after_margin_s))[0]
        if not len(rp):
            continue
        Lr = L[rp]
        te = tc[rp] + Lr
        inside = (_spout_count(ltk, ch[rp], te - s.b_train_s, te) > 0) & \
                 (_spout_count(ltk, ch[rp], te + 1e-6, te + s.b_train_s + 1e-6) > 0)
        nb_rp = _spout_count(ltk, ch[rp], tc[rp], te)
        for mt in ("full", "full_lk"):
            cl = []
            for k, i in enumerate(rp):
                extra = None
                if mt == "full_lk":
                    extra = _spout_count(ltk, ch, tc, tc + L[i]) == nb_rp[k]
                cl.append(_full_cands(i, L[i], anyL, cens, rb, tb, pv, s.after_margin_s, extra))
            has, ii, jj = _pairs(cl)
            if not has.any():
                continue
            base = dict(ses_idx=d.ses_idx.iat[0], trial=d.trial.to_numpy()[rp], kind=kind, matching=mt, L=Lr,
                        inside_train=inside, multi=d.multi.to_numpy(bool)[rp], n_cand=[len(c) for c in cl],
                        n_chosen_before=nb_rp)
            for name, arr in meas.items():
                base[f"rp_{name}"] = arr[rp]
                base[f"rm_{name}"] = _group_mean(arr[jj][:, None], ii, len(rp))[:, 0]
                base[f"rm_{name}"][~has] = np.nan
            for src in srcs:
                row = dict(base, source=src)
                for name, arr in tv[src].items():
                    row[f"rp_{name}"] = arr[rp]
                    rm = _group_mean(arr[jj][:, None], ii, len(rp))[:, 0]
                    rm[~has] = np.nan
                    row[f"rm_{name}"] = rm
                A2 = _matrix(src, rec, ltk, te, ll, nc[rp], ch[rp])
                B2 = _group_mean(_matrix(src, rec, ltk, tc[jj] + Lr[ii], ll, nc[jj], ch[jj]), ii, len(rp))
                for wn, a, b in s.windows:
                    row[f"rp_lick_{wn}"] = _wm(A2, ll, a, b, s.min_coverage)
                    rm = _wm(B2, ll, a, b, s.min_coverage)
                    rm[~has] = np.nan
                    row[f"rm_lick_{wn}"] = rm
                ev_rows.append(pd.DataFrame(row))
                A1 = C[src][rp]
                B1 = _group_mean(C[src][jj], ii, len(rp))
                for align, Ap, Bp in (("choice", A1, B1), ("lick", A2, B2)):
                    for which, X in (("R+", Ap[has]), ("R-", Bp[has]), ("diff", (Ap - Bp)[has])):
                        mu, nl = _nanmean0(X)
                        tr_rows.append(dict(ses_idx=d.ses_idx.iat[0], kind=kind, matching=mt, aligned_to=align, source=src,
                                            which=which, n_events=int(has.sum()), trace=mu.astype(np.float32),
                                            n_lag=nl.astype(np.int32)))
    return (pd.concat(ev_rows, ignore_index=True) if ev_rows else pd.DataFrame()), pd.DataFrame(tr_rows)


def session_work(job) -> dict:
    """One session: every section's extraction. ``job = (ses, subject, chans, g, ltk, lk_int, raw_t, me_ok, s)``."""
    ses, subj, chans, g, ltk, lk_int, raw_t, me_ok, s = job
    rec = rev.load_record(ses, check=False)
    me = bool(me_ok and rec["me"] is not None and len(rec["me"]) == rec["n"])
    t0 = time.time()
    s2t, s2s, dtr = _w_s2(g, rec, ltk, chans, me, s)
    out = dict(s2trial=s2t, s2sig=s2s, diptr=dtr, haz=_w_s3(g, rec, ltk, chans, me, s),
               s4=_w_s4(g, rec, ltk, chans, me, s))
    out["s5ev"], out["s5tr"] = _w_s5(g, rec, ltk, chans, me, s, lk_int, raw_t)
    out["Atr"] = _w_A(g, rec, ltk, chans, me, s)
    out["Bev"], out["Btr"] = _w_B(g, rec, ltk, chans, me, s)
    for k, v in out.items():
        if len(v):
            v.insert(0, "subject", subj) if "subject" not in v else None
            if "ses_idx" not in v:
                v.insert(1, "ses_idx", ses)
    out["meta"] = pd.DataFrame([dict(ses_idx=ses, subject=subj, me=me, n_chans=len(chans),
                                     seconds=round(time.time() - t0, 1))])
    return out


def _settings_dict(s: TrialTestSettings) -> dict:
    def conv(x):
        if isinstance(x, float) and not np.isfinite(x):
            return str(x)
        if isinstance(x, dict):
            return {k: conv(v) for k, v in x.items()}
        if isinstance(x, (list, tuple)):
            return [conv(v) for v in x]
        return x
    return conv(dataclasses.asdict(s))


def extract(s: TrialTestSettings = TrialTestSettings(), out_dir: str = OUT_DIR, rebuild: bool = False,
            sessions: Optional[Sequence[str]] = None) -> dict:
    """Run :func:`session_work` over every session with a kept site (``n_jobs`` processes); cached under
    ``out_dir/cache`` with a key (settings and version)."""
    key = dict(version=VERSION, settings=_settings_dict(s), sessions=None if sessions is None else sorted(sessions))
    cdir = os.path.join(out_dir, "cache")
    path = os.path.join(cdir, "session_results.pkl")
    if os.path.exists(path) and not rebuild:
        with open(path, "rb") as fh:
            st = pickle.load(fh)
        if json.dumps(st["key"], sort_keys=True, default=str) == json.dumps(key, sort_keys=True, default=str):
            return st
    tabs = rev.load_tables(which=("trials", "licks"))
    trials, licks = tabs["trials"], tabs["licks"]
    index = rev.records_index()
    sites, site_counts = select_sites(index, s)
    tf = trial_frame(trials, licks, s)
    keys = set(zip(sites[sites.kept].subject, sites[sites.kept].channel))
    chans = {r.ses_idx: [c for c in r.channels.split(";") if (str(r.subject), c) in keys] for r in index.itertuples()}
    kl = licks[licks.kept_default.to_numpy(bool) & ~licks.is_choice_lick.to_numpy(bool)]
    li = kl[kl.trial.notna()][["ses_idx", "trial", "time", "same_spout", "t_from_choice", "t_to_next_cue"]].copy()
    li["trial"] = li.trial.astype(int)
    li["same_spout"] = li.same_spout.astype(bool)
    jobs = []
    for ses, g in tf.groupby("ses_idx", sort=True):
        if sessions is not None and ses not in sessions:
            continue
        if not chans.get(ses):
            continue
        k = kl[kl.ses_idx == ses]
        ltk = tuple(np.sort(k.time.to_numpy()[k.spout.to_numpy() == sp]) for sp in (0, 1))
        raw_t = np.sort(licks.time.to_numpy()[licks.ses_idx.to_numpy() == ses])
        jobs.append((ses, str(g.subject.iat[0]), chans[ses], g.reset_index(drop=True), ltk,
                     li[li.ses_idx == ses].drop(columns="ses_idx").reset_index(drop=True), raw_t,
                     bool(g.me_bottom_ok.iat[0]), s))
    t0 = time.time()
    with ProcessPoolExecutor(max(1, min(s.n_jobs, 2))) as ex:
        res = list(ex.map(session_work, jobs, chunksize=2))
    print(f"extracted {len(jobs)} sessions in {time.time() - t0:.0f} s", flush=True)
    st = {k: pd.concat([r[k] for r in res if len(r[k])], ignore_index=True) for k in res[0]}
    st.update(key=key, tf=tf, sites=sites, site_counts=site_counts, chans=chans)
    os.makedirs(cdir, exist_ok=True)
    with open(path + ".tmp", "wb") as fh:
        pickle.dump(st, fh, protocol=4)
    os.replace(path + ".tmp", path)
    return st


# --------------------------------------------------------------------------------------
# region bookkeeping
# --------------------------------------------------------------------------------------
def _region_sessions(st: dict, region: str) -> set:
    return {ses for ses, cs in st["chans"].items() if any(cfg.region_of(c) == region for c in cs)}


def _region_rows(df: pd.DataFrame, st: dict, region: str, col: str = "source") -> pd.DataFrame:
    """Signal rows of ``region``'s channels plus ME / lick rows of the region's sessions (``channel`` set to the
    source so the site level is a pass-through)."""
    sig = np.array([_is_signal(c) and cfg.region_of(c) == region for c in df[col]], bool)
    oth = ~_sig(df[col]) & df.ses_idx.isin(_region_sessions(st, region))
    d = df[sig | oth].copy()
    d["channel"] = d[col]
    return d


# --------------------------------------------------------------------------------------
# section 5: bout starts
# --------------------------------------------------------------------------------------
def section5(st: dict, s: TrialTestSettings) -> dict:
    """Mouse-mean lick-aligned traces per type and source, trough depth / time per mouse, fixed-window and
    ME-adjusted trough, type contrasts.

    Returns dict of DataFrames: ``mouse_traces`` (region, type, matching, source_kind, kind, subject, trace),
    ``trough_mouse`` (per mouse: min of the diff in the search range and its time, pre-lick peak, fixed-window
    mean, ME-adjusted fixed-window value), ``summary`` (tests across mice), ``contrasts``, ``counts``.
    """
    lags = _lags(*s.bout_lags_s, s.fs)
    tr, ev = st["s5tr"], st["s5ev"]
    mt_rows, tm_rows, cnt = [], [], []
    for reg in s.signals:
        d = _region_rows(tr, st, reg)
        d["source_kind"] = np.where(_sig(d.source), "signal", d.source)
        for (typ, mt, sk, kind), gg in d.groupby(["type", "matching", "source_kind", "kind"]):
            for subj, gs in gg.groupby("subject"):
                site = [_nanmean0(np.stack(x.trace.to_numpy()))[0] for _, x in gs.groupby("channel")]
                mt_rows.append(dict(region=reg, type=typ, matching=mt, source_kind=sk, kind=kind, subject=subj,
                                    trace=_nanmean0(np.stack(site))[0], n_sessions=gs.ses_idx.nunique(),
                                    n_events=int(gs[gs.channel == gs.channel.iat[0]].n_events.sum())))
    mtr = pd.DataFrame(mt_rows)
    srch = (lags >= s.trough_search_s[0] - 1e-9) & (lags <= s.trough_search_s[1] + 1e-9)
    pk = (lags >= s.peak_window_s[0] - 1e-9) & (lags <= s.peak_window_s[1] + 1e-9)
    for r in mtr[mtr.kind == "diff"].itertuples():
        x = r.trace
        i = np.nanargmin(np.where(srch, x, np.nan)) if np.isfinite(x[srch]).any() else None
        j = np.nanargmax(np.where(pk, x, np.nan)) if np.isfinite(x[pk]).any() else None
        tm_rows.append(dict(region=r.region, type=r.type, matching=r.matching, source_kind=r.source_kind,
                            subject=r.subject, trough=x[i] if i is not None else np.nan,
                            trough_t=lags[i] if i is not None else np.nan, peak=x[j] if j is not None else np.nan,
                            peak_t=lags[j] if j is not None else np.nan, n_events=r.n_events))
    tm = pd.DataFrame(tm_rows)
    # fixed-window values per event -> mouse; ME-adjusted: per site OLS d_trough ~ 1 + dME_after (intercept)
    win_rows, adj_rows = [], []
    for reg in s.signals:
        e = _region_rows(ev, st, reg)
        for typ, (oc, sp, tmin, tfirst, trun2) in BOUT_TYPES.items():
            m = (e.base == f"{'fail' if oc == 'failure' else 'succ'}_{sp}")
            if tmin is not None:
                m &= e.L >= tmin
            if tfirst:
                m &= e.first_other.astype(bool)
            if trun2:
                m &= e.run2.astype(bool)
            et = e[m]
            for val in ("d_trough", "d_after", "d_before", "d_pre03"):
                for sk, es in ((k, et[_sig(et.source)] if k == "signal" else et[et.source == k])
                               for k in ("signal", "ME", "lick_chosen", "lick_other")):
                    if es.empty:
                        continue
                    mm = trials_to_mouse(es, val, ["matching"]).assign(region=reg, type=typ, source_kind=sk,
                                                                        quantity=val)
                    win_rows.append(mm)
            sig = et[_sig(et.source)]
            mev = et[et.source == "ME"][["ses_idx", "trial", "matching", "d_after", "d_before"]] \
                .rename(columns={"d_after": "dme_after", "d_before": "dme_before"})
            j = sig.merge(mev, on=["ses_idx", "trial", "matching"])
            for (mt, subj, chn), gs0 in j.groupby(["matching", "subject", "channel"]):
                for val in ("d_trough", "d_after"):
                    gs = gs0[np.isfinite(gs0[[val, "dme_after"]]).all(1)]
                    if len(gs) < 10:
                        continue
                    X = np.c_[np.ones(len(gs)), gs.dme_after.to_numpy()]
                    b = np.linalg.lstsq(X, gs[val].to_numpy(), rcond=None)[0]
                    adj_rows.append(dict(region=reg, type=typ, matching=mt, quantity=val, subject=subj, channel=chn,
                                         value=b[0], me_slope=b[1], n_trials=len(gs),
                                         n_sessions=gs.ses_idx.nunique()))
            cnt.append(dict(region=reg, type=typ, events=int(sig[sig.matching == "full"].drop_duplicates(
                ["ses_idx", "trial"]).shape[0]), sessions=sig.ses_idx.nunique(), mice=sig.subject.nunique()))
    win = pd.concat(win_rows, ignore_index=True)
    adj = pd.DataFrame(adj_rows)
    adjm = sites_to_mouse(adj, "value", ["region", "type", "matching", "quantity"]) if len(adj) else pd.DataFrame()
    summ = [summarize(win, ["region", "type", "matching", "source_kind", "quantity"]).assign(measure="window")]
    if len(adjm):
        summ.append(summarize(adjm, ["region", "type", "matching", "quantity"]).assign(measure="ME_adjusted",
                                                                                       source_kind="signal"))
    tmm = tm.melt(id_vars=["region", "type", "matching", "source_kind", "subject"],
                  value_vars=["trough", "trough_t", "peak", "peak_t"], var_name="quantity")
    summ.append(summarize(tmm, ["region", "type", "matching", "source_kind", "quantity"]).assign(
        measure="mouse_trace_extreme"))
    # contrasts between types, paired per mouse: windows (signal, ME), the mouse-trace pre-lick peak and trough,
    # and the ME-adjusted values
    con = []
    pairs = (("fail_other", "fail_chosen"), ("succ_other", "succ_chosen"), ("fail_other", "succ_other"),
             ("fail_other", "succ_chosen"), ("fail_other_3s", "fail_chosen_3s"), ("fail_chosen", "succ_chosen"),
             ("fail_other_min2", "fail_chosen"), ("succ_other_min2", "succ_chosen"))
    sources = [("window", win[win.source_kind.isin(["signal", "ME"])], ["source_kind", "quantity"]),
               ("mouse_trace_extreme", tmm[tmm.source_kind.isin(["signal", "ME"])], ["source_kind", "quantity"])]
    if len(adjm):
        sources.append(("ME_adjusted", adjm.assign(source_kind="signal"), ["source_kind", "quantity"]))
    for measure, tab, keys in sources:
        for key, g in tab.groupby(["region", "matching"] + keys):
            p = g.pivot_table(index="subject", columns="type", values="value")
            for a, b in pairs:
                if a in p and b in p:
                    v = (p[a] - p[b]).dropna()
                    con.append(dict(zip(["region", "matching"] + keys, key), measure=measure, contrast=f"{a} - {b}",
                                    **mouse_test(v.to_numpy(), s.ci)))
    return dict(lags=lags, mouse_traces=mtr, trough_mouse=tm, window_mouse=win, adj_mouse=adjm,
                summary=pd.concat(summ, ignore_index=True), contrasts=pd.DataFrame(con), counts=pd.DataFrame(cnt))


# --------------------------------------------------------------------------------------
# section 2: dip against the model's prediction error
# --------------------------------------------------------------------------------------
def _s2_frame(st: dict) -> pd.DataFrame:
    tf = st["tf"]
    cols = ["ses_idx", "trial", "subject", "in_default", "in_sens", "anyL", "L_default", "L_min2", "L_single", "rpe",
            "q_other", "q_chosen", "q_diff", "trial_frac", "me_bottom_ok"]
    d = st["s2sig"].drop(columns="subject").merge(st["s2trial"].drop(columns="subject"), on=["ses_idx", "trial"])
    return d.merge(tf[tf.outcome == "failure"][cols], on=["ses_idx", "trial"])


S2_MODELS = {
    "raw": ([], False, False),
    "model": (["rpe", "q_other", "trial_frac"], True, False),
    "model_video": (["rpe", "q_other", "trial_frac"], True, True),
    "model_move": (["rpe", "q_other", "trial_frac", "lk", "me"], True, True),
}


def section2(st: dict, s: TrialTestSettings) -> dict:
    """Per site (sessions pooled with one intercept each): window mean ~ follows_early + follows_late + pre-cue level
    [+ RPE + Q_other + time in session] [+ chosen licks + ME in the window]; the indicator coefficients per mouse.

    Returns dict: ``site`` (coefficients per site), ``mouse``, ``summary``, ``rpe_groups`` (mouse mean RPE by
    group: none / early follows / late follows), ``counts``.
    """
    d = _s2_frame(st)
    d["region"] = d.channel.map(cfg.region_of)
    rows, rpe_rows, cnt = [], [], []
    for (a, b) in s.s2_windows:
        w = f"{a:g}_{b:g}"
        for kind in KINDS:
            for rule in (("default", "sens") if kind == "default" else ("default",)):
                x = d[d.in_default] if rule == "default" else d[d.in_sens]
                Lk = x[f"L_{kind}"].to_numpy(float)
                anyL = x.anyL.to_numpy(float)
                none = np.isinf(anyL)
                elig = none | ((anyL >= b - 1e-12) & np.isfinite(Lk))
                x = x[elig].copy()
                Lk = Lk[elig]
                x["fe"] = (np.isfinite(Lk) & (Lk < s.early_max_s)).astype(float)
                x["fl"] = (np.isfinite(Lk) & (Lk >= max(b, s.early_max_s))).astype(float)
                x["y"] = x[f"sig_{w}"]
                x["lk"] = x[f"lk_{w}"]
                x["me"] = x[f"me_{w}"]
                for reg in s.signals:
                    xr = x[x.region == reg]
                    cnt.append(dict(window=w, kind=kind, rule=rule, region=reg, trials=len(xr),
                                    trials_fe=int(xr.fe.sum()), trials_fl=int(xr.fl.sum()),
                                    sessions=xr.ses_idx.nunique(), mice=xr.subject.nunique()))
                    if rule == "default" and kind == "default":
                        for grp, m in (("none", xr.fe + xr.fl == 0), ("early_follows", xr.fe == 1),
                                       ("late_follows", xr.fl == 1)):
                            q = trials_to_mouse(xr[m].drop_duplicates(["ses_idx", "trial"]).assign(channel="trial"),
                                                "rpe", [])
                            rpe_rows.append(q.assign(window=w, region=reg, group=grp))
                for (subj, chn), gs in x.groupby(["subject", "channel"]):
                    for mname, (cov, need_model, need_video) in S2_MODELS.items():
                        if rule == "sens" and mname not in ("model",):
                            continue
                        g2 = gs
                        if need_model:
                            g2 = g2[np.isfinite(g2.rpe)]
                        if need_video:
                            g2 = g2[g2.me_bottom_ok.astype(bool) & np.isfinite(g2.me)]
                        cols = ["precue"] + cov
                        g2 = g2[np.isfinite(g2[["y"] + cols].to_numpy(float)).all(1)]
                        if len(g2) < s.s2_min_trials:
                            continue
                        ind = [c for c in ("fe", "fl") if g2[c].sum() >= s.s2_min_events]
                        if not ind:
                            continue
                        X = g2[ind + cols].to_numpy(float)
                        beta = ols_fe(g2.y.to_numpy(float), X, g2.ses_idx.to_numpy())
                        r = dict(window=w, kind=kind, rule=rule, model=mname, region=cfg.region_of(chn),
                                 subject=subj, channel=chn, n_trials=len(g2), n_sessions=g2.ses_idx.nunique(),
                                 n_fe=int(g2.fe.sum()), n_fl=int(g2.fl.sum()))
                        for c, v in zip(ind + cols, beta):
                            r[f"b_{c}"] = v
                        rows.append(r)
    site = pd.DataFrame(rows)
    mice = []
    for term in ("fe", "fl", "rpe"):
        col = f"b_{term}"
        if col not in site:
            continue
        m = sites_to_mouse(site.rename(columns={"n_fe": "n_events"} if term == "fe" else
                                       {"n_fl": "n_events"} if term == "fl" else {}),
                           col, ["window", "kind", "rule", "model", "region"])
        mice.append(m.assign(term=term))
    mouse = pd.concat(mice, ignore_index=True)
    summ = summarize(mouse, ["window", "kind", "rule", "model", "region", "term"])
    rg = pd.concat(rpe_rows, ignore_index=True)
    return dict(site=site, mouse=mouse, summary=summ, rpe_groups=rg,
                rpe_groups_summary=rg.groupby(["window", "region", "group"]).value.agg(["mean", "count"]).reset_index(),
                counts=pd.DataFrame(cnt))


# --------------------------------------------------------------------------------------
# section 3: hazard
# --------------------------------------------------------------------------------------
HAZ_MODELS = {
    "sig_only": ([], False),
    "full": (["lk", "rpe", "q_diff", "trial_frac"], False),
    "full_video": (["lk", "rpe", "q_diff", "trial_frac"], True),
    "full_me": (["lk", "me", "rpe", "q_diff", "trial_frac"], True),
}


def _haz_frame(st: dict) -> pd.DataFrame:
    tf = st["tf"][["ses_idx", "trial", "subject", "outcome", "in_default", "in_sens", "rpe", "q_diff",
                   "trial_frac", "me_bottom_ok"]]
    h = st["haz"].drop(columns="subject").merge(tf, on=["ses_idx", "trial"])
    h["region"] = h.channel.map(cfg.region_of)
    return h


def section3(st: dict, s: TrialTestSettings) -> dict:
    """Discrete-time hazard per site; the signal's coefficient (log-odds per SD within session) per mouse.

    Event kinds: ``default`` (any first other-spout lick), ``multi`` / ``single`` (cause-specific: the first
    other-spout lick starts a run of two or more / is a single contact; the other kind ends the trial's exposure
    without an event). Sites with fewer than ``haz_min_events`` events are left out; a mouse with none is left out.
    """
    h = _haz_frame(st)
    rows, cnt = [], []
    late_cut = np.asarray(s.haz_late_edges, float)
    for (scheme, outcome), hs in h.groupby(["scheme", "outcome"]):
        for rule in ("default", "sens"):
            hr = hs[hs.in_default] if rule == "default" else hs[hs.in_sens]
            hr = hr[np.isfinite(hr.sig)]
            for kind in (("default", "multi", "single") if outcome == "failure" and rule == "default" else ("default",)):
                y = hr.event.to_numpy(float) if kind == "default" else \
                    (hr.multi.to_numpy(float) if kind == "multi" else (hr.event - hr.multi).to_numpy(float))
                hk = hr.assign(y=y)
                for reg in s.signals:
                    q = hk[hk.region == reg]
                    cnt.append(dict(scheme=scheme, outcome=outcome, rule=rule, kind=kind, region=reg, bins=len(q),
                                    events=int(q.drop_duplicates(["ses_idx", "trial", "start"]).y.sum()),
                                    trials=q.drop_duplicates(["ses_idx", "trial"]).shape[0],
                                    sessions=q.ses_idx.nunique(), mice=q.subject.nunique()))
                for (subj, chn), g in hk.groupby(["subject", "channel"]):
                    if cfg.region_of(chn) not in s.signals:
                        continue
                    for mname, (cov, video) in HAZ_MODELS.items():
                        if rule == "sens" and mname != "full":
                            continue
                        if kind != "default" and mname not in ("full", "full_me"):
                            continue
                        g2 = g[np.isfinite(g.rpe)] if mname != "sig_only" else g
                        if video:
                            g2 = g2[g2.me_bottom_ok.astype(bool) & np.isfinite(g2.me)]
                        g2 = g2[np.isfinite(g2[cov].to_numpy(float)).all(1)] if cov else g2
                        nev = int(g2.y.sum())
                        if nev < s.haz_min_events:
                            continue
                        z = g2.groupby("ses_idx").sig.transform(lambda v: _std(v.to_numpy(float))).to_numpy()
                        ok = np.isfinite(z)
                        g2, z = g2[ok], z[ok]
                        if scheme == "early":
                            seg = np.searchsorted(np.asarray(s.haz_early_starts), g2.start.to_numpy() + 1e-6) - 1
                        else:
                            seg = np.searchsorted(late_cut, g2.start.to_numpy() + 1e-6) - 1
                        segs = np.unique(seg)
                        B = (seg[:, None] == segs[None, :]).astype(float)
                        C = np.column_stack([_std(g2[c].to_numpy(float)) for c in cov]) if cov else np.empty((len(g2), 0))
                        C = np.nan_to_num(C) if cov else C   # constant covariate within site -> 0 column
                        X = np.c_[B, z, C]
                        keepc = np.r_[np.ones(B.shape[1] + 1, bool), np.abs(C).sum(0) > 0] if cov else \
                            np.ones(X.shape[1], bool)
                        X = X[:, keepc]
                        b, conv = logit_fit(X, g2.y.to_numpy(float), s.haz_ridge)
                        r = dict(scheme=scheme, outcome=outcome, rule=rule, kind=kind, model=mname,
                                 region=cfg.region_of(chn), subject=subj, channel=chn, b_sig=b[B.shape[1]],
                                 converged=conv, n_events=int(g2.y.sum()), n_bins=len(g2),
                                 n_trials=g2.drop_duplicates(["ses_idx", "trial"]).shape[0],
                                 n_sessions=g2.ses_idx.nunique())
                        names = [c for c, k in zip(cov, keepc[B.shape[1] + 1:]) if k] if cov else []
                        for c, v in zip(names, b[B.shape[1] + 1:]):
                            r[f"b_{c}"] = v
                        rows.append(r)
    site = pd.DataFrame(rows)
    site = site[site.converged]
    mouse = sites_to_mouse(site, "b_sig", ["scheme", "outcome", "rule", "kind", "model", "region"])
    summ = summarize(mouse, ["scheme", "outcome", "rule", "kind", "model", "region"])
    simple = section3_simple(st, s)
    return dict(site=site, mouse=mouse, summary=summ, counts=pd.DataFrame(cnt), **simple)


def section3_simple(st: dict, s: TrialTestSettings) -> dict:
    """The early dip (``simple_window``, standardised within session) predicting a first other-spout lick in
    [window end, ``simple_exposure_s``) (all; split early / late part), failures with none before the window end;
    logistic per site with pre-cue level, RPE, value difference, time in session, chosen licks and (video) ME."""
    d = _s2_frame(st)
    d = d[d.in_default].copy()
    a, b = s.simple_window
    w = f"{a:g}_{b:g}"
    cens = st["tf"].set_index(["ses_idx", "trial"]).censor_s
    d["censor_s"] = cens.reindex(pd.MultiIndex.from_frame(d[["ses_idx", "trial"]])).to_numpy()
    d = d[(d.anyL >= b - 1e-12) & (d.censor_s >= s.simple_exposure_s)]
    rows, cnt = [], []
    outs = {"any": (b, s.simple_exposure_s), "early_part": (b, s.early_max_s), "late_part": (s.early_max_s,
                                                                                            s.simple_exposure_s)}
    for oname, (lo, hi) in outs.items():
        x = d.copy()
        if oname == "late_part":
            x = x[x.anyL >= s.early_max_s - 1e-12]
        x["y"] = ((x.anyL >= lo - 1e-12) & (x.anyL < hi)).astype(float)
        x["z"] = x.groupby(["ses_idx", "channel"])[f"sig_{w}"].transform(lambda v: _std(v.to_numpy(float)))
        x["lk"], x["me"] = x[f"lk_{w}"], x[f"me_{w}"]
        for reg in s.signals:
            q = x[x.channel.map(cfg.region_of) == reg]
            cnt.append(dict(outcome_window=oname, region=reg, trials=len(q), events=int(q.y.sum()),
                            sessions=q.ses_idx.nunique(), mice=q.subject.nunique()))
        for (subj, chn), g in x.groupby(["subject", "channel"]):
            for mname, cov, video in (("adj", ["precue", "rpe", "q_diff", "trial_frac", "lk"], False),
                                      ("adj_me", ["precue", "rpe", "q_diff", "trial_frac", "lk", "me"], True)):
                g2 = g[g.me_bottom_ok.astype(bool)] if video else g
                g2 = g2[np.isfinite(g2[["z"] + cov].to_numpy(float)).all(1)]
                if g2.y.sum() < s.haz_min_events:
                    continue
                C = np.column_stack([_std(g2[c].to_numpy(float)) for c in cov])
                C = C[:, np.isfinite(C).all(0)]
                X = np.c_[np.ones(len(g2)), g2.z.to_numpy(), C]
                bb, conv = logit_fit(X, g2.y.to_numpy(float), s.haz_ridge)
                if conv:
                    rows.append(dict(outcome_window=oname, model=mname, region=cfg.region_of(chn), subject=subj,
                                     channel=chn, b_sig=bb[1], n_events=int(g2.y.sum()), n_trials=len(g2),
                                     n_sessions=g2.ses_idx.nunique()))
    site = pd.DataFrame(rows)
    mouse = sites_to_mouse(site, "b_sig", ["outcome_window", "model", "region"])
    return dict(simple_site=site, simple_mouse=mouse,
                simple_summary=summarize(mouse, ["outcome_window", "model", "region"]),
                simple_counts=pd.DataFrame(cnt))


# --------------------------------------------------------------------------------------
# section 6: floor
# --------------------------------------------------------------------------------------
def section6(st: dict, s: TrialTestSettings, dips_from: Optional[pd.DataFrame] = None) -> dict:
    """Floor evidence on failure trials without any other-spout lick (default set).

    Per session and channel: dip (``dip_window_s`` mean minus the pre-outcome level) by RPE tercile and its OLS slope
    on RPE; the slope of the post level (dip mean, and the single-trial minimum) on the pre-outcome level (1 =
    additive, 0 = a floor); the single-trial minimum's percentile in the whole session trace and the share below the
    session's 1st / 5th percentile; at early / late regret licks (section 4's R+ trials, default kind), the level
    before the lick, at it and the minimum after it, minus the session's 1st percentile and minus the mean single-trial
    minimum (headroom).
    """
    d = _s2_frame(st)
    d = d[d.in_default & np.isinf(d.anyL)].copy()
    d["dip"] = d.dip_mean - d.preout
    d["region"] = d.channel.map(cfg.region_of)
    pct = st["diptr"].set_index(["ses_idx", "channel"])
    rows = []
    for (ses, chn), g in d.groupby(["ses_idx", "channel"]):
        if (ses, chn) not in pct.index:
            continue
        pr = pct.loc[(ses, chn)]
        r = dict(ses_idx=ses, subject=g.subject.iat[0], channel=chn, region=cfg.region_of(chn), n_trials=len(g),
                 dip=np.nanmean(g.dip), dip_mean_raw=np.nanmean(g.dip_mean), preout=np.nanmean(g.preout),
                 min_raw=np.nanmean(g.min_raw), min_t=np.nanmedian(g.min_t), min_pct_median=np.nanmedian(g.min_pct),
                 share_min_below_p1=np.nanmean(g.min_raw < pr["p1"]), share_min_below_p5=np.nanmean(g.min_raw < pr["p5"]),
                 p1=pr["p1"], p5=pr["p5"], p50=pr["p50"], zmin=pr["zmin"])
        gr = g[np.isfinite(g.rpe) & np.isfinite(g.dip)]
        if len(gr) >= 30:
            t = pd.qcut(gr.rpe.rank(method="first"), 3, labels=False)
            for k in range(3):
                r[f"dip_rpe_t{k + 1}"] = gr.dip[t == k].mean()
                r[f"min_rpe_t{k + 1}"] = gr.min_raw[t == k].mean()
            r["slope_dip_rpe"] = np.polyfit(gr.rpe, gr.dip, 1)[0]
        gp = g[np.isfinite(g.preout) & np.isfinite(g.dip_mean) & np.isfinite(g.min_raw)]
        if len(gp) >= 30:
            r["slope_post_on_pre"] = np.polyfit(gp.preout, gp.dip_mean, 1)[0]
            r["slope_min_on_pre"] = np.polyfit(gp.preout, gp.min_raw, 1)[0]
            t = pd.qcut(gp.preout.rank(method="first"), 3, labels=False)
            for k in range(3):
                r[f"pre_t{k + 1}"] = gp.preout[t == k].mean()
                r[f"post_pre_t{k + 1}"] = gp.dip_mean[t == k].mean()
        rows.append(r)
    ses = pd.DataFrame(rows)
    # headroom at regret licks
    s4 = st["s4"]
    s4 = s4[(s4.kind == "default") & (s4.matching == "full") & _sig(s4.source)].copy()
    s4["cls"] = np.where(s4.L < s.early_max_s, "early", "late")
    s4 = s4.merge(ses[["ses_idx", "channel", "p1", "min_raw"]].rename(columns={"min_raw": "trial_min_mean",
                                                                                "channel": "source"}),
                  on=["ses_idx", "source"])
    s4["channel"] = s4.source
    for c in ("rp_before", "rp_at0", "rp_minafter", "rm_before", "rm_after"):
        s4[f"{c}_above_p1"] = s4[c] - s4.p1
        s4[f"{c}_above_trialmin"] = s4[c] - s4.trial_min_mean
    s4["region"] = s4.channel.map(cfg.region_of)
    hm = []
    for c in [x for x in s4.columns if x.endswith(("_above_p1", "_above_trialmin"))] + ["rp_before", "rp_at0",
                                                                                         "rp_minafter", "p1"]:
        hm.append(trials_to_mouse(s4, c, ["region", "cls"]).assign(quantity=c))
    head = pd.concat(hm, ignore_index=True)
    mcols = [c for c in ses.columns if c not in ("ses_idx", "subject", "channel", "region")]
    sm = []
    for c in mcols:
        q = ses[["subject", "channel", "region", "ses_idx", c]].rename(columns={c: "v"})
        q = q[np.isfinite(q.v.astype(float))]
        site = q.groupby(["region", "subject", "channel"]).v.mean().reset_index()
        m = site.groupby(["region", "subject"]).v.mean().reset_index().rename(columns={"v": "value"})
        sm.append(m.assign(quantity=c))
    mouse = pd.concat(sm, ignore_index=True)
    summ = pd.concat([summarize(mouse, ["region", "quantity"]).assign(table="session"),
                      summarize(head, ["region", "cls", "quantity"]).assign(table="headroom")], ignore_index=True)
    lat = s4.drop_duplicates(["ses_idx", "trial"]).groupby(["region", "cls"]).L.agg(["mean", "median", "size"]) \
        .reset_index()
    return dict(session=ses, mouse=mouse, headroom_mouse=head, summary=summ, lick_latency=lat,
                trial_min_pct=d[["region", "subject", "channel", "ses_idx", "min_pct", "min_raw", "min_t", "preout",
                                 "dip_mean", "rpe"]])


# --------------------------------------------------------------------------------------
# section 4: second omission
# --------------------------------------------------------------------------------------
def section4(st: dict, s: TrialTestSettings) -> dict:
    """R+ minus matched R- (after and before windows) per kind and class; split by the tercile (within mouse, over the
    R+ trials of the class) of the other spout's model value (``q_other``, matching ``full_q``) and of its reward
    recency (``other_recency``, matching ``full_h``; fewer trials since it paid = higher value), and by the number of
    other-spout licks in [L, L + 1 s) (1, 2, 3+; matching ``full``). Per-mouse high-minus-low contrasts."""
    tf = st["tf"][["ses_idx", "trial", "q_other", "other_recency"]]
    d = st["s4"].merge(tf, on=["ses_idx", "trial"])
    d["cls"] = np.where(d.L < s.early_max_s, "early", "late")
    for wn, _, _ in s.windows:
        d[f"d_{wn}"] = d[f"rp_{wn}"] - d[f"rm_{wn}"]
    d["source_kind"] = np.where(_sig(d.source), "signal", d.source)
    d["nfol"] = np.minimum(d.n_follow, 3).astype(int)
    mice, con = [], []
    for reg in s.signals:
        x = _region_rows(d, st, reg)
        # overall (section 0 windows; R- matched on RPE tercile, previous outcome, session third)
        for wn, _, _ in s.windows:
            m = trials_to_mouse(x, f"d_{wn}", ["kind", "matching", "cls", "source_kind"])
            mice.append(m.assign(region=reg, split="all", level="all", window=wn))
        for split, col, mt in (("q_other", "q_other", "full_q"), ("other_recency", "other_recency", "full_h"),
                               ("n_follow", "nfol", "full")):
            y = x[x.matching == mt].copy()
            if split != "n_follow":
                # terciles within mouse x kind x class over the R+ trials (one row per trial)
                key = y.drop_duplicates(["ses_idx", "trial", "kind"])[["subject", "ses_idx", "trial", "kind", "cls",
                                                                      col]]
                key = key[np.isfinite(key[col])]
                v = key[col] if split == "q_other" else -key[col]     # high level = higher value of the other spout
                key["level"] = key.assign(v=v).groupby(["subject", "kind", "cls"]).v.transform(
                    lambda t: pd.qcut(t.rank(method="first"), s.q_bins, labels=False)) + 1
                y = y.merge(key[["ses_idx", "trial", "kind", "level"]], on=["ses_idx", "trial", "kind"])
            else:
                y["level"] = y.nfol
            for wn in ("after", "before"):
                m = trials_to_mouse(y, f"d_{wn}", ["kind", "matching", "cls", "source_kind", "level"])
                mice.append(m.assign(region=reg, split=split, window=wn))
                p = m.pivot_table(index=["kind", "cls", "source_kind", "subject"], columns="level", values="value")
                hi, lo = (3, 1)
                if hi in p and lo in p:
                    for (kind, cls, sk), gp in (p[hi] - p[lo]).groupby(level=[0, 1, 2]):
                        con.append(dict(region=reg, split=split, window=wn, kind=kind, cls=cls, source_kind=sk,
                                        contrast=f"level {hi} - level {lo}", **mouse_test(gp.to_numpy(), s.ci)))
    mouse = pd.concat(mice, ignore_index=True)
    mouse["level"] = mouse["level"].astype(str)
    summ = summarize(mouse, ["region", "split", "window", "kind", "matching", "cls", "source_kind", "level"])
    pairs = d[d.source_kind == "signal"].drop_duplicates(["ses_idx", "trial", "kind", "matching"]) \
        .groupby(["kind", "matching", "cls"]).agg(rplus=("trial", "size"), with_match=("n_cand", lambda v: int((v > 0).sum()))) \
        .reset_index()
    return dict(mouse=mouse, summary=summ, contrasts=pd.DataFrame(con), pairs=pairs)


# --------------------------------------------------------------------------------------
# run
# --------------------------------------------------------------------------------------
def _mouse_trace_table(tr: pd.DataFrame, st: dict, s: TrialTestSettings, keys: Sequence[str],
                       with_lat: bool = False) -> pd.DataFrame:
    """Session-mean traces -> site -> mouse per region and ``keys``; ``n_events`` counted once per session (every
    channel of a session has the same trials); optionally the event-weighted mean latency ``mean_L``."""
    rows = []
    for reg in s.signals:
        d = _region_rows(tr, st, reg)
        if d.empty:
            continue
        d["source_kind"] = np.where(_sig(d.source), "signal", d.source)
        for key, gg in d.groupby(list(keys) + ["source_kind", "subject"]):
            site = [_nanmean0(np.stack(x.trace.to_numpy()))[0] for _, x in gg.groupby("channel")]
            one = gg.drop_duplicates("ses_idx")
            r = dict(zip(list(keys) + ["source_kind", "subject"], key), region=reg,
                     trace=_nanmean0(np.stack(site))[0], n_sessions=gg.ses_idx.nunique(),
                     n_sites=gg.channel.nunique(), n_events=int(one.n_events.sum()))
            if with_lat:
                r["mean_L"] = float(np.average(one.mean_L, weights=one.n_events))
            rows.append(r)
    return pd.DataFrame(rows)


def sectionA(st: dict, s: TrialTestSettings) -> dict:
    """Section A: early regret licks, locked to the lick or to the outcome?

    Returns dict: ``mouse_traces`` (region, kind, bin, align, source_kind, which, subject, trace, n_events, mean_L),
    ``extremes`` (per mouse x bin: time and value of the minimum and maximum of the choice-aligned difference in
    ``a_extreme_window_s``), ``slopes`` (per mouse: slope of those times on the bin's mean latency over the main bins),
    ``slope_summary`` (mean, interval, Wilcoxon against 0 and against 1), ``alignment`` (per mouse: mean squared
    deviation between the bins' difference traces aligned to the choice and to the lick) and its summary, ``counts``.
    """
    lc, ll = _lags(*s.a_choice_lags_s, s.fs), _lags(*s.a_lick_lags_s, s.fs)
    A = st["Atr"]
    mtr = _mouse_trace_table(A, st, s, ["kind", "bin", "aligned_to", "which"], with_lat=True)
    d = mtr[(mtr.which == "diff") & (mtr.aligned_to == "choice")]
    w = (lc >= s.a_extreme_window_s[0] - 1e-9) & (lc <= s.a_extreme_window_s[1] + 1e-9)
    ext = []
    for r in d.itertuples():
        x = np.where(w, r.trace, np.nan)
        if not np.isfinite(x).any():
            continue
        i, j = np.nanargmin(x), np.nanargmax(x)
        ext.append(dict(region=r.region, kind=r.kind, bin=r.bin, source_kind=r.source_kind, subject=r.subject,
                        n_events=r.n_events, mean_L=r.mean_L, t_min=lc[i], v_min=x[i], t_max=lc[j], v_max=x[j],
                        enough=r.n_events >= s.a_min_trials))
    ext = pd.DataFrame(ext)
    slopes = []
    for key, g in ext[ext.enough & ext.bin.isin(s.a_main_bins)].groupby(["region", "kind", "source_kind", "subject"]):
        if len(g) < 3:
            continue
        r = dict(zip(["region", "kind", "source_kind", "subject"], key), n_bins=len(g), n_events=int(g.n_events.sum()))
        for q in ("t_min", "t_max", "v_min", "v_max"):
            r[f"slope_{q}"] = np.polyfit(g.mean_L.to_numpy(), g[q].to_numpy(), 1)[0]
        slopes.append(r)
    slopes = pd.DataFrame(slopes)
    ss = []
    for key, g in slopes.groupby(["region", "kind", "source_kind"]):
        for q in ("t_min", "t_max", "v_min", "v_max"):
            v = g[f"slope_{q}"].to_numpy()
            r0 = mouse_test(v, s.ci)
            r1 = mouse_test(v - 1.0, s.ci)
            ss.append(dict(zip(["region", "kind", "source_kind"], key), quantity=f"slope_{q}", **r0,
                           p_vs1=r1["p"] if q.startswith("t_") else np.nan,
                           n_below1=r1["n_neg"] if q.startswith("t_") else np.nan))
    # alignment comparison: mean squared deviation between the main bins' difference traces
    wc = (lc >= s.a_msd_choice_window_s[0] - 1e-9) & (lc < s.a_msd_choice_window_s[1] - 1e-9)
    wl = (ll >= s.a_msd_lick_window_s[0] - 1e-9) & (ll < s.a_msd_lick_window_s[1] - 1e-9)
    al = []
    dd = mtr[(mtr.which == "diff") & mtr.bin.isin(s.a_main_bins) & (mtr.n_events >= s.a_min_trials)]
    for key, g in dd.groupby(["region", "kind", "source_kind", "subject"]):
        gc, gl = g[g.aligned_to == "choice"], g[g.aligned_to == "lick"]
        common = sorted(set(gc.bin) & set(gl.bin))
        if len(common) < 2:
            continue
        Xc = np.stack([gc[gc.bin == b].trace.iat[0][wc] for b in common])
        Xl = np.stack([gl[gl.bin == b].trace.iat[0][wl] for b in common])
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            msd_c = float(np.nanmean(np.nanvar(Xc, axis=0)))
            msd_l = float(np.nanmean(np.nanvar(Xl, axis=0)))
        al.append(dict(zip(["region", "kind", "source_kind", "subject"], key), n_bins=len(common), msd_choice=msd_c,
                       msd_lick=msd_l, value=msd_c - msd_l))
    al = pd.DataFrame(al)
    al_sum = summarize(al, ["region", "kind", "source_kind"]) if len(al) else pd.DataFrame()
    if len(al_sum):
        al_sum = al_sum.rename(columns={"mean": "mean_msd_choice_minus_lick", "n_neg": "n_mice_choice_better"})
        m = al.groupby(["region", "kind", "source_kind"])[["msd_choice", "msd_lick"]].mean().reset_index()
        al_sum = al_sum.merge(m, on=["region", "kind", "source_kind"])
    # counts per bin (choice-aligned diff rows, signal)
    cnt = []
    for reg in s.signals:
        x = _region_rows(A[(A.which == "diff") & (A.aligned_to == "choice")], st, reg)
        x = x[_sig(x.source)]
        for (kind, b), g in x.groupby(["kind", "bin"]):
            one = g.drop_duplicates("ses_idx")
            e = ext[(ext.region == reg) & (ext.kind == kind) & (ext.bin == b) & (ext.source_kind == "signal")]
            cnt.append(dict(region=reg, kind=kind, bin=b, lo=s.a_lat_edges[b], hi=s.a_lat_edges[b + 1],
                            trials=int(one.n_events.sum()), sessions=g.ses_idx.nunique(),
                            sites=g.drop_duplicates(["subject", "channel"]).shape[0], mice=g.subject.nunique(),
                            mice_enough=int(e.enough.sum()), mean_L=float(np.average(one.mean_L, weights=one.n_events))))
    ext_sum = summarize(ext[ext.enough].melt(id_vars=["region", "kind", "bin", "source_kind", "subject"],
                                             value_vars=["t_min", "v_min", "t_max", "v_max", "mean_L"],
                                             var_name="quantity"), ["region", "kind", "bin", "source_kind", "quantity"])
    return dict(lags_choice=lc, lags_lick=ll, mouse_traces=mtr, extremes=ext, extremes_summary=ext_sum,
                slopes=slopes, slope_summary=pd.DataFrame(ss), alignment=al, alignment_summary=al_sum,
                counts=pd.DataFrame(cnt))


B_LICK = ("lk01", "lk03", "none1", "bout_end")
B_SIG = ("peak05", "peak1", "mean01", "lick_before", "lick_after")


def sectionB(st: dict, s: TrialTestSettings) -> dict:
    """Section B: early other-spout licks after a success against matched rewarded trials (``full``; ``full_lk`` also
    matched on chosen-spout licks before the lick). Per mouse: R+, R- and R+ - R- of the lick measures (from the
    ``lick_chosen`` rows) and of the signal / ME measures; latency distribution and the share inside a drinking train
    (overall and per mouse); mouse traces."""
    ev = st["Bev"]
    rows, lat = [], []
    for reg in s.signals:
        e = _region_rows(ev, st, reg)
        for q in B_LICK + B_SIG:
            e[f"d_{q}"] = e[f"rp_{q}"] - e[f"rm_{q}"]
        for sk in ("signal", "ME", "lick_chosen"):
            es = e[_sig(e.source)] if sk == "signal" else e[e.source == sk]
            qs = B_LICK if sk == "lick_chosen" else B_SIG
            for q in qs:
                for part in ("rp", "rm", "d"):
                    m = trials_to_mouse(es, f"{part}_{q}", ["kind", "matching"])
                    rows.append(m.assign(region=reg, source_kind=sk, quantity=q, part=part))
        one = e[e.source == "lick_chosen"].drop_duplicates(["ses_idx", "trial", "kind", "matching"])
        one = one[one.matching == "full"]
        for kind, g in one.groupby("kind"):
            q = np.quantile(g.L, [0.1, 0.25, 0.5, 0.75, 0.9])
            pm = g.groupby("subject").agg(inside=("inside_train", "mean"), single=("multi", lambda v: 1 - v.mean()),
                                          n=("trial", "size"))
            lat.append(dict(region=reg, kind=kind, trials=len(g), sessions=g.ses_idx.nunique(),
                            mice=g.subject.nunique(), trials_matched=int((g.n_cand > 0).sum()),
                            L_q10=q[0], L_q25=q[1], L_q50=q[2], L_q75=q[3], L_q90=q[4],
                            share_inside_train=g.inside_train.mean(), share_single=1 - g.multi.mean(),
                            inside_train_mouse_mean=pm.inside.mean(), single_mouse_mean=pm.single.mean(),
                            share_lat_below_0p2=float((g.L < 0.2).mean())))
        for mt in ("full_lk",):
            o2 = e[(e.source == "lick_chosen") & (e.matching == mt)].drop_duplicates(["ses_idx", "trial", "kind"])
            for kind, g in o2.groupby("kind"):
                lat.append(dict(region=reg, kind=kind, matching=mt, trials=len(g), trials_matched=int((g.n_cand > 0).sum()),
                                sessions=g.ses_idx.nunique(), mice=g.subject.nunique()))
    mouse = pd.concat(rows, ignore_index=True)
    summ = summarize(mouse, ["region", "kind", "matching", "source_kind", "quantity", "part"])
    mtr = _mouse_trace_table(st["Btr"], st, s, ["kind", "matching", "aligned_to", "which"])
    return dict(mouse=mouse, summary=summ, latency=pd.DataFrame(lat), mouse_traces=mtr,
                lags_choice=_lags(*s.a_choice_lags_s, s.fs), lags_lick=_lags(*s.a_lick_lags_s, s.fs))


def sectionD(st: dict, s: TrialTestSettings, t5: dict) -> pd.DataFrame:
    """NE (and DA) and movement, one table: raw and ME-adjusted values for (a) late other-spout bout starts after
    failure and other minus chosen (section 5, windows 0.4-0.7 s and 0-1 s; adjustment = intercept of a per-site OLS of
    the event's signal difference on its ME difference over 0-1 s, sessions with video), and (b) regret minus matched
    no-regret trials, after window 0 to +1 s, early and late (section 4 pairs, ``full`` matching; same adjustment)."""
    rows = []
    summ, con = t5["summary"], t5["contrasts"]
    for reg in s.signals:
        for q, wname in (("d_trough", "0.4-0.7 s"), ("d_after", "0-1 s")):
            for typ in ("fail_other", "fail_other_min2"):
                r = summ[(summ.region == reg) & (summ.type == typ) & (summ.matching == "full") & (summ.quantity == q)
                         & (summ.source_kind == "signal")]
                for meas, lab in (("window", "raw"), ("ME_adjusted", "ME-adjusted")):
                    x = r[r.measure == meas]
                    if len(x):
                        rows.append(dict(region=reg, comparison=f"bout start, other spout after failure ({typ})",
                                         window=wname, version=lab, **x.iloc[0][["n_mice", "mean", "ci_lo", "ci_hi", "p",
                                                                                   "n_neg", "n_trials"]].to_dict()))
            for a in ("fail_other", "fail_other_min2"):
                c = con[(con.region == reg) & (con.matching == "full") & (con.quantity == q)
                        & (con.contrast == f"{a} - fail_chosen") & (con.source_kind == "signal")]
                for meas, lab in (("window", "raw"), ("ME_adjusted", "ME-adjusted")):
                    x = c[c.measure == meas]
                    if len(x):
                        rows.append(dict(region=reg, comparison=f"bout start, {a} minus chosen spout after failure",
                                         window=wname, version=lab, **x.iloc[0][["n_mice", "mean", "ci_lo", "ci_hi",
                                                                                   "p", "n_neg"]].to_dict()))
    # regret minus matched no-regret (section 4 rows)
    d = st["s4"][st["s4"].matching == "full"].copy()
    d["cls"] = np.where(d.L < s.early_max_s, "early", "late")
    d["d_after"] = d.rp_after - d.rm_after
    for reg in s.signals:
        x = _region_rows(d, st, reg)
        sig = x[_sig(x.source)]
        me = x[x.source == "ME"][["ses_idx", "trial", "kind", "d_after"]].rename(columns={"d_after": "dme"})
        j = sig.merge(me, on=["ses_idx", "trial", "kind"])
        for (kind, cls), g in sig.groupby(["kind", "cls"]):
            if kind not in ("default", "min2"):
                continue
            m = trials_to_mouse(g, "d_after", [])
            rows.append(dict(region=reg, comparison=f"regret minus matched no-regret, {cls}, {kind}", window="0-1 s",
                             version="raw", **{k: v for k, v in mouse_test(m.value.to_numpy(), s.ci).items()},
                             n_trials=int(m.n_trials.sum())))
            jj = j[(j.kind == kind) & (j.cls == cls)]
            jv = trials_to_mouse(jj, "d_after", [])
            rows.append(dict(region=reg, comparison=f"regret minus matched no-regret, {cls}, {kind}", window="0-1 s",
                             version="raw, video sessions", **mouse_test(jv.value.to_numpy(), s.ci),
                             n_trials=int(jv.n_trials.sum())))
            site = []
            for (subj, chn), gs in jj.groupby(["subject", "channel"]):
                gs = gs[np.isfinite(gs[["d_after", "dme"]]).all(1)]
                if len(gs) < 10:
                    continue
                b = np.linalg.lstsq(np.c_[np.ones(len(gs)), gs.dme.to_numpy()], gs.d_after.to_numpy(), rcond=None)[0]
                site.append(dict(subject=subj, channel=chn, value=b[0], n_trials=len(gs)))
            if site:
                sm = sites_to_mouse(pd.DataFrame(site), "value", [])
                rows.append(dict(region=reg, comparison=f"regret minus matched no-regret, {cls}, {kind}",
                                 window="0-1 s", version="ME-adjusted", **mouse_test(sm.value.to_numpy(), s.ci),
                                 n_trials=int(sm.n_trials.sum())))
    return pd.DataFrame(rows)


def counts_table(st: dict, s: TrialTestSettings) -> pd.DataFrame:
    """n at the shared filters: trial sets, sites, sessions processed, events by kind and class."""
    tf = st["tf"]
    rows = []

    def add(step, d, region="all"):
        rows.append(dict(region=region, step=step, sessions=d.ses_idx.nunique(), mice=d.subject.nunique(),
                         trials=len(d)))
    for rule, col in (("default", "in_default"), ("sens (auto water back)", "in_sens")):
        for oc in ("failure", "success"):
            add(f"{oc}, {rule} set", tf[tf[col] & (tf.outcome == oc)])
    f = tf[tf.in_default & (tf.outcome == "failure")]
    add("failure, model latents present (not poor fit)", f[np.isfinite(f.rpe)])
    add("failure, usable bottom-camera ME", f[f.me_bottom_ok.astype(bool)])
    for kind in KINDS:
        L = f[f"L_{kind}"]
        add(f"failure with {kind} event, early (< {s.early_max_s:g} s)", f[L < s.early_max_s])
        add(f"failure with {kind} event, late", f[L >= s.early_max_s])
    for r in st["site_counts"].itertuples():
        rows.append(dict(region=r.region, step=r.step + f" (sites {r.sites})", sessions=r.sessions, mice=r.mice,
                         trials=np.nan))
    for reg in s.signals:
        ps = _region_sessions(st, reg)
        add("failure, default set, sessions with a kept site", f[f.ses_idx.isin(ps)], reg)
    return pd.DataFrame(rows)


def run(s: TrialTestSettings = TrialTestSettings(), st: Optional[dict] = None, out_dir: str = OUT_DIR) -> dict:
    """Every section's tables (no plotting)."""
    st = extract(s, out_dir) if st is None else st
    out = dict(counts=counts_table(st, s))
    for name, fn in (("s5", section5), ("s2", section2), ("s3", section3), ("s6", section6), ("s4", section4)):
        t0 = time.time()
        out[name] = fn(st, s)
        print(f"{name} done in {time.time() - t0:.0f} s", flush=True)
    out["sA"] = sectionA(st, s)
    out["sB"] = sectionB(st, s)
    out["sD"] = dict(table=sectionD(st, s, out["s5"]))
    print("A, B, D done", flush=True)
    return out


# --------------------------------------------------------------------------------------
# plots
# --------------------------------------------------------------------------------------
def _ax(ax, figsize=(5, 4)):
    import matplotlib.pyplot as plt
    if ax is None:
        _, ax = plt.subplots(figsize=figsize)
    return ax


def _band(ax, x, M, color, label, lw=1.4, alpha=0.2):
    m, se, n = sst.mean_sem(M, axis=0)
    ax.plot(x, m, color=color, lw=lw, label=label)
    ax.fill_between(x, m - se, m + se, color=color, alpha=alpha, lw=0)


TYPE_COLOR = {"fail_other": "#009E73", "fail_chosen": "#7f7f7f", "succ_other": "#CC79A7", "succ_chosen": "#E69F00",
              "fail_other_first": "#0072B2", "fail_other_3s": "#56B4E9", "fail_chosen_3s": "#000000",
              "fail_other_min2": "#009E73", "succ_other_min2": "#CC79A7"}
TYPE_LABEL = {"fail_other": "other spout, after failure", "fail_chosen": "chosen spout, after failure",
              "succ_other": "other spout, after success", "succ_chosen": "chosen spout, after success",
              "fail_other_first": "first other-spout lick, failure", "fail_other_3s": "other, failure, >= 3 s",
              "fail_chosen_3s": "chosen, failure, >= 3 s", "fail_other_min2": "other spout, failure, 2+ licks",
              "succ_other_min2": "other spout, success, 2+ licks"}


def plot_s5_traces(t5: dict, matching: str = "full", types=MAIN_BOUT_TYPES, fig=None):
    """Lick-aligned bout-start minus pseudo-event, mouse mean +- SEM, per signal and source, the four types."""
    import matplotlib.pyplot as plt
    mt = t5["mouse_traces"]
    lags = t5["lags"]
    panels = [("latNAcc", "signal", "DA latNAcc (z)"), ("PL", "signal", "NE PL (z)"), ("latNAcc", "ME", "ME (floor/SD)"),
              ("latNAcc", "lick_chosen", "chosen-spout licks (Hz)"), ("latNAcc", "lick_other", "other-spout licks (Hz)")]
    fig, axs = plt.subplots(2, len(panels), figsize=(4.2 * len(panels), 7.5), squeeze=False)
    for j, (reg, sk, lab) in enumerate(panels):
        for row, kinds in ((0, ("diff",)), (1, ("R+", "R-"))):
            ax = axs[row, j]
            for typ in types:
                for kind in kinds:
                    g = mt[(mt.region == reg) & (mt.source_kind == sk) & (mt.type == typ) & (mt.matching == matching)
                           & (mt.kind == kind)]
                    if g.empty:
                        continue
                    nev = int(g.n_events.sum())
                    _band(ax, lags, np.stack(g.trace.to_numpy()), TYPE_COLOR[typ],
                          f"{TYPE_LABEL[typ]} ({g.subject.nunique()} mice, {nev} ev)" if kind != "R-" else None,
                          lw=1.3 if kind != "R-" else 0.9, alpha=0.15)
                    if kind == "R-":
                        ax.lines[-1].set_linestyle("--")
            ax.axvline(0, color="k", lw=0.6)
            if row == 0:
                ax.axhline(0, color="k", lw=0.6)
                ax.axvspan(*TrialTestSettings().trough_window_s, color="0.85", zorder=0)
            ax.set_xlabel("time from bout-start lick (s)")
            ax.set_ylabel(("difference: " if row == 0 else "") + lab)
            ax.set_title(f"{SIGNAL_NAME.get(reg, reg) if sk == 'signal' else sk}: "
                         + ("bout start minus pseudo-event" if row == 0 else "bout start (solid), pseudo (dashed)"),
                         fontsize=9)
    axs[0, 0].legend(fontsize=6.5, loc="lower left")
    fig.suptitle(f"Bout starts between trials vs matched pseudo-events (matching: {matching}); grey band = fixed "
                 f"trough window", fontsize=11)
    fig.tight_layout()
    return fig


def plot_s5_trough(t5: dict, matching: str = "full", fig=None):
    """Per mouse: trough depth and time (mouse-trace minimum in the search range), fixed-window value and its
    ME-adjusted version, for each type and signal."""
    import matplotlib.pyplot as plt
    tm, win, adj = t5["trough_mouse"], t5["window_mouse"], t5["adj_mouse"]
    fig, axs = plt.subplots(2, 3, figsize=(14, 7.5))
    for i, reg in enumerate(("latNAcc", "PL")):
        col = sty.region_color[reg]
        for j, (title, getter) in enumerate((
                ("trough depth (min of mouse diff trace, 0.2-1 s), z",
                 lambda typ: tm[(tm.region == reg) & (tm.type == typ) & (tm.matching == matching)
                                & (tm.source_kind == "signal")][["subject", "trough"]].rename(columns={"trough": "v"})),
                ("fixed window 0.4-0.7 s, z (grey: ME-adjusted)",
                 lambda typ: win[(win.region == reg) & (win.type == typ) & (win.matching == matching)
                                 & (win.source_kind == "signal") & (win.quantity == "d_trough")][["subject", "value"]]
                 .rename(columns={"value": "v"})),
                ("trough time (s from the lick)",
                 lambda typ: tm[(tm.region == reg) & (tm.type == typ) & (tm.matching == matching)
                                & (tm.source_kind == "signal")][["subject", "trough_t"]].rename(columns={"trough_t": "v"})))):
            ax = axs[i, j]
            types = list(MAIN_BOUT_TYPES) + ["fail_other_3s", "fail_chosen_3s"]
            for k, typ in enumerate(types):
                v = getter(typ)
                if v.empty:
                    continue
                x = k + np.linspace(-0.15, 0.15, len(v))
                ax.plot(x, v.v, "o", ms=3.5, color=TYPE_COLOR[typ], alpha=0.8)
                ax.errorbar(k + 0.3, v.v.mean(), yerr=sst.mean_sem(v.v.to_numpy())[1], fmt="s", color="k", ms=4)
                if j == 1 and len(adj):
                    a = adj[(adj.region == reg) & (adj.type == typ) & (adj.matching == matching)
                            & (adj.quantity == "d_trough")]
                    if len(a):
                        ax.errorbar(k + 0.42, a.value.mean(), yerr=sst.mean_sem(a.value.to_numpy())[1], fmt="D",
                                    color="0.55", ms=4)
            ax.axhline(0, color="k", lw=0.6)
            ax.set_xticks(range(len(types)))
            ax.set_xticklabels([TYPE_LABEL[t].replace(", ", "\n") for t in types], fontsize=6.5)
            ax.set_title(f"{SIGNAL_NAME[reg]}: {title}", fontsize=9, color=col)
    fig.suptitle("Post-lick trough per mouse, by bout-start type (dots = mice; square = mean +- SEM)", fontsize=11)
    fig.tight_layout()
    return fig


def _dots(ax, mouse: pd.DataFrame, cats: List[Tuple[str, dict]], color, value="value"):
    """Mouse dots and mean +- SEM for each category (label, filter dict)."""
    for k, (lab, flt) in enumerate(cats):
        g = mouse
        for c, v in flt.items():
            g = g[g[c] == v]
        vv = g[value].to_numpy(float)
        vv = vv[np.isfinite(vv)]
        if not len(vv):
            continue
        ax.plot(k + np.linspace(-0.15, 0.15, len(vv)), vv, "o", ms=3.2, color=color, alpha=0.6)
        m, se, _ = sst.mean_sem(vv)
        ax.errorbar(k + 0.3, m, yerr=se, fmt="s", color="k", ms=4)
        ax.text(k, ax.get_ylim()[1] if False else np.nanmax(vv), f"{(vv < 0).sum()}/{len(vv)}", fontsize=6,
                ha="center", va="bottom")
    ax.axhline(0, color="k", lw=0.6)
    ax.set_xticks(range(len(cats)))
    ax.set_xticklabels([c[0] for c in cats], fontsize=6.5, rotation=30, ha="right")


def plot_s2(t2: dict, fig=None):
    """Section 2: indicator coefficients ("an early / late regret lick follows") per mouse, by window and model."""
    import matplotlib.pyplot as plt
    m = t2["mouse"]
    fig, axs = plt.subplots(2, 3, figsize=(15, 8))
    for i, reg in enumerate(("latNAcc", "PL")):
        for j, kind in enumerate(KINDS):
            ax = axs[i, j]
            cats = []
            for w in [f"{a:g}_{b:g}" for a, b in TrialTestSettings().s2_windows]:
                for term in ("fe", "fl"):
                    for model in ("raw", "model", "model_move"):
                        cats.append((f"{w} {'early' if term == 'fe' else 'late'} {model}",
                                     dict(region=reg, kind=kind, rule="default", window=w, term=term, model=model)))
            cats = [c for c in cats if len(m[(m.region == reg) & (m.kind == kind) & (m.window == c[1]["window"])
                                            & (m.term == c[1]["term"]) & (m.model == c[1]["model"])])]
            _dots(ax, m, cats, sty.region_color[reg])
            ax.set_ylabel("coefficient of 'regret lick follows' (z)")
            ax.set_title(f"{SIGNAL_NAME[reg]}, {kind}: window mean before any other-spout lick", fontsize=9)
    fig.suptitle("Is the failure response before a regret lick lower than the model predicts? (dots = mice; "
                 "label: window s, class, model)", fontsize=11)
    fig.tight_layout()
    return fig


def plot_s3(t3: dict, fig=None):
    """Section 3: the signal's hazard coefficient per mouse."""
    import matplotlib.pyplot as plt
    m = t3["mouse"]
    sm = t3["simple_mouse"]
    fig, axs = plt.subplots(2, 2, figsize=(15, 8), gridspec_kw=dict(width_ratios=[3, 1]))
    for i, reg in enumerate(("latNAcc", "PL")):
        cats = []
        for scheme in ("early", "late"):
            for outcome in ("failure", "success"):
                for kind in ("default", "multi", "single"):
                    for model in ("sig_only", "full", "full_me"):
                        flt = dict(region=reg, scheme=scheme, outcome=outcome, kind=kind, model=model, rule="default")
                        g = m
                        for c, v in flt.items():
                            g = g[g[c] == v]
                        if len(g):
                            cats.append((f"{scheme} {outcome[:4]} {kind} {model}", flt))
        _dots(axs[i, 0], m, cats, sty.region_color[reg])
        axs[i, 0].set_ylabel("log-odds per SD of the signal\n(before the bin)")
        axs[i, 0].set_title(f"{SIGNAL_NAME[reg]}: hazard of a first other-spout lick (negative = lower signal, more "
                            "licks)", fontsize=9)
        cats = [(f"{o} {mm}", dict(region=reg, outcome_window=o, model=mm)) for o in ("any", "early_part", "late_part")
                for mm in ("adj", "adj_me")]
        _dots(axs[i, 1], sm, cats, sty.region_color[reg])
        axs[i, 1].set_title("simple: dip 0.2-0.7 s -> lick 0.7-5 s", fontsize=9)
    fig.tight_layout()
    return fig


def plot_s6(t6: dict, diptr: pd.DataFrame, s: TrialTestSettings, fig=None):
    """Section 6: dip by RPE tercile, minima vs the session floor, post vs pre level, headroom at the licks."""
    import matplotlib.pyplot as plt
    fig, axs = plt.subplots(2, 4, figsize=(18, 8))
    ses, head, tmp = t6["session"], t6["headroom_mouse"], t6["trial_min_pct"]
    lags = _lags(*s.outcome_lags_s, s.fs)
    for i, reg in enumerate(("latNAcc", "PL")):
        col = sty.region_color[reg]
        q = ses[ses.region == reg]
        mm = q.groupby("subject")[[f"dip_rpe_t{k}" for k in (1, 2, 3)]].mean()
        ax = axs[i, 0]
        for _, r in mm.iterrows():
            ax.plot([1, 2, 3], r.to_numpy(), "-", color=col, alpha=0.35, lw=0.8)
        ax.plot([1, 2, 3], mm.mean().to_numpy(), "s-", color="k")
        ax.set_xticks([1, 2, 3]); ax.set_xticklabels(["most neg. RPE", "mid", "least neg."])
        ax.set_ylabel(f"dip {s.dip_window_s[0]:g}-{s.dip_window_s[1]:g} s minus pre-outcome (z)")
        ax.set_title(f"{SIGNAL_NAME[reg]}: dip by RPE tercile ({len(mm)} mice)", fontsize=9)
        ax = axs[i, 1]
        tq = tmp[tmp.region == reg]
        ax.hist(tq.min_pct.dropna(), bins=np.linspace(0, 100, 51), color=col, alpha=0.7)
        ax.set_xlabel("single-trial minimum (0.2-2 s): percentile in the session trace")
        ax.set_ylabel("failure trials")
        ax.set_title(f"median {np.nanmedian(tq.min_pct):.1f}; below session p1: "
                     f"{np.nanmean(q.share_min_below_p1) * 100:.1f} % (session mean)", fontsize=9)
        ax = axs[i, 2]
        mm = q.groupby("subject")[[f"pre_t{k}" for k in (1, 2, 3)] + [f"post_pre_t{k}" for k in (1, 2, 3)]].mean()
        for _, r in mm.iterrows():
            ax.plot(r[[f"pre_t{k}" for k in (1, 2, 3)]].to_numpy(), r[[f"post_pre_t{k}" for k in (1, 2, 3)]].to_numpy(),
                    "o-", color=col, alpha=0.4, ms=3)
        lim = [np.nanmin(mm.to_numpy()), np.nanmax(mm.to_numpy())]
        ax.plot(lim, lim, "k:", lw=0.8)
        ax.set_xlabel("pre-outcome level (tercile mean, z)")
        ax.set_ylabel("dip-window mean (z)")
        ax.set_title(f"post vs pre level (slope {np.nanmean(q.groupby('subject').slope_post_on_pre.mean()):.2f}; "
                     "1 = additive)", fontsize=9)
        ax = axs[i, 3]
        dt = diptr[diptr.channel.map(cfg.region_of) == reg]
        per_m = []
        for subj, g in dt.groupby("subject"):
            per_m.append(_nanmean0(np.stack(g.trace.to_numpy()))[0])
        _band(ax, lags, np.stack(per_m), col, "failures, no other-spout lick")
        ax.axhline(dt.p1.mean(), color="k", ls="--", lw=0.8, label="session 1st percentile (mean)")
        h = head[(head.region == reg)]
        for cls, mk in (("early", "v"), ("late", "^")):
            v = h[(h.cls == cls) & (h.quantity == "rp_before")].value
            lt = t6["lick_latency"]
            xl = lt[(lt.region == reg) & (lt.cls == cls)]["median"]
            ax.plot([float(xl.iloc[0]) if len(xl) else np.nan], [v.mean()], mk, color="k", ms=7,
                    label=f"0.5 s before {cls} regret licks (at their median latency)")
        ax.set_xlabel("time from the choice lick (s)")
        ax.set_ylabel("z")
        ax.legend(fontsize=6.5)
        ax.set_title("outcome-aligned trace and the floor", fontsize=9)
    fig.tight_layout()
    return fig


def plot_s4(t4: dict, fig=None):
    """Section 4: after-window R+ minus R- by the other spout's value tercile, its reward recency and the number of
    other-spout licks; per mouse."""
    import matplotlib.pyplot as plt
    m = t4["mouse"]
    fig, axs = plt.subplots(2, 3, figsize=(15, 8))
    for i, reg in enumerate(("latNAcc", "PL")):
        for j, (split, mt, xl) in enumerate((("q_other", "full_q", "Q_other tercile (1 low, 3 high)"),
                                             ("other_recency", "full_h", "other-spout reward recency tercile (3 = recent)"),
                                             ("n_follow", "full", "other-spout licks in [L, L+1 s) (3 = 3+)"))):
            ax = axs[i, j]
            for cls, ls in (("early", "-"), ("late", "--")):
                for kind, colr in (("default", sty.region_color[reg]), ("min2", "#555555")):
                    g = m[(m.region == reg) & (m.split == split) & (m.window == "after") & (m.kind == kind)
                          & (m.matching == mt) & (m.cls == cls) & (m.source_kind == "signal")]
                    if g.empty:
                        continue
                    p = g.pivot_table(index="subject", columns="level", values="value")
                    mu, se, _ = sst.mean_sem(p.to_numpy())
                    x = np.array([float(c) for c in p.columns])
                    ax.errorbar(x + (0.05 if kind == "min2" else 0), mu, yerr=se, fmt="o" + ls, color=colr,
                                label=f"{cls}, {kind} ({len(p)} mice)", ms=4, capsize=2)
            ax.axhline(0, color="k", lw=0.6)
            ax.set_xlabel(xl)
            ax.set_ylabel("R+ minus R-, 0 to +1 s after the lick (z)")
            ax.set_title(f"{SIGNAL_NAME[reg]}", fontsize=9)
            ax.legend(fontsize=6.5)
    fig.suptitle("A second omission? After-lick difference by the other spout's value and by further other-spout "
                 "licks (mean +- SEM over mice)", fontsize=11)
    fig.tight_layout()
    return fig


def plot_summary(out: dict, fig=None):
    """One panel: the headline numbers of sections 2, 3, 5 (DA and NE), mouse mean +- 95 % interval."""
    import matplotlib.pyplot as plt
    rows = []
    s2 = out["s2"]["summary"]
    for reg in ("latNAcc", "PL"):
        for w, term, lab in (("0.15_0.5", "fe", "S2 early follows (0.15-0.5 s)"),
                             ("0.5_1", "fl", "S2 late follows (0.5-1 s)")):
            r = s2[(s2.region == reg) & (s2.window == w) & (s2.term == term) & (s2.model == "model")
                   & (s2.kind == "default") & (s2.rule == "default")]
            if len(r):
                rows.append((reg, lab + " [z]", r.iloc[0]))
        s3 = out["s3"]["summary"]
        for sch in ("early", "late"):
            r = s3[(s3.region == reg) & (s3.scheme == sch) & (s3.outcome == "failure") & (s3.kind == "default")
                   & (s3.model == "full") & (s3.rule == "default")]
            if len(r):
                rows.append((reg, f"S3 hazard {sch}, failure [log-odds/SD]", r.iloc[0]))
        s5 = out["s5"]["summary"]
        for typ in MAIN_BOUT_TYPES:
            r = s5[(s5.region == reg) & (s5.type == typ) & (s5.matching == "full") & (s5.source_kind == "signal")
                   & (s5.quantity == "d_trough") & (s5.measure == "window")]
            if len(r):
                rows.append((reg, f"S5 trough 0.4-0.7 s: {TYPE_LABEL[typ]} [z]", r.iloc[0]))
    fig, axs = plt.subplots(1, 2, figsize=(13, 6), sharey=True)
    labels = list(dict.fromkeys(l for _, l, _ in rows))
    for ax, reg in zip(axs, ("latNAcc", "PL")):
        for k, lab in enumerate(labels):
            rr = [r for g, l, r in rows if g == reg and l == lab]
            if not rr:
                continue
            r = rr[0]
            ax.errorbar(r["mean"], k, xerr=[[r["mean"] - r["ci_lo"]], [r["ci_hi"] - r["mean"]]], fmt="o",
                        color=sty.region_color[reg])
            ax.text(r["ci_hi"], k, f"  p={r['p']:.3g}, {r['n_neg']}/{r['n_mice']} neg", fontsize=7, va="center")
        ax.axvline(0, color="k", lw=0.6)
        ax.set_yticks(range(len(labels)))
        ax.set_yticklabels(labels, fontsize=7.5)
        ax.set_title(SIGNAL_NAME[reg])
        ax.set_xlabel("mouse mean (95 % interval)")
    fig.suptitle("Trial-level tests, headline numbers (default regret lick)", fontsize=11)
    fig.tight_layout()
    return fig


def plot_A(tA: dict, kind: str = "default", fig=None):
    """Section A: per signal, choice-aligned R+ (solid) and matched R- (dashed) per latency bin, the difference per bin
    (mouse mean +- SEM, bin's mean lick time marked), and the difference re-aligned to the lick."""
    import matplotlib.pyplot as plt
    from matplotlib import cm
    mt = tA["mouse_traces"]
    s = TrialTestSettings()
    lc, ll = tA["lags_choice"], tA["lags_lick"]
    edges = s.a_lat_edges
    bins = list(range(len(edges) - 1))
    colors = {b: cm.viridis(0.9 * b / (len(bins) - 1)) for b in bins}
    panels = [("latNAcc", "signal", "DA latNAcc (z)"), ("PL", "signal", "NE PL (z)"), ("latNAcc", "ME", "ME (floor/SD)")]
    fig, axs = plt.subplots(len(panels), 3, figsize=(17, 4.2 * len(panels)), squeeze=False)
    cnt = tA["counts"]
    for i, (reg, sk, lab) in enumerate(panels):
        for b in bins:
            g = mt[(mt.region == reg) & (mt.source_kind == sk) & (mt.kind == kind) & (mt.bin == b)]
            if g.empty:
                continue
            c = cnt[(cnt.region == reg) & (cnt.kind == kind) & (cnt.bin == b)]
            ntr = int(c.trials.iloc[0]) if len(c) else 0
            lab_b = f"{edges[b]:g}-{edges[b + 1]:g} s ({g.subject.nunique()} mice, {ntr} tr)"
            main = b in s.a_main_bins
            lw = 1.4 if main else 0.8
            for which, ls in (("R+", "-"), ("R-", "--")):
                x = g[(g.aligned_to == "choice") & (g.which == which)]
                if len(x):
                    m, _, _ = sst.mean_sem(np.stack(x.trace.to_numpy()))
                    axs[i, 0].plot(lc, m, ls, color=colors[b], lw=lw, label=lab_b if which == "R+" else None)
            for col, al, lags in ((1, "choice", lc), (2, "lick", ll)):
                x = g[(g.aligned_to == al) & (g.which == "diff")]
                if len(x):
                    _band(axs[i, col], lags, np.stack(x.trace.to_numpy()), colors[b], None, lw=lw, alpha=0.12)
            ml = float(np.average(g[g.which == "diff"].mean_L, weights=g[g.which == "diff"].n_events))
            axs[i, 1].axvline(ml, color=colors[b], lw=0.8, ls=":")
        for col, title in ((0, "regret (solid) and matched (dashed), from the choice lick"),
                           (1, "difference, from the choice lick (dotted: bin's mean lick time)"),
                           (2, "difference, re-aligned to the (pseudo-)lick")):
            ax = axs[i, col]
            ax.axvline(0, color="k", lw=0.6)
            if col:
                ax.axhline(0, color="k", lw=0.6)
            ax.set_xlabel("time from the choice lick (s)" if col < 2 else "time from the other-spout lick (s)")
            ax.set_ylabel(lab)
            ax.set_title(f"{SIGNAL_NAME.get(reg, reg) if sk == 'signal' else sk}: {title}", fontsize=8.5)
        axs[i, 0].legend(fontsize=6.5)
    fig.suptitle(f"Early regret licks by latency ({kind}): failure trials vs matched failures without an other-spout "
                 f"lick (mean over mice)", fontsize=11)
    fig.tight_layout()
    return fig


def plot_B(tB: dict, kind: str = "default", fig=None):
    """Section B: rewarded trials with an early other-spout lick vs matched rewarded trials: choice-aligned DA, NE,
    ME and chosen-spout lick rate (mouse mean +- SEM), and the per-mouse chosen-spout lick measures."""
    import matplotlib.pyplot as plt
    mt, mo = tB["mouse_traces"], tB["mouse"]
    lc = tB["lags_choice"]
    panels = [("latNAcc", "signal", "DA latNAcc (z)"), ("PL", "signal", "NE PL (z)"), ("latNAcc", "ME", "ME (floor/SD)"),
              ("latNAcc", "lick_chosen", "chosen-spout licks (Hz)"), ("latNAcc", "lick_other", "other-spout licks (Hz)")]
    fig, axs = plt.subplots(2, len(panels), figsize=(4.2 * len(panels), 8))
    for j, (reg, sk, lab) in enumerate(panels):
        ax = axs[0, j]
        for mtc, ls in (("full", "-"), ("full_lk", ":")):
            for which, col in (("R+", "#CC79A7"), ("R-", "#7f7f7f")):
                g = mt[(mt.region == reg) & (mt.source_kind == sk) & (mt.kind == kind) & (mt.matching == mtc)
                       & (mt.aligned_to == "choice") & (mt.which == which)]
                if g.empty:
                    continue
                _band(ax, lc, np.stack(g.trace.to_numpy()), col,
                      f"{'other-spout lick < 1 s' if which == 'R+' else 'matched'} [{mtc}] ({g.subject.nunique()} mice, "
                      f"{int(g.n_events.sum())} tr)", lw=1.2 if mtc == "full" else 0.9, alpha=0.12 if mtc == "full" else 0)
                ax.lines[-1].set_linestyle(ls)
        ax.axvline(0, color="k", lw=0.6)
        ax.set_xlabel("time from the choice lick (s)")
        ax.set_ylabel(lab)
        ax.set_title(f"{SIGNAL_NAME.get(reg, reg) if sk == 'signal' else sk}, after rewarded choices", fontsize=9)
        if j == 0:
            ax.legend(fontsize=6)
    for j, q in enumerate(B_LICK):
        ax = axs[1, j]
        g = mo[(mo.region == "latNAcc") & (mo.kind == kind) & (mo.matching == "full") & (mo.source_kind == "lick_chosen")
               & (mo.quantity == q)]
        p = g.pivot_table(index="subject", columns="part", values="value")
        if "rp" in p and "rm" in p:
            for _, r in p.iterrows():
                ax.plot([0, 1], [r.rp, r.rm], "-o", color="0.5", ms=3, lw=0.7)
            ax.plot([0, 1], [p.rp.mean(), p.rm.mean()], "-s", color="k", ms=5)
        ax.set_xticks([0, 1])
        ax.set_xticklabels(["other-spout lick < 1 s", "matched"])
        ax.set_title({"lk01": "chosen-spout licks, 0-1 s", "lk03": "chosen-spout licks, 0-3 s",
                      "none1": "share with no chosen lick in 1 s", "bout_end": "end of first chosen bout (s)"}[q],
                     fontsize=9)
    ax = axs[1, 4]
    g = mo[(mo.region == "latNAcc") & (mo.kind == kind) & (mo.source_kind == "signal") & (mo.part == "d")
           & mo.quantity.isin(["peak05", "peak1", "lick_before", "lick_after"])]
    cats = [(f"{q} [{m}]", dict(quantity=q, matching=m)) for q in ("peak05", "peak1", "lick_before", "lick_after")
            for m in ("full", "full_lk")]
    _dots(ax, g, cats, sty.region_color["latNAcc"])
    ax.set_title("DA: R+ minus matched (per mouse)", fontsize=9)
    fig.suptitle(f"Early other-spout licks after a SUCCESS ({kind}) vs matched rewarded trials (DA sessions for the "
                 f"lick panels; dotted = also matched on chosen licks before the lick)", fontsize=10)
    fig.tight_layout()
    return fig


# --------------------------------------------------------------------------------------
# main
# --------------------------------------------------------------------------------------
def _write(df: pd.DataFrame, path: str):
    df = df.copy()
    for c in df.columns:
        if df[c].dtype == object and df[c].map(lambda v: isinstance(v, np.ndarray)).any():
            df[c] = df[c].map(lambda v: v.tolist() if isinstance(v, np.ndarray) else v)
    if path.endswith(".csv"):
        df.to_csv(path, index=False)
    else:
        df.to_parquet(path, index=False)


def main(out_dir: str = OUT_DIR, s: TrialTestSettings = TrialTestSettings(), rebuild: bool = False) -> dict:
    """Extract (cached), run every section, write tables (CSV / parquet), ``fig/*.png`` and ``settings.json``."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    os.makedirs(os.path.join(out_dir, "fig"), exist_ok=True)
    st = extract(s, out_dir, rebuild=rebuild)
    out = run(s, st, out_dir)
    with open(os.path.join(out_dir, "settings.json"), "w") as fh:
        json.dump(dict(version=VERSION, settings=_settings_dict(s)), fh, indent=1, default=str)
    _write(out["counts"], os.path.join(out_dir, "counts.csv"))
    for sec in ("s2", "s3", "s4", "s5", "s6", "sA", "sB", "sD"):
        for k, v in out[sec].items():
            if isinstance(v, pd.DataFrame) and len(v):
                big = k in ("mouse_traces", "site", "trial_min_pct", "window_mouse", "simple_site")
                _write(v, os.path.join(out_dir, f"{sec}_{k}.{'parquet' if big else 'csv'}"))
    figs = [("1_s5_bout_start_traces.png", lambda: plot_s5_traces(out["s5"])),
            ("1b_s5_bout_start_traces_subsets.png",
             lambda: plot_s5_traces(out["s5"], types=("fail_other", "fail_other_first", "fail_other_3s",
                                                      "fail_chosen_3s"))),
            ("1c_s5_bout_start_traces_latency_match.png", lambda: plot_s5_traces(out["s5"], matching="latency")),
            ("2_s5_trough_per_mouse.png", lambda: plot_s5_trough(out["s5"])),
            ("3_s2_indicator.png", lambda: plot_s2(out["s2"])),
            ("4_s3_hazard.png", lambda: plot_s3(out["s3"])),
            ("5_s6_floor.png", lambda: plot_s6(out["s6"], st["diptr"], s)),
            ("6_s4_second_omission.png", lambda: plot_s4(out["s4"])),
            ("7_summary.png", lambda: plot_summary(out)),
            ("1d_s5_bout_start_traces_min2.png",
             lambda: plot_s5_traces(out["s5"], types=("fail_other_min2", "fail_chosen", "succ_other_min2",
                                                      "succ_chosen"))),
            ("8_sA_early_latency_bins_default.png", lambda: plot_A(out["sA"], "default")),
            ("8b_sA_early_latency_bins_min2.png", lambda: plot_A(out["sA"], "min2")),
            ("9_sB_success_other_lick.png", lambda: plot_B(out["sB"], "default")),
            ("9b_sB_success_other_lick_min2.png", lambda: plot_B(out["sB"], "min2"))]
    for name, fn in figs:
        try:
            f = fn()
            f.savefig(os.path.join(out_dir, "fig", name), dpi=110)
            plt.close(f)
        except Exception as exc:          # a figure failing must not lose the tables
            print(f"figure {name} failed: {exc!r}", flush=True)
    return out


# --------------------------------------------------------------------------------------
# hazard_bout: competing-risks bout-start hazard in the late period (control for report section 4.6)
# --------------------------------------------------------------------------------------
HB_OUT_DIR = os.path.join(rev._paths.SCRATCH, "controls", "hazard_bout")
HB_VERSION = "hazard_bout 2026-12-20 v1"
#: variant -> (outcome column, at-risk rows, signal standardisation, keep the chosen-lick covariate ``lk``).
#: ``stored`` is section 3's late hazard (reproduction); ``bridge`` its first-other-spout-lick event on the bout-start
#: at-risk bins (``bridge_storedz``: signal standardised as in the stored fit, over all its bins); ``other`` /
#: ``chosen`` the cause-specific bout starts; ``*_first`` only bins before the trial's first chosen-spout bout start.
HB_VARIANTS = {
    "stored": ("event", "all", "own", True),
    "bridge": ("event", "risk", "own", False),
    "bridge_storedz": ("event", "risk", "stored", False),
    "other": ("ev_other", "risk", "own", False),
    "chosen": ("ev_chosen", "risk", "own", False),
    "other_first": ("ev_other", "risk_first", "own", False),
    "chosen_first": ("ev_chosen", "risk_first", "own", False),
}


@dataclass(frozen=True)
class HazardBoutSettings:
    """Choices of the bout-start hazard that section 3 (``TrialTestSettings``) does not already fix.

    Bins, predictor window (0.5 s before the bin), covariates, within-session standardisation, the per-site logistic
    with segment-baseline dummies (``haz_late_edges``), ridge, ``haz_min_events`` and sites -> mice are section 3's.

    Attributes
    ----------
    quiet_s : float
        A bin is at risk of a bout start only if no raw lick (either spout, any identity flag, the choice lick
        included) fell in the ``quiet_s`` before the bin start (section 5's bout-start condition).
    min_lat_fail_s, min_lat_succ_s : float
        Earliest bin start (s from the choice lick) after failures / successes (section 5's 1 s / 3 s).
    models : tuple
        Section 3 models (``HAZ_MODELS``) fitted; the bout fits drop the chosen-lick covariate ``lk`` (zero in quiet
        bins).
    p_threshold : float
        Pre-stated threshold (report section 0).
    min_positive_share : float
        "Failure-specific" needs at least this share of mice with b_other - b_chosen > 0.
    trialtests_dir : str
        Section 3's stored extraction (``cache/session_results.pkl``) and ``s3_summary.csv`` are read from here,
        never written.
    """
    quiet_s: float = 1.0
    min_lat_fail_s: float = 1.0
    min_lat_succ_s: float = 3.0
    models: tuple = ("full", "full_me")
    p_threshold: float = 0.0125
    min_positive_share: float = 0.75
    trialtests_dir: str = OUT_DIR


def hb_load_stored(s: TrialTestSettings, hb: HazardBoutSettings) -> dict:
    """Section 3's stored per-session extraction, read only; refuses a cache whose key does not match ``s``."""
    path = os.path.join(hb.trialtests_dir, "cache", "session_results.pkl")
    with open(path, "rb") as fh:
        st = pickle.load(fh)
    key = dict(version=VERSION, settings=_settings_dict(s), sessions=None)
    if json.dumps(st["key"], sort_keys=True, default=str) != json.dumps(key, sort_keys=True, default=str):
        raise RuntimeError(f"stored extraction {path} was built with other settings; not rebuilding it here")
    return st


def hb_bin_flags(bins: pd.DataFrame, licks: pd.DataFrame, s: TrialTestSettings,
                 hb: HazardBoutSettings) -> pd.DataFrame:
    """Bout-start flags of each late hazard bin.

    Parameters
    ----------
    bins : DataFrame
        One row per bin: ``ses_idx, trial, start, t_choice, choice, outcome``.
    licks : DataFrame
        The event table's licks (``ses_idx, time, spout, kept_default, is_choice_lick``).

    Returns
    -------
    DataFrame
        ``bins`` plus ``quiet`` (no raw lick in the ``quiet_s`` before the bin start), ``ev_other`` / ``ev_chosen``
        (a bout start on that spout in the bin: a kept non-choice lick with no raw lick in the ``quiet_s`` before it;
        counted only in quiet bins, where such a lick is necessarily the bin's first lick) and ``n_chosen_before``
        (chosen-spout bout starts between the outcome's minimum latency and the bin start).
    """
    out = []
    lk_by = {k: g for k, g in licks.groupby("ses_idx", sort=False)}
    for ses, b in bins.groupby("ses_idx", sort=False):
        b = b.copy()
        l = lk_by.get(ses)
        T = b.t_choice.to_numpy(float) + b.start.to_numpy(float)
        ch = b.choice.to_numpy(int)
        if l is None or l.empty:
            b["quiet"], b["ev_other"], b["ev_chosen"], b["n_chosen_before"] = True, 0, 0, 0
            out.append(b)
            continue
        o = np.argsort(l.time.to_numpy(float), kind="stable")
        lt = l.time.to_numpy(float)[o]
        sp = l.spout.to_numpy(int)[o]
        kp = (l.kept_default.to_numpy(bool) & ~l.is_choice_lick.to_numpy(bool))[o]
        j = np.searchsorted(lt, lt, "left")                     # previous lick strictly earlier (ties share a time)
        gap = np.where(j > 0, lt - lt[np.maximum(j - 1, 0)], np.inf)
        bs = kp & (gap >= hb.quiet_s - 1e-12)
        bst = tuple(np.sort(lt[bs & (sp == k)]) for k in (0, 1))
        quiet = _count(lt, T - hb.quiet_s, T) == 0
        e_ch = _spout_count(bst, ch, T, T + s.haz_bin_s) > 0
        e_ot = _spout_count(bst, 1 - ch, T, T + s.haz_bin_s) > 0
        minlat = np.where(b.outcome.to_numpy() == "failure", hb.min_lat_fail_s, hb.min_lat_succ_s)
        b["quiet"] = quiet
        b["ev_other"] = (quiet & e_ot).astype(np.int8)
        b["ev_chosen"] = (quiet & e_ch).astype(np.int8)
        b["n_chosen_before"] = _spout_count(bst, ch, b.t_choice.to_numpy(float) + minlat, T).astype(np.int16)
        out.append(b)
    return pd.concat(out, ignore_index=True)


def hb_frame(st: dict, licks: pd.DataFrame, s: TrialTestSettings, hb: HazardBoutSettings) -> pd.DataFrame:
    """Section 3's late hazard bins (default trial set, finite signal) with the bout-start flags and at-risk masks.

    Columns added to the stored bins: trial covariates (``rpe, q_diff, trial_frac, me_bottom_ok``), ``region``,
    ``quiet``, ``ev_other``, ``ev_chosen``, ``n_chosen_before``, ``late_ok`` (bin start >= the outcome's minimum
    latency), ``risk`` (``late_ok & quiet``) and ``risk_first`` (``risk`` and no chosen-spout bout start yet).
    """
    tf = st["tf"][["ses_idx", "trial", "outcome", "in_default", "rpe", "q_diff", "trial_frac", "me_bottom_ok",
                   "t_choice", "choice"]]
    h = st["haz"]
    h = h[(h.scheme == "late").to_numpy()].drop(columns=["scheme"])
    h = h.merge(tf, on=["ses_idx", "trial"])
    h = h[h.in_default.to_numpy(bool) & np.isfinite(h.sig.to_numpy(float))].copy()
    h["region"] = h.channel.map(cfg.region_of)
    h = h[h.region.isin(s.signals)]
    keys = ["ses_idx", "trial", "start"]
    bins = h[keys + ["t_choice", "choice", "outcome"]].drop_duplicates(keys)
    fl = hb_bin_flags(bins, licks, s, hb)
    h = h.merge(fl[keys + ["quiet", "ev_other", "ev_chosen", "n_chosen_before"]], on=keys)
    minlat = np.where(h.outcome.to_numpy() == "failure", hb.min_lat_fail_s, hb.min_lat_succ_s)
    h["late_ok"] = h.start.to_numpy(float) >= minlat - 1e-6
    h["risk"] = h.late_ok & h.quiet
    h["risk_first"] = h.risk & (h.n_chosen_before == 0)
    h["all"] = True
    return h.reset_index(drop=True)


def _hb_fit(g2: pd.DataFrame, ycol: str, cov: List[str], z: np.ndarray, s: TrialTestSettings) -> Optional[dict]:
    """Section 3's per-site late logistic (segment dummies, signal, standardised covariates, ridge) on ``g2``."""
    ok = np.isfinite(z)
    g2, z = g2[ok], z[ok]
    seg = np.searchsorted(np.asarray(s.haz_late_edges, float), g2.start.to_numpy() + 1e-6) - 1
    segs = np.unique(seg)
    B = (seg[:, None] == segs[None, :]).astype(float)
    C = np.column_stack([_std(g2[c].to_numpy(float)) for c in cov]) if cov else np.empty((len(g2), 0))
    C = np.nan_to_num(C) if cov else C
    X = np.c_[B, z, C]
    keepc = np.r_[np.ones(B.shape[1] + 1, bool), np.abs(C).sum(0) > 0] if cov else np.ones(X.shape[1], bool)
    X = X[:, keepc]
    y = g2[ycol].to_numpy(float)
    b, conv = logit_fit(X, y, s.haz_ridge)
    r = dict(b_sig=b[B.shape[1]], converged=conv, n_events=int(y.sum()), n_bins=len(g2),
             n_trials=g2.drop_duplicates(["ses_idx", "trial"]).shape[0], n_sessions=g2.ses_idx.nunique())
    names = [c for c, k in zip(cov, keepc[B.shape[1] + 1:]) if k] if cov else []
    for c, v in zip(names, b[B.shape[1] + 1:]):
        r[f"b_{c}"] = v
    return r


def _hb_z(g: pd.DataFrame) -> np.ndarray:
    return g.groupby("ses_idx").sig.transform(lambda v: _std(v.to_numpy(float))).to_numpy()


def hb_fit_sites(h: pd.DataFrame, s: TrialTestSettings, hb: HazardBoutSettings) -> pd.DataFrame:
    """Every variant (``HB_VARIANTS``) x model x outcome, per site; sites with < ``haz_min_events`` events skipped
    (counted before dropping sessions whose signal cannot be standardised, as in section 3)."""
    rows = []
    for (outcome, subj, chn), g in h.groupby(["outcome", "subject", "channel"], sort=True):
        reg = cfg.region_of(chn)
        for mname in hb.models:
            cov, video = HAZ_MODELS[mname]
            g2 = g[np.isfinite(g.rpe.to_numpy(float))]
            if video:
                g2 = g2[g2.me_bottom_ok.astype(bool).to_numpy() & np.isfinite(g2.me.to_numpy(float))]
            g2 = g2[np.isfinite(g2[cov].to_numpy(float)).all(1)] if cov else g2
            if g2.empty:
                continue
            z_stored = _hb_z(g2)
            for vname, (ycol, rmask, zsrc, keep_lk) in HB_VARIANTS.items():
                c = list(cov) if keep_lk else [x for x in cov if x != "lk"]
                m = g2[rmask].to_numpy(bool)
                gv = g2[m]
                if int(gv[ycol].sum()) < s.haz_min_events:
                    continue
                z = z_stored[m] if zsrc == "stored" else _hb_z(gv)
                r = _hb_fit(gv, ycol, c, z, s)
                rows.append(dict(outcome=outcome, model=mname, variant=vname, region=reg, subject=subj, channel=chn,
                                 **r))
    site = pd.DataFrame(rows)
    return site


def hb_contrasts(site: pd.DataFrame) -> pd.DataFrame:
    """Per site: b_other - b_chosen (and the ``_first`` pair) per outcome, and its failure - success difference;
    long table (outcome, model, region, subject, channel, quantity, value)."""
    ok = site[site.converged]
    w = ok.pivot_table(index=["outcome", "model", "region", "subject", "channel"], columns="variant",
                       values="b_sig").reset_index()
    rows = []
    for a, b, q in (("other", "chosen", "other_minus_chosen"), ("other_first", "chosen_first",
                                                                 "other_minus_chosen_first")):
        if a in w and b in w:
            d = w[["outcome", "model", "region", "subject", "channel"]].copy()
            d["quantity"] = q
            d["value"] = w[a] - w[b]
            rows.append(d)
            dd = d.pivot_table(index=["model", "region", "subject", "channel"], columns="outcome",
                               values="value").reset_index()
            if {"failure", "success"} <= set(dd.columns):
                e = dd[["model", "region", "subject", "channel"]].copy()
                e["outcome"] = "failure_minus_success"
                e["quantity"] = q
                e["value"] = dd["failure"] - dd["success"]
                rows.append(e)
    c = pd.concat(rows, ignore_index=True)
    return c[np.isfinite(c.value.to_numpy(float))]


def hb_counts(h: pd.DataFrame, site: pd.DataFrame, s: TrialTestSettings, hb: HazardBoutSettings) -> pd.DataFrame:
    """n before and after each filter, per signal and outcome: unique bins, events of each kind, trials, sessions,
    mice (and site rows); then the sites / mice entering each fit."""
    rows = []
    keys = ["ses_idx", "trial", "start"]

    def add(step, d, reg, oc, model=""):
        u = d.drop_duplicates(keys)
        rows.append(dict(region=reg, outcome=oc, model=model, step=step, bins=len(u),
                         ev_first_other=int(u.event.sum()), ev_other_bout=int(u.ev_other.sum()),
                         ev_chosen_bout=int(u.ev_chosen.sum()), trials=u.drop_duplicates(["ses_idx", "trial"]).shape[0],
                         sessions=u.ses_idx.nunique(), mice=u.subject.nunique(), site_rows=len(d),
                         sites=d.groupby(["subject", "channel"]).ngroups))
    for reg in s.signals:
        for oc in ("failure", "success"):
            d = h[(h.region == reg) & (h.outcome == oc)]
            add("stored late hazard bins (default set, finite signal; bout events counted only in quiet bins)",
                d, reg, oc)
            ml = hb.min_lat_fail_s if oc == "failure" else hb.min_lat_succ_s
            d1 = d[d.late_ok]
            add(f"bin start >= {ml:g} s", d1, reg, oc)
            d2 = d1[d1.quiet]
            add(f"no raw lick in the {hb.quiet_s:g} s before the bin (bout-start at-risk)", d2, reg, oc)
            add("and before the trial's first chosen-spout bout start (sensitivity)", d2[d2.n_chosen_before == 0],
                reg, oc)
            for mname in hb.models:
                cov, video = HAZ_MODELS[mname]
                d3 = d2[np.isfinite(d2.rpe.to_numpy(float))]
                add("+ model latents present (not poor fit)", d3, reg, oc, mname)
                if video:
                    d3 = d3[d3.me_bottom_ok.astype(bool).to_numpy() & np.isfinite(d3.me.to_numpy(float))]
                    add("+ usable bottom-camera ME", d3, reg, oc, mname)
    cnt = pd.DataFrame(rows)
    fit = (site.groupby(["region", "outcome", "model", "variant"])
           .agg(sites_fitted=("channel", "size"), sites_converged=("converged", "sum"), mice=("subject", "nunique"),
                bins=("n_bins", "sum"), events=("n_events", "sum"), trials=("n_trials", "sum"),
                sessions=("n_sessions", "sum")).reset_index())
    fit["step"] = f"sites with >= {s.haz_min_events} events (site fits; trials and sessions summed over sites)"
    return pd.concat([cnt, fit], ignore_index=True)


def hb_reproduce(summ: pd.DataFrame, hb: HazardBoutSettings, tol: float = 0.005) -> pd.DataFrame:
    """The ``stored`` variant against ``s3_summary.csv`` (late, default rule, kind default)."""
    ref = pd.read_csv(os.path.join(hb.trialtests_dir, "s3_summary.csv"))
    ref = ref[(ref.scheme == "late") & (ref.rule == "default") & (ref.kind == "default") & ref.model.isin(hb.models)]
    new = summ[summ.quantity == "stored"]
    m = ref.merge(new, on=["outcome", "model", "region"], suffixes=("_stored", "_rerun"))
    for c in ("mean", "ci_lo", "ci_hi", "p"):
        m[f"d_{c}"] = m[f"{c}_rerun"] - m[f"{c}_stored"]
    m["match"] = (m[["d_mean", "d_ci_lo", "d_ci_hi"]].abs() <= tol).all(1) & (m.n_mice_rerun == m.n_mice_stored) \
        & (m.n_neg_rerun == m.n_neg_stored) & (m.n_events_rerun == m.n_events_stored)
    cols = ["outcome", "model", "region"] + [f"{c}_{w}" for c in ("n_mice", "mean", "ci_lo", "ci_hi", "p", "n_neg",
                                                                   "n_events") for w in ("stored", "rerun")] + \
        ["d_mean", "d_ci_lo", "d_ci_hi", "d_p", "match"]
    return m[cols]


def hb_verdict(summ: pd.DataFrame, hb: HazardBoutSettings) -> pd.DataFrame:
    """The pre-stated rules per signal and model (failures): generic licking / failure-specific / inconclusive."""
    rows = []
    for (reg, model), g in summ[summ.outcome == "failure"].groupby(["region", "model"]):
        bc = g[g.quantity == "chosen"]
        d = g[g.quantity == "other_minus_chosen"]
        if bc.empty or d.empty:
            continue
        bc, d = bc.iloc[0], d.iloc[0]
        generic = (bc["mean"] > 0) and (bc.p < hb.p_threshold) and not (d.p < hb.p_threshold)
        specific = (d["mean"] > 0) and (d.p < hb.p_threshold) and (d.n_pos >= hb.min_positive_share * d.n_mice)
        v = "generic licking" if generic else ("failure-specific DA/NE -> other-side link" if specific
                                               else "inconclusive")
        rows.append(dict(region=reg, model=model, verdict=v, b_chosen=bc["mean"], b_chosen_p=bc.p,
                         diff=d["mean"], diff_ci_lo=d.ci_lo, diff_ci_hi=d.ci_hi, diff_p=d.p,
                         diff_n_pos=int(d.n_pos), n_mice=int(d.n_mice)))
    return pd.DataFrame(rows)


def hazard_bout(s: TrialTestSettings = TrialTestSettings(), hb: HazardBoutSettings = HazardBoutSettings(),
                st: Optional[dict] = None, licks: Optional[pd.DataFrame] = None) -> dict:
    """Competing-risks bout-start hazard in the late period (report section 4.6 control).

    Does pre-bin DA (NE) predict a bout start on the OTHER spout more than one on the CHOSEN spout? At-risk bins: section
    3's late bins (0.25 s, from 1 s after the choice lick to the next cue, ending at the first other-spout lick) with
    no raw lick in the 1 s before the bin and a bin start >= 1 s (failures) / 3 s (successes). Causes: an other-spout /
    a chosen-spout bout start in the bin (each fit separately; the other cause is a non-event). Same predictors,
    standardisation and per-site logistic as section 3, without the chosen-lick covariate. Also: the stored hazard
    rerun on the stored bins (reproduction), its first-other-spout-lick event on the bout-start bins (bridge), and the
    pair restricted to bins before the first chosen-spout bout start.

    Returns
    -------
    dict of DataFrames: ``frame`` (bins), ``site``, ``contrast_site``, ``mouse``, ``summary``, ``counts``,
    ``reproduction``, ``verdict``.
    """
    st = hb_load_stored(s, hb) if st is None else st
    if licks is None:
        licks = rev.load_tables(which=("licks",))["licks"]
    h = hb_frame(st, licks, s, hb)
    site = hb_fit_sites(h, s, hb)
    ok = site[site.converged]
    m1 = sites_to_mouse(ok, "b_sig", ["outcome", "model", "region", "variant"]).rename(columns=dict(variant="quantity"))
    con = hb_contrasts(site)
    m2 = sites_to_mouse(con, "value", ["outcome", "model", "region", "quantity"])
    mouse = pd.concat([m1, m2], ignore_index=True)
    summ = summarize(mouse, ["outcome", "model", "region", "quantity"], ci=s.ci)
    npos = mouse.groupby(["outcome", "model", "region", "quantity"]).value.apply(lambda v: int((v > 0).sum()))
    summ = summ.merge(npos.rename("n_pos").reset_index(), on=["outcome", "model", "region", "quantity"])
    return dict(frame=h, site=site, contrast_site=con, mouse=mouse, summary=summ, counts=hb_counts(h, site, s, hb),
                reproduction=hb_reproduce(summ, hb), verdict=hb_verdict(summ, hb))


HB_COLOR = {"latNAcc": "#D55E00", "PL": "#0072B2"}     # DA vermillion, NE blue (this figure only)


def plot_hazard_bout(t: dict, models: Sequence[str] = ("full", "full_me")):
    """Per-mouse signal coefficients: stored first-other-lick hazard, the same on bout-start bins, and the two
    bout-start causes (paired lines per mouse), after failures and after successes; mean and 95 % t-interval."""
    import matplotlib.pyplot as plt
    mouse, summ = t["mouse"], t["summary"]
    cats = [("stored", "first other\nlick, stored\nbins"), ("bridge", "first other\nlick, 1 s\nquiet bins"),
            ("other", "bout start\nOTHER\nspout"), ("chosen", "bout start\nCHOSEN\nspout")]
    fig, axs = plt.subplots(2, len(models), figsize=(7.5 * len(models), 10), squeeze=False)
    for i, reg in enumerate(("latNAcc", "PL")):
        col = HB_COLOR[reg]
        for j, model in enumerate(models):
            ax = axs[i, j]
            xt, xl, notes, allv = [], [], [], []
            for k, oc in enumerate(("failure", "success")):
                x0 = k * (len(cats) + 1)
                mm = mouse[(mouse.region == reg) & (mouse.model == model) & (mouse.outcome == oc)]
                pv = mm.pivot_table(index="subject", columns="quantity", values="value")
                if "other" in pv and "chosen" in pv:
                    for _, r in pv[["other", "chosen"]].dropna().iterrows():
                        ax.plot([x0 + 2, x0 + 3], [r["other"], r["chosen"]], color=col, alpha=0.35, lw=0.8)
                for c, (q, lab) in enumerate(cats):
                    if q not in pv:
                        continue
                    v = pv[q].dropna().to_numpy(float)
                    allv.append(v)
                    x = x0 + c
                    ax.plot(np.full(len(v), x), v, "o", ms=3.5, color=col, alpha=0.75, mec="none")
                    srow = summ[(summ.region == reg) & (summ.model == model) & (summ.outcome == oc)
                                & (summ.quantity == q)]
                    if len(srow):
                        sr = srow.iloc[0]
                        ax.errorbar(x + 0.25, sr["mean"], yerr=[[sr["mean"] - sr.ci_lo], [sr.ci_hi - sr["mean"]]],
                                    fmt="s", color="k", ms=4, capsize=2, lw=1)
                        ax.annotate(f"{int(sr.n_neg)}/{int(sr.n_mice)} neg\np={sr.p:.2g}", (x, 0.99),
                                    xycoords=("data", "axes fraction"), ha="center", va="top", fontsize=6.5)
                    xt.append(x)
                    xl.append(lab)
                ax.annotate("after failure" if oc == "failure" else "after success", (x0 + 1.5, -0.22),
                            xycoords=("data", "axes fraction"), ha="center", va="top", fontsize=9)
                d = summ[(summ.region == reg) & (summ.model == model) & (summ.outcome == oc)
                         & (summ.quantity == "other_minus_chosen")]
                if len(d):
                    d = d.iloc[0]
                    notes.append(f"after {oc}: other - chosen {d['mean']:+.3f} [{d.ci_lo:+.3f}, {d.ci_hi:+.3f}], "
                                 f"p = {d.p:.2g}, {int(d.n_pos)}/{int(d.n_mice)} mice positive")
            v = np.concatenate(allv) if allv else np.array([0.0])
            lo, hi = np.nanmin(v), np.nanmax(v)
            ax.set_ylim(lo - 0.08 * (hi - lo), hi + 0.25 * (hi - lo))
            ax.axhline(0, color="k", lw=0.6)
            ax.axvline(len(cats), color="0.8", lw=0.8)
            ax.set_xticks(xt)
            ax.set_xticklabels(xl, fontsize=7)
            ax.set_xlim(-0.6, 2 * len(cats) + 0.6)
            ax.set_ylabel("log-odds per SD of the signal\n(mean of the 0.5 s before the bin)", fontsize=8)
            ax.set_title(f"{SIGNAL_NAME[reg]}, model {model}\n" + "\n".join(notes), fontsize=8.5)
            ax.spines[["top", "right"]].set_visible(False)
    fig.suptitle("Late period (1 s to next cue): does the pre-bin signal predict a bout start on the other spout more "
                 "than on the chosen spout?\ndots = mice (sites averaged); lines pair a mouse's two causes; "
                 "black = mean, 95 % t-interval", fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.subplots_adjust(hspace=0.6)
    return fig


def main_hazard_bout(out_dir: str = HB_OUT_DIR, s: TrialTestSettings = TrialTestSettings(),
                     hb: HazardBoutSettings = HazardBoutSettings()) -> dict:
    """Run :func:`hazard_bout` on the stored extraction; write tables, ``fig/hazard_bout.png`` and settings to
    ``out_dir`` (``controls/hazard_bout``)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    os.makedirs(os.path.join(out_dir, "fig"), exist_ok=True)
    t0 = time.time()
    t = hazard_bout(s, hb)
    print(f"hazard_bout done in {time.time() - t0:.0f} s", flush=True)
    with open(os.path.join(out_dir, "settings.json"), "w") as fh:
        json.dump(dict(version=HB_VERSION, trialtests_version=VERSION, settings=_settings_dict(s),
                       hazard_bout=dataclasses.asdict(hb), variants=HB_VARIANTS), fh, indent=1, default=str)
    for k in ("summary", "counts", "reproduction", "verdict", "mouse", "site", "contrast_site"):
        _write(t[k], os.path.join(out_dir, f"{k}.csv"))
    f = plot_hazard_bout(t)
    f.savefig(os.path.join(out_dir, "fig", "hazard_bout.png"), dpi=120, bbox_inches="tight")
    plt.close(f)
    return t


if __name__ == "__main__":
    # python -m analysis.regret_licks_supp_trials [--rebuild] [--sessions a,b] [--hazard-bout]
    import argparse
    ap = argparse.ArgumentParser(description="Regret licks D2: trial-level tests")
    ap.add_argument("--rebuild", action="store_true")
    ap.add_argument("--sessions", default=None, help="comma-separated ses_idx (test run, written to out_dir/test)")
    ap.add_argument("--hazard-bout", action="store_true",
                    help="only the bout-start hazard control (reads the stored extraction, writes controls/hazard_bout)")
    a = ap.parse_args()
    if a.hazard_bout:
        main_hazard_bout()
    elif a.sessions:
        ses = a.sessions.split(",")
        st_ = extract(TrialTestSettings(), os.path.join(OUT_DIR, "test"), rebuild=True, sessions=ses)
        print({k: (v.shape if isinstance(v, pd.DataFrame) else type(v)) for k, v in st_.items()})
    else:
        main(rebuild=a.rebuild)
