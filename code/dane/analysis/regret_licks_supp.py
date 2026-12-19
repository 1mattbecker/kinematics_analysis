"""Regret licks, workstream D1 (supplement to ``analysis/regret_licks.py``): the joint event model of DA and NE around
regret licks, its recovery check, NE and movement, and single contact versus two or more licks.

A *regret lick* is the first lick on the spout NOT chosen after an unrewarded choice, before the next go cue
(:mod:`shared.regret_events`). Matt's prediction: DA (dLight, ``latNAcc``) or NE (GCaMP in LC axons, ``PL``) shows a very
large negative reward prediction error around regret licks. The criteria were fixed in section 0 of
``docs/dane_results/regret_licks_report.md`` before any neural data were drawn: before window -0.5 to 0 s from the lick,
after window 0 to +1 s; mice are the unit (session -> site -> mouse, Wilcoxon across mice, mice negative / n).

The model (section ``kernels``, primary)
----------------------------------------
Per session and signal channel, a continuous-time linear model of the 20 Hz z-scored trace as recorded (no smoothing
or filtering; NaN samples are left out of every fit and score, never filled), with at the same time:

* go cue (every trial, answered or not);
* choice / outcome at the choice lick, one kernel per outcome (rewarded, unrewarded, auto-water trial), and the
  behavioural model's reward prediction error (``RPE_earned``, centred within outcome) as a weighted event per outcome
  (rewarded, unrewarded; left out in the 10 poor-model-fit sessions, where it is NaN);
* every kept lick (the movement of a lick), and every kept other-spout lick in general;
* the events of interest, each with its own kernel from -1.5 to +2.5 s: the first other-spout lick after a failure
  (regret lick), split EARLY (< 1.0 s after the choice lick; it rides on the developing unrewarded dip) and LATE
  (>= 1.0 s); the first other-spout lick after a success (control), split the same way; and the first LATE CHOSEN-SPOUT
  BOUT START (a chosen-spout lick >= 1 s after the choice lick with no lick on either spout in the 1 s before it)
  after failures and after successes, the same kind of lick on the chosen spout;
* with or without lagged bottom-camera motion energy (ME), compared on identical sessions and samples.

Auto-water trials and the trial after one are in the design (their go cue, outcome and licks have kernels) but give no
event of interest (sensitivity design ``autowater``: they do, under ``TrialSetRule(auto_water="include", ...)``).

Sections (``run`` returns tidy DataFrames; ``plot_*`` draw them; ``main`` writes tables, PNGs and ``settings.json``)
-------------------------------------------------------------------------------------------------------------------
``kernels`` (primary)        event kernels per session, channel, design and model; window means; session -> site ->
                             mouse; tests across mice; regret minus control differences; held-out (5 contiguous
                             blocks) explained variance with and without the regret kernels.
``basis`` (sensitivity)      FIR 0.1 s bins (primary) against raised cosines (0.2 s spacing), and ridge 1e-3 against
                             1 and 10.
``recovery`` (primary)       (i) a lick-locked dip of known shape and size planted at the regret licks: how much the
                             kernel recovers and the smallest size that passes criterion 1 across mice; (ii) a deeper
                             OUTCOME-locked dip planted on regret trials only: how much leaks into the regret kernel;
                             the variance inflation of the regret kernel's window means by the outcome kernels.
``ne_movement`` (primary)    NE (and DA) regret kernels with and without ME on the same sessions; ME's own kernels;
                             Phase 1's trial-wise lick-aligned R+ minus R- difference regressed on the ME difference.
``variants`` (sensitivity)   single other-spout contact vs first lick of a run of two or more (one design with both),
                             the two-or-more definition (``min_other_licks=2``), auto water put back.
``criteria``                 the numbers that decide the four pre-stated criteria (sign, time-locked, not movement,
                             large).

Linearity used in ``recovery``: least squares is linear in the trace, so the fit of (trace + A * plant) is the fit of
the trace plus A times the fit of the plant alone, on the same design, mask and penalty; the plant is fitted alone and
added.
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
from scipy.sparse import csr_matrix

from shared import config as cfg
from shared import regret_events as rev
from shared import stats as sst
from shared import style as sty
from shared import task_model as tm

OUT_DIR = os.path.join(rev._paths.SCRATCH, "controls", "model")
CACHE_DIR_NAME = "session_cache"

#: event-of-interest terms of the primary design, in display order
EVENT_TERMS = ("regret_early", "regret_late", "control_early", "control_late", "chosen_bout_fail",
               "chosen_bout_succ")
#: terms whose kernels are kept (events of interest plus the task and lick terms, for context)
CONTEXT_TERMS = ("go_cue", "outcome_rew", "outcome_unrew", "rpe_rew", "rpe_unrew", "lick", "other_lick")
SPLIT_TERMS = ("early_single", "early_multi", "late_single", "late_multi")
REGRET_TERMS = ("regret_early", "regret_late") + SPLIT_TERMS

TERM_LABEL = {"regret_early": "regret lick, early (< 1 s)", "regret_late": "other-spout lick after failure, late",
              "control_early": "other-spout lick after success, early", "control_late": "other-spout lick after "
              "success, late", "chosen_bout_fail": "chosen-spout bout start after failure (late)",
              "chosen_bout_succ": "chosen-spout bout start after success (late)",
              "early_single": "early, single contact", "early_multi": "early, run of 2+",
              "late_single": "late, single contact", "late_multi": "late, run of 2+"}
TERM_COLOR = {"control_early": "#E69F00", "control_late": "#E69F00", "chosen_bout_fail": "#009E73",
              "chosen_bout_succ": "#999999", "early_single": "#CC79A7", "early_multi": "#000000",
              "late_single": "#CC79A7", "late_multi": "#000000"}
SIGNAL_NAME = {"latNAcc": "DA (latNAcc)", "PL": "NE (PL)", "ME": "ME (bottom camera)"}


def _sig_color(region: str) -> str:
    return "#333333" if region == "ME" else sty.region_color[region]


@dataclass(frozen=True)
class ModelSettings:
    """Every analytic choice of workstream D1.

    Attributes
    ----------
    trial_rule : TrialSetRule
        Failure / success sets that give events of interest (default: auto-water trials and the trial after one out,
        reward-delay and suspect-spout sessions out).
    sensitivity_rule : TrialSetRule
        The auto-water sensitivity design (auto-water trials and the trial after one put back).
    regret : RegretDefinition
        The event lick: the first kept other-spout lick before the next go cue (any latency; split by ``early_max_s``).
    min2 : RegretDefinition
        Two-or-more variant: the first other-spout lick that starts a run of >= 2 within ``run_window_s``.
    early_max_s : float
        Early = latency from the choice lick < 1.0 s (Phase 1's working definition); late >= 1.0 s.
    bout_min_lat_s, bout_quiet_s : float
        Late chosen-spout bout start: a kept chosen-spout lick >= ``bout_min_lat_s`` after the choice lick, with no raw
        lick on either spout in the ``bout_quiet_s`` before it (``dt_prev_any``); the first per trial.
    lick_rule : str
        Lick identity rule of every lick term.
    regions : tuple
        DA (latNAcc) and NE (PL).
    min_sessions : int
        A site (mouse, channel) needs this many session records with the channel (signal-only count).
    span_cue, span_outcome, span_lick, span_event : tuple
        Kernel spans, s from the event, [start, stop).
    me_lags_s : tuple
        Lags of the ME regressor, s (positive: the signal follows ME), inclusive.
    fir_bin_s : float
        Primary basis: boxcar (FIR) bins of this width.
    cosine_spacing_s : float
        Alternative basis: raised cosines with this centre spacing (half-width = spacing).
    ridge : float
        Primary penalty on the normal equations (numerical only).
    ridge_alternatives : tuple
        Penalties refit on the primary design (sensitivity).
    cv_blocks : int
        Contiguous blocks of the session for held-out explained variance.
    windows : tuple
        (name, start, stop) of the pre-stated windows, s from the lick.
    min_events : int
        A session's kernel of an event term enters the summaries only with at least this many events.
    plant_after, plant_before : tuple
        Support (s from the lick) of the planted lick-locked dips: a raised cosine (one bump, peak = size).
    plant_sizes : tuple
        Planted dip sizes (peak, z).
    plant_grid : tuple
        Finer grid of sizes for the smallest size that passes criterion 1.
    plant_outcome : tuple
        Support (s from the choice lick) of the planted outcome-locked dip on regret trials.
    outcome_plant_sizes : tuple
        Its sizes (peak, z).
    dip_windows : dict
        Omission-dip window per region (Phase 1 section 6, chosen on the across-mouse mean trace: DA 0.75-1.25 s,
        NE 1.95-2.45 s after the choice lick) and ``dip_baseline`` (-0.2 to 0 s), applied to the model's unrewarded
        outcome kernel.
    alpha_sign, frac_mice : float
        Criterion 1: p < 0.0125 across mice and at least 3/4 of mice negative.
    phase1_windows : str
        Phase 1's trial-wise lick-aligned windows (``main/neural/lick_trial_windows.parquet``, written by ``analysis/regret_licks.py``) for section ``ne_movement``.
    phase1_dips : str
        Phase 1's per-mouse omission dips (``main/neural/dips.csv``: mean unrewarded response below the -0.2-0 s
        pre-outcome level, DA 0.75-1.25 s, NE 1.95-2.45 s), the reference of criterion 4 (section 0).
    dip_precue_reference : tuple
        Phase 1's omission dip measured below the pre-cue level (-2 to -1 s): DA -0.40 z, NE -0.20 z (reported
        beside the primary reference).
    full_designs : tuple
        Designs that get the recovery plants, held-out explained variance, variance inflation and ME as a response:
        the default event and the two-or-more variant, side by side.
    lick_span_variants : tuple
        ``(tag, span)``: the default and two-or-more designs refitted with the generic every-lick and other-spout-lick
        kernels over ``span`` instead of ``span_lick`` (designs ``primary_<tag>``, ``min2_<tag>``). In the original
        design every event kernel steps at -0.5 s, where the generic lick kernels begin; ``wide`` gives them the event
        kernels' span (-1.5 to 2.5 s), ``mid`` an intermediate one (-1.0 to 1.5 s). Their identifiability is read from
        the variance inflation of the event windows by the lick kernels and the condition number of the design.
    me_lags_short_s : tuple
        A second ME model with ME only at lags -0.2 to +0.5 s (``ME_short_same``), on the same samples as the full ME
        kernel (a subset of its columns): how much of the NE elevation a lagged ME kernel removes because its long lags
        can absorb slow arousal that goes with movement.
    separation_design : bool
        Also fit design ``sep``: the primary design plus an outcome kernel (same span as the outcome kernels) at the
        choice lick of the regret trials of each class. Its variance inflation (regret windows, with vs without those
        kernels) and its plant fits say whether a lick-locked component can be told from an outcome-locked component
        that only regret trials have.
    trough_window_s : tuple
        Late kernels: window around the post-lick DA trough, 0.4-0.7 s after the lick, FIXED from Phase 1's raw
        trough at about 0.55 s (not chosen from these kernels).
    n_jobs : int
        Worker processes (one BLAS thread each).
    ci : float
        Interval across mice (t-based on the mouse values).
    """
    trial_rule: rev.TrialSetRule = field(default_factory=rev.TrialSetRule)
    sensitivity_rule: rev.TrialSetRule = field(
        default_factory=lambda: rev.TrialSetRule(auto_water="include", after_auto_water="include"))
    regret: rev.RegretDefinition = field(default_factory=lambda: rev.RegretDefinition(name="any"))
    min2: rev.RegretDefinition = field(default_factory=lambda: rev.RegretDefinition(name="min2", min_other_licks=2))
    early_max_s: float = 1.0
    bout_min_lat_s: float = 1.0
    bout_quiet_s: float = 1.0
    lick_rule: str = "default"
    regions: tuple = ("latNAcc", "PL")
    min_sessions: int = cfg.MIN_SESSIONS
    fs: float = 20.0
    span_cue: tuple = (-1.0, 2.0)
    span_outcome: tuple = (-1.0, 6.0)
    span_lick: tuple = (-0.5, 1.0)
    span_event: tuple = (-1.5, 2.5)
    me_lags_s: tuple = (-0.5, 1.0)
    fir_bin_s: float = 0.1
    cosine_spacing_s: float = 0.2
    ridge: float = 1e-3
    ridge_alternatives: tuple = (1.0, 10.0)
    cv_blocks: int = 5
    windows: tuple = (("before", -0.5, 0.0), ("after", 0.0, 1.0))
    min_events: int = 3
    plant_after: tuple = (0.0, 0.8)
    plant_before: tuple = (-0.5, 0.0)
    plant_sizes: tuple = (0.1, 0.25, 0.5)
    plant_grid: tuple = tuple(np.round(np.arange(0.05, 1.501, 0.05), 2).tolist())
    plant_outcome: tuple = (0.0, 1.5)
    outcome_plant_sizes: tuple = (0.25, 0.5, 1.0)
    dip_windows: tuple = (("latNAcc", 0.75, 1.25), ("PL", 1.95, 2.45))
    dip_baseline: tuple = (-0.2, 0.0)
    alpha_sign: float = 0.0125
    frac_mice: float = 0.75
    phase1_windows: str = os.path.join(rev._paths.SCRATCH, "main", "neural", "lick_trial_windows.parquet")
    phase1_dips: str = os.path.join(rev._paths.SCRATCH, "main", "neural", "dips.csv")
    dip_precue_reference: tuple = (("latNAcc", -0.40), ("PL", -0.20))
    full_designs: tuple = ("primary", "min2")
    lick_span_variants: tuple = (("wide", (-1.5, 2.5)), ("mid", (-1.0, 1.5)))
    me_lags_short_s: tuple = (-0.2, 0.5)
    separation_design: bool = True
    trough_window_s: tuple = (0.4, 0.7)
    n_jobs: int = 3
    ci: float = 0.95


# --------------------------------------------------------------------------------------
# events
# --------------------------------------------------------------------------------------
def event_table(trials: pd.DataFrame, licks: pd.DataFrame, s: ModelSettings) -> pd.DataFrame:
    """One row per responded trial: outcome class, trial-set flags (default and auto-water sensitivity), the event
    licks (default first other-spout lick, the two-or-more one, single / multi split) and the first late chosen-spout
    bout start.

    Returns
    -------
    DataFrame
        ``ses_idx, subject, trial, choice_lick, outcome (rew / unrew / auto), rpe, poor_fit, failure, success,
        failure_aw, success_aw, t_other, lat_other, t_min2, lat_min2, multi, t_bout, lat_bout, other_quiet``.
    """
    sets = rev.trial_sets(trials, s.trial_rule)
    sets_aw = rev.trial_sets(trials, s.sensitivity_rule)
    ev = rev.first_other_lick(trials, licks, s.regret, spout="other")
    ev2 = rev.first_other_lick(trials, licks, s.min2, spout="other")
    out = pd.DataFrame(dict(ses_idx=trials["ses_idx"].to_numpy(), subject=trials["subject"].astype(str).to_numpy(),
                            trial=trials["trial"].astype("int64").to_numpy()), index=trials.index)
    choice = trials["choice_lick_time"].to_numpy(float)
    out["choice_lick"] = np.where(np.isfinite(choice), choice, trials["choice_time"].to_numpy(float))
    auto = trials["auto_water"].to_numpy(bool)
    rew = trials["rewarded"].to_numpy(bool)
    out["outcome"] = np.where(auto, "auto", np.where(rew, "rew", "unrew"))
    out["rpe"] = trials["RPE_earned"].to_numpy(float)
    out["poor_fit"] = trials["poor_model_fit"].to_numpy(bool)
    out["failure"], out["success"] = sets["failure"].to_numpy(), sets["success"].to_numpy()
    out["failure_aw"], out["success_aw"] = sets_aw["failure"].to_numpy(), sets_aw["success"].to_numpy()
    out["t_other"], out["lat_other"] = ev["event_time"].to_numpy(), ev["event_lat"].to_numpy()
    out["t_min2"], out["lat_min2"] = ev2["event_time"].to_numpy(), ev2["event_lat"].to_numpy()
    out["multi"] = np.isfinite(out["t_other"]) & (np.abs(out["t_other"] - out["t_min2"]) < 1e-9)
    # first late chosen-spout bout start (raw quiet period on both spouts before it)
    m = (licks[f"kept_{s.lick_rule}"].to_numpy(bool) & licks["trial"].notna().to_numpy()
         & ~licks["is_choice_lick"].to_numpy(bool) & licks["same_spout"].fillna(False).to_numpy(bool)
         & (licks["t_from_choice"].to_numpy(float) >= s.bout_min_lat_s)
         & (licks["dt_prev_any"].to_numpy(float) >= s.bout_quiet_s))
    b = licks.loc[m, ["ses_idx", "trial", "time", "t_from_choice"]].sort_values(["ses_idx", "trial", "time"])
    b = b.groupby(["ses_idx", "trial"], sort=False).head(1)
    key = pd.MultiIndex.from_frame(out[["ses_idx", "trial"]])
    bk = pd.MultiIndex.from_arrays([b["ses_idx"].to_numpy(), b["trial"].astype("int64").to_numpy()])
    pos = key.get_indexer(bk)
    tb, lb = np.full(len(out), np.nan), np.full(len(out), np.nan)
    tb[pos[pos >= 0]] = b["time"].to_numpy()[pos >= 0]
    lb[pos[pos >= 0]] = b["t_from_choice"].to_numpy()[pos >= 0]
    out["t_bout"], out["lat_bout"] = tb, lb
    # is the first other-spout lick itself a bout start (same quiet rule)? for the late-lick comparison
    lk = licks[["ses_idx", "time", "dt_prev_any"]]
    q = pd.Series(lk["dt_prev_any"].to_numpy(), index=pd.MultiIndex.from_frame(lk[["ses_idx", "time"]]))
    q = q[~q.index.duplicated()]
    qi = pd.MultiIndex.from_arrays([out["ses_idx"].to_numpy(), out["t_other"].to_numpy()])
    out["other_quiet"] = q.reindex(qi).to_numpy() >= s.bout_quiet_s
    return out


def _lick_times(licks: pd.DataFrame, rule: str) -> Dict[str, Tuple[np.ndarray, np.ndarray]]:
    """Per session: every kept lick time, and every kept other-spout lick time (inside a trial interval)."""
    m = licks[f"kept_{rule}"].to_numpy(bool)
    l = licks.loc[m, ["ses_idx", "time", "same_spout", "trial"]]
    other = l["trial"].notna().to_numpy() & ~l["same_spout"].fillna(True).to_numpy(bool)
    out = {}
    for ses, idx in l.groupby("ses_idx", sort=False).indices.items():
        t = l["time"].to_numpy()[idx]
        out[ses] = (np.sort(t), np.sort(t[other[idx]]))
    return out


def session_events(ev: pd.DataFrame, go_cues: np.ndarray, licks_all: np.ndarray, licks_other: np.ndarray,
                   s: ModelSettings) -> Dict[str, dict]:
    """Event terms of every design for one session.

    Returns
    -------
    dict
        ``{design: {term: (times, weights or None, span)}}`` for designs ``primary`` (also used for ``cosine``),
        ``split``, ``min2``, ``autowater``.
    """
    ch = ev["choice_lick"].to_numpy(float)
    oc = ev["outcome"].to_numpy()
    poor = bool(ev["poor_fit"].any())
    base = {"go_cue": (go_cues, None, s.span_cue),
            "outcome_rew": (ch[oc == "rew"], None, s.span_outcome),
            "outcome_unrew": (ch[oc == "unrew"], None, s.span_outcome),
            "outcome_auto": (ch[oc == "auto"], None, s.span_outcome),
            "lick": (licks_all, None, s.span_lick),
            "other_lick": (licks_other, None, s.span_lick)}
    if not poor:      # RPE as a weighted event, centred within outcome (poor-fit sessions: RPE is NaN, term left out)
        for cls, name in (("rew", "rpe_rew"), ("unrew", "rpe_unrew")):
            v = ev["rpe"].to_numpy(float)[oc == cls]
            base[name] = (ch[oc == cls], v - np.nanmean(v) if len(v) else v, s.span_outcome)

    def interest(fail, succ, t, lat):
        early, late = lat < s.early_max_s, lat >= s.early_max_s
        return {"regret_early": t[fail & early], "regret_late": t[fail & late],
                "control_early": t[succ & early], "control_late": t[succ & late]}

    def bouts(fail, succ):
        tb = ev["t_bout"].to_numpy(float)
        return {"chosen_bout_fail": tb[fail & np.isfinite(tb)], "chosen_bout_succ": tb[succ & np.isfinite(tb)]}

    f, sc = ev["failure"].to_numpy(bool), ev["success"].to_numpy(bool)
    t, lat = ev["t_other"].to_numpy(float), ev["lat_other"].to_numpy(float)
    with np.errstate(invalid="ignore"):
        prim = {**interest(f, sc, t, lat), **bouts(f, sc)}
        multi = ev["multi"].to_numpy(bool)
        has = np.isfinite(t)
        split = dict(prim)
        del split["regret_early"], split["regret_late"]
        split.update({"early_single": t[f & has & ~multi & (lat < s.early_max_s)],
                      "early_multi": t[f & has & multi & (lat < s.early_max_s)],
                      "late_single": t[f & has & ~multi & (lat >= s.early_max_s)],
                      "late_multi": t[f & has & multi & (lat >= s.early_max_s)]})
        mn2 = {**interest(f, sc, ev["t_min2"].to_numpy(float), ev["lat_min2"].to_numpy(float)), **bouts(f, sc)}
        fa, sa = ev["failure_aw"].to_numpy(bool), ev["success_aw"].to_numpy(bool)
        aw = {**interest(fa, sa, t, lat), **bouts(fa, sa)}

    def full(extra):
        d = dict(base)
        for k, v in extra.items():
            d[k] = (v[np.isfinite(v)], None, s.span_event)
        return d

    # separation design: the primary design plus an outcome kernel on the regret trials of each class (choice lick of
    # the failures whose first other-spout lick is early / late): can a lick-locked part be told from an outcome-locked
    # part that only regret trials have?
    sep = full(prim)
    early_tr = f & np.isfinite(t) & (lat < s.early_max_s)
    late_tr = f & np.isfinite(t) & (lat >= s.early_max_s)
    sep["outcome_regret_early"] = (ch[early_tr], None, s.span_outcome)
    sep["outcome_regret_late"] = (ch[late_tr], None, s.span_outcome)
    out = {"primary": full(prim), "split": full(split), "min2": full(mn2), "autowater": full(aw), "sep": sep}
    # the same designs with the generic lick kernels over another span (design-artefact check at -0.5 s)
    for tag, span in s.lick_span_variants:
        for b in ("primary", "min2"):
            d = dict(out[b])
            d["lick"] = (licks_all, None, tuple(span))
            d["other_lick"] = (licks_other, None, tuple(span))
            out[f"{b}_{tag}"] = d
    return out


# --------------------------------------------------------------------------------------
# design
# --------------------------------------------------------------------------------------
def basis(span: Tuple[float, float], fs: float, kind: str, s: ModelSettings) -> Tuple[np.ndarray, np.ndarray]:
    """Sample lags (integers) and the basis matrix ``B`` (lags x functions) of a kernel span.

    ``fir``: boxcar bins of ``fir_bin_s`` over [start, stop). ``cosine``: raised cosines with centres from start to
    stop spaced ``cosine_spacing_s`` (:func:`shared.task_model.raised_cosine_basis`), so the span reaches one spacing
    beyond each end."""
    if kind == "fir":
        k = np.arange(int(round(span[0] * fs)), int(round(span[1] * fs)))
        w = max(int(round(s.fir_bin_s * fs)), 1)
        j = (k - k[0]) // w
        B = np.zeros((len(k), j.max() + 1))
        B[np.arange(len(k)), j] = 1.0
        return k, B
    n = int(round((span[1] - span[0]) / s.cosine_spacing_s)) + 1
    lags_s, B = tm.raised_cosine_basis(fs, (span[0], span[1]), n)
    return np.round(lags_s * fs).astype(int), B


def build_design(n: int, t0: float, fs: float, terms: Dict[str, tuple], kind: str, s: ModelSettings):
    """Sparse design (samples x columns) of the event terms plus an intercept (last column).

    Returns
    -------
    X : csr_matrix
    layout : dict
        ``{term: dict(cols=slice, lags=int array, B=array, n_events=int)}``; ``"intercept"`` the last column.
    missing : numpy.ndarray of bool
        Samples reached by a weighted event whose weight is NaN (removed from fits; review CHK-5).
    """
    rows, cols, vals, layout = [], [], [], {}
    c0 = 0
    missing = np.zeros(n, bool)
    for name, (times, weights, span) in terms.items():
        k, B = basis(span, fs, kind, s)
        times = np.asarray(times, float)
        w = np.ones(len(times)) if weights is None else np.asarray(weights, float)
        idx = np.round((times - t0) * fs).astype(np.int64)
        on_grid = (idx + k[-1] >= 0) & (idx + k[0] < n)
        bad = ~np.isfinite(w)
        for i in idx[bad & on_grid]:
            ii = i + k
            missing[ii[(ii >= 0) & (ii < n)]] = True
        idx, w = idx[on_grid & ~bad], w[on_grid & ~bad]
        kk, jj = np.nonzero(B)
        bv = B[kk, jj]
        r = (idx[:, None] + k[kk][None, :]).ravel()
        c = np.broadcast_to(c0 + jj[None, :], (len(idx), len(kk))).ravel()
        v = (w[:, None] * bv[None, :]).ravel()
        ok = (r >= 0) & (r < n)
        rows.append(r[ok]); cols.append(c[ok]); vals.append(v[ok])
        layout[name] = dict(cols=slice(c0, c0 + B.shape[1]), lags=k, B=B, n_events=int(len(idx)))
        c0 += B.shape[1]
    rows.append(np.arange(n)); cols.append(np.full(n, c0)); vals.append(np.ones(n))
    layout["intercept"] = dict(cols=slice(c0, c0 + 1))
    X = csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(n, c0 + 1))
    return X, layout, missing


def _gram(X: csr_matrix, E: Optional[np.ndarray], rows: np.ndarray, Y: np.ndarray, block: np.ndarray,
          n_blocks: int) -> dict:
    """Normal-equation pieces on ``rows`` (boolean): per block ``G`` (columns of X, then E), ``XtY``, ``YtY``,
    ``sumY``, ``n``. ``Y`` is (samples x k) with every column finite on ``rows``."""
    out = dict(G=[], XtY=[], YtY=[], sumY=[], n=[])
    if n_blocks == 1:
        block = np.zeros(len(rows), int)          # one block = every sample
    for b in range(n_blocks):
        r = np.flatnonzero(rows & (block == b))
        Xr = X[r]
        G = (Xr.T @ Xr).toarray()
        Yr = Y[r]
        XtY = np.asarray(Xr.T @ Yr)
        if E is not None:
            Er = E[r]
            XE = np.asarray(Xr.T @ Er)
            G = np.block([[G, XE], [XE.T, Er.T @ Er]])
            XtY = np.vstack([XtY, Er.T @ Yr])
        out["G"].append(G); out["XtY"].append(XtY)
        out["YtY"].append((Yr * Yr).sum(0)); out["sumY"].append(Yr.sum(0)); out["n"].append(len(r))
    return {k: np.array(v) for k, v in out.items()}


def _solve(G: np.ndarray, b: np.ndarray, keep: np.ndarray, ridge: float) -> np.ndarray:
    """Ridge solution on the columns in ``keep`` (others 0)."""
    beta = np.zeros((G.shape[0],) + b.shape[1:])
    Gk = G[np.ix_(keep, keep)]
    beta[keep] = np.linalg.solve(Gk + ridge * np.eye(len(keep)), b[keep])
    return beta


def _cv_r2(st: dict, keep: np.ndarray, ridge: float) -> np.ndarray:
    """Held-out explained variance per response column: blocks left out in turn, scored on the left-out block
    (around the training mean)."""
    Gt, Bt = st["G"].sum(0), st["XtY"].sum(0)
    ss_res = np.zeros(Bt.shape[1]); ss_tot = np.zeros(Bt.shape[1])
    for f in range(len(st["n"])):
        if st["n"][f] == 0:
            continue
        beta = _solve(Gt - st["G"][f], Bt - st["XtY"][f], keep, ridge)
        Gf, bf = st["G"][f], st["XtY"][f]
        ss_res += st["YtY"][f] - 2 * np.einsum("ij,ij->j", beta, bf) + np.einsum("ij,ik,kj->j", beta, Gf, beta)
        ntr = st["n"].sum() - st["n"][f]
        mu = (st["sumY"].sum(0) - st["sumY"][f]) / max(ntr, 1)
        ss_tot += st["YtY"][f] - 2 * mu * st["sumY"][f] + st["n"][f] * mu ** 2
    return 1.0 - ss_res / ss_tot


def _kernel(beta: np.ndarray, lay: dict) -> np.ndarray:
    return lay["B"] @ beta[lay["cols"]]


def _win(kern: np.ndarray, lags: np.ndarray, fs: float, a: float, b: float) -> float:
    t = lags / fs
    m = (t >= a - 1e-9) & (t < b - 1e-9)
    return float(np.mean(kern[m])) if m.any() else np.nan


def _bump(t: np.ndarray, support: Tuple[float, float]) -> np.ndarray:
    """One raised-cosine bump over ``support`` (peak 1 at its centre, 0 outside)."""
    c, h = (support[0] + support[1]) / 2, (support[1] - support[0]) / 2
    u = (t - c) / h
    return np.where(np.abs(u) < 1, 0.5 * (1 + np.cos(np.pi * u)), 0.0)


def _plant_trace(n: int, t0: float, fs: float, times: np.ndarray, support: Tuple[float, float]) -> np.ndarray:
    """Sum over events of a unit dip (peak -1) of the bump shape at ``times + t``."""
    k = np.arange(int(np.floor(support[0] * fs)), int(np.ceil(support[1] * fs)) + 1)
    shape = -_bump(k / fs, support)
    p = np.zeros(n)
    idx = np.round((np.asarray(times, float) - t0) * fs).astype(np.int64)
    for i in idx:
        ii = i + k
        ok = (ii >= 0) & (ii < n)
        np.add.at(p, ii[ok], shape[ok])
    return p


# --------------------------------------------------------------------------------------
# one session (worker)
# --------------------------------------------------------------------------------------
def fit_session(args) -> dict:
    """All fits of one session. ``args = (ses_idx, ev_session, licks_all, licks_other, channels, s)``.

    Returns
    -------
    dict
        ``kernels`` rows (one per channel / ME, design, model, ridge, term), ``cv`` rows, ``plants`` rows, ``vif`` rows,
        ``events`` (counts per term and design).
    """
    ses, ev, licks_all, licks_other, channels, s = args
    rec = rev.load_record(ses, check=False)
    n, t0, fs = int(rec["n"]), float(rec["t0"]), float(rec["fs"])
    go = rec["trials"]["goCue_start_time_in_session"].to_numpy(float)
    go = go[np.isfinite(go)]
    designs = session_events(ev, go, licks_all, licks_other, s)
    me = None if rec["me"] is None else np.asarray(rec["me"], float)
    E = tm.lagged_columns(me, fs, s.me_lags_s) if me is not None else None
    me_ok = None if E is None else np.isfinite(E).all(1)
    block = np.minimum((np.arange(n) * s.cv_blocks) // n, s.cv_blocks - 1)
    keep_terms = set(EVENT_TERMS) | set(CONTEXT_TERMS) | set(SPLIT_TERMS) | {"outcome_regret_early",
                                                                             "outcome_regret_late"}
    out = dict(kernels=[], cv=[], plants=[], vif=[], events=[])
    ys = {c: np.asarray(rec["z"][c], float) for c in channels}

    def record_kernels(beta, lay, src, design, model, ridge, n_samples):
        for term, L in lay.items():
            if term not in keep_terms:
                continue
            k = _kernel(beta, L)
            row = dict(ses_idx=ses, source=src, design=design, model=model, ridge=ridge, term=term,
                       n_events=L["n_events"], n_samples=n_samples, lags=L["lags"] / fs, kernel=k)
            for wn, a, b in s.windows:
                row[wn] = _win(k, L["lags"], fs, a, b)
            out["kernels"].append(row)

    span_designs = [f"{b}_{tag}" for tag, _ in s.lick_span_variants for b in ("primary", "min2")]
    short_lag = np.arange(int(round(s.me_lags_s[0] * fs)), int(round(s.me_lags_s[1] * fs)) + 1) / fs
    short_cols = np.flatnonzero((short_lag >= s.me_lags_short_s[0] - 1e-9) & (short_lag <= s.me_lags_short_s[1] + 1e-9))
    for design, kind in ((("primary", "fir"), ("cosine", "cosine"), ("split", "fir"), ("min2", "fir"),
                          ("autowater", "fir"), ("sep", "fir")) + tuple((d, "fir") for d in span_designs)):
        terms = designs["primary" if design == "cosine" else design]
        X, lay, miss = build_design(n, t0, fs, terms, kind, s)
        if design in ("primary", "split", "min2", "cosine"):
            out["events"] += [dict(ses_idx=ses, design=design, term=t, n_events=L["n_events"])
                              for t, L in lay.items() if t != "intercept"]
        nx = X.shape[1]
        span_design = design in span_designs        # lick-kernel span variants: CV, VIF and ME, no plants
        full_design = design in s.full_designs or span_design   # CV, VIF; ME as a response for full_designs only
        plant_design = design in s.full_designs or design == "sep"   # the separation design: plants and VIF only
        if design == "sep" and not s.separation_design:
            continue
        tcol = "t_min2" if design == "min2" else "t_other"
        # sources: channels with their own masks; ME as a response (full designs only)
        srcs = list(channels) + (["ME"] if (me is not None and design in s.full_designs) else [])
        for src in srcs:
            y = me if src == "ME" else ys[src]
            rows_all = np.isfinite(y) & ~miss
            # (a) no ME, every finite sample (all sessions)
            if src != "ME":
                Y = np.c_[np.where(rows_all, y, 0.0)]
                plants = {}
                if plant_design:
                    for cls in ("regret_early", "regret_late"):
                        if not lay[cls]["n_events"]:
                            continue
                        lat_mask = (ev["failure"].to_numpy(bool) & np.isin(ev[tcol].to_numpy(float), terms[cls][0]))
                        ch_times = ev["choice_lick"].to_numpy(float)[lat_mask]
                        plants[(cls, "after")] = _plant_trace(n, t0, fs, terms[cls][0], s.plant_after)
                        plants[(cls, "before")] = _plant_trace(n, t0, fs, terms[cls][0], s.plant_before)
                        plants[(cls, "outcome")] = _plant_trace(n, t0, fs, ch_times, s.plant_outcome)
                    for key, p in plants.items():
                        Y = np.c_[Y, np.where(rows_all, p, 0.0)]
                st = _gram(X, None, rows_all, Y, block, s.cv_blocks if full_design else 1)
                G, B = st["G"].sum(0), st["XtY"].sum(0)
                ridges = (s.ridge,) + (tuple(s.ridge_alternatives) if design == "primary" else ())
                allc = np.arange(nx)
                for rg in ridges:
                    beta = _solve(G, B, allc, rg)
                    record_kernels(beta[:, 0], lay, src, design, "noME_all", rg, int(rows_all.sum()))
                    if plant_design and rg == s.ridge:
                        # plants: fit of each plant alone (linearity), window means of the regret kernel
                        for j, (key, p) in enumerate(plants.items()):
                            cls, shape = key
                            kp = _kernel(beta[:, 1 + j], lay[cls])
                            # what a lick-aligned average of the plant itself shows (the planted value)
                            ev_t = terms[cls][0]
                            lags = lay[cls]["lags"]
                            idx = np.round((ev_t - t0) * fs).astype(np.int64)
                            seg = np.full((len(idx), len(lags)), np.nan)
                            for i_e, i0 in enumerate(idx):
                                ii = i0 + lags
                                ok = (ii >= 0) & (ii < n)
                                seg[i_e, ok] = np.where(rows_all[ii[ok]], p[ii[ok]], np.nan)
                            planted = np.nanmean(seg, 0)
                            row = dict(ses_idx=ses, design=design, source=src, term=cls, plant=shape, n_events=len(ev_t),
                                       lags=lags / fs, recovered=kp, planted=planted)
                            for wn, a, b in s.windows:
                                row[f"rec_{wn}"] = _win(kp, lags, fs, a, b)
                                row[f"plant_{wn}"] = _win(planted, lags, fs, a, b)
                            # the outcome plant's share in the unrewarded outcome kernel
                            ko = _kernel(beta[:, 1 + j], lay["outcome_unrew"])
                            row["outcome_kernel_peak"] = float(ko.min())
                            oc = f"outcome_{cls}"
                            row["outcome_regret_kernel_peak"] = float(_kernel(beta[:, 1 + j], lay[oc]).min()) \
                                if oc in lay else np.nan
                            out["plants"].append(row)
                if full_design:
                    # held-out explained variance with and without the regret kernels
                    no_reg = np.setdiff1d(allc, np.r_[np.arange(nx)[lay["regret_early"]["cols"]],
                                                      np.arange(nx)[lay["regret_late"]["cols"]]])
                    st1 = {k: (v[..., :1] if k in ("XtY",) else (v[:, :1] if k in ("YtY", "sumY") else v))
                           for k, v in st.items()}
                    r_full, r_red = _cv_r2(st1, allc, s.ridge)[0], _cv_r2(st1, no_reg, s.ridge)[0]
                    out["cv"].append(dict(ses_idx=ses, design=design, source=src, model="noME_all", r2_full=r_full,
                                          r2_without_regret=r_red))
                if plant_design or span_design:
                    # variance inflation of the regret windows by the unrewarded outcome kernels, and by the generic
                    # lick kernels (identifiability of the event kernels against the lick kernels' span)
                    Ginv_full = np.linalg.inv(G + s.ridge * np.eye(nx))
                    no_out = np.setdiff1d(allc, np.concatenate(
                        [np.arange(nx)[lay[t]["cols"]] for t in
                         (("outcome_regret_early", "outcome_regret_late") if design == "sep"
                          else ("outcome_unrew", "rpe_unrew")) if t in lay]))
                    Gr = G[np.ix_(no_out, no_out)] + s.ridge * np.eye(len(no_out))
                    Ginv_red = np.zeros_like(Ginv_full)
                    Ginv_red[np.ix_(no_out, no_out)] = np.linalg.inv(Gr)
                    no_lick = np.setdiff1d(allc, np.concatenate([np.arange(nx)[lay[t]["cols"]]
                                                                 for t in ("lick", "other_lick") if t in lay]))
                    Ginv_nl = np.zeros_like(Ginv_full)
                    Ginv_nl[np.ix_(no_lick, no_lick)] = np.linalg.inv(G[np.ix_(no_lick, no_lick)]
                                                                      + s.ridge * np.eye(len(no_lick)))
                    # condition number of the design (columns scaled to unit norm; used columns only)
                    dg = np.sqrt(np.diag(G))
                    used = dg > 0
                    cond = float(np.linalg.cond(G[np.ix_(used, used)] / np.outer(dg[used], dg[used])))
                    sig2 = (st["YtY"].sum(0)[0] - B[:, 0] @ _solve(G, B[:, :1], allc, s.ridge)[:, 0]) \
                        / max(rows_all.sum() - nx, 1)
                    for cls in EVENT_TERMS:
                        L = lay[cls]
                        if L["n_events"] == 0:
                            continue
                        for wn, a, b in s.windows:
                            t_l = L["lags"] / fs
                            w = ((t_l >= a - 1e-9) & (t_l < b - 1e-9)).astype(float)
                            c = np.zeros(nx)
                            c[L["cols"]] = (w / w.sum()) @ L["B"]
                            vf, vr, vl = c @ Ginv_full @ c, c @ Ginv_red @ c, c @ Ginv_nl @ c
                            out["vif"].append(dict(ses_idx=ses, design=design, source=src, term=cls, window=wn,
                                                   n_events=L["n_events"], var_full=vf, var_without_outcome=vr,
                                                   vif=vf / vr, var_without_lick=vl, vif_lick=vf / vl,
                                                   cond=cond, n_cols=int(used.sum()),
                                                   se_iid=float(np.sqrt(sig2 * vf))))
            # (b) ME sessions: with and without ME on identical samples
            if E is not None and (design in ("primary", "split", "min2") or span_design):
                rows_j = rows_all & me_ok
                st = _gram(X, np.where(me_ok[:, None], E, 0.0), rows_j, np.c_[np.where(rows_j, y, 0.0)], block,
                           s.cv_blocks if full_design else 1)
                G, B = st["G"].sum(0), st["XtY"].sum(0)
                ntot = G.shape[0]
                allc, noME = np.arange(ntot), np.arange(nx)
                me_short = np.r_[noME, nx + short_cols]
                models = (("ME_same", allc), ("ME_short_same", me_short), ("noME_same", noME)) if src != "ME" \
                    else (("noME_same", noME),)
                for model, keep in models:
                    beta = _solve(G, B, keep, s.ridge)
                    record_kernels(beta[:, 0], lay, src, design, model, s.ridge, int(rows_j.sum()))
                if full_design and src != "ME":
                    reg = np.r_[np.arange(nx)[lay["regret_early"]["cols"]], np.arange(nx)[lay["regret_late"]["cols"]]]
                    out["cv"].append(dict(
                        ses_idx=ses, design=design, source=src, model="same", r2_full=_cv_r2(st, allc, s.ridge)[0],
                        r2_without_regret=_cv_r2(st, np.setdiff1d(allc, reg), s.ridge)[0],
                        r2_noME=_cv_r2(st, noME, s.ridge)[0], r2_ME_short=_cv_r2(st, me_short, s.ridge)[0],
                        r2_noME_without_regret=_cv_r2(st, np.setdiff1d(noME, reg), s.ridge)[0]))
    return out


# --------------------------------------------------------------------------------------
# inputs and the run over sessions
# --------------------------------------------------------------------------------------
def select_sites(index: pd.DataFrame, s: ModelSettings) -> pd.DataFrame:
    """Sites (mouse, channel) of the regions with at least ``min_sessions`` session records with the channel."""
    rows = [(r.ses_idx, str(r.subject), c) for r in index.itertuples() for c in r.channels.split(";") if c]
    tab = pd.DataFrame(rows, columns=["ses_idx", "subject", "channel"])
    tab["region"] = [cfg.region_of(c) for c in tab["channel"]]
    sites = tab.groupby(["subject", "channel", "region"])["ses_idx"].nunique().rename("n_sessions").reset_index()
    sites["kept"] = (sites["n_sessions"] >= s.min_sessions) & sites["region"].isin(s.regions)
    return sites


#: settings that only change the summaries, not the per-session fits (left out of the cache key)
SUMMARY_ONLY = ("phase1_windows", "phase1_dips", "dip_precue_reference", "dip_windows", "dip_baseline", "alpha_sign",
                "frac_mice", "ci", "n_jobs", "trough_window_s", "plant_sizes", "plant_grid", "outcome_plant_sizes",
                "min_events")


def _cache_key(s: ModelSettings) -> str:
    import hashlib
    d = {k: v for k, v in dataclasses.asdict(s).items() if k not in SUMMARY_ONLY}
    d = json.dumps(_jsonable(d), sort_keys=True)
    return hashlib.sha1(d.encode()).hexdigest()[:12]


def run_sessions(s: ModelSettings, out_dir: str = OUT_DIR, sessions: Optional[Sequence[str]] = None,
                 log=print) -> dict:
    """Fit every session (cached per session under ``out_dir/session_cache/<settings key>/``)."""
    tabs = rev.load_tables(which=("trials", "licks"))
    trials, licks = tabs["trials"], tabs["licks"]
    index = rev.records_index()
    sites = select_sites(index, s)
    ev = event_table(trials, licks, s)
    lt = _lick_times(licks, s.lick_rule)
    kept = sites[sites.kept]
    chan = kept.merge(pd.DataFrame([(r.ses_idx, c) for r in index.itertuples() for c in r.channels.split(";") if c],
                                   columns=["ses_idx", "channel"]), on="channel")
    chan = chan[chan.ses_idx.str.split("_").str[0] == chan.subject]
    in_sets = set(ev.loc[ev.failure | ev.success, "ses_idx"])
    in_sets_aw = set(ev.loc[ev.failure_aw | ev.success_aw, "ses_idx"])
    todo = sorted(set(chan.ses_idx) & (in_sets | in_sets_aw))
    if sessions is not None:
        todo = [x for x in todo if x in set(sessions)]
    cdir = os.path.join(out_dir, CACHE_DIR_NAME, _cache_key(s))
    os.makedirs(cdir, exist_ok=True)
    jobs = []
    for ses in todo:
        if os.path.exists(os.path.join(cdir, f"{ses}.pkl")):
            continue
        e = ev[ev.ses_idx == ses]
        la, lo = lt.get(ses, (np.array([]), np.array([])))
        jobs.append((ses, e, la, lo, sorted(chan.loc[chan.ses_idx == ses, "channel"]), s))
    log(f"sessions to fit {len(jobs)} of {len(todo)} (others cached)")
    t_start = time.time()
    if jobs:
        with ProcessPoolExecutor(s.n_jobs) as ex:
            for i, res in enumerate(ex.map(fit_session, jobs, chunksize=1)):
                ses = jobs[i][0]
                tmp = os.path.join(cdir, f"{ses}.pkl.tmp")
                with open(tmp, "wb") as fh:
                    pickle.dump(res, fh, protocol=4)
                os.replace(tmp, os.path.join(cdir, f"{ses}.pkl"))
                if (i + 1) % 20 == 0:
                    log(f"  {i + 1}/{len(jobs)} sessions fitted, {time.time() - t_start:.0f}s")
    res = dict(kernels=[], cv=[], plants=[], vif=[], events=[])
    for ses in todo:
        with open(os.path.join(cdir, f"{ses}.pkl"), "rb") as fh:
            r = pickle.load(fh)
        for k in res:
            res[k] += r[k]
    out = {k: pd.DataFrame(v) for k, v in res.items()}
    subj = dict(zip(index.ses_idx, index.subject.astype(str)))
    for k in out:
        if len(out[k]):
            out[k]["subject"] = out[k]["ses_idx"].map(subj)
            if "source" in out[k]:
                out[k]["region"] = [("ME" if c == "ME" else cfg.region_of(c)) for c in out[k]["source"]]
    return dict(fits=out, ev=ev, sites=sites, index=index, chan=chan, todo=todo)


# --------------------------------------------------------------------------------------
# session -> site -> mouse
# --------------------------------------------------------------------------------------
def mouse_test(v: np.ndarray, ci: float = 0.95) -> dict:
    """Mean, t-interval, Wilcoxon signed-rank p against 0 and mice negative / n over the finite mouse values."""
    v = np.asarray(v, float)
    v = v[np.isfinite(v)]
    n = len(v)
    mean, p, _ = sst.wilcoxon_animals(v)
    h = stats.t.ppf(0.5 + ci / 2, n - 1) * v.std(ddof=1) / np.sqrt(n) if n >= 2 else np.nan
    return dict(n_mice=n, mean=mean, ci_lo=mean - h, ci_hi=mean + h, p=p, n_neg=int((v < 0).sum()))


def _usable(k: pd.DataFrame, s: ModelSettings) -> pd.DataFrame:
    """Kernel rows that enter summaries: event terms need ``min_events`` events in the session."""
    ev_term = k["term"].isin(EVENT_TERMS + SPLIT_TERMS)
    return k[~ev_term | (k["n_events"] >= s.min_events)]


def mouse_values(k: pd.DataFrame, s: ModelSettings, value_cols: Sequence[str] = ("before", "after"),
                 by: Sequence[str] = ("region", "design", "model", "ridge", "term")) -> pd.DataFrame:
    """Session -> site (mouse, channel) -> mouse means of window values and kernels.

    Returns ``by + subject, <value_cols>, kernel (array), n_sessions, n_sites, n_events``."""
    k = _usable(k, s)
    by = list(by)
    rows = []
    for key, g in k.groupby(by + ["subject"], sort=True):
        site_vals, site_k = [], []
        for _, gs in g.groupby("source"):
            site_vals.append(gs[list(value_cols)].mean().to_numpy())
            site_k.append(np.nanmean(np.stack(gs["kernel"].to_numpy()), 0))
        rows.append(dict(zip(by + ["subject"], key), **dict(zip(value_cols, np.mean(site_vals, 0))),
                         kernel=np.mean(site_k, 0), lags=g["lags"].iloc[0], n_sessions=g["ses_idx"].nunique(),
                         n_sites=g["source"].nunique(), n_events=int(g.groupby("ses_idx")["n_events"].first().sum())))
    return pd.DataFrame(rows)


def summarize(mv: pd.DataFrame, s: ModelSettings, by: Sequence[str] = ("region", "design", "model", "ridge", "term"),
              value_cols: Sequence[str] = ("before", "after")) -> pd.DataFrame:
    """Tests across mice per group and window."""
    rows = []
    for key, g in mv.groupby(list(by), sort=False):
        for w in value_cols:
            r = dict(zip(by, key), window=w, **mouse_test(g[w].to_numpy(), s.ci),
                     n_sessions=int(g["n_sessions"].sum()), n_sites=int(g["n_sites"].sum()),
                     n_events=int(g["n_events"].sum()))
            rows.append(r)
    return pd.DataFrame(rows)


def differences(mv: pd.DataFrame, s: ModelSettings, pairs: Sequence[Tuple[str, str]],
                by: Sequence[str] = ("region", "design", "model", "ridge")) -> pd.DataFrame:
    """Per mouse ``a - b`` of window means (mice with both), then tests across mice."""
    rows = []
    for key, g in mv.groupby(list(by), sort=False):
        piv = {w: g.pivot_table(index="subject", columns="term", values=w) for w in ("before", "after")}
        for a, b in pairs:
            for w, p in piv.items():
                if a not in p or b not in p:
                    continue
                d = (p[a] - p[b]).dropna()
                rows.append(dict(zip(by, key), contrast=f"{a} - {b}", window=w, **mouse_test(d.to_numpy(), s.ci)))
    return pd.DataFrame(rows)


DIFF_PAIRS = (("regret_early", "control_early"), ("regret_late", "control_late"),
              ("regret_late", "chosen_bout_fail"), ("chosen_bout_fail", "chosen_bout_succ"),
              ("regret_early", "regret_late"))


def section_kernels(fits: dict, s: ModelSettings) -> dict:
    """Mouse values, tests and differences of every design / model / ridge; held-out explained variance."""
    k = fits["kernels"]
    mv = mouse_values(k, s)
    summ = summarize(mv, s)
    diffs = differences(mv, s, DIFF_PAIRS + (("early_single", "early_multi"), ("late_single", "late_multi")))
    cv = fits["cv"].copy()
    cv["delta_r2_regret"] = cv["r2_full"] - cv["r2_without_regret"]
    if "r2_noME" in cv:
        cv["delta_r2_me"] = cv["r2_full"] - cv["r2_noME"]
        cv["delta_r2_me_short"] = cv["r2_ME_short"] - cv["r2_noME"]
        cv["delta_r2_regret_noME"] = cv["r2_noME"] - cv["r2_noME_without_regret"]
    cols = [c for c in ("r2_full", "r2_without_regret", "delta_r2_regret", "r2_noME", "delta_r2_regret_noME",
                        "delta_r2_me", "r2_ME_short", "delta_r2_me_short") if c in cv]
    cvm = []
    for (design, reg, model), g in cv.groupby(["design", "region", "model"]):
        site = g.groupby(["subject", "source"])[cols].mean().reset_index()
        mouse = site.groupby("subject")[cols].mean()
        for c in cols:
            if mouse[c].notna().any():
                cvm.append(dict(design=design, region=reg, model=model, measure=c, n_sessions=g.ses_idx.nunique(),
                                **mouse_test(mouse[c].to_numpy(), s.ci), median_mouse=float(mouse[c].median())))
    return dict(mouse=mv, summary=summ, differences=diffs, cv=cv, cv_summary=pd.DataFrame(cvm))


def _phase1_dips(s: ModelSettings) -> pd.DataFrame:
    """Phase 1's per-mouse omission dips (``region, subject, dip``), or an empty frame if the table is absent."""
    return pd.read_csv(s.phase1_dips) if os.path.exists(s.phase1_dips) else pd.DataFrame(columns=["region", "dip"])


def omission_dip(mv: pd.DataFrame, s: ModelSettings) -> pd.DataFrame:
    """Per mouse, the model's unrewarded outcome kernel in Phase 1's dip window below its -0.2-0 s level (the
    reference for criterion 4), primary design without ME."""
    rows = []
    g = mv[(mv.design == "primary") & (mv.model == "noME_all") & (mv.ridge == s.ridge) & (mv.term == "outcome_unrew")]
    win = {r: (a, b) for r, a, b in s.dip_windows}
    for r in g.itertuples():
        if r.region not in win:
            continue
        lags = np.round(r.lags * s.fs).astype(int)
        a, b = win[r.region]
        rows.append(dict(region=r.region, subject=r.subject,
                         dip=_win(r.kernel, lags, s.fs, a, b) - _win(r.kernel, lags, s.fs, *s.dip_baseline)))
    return pd.DataFrame(rows)


def section_recovery(fits: dict, mv: pd.DataFrame, s: ModelSettings) -> dict:
    """Recovery of planted lick-locked dips and leak of a planted outcome-locked dip (primary design, no ME, all
    sessions), and the variance inflation of the regret windows.

    Per mouse: the observed regret kernel window mean, plus A times the window mean of the fit of the unit plant
    (session -> site -> mouse, sessions with >= ``min_events`` events). A size "passes" when, across mice, p <
    ``alpha_sign`` and at least ``frac_mice`` of mice are negative. Two versions: on the observed values (as the data
    are) and noise only (the observed values minus their across-mouse mean, so the real effect is removed and only
    the spread across mice remains).
    """
    pl = fits["plants"]
    pl = pl[pl["n_events"] >= s.min_events]
    rows, grid_rows, leak_rows = [], [], []
    for (design, reg, term, plant), g in pl.groupby(["design", "region", "term", "plant"]):
        obs = mv[(mv.design == design) & (mv.model == "noME_all") & (mv.ridge == s.ridge)]
        cols = ["rec_before", "rec_after", "plant_before", "plant_after", "outcome_kernel_peak",
                "outcome_regret_kernel_peak"]
        site = g.groupby(["subject", "source"])[cols].mean().reset_index()
        mouse = site.groupby("subject")[cols].mean()
        o = obs[(obs.region == reg) & (obs.term == term)].set_index("subject")[["before", "after"]]
        mouse = mouse.join(o, how="inner")
        key = dict(design=design, region=reg, term=term)
        for w in ("before", "after"):
            rec, pla = mouse[f"rec_{w}"].to_numpy(), mouse[f"plant_{w}"].to_numpy()
            ov = mouse[w].to_numpy()
            if plant in ("after", "before"):
                for A in s.plant_sizes:
                    t_obs = mouse_test(ov + A * rec, s.ci)
                    t_noise = mouse_test(ov - np.nanmean(ov) + A * rec, s.ci)
                    rows.append(dict(**key, plant=plant, window=w, size_peak=A,
                                     planted_window_mean=float(A * np.mean(pla)),
                                     recovered_window_mean=float(A * np.mean(rec)),
                                     recovery_fraction=float(np.mean(rec) / np.mean(pla)) if np.mean(pla) else np.nan,
                                     observed_mean=float(np.mean(ov)),
                                     **{f"with_plant_{k}": v for k, v in t_obs.items()},
                                     **{f"noise_only_{k}": v for k, v in t_noise.items()}))
                for A in s.plant_grid:
                    for ver, base in (("observed", ov), ("noise_only", ov - np.nanmean(ov))):
                        t = mouse_test(base + A * rec, s.ci)
                        ok = (t["p"] < s.alpha_sign) and (t["n_neg"] >= s.frac_mice * t["n_mice"])
                        grid_rows.append(dict(**key, plant=plant, window=w, version=ver,
                                              size_peak=A, planted_window_mean=float(A * np.mean(pla)),
                                              passes=bool(ok), p=t["p"], n_neg=t["n_neg"], n_mice=t["n_mice"]))
            else:
                for A in s.outcome_plant_sizes:
                    t = mouse_test(ov + A * rec, s.ci)
                    leak_rows.append(dict(
                        **key, window=w, size_peak=A, n_mice=len(mouse),
                        naive_lick_aligned=float(A * np.mean(pla)), leaked_into_kernel=float(A * np.mean(rec)),
                        leak_fraction=float(np.mean(rec) / np.mean(pla)) if np.mean(pla) != 0 else np.nan,
                        leak_fraction_median_mouse=float(np.nanmedian(
                            np.where(np.abs(pla) > 1e-6, rec / np.where(np.abs(pla) > 1e-6, pla, 1.0), np.nan)))
                        if (np.abs(pla) > 1e-6).any() else np.nan,
                        unrew_outcome_kernel_peak=float(A * np.mean(mouse["outcome_kernel_peak"])),
                        regret_outcome_kernel_peak=float(A * np.nanmean(mouse["outcome_regret_kernel_peak"]))
                        if mouse["outcome_regret_kernel_peak"].notna().any() else np.nan,
                        obs_plus_leak_mean=t["mean"], obs_plus_leak_p=t["p"], obs_plus_leak_n_neg=t["n_neg"]))
    grid = pd.DataFrame(grid_rows)
    smallest = []
    kcols = ["design", "region", "term", "plant", "window", "version"]
    for key, g in grid.groupby(kcols):
        g = g.sort_values("size_peak")
        passed = g["passes"].to_numpy()
        # the smallest size from which every larger size of the grid also passes
        idx = np.flatnonzero(~passed)
        first = 0 if not len(idx) else idx[-1] + 1
        A = g["size_peak"].to_numpy()[first] if first < len(g) else np.nan
        Aw = g["planted_window_mean"].to_numpy()[first] if first < len(g) else np.nan
        smallest.append(dict(zip(kcols, key), smallest_peak=A, smallest_window_mean=Aw,
                             grid_max=float(g["size_peak"].max())))
    vif = fits["vif"]
    vif_s = vif[vif.n_events >= s.min_events].groupby(["design", "region", "term", "window"]).agg(
        n_sessions=("ses_idx", "nunique"), vif_median=("vif", "median"), vif_q25=("vif", lambda x: x.quantile(.25)),
        vif_q75=("vif", lambda x: x.quantile(.75)), se_iid_median=("se_iid", "median"),
        vif_lick_median=("vif_lick", "median"), vif_lick_q75=("vif_lick", lambda x: x.quantile(.75)),
        cond_median=("cond", "median")).reset_index()
    return dict(recovery=pd.DataFrame(rows), recovery_grid=grid, smallest=pd.DataFrame(smallest),
                leak=pd.DataFrame(leak_rows), vif=vif_s)


def section_ne_movement(mv: pd.DataFrame, s: ModelSettings) -> dict:
    """Regret kernels with and without ME on the same sessions (per mouse, remaining fraction), and Phase 1's
    trial-wise lick-aligned difference regressed on the ME difference (per mouse: intercept = the signal difference at
    zero ME difference)."""
    g = mv[mv.design.isin(s.full_designs) & (mv.ridge == s.ridge)
           & mv.model.isin(["ME_same", "ME_short_same", "noME_same"])]
    rows = []
    for (design, reg, term), gg in g.groupby(["design", "region", "term"]):
        if term not in EVENT_TERMS:
            continue
        for w in ("before", "after"):
            p = gg.pivot_table(index="subject", columns="model", values=w).dropna()
            if p.empty or "ME_same" not in p:
                continue
            t_with, t_wo = mouse_test(p["ME_same"].to_numpy(), s.ci), mouse_test(p["noME_same"].to_numpy(), s.ci)
            t_sh = mouse_test(p["ME_short_same"].to_numpy(), s.ci) if "ME_short_same" in p else \
                dict(mean=np.nan, ci_lo=np.nan, ci_hi=np.nan, p=np.nan, n_neg=0)
            gm = gg[gg.model == "ME_same"]
            rows.append(dict(design=design, region=reg, term=term, window=w, n_mice=len(p),
                             n_sites=int(gm.n_sites.sum()), n_sessions=int(gm.n_sessions.sum()),
                             n_events=int(gm.n_events.sum()),
                             without_me=t_wo["mean"], without_me_ci_lo=t_wo["ci_lo"], without_me_ci_hi=t_wo["ci_hi"],
                             without_me_p=t_wo["p"], without_me_n_neg=t_wo["n_neg"],
                             with_me_short=t_sh["mean"], with_me_short_ci_lo=t_sh["ci_lo"],
                             with_me_short_ci_hi=t_sh["ci_hi"], with_me_short_p=t_sh["p"],
                             with_me_short_n_neg=t_sh["n_neg"],
                             remaining_fraction_short=t_sh["mean"] / t_wo["mean"] if t_wo["mean"] else np.nan,
                             with_me=t_with["mean"], with_me_ci_lo=t_with["ci_lo"],
                             with_me_ci_hi=t_with["ci_hi"], with_me_p=t_with["p"], with_me_n_neg=t_with["n_neg"],
                             remaining_fraction=t_with["mean"] / t_wo["mean"] if t_wo["mean"] else np.nan,
                             change=float((p["ME_same"] - p["noME_same"]).mean()),
                             change_p=mouse_test((p["ME_same"] - p["noME_same"]).to_numpy(), s.ci)["p"]))
    reg_rows = []
    if os.path.exists(s.phase1_windows):
        d = pd.read_parquet(s.phase1_windows)
        d = d[(d.matching == "full") & d.window.isin(["before", "after"]) & d.cls.isin(["early", "late"])]
        me = d[d.source == "ME"][["ses_idx", "cls", "window", "L", "diff"]].rename(columns={"diff": "me_diff"})
        sig = d[~d.source.isin(["ME", "lick_chosen", "lick_other"])].copy()
        sig["region"] = [cfg.region_of(c) for c in sig.source]
        j = sig.merge(me, on=["ses_idx", "cls", "window", "L"]).dropna(subset=["diff", "me_diff"])
        for (reg, cls, w), gg in j.groupby(["region", "cls", "window"]):
            ints, slopes, raws = [], [], []
            for subj, gm in gg.groupby("subject"):
                if len(gm) < 10:
                    continue
                X = np.c_[np.ones(len(gm)), gm["me_diff"].to_numpy()]
                beta, *_ = np.linalg.lstsq(X, gm["diff"].to_numpy(), rcond=None)
                ints.append(beta[0]); slopes.append(beta[1]); raws.append(gm["diff"].mean())
            ti, tr = mouse_test(np.array(ints), s.ci), mouse_test(np.array(raws), s.ci)
            kept = gg[gg.subject.isin([sj for sj, gm in gg.groupby("subject") if len(gm) >= 10])]
            reg_rows.append(dict(region=reg, cls=cls, window=w, n_trials=len(kept), n_trials_all=len(gg),
                                 n_sessions=kept.ses_idx.nunique(), n_sites=kept.groupby(["subject", "source"]).ngroups,
                                 raw_diff=tr["mean"], raw_ci_lo=tr["ci_lo"], raw_ci_hi=tr["ci_hi"], raw_p=tr["p"],
                                 intercept=ti["mean"], intercept_ci_lo=ti["ci_lo"], intercept_ci_hi=ti["ci_hi"],
                                 intercept_p=ti["p"], intercept_n_neg=ti["n_neg"], n_mice=ti["n_mice"],
                                 slope_per_me=float(np.mean(slopes)) if slopes else np.nan,
                                 remaining_fraction=ti["mean"] / tr["mean"] if tr["mean"] else np.nan))
    return dict(me_model=pd.DataFrame(rows), me_trialwise=pd.DataFrame(reg_rows))


TROUGH_TERMS = ("regret_late", "control_late", "chosen_bout_fail", "chosen_bout_succ", "late_single", "late_multi")


def section_trough(mv: pd.DataFrame, s: ModelSettings) -> dict:
    """Late kernels in the trough window (``trough_window_s``, 0.4-0.7 s after the lick: FIXED from Phase 1's raw
    trough at about 0.55 s, not chosen from these kernels), per mouse, every design and model; late regret minus each
    control. Also the mean over -0.3-0 s (the pre-lick rise) and, descriptive only, the minimum of the mouse-mean
    kernel over 0-1.5 s and its time."""
    a, b = s.trough_window_s
    g = mv[(mv.ridge == s.ridge) & mv.term.isin(TROUGH_TERMS)].copy()
    g["trough"] = [_win(k, np.round(l * s.fs).astype(int), s.fs, a, b) for k, l in zip(g.kernel, g.lags)]
    g["pre_peak"] = [_win(k, np.round(l * s.fs).astype(int), s.fs, -0.3, 0.0) for k, l in zip(g.kernel, g.lags)]
    rows, drows = [], []
    for (design, model, reg), gg in g.groupby(["design", "model", "region"]):
        for term, gt in gg.groupby("term"):
            K = np.stack(gt.kernel.to_numpy())
            lags = gt.lags.iloc[0]
            m = np.nanmean(K, 0)
            sel = (lags >= 0) & (lags < 1.5)
            for val in ("trough", "pre_peak"):
                rows.append(dict(design=design, model=model, region=reg, term=term, value=val,
                                 window=f"{a}-{b} s (fixed from Phase 1, not from these kernels)" if val == "trough"
                                 else "-0.3-0 s", n_sessions=int(gt.n_sessions.sum()), n_events=int(gt.n_events.sum()),
                                 mean_kernel_min=float(m[sel].min()),
                                 mean_kernel_min_time=float(lags[sel][np.argmin(m[sel])]),
                                 **mouse_test(gt[val].to_numpy(), s.ci)))
        piv = gg.pivot_table(index="subject", columns="term", values="trough")
        for t1, t2 in (("regret_late", "chosen_bout_fail"), ("regret_late", "control_late"),
                       ("chosen_bout_fail", "chosen_bout_succ"), ("regret_late", "chosen_bout_succ"),
                       ("late_single", "late_multi")):
            if t1 in piv and t2 in piv:
                d = (piv[t1] - piv[t2]).dropna()
                drows.append(dict(design=design, model=model, region=reg, contrast=f"{t1} - {t2}",
                                  window=f"{a}-{b} s (fixed from Phase 1)", **mouse_test(d.to_numpy(), s.ci)))
    return dict(trough=pd.DataFrame(rows), trough_differences=pd.DataFrame(drows))


def _span_label(s: ModelSettings, tag: Optional[str]) -> str:
    span = s.span_lick if tag is None else dict(s.lick_span_variants)[tag]
    return f"{'original' if tag is None else tag} ({span[0]:g} to {span[1]:g} s)"


def section_lick_span(ks: dict, tr: dict, fits: dict, s: ModelSettings) -> dict:
    """The design-artefact check at -0.5 s: every window and contrast of the default and two-or-more designs next to
    the same designs with the generic lick kernels over the ``lick_span_variants`` spans; the variance inflation of the
    event windows by the lick kernels and the design's condition number, per span; held-out explained variance per
    span.

    Returns ``span_comparison`` (long: one row per base design, span, region, model, quantity, window),
    ``span_comparison_wide`` (formatted ``mean [CI] p n_neg/n`` with spans as columns), ``span_vif``,
    ``span_cv``."""
    summ, diffs = ks["summary"], ks["differences"]
    trough, tdiff = tr["trough"], tr["trough_differences"]
    tags = [None] + [t for t, _ in s.lick_span_variants]
    models = ["noME_all", "noME_same", "ME_same", "ME_short_same"]
    stat = ["mean", "ci_lo", "ci_hi", "p", "n_neg", "n_mice"]
    trough_name = f"trough {s.trough_window_s[0]}-{s.trough_window_s[1]} s"
    rows = []
    for base in s.full_designs:
        for tag in tags:
            design = base if tag is None else f"{base}_{tag}"
            key = dict(base_design=base, span=_span_label(s, tag), design=design)
            a = summ[(summ.design == design) & (summ.ridge == s.ridge) & summ.term.isin(EVENT_TERMS)
                     & summ.model.isin(models)]
            for r in a.itertuples():
                rows.append(dict(**key, region=r.region, model=r.model, quantity=r.term, window=r.window,
                                 n_sessions=r.n_sessions, n_events=r.n_events, **{c: getattr(r, c) for c in stat}))
            d = diffs[(diffs.design == design) & (diffs.ridge == s.ridge) & diffs.model.isin(models)]
            for r in d.itertuples():
                rows.append(dict(**key, region=r.region, model=r.model, quantity=r.contrast, window=r.window,
                                 **{c: getattr(r, c) for c in stat}))
            t = trough[(trough.design == design) & (trough.value == "trough") & trough.term.isin(EVENT_TERMS)
                       & trough.model.isin(models)]
            for r in t.itertuples():
                rows.append(dict(**key, region=r.region, model=r.model, quantity=r.term, window=trough_name,
                                 n_sessions=r.n_sessions, n_events=r.n_events, **{c: getattr(r, c) for c in stat}))
            t = tdiff[(tdiff.design == design) & tdiff.model.isin(models)]
            for r in t.itertuples():
                rows.append(dict(**key, region=r.region, model=r.model, quantity=r.contrast, window=trough_name,
                                 **{c: getattr(r, c) for c in stat}))
    long = pd.DataFrame(rows)
    long = long[long.region.isin(s.regions)].copy()
    long["text"] = [f"{m:+.3f} [{lo:+.2f}, {hi:+.2f}] p={p:.3f} {int(nn)}/{int(nm)}"
                    for m, lo, hi, p, nn, nm in zip(long["mean"], long.ci_lo, long.ci_hi, long.p, long.n_neg,
                                                    long.n_mice)]
    wide = long.pivot_table(index=["base_design", "region", "model", "quantity", "window"], columns="span",
                            values="text", aggfunc="first").reset_index()
    # variance of the event windows: inflation by the lick kernels, ratio to the original design (same session, site,
    # term and window), condition number of the design
    v = fits["vif"]
    v = v[v.n_events >= s.min_events]
    idx = ["ses_idx", "source", "term", "window"]
    vrows = []
    for base in s.full_designs:
        b = v[v.design == base].set_index(idx)[["var_full"]].rename(columns={"var_full": "var_original"})
        for tag in tags:
            design = base if tag is None else f"{base}_{tag}"
            j = v[v.design == design].set_index(idx).join(b, how="inner").reset_index()
            j["var_ratio"] = j["var_full"] / j["var_original"]
            for (reg, term, w), gg in j.groupby(["region", "term", "window"]):
                vrows.append(dict(base_design=base, span=_span_label(s, tag), design=design, region=reg, term=term,
                                  window=w, n_sessions=gg.ses_idx.nunique(),
                                  vif_lick_median=float(gg.vif_lick.median()),
                                  vif_lick_q75=float(gg.vif_lick.quantile(.75)),
                                  var_ratio_to_original_median=float(gg.var_ratio.median()),
                                  var_ratio_q75=float(gg.var_ratio.quantile(.75)),
                                  se_ratio_to_original_median=float(np.sqrt(gg.var_ratio).median()),
                                  cond_median=float(gg.cond.median()), cond_max=float(gg.cond.max())))
    cvs = ks["cv_summary"]
    designs = {(b if t is None else f"{b}_{t}"): _span_label(s, t) for b in s.full_designs for t in tags}
    cvs = cvs[cvs.design.isin(list(designs))].copy()
    cvs["span"] = cvs.design.map(designs)
    return dict(span_comparison=long, span_comparison_wide=wide, span_vif=pd.DataFrame(vrows), span_cv=cvs)


def ne_movement_table(nm: dict, s: ModelSettings) -> pd.DataFrame:
    """One table for the report: early and late regret kernels before and after the lick, without ME and with ME on
    identical sessions and samples (full ME kernel ``me_lags_s`` and short ME kernel ``me_lags_short_s``), share left;
    next to it Phase 1's trial-wise regression of the lick-aligned difference on the ME difference (raw difference,
    intercept at zero ME difference, share left; default definition only), with n for each. DA rows included for
    comparison."""
    me, tw = nm["me_model"], nm["me_trialwise"]

    def fmt(m, lo, hi, p):
        return f"{m:+.3f} [{lo:+.2f}, {hi:+.2f}] p={p:.3f}"

    rows = []
    for r in me[me.term.isin(["regret_early", "regret_late"])].itertuples():
        cls = r.term.split("_")[1]
        t = None
        if len(tw) and r.design == "primary":
            tt = tw[(tw.region == r.region) & (tw.cls == cls) & (tw.window == r.window)]
            t = tt.iloc[0] if len(tt) else None
        rows.append(dict(
            signal=SIGNAL_NAME.get(r.region, r.region), region=r.region, design=r.design, cls=cls, window=r.window,
            model_n=f"{r.n_mice} mice / {r.n_sites} sites / {r.n_sessions} sessions / {r.n_events} events",
            model_without_me=fmt(r.without_me, r.without_me_ci_lo, r.without_me_ci_hi, r.without_me_p),
            model_with_me=fmt(r.with_me, r.with_me_ci_lo, r.with_me_ci_hi, r.with_me_p),
            model_share_left=r.remaining_fraction,
            model_with_me_short=fmt(r.with_me_short, r.with_me_short_ci_lo, r.with_me_short_ci_hi,
                                    r.with_me_short_p),
            model_share_left_short=r.remaining_fraction_short,
            trialwise_n=None if t is None else
            f"{t.n_mice} mice / {t.n_sites} sites / {t.n_sessions} sessions / {t.n_trials} trials",
            trialwise_raw=None if t is None else fmt(t.raw_diff, t.raw_ci_lo, t.raw_ci_hi, t.raw_p),
            trialwise_intercept=None if t is None else fmt(t.intercept, t.intercept_ci_lo, t.intercept_ci_hi,
                                                           t.intercept_p),
            trialwise_share_left=np.nan if t is None else t.remaining_fraction))
    return pd.DataFrame(rows)


def section_criteria(summ: pd.DataFrame, diffs: pd.DataFrame, dips: pd.DataFrame, s: ModelSettings) -> pd.DataFrame:
    """The model's numbers for the four pre-stated criteria, per design (default and two-or-more), signal, class and
    window."""
    rows = []
    for design in s.full_designs:
        rows += _criteria_rows(summ, diffs, dips, s, design)
    return pd.DataFrame(rows)


def _criteria_rows(summ, diffs, dips, s, design) -> list:
    rows = []
    base = summ[(summ.design == design) & (summ.ridge == s.ridge)]
    for reg in s.regions:
        dip = dips[dips.region == reg]["dip"].mean() if len(dips) else np.nan
        for term in ("regret_early", "regret_late"):
            ctrl = {"regret_early": ["control_early"], "regret_late": ["control_late", "chosen_bout_fail"]}[term]
            for w in ("before", "after"):
                def get(model):
                    r = base[(base.region == reg) & (base.term == term) & (base.window == w) & (base.model == model)]
                    return r.iloc[0] if len(r) else None
                a, b = get("noME_all"), get("ME_same")
                if a is None:
                    continue
                sign = bool(a.p < s.alpha_sign and a.n_neg >= s.frac_mice * a.n_mice and a["mean"] < 0)
                row = dict(design=design, region=reg, term=term, window=w, kernel_noME=a["mean"], ci_lo=a.ci_lo,
                           ci_hi=a.ci_hi, p=a.p, n_neg=a.n_neg, n_mice=a.n_mice, n_sessions=a.n_sessions,
                           n_sites=a.n_sites, n_events=a.n_events, c1_sign_pass=sign,
                           c2_timelocked_negative_given_outcome=bool(a["mean"] < 0 and a.p < s.alpha_sign),
                           kernel_ME=None if b is None else b["mean"], kernel_ME_ci_lo=None if b is None else b.ci_lo,
                           kernel_ME_ci_hi=None if b is None else b.ci_hi, kernel_ME_p=None if b is None else b.p,
                           kernel_ME_n_neg=None if b is None else b.n_neg,
                           kernel_ME_n_mice=None if b is None else b.n_mice)
                for c in ctrl:
                    d = diffs[(diffs.design == design) & (diffs.model == "noME_all") & (diffs.ridge == s.ridge)
                              & (diffs.region == reg) & (diffs.contrast == f"{term} - {c}") & (diffs.window == w)]
                    if len(d):
                        row[f"minus_{c}"] = d.iloc[0]["mean"]
                        row[f"minus_{c}_p"] = d.iloc[0]["p"]
                        row[f"minus_{c}_n_neg"] = f"{d.iloc[0]['n_neg']}/{d.iloc[0]['n_mice']}"
                row["c3_not_movement_pass"] = bool(
                    sign and b is not None and b["mean"] < 0 and b.p < s.alpha_sign
                    and all(row.get(f"minus_{c}", 0) < 0 and row.get(f"minus_{c}_p", 1) < 0.05 for c in ctrl))
                # criterion 4 against the MEASURED omission dip (section 0: the mean unrewarded response below the
                # pre-outcome level; Phase 1's per-mouse dips), not the model's outcome kernel, whose dip the lick
                # kernels share (licking stops after a failure)
                row["omission_dip_model_kernel"] = dip
                d1 = _phase1_dips(s)
                d1 = d1[d1.region == reg]["dip"].mean() if len(d1) else np.nan
                pre = dict(s.dip_precue_reference).get(reg, np.nan)
                row["omission_dip_phase1"] = d1
                row["size_over_dip_phase1"] = a["mean"] / d1 if d1 else np.nan
                row["omission_dip_precue_reference"] = pre
                row["size_over_dip_precue"] = a["mean"] / pre if pre else np.nan
                row["c4_large_pass"] = bool(a["mean"] < 0 and a["mean"] <= 0.5 * d1)
                row["c4_large_pass_vs_precue_dip"] = bool(a["mean"] < 0 and a["mean"] <= 0.5 * pre)
                rows.append(row)
    return rows


def run(s: ModelSettings = ModelSettings(), out_dir: str = OUT_DIR, sessions: Optional[Sequence[str]] = None,
        log=print) -> Dict[str, pd.DataFrame]:
    """Every section; returns tidy DataFrames (no plotting)."""
    r = run_sessions(s, out_dir, sessions, log)
    fits = r["fits"]
    ks = section_kernels(fits, s)
    dips = omission_dip(ks["mouse"], s)
    rec = section_recovery(fits, ks["mouse"], s)
    nm = section_ne_movement(ks["mouse"], s)
    tr = section_trough(ks["mouse"], s)
    crit = section_criteria(ks["summary"], ks["differences"], dips, s)
    sp = section_lick_span(ks, tr, fits, s)
    nmt = ne_movement_table(nm, s)
    counts = count_table(r, fits, s)
    ev = r["ev"]
    late = ev[ev.failure & (ev.lat_other >= s.early_max_s)]
    early = ev[ev.failure & (ev.lat_other < s.early_max_s)]
    lick_facts = pd.DataFrame([
        dict(what=f"late other-spout licks after failure that are bout starts (no lick in the {s.bout_quiet_s} s "
                  "before)", n=len(late), share=float(late.other_quiet.mean())),
        dict(what="early regret licks (default) that start a run of 2+ within 0.5 s", n=len(early),
             share=float(early.multi.mean())),
        dict(what="late other-spout licks (default) that start a run of 2+", n=len(late),
             share=float(late.multi.mean()))])
    return dict(**{f"kernels_{k}": v for k, v in ks.items()}, dips=dips, **rec, **nm, **tr, **sp,
                ne_movement_table=nmt, criteria=crit,
                counts=counts,
                lick_facts=lick_facts, session_kernels=fits["kernels"], plants=fits["plants"],
                events=fits["events"])


def count_table(r: dict, fits: dict, s: ModelSettings) -> pd.DataFrame:
    """n at every step: sites, sessions, mice per region; events per term (primary design) before and after the
    ``min_events`` rule."""
    rows = []
    sites, chan, ev = r["sites"], r["chan"], r["ev"]
    for reg in s.regions:
        a = sites[sites.region == reg]
        k = a[a.kept]
        rows.append(dict(region=reg, step="sites (records with the channel)", sites=len(a), mice=a.subject.nunique(),
                         sessions=int(a.n_sessions.sum())))
        rows.append(dict(region=reg, step=f"sites with >= {s.min_sessions} sessions", sites=len(k),
                         mice=k.subject.nunique()))
        c = chan[chan.region == reg]
        rows.append(dict(region=reg, step="site sessions with a channel", sessions=c.ses_idx.nunique(),
                         sites=len(c.groupby(["subject", "channel"])), mice=c.subject.nunique()))
        for design in s.full_designs:
            kk = fits["kernels"]
            kk = kk[(kk.region == reg) & (kk.design == design) & (kk.ridge == s.ridge)]
            for model in ("noME_all", "ME_same"):
                km = kk[kk.model == model]
                rows.append(dict(region=reg, design=design, step=f"sessions fitted ({model})",
                                 sessions=km.ses_idx.nunique(), sites=km.groupby(["subject", "source"]).ngroups,
                                 mice=km.subject.nunique()))
                for term in EVENT_TERMS:
                    kt = km[km.term == term].drop_duplicates("ses_idx")
                    ok = kt[kt.n_events >= s.min_events]
                    rows.append(dict(region=reg, design=design, step=f"{model}: {term} events (all sessions)",
                                     events=int(kt.n_events.sum()), sessions=kt.ses_idx.nunique(),
                                     mice=kt.subject.nunique()))
                    rows.append(dict(region=reg, design=design,
                                     step=f"{model}: {term} sessions with >= {s.min_events} events",
                                     events=int(ok.n_events.sum()), sessions=ok.ses_idx.nunique(),
                                     mice=ok.subject.nunique()))
    f = ev[ev.failure]
    rows.append(dict(region="all", step="default failures (trial sets)", events=len(f), sessions=f.ses_idx.nunique(),
                     mice=f.subject.nunique()))
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------------------
# figures
# --------------------------------------------------------------------------------------
def _ax(ax, figsize=(5, 3.5)):
    import matplotlib.pyplot as plt
    if ax is None:
        _, ax = plt.subplots(figsize=figsize)
    return ax


def _band(ax, lags, M, color, label, lw=1.4, alpha=0.2):
    m, se, n = sst.mean_sem(M, 0)
    ax.plot(lags, m, color=color, lw=lw, label=label)
    ax.fill_between(lags, m - se, m + se, color=color, alpha=alpha, lw=0)


def plot_kernels(tables: dict, region: str, cls: str, model: str = "noME_all", design: str = "primary",
                 terms: Optional[Sequence[str]] = None, ax=None, ridge: float = 1e-3, per_mouse: bool = True):
    """Kernels (mean +- SEM across mice) of the regret term of ``cls`` and its controls; thin lines per mouse."""
    ax = _ax(ax)
    mv = tables["kernels_mouse"]
    g = mv[(mv.region == region) & (mv.model == model) & (mv.design == design) & (mv.ridge == ridge)]
    if terms is None:
        terms = {"early": ("regret_early", "control_early"),
                 "late": ("regret_late", "control_late", "chosen_bout_fail", "chosen_bout_succ")}[cls]
    for t in terms:
        gt = g[g.term == t]
        if gt.empty:
            continue
        M = np.stack(gt.kernel.to_numpy())
        lags = gt.lags.iloc[0]
        col = _sig_color(region) if t in REGRET_TERMS[:2] else TERM_COLOR.get(t, "#555555")
        if per_mouse and t in REGRET_TERMS[:2]:
            for row in M:
                ax.plot(lags, row, color=col, lw=0.4, alpha=0.35)
        _band(ax, lags, M, col, f"{TERM_LABEL.get(t, t)} (n={len(gt)} mice, {int(gt.n_events.sum())} ev)")
    ax.axvline(0, color="k", lw=0.6, ls=":")
    ax.axhline(0, color="k", lw=0.5)
    ax.axvspan(-0.5, 0, color="0.85", alpha=0.4, lw=0)
    ax.axvspan(0, 1.0, color="0.92", alpha=0.4, lw=0)
    ax.set_xlabel("time from the lick (s)")
    ax.set_ylabel(f"{SIGNAL_NAME.get(region, region)} kernel (z)")
    ax.legend(fontsize=6, frameon=False, loc="upper left")
    return ax


def plot_window_dots(tables: dict, region: str, model_pairs=(("noME_all", "no ME, all sessions"),
                                                              ("noME_same", "no ME, ME sessions"),
                                                              ("ME_same", "with ME, ME sessions")),
                     terms=EVENT_TERMS, ax=None, ridge: float = 1e-3, design: str = "primary"):
    """Per-mouse window means (dots) and mouse mean +- 95 % interval, per term, window and model."""
    ax = _ax(ax, (9, 3.5))
    mv = tables["kernels_mouse"]
    g = mv[(mv.region == region) & (mv.design == design) & (mv.ridge == ridge)]
    x = 0
    ticks, labels = [], []
    cols = ["#555555", "#56B4E9", "#0072B2"]
    for t in terms:
        for w in ("before", "after"):
            for j, (model, mlab) in enumerate(model_pairs):
                v = g[(g.term == t) & (g.model == model)][w].to_numpy()
                if len(v):
                    tt = mouse_test(v)
                    ax.scatter(np.full(len(v), x) + np.random.default_rng(0).uniform(-.08, .08, len(v)), v, s=6,
                               color=cols[j], alpha=0.6, lw=0, label=mlab if (t == terms[0] and w == "before") else None)
                    ax.errorbar(x, tt["mean"], yerr=[[tt["mean"] - tt["ci_lo"]], [tt["ci_hi"] - tt["mean"]]],
                                color="k", marker="_", ms=10, lw=1)
                x += 0.3
            ticks.append(x - 0.6); labels.append(f"{t}\n{w}")
            x += 0.4
    ax.axhline(0, color="k", lw=0.5)
    ax.set_xticks(ticks); ax.set_xticklabels(labels, fontsize=5.5, rotation=60, ha="right")
    ax.set_ylabel(f"{SIGNAL_NAME.get(region, region)} kernel window mean (z)")
    ax.legend(fontsize=6, frameon=False)
    return ax


DESIGN_LABEL = {"primary": "default (first other-spout lick)", "min2": "two or more other-spout licks"}


def plot_recovery(tables: dict, region: str, term: str, design: str = "primary", ax=None):
    """Planted (x) against the kernel window mean with the plant (y): mouse mean +- 95 % interval of observed + fitted
    plant, per size and shape; dashed: observed + planted (perfect recovery)."""
    ax = _ax(ax, (4, 3.5))
    r = tables["recovery"]
    g = r[(r.region == region) & (r.term == term) & (r.design == design)]
    for (plant, w), gg in g.groupby(["plant", "window"]):
        if plant != w:
            continue
        col = "#0072B2" if w == "after" else "#E69F00"
        y = gg.with_plant_mean.to_numpy()
        ax.errorbar(gg.planted_window_mean, y, yerr=[y - gg.with_plant_ci_lo.to_numpy(), gg.with_plant_ci_hi - y],
                    color=col, marker="o", ms=4, lw=1,
                    label=f"planted {w} the lick (peak {', '.join(str(a) for a in gg.size_peak)} z)")
        ax.plot(gg.planted_window_mean, gg.observed_mean + gg.planted_window_mean, color=col, ls="--", lw=0.8)
    ax.axhline(0, color="k", lw=0.5)
    ax.set_xlabel("planted window mean (z)")
    ax.set_ylabel("kernel window mean with plant (z)")
    ax.set_title(f"{SIGNAL_NAME[region]}, {term}, {DESIGN_LABEL.get(design, design)}", fontsize=7)
    ax.legend(fontsize=6, frameon=False)
    return ax


def plot_leak(tables: dict, ax=None):
    """Leak of a planted outcome-locked dip (regret trials only) into the regret kernel's window means (default and
    two-or-more designs; one bar per design, signal, class and window)."""
    ax = _ax(ax, (4.5, 3.5))
    lk = tables["leak"]
    x = 0
    ticks, labels = [], []
    for (reg, term, w, design), g in lk.groupby(["region", "term", "window", "design"]):
        g = g.sort_values("size_peak")
        ax.barh(x, g.leak_fraction.iloc[0], color=_sig_color(reg), alpha=0.9 if design == "primary" else 0.45,
                hatch=None if design == "primary" else "//")
        ticks.append(x)
        labels.append(f"{SIGNAL_NAME[reg]} {term.replace('regret_', '')} {w} "
                      f"({ {'primary': 'def', 'min2': '2+', 'sep': 'def + regret-trial outcome kernel'}[design]})")
        x += 1
    ax.axvline(0, color="k", lw=0.5); ax.axvline(1, color="k", lw=0.5, ls=":")
    ax.set_yticks(ticks); ax.set_yticklabels(labels, fontsize=5.5)
    ax.invert_yaxis()
    ax.set_xlabel("leak: kernel change / naive lick-aligned dip")
    return ax


def plot_ne_movement(tables: dict, ax=None, designs=("primary", "min2")):
    """NE and DA regret kernels' after-window means with vs without ME (same sessions), per mouse, default and
    two-or-more designs."""
    ax = _ax(ax, (5, 3.5))
    mv = tables["kernels_mouse"]
    x = 0
    ticks, labels = [], []
    for reg in ("PL", "latNAcc"):
        for term in ("regret_early", "regret_late"):
            for design in designs:
                g = mv[(mv.region == reg) & (mv.term == term) & (mv.design == design) & (mv.ridge == 1e-3)]
                p = g.pivot_table(index="subject", columns="model", values="after")
                if "ME_same" not in p:
                    continue
                p = p[["noME_same", "ME_same"]].dropna()
                for _, row in p.iterrows():
                    ax.plot([x, x + 0.6], row.to_numpy(), color=_sig_color(reg), lw=0.6, alpha=0.6,
                            ls="-" if design == "primary" else "--")
                ax.plot([x, x + 0.6], p.mean().to_numpy(), color="k", lw=2)
                d = "def" if design == "primary" else "2+"
                ticks += [x, x + 0.6]; labels += [f"{reg} {term[7:]} {d}\nno ME", "ME"]
                x += 1.5
    ax.axhline(0, color="k", lw=0.5)
    ax.set_xticks(ticks); ax.set_xticklabels(labels, fontsize=6)
    ax.set_ylabel("regret kernel, after window (z)")
    return ax


def plot_trough(tables: dict, region: str, ax=None, ridge: float = 1e-3):
    """Trough-window means per mouse (dots) and mean +- 95 % interval for the late terms, default and two-or-more
    designs, without ME (all sessions) and with ME (ME sessions)."""
    ax = _ax(ax, (6, 3.5))
    tr = tables["trough"]
    tr = tr[(tr.region == region) & (tr.value == "trough")]
    mv = tables["kernels_mouse"]
    x, ticks, labels = 0, [], []
    for design in ("primary", "min2"):
        for term in ("regret_late", "chosen_bout_fail", "control_late", "chosen_bout_succ"):
            for model, mk in (("noME_all", "o"), ("ME_same", "s")):
                r = tr[(tr.design == design) & (tr.term == term) & (tr.model == model)]
                if not len(r):
                    continue
                r = r.iloc[0]
                col = _sig_color(region) if term == "regret_late" else TERM_COLOR.get(term, "#555555")
                ax.errorbar(x, r["mean"], yerr=[[r["mean"] - r.ci_lo], [r.ci_hi - r["mean"]]], color=col, marker=mk,
                            ms=5, lw=1.2)
                ticks.append(x)
                labels.append(f"{term.replace('chosen_bout', 'chosen bout').replace('_', ' ')}\n"
                              f"{'def' if design == 'primary' else '2+'} {'noME' if model == 'noME_all' else 'ME'}\n"
                              f"{r.n_neg}/{r.n_mice} neg")
                x += 1
        x += 0.8
    ax.axhline(0, color="k", lw=0.5)
    ax.set_xticks(ticks); ax.set_xticklabels([l.replace("\n", ", ") for l in labels], fontsize=6, rotation=70,
                                             ha="right")
    ax.set_ylabel(f"{SIGNAL_NAME[region]} kernel, trough window mean (z)")
    ax.set_title(SIGNAL_NAME[region], fontsize=8)
    return ax


def plot_separation(tables: dict, region: str, cls: str, ax=None, ridge: float = 1e-3):
    """Separation design: the regret-lick kernel (signal colour) and the regret-trial outcome kernel (black, plotted
    on the lick's time axis shifted by the class's median latency is NOT done: it is drawn on its own axis, time from
    the choice lick), next to the primary design's regret-lick kernel (grey). Mean +- SEM across mice."""
    ax = _ax(ax)
    mv = tables["kernels_mouse"]
    g = mv[(mv.region == region) & (mv.model == "noME_all") & (mv.ridge == ridge)]
    for design, term, col, lab in (("primary", f"regret_{cls}", "#999999", "regret lick, primary design"),
                                   ("sep", f"regret_{cls}", _sig_color(region),
                                    "regret lick, with regret-trial outcome kernel"),
                                   ("sep", f"outcome_regret_{cls}", "#000000",
                                    "regret-trial outcome kernel (x = time from the choice lick)")):
        gt = g[(g.design == design) & (g.term == term)]
        if len(gt):
            _band(ax, gt.lags.iloc[0], np.stack(gt.kernel.to_numpy()), col, f"{lab} ({len(gt)} mice)")
    ax.axhline(0, color="k", lw=0.5); ax.axvline(0, color="k", lw=0.6, ls=":")
    ax.set_xlim(-1.5, 3.0)
    ax.set_xlabel("time from the lick (regret kernels) / choice lick (outcome kernel) (s)")
    ax.set_ylabel(f"{SIGNAL_NAME[region]} kernel (z)")
    ax.legend(fontsize=6, frameon=False)
    return ax


def plot_outcome_kernels(tables: dict, region: str, ax=None):
    """The model's outcome kernels (rewarded, unrewarded) and the general lick kernel, mean +- SEM across mice."""
    ax = _ax(ax)
    mv = tables["kernels_mouse"]
    g = mv[(mv.region == region) & (mv.model == "noME_all") & (mv.design == "primary") & (mv.ridge == 1e-3)]
    for t, col in (("outcome_rew", "#E69F00"), ("outcome_unrew", "#7f7f7f"), ("lick", "#333333"),
                   ("other_lick", "#009E73")):
        gt = g[g.term == t]
        if len(gt):
            _band(ax, gt.lags.iloc[0], np.stack(gt.kernel.to_numpy()), col, f"{t} (n={len(gt)} mice)")
    ax.axhline(0, color="k", lw=0.5); ax.axvline(0, color="k", lw=0.6, ls=":")
    ax.set_xlabel("time from the event (choice lick / lick) (s)")
    ax.set_ylabel(f"{SIGNAL_NAME[region]} kernel (z)")
    ax.legend(fontsize=6, frameon=False)
    return ax


# --------------------------------------------------------------------------------------
# main
# --------------------------------------------------------------------------------------
def _jsonable(x):
    if dataclasses.is_dataclass(x):
        return _jsonable(dataclasses.asdict(x))
    if isinstance(x, dict):
        return {str(k): _jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_jsonable(v) for v in x]
    if isinstance(x, float) and not np.isfinite(x):
        return str(x)
    if isinstance(x, (np.floating, np.integer)):
        return x.item()
    return x


def _write(df: pd.DataFrame, path: str):
    """CSV for flat tables; parquet (arrays as lists) for tables with array columns."""
    if df is None or not len(df):
        return
    arr = [c for c in df.columns if df[c].map(lambda v: isinstance(v, np.ndarray)).any()]
    if arr:
        d = df.copy()
        for c in arr:
            d[c] = d[c].map(lambda v: np.asarray(v, float).tolist() if isinstance(v, np.ndarray) else v)
        d.to_parquet(path + ".parquet", index=False)
    else:
        df.to_csv(path + ".csv", index=False)


def main(out_dir: str = OUT_DIR, s: ModelSettings = ModelSettings(), sessions: Optional[Sequence[str]] = None) -> dict:
    """Run every section and write tables, ``fig/*.png`` and ``settings.json`` under ``out_dir``."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    os.makedirs(os.path.join(out_dir, "fig"), exist_ok=True)
    t0 = time.time()
    logf = open(os.path.join(out_dir, "log.txt"), "a")

    def log(msg):
        line = f"[{time.time() - t0:6.0f}s] {msg}"
        print(line, flush=True)
        logf.write(line + "\n"); logf.flush()

    tables = run(s, out_dir, sessions, log)
    log("sections done")
    with open(os.path.join(out_dir, "settings.json"), "w") as fh:
        json.dump(_jsonable(s), fh, indent=1)
    for name, df in tables.items():
        _write(df, os.path.join(out_dir, name))
    log("tables written")
    figs = {}
    for model, fname, what in (("noME_all", "1_kernels_noME.png", "joint model without ME, all sessions"),
                               ("ME_same", "2_kernels_ME.png", "with lagged ME (sessions with bottom-camera ME)")):
        fig, axs = plt.subplots(2, 4, figsize=(20, 7.5), sharex=True)
        for i, reg in enumerate(s.regions):
            for j, (cls, design) in enumerate((("early", "primary"), ("early", "min2"), ("late", "primary"),
                                               ("late", "min2"))):
                plot_kernels(tables, reg, cls, model=model, design=design, ax=axs[i, j], ridge=s.ridge)
                axs[i, j].set_title(f"{SIGNAL_NAME[reg]}: {cls}, {DESIGN_LABEL[design]}", fontsize=8)
        fig.suptitle(f"Regret-lick kernels (signal colour; thin lines = mice) and controls, {what}; shaded = before "
                     "(-0.5-0 s) and after (0-1 s) windows", fontsize=9)
        figs[fname] = fig
    fig, axs = plt.subplots(4, 1, figsize=(11, 14))
    for i, (reg, design) in enumerate([(r, d) for r in s.regions for d in s.full_designs]):
        plot_window_dots(tables, reg, ax=axs[i], ridge=s.ridge, design=design)
        axs[i].set_title(f"{SIGNAL_NAME[reg]}, {DESIGN_LABEL[design]}: kernel window means per mouse (dots) with "
                         "mean and 95 % interval", fontsize=8)
    fig.tight_layout()
    figs["3_window_means.png"] = fig
    fig, axs = plt.subplots(4, 3, figsize=(13, 14))
    for i, (reg, design) in enumerate([(r, d) for r in s.regions for d in s.full_designs]):
        for j, term in enumerate(("regret_early", "regret_late")):
            plot_recovery(tables, reg, term, design=design, ax=axs[i, j])
        axs[i, 2].axis("off")
    plot_leak(tables, ax=axs[0, 2]); axs[0, 2].axis("on")
    axs[0, 2].set_title("Leak of an outcome-locked dip on regret trials", fontsize=8)
    sm = tables["smallest"]
    txt = sm[(sm.plant == sm.window) & (sm.version == "noise_only")] \
        .pivot_table(index=["region", "term", "window"], columns="design", values="smallest_peak",
                     dropna=False).rename(columns={"primary": "def", "min2": "2+", "sep": "def+sep"}) \
        .round(2).to_string()
    axs[1, 2].text(0, 1, "smallest planted peak (z) passing criterion 1\nacross mice, noise only (observed mean "
                   f"removed; NaN: none up to {max(s.plant_grid)} z);\ndef+sep = with the regret-trial outcome "
                   "kernel:\n" + txt, fontsize=6, family="monospace", va="top")
    fig.suptitle("Recovery check: planted lick-locked dips (dashed: observed + planted) and leak of an outcome-locked "
                 "dip", fontsize=9)
    fig.tight_layout()
    figs["4_recovery.png"] = fig
    fig, axs = plt.subplots(1, 3, figsize=(16, 3.8), gridspec_kw=dict(width_ratios=[1.6, 1, 1]))
    plot_ne_movement(tables, ax=axs[0])
    axs[0].set_title("After-window regret kernel, without vs with ME (same sessions); def = default, 2+ = two or more",
                     fontsize=8)
    plot_outcome_kernels(tables, "latNAcc", ax=axs[1]); axs[1].set_title("DA: outcome and lick kernels", fontsize=8)
    plot_outcome_kernels(tables, "PL", ax=axs[2]); axs[2].set_title("NE: outcome and lick kernels", fontsize=8)
    fig.tight_layout()
    figs["5_me_and_context.png"] = fig
    fig, axs = plt.subplots(2, 2, figsize=(11, 7.5), sharex=True)
    for i, reg in enumerate(s.regions):
        for j, cls in enumerate(("early", "late")):
            plot_kernels(tables, reg, cls, design="split", terms=(f"{cls}_single", f"{cls}_multi"), ax=axs[i, j],
                         ridge=s.ridge, per_mouse=False)
            plot_kernels(tables, reg, cls, design="min2", terms=(f"regret_{cls}",), ax=axs[i, j], ridge=s.ridge,
                         per_mouse=False)
            axs[i, j].set_title(f"{SIGNAL_NAME[reg]}, {cls}: single vs 2+ (one model);\nsignal colour = "
                                "two-or-more definition (own model)", fontsize=7)
    figs["6_single_vs_multi.png"] = fig
    fig, axs = plt.subplots(2, 2, figsize=(11, 7.5), sharex=True)
    mv = tables["kernels_mouse"]
    for i, reg in enumerate(s.regions):
        for j, term in enumerate(("regret_early", "regret_late")):
            ax = axs[i, j]
            for (design, ridge, lab, col) in (("primary", s.ridge, "FIR 0.1 s, ridge 1e-3", "k"),
                                              ("primary", s.ridge_alternatives[-1],
                                               f"FIR, ridge {s.ridge_alternatives[-1]}", "#E69F00"),
                                              ("cosine", s.ridge, "raised cosines 0.2 s", "#56B4E9"),
                                              ("min2", s.ridge, "two-or-more definition", "#CC79A7"),
                                              ("autowater", s.ridge, "auto water back", "#009E73")):
                g = mv[(mv.region == reg) & (mv.term == term) & (mv.design == design) & (mv.ridge == ridge)
                       & (mv.model == "noME_all")]
                if len(g):
                    _band(ax, g.lags.iloc[0], np.stack(g.kernel.to_numpy()), col, f"{lab} ({len(g)} mice)", lw=1.1,
                          alpha=0.1)
            ax.axhline(0, color="k", lw=0.5); ax.axvline(0, color="k", lw=0.6, ls=":")
            ax.set_title(f"{SIGNAL_NAME[reg]}: {term}, basis / penalty / definition", fontsize=8)
            ax.set_xlabel("time from the lick (s)"); ax.set_ylabel("kernel (z)")
            ax.legend(fontsize=6, frameon=False)
    figs["7_sensitivity.png"] = fig
    fig, axs = plt.subplots(2, 2, figsize=(11, 7), sharex=True)
    for i, design in enumerate(s.full_designs):
        for j, cls in enumerate(("early", "late")):
            plot_kernels(tables, "ME", cls, model="noME_same", design=design, ax=axs[i, j], ridge=s.ridge)
            axs[i, j].set_title(f"ME as the response: {cls}, {DESIGN_LABEL[design]}", fontsize=8)
    figs["8_me_kernels.png"] = fig
    fig, axs = plt.subplots(1, 2, figsize=(14, 5.5))
    for j, reg in enumerate(s.regions):
        plot_trough(tables, reg, ax=axs[j])
    fig.suptitle(f"Late kernels in the trough window {s.trough_window_s[0]}-{s.trough_window_s[1]} s after the lick "
                 "(fixed from Phase 1's raw trough at 0.55 s, not chosen from these kernels)", fontsize=9)
    fig.tight_layout()
    figs["9_late_trough.png"] = fig
    if s.separation_design:
        fig, axs = plt.subplots(2, 2, figsize=(12, 7.5))
        for i, reg in enumerate(s.regions):
            for j, cls in enumerate(("early", "late")):
                plot_separation(tables, reg, cls, ax=axs[i, j], ridge=s.ridge)
                axs[i, j].set_title(f"{SIGNAL_NAME[reg]}, {cls}: lick-locked vs regret-trial outcome-locked "
                                    "(collinear for early licks)", fontsize=8)
        fig.suptitle("Separation design: the primary model plus an outcome kernel on regret trials only", fontsize=9)
        fig.tight_layout()
        figs["10_separation.png"] = fig
    fig, axs = plt.subplots(4, 5, figsize=(22, 14), sharex=True)
    mv = tables["kernels_mouse"]
    span_lines = [(None, "k", "-")] + list(zip([t for t, _ in s.lick_span_variants], ["#D55E00", "#56B4E9"],
                                                 ["-", "--"]))
    for i, (reg, model) in enumerate([(r, m) for r in s.regions for m in ("noME_all", "ME_same")]):
        for j, term in enumerate(("regret_early", "regret_late", "chosen_bout_fail", "control_late", "lick")):
            ax = axs[i, j]
            for tag, col, ls in span_lines:
                design = "primary" if tag is None else f"primary_{tag}"
                g = mv[(mv.region == reg) & (mv.term == term) & (mv.design == design) & (mv.ridge == s.ridge)
                       & (mv.model == model)]
                if len(g):
                    lags = g.lags.iloc[0]
                    m, se, _ = sst.mean_sem(np.stack(g.kernel.to_numpy()), 0)
                    ax.plot(lags, m, color=col, ls=ls, lw=1.3, label=f"lick kernels {_span_label(s, tag)}, {len(g)} mice")
                    ax.fill_between(lags, m - se, m + se, color=col, alpha=0.12, lw=0)
            ax.axhline(0, color="k", lw=0.5)
            ax.axvline(0, color="k", lw=0.6, ls=":")
            ax.axvline(s.span_lick[0], color="0.5", lw=0.6, ls="--")
            ax.axvspan(*s.trough_window_s, color="0.9", alpha=0.5, lw=0)
            ax.set_title(f"{SIGNAL_NAME[reg]}, {'no ME, all sessions' if model == 'noME_all' else 'with ME'}: "
                         f"{TERM_LABEL.get(term, term)}", fontsize=8)
            if i == 3:
                ax.set_xlabel("time from the lick (s)")
            if j == 0:
                ax.set_ylabel("kernel (z)")
            if j == 0 and i in (0, 2):
                ax.legend(fontsize=6, frameon=False)
    fig.suptitle("Default design: kernels with the generic lick kernels over the original span (-0.5 to 1 s) and "
                 "wider spans; dashed grey line = -0.5 s (start of the original lick kernels), shaded = trough window "
                 f"{s.trough_window_s[0]}-{s.trough_window_s[1]} s; mean +- SEM across mice", fontsize=9)
    fig.tight_layout()
    figs["11_lick_span.png"] = fig
    for name, fig in figs.items():
        fig.savefig(os.path.join(out_dir, "fig", name), dpi=120)
        plt.close(fig)
    log("figures written")
    logf.close()
    return tables


# Usage. Run from ``code/dane`` as a module, with the job's environment (outputs go under DANE_SCRATCH):
#
#     export DANE_SCRATCH=/root/capsule/scratch/dane/regret_licks OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
#            OPENBLAS_NUM_THREADS=1 MPLBACKEND=Agg TMPDIR=/root/capsule/scratch/dane/regret_licks/tmp
#     python -m analysis.regret_licks_supp                         # every section, all sessions
#     python -m analysis.regret_licks_supp --sessions 808057_2025-08-22 --out-dir /root/capsule/scratch/dane/regret_licks/tmp/d1
#
# From Python:
#
#     from analysis import regret_licks_supp as rls
#     tables = rls.run(rls.ModelSettings())                       # tidy DataFrames, no plotting
#     rls.plot_kernels(tables, "latNAcc", "late")

if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out-dir", default=OUT_DIR)
    ap.add_argument("--sessions", nargs="*", default=None)
    ap.add_argument("--n-jobs", type=int, default=3)
    a = ap.parse_args()
    main(a.out_dir, dataclasses.replace(ModelSettings(), n_jobs=min(a.n_jobs, 3)), a.sessions)
