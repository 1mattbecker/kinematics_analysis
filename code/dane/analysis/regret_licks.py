"""Regret licks: what they are, when they occur, what predicts a switch, and their DA / NE correlates.

A *regret lick* is a lick on the spout NOT chosen, after an unrewarded choice, before the next go cue. The event and
lick tables, the identity rules for licks, the trial sets and the one definition of the event lick of a trial live in
:mod:`shared.regret_events` (``trial_sets``, ``first_other_lick``, ``licks_in_window``); this file holds every section
of the analysis. Working definition (2026-12-19): early regret lick = first other-spout lick < 1.0 s after the choice
lick of a failure; late = 1.0 s or later.

Sections (name: kind; the registry is :data:`SECTIONS`)
------------------------------------------------------
Phase 0, the task and the tables (``section_<name>(inputs, settings)``):

``task_facts`` (primary)     water timing, periods between choice and next cue, the delay-reset rule, task variants,
                             bait and model columns, auto water, no-response trials.
``lick_qc`` (primary)        inter-lick intervals, cross-spout pairs, intrusions, what each identity rule removes.
``events`` (primary)         counts; raw first-other-spout-lick latencies after failures and successes, per mouse.

Question 1, behaviour (``section_<name>(events, licks, BehaviorSettings)``; run in order by :func:`behavior_run`, which
replaces the early boundary by section ``timing``'s data-derived one):

``incidence`` (primary)      share of failures / successes with an other-spout lick (any, early, late).
``timing`` (primary)         Kaplan-Meier, hazard and hazard ratio, lick rates, the early / late boundary.
``sequence`` (primary)       the lick sequence around the first other-spout lick and its classes.
``mice`` (primary)           per mouse, over sessions, within session, task variant, chosen side; example rasters.
``states`` (supporting)      incidence by task state and a descriptive logistic model per mouse.
``next_choice`` (primary)    raw P(switch next) with and without, by latency.
``definitions`` (sensitivity) candidate definitions side by side.

Question 2, next-choice prediction (``predict_<name>(events, licks, PredictSettings, design)``; one design matrix
shared by all of them, :func:`build_design`):

``predict_raw`` (primary), ``predict_baselines`` (primary), ``predict_windows`` (primary; with the per-lick strength
tables of :func:`strength_tables`), ``predict_full`` (primary), ``predict_conditional`` (primary),
``predict_sliding`` (supporting), ``predict_variants`` (sensitivity).

Question 3, raw DA and NE (functions ``neural_*``; inputs from :func:`neural_load_inputs`):

``neural`` (primary)         counts, outcome-aligned view, omission dip, lick-aligned R+ against matched R-,
                             same-spout control (latency-only and fully matched), successes, difference of differences.
``neural_variants`` (sensitivity)  the headline window tests under other definitions and trial sets.
``neural_medNAcc`` (supporting)    the same for DA medNAcc.
``neural_kinds`` (supporting)      default vs two-or-more vs single-contact regret licks side by side.

Phase 2 additions:

``spout_identity`` (supporting)  per-session evidence on spout identity (the two suspect sessions of 816883).
``single_contact`` (supporting)  is a single early other-spout contact a lick or a tongue sweep? (timing only).
``robustness`` (sensitivity)     every Phase 1 headline under other definitions, trial sets and subsets, recomputed
                                 by calling the section functions above with other settings.

Every choice sits in :class:`Settings` (nested: ``behavior``, ``predict``, ``neural``, ``identity``, ``single``,
``robustness``). ``run`` returns tidy tables (keys ``<section>/<table>``) and does no plotting; ``plot_*`` draw one
panel each; ``main`` writes ``<out_dir>/<section>/<table>.csv`` (or ``.parquet``), figures under ``<out_dir>/fig/``
and ``settings.json``.
"""
from __future__ import annotations

import dataclasses
import json
import os
import pickle
import time
import warnings
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from scipy import stats
from scipy import stats as sps
from scipy.special import expit
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold

from shared import config as cfg
from shared import regret_events as rev
from shared import stats as sst
from shared import style as sty

DATA_DIR = rev.DATA_DIR
ME_ROOT = rev.ME_ROOT
OUT_DIR = rev._paths.SCRATCH            # /root/capsule/scratch/dane/regret_licks with DANE_SCRATCH set
MAIN_DIR = os.path.join(OUT_DIR, "main")
NEURAL_CACHE_DIR = os.path.join(MAIN_DIR, "neural")     # the trace store of the neural sections (one pickle)

#: colours (Okabe-Ito): outcome and spout identity; signals use shared.style when they are drawn
COLOR = {"success": "#E69F00", "failure": "#7f7f7f", "chosen": "#333333", "other": "#009E73",
         "cue": "#0072B2", "rule": ["#333333", "#009E73", "#CC79A7"]}


def _ax(ax, size=(4.5, 3.2)):
    import matplotlib.pyplot as plt
    if ax is None:
        _, ax = plt.subplots(figsize=size)
    ax.spines[["top", "right"]].set_visible(False)
    return ax


def _jsonable(o):
    """Settings as JSON: dataclasses as dicts, numpy scalars as Python numbers, non-finite floats as strings."""
    if dataclasses.is_dataclass(o):
        return {k: _jsonable(v) for k, v in dataclasses.asdict(o).items()}
    if isinstance(o, dict):
        return {k: _jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_jsonable(v) for v in o]
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    if isinstance(o, float) and not np.isfinite(o):
        return str(o)
    return o


# ======================================================================================
# QUESTION 1: BEHAVIOUR (Phase 1 workstream A)
# ======================================================================================
#: colours (Okabe-Ito): outcome and spout identity, and the candidate definitions
BEHAVIOR_COLOR = {"success": "#E69F00", "failure": "#555555", "chosen": "#333333", "other": "#009E73", "cue": "#0072B2",
         "defs": ["#000000", "#0072B2", "#56B4E9", "#009E73", "#CC79A7", "#D55E00", "#E69F00"]}
GROUPS = ("failure", "success")


def _default_definitions() -> tuple:
    """Candidate definitions drawn side by side (section ``definitions``). ``{B}`` in a name means the early
    boundary is filled in from the settings (``early_boundary_s``) by :func:`definitions_for`."""
    return (
        rev.RegretDefinition(name="any"),
        rev.RegretDefinition(name="early"),
        rev.RegretDefinition(name="early_strict", rule="strict"),
        rev.RegretDefinition(name="early_from_0.2s", lat_min_s=0.2),
        rev.RegretDefinition(name="early_2licks", min_other_licks=2, run_window_s=0.5),
        rev.RegretDefinition(name="early_strict_2licks", rule="strict", min_other_licks=2, run_window_s=0.5),
        rev.RegretDefinition(name="any_2licks", min_other_licks=2, run_window_s=0.5),
        rev.RegretDefinition(name="late_window"),
    )


@dataclass(frozen=True)
class BehaviorSettings:
    """Every analytic choice of the behavioural description.

    Attributes
    ----------
    trial_set_rule : TrialSetRule
        Which trials are failures / successes (default: auto-water trials, the trial after one and the 13
        reward-delay sessions out).
    sensitivity_rule : TrialSetRule
        The auto-water sensitivity check of the headline incidence (auto-water trials and the trial after one put
        back; auto-water trials count as successes).
    definition : RegretDefinition
        The plain definition: the first other-spout lick (default identity rule) before the next go cue.
    early_boundary_s : float
        Early / late class boundary, s from the choice lick (provisional 1.5 s; ``main`` replaces it with the
        data-derived boundary of section ``timing`` when ``boundary_from_data``).
    boundary_from_data : bool
        Replace ``early_boundary_s`` by the section-``timing`` boundary before sections 3-7.
    candidate_definitions : tuple of RegretDefinition
        Section ``definitions``; names starting with ``early`` get ``lat_max_s = early_boundary_s``, ``late_window``
        gets ``lat_min_s = early_boundary_s``.
    min_trials_session : int
        Per-session fractions use sessions with at least this many trials of the group; mouse value = mean over
        those sessions (sessions -> mouse). Conditional probabilities (P(switch | ...), binned states) pool the
        mouse's trials and need ``min_trials_cell`` trials per cell.
    min_trials_cell : int
    km_grid_s : tuple
        Time grid of the Kaplan-Meier curves (s from the choice lick).
    hazard_edges_s : tuple
        Bin edges of the hazard (s from the choice lick).
    rate_edges_s : tuple
        Bin edges of the lick rates aligned to the choice lick and to the next go cue.
    hr_tol : float
        Boundary rule: the start of the first bin after the hazard-ratio peak (peak searched below
        ``boundary_horizon_s``) from which the mouse-mean failure / success hazard ratio stays at or below ``hr_tol``
        for at least ``boundary_hold_s``.
    boundary_hold_s : float
    boundary_horizon_s : float
        Every included trial has about 5 s before the next cue (minimum censoring time).
    plateau_window_s : tuple
        Window of the failure hazard's own late plateau (second boundary rule: failure hazard back within
        ``hr_tol`` x its plateau).
    knowable_s : float
        Absence of water knowable within one lick cycle of the choice lick (P0 facts); marked on time axes.
    lick_cycle_s : float
        Median interval between licks in a train (P0 facts).
    train_gap_s : float
        Section ``sequence``: a neighbouring chosen-spout lick within this gap (about two lick cycles) puts a single
        other-spout contact "inside a chosen-spout train".
    run_window_s : float
        Section ``sequence``: a second other-spout lick within this window of the first makes a "run".
    seq_len : int
        Spout sequences of the first ``seq_len`` licks after the choice lick.
    latency_class_edges_s : tuple
        Latency bins for the class shares and P(switch) by latency.
    exposure_window_s : float
        Section ``states``: outcome of the per-mouse logistic model = an other-spout lick within this many s of the
        choice lick; every included trial has at least this exposure (trials with less are dropped and counted).
    state_bins : int
        Within-mouse quantile bins of continuous task states.
    n_raster_mice : int
        Example rasters: mice spanning low to high regret incidence.
    raster_window_s : tuple
    raster_trials : int
        Failures drawn per example mouse (a random sample, sorted by latency).
    seed : int
    """
    trial_set_rule: rev.TrialSetRule = field(default_factory=rev.TrialSetRule)
    sensitivity_rule: rev.TrialSetRule = field(
        default_factory=lambda: rev.TrialSetRule(auto_water="include", after_auto_water="include"))
    definition: rev.RegretDefinition = field(default_factory=rev.RegretDefinition)
    early_boundary_s: float = 1.5
    boundary_from_data: bool = True
    candidate_definitions: tuple = field(default_factory=_default_definitions)
    min_trials_session: int = 10
    min_trials_cell: int = 10
    km_grid_s: tuple = tuple(np.round(np.arange(0, 20.0001, 0.01), 3))
    hazard_edges_s: tuple = tuple(np.round(np.r_[np.arange(0, 3.0, 0.1), np.arange(3.0, 6.0, 0.25),
                                                 np.arange(6.0, 15.01, 1.0)], 3))
    rate_edges_s: tuple = tuple(np.round(np.arange(0, 12.001, 0.1), 3))
    hr_tol: float = 1.25
    boundary_hold_s: float = 0.5
    boundary_horizon_s: float = 5.0
    plateau_window_s: tuple = (3.0, 5.0)
    knowable_s: float = 0.2
    lick_cycle_s: float = 0.165
    train_gap_s: float = 0.35
    run_window_s: float = 0.5
    seq_len: int = 6
    latency_class_edges_s: tuple = (0.0, 0.25, 0.5, 1.0, 1.5, 2.0, 3.0, 5.0, np.inf)
    exposure_window_s: float = 5.0
    state_bins: int = 4
    n_raster_mice: int = 4
    raster_window_s: tuple = (-0.5, 8.0)
    raster_trials: int = 80
    seed: int = 0


def definitions_for(settings: BehaviorSettings) -> list:
    """The candidate definitions with the early boundary of ``settings`` filled in."""
    out = []
    for d in settings.candidate_definitions:
        if d.name.startswith("early"):
            d = dataclasses.replace(d, lat_max_s=settings.early_boundary_s)
        elif d.name.startswith("late"):
            d = dataclasses.replace(d, lat_min_s=settings.early_boundary_s)
        out.append(d)
    return out


# --------------------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------------------
_KEEP = ["subject", "ses_idx", "trial", "session_ordinal", "trial_frac", "choice", "censor_s", "switch_next",
         "rewarded", "auto_water", "after_auto_water", "reward_delay_type", "poor_model_fit"]


def behavior_trial_frame(trials: pd.DataFrame, licks: pd.DataFrame, settings: BehaviorSettings,
                definition: Optional[rev.RegretDefinition] = None, rule: Optional[rev.TrialSetRule] = None,
                extra: Sequence[str] = ()) -> pd.DataFrame:
    """Failure and success trials with the event lick of ``definition`` (default ``settings.definition``).

    Returns
    -------
    DataFrame
        One row per failure / success trial: ``group``, ``has_event``, ``event_lat``, ``event_to_next_cue``,
        ``event_period``, ``n_chosen_before``, ``early`` / ``late`` (the event's latency class at
        ``settings.early_boundary_s``), ``switch_next`` (float, NaN when there is no next answered trial) and the
        columns of ``_KEEP`` and ``extra``.
    """
    d = definition or settings.definition
    ts = rev.trial_sets(trials, rule or settings.trial_set_rule)
    ev = rev.first_other_lick(trials, licks, d)
    keep = ts["failure"] | ts["success"]
    cols = list(dict.fromkeys(_KEEP + list(extra)))
    df = trials.loc[keep, cols].copy()
    df["group"] = np.where(ts.loc[keep, "failure"], "failure", "success")
    for c in ("has_event", "event_lat", "event_to_next_cue", "event_period", "n_chosen_before", "event_time"):
        df[c] = ev.loc[keep, c]
    df["has_event"] = df["has_event"].astype(bool)
    b = settings.early_boundary_s
    df["early"] = df["has_event"] & (df["event_lat"] < b)
    df["late"] = df["has_event"] & (df["event_lat"] >= b)
    df["switch_next"] = pd.to_numeric(df["switch_next"], errors="coerce").astype(float)
    return df.reset_index(drop=True)


def _ses_mouse(df: pd.DataFrame, value: str, by: Sequence[str] = ("group",), min_n: int = 1) -> tuple:
    """Session fractions (sessions with >= min_n trials) then mouse means. Returns (session table, mouse table)."""
    by = list(by)
    ses = df.groupby(by + ["subject", "ses_idx"], observed=True)[value].agg(["mean", "size", "sum"]).reset_index()
    ses = ses.rename(columns={"mean": "frac", "size": "n_trials", "sum": "n_events"})
    use = ses[ses["n_trials"] >= min_n]
    mouse = use.groupby(by + ["subject"], observed=True).agg(
        frac=("frac", "mean"), n_sessions=("frac", "size"), n_trials=("n_trials", "sum"),
        n_events=("n_events", "sum")).reset_index()
    pooled = df.groupby(by + ["subject"], observed=True)[value].mean().rename("frac_pooled_trials").reset_index()
    return ses, mouse.merge(pooled, on=by + ["subject"], how="left")


def _paired_mice(mouse: pd.DataFrame, value: str = "frac", a: str = "failure", b: str = "success",
                 col: str = "group") -> dict:
    """Wilcoxon across mice of a - b, mice with a > b."""
    w = mouse.pivot(index="subject", columns=col, values=value)
    if a not in w or b not in w:
        return dict(n_mice=0)
    w = w[[a, b]].dropna()
    dif = w[a] - w[b]
    mean, p, n = sst.wilcoxon_animals(dif.to_numpy())
    return dict(n_mice=n, mean_a=float(w[a].mean()), mean_b=float(w[b].mean()), mean_diff=mean, p_wilcoxon=p,
                mice_a_gt_b=int((dif > 0).sum()), ratio_of_means=float(w[a].mean() / w[b].mean()),
                median_mouse_ratio=float((w[a] / w[b]).replace(np.inf, np.nan).median()))


def km_curve(t_obs: np.ndarray, event: np.ndarray, grid: np.ndarray) -> np.ndarray:
    """Kaplan-Meier survival on ``grid`` (right-continuous step); events before censorings at tied times."""
    t_obs = np.asarray(t_obs, float)
    event = np.asarray(event, bool)
    ok = np.isfinite(t_obs)
    t_obs, event = t_obs[ok], event[ok]
    ts = np.sort(t_obs)
    et, d = np.unique(t_obs[event], return_counts=True)
    n_risk = len(ts) - np.searchsorted(ts, et, "left")
    s = np.cumprod(1.0 - d / n_risk)
    idx = np.searchsorted(et, grid, "right") - 1
    return np.where(idx >= 0, s[np.clip(idx, 0, None)], 1.0)


def binned_hazard(t_obs: np.ndarray, event: np.ndarray, edges: np.ndarray) -> pd.DataFrame:
    """Events per s at risk in each bin [lo, hi): exposure = time each trial spends at risk in the bin."""
    t_obs = np.asarray(t_obs, float)
    event = np.asarray(event, bool)
    lo, hi = np.asarray(edges[:-1]), np.asarray(edges[1:])
    expo = np.clip(t_obs[:, None] - lo[None, :], 0, (hi - lo)[None, :]).sum(0)
    n_ev = np.histogram(t_obs[event], edges)[0]
    at_risk = (t_obs[:, None] >= lo[None, :]).sum(0)
    return pd.DataFrame(dict(lo=lo, hi=hi, mid=(lo + hi) / 2, n_events=n_ev, exposure_s=expo, n_at_risk=at_risk,
                             hazard=np.where(expo > 0, n_ev / np.where(expo > 0, expo, 1), np.nan)))


def _t_obs(df: pd.DataFrame) -> np.ndarray:
    return np.where(df["has_event"], df["event_lat"], df["censor_s"]).astype(float)


def _counts_rows(df: pd.DataFrame, step: str, by: str = "group") -> list:
    rows = []
    for g, x in df.groupby(by, observed=True):
        rows.append(dict(step=step, group=g, mice=x["subject"].nunique(), sessions=x["ses_idx"].nunique(),
                         trials=len(x)))
    return rows


def _stream(licks: pd.DataFrame, rule: str) -> pd.DataFrame:
    """Kept licks of identity ``rule`` inside responded trials' intervals, the choice lick included, sorted:
    ``ses_idx, trial, time, t_from_choice, t_to_next_cue, spout_rel`` (C = chosen, O = other, choice lick = C)."""
    lk = rev._interval_licks(licks, rule)
    lk["spout_rel"] = np.where(lk["same_spout"], "C", "O")
    ch = licks.loc[licks["is_choice_lick"].to_numpy(bool) & licks["trial"].notna().to_numpy(),
                   ["ses_idx", "trial", "time", "t_from_choice", "t_to_next_cue", "period"]].copy()
    ch["trial"] = ch["trial"].astype("int64")
    ch["same_spout"] = True
    ch["spout_rel"] = "C"
    ch["is_choice"] = True
    lk["is_choice"] = False
    out = pd.concat([ch, lk], ignore_index=True)
    return out.sort_values(["ses_idx", "trial", "time"], kind="stable").reset_index(drop=True)


# --------------------------------------------------------------------------------------
# section 1: incidence
# --------------------------------------------------------------------------------------
def section_incidence(events: pd.DataFrame, licks: pd.DataFrame, settings: BehaviorSettings) -> Dict[str, pd.DataFrame]:
    """Fraction of failures / successes with an other-spout lick before the next go cue (any, early, late)."""
    df = behavior_trial_frame(events, licks, settings)
    counts = _counts_rows(df, "failure / success trials (default trial sets)")
    pooled, mice, sessions, tests = [], [], [], []
    for cls in ("has_event", "early", "late"):
        name = {"has_event": "any"}.get(cls, cls)
        for g, x in df.groupby("group"):
            pooled.append(dict(cls=name, group=g, mice=x.subject.nunique(), sessions=x.ses_idx.nunique(),
                               trials=len(x), n_events=int(x[cls].sum()), frac=float(x[cls].mean())))
        ses, mouse = _ses_mouse(df, cls, min_n=settings.min_trials_session)
        ses["cls"], mouse["cls"] = name, name
        sessions.append(ses)
        mice.append(mouse)
        tests.append(dict(cls=name, **_paired_mice(mouse)))
    ses_all = pd.concat(sessions, ignore_index=True)
    for g in GROUPS:
        s = ses_all[(ses_all.cls == "any") & (ses_all.group == g)]
        u = s[s.n_trials >= settings.min_trials_session]
        counts.append(dict(step=f"sessions with >= {settings.min_trials_session} trials (per-session fractions)",
                           group=g, mice=u.subject.nunique(), sessions=len(u), trials=int(u.n_trials.sum())))
    # auto-water sensitivity of the headline (any) incidence
    sens = behavior_trial_frame(events, licks, settings, rule=settings.sensitivity_rule, extra=("auto_water",))
    counts += _counts_rows(sens, "sensitivity: auto-water trials and the trial after one put back")
    srows = []
    for label, x in (("default", df), ("auto water put back", sens)):
        for g, y in x.groupby("group"):
            srows.append(dict(trial_sets=label, group=g, trials=len(y), n_events=int(y.has_event.sum()),
                              frac=float(y.has_event.mean())))
        _, m = _ses_mouse(x, "has_event", min_n=settings.min_trials_session)
        srows.append(dict(trial_sets=label, group="failure - success (mice)", **_paired_mice(m)))
    aw = sens[sens.auto_water]
    srows.append(dict(trial_sets="auto-water trials only", group="success", trials=len(aw),
                      n_events=int(aw.has_event.sum()), frac=float(aw.has_event.mean()) if len(aw) else np.nan))
    return dict(pooled=pd.DataFrame(pooled), mouse=pd.concat(mice, ignore_index=True), session=ses_all,
                tests=pd.DataFrame(tests), sensitivity=pd.DataFrame(srows), counts=pd.DataFrame(counts))


# --------------------------------------------------------------------------------------
# section 2: timing with censoring
# --------------------------------------------------------------------------------------
def _boundary(hz: pd.DataFrame, settings: BehaviorSettings, col: str = "hr_mouse_mean") -> dict:
    """Data-derived early / late boundary from a hazard table with ``lo, hi`` and ratio column ``col``: the start of
    the first bin after the peak (searched below 3 s) from which ``col`` stays <= ``hr_tol`` for
    ``boundary_hold_s`` (a missing or infinite ratio counts as above)."""
    h = hz.sort_values("lo").reset_index(drop=True)
    h = h[h["lo"] < settings.boundary_horizon_s].reset_index(drop=True)
    r = h[col].replace(np.inf, np.nan)
    early_part = r[h["hi"] <= 3.0]
    if early_part.notna().sum() == 0:
        return dict(boundary_s=np.nan, peak_s=np.nan, peak_ratio=np.nan)
    ipk = int(early_part.idxmax())
    low = (h[col] <= settings.hr_tol).to_numpy()
    bnd = np.nan
    for j in range(ipk + 1, len(h)):
        span = (h["lo"] >= h.loc[j, "lo"]) & (h["lo"] < h.loc[j, "lo"] + settings.boundary_hold_s - 1e-9)
        if low[span.to_numpy()].all():
            bnd = float(h.loc[j, "lo"])
            break
    return dict(boundary_s=bnd, peak_s=float(h.loc[ipk, "mid"]), peak_ratio=float(h.loc[ipk, col]))


def section_timing(events: pd.DataFrame, licks: pd.DataFrame, settings: BehaviorSettings) -> Dict[str, pd.DataFrame]:
    """Kaplan-Meier, hazard, hazard ratio, choice- and cue-aligned lick rates, and the early / late boundary."""
    df = behavior_trial_frame(events, licks, settings, extra=("next_delay_resets", "cue_postponed_s"))
    df["t_obs"] = _t_obs(df)
    grid = np.asarray(settings.km_grid_s)
    edges = np.asarray(settings.hazard_edges_s)
    km_rows, hz_rows = [], []
    for (g, m), x in df.groupby(["group", "subject"]):
        s = km_curve(x.t_obs, x.has_event, grid)
        km_rows.append(pd.DataFrame(dict(group=g, subject=m, t=grid, surv=s, n_trials=len(x))))
        h = binned_hazard(x.t_obs.to_numpy(), x.has_event.to_numpy(), edges)
        h["group"], h["subject"] = g, m
        hz_rows.append(h)
    for g, x in df.groupby("group"):
        s = km_curve(x.t_obs, x.has_event, grid)
        km_rows.append(pd.DataFrame(dict(group=g, subject="pooled", t=grid, surv=s, n_trials=len(x))))
        h = binned_hazard(x.t_obs.to_numpy(), x.has_event.to_numpy(), edges)
        h["group"], h["subject"] = g, "pooled"
        hz_rows.append(h)
    km = pd.concat(km_rows, ignore_index=True)
    hz = pd.concat(hz_rows, ignore_index=True)
    km_mouse = km[km.subject != "pooled"]
    km_summary = km_mouse.groupby(["group", "t"]).surv.agg(
        mean="mean", sem=lambda v: v.std(ddof=1) / np.sqrt(len(v)), q25=lambda v: v.quantile(.25),
        q75=lambda v: v.quantile(.75), n_mice="size").reset_index()
    # hazard ratio per mouse (where the mouse has exposure in both groups) and of the mouse means
    hm = hz[hz.subject != "pooled"].pivot_table(index=["subject", "lo", "hi", "mid"], columns="group",
                                                values="hazard").reset_index()
    hm["hr"] = hm["failure"] / hm["success"]
    hm["log2_hr"] = np.log2(hm["hr"].where((hm["failure"] > 0) & (hm["success"] > 0)))
    hsum = hm.groupby(["lo", "hi", "mid"]).agg(
        hz_failure_mean=("failure", "mean"), hz_success_mean=("success", "mean"),
        log2_hr_median=("log2_hr", "median"), n_mice_hr=("log2_hr", "count"),
        mice_fail_gt_succ=("hr", lambda v: int((v > 1).sum())), n_mice=("hr", "size")).reset_index()
    hsum["hr_mouse_mean"] = hsum["hz_failure_mean"] / hsum["hz_success_mean"]
    hsum["p_wilcoxon_log_hr"] = [sst.wilcoxon_animals(x.log2_hr.to_numpy())[1] for _, x in hm.groupby("lo")]
    plateau = hsum[(hsum.lo >= settings.plateau_window_s[0]) & (hsum.hi <= settings.plateau_window_s[1] + 1e-9)]
    fail_plateau = float((plateau.hz_failure_mean * (plateau.hi - plateau.lo)).sum() / (plateau.hi - plateau.lo).sum())
    hsum["fail_over_own_plateau"] = hsum["hz_failure_mean"] / fail_plateau
    b1 = _boundary(hsum, settings, "hr_mouse_mean")
    b2 = _boundary(hsum, settings, "fail_over_own_plateau")
    # per-mouse boundaries (same rule, the mouse's own hazard ratio)
    per_mouse = []
    for m, x in hm.groupby("subject"):
        bm = _boundary(x.rename(columns={"hr": "hr_m"}), settings, "hr_m")
        per_mouse.append(dict(subject=m, **bm))
    per_mouse = pd.DataFrame(per_mouse)
    bnd = pd.DataFrame([
        dict(rule=f"failure/success hazard ratio (mouse means) <= {settings.hr_tol} for {settings.boundary_hold_s} s "
                  "after the peak", **b1, plateau_hz_failure=fail_plateau),
        dict(rule=f"failure hazard <= {settings.hr_tol} x its own {settings.plateau_window_s} s plateau",
             **b2, plateau_hz_failure=fail_plateau),
        dict(rule="per-mouse hazard ratio rule: median over mice", boundary_s=float(per_mouse.boundary_s.median()),
             peak_s=float(per_mouse.peak_s.median()), peak_ratio=float(per_mouse.peak_ratio.median())),
    ])
    # lick rates (all kept licks, not only the first) aligned to the choice and to the next cue, per trial at risk
    st = _stream(licks, settings.definition.rule)
    st = st[~st.is_choice]
    key = df[["ses_idx", "trial", "group", "subject", "censor_s"]]
    st = st.merge(key, on=["ses_idx", "trial"], how="inner")
    redges = np.asarray(settings.rate_edges_s)
    rate_rows = []
    for align, col in (("choice", "t_from_choice"), ("next_cue", "t_to_next_cue")):
        for (g, m), x in df.groupby(["group", "subject"]):
            lk = st[(st.group == g) & (st.subject == m)]
            # a trial covers bin [lo, hi) from the choice (or (lo, hi] before the cue) when censor_s >= hi
            cov = (x.censor_s.to_numpy()[:, None] >= redges[None, 1:]).sum(0)
            for sp in ("C", "O"):
                v = lk.loc[(lk.spout_rel == sp) & (lk.censor_s >= 0), [col, "censor_s"]]
                # count a lick in a bin only from trials that cover the whole bin (same trials as the denominator)
                b = np.digitize(v[col].to_numpy(), redges) - 1
                okb = (b >= 0) & (b < len(redges) - 1)
                okb &= v["censor_s"].to_numpy() >= redges[np.clip(b + 1, 0, len(redges) - 1)]
                n = np.bincount(b[okb], minlength=len(redges) - 1)[: len(redges) - 1]
                w = np.diff(redges)
                rate_rows.append(pd.DataFrame(dict(align=align, group=g, subject=m, spout=sp, lo=redges[:-1],
                                                   hi=redges[1:], n_licks=n, n_trials_cover=cov,
                                                   rate_hz=np.where(cov > 0, n / np.maximum(cov, 1) / w, np.nan))))
    rates = pd.concat(rate_rows, ignore_index=True)
    # first other-spout licks seen from the next cue: per trial covering the bin, per s
    first_cue = []
    for (g, m), x in df.groupby(["group", "subject"]):
        cov = (x.censor_s.to_numpy()[:, None] >= redges[None, 1:]).sum(0)
        e = x[x.has_event & (x.censor_s >= 0)]
        b = np.digitize(e.event_to_next_cue.to_numpy(), redges) - 1
        okb = (b >= 0) & (b < len(redges) - 1)
        okb &= e.censor_s.to_numpy() >= redges[np.clip(b + 1, 0, len(redges) - 1)]
        n = np.bincount(b[okb], minlength=len(redges) - 1)[: len(redges) - 1]
        first_cue.append(pd.DataFrame(dict(group=g, subject=m, lo=redges[:-1], hi=redges[1:], n_events=n,
                                           n_trials_cover=cov, density_hz=np.where(cov > 0, n / np.maximum(cov, 1) /
                                                                                   np.diff(redges), np.nan))))
    first_cue = pd.concat(first_cue, ignore_index=True)
    # period of the first other-spout lick (consumption / iti / delay) by group and class
    b_use = b1["boundary_s"] if (settings.boundary_from_data and np.isfinite(b1["boundary_s"])) else settings.early_boundary_s
    ev_df = df[df.has_event]
    per = ev_df.assign(cls=np.where(ev_df.event_lat < b_use, "early", "late")) \
        .groupby(["group", "cls", "event_period"]).size().rename("n").reset_index()
    per["frac"] = per.n / per.groupby(["group", "cls"]).n.transform("sum")
    per["boundary_s"] = b_use
    cens = df.groupby("group").censor_s.describe(percentiles=[.05, .5, .95]).reset_index()
    counts = _counts_rows(df, "failure / success trials (all have a next go cue)")
    return dict(km=km, km_summary=km_summary, hazard=hz, hazard_mouse=hm, hazard_summary=hsum, boundary=bnd,
                boundary_per_mouse=per_mouse, rates=rates, first_from_cue=first_cue, period=per, censor=cens,
                counts=pd.DataFrame(counts))


# --------------------------------------------------------------------------------------
# section 3: the lick sequence
# --------------------------------------------------------------------------------------
FOL_CLASSES = ("run", "touch_in_train", "touch_then_back", "single_after_train", "isolated")


def _lat_bin(x: np.ndarray, edges: Sequence[float]) -> np.ndarray:
    e = np.asarray(edges, float)
    lab = np.array([f"{a:g}-{b:g}" if np.isfinite(b) else f">={a:g}" for a, b in zip(e[:-1], e[1:])], dtype=object)
    i = np.searchsorted(e, x, "right") - 1
    out = np.full(len(x), None, dtype=object)
    ok = np.isfinite(x) & (i >= 0) & (i < len(lab))
    out[ok] = lab[i[ok]]
    return out


def _trial_rows(events: pd.DataFrame, df: pd.DataFrame) -> np.ndarray:
    """Row positions in ``events`` of the (ses_idx, trial) rows of ``df``."""
    keys = pd.MultiIndex.from_frame(events[["ses_idx", "trial"]].astype({"trial": "int64"}))
    return keys.get_indexer(pd.MultiIndex.from_frame(df[["ses_idx", "trial"]].astype({"trial": "int64"})))


def sequence_frame(events: pd.DataFrame, licks: pd.DataFrame, settings: BehaviorSettings,
                   definition: Optional[rev.RegretDefinition] = None) -> tuple:
    """Per-trial lick-sequence measures around the event lick of ``definition`` (kept licks of its identity rule).

    Classes of the event lick (``fol_class``), from its neighbours in the kept-lick stream of the trial:
    ``run`` the next lick is on the other spout within ``run_window_s``; otherwise ``touch_in_train`` both
    neighbours are chosen-spout licks within ``train_gap_s``; ``touch_then_back`` only the next one is;
    ``single_after_train`` only the previous one is; ``isolated`` neither.

    Returns
    -------
    (DataFrame, DataFrame)
        The trial frame with ``prev_spout, gap_prev_s, next_spout, gap_next_s, fol_class, n_other_run,
        returns_to_chosen, first_bout_chosen, seq, lat_bin`` added, and the kept-lick stream of those trials.
    """
    d = definition or settings.definition
    df = behavior_trial_frame(events, licks, settings, definition=d)
    st = _stream(licks, d.rule).merge(df[["ses_idx", "trial", "group", "subject", "event_time", "has_event"]],
                                      on=["ses_idx", "trial"], how="inner")
    st = st.sort_values(["ses_idx", "trial", "time"], kind="stable").reset_index(drop=True)
    grp = [st["ses_idx"], st["trial"]]
    st["pos"] = st.groupby(["ses_idx", "trial"], sort=False).cumcount()
    newt = (st["pos"] == 0).to_numpy()
    t = st["time"].to_numpy()
    sp = st["spout_rel"].to_numpy()
    same_prev = ~newt
    same_next = np.r_[~newt[1:], False]
    st["prev_spout"] = np.where(same_prev, np.r_[None, sp[:-1]], None)
    st["gap_prev_s"] = np.where(same_prev, np.r_[np.nan, np.diff(t)], np.nan)
    st["next_spout"] = np.where(same_next, np.r_[sp[1:], None], None)
    st["gap_next_s"] = np.where(same_next, np.r_[np.diff(t), np.nan], np.nan)
    # first chosen-spout bout from the choice lick: ends at a gap > bout gap or at the first other-spout lick
    brk = (~st["is_choice"].to_numpy()) & ((st["gap_prev_s"].to_numpy() > rev.EventSettings().bout_gap_s) | (sp == "O"))
    st["after_break"] = pd.Series(brk).groupby(grp).cummax().to_numpy()
    fb = st[~st["after_break"] & ~st["is_choice"]].groupby(["ses_idx", "trial"]).size().rename("first_bout_chosen")
    # the event lick and what follows it
    is_ev = (sp == "O") & (t == st["event_time"].to_numpy())
    st["is_event"] = is_ev
    st["after_event"] = pd.Series(is_ev).groupby(grp).cummax().to_numpy()
    aft = st[st["after_event"]].copy()
    seen_c = pd.Series(aft["spout_rel"].to_numpy() == "C").groupby(
        [aft["ses_idx"].to_numpy(), aft["trial"].to_numpy()]).cummax().to_numpy()
    aft["in_run"] = (~seen_c) & (aft["spout_rel"].to_numpy() == "O")
    aft["is_c"] = aft["spout_rel"].to_numpy() == "C"
    g = aft.groupby(["ses_idx", "trial"])
    after = pd.DataFrame({"n_other_run": g["in_run"].sum(), "returns_to_chosen": g["is_c"].any()})
    evrow = st.loc[is_ev, ["ses_idx", "trial", "prev_spout", "gap_prev_s", "next_spout", "gap_next_s"]]
    # spout sequence of the first seq_len licks after the choice lick ('-' = no further lick before the next cue)
    nc = st[~st["is_choice"] & (st["pos"] <= settings.seq_len)]
    seq = nc.groupby(["ses_idx", "trial"])["spout_rel"].agg("".join).rename("seq")
    df = df.merge(evrow, on=["ses_idx", "trial"], how="left").merge(
        after.reset_index(), on=["ses_idx", "trial"], how="left").merge(
        fb.reset_index(), on=["ses_idx", "trial"], how="left").merge(seq.reset_index(), on=["ses_idx", "trial"], how="left")
    df["first_bout_chosen"] = df["first_bout_chosen"].fillna(0)
    df["seq"] = df["seq"].fillna("").str.ljust(settings.seq_len, "-")
    gp, gn = df["gap_prev_s"].to_numpy(float), df["gap_next_s"].to_numpy(float)
    ps, ns = df["prev_spout"].to_numpy(), df["next_spout"].to_numpy()
    run = (ns == "O") & (gn < settings.run_window_s)
    pc = (ps == "C") & (gp <= settings.train_gap_s)
    ncl = (ns == "C") & (gn <= settings.train_gap_s)
    cls = np.select([run, pc & ncl, ncl, pc], ["run", "touch_in_train", "touch_then_back", "single_after_train"],
                    "isolated").astype(object)
    cls[~df["has_event"].to_numpy()] = None
    df["fol_class"] = cls
    df["lat_bin"] = _lat_bin(df["event_lat"].to_numpy(float), settings.latency_class_edges_s)
    return df, st


def section_sequence(events: pd.DataFrame, licks: pd.DataFrame, settings: BehaviorSettings) -> Dict[str, pd.DataFrame]:
    """Chosen-spout licks before, the gap, the run, the return, the class of the first other-spout lick, sequences."""
    df, st = sequence_frame(events, licks, settings)
    b = settings.early_boundary_s
    df["cls"] = np.where(~df.has_event, "none", np.where(df.event_lat < b, "early", "late"))
    ev = df[df.has_event]
    # class of the first other-spout lick: per mouse, by group, early / late and by latency bin
    rows = []
    for split, col in (("group/cls", "cls"), ("group/lat_bin", "lat_bin")):
        cnt = ev.groupby(["group", col, "subject", "fol_class"]).size().rename("n").reset_index()
        full = cnt.pivot_table(index=["group", col, "subject"], columns="fol_class", values="n", fill_value=0)
        n_ev = full.sum(axis=1)
        frac = full.div(n_ev, axis=0)
        frac["n_events_mouse"] = n_ev
        frac = frac.reset_index().melt(id_vars=["group", col, "subject", "n_events_mouse"], var_name="fol_class",
                                       value_name="frac")
        frac["split"] = split
        rows.append(frac.rename(columns={col: "level"}))
    cls_mouse = pd.concat(rows, ignore_index=True)
    cls_sum = cls_mouse[cls_mouse.n_events_mouse >= settings.min_trials_cell].groupby(
        ["split", "group", "level", "fol_class"]).agg(frac_mouse_mean=("frac", "mean"), n_mice=("frac", "size"),
                                                      n_events=("n_events_mouse", "sum")).reset_index()
    pooled_cls = ev.groupby(["group", "cls", "fol_class"]).size().rename("n").reset_index()
    pooled_cls["frac"] = pooled_cls.n / pooled_cls.groupby(["group", "cls"]).n.transform("sum")
    # distributions: chosen licks before the event; first-bout chosen licks on trials without one; the run
    dist = []
    for (g, c), x in df.groupby(["group", "cls"]):
        val = x["n_chosen_before"] if c != "none" else x["first_bout_chosen"]
        what = "n_chosen_before_event" if c != "none" else "first_bout_chosen_licks"
        vc = val.clip(upper=15).value_counts().sort_index()
        dist.append(pd.DataFrame(dict(group=g, cls=c, measure=what, value=vc.index, n=vc.to_numpy(),
                                      frac=vc.to_numpy() / vc.sum())))
        if c != "none":
            vc = x["n_other_run"].clip(upper=15).value_counts().sort_index()
            dist.append(pd.DataFrame(dict(group=g, cls=c, measure="n_other_run", value=vc.index, n=vc.to_numpy(),
                                          frac=vc.to_numpy() / vc.sum())))
    dist = pd.concat(dist, ignore_index=True)
    # the gap before the event lick, and the chosen -> chosen interval as reference
    gap_edges = np.r_[0, np.arange(0.05, 1.0, 0.025), 1.5, 2, 3, 5, 10, np.inf]
    gaps = []
    for (g, c), x in ev.groupby(["group", "cls"]):
        h = np.histogram(x.gap_prev_s.dropna(), gap_edges)[0]
        gaps.append(pd.DataFrame(dict(group=g, cls=c, what="previous lick -> first other", lo=gap_edges[:-1],
                                      hi=gap_edges[1:], n=h, frac=h / max(h.sum(), 1))))
    cc = st[(st.spout_rel == "C") & (st.prev_spout == "C") & ~st.is_choice & ~st.after_event]
    for g, x in cc.groupby("group"):
        h = np.histogram(x.gap_prev_s.dropna(), gap_edges)[0]
        gaps.append(pd.DataFrame(dict(group=g, cls="all", what="chosen -> chosen interval", lo=gap_edges[:-1],
                                      hi=gap_edges[1:], n=h, frac=h / max(h.sum(), 1))))
    gaps = pd.concat(gaps, ignore_index=True)
    # per-mouse summaries of the sequence
    ev2 = ev.assign(run_ge2=ev.n_other_run >= 2, ret=ev.returns_to_chosen.astype(float))
    summ = ev2.groupby(["group", "cls", "subject"]).agg(
        n_events=("has_event", "size"), n_chosen_before_median=("n_chosen_before", "median"),
        n_chosen_before_mean=("n_chosen_before", "mean"), gap_prev_median_s=("gap_prev_s", "median"),
        n_other_run_mean=("n_other_run", "mean"), frac_run_ge2=("run_ge2", "mean"),
        frac_returns_to_chosen=("ret", "mean")).reset_index()
    nb = df[~df.has_event].groupby(["group", "subject"]).first_bout_chosen.agg(["mean", "median", "size"]).reset_index()
    nb.columns = ["group", "subject", "first_bout_chosen_mean_noevent", "first_bout_chosen_median_noevent", "n_noevent"]
    # total kept licks by spout per trial (choice lick not counted), with / without an event
    rows_ev = _trial_rows(events, df)
    for spout in ("chosen", "other"):
        w = rev.licks_in_window(events, licks, 0.0, np.inf, spout, settings.definition.rule)
        df[f"n_{spout}_total"] = w.to_numpy()[rows_ev]
    tot = df.groupby(["group", "cls", "subject"])[["n_chosen_total", "n_other_total"]].mean().reset_index()
    # the most frequent spout sequences of the first licks after the choice lick
    seqs = []
    for g, x in df.groupby("group"):
        vc = x.seq.value_counts()
        mf_all = x.groupby("subject").seq.value_counts(normalize=True).rename("f").reset_index()
        for rank, (sq, n) in enumerate(vc.head(10).items(), 1):
            mf = mf_all[mf_all.seq == sq].set_index("subject").f.reindex(x.subject.unique()).fillna(0)
            seqs.append(dict(group=g, rank=rank, seq=sq, n=int(n), frac_pooled=n / len(x), frac_mouse_mean=mf.mean(),
                             n_trials=len(x)))
    seqs = pd.DataFrame(seqs)
    # incidence of each class per trial (early events), failure vs success per mouse, and P(switch next) by class
    inc_rows, sw_rows = [], []
    for c in FOL_CLASSES + ("any",):
        hit = (df.cls == "early") & ((df.fol_class == c) if c != "any" else True)
        x = df.assign(hit=hit.astype(float))
        _, m = _ses_mouse(x, "hit", min_n=settings.min_trials_session)
        t = _paired_mice(m)
        inc_rows.append(dict(fol_class=c, cls="early", **t))
        f = x[(x.group == "failure") & x.switch_next.notna() & ((x.cls == "none") | x.hit.astype(bool))]
        p = f.groupby(["subject", "hit"]).switch_next.agg(["mean", "size"]).reset_index()
        p = p[p["size"] >= settings.min_trials_cell].pivot(index="subject", columns="hit", values="mean").dropna()
        if 1.0 in p and 0.0 in p:
            dif = (p[1.0] - p[0.0]).to_numpy()
            mean, pv, n = sst.wilcoxon_animals(dif)
            sw_rows.append(dict(fol_class=c, cls="early", group="failure", p_switch_with=float(p[1.0].mean()),
                                p_switch_no_event=float(p[0.0].mean()), diff=mean, p_wilcoxon=pv, n_mice=n,
                                mice_pos=int((dif > 0).sum()), n_trials_with=int(f.hit.sum())))
    counts = _counts_rows(df, "failure / success trials") + _counts_rows(ev, "trials with a first other-spout lick")
    return dict(class_mouse=cls_mouse, class_summary=cls_sum, class_pooled=pooled_cls, distributions=dist, gaps=gaps,
                mouse=summ.merge(nb, on=["group", "subject"], how="left"), totals=tot, sequences=seqs,
                class_incidence=pd.DataFrame(inc_rows), class_switch=pd.DataFrame(sw_rows),
                counts=pd.DataFrame(counts))


# --------------------------------------------------------------------------------------
# section 4: which mice, sessions, moments
# --------------------------------------------------------------------------------------
def _classes(df: pd.DataFrame) -> dict:
    return {"any": df["has_event"].astype(float), "early": df["early"].astype(float), "late": df["late"].astype(float)}


def section_mice(events: pd.DataFrame, licks: pd.DataFrame, settings: BehaviorSettings) -> Dict[str, pd.DataFrame]:
    """Per mouse (incidence and early hazard), over sessions, within session, by task variant, by chosen side."""
    df = behavior_trial_frame(events, licks, settings, extra=("n_trials_session",))
    df["t_obs"] = _t_obs(df)
    b = settings.early_boundary_s
    lo_h = settings.knowable_s
    # per mouse: incidence and the early hazard (first other-spout licks per s at risk in [knowable, boundary))
    rows = []
    for (g, m), x in df.groupby(["group", "subject"]):
        h = binned_hazard(x.t_obs.to_numpy(), x.has_event.to_numpy(), np.array([lo_h, b]))
        r = dict(group=g, subject=m, sessions=x.ses_idx.nunique(), trials=len(x),
                 early_hazard_per_s=float(h.hazard.iloc[0]))
        for k, v in _classes(x).items():
            r[f"frac_{k}"] = float(v.mean())
        rows.append(r)
    per_mouse = pd.DataFrame(rows)
    # over each mouse's sessions in order (session_ordinal) and within the session (trial fraction)
    ses = df.groupby(["group", "subject", "ses_idx", "session_ordinal"]).agg(
        n=("has_event", "size"), frac_any=("has_event", "mean"), frac_early=("early", "mean"),
        frac_late=("late", "mean")).reset_index()
    ses = ses[ses.n >= settings.min_trials_session]
    trend = []
    for (g, m), x in ses.groupby(["group", "subject"]):
        for k in ("frac_any", "frac_early", "frac_late"):
            rho = sps.spearmanr(x.session_ordinal, x[k]).statistic if len(x) >= 4 else np.nan
            trend.append(dict(group=g, subject=m, measure=k, n_sessions=len(x), spearman_rho=rho))
    trend = pd.DataFrame(trend)
    trend_test = []
    for (g, k), x in trend.groupby(["group", "measure"]):
        mean, p, n = sst.wilcoxon_animals(x.spearman_rho.to_numpy())
        trend_test.append(dict(group=g, measure=k, mean_rho=mean, p_wilcoxon=p, n_mice=n,
                               mice_pos=int((x.spearman_rho > 0).sum())))
    df["frac_bin"] = pd.cut(df.trial_frac, np.linspace(0, 1, 6), include_lowest=True, labels=False)
    within = df.groupby(["group", "subject", "frac_bin"]).agg(
        n=("has_event", "size"), frac_any=("has_event", "mean"), frac_early=("early", "mean"),
        frac_late=("late", "mean")).reset_index()
    within = within[within.n >= settings.min_trials_cell]
    # task variant: reward-delay sessions (out of the default sets) with the same definition
    var = behavior_trial_frame(events, licks, settings,
                      rule=dataclasses.replace(settings.trial_set_rule, reward_delay_sessions="include"))
    variant = var.groupby(["reward_delay_type", "group"]).agg(
        mice=("subject", "nunique"), sessions=("ses_idx", "nunique"), trials=("has_event", "size"),
        frac_any=("has_event", "mean"), frac_early=("early", "mean"), frac_late=("late", "mean")).reset_index()
    # same mice only: immediate vs delay sessions of the 5 mice that had delay sessions
    dm = var.loc[var.reward_delay_type != "immediate", "subject"].unique()
    vm = var[var.subject.isin(dm)].assign(delay=lambda x: np.where(x.reward_delay_type == "immediate", "immediate", "delay"))
    variant_mice = vm.groupby(["subject", "delay", "group"]).agg(
        sessions=("ses_idx", "nunique"), trials=("has_event", "size"), frac_any=("has_event", "mean"),
        frac_early=("early", "mean")).reset_index()
    # chosen side, and the side relative to the session's majority side
    right_frac = df.groupby("ses_idx").choice.mean()
    df["session_right_frac"] = df.ses_idx.map(right_frac)
    df["preferred_side"] = np.where(df.session_right_frac == 0.5, "neither",
                                    np.where((df.choice == 1) == (df.session_right_frac > 0.5), "preferred", "non-preferred"))
    side = []
    for col in ("choice", "preferred_side"):
        x = df.groupby(["group", "subject", col]).agg(n=("has_event", "size"), frac_any=("has_event", "mean"),
                                                      frac_early=("early", "mean"), frac_late=("late", "mean")).reset_index()
        x = x[x.n >= settings.min_trials_cell].rename(columns={col: "level"})
        x["split"] = col
        x["level"] = x["level"].astype(str)
        side.append(x)
    side = pd.concat(side, ignore_index=True)
    side_test = []
    for (g, sp), x in side.groupby(["group", "split"]):
        a, bb = ("1", "0") if sp == "choice" else ("preferred", "non-preferred")
        for k in ("frac_any", "frac_early"):
            w = x.pivot(index="subject", columns="level", values=k)
            if a in w and bb in w:
                w = w[[a, bb]].dropna()
                dif = (w[a] - w[bb]).to_numpy()
                mean, p, n = sst.wilcoxon_animals(dif)
                side_test.append(dict(group=g, split=sp, contrast=f"{a} - {bb}", measure=k, mean_diff=mean,
                                      p_wilcoxon=p, n_mice=n, mice_pos=int((dif > 0).sum())))
    counts = _counts_rows(df, "failure / success trials") + [
        dict(step=f"sessions with >= {settings.min_trials_session} trials (session trend)", group=g,
             mice=x.subject.nunique(), sessions=len(x), trials=int(x.n.sum())) for g, x in ses.groupby("group")] + \
        _counts_rows(var, "reward-delay sessions put back (task variant)")
    return dict(per_mouse=per_mouse, sessions=ses, session_trend=trend, session_trend_test=pd.DataFrame(trend_test),
                within_session=within, variant=variant, variant_mice=variant_mice, side=side,
                side_test=pd.DataFrame(side_test), counts=pd.DataFrame(counts))


# --------------------------------------------------------------------------------------
# section 5: task states
# --------------------------------------------------------------------------------------
STATE_VARS = {
    # name: (column or derived, kind)
    "Q_chosen": "cont", "Q_unchosen": "cont", "Q_chosen_minus_unchosen": "cont", "RPE_earned": "cont",
    "P_chosen": "cont", "prev1_rewarded": "cat", "unrewarded_run": "cat", "trials_since_block_change": "cont",
    "p_reward_other": "cat", "bait_other": "cat", "switch": "cat", "log_rt": "cont", "censor_s": "cont",
    "trial_frac": "cont",
}
#: predictors of the descriptive per-mouse logistic model (RPE_earned = -Q_chosen on failures: left out)
MODEL_VARS = ("Q_chosen", "Q_unchosen", "P_chosen", "prev1_rewarded", "unrewarded_run_log", "trials_since_block_log",
              "p_reward_other", "bait_other", "switch", "log_rt", "trial_frac")


def _state_frame(events: pd.DataFrame, licks: pd.DataFrame, settings: BehaviorSettings) -> pd.DataFrame:
    df = behavior_trial_frame(events, licks, settings, extra=(
        "Q_chosen", "Q_unchosen", "RPE_earned", "P_chosen", "prev1_rewarded", "unrewarded_run",
        "trials_since_block_change", "p_reward_other", "bait_other", "switch", "go_cue", "choice_time"))
    model_cols = ["Q_chosen", "Q_unchosen", "RPE_earned", "P_chosen"]
    df.loc[df.poor_model_fit, model_cols] = np.nan        # explicit: latents of poor-fit sessions are not used
    df["Q_chosen_minus_unchosen"] = df.Q_chosen - df.Q_unchosen
    rt = df.choice_time - df.go_cue
    df["log_rt"] = np.log(rt.where(rt > 0))
    df["unrewarded_run_log"] = np.log1p(df.unrewarded_run)
    df["trials_since_block_log"] = np.log1p(df.trials_since_block_change)
    df["bait_other"] = df.bait_other.astype(float)
    w = settings.exposure_window_s
    df["event_in_window"] = (df.has_event & (df.event_lat < w)).astype(float)
    df["exposed"] = df.censor_s >= w
    return df


def section_states(events: pd.DataFrame, licks: pd.DataFrame, settings: BehaviorSettings) -> Dict[str, pd.DataFrame]:
    """Incidence by task state (binned within mouse) and one descriptive logistic model per mouse."""
    import statsmodels.api as sm
    df = _state_frame(events, licks, settings)
    counts = _counts_rows(df, "failure / success trials")
    counts += _counts_rows(df[df.exposed], f"censor_s >= {settings.exposure_window_s} s (fixed exposure window)")
    counts += _counts_rows(df[df.exposed & ~df.poor_model_fit], "and not a poor-model-fit session (latents usable)")
    binned = []
    for var, kind in STATE_VARS.items():
        x = df[df[var].notna()].copy()
        if kind == "cont":
            x["bin"] = x.groupby(["group", "subject"])[var].transform(
                lambda v: pd.qcut(v.rank(method="first"), settings.state_bins, labels=False))
        else:
            v = x[var].astype(float)
            x["bin"] = v.clip(upper=4) if var == "unrewarded_run" else v
        agg = x.groupby(["group", "subject", "bin"]).agg(
            n=("has_event", "size"), x_mean=(var, "mean"), frac_early=("early", "mean"),
            frac_window=("event_in_window", "mean"), frac_any=("has_event", "mean")).reset_index()
        agg = agg[agg.n >= settings.min_trials_cell]
        agg["var"] = var
        binned.append(agg)
    binned = pd.concat(binned, ignore_index=True)
    # descriptive logistic model per mouse, failures (and successes as the control), fixed exposure window
    coefs = []
    for outcome in ("early", "event_in_window"):
        for g in GROUPS:
            x0 = df[(df.group == g) & df.exposed & ~df.poor_model_fit]
            for m, x in x0.groupby("subject"):
                x = x.dropna(subset=list(MODEL_VARS))
                X = x[list(MODEL_VARS)].astype(float)
                X = X.loc[:, X.std() > 0]
                X = (X - X.mean()) / X.std()
                y = x[outcome].astype(float)
                if len(x) < 50 or y.sum() < 10:
                    continue
                try:
                    fit = sm.Logit(y.to_numpy(), sm.add_constant(X.to_numpy())).fit(disp=0, maxiter=200)
                    for name, c, se in zip(["const"] + list(X.columns), fit.params, fit.bse):
                        coefs.append(dict(outcome=outcome, group=g, subject=m, term=name, coef=c, se=se,
                                          n_trials=len(x), n_events=int(y.sum()), converged=bool(fit.mle_retvals["converged"])))
                except Exception as e:      # separation / singular: recorded, not silent
                    coefs.append(dict(outcome=outcome, group=g, subject=m, term="FIT_FAILED", coef=np.nan,
                                      se=np.nan, n_trials=len(x), n_events=int(y.sum()), converged=False, error=str(e)[:80]))
    coefs = pd.DataFrame(coefs)
    summ = []
    for (o, g, t), x in coefs[coefs.term != "FIT_FAILED"].groupby(["outcome", "group", "term"]):
        mean, p, n = sst.wilcoxon_animals(x.coef.to_numpy())
        summ.append(dict(outcome=o, group=g, term=t, mean_coef=mean, p_wilcoxon=p, n_mice=n,
                         mice_pos=int((x.coef > 0).sum())))
    return dict(binned=binned, coefs=coefs, coef_summary=pd.DataFrame(summ), counts=pd.DataFrame(counts))


# --------------------------------------------------------------------------------------
# section 6: next choice, raw
# --------------------------------------------------------------------------------------
def section_next_choice(events: pd.DataFrame, licks: pd.DataFrame, settings: BehaviorSettings) -> Dict[str, pd.DataFrame]:
    """P(switch on the next answered trial) with vs without an other-spout lick, and by its latency; per mouse."""
    df = behavior_trial_frame(events, licks, settings)
    counts = _counts_rows(df, "failure / success trials")
    df = df[df.switch_next.notna()]
    counts += _counts_rows(df, "with a next answered trial")
    df["lat_bin"] = _lat_bin(df.event_lat.to_numpy(float), settings.latency_class_edges_s)
    df["lat_bin"] = df["lat_bin"].where(df.has_event, "none")
    rows, tests = [], []
    for cls_name, hit in (("any", df.has_event), ("early", df.early), ("late", df.late)):
        x = df.assign(level=np.where(hit, "with", np.where(df.has_event, "other class", "none")))
        p = x.groupby(["group", "subject", "level"]).switch_next.agg(["mean", "size"]).reset_index()
        p["cls"] = cls_name
        rows.append(p)
        for g in GROUPS:
            w = p[(p.group == g) & (p["size"] >= settings.min_trials_cell)].pivot(index="subject", columns="level",
                                                                                   values="mean")
            if "with" in w and "none" in w:
                w = w[["with", "none"]].dropna()
                dif = (w["with"] - w["none"]).to_numpy()
                mean, pv, n = sst.wilcoxon_animals(dif)
                tests.append(dict(group=g, cls=cls_name, p_with=float(w["with"].mean()), p_none=float(w["none"].mean()),
                                  diff=mean, p_wilcoxon=pv, n_mice=n, mice_pos=int((dif > 0).sum())))
    by_class = pd.concat(rows, ignore_index=True).rename(columns={"mean": "p_switch", "size": "n"})
    lat = df.groupby(["group", "subject", "lat_bin"]).switch_next.agg(["mean", "size"]).reset_index() \
        .rename(columns={"mean": "p_switch", "size": "n"})
    lat_sum = lat[lat.n >= settings.min_trials_cell].groupby(["group", "lat_bin"]).agg(
        p_switch_mouse_mean=("p_switch", "mean"), n_mice=("p_switch", "size"), n_trials=("n", "sum")).reset_index()
    return dict(by_class=by_class, tests=pd.DataFrame(tests), by_latency=lat, by_latency_summary=lat_sum,
                counts=pd.DataFrame(counts))


# --------------------------------------------------------------------------------------
# section 7: definitions side by side
# --------------------------------------------------------------------------------------
def section_definitions(events: pd.DataFrame, licks: pd.DataFrame, settings: BehaviorSettings) -> Dict[str, pd.DataFrame]:
    """Candidate definitions: incidence per mouse after failure and success, ratio, P(switch next) with vs without."""
    rows, mouse_rows, counts = [], [], []
    for d in definitions_for(settings):
        df = behavior_trial_frame(events, licks, settings, definition=d)
        _, m = _ses_mouse(df, "has_event", min_n=settings.min_trials_session)
        m["definition"] = d.name
        t = _paired_mice(m)
        # P(switch next): failures with a next answered trial, pooled per mouse, cells with >= min_trials_cell
        sw = df[df.switch_next.notna()]
        counts.append(dict(definition=d.name, step="failure / success trials", **{
            f"{g}_trials": int((df.group == g).sum()) for g in GROUPS}))
        counts.append(dict(definition=d.name, step="with a next answered trial (P(switch))", **{
            f"{g}_trials": int((sw.group == g).sum()) for g in GROUPS}))
        ps = sw.groupby(["group", "subject", "has_event"]).switch_next.agg(["mean", "size"]).reset_index()
        ps = ps[ps["size"] >= settings.min_trials_cell]
        pw = ps.pivot_table(index=["group", "subject"], columns="has_event", values="mean").reset_index()
        pw.columns = ["group", "subject", "p_switch_without", "p_switch_with"][: len(pw.columns)]
        for g in GROUPS:
            x = pw[pw.group == g].dropna(subset=["p_switch_without", "p_switch_with"]) if "p_switch_with" in pw else pw.iloc[:0]
            dif = (x.p_switch_with - x.p_switch_without).to_numpy() if len(x) else np.array([])
            mean, p, n = sst.wilcoxon_animals(dif)
            t.update({f"{g}_p_switch_with": float(x.p_switch_with.mean()) if len(x) else np.nan,
                      f"{g}_p_switch_without": float(x.p_switch_without.mean()) if len(x) else np.nan,
                      f"{g}_switch_diff": mean, f"{g}_switch_p_wilcoxon": p, f"{g}_switch_n_mice": n,
                      f"{g}_switch_mice_pos": int((dif > 0).sum())})
        mm = m.merge(pw, on=["group", "subject"], how="left")
        mouse_rows.append(mm)
        pooled = df.groupby("group").has_event.agg(["sum", "mean", "size"])
        lat = df[df.has_event & (df.group == "failure")].event_lat
        rows.append(dict(definition=d.name, rule=d.rule, lat_min_s=d.lat_min_s, lat_max_s=d.lat_max_s,
                         min_other_licks=d.min_other_licks, run_window_s=d.run_window_s,
                         failure_events=int(pooled.loc["failure", "sum"]), failure_trials=int(pooled.loc["failure", "size"]),
                         failure_frac_pooled=float(pooled.loc["failure", "mean"]),
                         success_events=int(pooled.loc["success", "sum"]), success_trials=int(pooled.loc["success", "size"]),
                         success_frac_pooled=float(pooled.loc["success", "mean"]),
                         failure_lat_median_s=float(lat.median()) if len(lat) else np.nan,
                         failure_frac_mice=t.pop("mean_a", np.nan), success_frac_mice=t.pop("mean_b", np.nan),
                         **{("ratio_failure_success_" + k if k in ("ratio_of_means", "median_mouse_ratio") else
                             "incidence_" + k if k in ("mean_diff", "p_wilcoxon", "mice_a_gt_b", "n_mice") else k): v
                            for k, v in t.items()}))
    return dict(definitions=pd.DataFrame(rows), mouse=pd.concat(mouse_rows, ignore_index=True),
                counts=pd.DataFrame(counts))


# --------------------------------------------------------------------------------------
# plots (one panel each; ax=None makes a figure)
# --------------------------------------------------------------------------------------


def _mark_knowable(ax, settings: BehaviorSettings, label: bool = True):
    ax.axvspan(0, settings.knowable_s, color="#d0d0d0", alpha=0.5, lw=0,
               label="no water knowable (< 1 lick cycle)" if label else None)


def plot_incidence_mice(tables: dict, ax=None, cls: str = "any"):
    """Per-mouse fraction of failures vs successes with an other-spout lick (paired dots, mean over mice)."""
    ax = _ax(ax)
    m = tables["incidence/mouse"]
    m = m[m.cls == cls]
    w = m.pivot(index="subject", columns="group", values="frac").dropna()
    for _, r in w.iterrows():
        ax.plot([0, 1], [r.success, r.failure], "-", color="#bbbbbb", lw=0.8)
    ax.scatter(np.zeros(len(w)), w.success, color=BEHAVIOR_COLOR["success"], s=14, zorder=3)
    ax.scatter(np.ones(len(w)), w.failure, color=BEHAVIOR_COLOR["failure"], s=14, zorder=3)
    ax.plot([0, 1], [w.success.mean(), w.failure.mean()], "k-", lw=2.5)
    t = tables["incidence/tests"].set_index("cls").loc[cls]
    ax.set_xticks([0, 1], ["after success", "after failure"])
    ax.set_xlim(-0.4, 1.4)
    ax.set_ylabel("fraction of trials with an\nother-spout lick before next cue")
    ax.set_title(f"{cls}: failure > success in {int(t.mice_a_gt_b)}/{int(t.n_mice)} mice\n"
                 f"mean {t.mean_a:.3f} vs {t.mean_b:.3f}, Wilcoxon p = {t.p_wilcoxon:.2g}", fontsize=9)
    return ax


def plot_incidence_sessions(tables: dict, ax=None):
    """Per-session fraction (any) after failure against after success, one dot per session."""
    ax = _ax(ax)
    s = tables["incidence/session"]
    s = s[(s.cls == "any")]
    w = s.pivot_table(index=["subject", "ses_idx"], columns="group", values="frac").dropna()
    ax.scatter(w.success, w.failure, s=8, color=BEHAVIOR_COLOR["failure"], alpha=0.6)
    lim = [0, max(w.max().max(), 0.05) * 1.05]
    ax.plot(lim, lim, "k--", lw=0.8)
    ax.set_xlim(lim); ax.set_ylim(lim)
    ax.set_xlabel("fraction after success (per session)")
    ax.set_ylabel("fraction after failure (per session)")
    ax.set_title(f"any other-spout lick, {len(w)} sessions\nabove the diagonal: {(w.failure > w.success).mean():.0%}",
                 fontsize=9)
    return ax


def plot_incidence_classes(tables: dict, ax=None):
    """Mean over mice of the fraction with an early / late / any first other-spout lick, failure vs success."""
    ax = _ax(ax)
    m = tables["incidence/mouse"]
    for i, cls in enumerate(("early", "late", "any")):
        for j, g in enumerate(("success", "failure")):
            v = m[(m.cls == cls) & (m.group == g)].frac
            x = i + (j - 0.5) * 0.35
            ax.bar(x, v.mean(), 0.33, color=BEHAVIOR_COLOR[g], alpha=0.8, label=f"after {g}" if i == 0 else None)
            ax.scatter(np.full(len(v), x) + np.random.default_rng(0).uniform(-0.07, 0.07, len(v)), v, s=6, color="k",
                       zorder=3)
    b = tables.get("_settings").early_boundary_s if "_settings" in tables else np.nan
    ax.set_xticks([0, 1, 2], [f"early\n(< {b:.2g} s)", f"late\n(>= {b:.2g} s)", "any"])
    ax.set_ylabel("fraction of trials (mouse means)")
    ax.legend(frameon=False, fontsize=8)
    ax.set_title(f"Share of trials with a first other-spout lick early, late or at any time\n"
                 f"before the next cue (bars: mean of {m.subject.nunique()} mice; dots: mice)", fontsize=9)
    return ax


def plot_km(tables: dict, ax=None, settings: Optional[BehaviorSettings] = None, tmax: float = 12.0):
    """1 - Kaplan-Meier (cumulative share with a first other-spout lick), mean of mouse curves, mice thin."""
    ax = _ax(ax)
    settings = settings or tables["_settings"]
    km = tables["timing/km"]
    _mark_knowable(ax, settings)
    for g in GROUPS:
        x = km[(km.group == g) & (km.subject != "pooled") & (km.t <= tmax)]
        for _, y in x.groupby("subject"):
            ax.plot(y.t, 1 - y.surv, color=BEHAVIOR_COLOR[g], lw=0.5, alpha=0.35)
        s = tables["timing/km_summary"]
        s = s[(s.group == g) & (s.t <= tmax)]
        ax.plot(s.t, 1 - s["mean"], color=BEHAVIOR_COLOR[g], lw=2.2, label=f"after {g} (mean of {int(s.n_mice.iloc[0])} mice)")
    ax.axvline(settings.early_boundary_s, color="k", ls=":", lw=1)
    ax.set_xlabel("time from choice lick (s)")
    ax.set_ylabel("cumulative share with an other-spout lick\n(1 - Kaplan-Meier, censored at next cue)")
    ax.legend(frameon=False, fontsize=7, loc="upper left")
    ax.set_title("time to the first other-spout lick", fontsize=9)
    return ax


def plot_hazard(tables: dict, ax=None, settings: Optional[BehaviorSettings] = None, tmax: float = 10.0):
    """Hazard (first other-spout licks per trial at risk per s), mouse means with mice thin, failure vs success."""
    ax = _ax(ax)
    settings = settings or tables["_settings"]
    hz = tables["timing/hazard"]
    _mark_knowable(ax, settings, label=False)
    for g in GROUPS:
        x = hz[(hz.group == g) & (hz.subject != "pooled") & (hz.hi <= tmax)]
        for _, y in x.groupby("subject"):
            ax.step(y.lo, y.hazard, where="post", color=BEHAVIOR_COLOR[g], lw=0.4, alpha=0.15)
        s = tables["timing/hazard_summary"]
        s = s[s.hi <= tmax]
        ax.step(s.lo, s[f"hz_{g}_mean"], where="post", color=BEHAVIOR_COLOR[g], lw=2.2, label=f"after {g}")
    ax.axvline(settings.early_boundary_s, color="k", ls=":", lw=1, label=f"boundary {settings.early_boundary_s:.2g} s")
    ax.set_yscale("log")
    ax.set_ylim(5e-3, None)
    ax.set_xlabel("time from choice lick (s)")
    ax.set_ylabel("hazard of first other-spout lick\n(per trial at risk, per s)")
    ax.legend(frameon=False, fontsize=7)
    ax.set_title("hazard, mean over mice (thin: mice)", fontsize=9)
    return ax


def plot_hazard_ratio(tables: dict, ax=None, settings: Optional[BehaviorSettings] = None, tmax: float = 10.0):
    """Failure / success hazard ratio over time: per mouse (thin), ratio of mouse means and median mouse."""
    ax = _ax(ax)
    settings = settings or tables["_settings"]
    hm = tables["timing/hazard_mouse"]
    hm = hm[hm.hi <= tmax]
    _mark_knowable(ax, settings, label=False)
    for _, y in hm.groupby("subject"):
        ax.step(y.lo, y.hr.where(y.hr > 0), where="post", color="#999999", lw=0.5, alpha=0.5)
    s = tables["timing/hazard_summary"]
    s = s[s.hi <= tmax]
    ax.step(s.lo, s.hr_mouse_mean, where="post", color="k", lw=2.2, label="ratio of mouse-mean hazards")
    ax.step(s.lo, 2 ** s.log2_hr_median, where="post", color=BEHAVIOR_COLOR["cue"], lw=1.5, label="median mouse ratio")
    ax.axhline(1, color="k", lw=0.8)
    ax.axhline(settings.hr_tol, color="k", lw=0.6, ls="--")
    ax.axvline(settings.early_boundary_s, color="k", ls=":", lw=1)
    ax.set_yscale("log", base=2)
    ax.set_ylim(0.25, 64)
    ax.set_xlabel("time from choice lick (s)")
    ax.set_ylabel("hazard ratio failure / success")
    b = tables["timing/boundary"].iloc[0]
    ax.set_title(f"boundary = {b.boundary_s:.2g} s: first return of the ratio to <= {settings.hr_tol}\n"
                 f"(held {settings.boundary_hold_s} s) after the peak at {b.peak_s:.2g} s", fontsize=9)
    ax.legend(frameon=False, fontsize=7)
    return ax


def plot_rates(tables: dict, ax=None, align: str = "choice", tmax: float = 10.0):
    """Other-spout (solid) and chosen-spout (thin) lick rate per trial covering the bin, mouse means."""
    ax = _ax(ax)
    r = tables["timing/rates"]
    r = r[(r["align"] == align) & (r["hi"] <= tmax)]
    for g in GROUPS:
        for sp, lw, ls in (("O", 2.0, "-"), ("C", 1.0, "--")):
            x = r[(r.group == g) & (r.spout == sp)]
            mm = x.groupby("lo").rate_hz.mean()
            xx = mm.index.to_numpy() if align == "choice" else -mm.index.to_numpy()
            ax.step(xx, mm.to_numpy(), where="post" if align == "choice" else "pre", color=BEHAVIOR_COLOR[g], lw=lw, ls=ls,
                    label=f"{g}, {'other' if sp == 'O' else 'chosen'} spout")
    ax.set_yscale("log")
    ax.set_ylim(1e-2, 10)
    if align == "choice":
        ax.set_xlabel("time from choice lick (s)")
    else:
        ax.axvspan(-1, 0, color=BEHAVIOR_COLOR["cue"], alpha=0.12, lw=0, label="last delay window (no licks possible)")
        ax.set_xlabel("time to next go cue (s)")
    ax.set_ylabel("licks per trial per s\n(trials covering the bin)")
    ax.legend(frameon=False, fontsize=6)
    ax.set_title(f"all kept licks aligned to the {'choice lick' if align == 'choice' else 'next go cue'}, mean over mice",
                 fontsize=9)
    return ax


def plot_first_from_cue(tables: dict, ax=None, tmax: float = 10.0):
    """First other-spout licks per trial per s as a function of time BEFORE the next cue (mouse means)."""
    ax = _ax(ax)
    f = tables["timing/first_from_cue"]
    f = f[f.hi <= tmax]
    for g in GROUPS:
        mm = f[f.group == g].groupby("lo").density_hz.mean()
        ax.step(-mm.index.to_numpy(), mm.to_numpy(), where="pre", color=BEHAVIOR_COLOR[g], lw=2, label=f"after {g}")
    ax.axvspan(-1, 0, color=BEHAVIOR_COLOR["cue"], alpha=0.12, lw=0, label="last delay window")
    ax.set_xlabel("time to next go cue (s)")
    ax.set_ylabel("first other-spout licks\nper trial per s")
    ax.legend(frameon=False, fontsize=7)
    ax.set_title("first other-spout lick seen from the next cue", fontsize=9)
    return ax


CLASS_COLOR = {"run": "#009E73", "single_after_train": "#56B4E9", "isolated": "#0072B2",
               "touch_in_train": "#CC79A7", "touch_then_back": "#E69F00"}


def plot_class_by_latency(tables: dict, ax=None, group: str = "failure"):
    """Section 3: class of the first other-spout lick by latency bin (stacked, mouse means)."""
    ax = _ax(ax)
    cs = tables["sequence/class_summary"]
    cs = cs[(cs.split == "group/lat_bin") & (cs.group == group)]
    order = [f"{a:g}-{b:g}" if np.isfinite(b) else f">={a:g}" for a, b in
             zip(tables["_settings"].latency_class_edges_s[:-1], tables["_settings"].latency_class_edges_s[1:])]
    order = [o for o in order if o in set(cs.level)]
    bottom = np.zeros(len(order))
    for c in FOL_CLASSES:
        v = cs[cs.fol_class == c].set_index("level").frac_mouse_mean.reindex(order).fillna(0).to_numpy()
        ax.bar(range(len(order)), v, bottom=bottom, color=CLASS_COLOR[c], label=c)
        bottom += v
    n = cs.groupby("level").n_events.first().reindex(order)
    for i, v in enumerate(n):
        ax.text(i, 1.01, f"{int(v)}", ha="center", fontsize=6)
    ax.set_xticks(range(len(order)), order, rotation=40, fontsize=7)
    ax.set_xlabel("latency of first other-spout lick (s)")
    ax.set_ylabel("share of first other-spout licks\n(mean over mice)")
    ax.set_ylim(0, 1.08)
    ax.set_title(f"after {group}: what the first other-spout lick is (numbers: n licks)", fontsize=9)
    if group == "failure":
        ax.legend(frameon=False, fontsize=6, loc="lower right")
    return ax


def plot_class_incidence(tables: dict, ax=None):
    """Section 3: early first other-spout licks of each class per trial, failure / success ratio and P(switch)."""
    ax = _ax(ax)
    ci = tables["sequence/class_incidence"].set_index("fol_class")
    sw = tables["sequence/class_switch"].set_index("fol_class")
    names = [c for c in FOL_CLASSES + ("any",) if c in ci.index]
    x = np.arange(len(names))
    ax.bar(x - 0.2, [ci.loc[c, "mean_a"] * 100 for c in names], 0.4, color=BEHAVIOR_COLOR["failure"], label="after failure")
    ax.bar(x + 0.2, [ci.loc[c, "mean_b"] * 100 for c in names], 0.4, color=BEHAVIOR_COLOR["success"], label="after success")
    for i, c in enumerate(names):
        r = ci.loc[c]
        txt = f"x{r.ratio_of_means:.1f}\n{int(r.mice_a_gt_b)}/{int(r.n_mice)}"
        if c in sw.index:
            txt += f"\nsw {sw.loc[c, 'p_switch_with']:.2f}"
        ax.text(i, max(r.mean_a, r.mean_b) * 100 + 0.3, txt, ha="center", fontsize=6)
    ax.set_xticks(x, names, rotation=30, ha="right", fontsize=7)
    ax.set_ylabel(f"% of trials with an early\nfirst other-spout lick of the class")
    ax.legend(frameon=False, fontsize=7, loc="upper left")
    nsw = sw["p_switch_no_event"].mean() if len(sw) else np.nan
    ax.set_title(f"early class incidence: ratio, mice fail > succ,\nP(switch next) after failure (none: {nsw:.2f})",
                 fontsize=9)
    ax.set_ylim(0, None)
    return ax


def plot_chosen_before(tables: dict, ax=None):
    """Section 3: chosen-spout licks before the first other-spout lick vs first-bout licks without one."""
    ax = _ax(ax)
    d = tables["sequence/distributions"]
    for (g, c, meas), ls in ((("failure", "early", "n_chosen_before_event"), "-"),
                             (("failure", "late", "n_chosen_before_event"), ":"),
                             (("failure", "none", "first_bout_chosen_licks"), "--"),
                             (("success", "early", "n_chosen_before_event"), "-"),
                             (("success", "none", "first_bout_chosen_licks"), "--")):
        x = d[(d.group == g) & (d.cls == c) & (d.measure == meas)]
        ax.plot(x.value, x.frac, ls, marker="o", ms=3, color=BEHAVIOR_COLOR[g],
                label=f"{g}, {c}: {'before the other lick' if c != 'none' else 'first bout, no other lick'}")
    ax.set_xlabel("chosen-spout licks after the choice lick (15 = 15 or more)")
    ax.set_ylabel("share of trials")
    ax.legend(frameon=False, fontsize=6)
    ax.set_title("chosen-spout licks before the first other-spout lick", fontsize=9)
    return ax


def plot_gap(tables: dict, ax=None, settings: Optional[BehaviorSettings] = None):
    """Section 3: interval from the previous lick to the first other-spout lick vs chosen-train intervals."""
    ax = _ax(ax)
    settings = settings or tables["_settings"]
    gp = tables["sequence/gaps"]
    gp = gp[gp.hi <= 1.0]
    for (g, c, what), ls in ((("failure", "early", "previous lick -> first other"), "-"),
                             (("success", "early", "previous lick -> first other"), "-"),
                             (("failure", "all", "chosen -> chosen interval"), ":"),
                             (("success", "all", "chosen -> chosen interval"), ":")):
        x = gp[(gp.group == g) & (gp.cls == c) & (gp.what == what)]
        ax.step(x.lo, x.frac / (x.hi - x.lo), where="post", ls=ls, color=BEHAVIOR_COLOR[g], lw=1.6,
                label=f"{g}: {what}" + (" (early)" if c == "early" else ""))
    ax.axvline(settings.lick_cycle_s, color="k", lw=0.6)
    ax.set_xlabel("interval to the previous lick (s)")
    ax.set_ylabel("density (per s)")
    ax.legend(frameon=False, fontsize=6)
    ax.set_title("does the other-spout lick continue the lick rhythm?", fontsize=9)
    return ax


def plot_sequences(tables: dict, ax=None):
    """Section 3: the 10 most frequent spout sequences of the first licks after the choice lick (as text)."""
    ax = _ax(ax)
    ax.axis("off")
    sq = tables["sequence/sequences"]
    lines = []
    for g in GROUPS:
        x = sq[sq.group == g]
        lines.append(f"after {g} (n = {int(x.n_trials.iloc[0])})")
        for _, r in x.iterrows():
            lines.append(f"  {r.seq}   {r.frac_pooled * 100:5.1f} %")
        lines.append("")
    ax.text(0, 1, "C chosen, O other, - no lick before next cue\n\n" + "\n".join(lines), va="top", family="monospace",
            fontsize=7, transform=ax.transAxes)
    ax.set_title("most frequent first 6 licks after the choice lick", fontsize=9)
    return ax


def plot_mouse_incidence(tables: dict, ax=None):
    """Section 4: early and late incidence per mouse, failure vs success, mice sorted by early failure incidence."""
    ax = _ax(ax)
    pm = tables["mice/per_mouse"]
    w = pm.pivot(index="subject", columns="group", values=["frac_early", "frac_late"])
    order = w[("frac_early", "failure")].sort_values().index
    x = np.arange(len(order))
    for j, (g, k, hatch) in enumerate((("failure", "frac_early", ""), ("failure", "frac_late", "//"),
                                       ("success", "frac_early", ""), ("success", "frac_late", "//"))):
        ax.bar(x + (j - 1.5) * 0.2, w.loc[order, (k, g)], 0.2, color=BEHAVIOR_COLOR[g], hatch=hatch, edgecolor="w", lw=0,
               label=f"{g}, {k.split('_')[1]}")
    ax.set_xticks(x, [str(o) for o in order], rotation=60, fontsize=7)
    ax.set_ylabel("fraction of trials")
    ax.legend(frameon=False, fontsize=6)
    ax.set_title("per mouse: early (solid) and late (hatched) first other-spout lick", fontsize=9)
    return ax


def plot_session_trend(tables: dict, ax=None, measure: str = "frac_early"):
    """Section 4: incidence over each mouse's sessions (thin: mice; thick: mean by ordinal bin)."""
    ax = _ax(ax)
    ses = tables["mice/sessions"]
    for g in GROUPS:
        x = ses[ses.group == g]
        for _, y in x.groupby("subject"):
            ax.plot(y.session_ordinal, y[measure], color=BEHAVIOR_COLOR[g], lw=0.5, alpha=0.4)
        mm = x.groupby("session_ordinal")[measure].mean()
        cnt = x.groupby("session_ordinal").size()
        mm = mm[cnt >= 5]
        ax.plot(mm.index, mm.to_numpy(), color=BEHAVIOR_COLOR[g], lw=2.2, label=f"after {g} (ordinals with >= 5 mice)")
    t = tables["mice/session_trend_test"].set_index(["group", "measure"])
    tf = t.loc[("failure", measure)]
    ax.set_xlabel("session of the mouse (in date order)")
    ax.set_ylabel(measure.replace("frac_", "fraction, "))
    ax.legend(frameon=False, fontsize=6)
    ax.set_title(f"over sessions; failure Spearman rho mean {tf.mean_rho:.2f}, "
                 f"{int(tf.mice_pos)}/{int(tf.n_mice)} mice > 0, p = {tf.p_wilcoxon:.2g}", fontsize=8)
    return ax


def plot_within_session(tables: dict, ax=None, measure: str = "frac_early"):
    """Section 4: incidence by fifth of the session (thin: mice)."""
    ax = _ax(ax)
    w = tables["mice/within_session"]
    for g in GROUPS:
        x = w[w.group == g]
        for _, y in x.groupby("subject"):
            ax.plot(y.frac_bin, y[measure], color=BEHAVIOR_COLOR[g], lw=0.5, alpha=0.4)
        mm = x.groupby("frac_bin")[measure].mean()
        ax.plot(mm.index, mm.to_numpy(), "o-", color=BEHAVIOR_COLOR[g], lw=2.2, label=f"after {g}")
    ax.set_xticks(range(5), ["0-.2", ".2-.4", ".4-.6", ".6-.8", ".8-1"])
    ax.set_xlabel("position in the session (fraction of trials)")
    ax.set_ylabel(measure.replace("frac_", "fraction, "))
    ax.legend(frameon=False, fontsize=7)
    ax.set_title("within the session", fontsize=9)
    return ax


def plot_variant(tables: dict, ax=None):
    """Section 4: incidence in immediate vs reward-delay sessions of the mice that had both (paired per mouse)."""
    ax = _ax(ax)
    vm = tables["mice/variant_mice"]
    for g in GROUPS:
        w = vm[vm.group == g].pivot(index="subject", columns="delay", values="frac_early")
        off = 0 if g == "failure" else 0.1
        for _, r in w.iterrows():
            ax.plot([0 + off, 1 + off], [r.immediate, r.delay], "o-", color=BEHAVIOR_COLOR[g], lw=0.8, ms=4)
        ax.plot([], [], "o-", color=BEHAVIOR_COLOR[g], label=f"after {g}")
    v = tables["mice/variant"].set_index(["reward_delay_type", "group"])
    ax.set_xticks([0.05, 1.05], ["immediate water", "reward-delay\nsessions"])
    ax.set_xlim(-0.4, 1.5)
    ax.set_ylabel("fraction with an early other-spout lick")
    ax.legend(frameon=False, fontsize=7)
    ax.set_title(f"task variant ({vm.subject.nunique()} mice with delay sessions;\n"
                 f"1-8 s delay: failure {v.loc[('delay_1_8s', 'failure'), 'frac_early']:.2f} vs "
                 f"success {v.loc[('delay_1_8s', 'success'), 'frac_early']:.2f})", fontsize=8)
    return ax


def plot_side(tables: dict, ax=None):
    """Section 4: early incidence after failure on the session's preferred vs non-preferred side (per mouse)."""
    ax = _ax(ax)
    sd = tables["mice/side"]
    for g in GROUPS:
        x = sd[(sd.split == "preferred_side") & (sd.group == g)].pivot(index="subject", columns="level",
                                                                      values="frac_early")
        x = x[["preferred", "non-preferred"]].dropna()
        off = 0 if g == "failure" else 0.1
        for _, r in x.iterrows():
            ax.plot([off, 1 + off], [r["preferred"], r["non-preferred"]], color=BEHAVIOR_COLOR[g], lw=0.7, alpha=0.6)
        ax.plot([off, 1 + off], [x["preferred"].mean(), x["non-preferred"].mean()], "o-", color=BEHAVIOR_COLOR[g], lw=2.2,
                label=f"after {g}")
    t = tables["mice/side_test"].set_index(["group", "split", "measure"]).loc[("failure", "preferred_side", "frac_early")]
    ax.set_xticks([0.05, 1.05], ["chose session's\npreferred side", "chose the\nother side"])
    ax.set_ylabel("fraction with an early other-spout lick")
    ax.legend(frameon=False, fontsize=7)
    ax.set_title(f"side bias: failure, preferred - other {t.mean_diff:+.3f},\n"
                 f"p = {t.p_wilcoxon:.2g} ({int(t.n_mice)} mice)", fontsize=8)
    return ax


def plot_state(tables: dict, var: str, ax=None, measure: str = "frac_early"):
    """Section 5: incidence by a task state, binned within mouse (thin: mice, thick: mean), failure vs success."""
    ax = _ax(ax)
    b = tables["states/binned"]
    b = b[b["var"] == var]
    for g in GROUPS:
        x = b[b.group == g]
        for _, y in x.groupby("subject"):
            ax.plot(y.x_mean, y[measure], color=BEHAVIOR_COLOR[g], lw=0.4, alpha=0.35)
        mm = x.groupby("bin").agg(xm=("x_mean", "mean"), ym=(measure, "mean"))
        ax.plot(mm.xm, mm.ym, "o-", color=BEHAVIOR_COLOR[g], lw=2, ms=3)
    ax.set_xlabel(var + (" (4+ = 4 or more)" if var == "unrewarded_run" else ""), fontsize=8)
    ax.set_ylabel(measure.replace("frac_", "P "), fontsize=8)
    ax.tick_params(labelsize=7)
    return ax


def plot_coefs(tables: dict, ax=None, outcome: str = "early"):
    """Section 5: per-mouse logistic coefficients (standardised predictors), failure and success."""
    ax = _ax(ax)
    c = tables["states/coefs"]
    c = c[(c.outcome == outcome) & (c.term != "const") & (c.term != "FIT_FAILED")]
    terms = list(MODEL_VARS)
    s = tables["states/coef_summary"].set_index(["outcome", "group", "term"])
    rng = np.random.default_rng(1)
    for j, g in enumerate(GROUPS):
        off = -0.18 if g == "failure" else 0.18
        for i, t in enumerate(terms):
            v = c[(c.group == g) & (c.term == t)].coef
            ax.scatter(np.full(len(v), i + off) + rng.uniform(-0.05, 0.05, len(v)), v, s=5, color=BEHAVIOR_COLOR[g], alpha=0.6)
            ax.plot([i + off - 0.12, i + off + 0.12], [v.mean()] * 2, color=BEHAVIOR_COLOR[g], lw=2.5)
            if g == "failure" and (outcome, g, t) in s.index:
                r = s.loc[(outcome, g, t)]
                ax.text(i, 1.6, f"{int(r.mice_pos)}/{int(r.n_mice)}\n{sst.stars(r.p_wilcoxon)}", ha="center", fontsize=6)
    ax.axhline(0, color="k", lw=0.7)
    ax.set_ylim(-2, 2)
    ax.set_xticks(range(len(terms)), terms, rotation=40, ha="right", fontsize=7)
    ax.set_ylabel("logistic coefficient\n(per SD, within mouse)")
    ax.set_title(f"per-mouse logistic model of an {outcome} other-spout lick (grey failure, orange success;\n"
                 "numbers: failure mice > 0, Wilcoxon)", fontsize=8)
    return ax


def plot_switch(tables: dict, ax=None):
    """Section 6: P(switch next) with vs without an other-spout lick, per mouse, failure and success, by class."""
    ax = _ax(ax)
    bc = tables["next_choice/by_class"]
    tst = tables["next_choice/tests"].set_index(["group", "cls"])
    xs = 0
    ticks, labels = [], []
    for g in GROUPS:
        for cls in ("early", "late"):
            x = bc[(bc.group == g) & (bc.cls == cls) & (bc.n >= 10)].pivot(index="subject", columns="level",
                                                                            values="p_switch")[["none", "with"]].dropna()
            for _, r in x.iterrows():
                ax.plot([xs, xs + 0.6], [r["none"], r["with"]], color=BEHAVIOR_COLOR[g], lw=0.6, alpha=0.6)
            ax.plot([xs, xs + 0.6], [x["none"].mean(), x["with"].mean()], "o-", color=BEHAVIOR_COLOR[g], lw=2.5)
            t = tst.loc[(g, cls)]
            ax.text(xs + 0.3, 0.95, f"{int(t.mice_pos)}/{int(t.n_mice)}", ha="center", fontsize=7)
            ticks += [xs, xs + 0.6]
            labels += ["none", cls]
            xs += 1.4
    ax.set_xticks(ticks, labels, fontsize=7)
    ax.set_ylim(0, 1)
    ax.set_ylabel("P(switch on next answered trial)")
    ax.set_title("with vs without an other-spout lick\n(left pair groups: after failure; right: after success)", fontsize=8)
    return ax


def plot_switch_latency(tables: dict, ax=None):
    """Section 6: P(switch next) by latency bin of the first other-spout lick (mice thin), 'none' at the left."""
    ax = _ax(ax)
    lat = tables["next_choice/by_latency"]
    lat = lat[lat.n >= tables["_settings"].min_trials_cell]
    order = ["none"] + [f"{a:g}-{b:g}" if np.isfinite(b) else f">={a:g}" for a, b in
                        zip(tables["_settings"].latency_class_edges_s[:-1], tables["_settings"].latency_class_edges_s[1:])]
    pos = {o: i for i, o in enumerate(order)}
    for g in GROUPS:
        x = lat[lat.group == g]
        for _, y in x.groupby("subject"):
            y = y.assign(p=y.lat_bin.map(pos)).sort_values("p")
            ax.plot(y.p, y.p_switch, color=BEHAVIOR_COLOR[g], lw=0.4, alpha=0.4)
        mm = x.groupby("lat_bin").p_switch.mean()
        mm = mm.reindex([o for o in order if o in mm.index])
        ax.plot([pos[o] for o in mm.index], mm.to_numpy(), "o-", color=BEHAVIOR_COLOR[g], lw=2.2, label=f"after {g}")
    ax.axvline(0.5, color="k", lw=0.5)
    ax.set_xticks(range(len(order)), order, rotation=40, fontsize=7)
    ax.set_xlabel("latency of first other-spout lick (s)")
    ax.set_ylabel("P(switch on next answered trial)")
    ax.legend(frameon=False, fontsize=7)
    ax.set_title("next choice by latency of the first other-spout lick\n(mouse-bins with >= 10 trials)", fontsize=8)
    return ax


def raster_mice(tables: dict, settings: BehaviorSettings) -> list:
    """Example mice spanning low to high early-regret incidence after failure (quantiles of the per-mouse values)."""
    pm = tables["mice/per_mouse"]
    pm = pm[pm.group == "failure"].sort_values("frac_early").reset_index(drop=True)
    idx = np.unique(np.round(np.linspace(0, len(pm) - 1, settings.n_raster_mice)).astype(int))
    return list(pm.loc[idx, "subject"])


def plot_behavior_raster(events: pd.DataFrame, licks: pd.DataFrame, subject: str, settings: BehaviorSettings, ax=None,
                group: str = "failure"):
    """Kept licks by spout around a random sample of a mouse's failures (or successes), sorted by the first
    other-spout latency (default definition); trials without one at the bottom, sorted by the next cue."""
    ax = _ax(ax, (4, 6))
    df = behavior_trial_frame(events, licks, settings)
    df = df[(df.subject == subject) & (df.group == group)]
    rng = np.random.default_rng(settings.seed)
    pick = df.iloc[rng.choice(len(df), min(settings.raster_trials, len(df)), replace=False)]
    pick = pick.assign(k1=np.where(pick.has_event, pick.event_lat, np.inf)).sort_values(["k1", "censor_s"])
    st = _stream(licks, settings.definition.rule)
    st = st.merge(pick[["ses_idx", "trial"]].assign(row=np.arange(len(pick))), on=["ses_idx", "trial"])
    lo, hi = settings.raster_window_s
    st = st[(st.t_from_choice >= lo) & (st.t_from_choice <= hi)]
    for sp, c in (("C", BEHAVIOR_COLOR["chosen"]), ("O", BEHAVIOR_COLOR["other"])):
        x = st[st.spout_rel == sp]
        ax.scatter(x.t_from_choice, x.row, s=4 if sp == "C" else 7, marker="|" if sp == "C" else "o", color=c, lw=0.8)
    ax.scatter(pick.censor_s.clip(upper=hi), np.arange(len(pick)), marker="|", s=25, color=BEHAVIOR_COLOR["cue"])
    ax.axvline(settings.early_boundary_s, color="k", ls=":", lw=0.8)
    ax.axvspan(0, settings.knowable_s, color="#d0d0d0", alpha=0.5, lw=0)
    ax.set_xlim(lo, hi)
    ax.set_ylim(len(pick), -1)
    ax.set_xlabel("time from choice lick (s)")
    ax.set_ylabel(f"{group} trials (random {len(pick)} of {len(df)})")
    ax.set_title(f"mouse {subject}: {df.early.mean():.0%} early, {df.has_event.mean():.0%} any", fontsize=9)
    return ax


def plot_definitions(tables: dict, axs=None):
    """Section 7: candidate definitions side by side: incidence per mouse after failure / success, ratio, P(switch)."""
    import matplotlib.pyplot as plt
    if axs is None:
        _, axs = plt.subplots(1, 3, figsize=(15, 4.2))
    d = tables["definitions/definitions"]
    mm = tables["definitions/mouse"]
    names = list(d.definition)
    rng = np.random.default_rng(0)
    ax = _ax(axs[0])
    for i, n in enumerate(names):
        for j, g in enumerate(("success", "failure")):
            v = mm[(mm.definition == n) & (mm.group == g)].frac
            x = i + (j - 0.5) * 0.36
            ax.bar(x, v.mean(), 0.34, color=BEHAVIOR_COLOR[g], alpha=0.85, label=f"after {g}" if i == 0 else None)
            ax.scatter(x + rng.uniform(-0.08, 0.08, len(v)), v, s=5, color="k", zorder=3)
    ax.set_xticks(range(len(names)), names, rotation=35, ha="right", fontsize=8)
    ax.set_ylabel("fraction of trials with the event\n(mouse means; dots: mice)")
    ax.legend(frameon=False, fontsize=8)
    ax.set_title("incidence", fontsize=9)
    ax = _ax(axs[1])
    for i, n in enumerate(names):
        w = mm[mm.definition == n].pivot(index="subject", columns="group", values="frac")
        r = (w.failure / w.success).replace(np.inf, np.nan)
        ax.scatter(i + rng.uniform(-0.1, 0.1, len(r)), r, s=8, color="#777777")
        ax.plot([i - 0.25, i + 0.25], [r.median()] * 2, "k-", lw=2)
        row = d.set_index("definition").loc[n]
        ax.text(i, 0.3, f"{int(row.incidence_mice_a_gt_b)}/{int(row.incidence_n_mice)}",
                ha="center", fontsize=7)
    ax.axhline(1, color="k", lw=0.8)
    ax.set_yscale("log", base=2)
    ax.set_ylim(0.25, 64)
    ax.set_xticks(range(len(names)), names, rotation=35, ha="right", fontsize=8)
    ax.set_ylabel("incidence ratio failure / success\n(per mouse; bar: median)")
    ax.set_title("specificity to failure (numbers: mice failure > success)", fontsize=9)
    ax = _ax(axs[2])
    for i, n in enumerate(names):
        x = mm[(mm.definition == n) & (mm.group == "failure")].dropna(subset=["p_switch_with", "p_switch_without"])
        for _, r in x.iterrows():
            ax.plot([i - 0.15, i + 0.15], [r.p_switch_without, r.p_switch_with], color="#bbbbbb", lw=0.7)
        ax.plot([i - 0.15, i + 0.15], [x.p_switch_without.mean(), x.p_switch_with.mean()], "k-", lw=2)
        ax.scatter([i - 0.15], [x.p_switch_without.mean()], color="white", edgecolor="k", zorder=3, s=20)
        ax.scatter([i + 0.15], [x.p_switch_with.mean()], color=BEHAVIOR_COLOR["other"], edgecolor="k", zorder=3, s=20)
        row = d.set_index("definition").loc[n]
        ax.text(i, 0.02, f"{int(row.failure_switch_mice_pos)}/{int(row.failure_switch_n_mice)}", ha="center", fontsize=7)
    ax.set_xticks(range(len(names)), names, rotation=35, ha="right", fontsize=8)
    ax.set_ylim(0, 1)
    ax.set_ylabel("P(switch on next answered trial)\nafter failure: without (open) -> with (green)")
    ax.set_title("next choice after failure (numbers: mice with > without)", fontsize=9)
    return axs


# --------------------------------------------------------------------------------------
# run / main
# --------------------------------------------------------------------------------------
BEHAVIOR_SECTIONS = {"incidence": section_incidence, "timing": section_timing, "sequence": section_sequence,
            "mice": section_mice, "states": section_states, "next_choice": section_next_choice,
            "definitions": section_definitions}
BEHAVIOR_ORDER = ("incidence", "timing", "sequence", "mice", "states", "next_choice", "definitions")


def behavior_run(settings: BehaviorSettings = BehaviorSettings(), sections: Optional[Sequence[str]] = None,
        tables: Optional[dict] = None) -> dict:
    """Load the event and lick tables (key-checked) and run the sections in order. When ``boundary_from_data`` the
    early boundary of the settings is replaced by section ``timing``'s data-derived boundary before the sections
    after it; the settings used are returned under ``_settings``."""
    tabs = tables or rev.load_tables(which=("trials", "licks"))
    events, licks = tabs["trials"], tabs["licks"]
    secs = [s for s in BEHAVIOR_ORDER if s in (sections or BEHAVIOR_SECTIONS) and s in BEHAVIOR_SECTIONS]
    if settings.boundary_from_data and "timing" not in secs and any(BEHAVIOR_ORDER.index(s) > 1 for s in secs):
        secs = ["timing"] + secs
    res = {}
    for name in secs:
        if name == "incidence" and settings.boundary_from_data and "timing" in secs:
            continue   # run after the boundary is known
        out = BEHAVIOR_SECTIONS[name](events, licks, settings)
        res.update({f"{name}/{k}": v for k, v in out.items()})
        if name == "timing" and settings.boundary_from_data:
            b = float(out["boundary"]["boundary_s"].iloc[0])
            if np.isfinite(b):
                settings = dataclasses.replace(settings, early_boundary_s=b)
            if "incidence" in secs:
                res.update({f"incidence/{k}": v for k, v in section_incidence(events, licks, settings).items()})
    res["_settings"] = settings
    res["_events"], res["_licks"] = events, licks
    return res


# --------------------------------------------------------------------------------------
# Usage. From code/dane, with the job's environment (DANE_SCRATCH=/root/capsule/scratch/dane/regret_licks, one BLAS
# thread):
#
#     python -m analysis._regret_wip_behavior                       # every section -> <DANE_SCRATCH>/behavior/
#     python -m analysis._regret_wip_behavior --sections timing definitions
#
#     from analysis import _regret_wip_behavior as rb
#     res = rb.run()                                   # dict of tidy tables (no plotting); res["_settings"]
#     rb.main()                                        # tables, PNGs, settings.json
#
# Importing this module defines functions only.
# --------------------------------------------------------------------------------------


# ======================================================================================
# QUESTION 2: WHICH WINDOW PREDICTS A SWITCH (Phase 1 workstream B)
# ======================================================================================
PREDICT_COLOR = {"other": "#009E73", "chosen": "#333333", "failure": "#7f7f7f", "success": "#E69F00",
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
                 log_path: Optional[str] = None, families: Optional[Sequence[str]] = None) -> dict:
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
    if families is not None:            # only these window families (robustness: class and last_lick)
        specs = specs[specs["family"].isin(families)].reset_index(drop=True)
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


def predict_summarise(per_mouse: pd.DataFrame, keys: List[str], cols=("d_bits", "d_auc", "coef", "d_bits_event")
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
def _predict_design(events, licks, settings, design):
    return design if design is not None else build_design(events, licks, settings)


def predict_raw(events: pd.DataFrame, licks: pd.DataFrame, settings: PredictSettings = PredictSettings(),
                design: Optional[dict] = None) -> Dict[str, pd.DataFrame]:
    """Counts at every filter and P(switch next) with vs without a lick in each window, per mouse (no model).

    Rows here are the target rows (``f_target``, the next answered trial exists); a trial counts in a window only
    where the whole window lies before the next cue."""
    D = _predict_design(events, licks, settings, design)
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


def predict_baselines(events: pd.DataFrame, licks: pd.DataFrame, settings: PredictSettings = PredictSettings(),
                      design: Optional[dict] = None) -> Dict[str, pd.DataFrame]:
    """Held-out B1 and B2 over B0 (B2 rows; B1 also on all B1 rows), calibration of B2 by regret lick, and observed vs
    B2-predicted switch rates with vs without a lick (early / late / any)."""
    D = _predict_design(events, licks, settings, design)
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
    summ = predict_summarise(scores[scores["model"] != "B0"], ["rowset", "rows", "model"], cols=("d_bits", "auc"))
    # per mouse: raw difference (lick - no lick) observed, and after B2 (observed - predicted)
    w = rem.pivot_table(index=["rowset", "subject", "window"], columns="lick",
                        values=["observed", "predicted_B2", "n"]).reset_index()
    w.columns = ["_".join(str(c) for c in col if c != "") for col in w.columns]
    w["d_observed"] = w["observed_True"] - w["observed_False"]
    w["d_predicted_B2"] = w["predicted_B2_True"] - w["predicted_B2_False"]
    w["d_residual_B2"] = w["d_observed"] - w["d_predicted_B2"]
    rem_sum = predict_summarise(w.assign(coef=np.nan), ["rowset", "window"], cols=("d_observed", "d_predicted_B2",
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


def predict_windows(events: pd.DataFrame, licks: pd.DataFrame, settings: PredictSettings = PredictSettings(),
                    design: Optional[dict] = None) -> Dict[str, pd.DataFrame]:
    """Added prediction of one window term over B2 (each on the rows where the window is available)."""
    D = _predict_design(events, licks, settings, design)
    cols = [c for c in D["ind"].columns if not c.split("|")[1].startswith("slide")]
    pm = _term_scores(D, settings, cols)
    return dict(window_scores=pm, window_summary=predict_summarise(pm, ["rowset", "spout", "family", "window"]))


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


def predict_full(events: pd.DataFrame, licks: pd.DataFrame, settings: PredictSettings = PredictSettings(),
                 design: Optional[dict] = None) -> Dict[str, pd.DataFrame]:
    """All other-spout choice-aligned windows together (a partition of every interval: the ladder up to
    ``full_last_edge_s``, then that edge to the cue) over B2, and leave-one-window-out (the full model minus the model
    without one window: what that window carries that the others do not). Failure and success rows."""
    D = _predict_design(events, licks, settings, design)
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
    return dict(full_scores=pm, full_summary=predict_summarise(pm, ["rowset", "spout", "test", "window"]))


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


def predict_conditional(events: pd.DataFrame, licks: pd.DataFrame, settings: PredictSettings = PredictSettings(),
                        design: Optional[dict] = None) -> Dict[str, pd.DataFrame]:
    """Does the early (< ``early_late_s``) other-spout lick add anything once "any late other-spout lick" and "the last
    lick before the cue was on the other spout" are in the model (over B2), and the reverse; failure and success rows.
    The coefficient of a two-column term is that of its last column."""
    D = _predict_design(events, licks, settings, design)
    pm = _conditional_scores(D, settings)
    return dict(conditional_scores=pm, conditional_summary=predict_summarise(pm, ["rowset", "test"]))


def strength_tables(window_scores: pd.DataFrame, variant_scores: Optional[pd.DataFrame] = None
                    ) -> Dict[str, pd.DataFrame]:
    """Failures and successes side by side per window (other-spout lick), with the added bits per trial and the
    per-lick strength (log-odds coefficient of the indicator; held-out bits per trial with the lick); and paired
    Wilcoxon tests across mice of the per-lick strength: early-after-failure vs late-after-failure and vs
    early-after-success (late vs late too), for the default definition and each variant."""
    ws = window_scores[(window_scores["spout"] == "other")
                       & window_scores["family"].isin(["choice", "cue", "class", "last_lick", "period"])]
    side = predict_summarise(ws, ["family", "window", "rowset"], cols=("d_bits", "coef", "d_bits_event"))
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


def predict_sliding(events: pd.DataFrame, licks: pd.DataFrame, settings: PredictSettings = PredictSettings(),
                    design: Optional[dict] = None) -> Dict[str, pd.DataFrame]:
    """Sliding 0.5 s windows from the choice lick and counted back from the next cue, each over B2 on the rows where
    the window is available; with the fraction of model rows that keep it."""
    D = _predict_design(events, licks, settings, design)
    cols = [c for c in D["ind"].columns if c.split("|")[1].startswith("slide")]
    pm = _term_scores(D, settings, cols)
    pm = pm[~((pm["rowset"] == "success") & (pm["spout"] == "chosen"))]
    pm["frac_available"] = pm["n_rows"] / pm["n_model_rows"]
    pm["frac_event"] = pm["n_event"] / pm["n_rows"]
    summ = predict_summarise(pm, ["rowset", "spout", "family", "window"])
    extra = pm.groupby(["rowset", "spout", "family", "window"], sort=False)[["frac_available", "frac_event"]] \
        .mean().reset_index()
    summ = summ.merge(extra, on=["rowset", "spout", "family", "window"])
    summ["start_s"] = summ["window"].str.split("-").str[0].astype(float)
    return dict(sliding_scores=pm, sliding_summary=summ)


def predict_variants(events: pd.DataFrame, licks: pd.DataFrame, settings: PredictSettings = PredictSettings(),
                     design: Optional[dict] = None, log_path: Optional[str] = None) -> Dict[str, pd.DataFrame]:
    """Early / late / any (other and chosen spout) under each variant definition, with the very next trial answered,
    and over B1 instead of B2."""
    D = _predict_design(events, licks, settings, design)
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
    return dict(variant_scores=pm, variant_summary=predict_summarise(pm, ["variant", "rowset", "spout", "window"]),
                variant_conditional=cm, variant_conditional_summary=predict_summarise(cm, ["variant", "rowset", "test"]))


# --------------------------------------------------------------------------------------
# plots
# --------------------------------------------------------------------------------------
def _ax_predict(ax):
    import matplotlib.pyplot as plt
    if ax is None:
        _, ax = plt.subplots(figsize=(6, 4))
    return ax


def _xpos(windows):
    return {w: i for i, w in enumerate(dict.fromkeys(windows))}


def plot_raw(tables, family="choice", rowset="failure", ax=None):
    """P(switch next) with vs without an other-spout lick per window, per mouse (thin) and mean over mice."""
    ax = _ax_predict(ax)
    raw = tables["raw_windows"]
    d = raw[(raw["family"] == family) & (raw["rowset"] == rowset) & (raw["spout"] == "other")]
    pos = _xpos(d["window"])
    for lab, col, c in (("lick", "p_switch_event", PREDICT_COLOR["other"]), ("no lick", "p_switch_noevent", PREDICT_COLOR["none"])):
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
    ax = _ax_predict(ax)
    pm = tables[table]
    d = pm[pm["family"].isin(families) & (pm["rowset"] == rowset)]
    pos = _xpos(d["family"] + ":" + d["window"])
    rng = np.random.default_rng(0)
    for k, spout in enumerate(("other", "chosen")):
        g = d[d["spout"] == spout]
        x = np.array([pos[f + ":" + w] for f, w in zip(g["family"], g["window"])]) + (k - 0.5) * 0.3
        ax.scatter(x + rng.uniform(-0.05, 0.05, len(x)), g["d_bits"] * 1000, s=6, color=PREDICT_COLOR[spout], alpha=0.4,
                   lw=0)
        m = g.groupby(g["family"] + ":" + g["window"], sort=False)["d_bits"].agg(["mean", "sem"]).reindex(pos) * 1000
        ax.errorbar(np.arange(len(pos)) + (k - 0.5) * 0.3, m["mean"], m["sem"], color=PREDICT_COLOR[spout], marker="o",
                    ms=4, lw=0, elinewidth=1.5, label=f"{spout}-spout lick")
    ax.axhline(0, color="k", lw=0.6)
    ax.set_xticks(range(len(pos)), [p.split(":", 1)[1] for p in pos], rotation=45, ha="right", fontsize=7)
    ax.set_ylabel("added held-out log-lik. (mbit / trial)")
    ax.set_title(f"{rowset} rows: {'/'.join(families)} ({d['subject'].nunique()} mice)", fontsize=9)
    ax.legend(fontsize=7, frameon=False)
    return ax


def plot_sliding(tables, family="slide_choice", ax=None):
    """Added held-out bits of a 0.5 s window over B2, sliding; lower inset: fraction of trials keeping the window."""
    ax = _ax_predict(ax)
    s = tables["sliding_summary"]
    d = s[s["family"] == family]
    for (rowset, spout), g in d.groupby(["rowset", "spout"]):
        g = g.sort_values("start_s")
        x = g["start_s"] + 0.25
        c = PREDICT_COLOR[spout] if rowset == "failure" else PREDICT_COLOR["success"]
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
    ax2.plot(g["start_s"] + 0.25, g["frac_event"] * 5, color=PREDICT_COLOR["other"], lw=1, ls=":")
    ax2.set_ylim(0, 1.05)
    ax2.set_ylabel("dotted: frac. trials with window (grey);\n5 x frac. with other lick (green)", fontsize=7)
    ax.legend(fontsize=6, frameon=False, loc="upper right")
    return ax


def plot_side_by_side(tables, family="choice", measure="coef", ax=None, ylabel=None):
    """Other-spout lick terms per window, failure vs success rows side by side: one measure per mouse (dots) and the
    mean +- SEM over mice."""
    ax = _ax_predict(ax)
    pm = tables["window_scores"]
    d = pm[(pm["family"] == family) & (pm["spout"] == "other")]
    pos = _xpos(d["window"])
    rng = np.random.default_rng(1)
    scale = 1000 if measure.startswith("d_bits") else 1
    for k, rowset in enumerate(ROWSETS):
        g = d[d["rowset"] == rowset]
        x = np.array([pos[w] for w in g["window"]]) + (k - 0.5) * 0.3
        ax.scatter(x + rng.uniform(-0.05, 0.05, len(x)), g[measure] * scale, s=7, color=PREDICT_COLOR[rowset], alpha=0.45,
                   lw=0)
        m = g.groupby("window", sort=False)[measure].agg(["mean", "sem", "count"]).reindex(pos)
        cnt = m["count"][m["count"] > 0]
        ax.errorbar(np.arange(len(pos)) + (k - 0.5) * 0.3, m["mean"] * scale, m["sem"] * scale, color=PREDICT_COLOR[rowset],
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
    ax = _ax_predict(ax)
    pm = tables["full_scores"]
    d = pm[pm["rowset"] == rowset].copy()
    d["family"] = d["test"]
    return plot_added({"_t": d}, ("all windows", "leave group out", "leave one out"), rowset, ax=ax, table="_t")


def plot_baselines(tables, ax=None):
    """Held-out bits per trial of B1 and B2 over B0, per mouse, failure and success rows (B2 rows)."""
    ax = _ax_predict(ax)
    s = tables["baseline_scores"]
    s = s[(s["rows"] == "B2 rows") & (s["model"] != "B0")]
    rng = np.random.default_rng(0)
    for i, (rowset, model) in enumerate([(a, b) for a in ROWSETS for b in ("B1", "B2")]):
        v = s[(s["rowset"] == rowset) & (s["model"] == model)]["d_bits"] * 1000
        ax.scatter(i + rng.uniform(-0.1, 0.1, len(v)), v, s=10, color=PREDICT_COLOR[model], alpha=0.6, lw=0)
        ax.errorbar(i + 0.25, v.mean(), v.sem(), color=PREDICT_COLOR[model], marker="o")
    ax.set_xticks(range(4), ["failure B1", "failure B2", "success B1", "success B2"], fontsize=8)
    ax.axhline(0, color="k", lw=0.6)
    ax.set_ylabel("held-out log-lik. over B0 (mbit / trial)")
    ax.set_title(f"baselines ({s['subject'].nunique()} mice)", fontsize=9)
    return ax


def plot_calibration(tables, rowset="failure", ax=None):
    """Observed switch rate against the B2 prediction (quantile bins), trials with vs without an other-spout lick."""
    ax = _ax_predict(ax)
    c = tables["calibration"]
    c = c[c["rowset"] == rowset]
    for lick, col, lab in ((True, PREDICT_COLOR["other"], "other-spout lick"), (False, PREDICT_COLOR["none"], "no other-spout lick")):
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


# ======================================================================================
# QUESTION 3: RAW DA AND NE AROUND REGRET LICKS (Phase 1 workstream C)
# ======================================================================================
CACHE_NAME = "traces_cache.pkl"

#: colours: signals from shared.style; groups (Okabe-Ito)
NEURAL_COLOR = {"success": "#E69F00", "none": "#7f7f7f", "R+": None, "R-": "#7f7f7f", "S": "#009E73",
         "ME": "#333333", "lick_chosen": "#333333", "lick_other": "#009E73"}
BIN_COLORS = ["#440154", "#31688e", "#35b779", "#b8a000"]
SIGNAL_NAME = {"latNAcc": "DA latNAcc", "PL": "NE PL", "medNAcc": "DA medNAcc"}


def _excl(defn: rev.RegretDefinition) -> rev.RegretDefinition:
    """The 'any other-spout lick' definition used to EXCLUDE comparison trials: any kept other-spout lick of the
    same identity rule (single contacts included, any period, any latency)."""
    return rev.RegretDefinition(name=f"exclusion_{defn.rule}", rule=defn.rule)


@dataclass(frozen=True)
class NeuralSettings:
    """Every analytic choice of workstream C.

    Attributes
    ----------
    trial_rule : TrialSetRule
        Failure / success sets (default: auto-water trials and the trial after one out; reward-delay sessions out).
    regret : RegretDefinition
        The event lick (default: first kept other-spout lick, default identity rule, any latency before the cue).
    variants : tuple of (str, RegretDefinition)
        Headline variants of the event definition (two or more other-spout licks; strict identity rule).
    sensitivity_rule : TrialSetRule
        Trial sets with auto water put back (headline numbers only).
    early_max_s : float
        Early = L < early_max_s; late = L >= early_max_s. 1.0 s: fixed by the behavioural workstream (the hazard of
        a first other-spout lick after failures is ~10x that after successes at 0.3-0.5 s and back to the success
        level at 1.0 s); the provisional 1.5 s is kept as a sensitivity value.
    sensitivity_early_max_s : tuple
        Other early/late boundaries run for the headline numbers only.
    signals, supp_signals : tuple of str
        Primary regions (DA latNAcc, NE PL) and the supplementary one (DA medNAcc).
    min_sessions : int
        Sessions a site (mouse, channel) needs (signal-only rule, every session with the channel counts).
    outcome_lags_s, lick_lags_s : tuple
        (start, stop) of the outcome-aligned (from the choice lick) and lick-aligned views, s.
    windows : dict
        Lick-aligned windows, s from the (pseudo-)event: before and after (report section 0).
    after_margin_s : float
        R+ needs the next go cue later than L + margin; R- needs no other-spout lick and no go cue before L + margin.
    rpe_col, rpe_bins : str, int
        Matching on the model's RPE: rank bins within session x outcome (``RPE_earned`` = -Q_chosen after a failure,
        so this is matching on the chosen value too). Poor-fit sessions (RPE NaN) drop out of the full match.
    time_bins : int
        Time in session: ``trial_frac`` cut in this many equal parts.
    match_prev : bool
        Match on the previous responded trial's outcome (``prev1_rewarded``; NaN its own level).
    same_tol_s : float
        Same-spout control: a chosen-spout lick within this of L.
    latency_edges_s : tuple
        Outcome-aligned latency bins (edges from the pooled failure regret-lick latencies: quartiles 0.32 and 0.52 s,
        rounded, plus the early/late boundary of 1.0 s).
    baseline_s : tuple
        Pre-outcome level (``shared.trial_table.BASELINE_PREOUTCOME``, s from the choice lick).
    dip_search_s, dip_width_s : tuple, float
        Omission dip: the most negative window of this width starting within the search range, chosen on the
        across-mouse mean trace.
    pre_lick_start_s, pre_lick_long_s : float
        Section 7: mean over [start, L) from the choice lick; the "long" subset has L > pre_lick_long_s.
    prelick_matchings : tuple
        Matchings for which section 7 is computed (the full match, as the brief defines it).
    lick_rule : str
        Identity rule of the lick-rate traces.
    min_coverage : float
        A window value needs this share of its intended samples present.
    n_heatmap_sites : int
        Sites per signal in the single-trial heat maps (those with the most regret trials).
    ci : float
        Interval across mice (t-based on the mouse values).
    """
    trial_rule: rev.TrialSetRule = field(default_factory=rev.TrialSetRule)
    regret: rev.RegretDefinition = field(default_factory=lambda: rev.RegretDefinition(name="any"))
    variants: tuple = (("min2", rev.RegretDefinition(name="min2", min_other_licks=2)),
                       ("strict", rev.RegretDefinition(name="strict", rule="strict")))
    sensitivity_rule: rev.TrialSetRule = field(
        default_factory=lambda: rev.TrialSetRule(auto_water="include", after_auto_water="include"))
    early_max_s: float = 1.0
    sensitivity_early_max_s: tuple = (1.5,)
    signals: tuple = ("latNAcc", "PL")
    supp_signals: tuple = ("medNAcc",)
    min_sessions: int = cfg.MIN_SESSIONS
    outcome_lags_s: tuple = (-2.0, 8.0)
    lick_lags_s: tuple = (-2.0, 3.0)
    windows: tuple = (("before", -0.5, 0.0), ("after", 0.0, 1.0))
    after_margin_s: float = 1.0
    rpe_col: str = "RPE_earned"
    rpe_bins: int = 3
    time_bins: int = 3
    match_prev: bool = True
    same_tol_s: float = 0.05
    latency_edges_s: tuple = (0.0, 0.3, 0.5, 1.0, np.inf)
    baseline_s: tuple = (-0.2, 0.0)
    dip_search_s: tuple = (0.0, 2.5)
    dip_width_s: float = 0.5
    pre_lick_start_s: float = 0.2
    pre_lick_long_s: float = 1.0
    prelick_matchings: tuple = ("full",)
    lick_rule: str = "default"
    min_coverage: float = cfg.MIN_WINDOW_COVERAGE
    n_heatmap_sites: int = 3
    ci: float = 0.95
    fs: float = 20.0


NEURAL_CLASSES = ("early", "late", "all")


# --------------------------------------------------------------------------------------
# inputs
# --------------------------------------------------------------------------------------
def select_sites(index: pd.DataFrame, s: NeuralSettings) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Sites (mouse, channel) with at least ``min_sessions`` sessions, counted on every session record with the
    channel (signal-only rule; the same count as ``shared.sites.select_sites_with_me(need_me=False)``).

    Returns
    -------
    sites : DataFrame  ``subject, channel, region, n_sessions, kept``
    counts : DataFrame  ``region, step, sessions, sites, mice``
    """
    rows = [(r.ses_idx, str(r.subject), c) for r in index.itertuples() for c in r.channels.split(";") if c]
    tab = pd.DataFrame(rows, columns=["ses_idx", "subject", "channel"])
    tab["region"] = [cfg.region_of(c) for c in tab["channel"]]
    sites = tab.groupby(["subject", "channel", "region"])["ses_idx"].nunique().rename("n_sessions").reset_index()
    sites["kept"] = sites["n_sessions"] >= s.min_sessions
    cnt = []
    for reg in s.signals + s.supp_signals:
        a = tab[tab.region == reg]
        k = a.merge(sites[sites.kept][["subject", "channel"]], on=["subject", "channel"])
        sa, sk = sites[sites.region == reg], sites[(sites.region == reg) & sites.kept]
        cnt += [dict(region=reg, step="records with the channel", sessions=a.ses_idx.nunique(), sites=len(sa),
                     mice=sa.subject.nunique()),
                dict(region=reg, step=f"sites with >= {s.min_sessions} sessions", sessions=k.ses_idx.nunique(),
                     sites=len(sk), mice=sk.subject.nunique())]
    return sites, pd.DataFrame(cnt)


def load_traces(index: pd.DataFrame, cache_dir: str = NEURAL_CACHE_DIR, rebuild: bool = False) -> Dict[str, dict]:
    """Every session's z-scored channels and bottom-camera ME (float32, 20 Hz grid ``t0 + i / fs``), read once from
    the record cache and kept in one pickle under ``cache_dir`` (no copy is changed; NaN stays NaN)."""
    path = os.path.join(cache_dir, CACHE_NAME)
    if os.path.exists(path) and not rebuild:
        with open(path, "rb") as fh:
            store = pickle.load(fh)
        if set(store) == set(index["ses_idx"]):
            return store
    store = {}
    for ses in index["ses_idx"]:
        r = rev.load_record(ses, check=False)
        if r["me"] is not None and len(r["me"]) != r["n"]:
            raise ValueError(f"{ses}: ME length {len(r['me'])} != n {r['n']}")
        store[ses] = dict(subject=str(r["subject"]), t0=float(r["t0"]), fs=float(r["fs"]), n=int(r["n"]),
                          z={c: np.asarray(v, np.float32) for c, v in r["z"].items()},
                          me=None if r["me"] is None else np.asarray(r["me"], np.float32))
    os.makedirs(cache_dir, exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "wb") as fh:
        pickle.dump(store, fh, protocol=4)
    os.replace(tmp, path)
    return store


def neural_load_inputs(s: NeuralSettings = NeuralSettings(), cache_dir: str = NEURAL_CACHE_DIR,
                       tables: Optional[dict] = None) -> dict:
    """Event and lick tables (``rev.load_tables``, or ``tables`` already loaded), the record index, the sites and the
    trace store."""
    tabs = tables if tables is not None else rev.load_tables(which=("trials", "licks"))
    index = rev.records_index()
    sites, site_counts = select_sites(index, s)
    traces = load_traces(index, cache_dir)
    licks = tabs["licks"]
    return dict(trials=tabs["trials"], licks=licks, index=index, sites=sites, site_counts=site_counts,
                traces=traces, lick_times=_lick_times(licks, s.lick_rule))


def _lick_times(licks: pd.DataFrame, rule: str) -> Dict[str, Tuple[np.ndarray, np.ndarray]]:
    """Per session: sorted kept (``rule``) non-choice lick times on the left and on the right spout."""
    m = licks[f"kept_{rule}"].to_numpy(bool) & ~licks["is_choice_lick"].to_numpy(bool)
    l = licks.loc[m, ["ses_idx", "time", "spout"]]
    out = {}
    for ses, g in l.groupby("ses_idx", sort=False):
        t, sp = g["time"].to_numpy(), g["spout"].to_numpy()
        out[ses] = (np.sort(t[sp == 0]), np.sort(t[sp == 1]))
    return out


def neural_trial_frame(inp: dict, s: NeuralSettings, defn: Optional[rev.RegretDefinition] = None,
                rule: Optional[rev.TrialSetRule] = None) -> pd.DataFrame:
    """Failure and success trials with the event lick of ``defn``, the exclusion latency (any other-spout lick, same
    identity rule) and the matching variables.

    Columns added: ``outcome`` (failure / success), ``t_choice`` (choice lick, s), ``L`` (event latency, NaN if none),
    ``t_event``, ``n_other_before``, ``anyL`` (first kept other-spout lick of any kind, inf if none), ``rpe_bin``
    (-1 where the RPE is NaN), ``prev`` (-1 for NaN), ``tbin``.
    """
    defn = s.regret if defn is None else defn
    rule = s.trial_rule if rule is None else rule
    trials, licks = inp["trials"], inp["licks"]
    sets = rev.trial_sets(trials, rule)
    ev = rev.first_other_lick(trials, licks, defn, spout="other")
    ex = rev.first_other_lick(trials, licks, _excl(defn), spout="other")
    keep = (sets["failure"] | sets["success"]).to_numpy()
    cols = ["subject", "ses_idx", "trial", "choice", "choice_lick_time", "choice_time", "go_cue", "next_cue",
            "censor_s", "trial_frac", "prev1_rewarded", s.rpe_col, "Q_chosen", "poor_model_fit", "me_bottom_ok",
            "has_PL", "has_latNAcc", "has_medNAcc", "n_chosen", "n_other"]
    tf = trials.loc[keep, cols].copy()
    tf["subject"] = tf["subject"].astype(str)
    tf["outcome"] = np.where(sets.loc[keep, "failure"], "failure", "success")
    tf["t_choice"] = tf["choice_lick_time"].fillna(tf["choice_time"])
    tf["L"] = ev.loc[keep, "event_lat"].to_numpy()
    tf["t_event"] = ev.loc[keep, "event_time"].to_numpy()
    tf["n_other_before"] = ev.loc[keep, "n_other_before"].to_numpy()
    tf["anyL"] = ex.loc[keep, "event_lat"].fillna(np.inf).to_numpy()
    rpe = tf[s.rpe_col].where(~tf["poor_model_fit"].astype(bool))
    r = rpe.groupby([tf["ses_idx"], tf["outcome"]]).rank(method="first")
    n = rpe.groupby([tf["ses_idx"], tf["outcome"]]).transform("count")
    tf["rpe_bin"] = np.where(rpe.notna(), np.minimum((s.rpe_bins * (r - 1) // n.clip(lower=1)), s.rpe_bins - 1),
                             -1).astype(int)
    tf["prev"] = tf["prev1_rewarded"].fillna(-1).astype(int)
    tf["tbin"] = np.minimum((tf["trial_frac"].to_numpy(float) * s.time_bins).astype(int), s.time_bins - 1)
    return tf.reset_index(drop=True)


def _cls_mask(L: np.ndarray, cls: str, s: NeuralSettings) -> np.ndarray:
    L = np.asarray(L, float)
    if cls == "early":
        return np.isfinite(L) & (L < s.early_max_s)
    if cls == "late":
        return np.isfinite(L) & (L >= s.early_max_s)
    return np.isfinite(L)


def _lags(a: float, b: float, fs: float) -> np.ndarray:
    return np.round(np.arange(int(round(a * fs)), int(round(b * fs)) + 1) / fs, 6)


# --------------------------------------------------------------------------------------
# per-session matrices
# --------------------------------------------------------------------------------------
def _sources(sd: dict, ses: str, kept_channels: Dict[str, List[str]], me_ok: bool) -> List[str]:
    src = [c for c in kept_channels.get(ses, []) if c in sd["z"]]
    if me_ok and sd["me"] is not None:
        src.append("ME")
    return src + ["lick_chosen", "lick_other"]


def matrix(sd: dict, lick_t: Tuple[np.ndarray, np.ndarray], source: str, times, lags, stops, choice,
           starts=None) -> np.ndarray:
    """Events x lags of ``source`` around ``times`` (nearest sample, no interpolation), NaN at or after ``stops`` and
    before ``starts``. ``source``: a channel, ``"ME"``, ``"lick_chosen"`` / ``"lick_other"`` (kept licks per bin of
    1 / fs centred on each lag, Hz, relative to each trial's ``choice``; choice licks not counted; a bin not wholly inside
    [starts, stops) is NaN)."""
    times = np.asarray(times, float)
    stops = np.asarray(stops, float)
    if source.startswith("lick_"):
        fs = sd["fs"]
        half = 0.5 / fs
        edges_rel = np.r_[lags - half, lags[-1] + half]
        side = np.asarray(choice, int) if source == "lick_chosen" else 1 - np.asarray(choice, int)
        out = np.zeros((len(times), len(lags)))
        for sp in (0, 1):
            sel = side == sp
            if sel.any():
                idx = np.searchsorted(lick_t[sp], times[sel, None] + edges_rel[None, :], "left")
                out[sel] = np.diff(idx, axis=1)
        out *= fs
        # a bin is missing unless it lies wholly in [starts, stops): no lick after the stop (e.g. the event lick
        # itself when the stop is the lick) can enter through the bin's half-width
        tt = times[:, None] + lags[None, :]
        out[tt + half > stops[:, None]] = np.nan
        if starts is not None:
            out[tt - half < np.asarray(starts, float)[:, None]] = np.nan
        return out
    x = sd["me"] if source == "ME" else sd["z"][source]
    return rev.peri_event(x, sd["t0"], sd["fs"], times, lags, stops=stops, starts=starts)


def win_mean(m: np.ndarray, lags: np.ndarray, a: float, b: float, intended: np.ndarray, min_cov: float) -> np.ndarray:
    """Mean of ``m`` over lags in [a, b) over the present samples; NaN unless at least ``min_cov`` of the intended
    samples (``intended``: events x lags, bool) are present. Also returns nothing else: coverage is the caller's."""
    sel = (lags >= a - 1e-9) & (lags < b - 1e-9)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        out = np.nanmean(m[:, sel], axis=1)
    n_int = intended[:, sel].sum(1)
    n_fin = np.isfinite(m[:, sel]).sum(1)
    return np.where((n_int > 0) & (n_fin >= min_cov * n_int), out, np.nan)


def _nanmean0(m: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return np.nanmean(m, axis=0), np.isfinite(m).sum(0)


def _group_mean(m: np.ndarray, group: np.ndarray, n_groups: int) -> np.ndarray:
    """Row means of ``m`` within each group id 0..n_groups-1 (NaN-aware)."""
    fin = np.isfinite(m)
    sm = np.zeros((n_groups, m.shape[1]))
    ct = np.zeros((n_groups, m.shape[1]))
    np.add.at(sm, group, np.where(fin, m, 0.0))
    np.add.at(ct, group, fin)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(ct > 0, sm / ct, np.nan)


# --------------------------------------------------------------------------------------
# section 1: counts and latencies
# --------------------------------------------------------------------------------------
def _panel_sessions(inp: dict, region: str) -> set:
    sites = inp["sites"]
    k = sites[(sites.region == region) & sites.kept]
    keys = set(zip(k.subject, k.channel))
    out = set()
    for r in inp["index"].itertuples():
        if any((str(r.subject), c) in keys for c in r.channels.split(";")):
            out.add(r.ses_idx)
    return out


def _kept_channels(inp: dict, regions: Sequence[str]) -> Dict[str, List[str]]:
    sites = inp["sites"]
    k = sites[sites.region.isin(regions) & sites.kept]
    keys = set(zip(k.subject, k.channel))
    return {r.ses_idx: [c for c in r.channels.split(";") if (str(r.subject), c) in keys]
            for r in inp["index"].itertuples()}


def neural_counts(inp: dict, tf: pd.DataFrame, s: NeuralSettings) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """n at every filter per signal, and the latency distribution of the entering regret licks per mouse.

    Returns
    -------
    counts : DataFrame  ``region, step, sessions, mice, trials``
    latencies : DataFrame  ``region, subject, cls, n, q10, q25, q50, q75, q90`` of L of the R+ trials that enter
    """
    rows = []

    def add(reg, step, d):
        rows.append(dict(region=reg, step=step, sessions=d.ses_idx.nunique(), mice=d.subject.nunique(), trials=len(d)))

    tr = inp["trials"]
    add("all", "answered trials (event table)", tr)
    add("all", "failure (trial rule)", tf[tf.outcome == "failure"])
    add("all", "success (trial rule)", tf[tf.outcome == "success"])
    lat = []
    for reg in s.signals + s.supp_signals:
        for r in inp["site_counts"][inp["site_counts"].region == reg].itertuples():
            rows.append(dict(region=reg, step=r.step + " (sites: %d)" % r.sites, sessions=r.sessions, mice=r.mice,
                             trials=np.nan))
        ps = _panel_sessions(inp, reg)
        f = tf[(tf.outcome == "failure") & tf.ses_idx.isin(ps)]
        add(reg, "failures in sessions with a kept site", f)
        add(reg, "  of which with model RPE (full match possible)", f[f.rpe_bin >= 0])
        add(reg, "  of which with usable bottom-camera ME", f[f.me_bottom_ok.astype(bool)])
        add(reg, "failures without any other-spout lick before the cue", f[~np.isfinite(f.anyL)])
        for cls in NEURAL_CLASSES:
            rp = f[_cls_mask(f.L, cls, s)]
            add(reg, f"R+ {cls}: failure with event lick", rp)
            ok = rp[rp.censor_s > rp.L + s.after_margin_s]
            add(reg, f"R+ {cls}: next cue later than L + {s.after_margin_s:g} s", ok)
            for subj, g in ok.groupby("subject"):
                q = np.quantile(g.L, [0.1, 0.25, 0.5, 0.75, 0.9])
                lat.append(dict(region=reg, subject=subj, cls=cls, n=len(g), q10=q[0], q25=q[1], q50=q[2],
                                q75=q[3], q90=q[4]))
        sc = tf[(tf.outcome == "success") & tf.ses_idx.isin(ps)]
        add(reg, "successes in sessions with a kept site", sc)
        for cls in NEURAL_CLASSES:
            rp = sc[_cls_mask(sc.L, cls, s)]
            add(reg, f"success with other-spout lick {cls}", rp[rp.censor_s > rp.L + s.after_margin_s])
    return pd.DataFrame(rows), pd.DataFrame(lat)


# --------------------------------------------------------------------------------------
# section 2 (and 6): outcome-aligned view, heat maps, omission dip
# --------------------------------------------------------------------------------------
def neural_outcome(inp: dict, tf: pd.DataFrame, s: NeuralSettings, regions: Sequence[str]) -> dict:
    """Outcome-aligned session means (time from the choice lick) per group and source, the per-trial pre-outcome
    baseline-subtracted failure-without-other-lick trace (omission dip), and single-trial matrices of the regret
    trials of the heat-map sites.

    Groups: ``success``; ``none`` (failure, no kept other-spout lick before the next cue); ``bin<k>`` (failure with
    the event lick at latency in [edge_k, edge_k+1)).

    Returns
    -------
    dict with ``traces`` (rows: ses_idx, subject, source, group, n_trials, mean_lat, trace, n_lag), ``dip_traces``
    (same, group ``none_bl``: baseline subtracted), ``heat`` ({site: DataFrame of trials with ``L`` and ``trace``}).
    """
    lags = _lags(*s.outcome_lags_s, s.fs)
    kc = _kept_channels(inp, regions)
    edges = np.asarray(s.latency_edges_s, float)
    rows, dip_rows = [], []
    heat_sites = _heat_sites(inp, tf, s, regions)
    heat = {k: [] for k in heat_sites}
    for ses, g in tf.groupby("ses_idx", sort=False):
        if not kc.get(ses):
            continue
        sd = inp["traces"][ses]
        lt = inp["lick_times"].get(ses, (np.array([]), np.array([])))
        f = g.outcome.to_numpy() == "failure"
        L = g.L.to_numpy()
        groups = {"success": ~f, "none": f & ~np.isfinite(g.anyL.to_numpy())}
        for k in range(len(edges) - 1):
            groups[f"bin{k}"] = f & np.isfinite(L) & (L >= edges[k]) & (L < edges[k + 1])
        me_ok = bool(g.me_bottom_ok.iloc[0])
        for src in _sources(sd, ses, kc, me_ok):
            m = matrix(sd, lt, src, g.t_choice.to_numpy(), lags, g.next_cue.to_numpy(), g.choice.to_numpy())
            for name, msk in groups.items():
                if msk.sum() == 0:
                    continue
                mu, nl = _nanmean0(m[msk])
                rows.append(dict(ses_idx=ses, subject=sd["subject"], source=src, group=name, n_trials=int(msk.sum()),
                                 mean_lat=float(np.nanmean(L[msk])) if name.startswith("bin") else np.nan,
                                 trace=mu.astype(np.float32), n_lag=nl.astype(np.int32)))
            if not src.startswith("lick_") and groups["none"].any():
                inten = np.isfinite(g.t_choice.to_numpy())[:, None] & np.ones((len(g), len(lags)), bool)
                bl = win_mean(m, lags, *s.baseline_s, inten, s.min_coverage)
                mb = m - bl[:, None]
                mu, nl = _nanmean0(mb[groups["none"]])
                dip_rows.append(dict(ses_idx=ses, subject=sd["subject"], source=src, group="none_bl",
                                     n_trials=int(groups["none"].sum()), trace=mu.astype(np.float32),
                                     n_lag=nl.astype(np.int32)))
            site = f"{sd['subject']}|{src}"
            if site in heat:
                sel = f & np.isfinite(L)
                heat[site].append(pd.DataFrame(dict(ses_idx=ses, trial=g.trial.to_numpy()[sel], L=L[sel],
                                                    trace=list(m[sel].astype(np.float32)))))
    heat = {k: (pd.concat(v, ignore_index=True) if v else pd.DataFrame()) for k, v in heat.items()}
    return dict(lags=lags, traces=pd.DataFrame(rows), dip_traces=pd.DataFrame(dip_rows), heat=heat)


def _heat_sites(inp: dict, tf: pd.DataFrame, s: NeuralSettings, regions: Sequence[str]) -> List[str]:
    """``n_heatmap_sites`` sites per region with the most failure trials with an event lick."""
    out = []
    rp = tf[(tf.outcome == "failure") & np.isfinite(tf.L)]
    per_ses = rp.groupby("ses_idx").size()
    sites = inp["sites"]
    for reg in regions:
        k = sites[(sites.region == reg) & sites.kept]
        sc = []
        for r in k.itertuples():
            ses = [x.ses_idx for x in inp["index"].itertuples()
                   if str(x.subject) == r.subject and r.channel in x.channels.split(";")]
            sc.append((int(per_ses.reindex(ses).fillna(0).sum()), f"{r.subject}|{r.channel}"))
        sc.sort(reverse=True)
        chosen, mice = [], set()
        for n, site in sc:
            if site.split("|")[0] not in mice:
                chosen.append(site)
                mice.add(site.split("|")[0])
            if len(chosen) == s.n_heatmap_sites:
                break
        out += chosen
    return out


def omission_dip(dip_traces: pd.DataFrame, lags: np.ndarray, inp: dict, s: NeuralSettings,
                 regions: Sequence[str]) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Section 6: per mouse and signal, the mean unrewarded response below the pre-outcome level.

    The window (``dip_width_s`` wide, starting in ``dip_search_s``) is chosen on the across-mouse mean trace of the
    failure trials without an other-spout lick (baseline-subtracted per trial); each mouse's dip is its mean in that
    window (``dip``); ``dip_own`` is the most negative window of the mouse's own trace (alternative).

    Returns
    -------
    dips : DataFrame  ``region, subject, dip, dip_own, win_start, win_stop``
    mouse_traces : DataFrame  ``region, subject, lag, value``
    """
    rows, tr_rows = [], []
    w = int(round(s.dip_width_s * s.fs))
    starts = np.where((lags >= s.dip_search_s[0] - 1e-9) & (lags <= s.dip_search_s[1] + 1e-9))[0]
    for reg in regions:
        mt = _mouse_traces(dip_traces, reg, inp, source_kind="signal")
        if mt.empty:
            continue
        M = np.stack(mt.trace.to_numpy())
        grand, _ = _nanmean0(M)
        vals = [np.nanmean(grand[i:i + w]) for i in starts]
        i0 = starts[int(np.nanargmin(vals))]
        for subj, tr in zip(mt.subject, M):
            own = [np.nanmean(tr[i:i + w]) for i in starts]
            rows.append(dict(region=reg, subject=subj, dip=float(np.nanmean(tr[i0:i0 + w])), dip_own=float(np.nanmin(own)),
                             win_start=float(lags[i0]), win_stop=float(lags[i0] + s.dip_width_s)))
            tr_rows += [dict(region=reg, subject=subj, lag=float(l), value=float(v)) for l, v in zip(lags, tr)]
    return pd.DataFrame(rows), pd.DataFrame(tr_rows)


# --------------------------------------------------------------------------------------
# sections 3, 5, 7: lick-aligned R+ against matched R- at the same latency
# --------------------------------------------------------------------------------------
def _candidates(g: pd.DataFrame, i: int, L: float, s: NeuralSettings, full: bool) -> np.ndarray:
    """Comparison trials (positions in ``g``) for the R+ trial at position ``i`` with latency ``L``: same session and
    outcome, no kept other-spout lick and no go cue before L + margin; with ``full``, the same RPE bin (finite),
    previous outcome and time-in-session bin."""
    m = (g.anyL.to_numpy() >= L + s.after_margin_s) & (g.censor_s.to_numpy() >= L + s.after_margin_s)
    m[i] = False
    if full:
        rb = g.rpe_bin.to_numpy()
        if rb[i] < 0:
            return np.array([], int)
        m &= (rb == rb[i]) & (g.tbin.to_numpy() == g.tbin.to_numpy()[i])
        if s.match_prev:
            m &= g.prev.to_numpy() == g.prev.to_numpy()[i]
    return np.where(m)[0]


def neural_lick(inp: dict, tf: pd.DataFrame, s: NeuralSettings, regions: Sequence[str],
                 outcome: str = "failure", matchings: Sequence[str] = ("full", "latency"),
                 keep_traces: bool = True) -> dict:
    """Lick-aligned R+ against matched R- (pseudo-event at the same latency L from the choice lick), per class and
    matching, for every source; and the section-7 pre-lick difference on the same pairs.

    For each R+ trial (``outcome`` trial with an event lick at L, next cue later than L + margin) the R- trace is the
    mean over its comparison trials (:func:`_candidates`), each aligned at its own choice lick + L. Per-trial window
    values: ``before`` / ``after`` (``windows``), ``before_postchoice`` (the before window with samples before each
    trial's choice lick removed, on both R+ and R-; ``n_samples`` gives how many remain), ``prelick`` (outcome-aligned,
    mean over [pre_lick_start_s, L) from the choice lick, both trials cut at choice + L).

    Returns
    -------
    dict with ``traces`` (session means: ses_idx, subject, source, cls, matching, kind in R+ / R- / diff, n_trials,
    trace, n_lag), ``windows`` (per trial: ses_idx, subject, source, cls, matching, window, rplus, rminus, diff,
    n_samples, L), ``pairs`` (per R+ trial: n candidates per matching) and ``balance`` (per R+ trial: matching
    variables of R+ and the weighted mean of its comparison trials).
    """
    lags = _lags(*s.lick_lags_s, s.fs)
    kc = _kept_channels(inp, regions)
    trace_rows, win_rows, pair_rows, bal_rows = [], [], [], []
    T = tf[tf.outcome == outcome]
    for ses, g in T.groupby("ses_idx", sort=False):
        if not kc.get(ses):
            continue
        g = g.reset_index(drop=True)
        sd = inp["traces"][ses]
        lt = inp["lick_times"].get(ses, (np.array([]), np.array([])))
        L = g.L.to_numpy()
        rp = np.where(np.isfinite(L) & (g.censor_s.to_numpy() > L + s.after_margin_s))[0]
        if len(rp) == 0:
            continue
        cand = {mt: [_candidates(g, i, L[i], s, mt == "full") for i in rp] for mt in matchings}
        for k, i in enumerate(rp):
            pair_rows.append(dict(ses_idx=ses, subject=sd["subject"], trial=int(g.trial[i]), L=L[i],
                                  **{f"n_{mt}": len(cand[mt][k]) for mt in matchings}))
            for mt in matchings:
                c = cand[mt][k]
                bal_rows.append(dict(ses_idx=ses, subject=sd["subject"], trial=int(g.trial[i]), L=L[i], matching=mt,
                                     n_cand=len(c), rpe_rplus=g[s.rpe_col][i], prev_rplus=g.prev1_rewarded[i],
                                     frac_rplus=g.trial_frac[i],
                                     rpe_rminus=np.nanmean(g[s.rpe_col].to_numpy()[c]) if len(c) else np.nan,
                                     prev_rminus=np.nanmean(g.prev1_rewarded.to_numpy()[c]) if len(c) else np.nan,
                                     frac_rminus=np.nanmean(g.trial_frac.to_numpy()[c]) if len(c) else np.nan))
        tc, nc, t_ev = g.t_choice.to_numpy(), g.next_cue.to_numpy(), g.t_choice.to_numpy() + L
        me_ok = bool(g.me_bottom_ok.iloc[0])
        Lmax = np.nanmax(L[rp])
        pre_lags = _lags(0.0, Lmax + 1.0 / s.fs, s.fs)
        for src in _sources(sd, ses, kc, me_ok):
            ch = g.choice.to_numpy()
            A = matrix(sd, lt, src, t_ev[rp], lags, nc[rp], ch[rp])
            Apre = matrix(sd, lt, src, tc[rp], pre_lags, np.minimum(nc[rp], t_ev[rp]), ch[rp])
            for mt in matchings:
                has = np.array([len(c) > 0 for c in cand[mt]])
                if not has.any():
                    continue
                ii = np.concatenate([np.full(len(c), k) for k, c in enumerate(cand[mt])]).astype(int)
                jj = np.concatenate(cand[mt]).astype(int)
                Lp = L[rp][ii]
                B = matrix(sd, lt, src, tc[jj] + Lp, lags, nc[jj], ch[jj])
                Bm = _group_mean(B, ii, len(rp))
                do_pre = mt in s.prelick_matchings
                if do_pre:
                    Bpre = matrix(sd, lt, src, tc[jj], pre_lags, np.minimum(nc[jj], tc[jj] + Lp), ch[jj])
                    Bpre_m = _group_mean(Bpre, ii, len(rp))
                for cls in NEURAL_CLASSES:
                    sel = has & _cls_mask(L[rp], cls, s)
                    if not sel.any():
                        continue
                    D = A[sel] - Bm[sel]
                    if keep_traces:
                        for kind, X in (("R+", A[sel]), ("R-", Bm[sel]), ("diff", D)):
                            mu, nl = _nanmean0(X)
                            trace_rows.append(dict(ses_idx=ses, subject=sd["subject"], source=src, cls=cls,
                                                   matching=mt, kind=kind, n_trials=int(sel.sum()),
                                                   trace=mu.astype(np.float32), n_lag=nl.astype(np.int32)))
                    Ls = L[rp][sel]
                    full_int = np.ones((sel.sum(), len(lags)), bool)
                    post_int = lags[None, :] >= -Ls[:, None] - 1e-9
                    for wname, a, b in s.windows:
                        va = win_mean(A[sel], lags, a, b, full_int, s.min_coverage)
                        vb = win_mean(Bm[sel], lags, a, b, full_int, s.min_coverage)
                        win_rows.append(pd.DataFrame(dict(ses_idx=ses, subject=sd["subject"], source=src, cls=cls,
                                                          matching=mt, window=wname, rplus=va, rminus=vb,
                                                          diff=va - vb, n_samples=np.nan, L=Ls)))
                        if wname == "before":
                            Am, Bmm = A[sel].copy(), Bm[sel].copy()
                            Am[~post_int], Bmm[~post_int] = np.nan, np.nan
                            va = win_mean(Am, lags, a, b, post_int, s.min_coverage)
                            vb = win_mean(Bmm, lags, a, b, post_int, s.min_coverage)
                            nsamp = (post_int & (lags[None, :] >= a - 1e-9) & (lags[None, :] < b - 1e-9)).sum(1)
                            win_rows.append(pd.DataFrame(dict(ses_idx=ses, subject=sd["subject"], source=src, cls=cls,
                                                              matching=mt, window="before_postchoice", rplus=va,
                                                              rminus=vb, diff=va - vb, n_samples=nsamp, L=Ls)))
                    # section 7: outcome-aligned, [pre_lick_start, L) from the choice lick, both cut at choice + L
                    if not do_pre:
                        continue
                    pint = (pre_lags[None, :] >= s.pre_lick_start_s - 1e-9) & (pre_lags[None, :] < Ls[:, None] - 1e-9)
                    Ap, Bp = Apre[sel].copy(), Bpre_m[sel].copy()
                    Ap[~pint], Bp[~pint] = np.nan, np.nan
                    va = win_mean(Ap, pre_lags, s.pre_lick_start_s, np.inf, pint, s.min_coverage)
                    vb = win_mean(Bp, pre_lags, s.pre_lick_start_s, np.inf, pint, s.min_coverage)
                    win_rows.append(pd.DataFrame(dict(ses_idx=ses, subject=sd["subject"], source=src, cls=cls,
                                                      matching=mt, window="prelick", rplus=va, rminus=vb,
                                                      diff=va - vb, n_samples=pint.sum(1), L=Ls)))
    return dict(lags=lags, traces=pd.DataFrame(trace_rows),
                windows=pd.concat(win_rows, ignore_index=True) if win_rows else pd.DataFrame(),
                pairs=pd.DataFrame(pair_rows), balance=pd.DataFrame(bal_rows))


# --------------------------------------------------------------------------------------
# section 4: same-spout licks at the same latency
# --------------------------------------------------------------------------------------
def _chosen_lats(inp: dict, rule: str) -> Dict[Tuple[str, int], np.ndarray]:
    """Sorted latencies (s from the choice lick) of kept chosen-spout licks, choice lick excluded, per trial."""
    l = inp["licks"]
    m = (l[f"kept_{rule}"].to_numpy(bool) & ~l["is_choice_lick"].to_numpy(bool) & l["trial"].notna().to_numpy()
         & l["same_spout"].fillna(False).to_numpy(bool))
    d = l.loc[m, ["ses_idx", "trial", "t_from_choice"]]
    return {(k[0], int(k[1])): np.sort(v.to_numpy()) for k, v in d.groupby(["ses_idx", "trial"])["t_from_choice"]}


def neural_same_spout(inp: dict, tf: pd.DataFrame, s: NeuralSettings, regions: Sequence[str],
                      s_matching: str = "latency") -> dict:
    """Section 4. For each R+ failure trial (latency L), control trials S: failure trials of the same session with no
    kept other-spout lick and no go cue before L + margin and a kept chosen-spout lick (not the choice lick) within
    ``same_tol_s`` of L; each S is aligned to that lick (the one nearest L). ``s_matching="full"`` also requires
    S to share the R+ trial's RPE bin, previous outcome and time-in-session bin (as the pseudo-event R-); the
    default ``"latency"`` is the Phase 1 control (latency only). R- is the full-matched pseudo-event
    (:func:`_candidates`). Per R+ trial with at least one S: R+ - S, S - R- (where R- exists) and R+ - R- on the same
    trials.

    Returns
    -------
    dict with ``traces`` (session means per kind R+ / S / R- / R+-S / S-R- / R+-R-), ``windows`` (per trial),
    ``found`` (per R+ trial: n_S, n_Rminus).
    """
    lags = _lags(*s.lick_lags_s, s.fs)
    kc = _kept_channels(inp, regions)
    cl = _chosen_lats(inp, s.regret.rule)
    trace_rows, win_rows, found = [], [], []
    T = tf[tf.outcome == "failure"]
    for ses, g in T.groupby("ses_idx", sort=False):
        if not kc.get(ses):
            continue
        g = g.reset_index(drop=True)
        sd = inp["traces"][ses]
        lt = inp["lick_times"].get(ses, (np.array([]), np.array([])))
        L = g.L.to_numpy()
        rp = np.where(np.isfinite(L) & (g.censor_s.to_numpy() > L + s.after_margin_s))[0]
        if len(rp) == 0:
            continue
        lat_list = [cl.get((ses, int(t)), np.array([])) for t in g.trial]
        S_i, S_j, S_t, R_i, R_j = [], [], [], [], []
        for k, i in enumerate(rp):
            c = _candidates(g, i, L[i], s, full=(s_matching == "full"))
            ns = 0
            for j in c:
                la = lat_list[j]
                if len(la) == 0:
                    continue
                q = la[np.argmin(np.abs(la - L[i]))]
                if abs(q - L[i]) <= s.same_tol_s:
                    S_i.append(k); S_j.append(j); S_t.append(g.t_choice[j] + q); ns += 1
            cf = _candidates(g, i, L[i], s, full=True)
            R_i += [k] * len(cf); R_j += list(cf)
            found.append(dict(ses_idx=ses, subject=sd["subject"], trial=int(g.trial[i]), L=L[i], n_S=ns,
                              n_Rminus=len(cf)))
        if not S_i:
            continue
        S_i, S_j, S_t = np.array(S_i), np.array(S_j), np.array(S_t)
        R_i, R_j = np.array(R_i, int), np.array(R_j, int)
        tc, nc, ch = g.t_choice.to_numpy(), g.next_cue.to_numpy(), g.choice.to_numpy()
        hasS = np.bincount(S_i, minlength=len(rp)) > 0
        hasR = np.bincount(R_i, minlength=len(rp)) > 0 if len(R_i) else np.zeros(len(rp), bool)
        for src in _sources(sd, ses, kc, bool(g.me_bottom_ok.iloc[0])):
            A = matrix(sd, lt, src, tc[rp] + L[rp], lags, nc[rp], ch[rp])
            Sm = _group_mean(matrix(sd, lt, src, S_t, lags, nc[S_j], ch[S_j]), S_i, len(rp))
            Rm = (_group_mean(matrix(sd, lt, src, tc[R_j] + L[rp][R_i], lags, nc[R_j], ch[R_j]), R_i, len(rp))
                  if len(R_i) else np.full_like(A, np.nan))
            for cls in NEURAL_CLASSES:
                sel = hasS & _cls_mask(L[rp], cls, s)
                if not sel.any():
                    continue
                kinds = {"R+": A[sel], "S": Sm[sel], "R-": Rm[sel], "R+-S": A[sel] - Sm[sel],
                         "S-R-": Sm[sel] - Rm[sel], "R+-R-": A[sel] - Rm[sel]}
                for kind, X in kinds.items():
                    mu, nl = _nanmean0(X)
                    trace_rows.append(dict(ses_idx=ses, subject=sd["subject"], source=src, cls=cls, kind=kind,
                                           n_trials=int(sel.sum()), n_with_rminus=int((sel & hasR).sum()),
                                           trace=mu.astype(np.float32), n_lag=nl.astype(np.int32)))
                full_int = np.ones((sel.sum(), len(lags)), bool)
                for wname, a, b in s.windows:
                    va, vs, vr = (win_mean(X, lags, a, b, full_int, s.min_coverage) for X in (A[sel], Sm[sel], Rm[sel]))
                    win_rows.append(pd.DataFrame(dict(ses_idx=ses, subject=sd["subject"], source=src, cls=cls,
                                                      window=wname, rplus=va, same=vs, rminus=vr,
                                                      rplus_minus_same=va - vs, same_minus_rminus=vs - vr,
                                                      rplus_minus_rminus=va - vr, L=L[rp][sel])))
    return dict(lags=lags, traces=pd.DataFrame(trace_rows),
                windows=pd.concat(win_rows, ignore_index=True) if win_rows else pd.DataFrame(),
                found=pd.DataFrame(found))


# --------------------------------------------------------------------------------------
# session -> site -> mouse, and tests
# --------------------------------------------------------------------------------------
def _is_signal(src: str) -> bool:
    return not (src == "ME" or src.startswith("lick_"))


def _region_rows(df: pd.DataFrame, region: str, inp: dict) -> pd.DataFrame:
    """Rows of ``df`` belonging to the panel of ``region``: its kept channels, plus ME / lick rows of the sessions
    with a kept site of the region."""
    ps = _panel_sessions(inp, region)
    sig = df.source.map(lambda c: _is_signal(c) and cfg.region_of(c) == region)
    other = ~df.source.map(_is_signal) & df.ses_idx.isin(ps)
    return df[sig | other]


def _mouse_traces(df: pd.DataFrame, region: str, inp: dict, source_kind: str = "signal",
                  by: Sequence[str] = ()) -> pd.DataFrame:
    """Session-mean traces -> site (mouse, channel) -> mouse, for the signal of ``region`` (``source_kind="signal"``)
    or for ``"ME"`` / ``"lick_chosen"`` / ``"lick_other"`` on the region's sessions. Returns ``by + subject, trace,
    n_sessions``."""
    d = _region_rows(df, region, inp)
    d = d[d.source.map(_is_signal)] if source_kind == "signal" else d[d.source == source_kind]
    if d.empty:
        return pd.DataFrame()
    rows = []
    for key, g in d.groupby(list(by) + ["subject"], sort=True):
        key = key if isinstance(key, tuple) else (key,)
        site_tr = [_nanmean0(np.stack(gs.trace.to_numpy()))[0] for _, gs in g.groupby("source")]
        tr, _ = _nanmean0(np.stack(site_tr))
        rows.append(dict(zip(list(by) + ["subject"], key), trace=tr, n_sessions=g.ses_idx.nunique()))
    return pd.DataFrame(rows)


def _mouse_values(win: pd.DataFrame, region: str, inp: dict, value: str, by: Sequence[str],
                  source_kind: str = "signal") -> pd.DataFrame:
    """Per-trial window values -> session -> site -> mouse means (``by + subject, value, n_trials, n_sessions``)."""
    d = _region_rows(win, region, inp)
    d = d[d.source.map(_is_signal)] if source_kind == "signal" else d[d.source == source_kind]
    if d.empty:
        return pd.DataFrame()
    keys = list(by)
    sess = d.groupby(keys + ["subject", "source", "ses_idx"])[value].agg(["mean", "count"]).reset_index()
    sess = sess[sess["count"] > 0]
    site = sess.groupby(keys + ["subject", "source"]).agg(v=("mean", "mean"), n_trials=("count", "sum"),
                                                          n_sessions=("ses_idx", "nunique")).reset_index()
    mouse = site.groupby(keys + ["subject"]).agg(value=("v", "mean"), n_trials=("n_trials", "sum"),
                                                 n_sessions=("n_sessions", "max")).reset_index()
    return mouse


def mouse_test(v: np.ndarray, ci: float = 0.95) -> dict:
    """Mean, t-interval, Wilcoxon signed-rank p against 0 and mice negative / n over the finite mouse values."""
    v = np.asarray(v, float)
    v = v[np.isfinite(v)]
    n = len(v)
    mean, p, _ = sst.wilcoxon_animals(v)
    if n >= 2:
        h = stats.t.ppf(0.5 + ci / 2, n - 1) * v.std(ddof=1) / np.sqrt(n)
    else:
        h = np.nan
    return dict(n_mice=n, mean=mean, ci_lo=mean - h, ci_hi=mean + h, p=p, n_neg=int((v < 0).sum()))


def neural_summarize(mouse: pd.DataFrame, by: Sequence[str], dips: Optional[pd.DataFrame] = None,
              ci: float = 0.95) -> pd.DataFrame:
    """Tests across mice per ``by`` group; with ``dips`` (``region, subject, dip``) also the mean value as a fraction
    of the mean dip of the same mice and the median of the per-mouse fractions."""
    rows = []
    for key, g in mouse.groupby(list(by), sort=False):
        key = key if isinstance(key, tuple) else (key,)
        r = dict(zip(by, key), **mouse_test(g["value"].to_numpy(), ci))
        if dips is not None and "region" in by:
            dd = dips[dips.region == r["region"]].set_index("subject")["dip"]
            gg = g[np.isfinite(g["value"])]
            d = dd.reindex(gg.subject).to_numpy()
            ok = np.isfinite(d)
            r["dip_mean_same_mice"] = float(np.mean(d[ok])) if ok.any() else np.nan
            r["frac_of_dip"] = float(np.mean(gg["value"].to_numpy()[ok]) / np.mean(d[ok])) if ok.any() else np.nan
            r["frac_of_dip_median_mouse"] = float(np.median(gg["value"].to_numpy()[ok] / d[ok])) if ok.any() else np.nan
        rows.append(r)
    return pd.DataFrame(rows)


def lick_summary(lk: dict, inp: dict, s: NeuralSettings, regions: Sequence[str], dips: pd.DataFrame,
                 extra: Optional[dict] = None) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Mouse values and tests of the lick-aligned windows for every region and source kind."""
    mice, summ = [], []
    w = lk["windows"]
    if w.empty:
        return pd.DataFrame(), pd.DataFrame()
    for reg in regions:
        for kind in ("signal", "ME", "lick_chosen", "lick_other"):
            for val in ("diff", "rplus", "rminus"):
                m = _mouse_values(w, reg, inp, val, ["cls", "matching", "window"], kind)
                if m.empty:
                    continue
                m = m.assign(region=reg, source_kind=kind, quantity=val, **(extra or {}))
                mice.append(m)
                summ.append(neural_summarize(m, ["region", "source_kind", "quantity", "cls", "matching", "window"],
                                      dips if kind == "signal" and val == "diff" else None, s.ci)
                            .assign(**(extra or {})))
    return pd.concat(mice, ignore_index=True), pd.concat(summ, ignore_index=True)


def latency_movement(out: dict, inp: dict, s: NeuralSettings, regions: Sequence[str]) -> pd.DataFrame:
    """Does a feature move with the latency bin in the outcome-aligned view? For each bin, the mouse-mean trace of
    (bin - failure without other-spout lick); the most negative and most positive 0.5 s window between 0 and 8 s and
    its start time, on the across-mouse mean and per mouse; the bin's mean lick latency. Descriptive only."""
    lags = out["lags"]
    tr = out["traces"]
    rows = []
    w = int(round(0.5 * s.fs))
    starts = np.where((lags >= 0) & (lags <= lags[-1] - 0.5 + 1e-9))[0]
    for reg in regions:
        base = _mouse_traces(tr[tr.group == "none"], reg, inp).set_index("subject")
        for k in range(len(s.latency_edges_s) - 1):
            b = tr[tr.group == f"bin{k}"]
            mb = _mouse_traces(b, reg, inp)
            if mb.empty:
                continue
            lat = _region_rows(b, reg, inp)
            mean_lat = np.average(lat.mean_lat, weights=lat.n_trials)
            diffs = []
            for subj, t in zip(mb.subject, mb.trace):
                if subj in base.index:
                    diffs.append((subj, t - base.loc[subj, "trace"]))
            for subj, d in [("mean", _nanmean0(np.stack([d for _, d in diffs]))[0])] + diffs:
                vals = np.array([np.nanmean(d[i:i + w]) for i in starts])
                rows.append(dict(region=reg, bin=k, lo=s.latency_edges_s[k], hi=s.latency_edges_s[k + 1],
                                 mean_lat=mean_lat, subject=subj, min_val=np.nanmin(vals),
                                 min_t=lags[starts[np.nanargmin(vals)]], max_val=np.nanmax(vals),
                                 max_t=lags[starts[np.nanargmax(vals)]], n_mice=len(diffs)))
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------------------
# plots (each takes the tables; ax=None makes a figure)
# --------------------------------------------------------------------------------------
def _ax_neural(ax):
    import matplotlib.pyplot as plt
    if ax is None:
        _, ax = plt.subplots(figsize=(4, 3))
    return ax


def _band(ax, lags, M, color, label, lw=1.3):
    """Mean across mice with +/- SEM across mice."""
    if len(M) == 0:
        return
    m, se, n = sst.mean_sem(np.stack(M))
    ax.plot(lags, m, color=color, lw=lw, label=label)
    ax.fill_between(lags, m - se, m + se, color=color, alpha=0.2, lw=0)


def _sig_color(reg):
    return sty.region_color[reg]


def _ylabel(kind):
    return {"signal": "z", "ME": "ME (floor/SD)", "lick_chosen": "chosen-spout licks (Hz)",
            "lick_other": "other-spout licks (Hz)"}[kind]


def plot_outcome(out: dict, inp: dict, s: NeuralSettings, regions: Sequence[str], fig=None):
    """Section 2: outcome-aligned traces by group, with lick rates and ME (rows) for each region (columns)."""
    import matplotlib.pyplot as plt
    kinds = ["signal", "lick_chosen", "lick_other", "ME"]
    fig, axes = plt.subplots(len(kinds), len(regions), figsize=(5.5 * len(regions), 2.6 * len(kinds)), sharex=True,
                             squeeze=False)
    lags, tr = out["lags"], out["traces"]
    nb = len(s.latency_edges_s) - 1
    groups = [("success", NEURAL_COLOR["success"], "success"), ("none", NEURAL_COLOR["none"], "failure, no other-spout lick")]
    groups += [(f"bin{k}", BIN_COLORS[k], f"failure, regret lick {s.latency_edges_s[k]:g}-{s.latency_edges_s[k+1]:g} s")
               for k in range(nb)]
    for c, reg in enumerate(regions):
        for r, kind in enumerate(kinds):
            ax = axes[r, c]
            for gname, col, lab in groups:
                mt = _mouse_traces(tr[tr.group == gname], reg, inp, kind)
                if mt.empty:
                    continue
                _band(ax, lags, list(mt.trace), col, f"{lab} ({len(mt)} mice)")
                if gname.startswith("bin"):
                    sub = _region_rows(tr[tr.group == gname], reg, inp)
                    ml = np.average(sub.mean_lat, weights=sub.n_trials)
                    ax.axvline(ml, color=col, ls=":", lw=1)
            ax.axvline(0, color="k", lw=0.6)
            ax.set_ylabel(_ylabel(kind))
            if r == 0:
                ax.set_title(f"{SIGNAL_NAME[reg]}: from the choice lick")
            if r == len(kinds) - 1:
                ax.set_xlabel("time from choice lick (s)")
            if r == 0 and c == 0:
                ax.legend(fontsize=6, loc="lower right")
    fig.suptitle("Outcome-aligned: dotted lines = mean regret-lick time of each latency bin; mean +/- SEM across mice",
                 fontsize=9)
    fig.tight_layout()
    return fig


def plot_heatmaps(out: dict, s: NeuralSettings):
    """Single-trial heat maps (failure trials with a regret lick, sorted by latency; the lick marked white)."""
    import matplotlib.pyplot as plt
    heat = {k: v for k, v in out["heat"].items() if len(v)}
    fig, axes = plt.subplots(1, max(len(heat), 1), figsize=(3.2 * max(len(heat), 1), 4.5), squeeze=False)
    lags = out["lags"]
    for ax, (site, d) in zip(axes[0], heat.items()):
        d = d.sort_values("L")
        M = np.stack(d.trace.to_numpy())
        im = ax.imshow(M, aspect="auto", cmap="RdBu_r", vmin=-3, vmax=3, interpolation="nearest",
                       extent=[lags[0] - 0.025, lags[-1] + 0.025, len(M), 0])
        ax.plot(np.clip(d.L.to_numpy(), None, lags[-1]), np.arange(len(M)) + 0.5, ".", color="w", ms=1)
        ax.axvline(0, color="k", lw=0.6)
        ax.set_title(f"{site}\n{len(M)} regret trials", fontsize=7)
        ax.set_xlabel("time from choice lick (s)")
    axes[0, 0].set_ylabel("trial (sorted by regret-lick latency)")
    fig.colorbar(im, ax=axes[0, -1], label="z (as recorded)")
    fig.suptitle("Single trials as recorded (no smoothing); white = first other-spout lick; NaN after next cue",
                 fontsize=9)
    fig.tight_layout()
    return fig


def plot_lick_aligned(lk: dict, inp: dict, s: NeuralSettings, regions: Sequence[str], matching: str = "full",
                      title: str = ""):
    """Sections 3 / 5: R+ and matched R- and their difference (mean +/- SEM across mice), with lick rates and ME,
    for each class (column groups) and region."""
    import matplotlib.pyplot as plt
    kinds = ["signal", "diff", "lick_chosen", "lick_other", "ME"]
    cols = [(reg, cls) for reg in regions for cls in NEURAL_CLASSES]
    fig, axes = plt.subplots(len(kinds), len(cols), figsize=(3.0 * len(cols), 2.2 * len(kinds)), sharex=True,
                             squeeze=False)
    lags, tr = lk["lags"], lk["traces"]
    tr = tr[tr.matching == matching]
    for c, (reg, cls) in enumerate(cols):
        t = tr[tr.cls == cls]
        for r, kind in enumerate(kinds):
            ax = axes[r, c]
            if kind == "diff":
                mt = _mouse_traces(t[t.kind == "diff"], reg, inp, "signal")
                if not mt.empty:
                    _band(ax, lags, list(mt.trace), _sig_color(reg), f"R+ - R- ({len(mt)} mice)")
                    for x in mt.trace:
                        ax.plot(lags, x, color=_sig_color(reg), lw=0.3, alpha=0.4)
                ax.axhline(0, color="k", lw=0.5)
                for _, a, b in s.windows:
                    ax.axvspan(a, b, color="k", alpha=0.05)
                ax.set_ylabel("R+ - R- (z)")
            else:
                for kk, col in (("R+", _sig_color(reg) if kind == "signal" else NEURAL_COLOR.get(kind, "k")),
                                ("R-", "#9e9e9e")):
                    mt = _mouse_traces(t[t.kind == kk], reg, inp, kind)
                    if not mt.empty:
                        _band(ax, lags, list(mt.trace), col, f"{kk} ({len(mt)} mice)")
                ax.set_ylabel(_ylabel(kind))
            ax.axvline(0, color="k", lw=0.6)
            if r == 0:
                rr = _region_rows(t[t.kind == "R+"], reg, inp)
                n = int(rr[rr.source.map(_is_signal)].n_trials.sum())
                ax.set_title(f"{SIGNAL_NAME[reg]}, {cls}\n(site x R+ trials {n})", fontsize=8)
                ax.legend(fontsize=6)
            if r == len(kinds) - 1:
                ax.set_xlabel("time from other-spout lick (s)")
    fig.suptitle(title or f"Lick-aligned: R+ vs R- matched ({matching}); mean +/- SEM across mice", fontsize=9)
    fig.tight_layout()
    return fig


def plot_windows(summ_mouse: pd.DataFrame, regions: Sequence[str], panels: Sequence[Tuple[str, dict]], title: str):
    """Per-mouse window values (dots) with the across-mouse mean and 95 % interval, one row per region and one group
    of points per (panel label, filter)."""
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(len(regions), 1, figsize=(max(6, 0.55 * len(panels) + 2), 2.8 * len(regions)),
                             squeeze=False)
    for r, reg in enumerate(regions):
        ax = axes[r, 0]
        for x, (lab, flt) in enumerate(panels):
            d = summ_mouse[summ_mouse.region == reg]
            for k, v in flt.items():
                d = d[d[k] == v]
            v = d["value"].to_numpy(float)
            v = v[np.isfinite(v)]
            if not len(v):
                continue
            jit = (np.random.default_rng(x).random(len(v)) - 0.5) * 0.25
            ax.plot(x + jit, v, "o", ms=3, color=_sig_color(reg), alpha=0.6)
            t = mouse_test(v)
            ax.errorbar(x + 0.3, t["mean"], yerr=[[t["mean"] - t["ci_lo"]], [t["ci_hi"] - t["mean"]]], fmt="s",
                        color="k", ms=4, capsize=2)
            ax.text(x, ax.get_ylim()[1] if False else np.nanmax(v), f"p={t['p']:.2g}\n{t['n_neg']}/{t['n_mice']} neg",
                    fontsize=5, ha="center", va="bottom")
        ax.axhline(0, color="k", lw=0.5)
        ax.set_xticks(range(len(panels)))
        ax.set_xticklabels([p[0] for p in panels], rotation=60, ha="right", fontsize=6)
        ax.set_ylabel(f"{SIGNAL_NAME[reg]} (z)")
    fig.suptitle(title, fontsize=9)
    fig.tight_layout()
    return fig


def plot_same_spout(ss: dict, inp: dict, s: NeuralSettings, regions: Sequence[str]):
    """Section 4: R+ (regret lick), S (chosen-spout lick at the same latency), R- (pseudo-event), and lick rates."""
    import matplotlib.pyplot as plt
    kinds = ["signal", "lick_chosen", "lick_other", "ME"]
    cols = [(reg, cls) for reg in regions for cls in NEURAL_CLASSES]
    fig, axes = plt.subplots(len(kinds), len(cols), figsize=(3.0 * len(cols), 2.2 * len(kinds)), sharex=True,
                             squeeze=False)
    lags, tr = ss["lags"], ss["traces"]
    for c, (reg, cls) in enumerate(cols):
        t = tr[tr.cls == cls]
        for r, kind in enumerate(kinds):
            ax = axes[r, c]
            for kk, col in (("R+", _sig_color(reg) if kind == "signal" else "k"), ("S", NEURAL_COLOR["S"]),
                            ("R-", "#9e9e9e")):
                mt = _mouse_traces(t[t.kind == kk], reg, inp, kind)
                if not mt.empty:
                    _band(ax, lags, list(mt.trace), col, f"{kk} ({len(mt)} mice)")
            ax.axvline(0, color="k", lw=0.6)
            ax.set_ylabel(_ylabel(kind))
            if r == 0:
                ax.set_title(f"{SIGNAL_NAME[reg]}, {cls}", fontsize=8)
                ax.legend(fontsize=6)
            if r == len(kinds) - 1:
                ax.set_xlabel("time from lick / pseudo-event (s)")
    fig.suptitle(f"Same-spout control: S = chosen-spout lick within {s.same_tol_s * 1000:.0f} ms of L on failures "
                 f"without other-spout lick to L+{s.after_margin_s:g} s", fontsize=9)
    fig.tight_layout()
    return fig


def plot_dip(dips: pd.DataFrame, dip_tr: pd.DataFrame, regions: Sequence[str]):
    """Section 6: baseline-subtracted failure (no other-spout lick) trace per mouse, the chosen window, the dips."""
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2 * len(regions), figsize=(4 * len(regions) * 2, 3), squeeze=False)
    for c, reg in enumerate(regions):
        ax = axes[0, 2 * c]
        d = dip_tr[dip_tr.region == reg]
        piv = d.pivot(index="subject", columns="lag", values="value")
        for _, row in piv.iterrows():
            ax.plot(piv.columns, row.to_numpy(), color=_sig_color(reg), lw=0.4, alpha=0.5)
        ax.plot(piv.columns, piv.mean().to_numpy(), color="k", lw=1.5)
        dd = dips[dips.region == reg]
        if len(dd):
            ax.axvspan(dd.win_start.iloc[0], dd.win_stop.iloc[0], color="k", alpha=0.1)
        ax.axvline(0, color="k", lw=0.5); ax.axhline(0, color="k", lw=0.5)
        ax.set_xlabel("time from choice lick (s)"); ax.set_ylabel("z - pre-outcome level")
        ax.set_title(f"{SIGNAL_NAME[reg]}: failures without other-spout lick ({len(piv)} mice)", fontsize=8)
        ax2 = axes[0, 2 * c + 1]
        ax2.plot(np.zeros(len(dd)), dd.dip, "o", color=_sig_color(reg))
        ax2.plot(np.ones(len(dd)), dd.dip_own, "o", color="#9e9e9e")
        ax2.set_xticks([0, 1]); ax2.set_xticklabels(["common window", "own window"])
        ax2.axhline(0, color="k", lw=0.5); ax2.set_ylabel("omission dip (z)")
        ax2.set_title("dip per mouse", fontsize=8)
    fig.tight_layout()
    return fig


def plot_summary(out, lk, ss, mouse_lick, mouse_same, inp, s, regions):
    """One page: outcome-aligned by latency bin; lick-aligned R+, R-, S (early); window differences per mouse."""
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(len(regions), 3, figsize=(15, 3.6 * len(regions)), squeeze=False)
    nb = len(s.latency_edges_s) - 1
    for r, reg in enumerate(regions):
        ax = axes[r, 0]
        tr = out["traces"]
        for gname, col in [("success", NEURAL_COLOR["success"]), ("none", NEURAL_COLOR["none"])] + \
                [(f"bin{k}", BIN_COLORS[k]) for k in range(nb)]:
            mt = _mouse_traces(tr[tr.group == gname], reg, inp)
            if not mt.empty:
                lab = gname if not gname.startswith("bin") else \
                    f"regret {s.latency_edges_s[int(gname[3:])]:g}-{s.latency_edges_s[int(gname[3:]) + 1]:g} s"
                _band(ax, out["lags"], list(mt.trace), col, lab)
                if gname.startswith("bin"):
                    sub = _region_rows(tr[tr.group == gname], reg, inp)
                    ax.axvline(np.average(sub.mean_lat, weights=sub.n_trials), color=col, ls=":", lw=1)
        ax.axvline(0, color="k", lw=0.5)
        ax.set_xlabel("time from choice lick (s)"); ax.set_ylabel(f"{SIGNAL_NAME[reg]} (z)")
        ax.set_title("outcome-aligned", fontsize=8); ax.legend(fontsize=6)
        ax = axes[r, 1]
        t = lk["traces"]; t = t[(t.matching == "full") & (t.cls == "early")]
        for kk, col in (("R+", _sig_color(reg)), ("R-", "#9e9e9e")):
            mt = _mouse_traces(t[t.kind == kk], reg, inp)
            if not mt.empty:
                _band(ax, lk["lags"], list(mt.trace), col, f"{kk} ({len(mt)} mice)")
        t2 = ss["traces"]; t2 = t2[(t2.cls == "early") & (t2.kind == "S")]
        mt = _mouse_traces(t2, reg, inp)
        if not mt.empty:
            _band(ax, ss["lags"], list(mt.trace), NEURAL_COLOR["S"], f"S same-spout ({len(mt)} mice)")
        ax.axvline(0, color="k", lw=0.5)
        ax.set_xlabel("time from (pseudo-)lick (s)"); ax.set_title("early regret licks, lick-aligned", fontsize=8)
        ax.legend(fontsize=6)
        ax = axes[r, 2]
        panels = []
        for cls in NEURAL_CLASSES:
            for w in ("before", "after"):
                panels.append((f"R+-R- {cls} {w}", dict(source_kind="signal", quantity="diff", cls=cls,
                                                         matching="full", window=w)))
        d = mouse_lick[mouse_lick.region == reg]
        for x, (lab, flt) in enumerate(panels):
            dd = d
            for k, v in flt.items():
                dd = dd[dd[k] == v]
            v = dd.value.to_numpy(float); v = v[np.isfinite(v)]
            if len(v):
                ax.plot(x + (np.random.default_rng(x).random(len(v)) - 0.5) * 0.25, v, "o", ms=3,
                        color=_sig_color(reg), alpha=0.6)
                t_ = mouse_test(v)
                ax.errorbar(x + 0.3, t_["mean"], yerr=[[t_["mean"] - t_["ci_lo"]], [t_["ci_hi"] - t_["mean"]]],
                            fmt="s", color="k", ms=4, capsize=2)
        ax.axhline(0, color="k", lw=0.5)
        ax.set_xticks(range(len(panels))); ax.set_xticklabels([p[0] for p in panels], rotation=50, ha="right",
                                                               fontsize=6)
        ax.set_ylabel("R+ - matched R- (z)"); ax.set_title("window differences per mouse (95% CI)", fontsize=8)
    fig.tight_layout()
    return fig


def same_spout_summary(ss: dict, inp: dict, s: NeuralSettings, regions: Sequence[str],
                       dips: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Mouse values and tests of the same-spout control windows (R+ - S, S - R-, R+ - R-) per region and source."""
    ms_rows, ss_rows = [], []
    if not ss["windows"].empty:
        for reg in regions:
            for kind in ("signal", "ME", "lick_chosen", "lick_other"):
                for val in ("rplus_minus_same", "same_minus_rminus", "rplus_minus_rminus"):
                    m = _mouse_values(ss["windows"], reg, inp, val, ["cls", "window"], kind)
                    if m.empty:
                        continue
                    m = m.assign(region=reg, source_kind=kind, quantity=val)
                    ms_rows.append(m)
                    ss_rows.append(neural_summarize(m, ["region", "source_kind", "quantity", "cls", "window"],
                                             dips if kind == "signal" else None, s.ci))
    m_same = pd.concat(ms_rows, ignore_index=True) if ms_rows else pd.DataFrame()
    s_same = pd.concat(ss_rows, ignore_index=True) if ss_rows else pd.DataFrame()
    return m_same, s_same


# --------------------------------------------------------------------------------------
# run / main
# --------------------------------------------------------------------------------------
def neural_run(s: NeuralSettings = NeuralSettings(), inp: Optional[dict] = None, regions: Optional[Sequence[str]] = None,
        log=print) -> dict:
    """All sections for ``regions`` (default the primary signals) with the default definition. Returns tables."""
    regions = list(s.signals) if regions is None else list(regions)
    inp = neural_load_inputs(s) if inp is None else inp
    t0 = time.time()
    tf = neural_trial_frame(inp, s)
    counts, latencies = neural_counts(inp, tf, s)
    log(f"trial frame {len(tf)}; counts done {time.time() - t0:.0f}s")
    out = neural_outcome(inp, tf, s, regions)
    dips, dip_tr = omission_dip(out["dip_traces"], out["lags"], inp, s, regions)
    latmove = latency_movement(out, inp, s, regions)
    log(f"outcome-aligned done {time.time() - t0:.0f}s")
    lk = neural_lick(inp, tf, s, regions, "failure")
    log(f"lick-aligned failures done {time.time() - t0:.0f}s")
    lks = neural_lick(inp, tf, s, regions, "success", matchings=("full",))
    log(f"lick-aligned successes done {time.time() - t0:.0f}s")
    ss = neural_same_spout(inp, tf, s, regions)
    log(f"same-spout done {time.time() - t0:.0f}s")
    m_lick, s_lick = lick_summary(lk, inp, s, regions, dips, dict(comparison="R+ - R- (failure)"))
    m_succ, s_succ = lick_summary(lks, inp, s, regions, dips, dict(comparison="R+ - R- (success)"))
    # difference of differences per mouse
    a = m_lick[(m_lick.quantity == "diff") & (m_lick.matching == "full")]
    b = m_succ[(m_succ.quantity == "diff")]
    k = ["region", "source_kind", "cls", "window", "subject"]
    dd = a.merge(b[k + ["value"]], on=k, suffixes=("_fail", "_succ"))
    dd["value"] = dd["value_fail"] - dd["value_succ"]
    dd = dd.assign(quantity="diff_of_diff", matching="full", comparison="(fail R+ - R-) - (succ R+ - R-)")
    s_dd = neural_summarize(dd[dd.source_kind == "signal"], ["region", "source_kind", "cls", "window"], dips, s.ci)
    s_dd_other = neural_summarize(dd[dd.source_kind != "signal"], ["region", "source_kind", "cls", "window"], None, s.ci)
    s_dd = pd.concat([s_dd, s_dd_other], ignore_index=True).assign(comparison="diff of diff (fail - succ)")
    # same-spout mouse values
    m_same, s_same = same_spout_summary(ss, inp, s, regions, dips)
    found = ss["found"]
    found_mouse = pd.DataFrame()
    if len(found):
        f2 = found.assign(cls=np.where(found.L < s.early_max_s, "early", "late"), has_S=found.n_S > 0)
        found_mouse = f2.groupby(["subject", "cls"]).agg(n_rplus=("trial", "size"), n_with_S=("has_S", "sum"),
                                                         median_n_S=("n_S", "median")).reset_index()
    bal = balance_table(lk["balance"])
    return dict(tf=tf, counts=counts, latencies=latencies, out=out, dips=dips, dip_traces_mouse=dip_tr,
                latmove=latmove, lk=lk, lks=lks, ss=ss, mouse_lick=m_lick, summary_lick=s_lick,
                mouse_success=m_succ, summary_success=s_succ, mouse_dod=dd, summary_dod=s_dd,
                mouse_same=m_same, summary_same=s_same, found_mouse=found_mouse, balance=bal)


def balance_table(bal: pd.DataFrame) -> pd.DataFrame:
    """Per matching: mouse means of the matching variables for R+ and for its comparison trials (each R+ trial's
    comparison mean), and the share of R+ trials with at least one comparison trial."""
    if bal.empty:
        return bal
    b = bal.copy()
    b["has"] = b.n_cand > 0
    rows = []
    for mt, g in b.groupby("matching"):
        mm = g.groupby(["subject", "ses_idx"]).agg(has=("has", "mean"), rpe_rplus=("rpe_rplus", "mean"),
                                                   rpe_rminus=("rpe_rminus", "mean"), prev_rplus=("prev_rplus", "mean"),
                                                   prev_rminus=("prev_rminus", "mean"),
                                                   frac_rplus=("frac_rplus", "mean"),
                                                   frac_rminus=("frac_rminus", "mean")).groupby("subject").mean()
        gg = g[g.has]
        mm2 = gg.groupby(["subject", "ses_idx"])[["rpe_rplus", "rpe_rminus", "prev_rplus", "prev_rminus",
                                                  "frac_rplus", "frac_rminus"]].mean().groupby("subject").mean()
        r = dict(matching=mt, n_rplus=len(g), n_with_match=int(g.has.sum()), mice=g.subject.nunique())
        for v in ("rpe", "prev", "frac"):
            r[f"{v}_rplus_all"] = mm[f"{v}_rplus"].mean()
            r[f"{v}_rplus_matched"] = mm2[f"{v}_rplus"].mean()
            r[f"{v}_rminus_matched"] = mm2[f"{v}_rminus"].mean()
        rows.append(r)
    return pd.DataFrame(rows)


def run_variant(inp: dict, s: NeuralSettings, regions: Sequence[str], dips: pd.DataFrame, name: str,
                defn: Optional[rev.RegretDefinition] = None, rule: Optional[rev.TrialSetRule] = None) -> pd.DataFrame:
    """Headline lick-aligned window tests (section 3 and 7) for a definition / trial-set variant."""
    tf = neural_trial_frame(inp, s, defn, rule)
    lk = neural_lick(inp, tf, s, regions, "failure", matchings=("full",), keep_traces=False)
    _, summ = lick_summary(lk, inp, s, regions, dips, dict(variant=name))
    n = lk["pairs"]
    return summ.assign(n_rplus_pairs=len(n))


def _write(df: pd.DataFrame, path: str):
    df = df.copy()
    for c in df.columns:
        if df[c].dtype == object and len(df) and isinstance(df[c].iloc[0], np.ndarray):
            df[c] = df[c].map(lambda a: np.asarray(a, float).tolist())
    df.to_parquet(path, index=False)


# --------------------------------------------------------------------------------------
# single contact versus two or more other-spout licks (coordinator's addition, 2026-12-19)
# --------------------------------------------------------------------------------------
def regret_kinds(inp: dict, s: NeuralSettings) -> Dict[str, pd.DataFrame]:
    """Trial frames for the event-lick variants shown side by side.

    ``default``  first kept other-spout lick (``s.regret``).
    ``min2``     ``RegretDefinition(min_other_licks=2)``: the first other-spout lick that starts a run of two or more
                 within ``run_window_s`` (it can be a later lick than the default one).
    ``single``   default event whose run window holds exactly one other-spout lick (it is not the min2 event).
    ``multi``    default event that starts a run of two or more (the default lick IS the min2 event).
    Single and multi split the default R+ trials; R- and the exclusion rule are unchanged.
    """
    d2 = dataclasses.replace(s.regret, name="min2", min_other_licks=2)
    tf = neural_trial_frame(inp, s)
    tf2 = neural_trial_frame(inp, s, d2)
    same = np.isfinite(tf.t_event.to_numpy()) & (np.abs(tf.t_event.to_numpy() - tf2.t_event.to_numpy()) < 1e-9)
    single, multi = tf.copy(), tf.copy()
    for fr, keep in ((single, np.isfinite(tf.L.to_numpy()) & ~same), (multi, same)):
        fr.loc[~keep, ["L", "t_event"]] = np.nan
    return dict(default=tf, min2=tf2, single=single, multi=multi)


def plot_kinds_lick(lks: Dict[str, dict], sss: Dict[str, dict], inp: dict, regions: Sequence[str], kinds_shown,
                    cls: str = "early", show_same: bool = True, title: str = ""):
    """Lick-aligned R+ / matched R- (/ same-spout S) for several event-lick variants side by side (columns), with lick
    rates and ME (rows)."""
    import matplotlib.pyplot as plt
    rows = ["signal", "lick_chosen", "lick_other", "ME"]
    cols = [(reg, k) for reg in regions for k in kinds_shown]
    fig, axes = plt.subplots(len(rows), len(cols), figsize=(3.1 * len(cols), 2.3 * len(rows)), sharex=True,
                             squeeze=False)
    for c, (reg, k) in enumerate(cols):
        t = lks[k]["traces"]
        t = t[(t.matching == "full") & (t.cls == cls)]
        for r, kind in enumerate(rows):
            ax = axes[r, c]
            series = [("R+", t[t.kind == "R+"], _sig_color(reg) if kind == "signal" else "k"),
                      ("R- matched", t[t.kind == "R-"], "#9e9e9e")]
            if show_same and k in sss and not sss[k]["traces"].empty:
                st = sss[k]["traces"]
                series.append(("S same-spout", st[(st.cls == cls) & (st.kind == "S")], NEURAL_COLOR["S"]))
            for lab, d, col in series:
                mt = _mouse_traces(d, reg, inp, kind)
                if not mt.empty:
                    _band(ax, lks[k]["lags"], list(mt.trace), col, f"{lab} ({len(mt)} mice)")
            ax.axvline(0, color="k", lw=0.6)
            ax.set_ylabel(_ylabel(kind))
            if r == 0:
                rr = _region_rows(t[t.kind == "R+"], reg, inp)
                n = int(rr[rr.source.map(_is_signal)].n_trials.sum())
                ax.set_title(f"{SIGNAL_NAME[reg]}, {cls}: {k}\n(site x R+ trials {n})", fontsize=8)
                ax.legend(fontsize=5)
            if r == len(rows) - 1:
                ax.set_xlabel("time from other-spout lick (s)")
    fig.suptitle(title, fontsize=9)
    fig.tight_layout()
    return fig


# ======================================================================================
# SETTINGS (every analytic choice of the module)
# ======================================================================================
@dataclass(frozen=True)
class SpoutIdentitySettings:
    """Section ``spout_identity``: per-session evidence that spout identity can be trusted.

    Attributes
    ----------
    rule : str
        Lick identity rule of the licks counted after the choice lick (the choice lick itself is not counted).
    window_s : float
        Licks counted in [0, window_s) s after the choice lick (the suspect rule's window).
    first_lick_tol_s : float
        The first lick after the go cue: the first raw lick at or after go cue - this (a choice lick up to 4 ms before
        the cue belongs to the trial, P0 facts).
    neighbours : int
        Sessions of the same mouse listed on each side of a suspect session.
    top_n : int
        Sessions listed per measure in the ranking.
    """
    rule: str = "default"
    window_s: float = 1.0
    first_lick_tol_s: float = 0.005
    neighbours: int = 3
    top_n: int = 10


@dataclass(frozen=True)
class SingleContactSettings:
    """Section ``single_contact``: is a single early other-spout contact a lick or a tongue sweep (timing only)?

    Attributes
    ----------
    early_max_s : float
        Early regret lick: the first other-spout lick (default definition) < this after the choice lick.
    run_window_s : float
        "Two or more": another other-spout lick within this window after the event lick (``min_other_licks=2``).
    train_gap_s : float
        A chosen-spout lick less than this before AND after the contact puts it "inside an ongoing chosen-spout train"
        (one lick cycle, 0.25 s, the default intrusion span).
    ili_max_s : float
        Ordinary chosen-to-chosen intervals: consecutive chosen-spout licks of the consumption period less than this
        apart (inside a lick train).
    cycle_tol : float
        "Within the lick cycle": interval within +/- this fraction of the mouse's median chosen-to-chosen interval.
    min_trials_cell : int
        A mouse's P(switch) for a kind needs this many trials.
    """
    early_max_s: float = 1.0
    run_window_s: float = 0.5
    train_gap_s: float = 0.25
    ili_max_s: float = 0.5
    cycle_tol: float = 0.3
    min_trials_cell: int = 10


#: robustness variants: (family, name); subsets of task stage are added from the data (``stage_<value>``)
ROBUSTNESS_VARIANTS = (
    ("definition", "default"), ("definition", "strict"), ("definition", "r40"), ("definition", "two_or_more"),
    ("definition", "from_0.2s"), ("definition", "boundary_1.5s"), ("definition", "any_before_cue"),
    ("definition", "late_only"),
    ("trial_set", "auto_water_back"), ("trial_set", "reward_delay_in"), ("trial_set", "suspect_in"),
    ("subset", "side_left"), ("subset", "side_right"), ("subset", "session_first_half"),
    ("subset", "session_second_half"), ("subset", "earlier_sessions"), ("subset", "later_sessions"),
    ("subset", "stage"), ("subset", "video_only"), ("subset", "DA_hemisphere"),
)


@dataclass(frozen=True)
class RobustnessSettings:
    """Section ``robustness``: every Phase 1 headline under other settings, by calling the same section functions.

    Attributes
    ----------
    variants : tuple of (family, name)
        See :data:`ROBUSTNESS_VARIANTS` and :func:`robustness_variant`.
    parts : tuple
        Which headline groups to compute: ``behavior``, ``predict``, ``neural``.
    neural_families : tuple
        Variant families run for the neural headlines (subsets are the slowest).
    early_boundary_s : float
        The working early / late boundary (fixed here: no data-derived boundary inside a variant).
    hazard_window_s : tuple
        The hazard-ratio headline: first other-spout licks per s at risk in this window, failure / success.
    """
    variants: tuple = ROBUSTNESS_VARIANTS
    parts: tuple = ("behavior", "predict", "neural")
    neural_families: tuple = ("definition", "trial_set", "subset")
    early_boundary_s: float = 1.0
    hazard_window_s: tuple = (0.0, 1.0)


@dataclass(frozen=True)
class Settings:
    """Every analytic choice of the regret-lick analysis.

    Attributes
    ----------
    events : EventSettings
        The definitions of the event and lick tables.
    rebuild : bool
        Rebuild the tables even if a matching built copy exists.
    ili_bins_s : tuple
        Log-spaced inter-lick-interval bin edges for ``lick_qc`` (10 us to 10 s; the cross-talk pairs sit at ~0.1 ms).
    silent_spout_frac : float
        A session whose minor spout has fewer than this share of its licks is flagged ``one_spout_silent``.
    max_rate_hz : float
        A session whose busiest 1 s holds more licks than this is flagged ``implausible_rate`` (lick cycle >= 80 ms).
    example_mice : int
        Rasters: sessions of this many mice, the session with the most failures of each.
    raster_window_s : tuple
        s from the choice lick drawn in the rasters.
    latency_bins_s : tuple
        Log-spaced latency bin edges for the first-other-lick figure (10 ms to 60 s).
    behavior, predict, neural : BehaviorSettings, PredictSettings, NeuralSettings
        Questions 1, 2 and 3 (Phase 1 workstreams A, B, C).
    identity, single, robustness : SpoutIdentitySettings, SingleContactSettings, RobustnessSettings
        The Phase 2 sections.
    """
    events: rev.EventSettings = field(default_factory=rev.EventSettings)
    rebuild: bool = False
    ili_bins_s: tuple = tuple(np.round(np.logspace(-5, 1, 61), 8))
    silent_spout_frac: float = 0.02
    max_rate_hz: float = 13.0
    example_mice: int = 4
    raster_window_s: tuple = (-1.0, 12.0)
    latency_bins_s: tuple = tuple(np.round(np.logspace(-2, np.log10(60), 41), 5))
    behavior: BehaviorSettings = field(default_factory=BehaviorSettings)
    predict: PredictSettings = field(default_factory=PredictSettings)
    neural: NeuralSettings = field(default_factory=NeuralSettings)
    identity: SpoutIdentitySettings = field(default_factory=SpoutIdentitySettings)
    single: SingleContactSettings = field(default_factory=SingleContactSettings)
    robustness: RobustnessSettings = field(default_factory=RobustnessSettings)


# ======================================================================================
# PHASE 0: THE TASK, THE LICKS, THE TABLES
# ======================================================================================
# --------------------------------------------------------------------------------------
# inputs
# --------------------------------------------------------------------------------------
def load_inputs(settings: Settings = Settings(), data_dir: str = DATA_DIR, me_root: str = ME_ROOT,
                table_dir: Optional[str] = None, n_jobs: int = 4) -> dict:
    """The event tables (built if missing, stale or ``settings.rebuild``)."""
    table_dir = table_dir or rev.TABLE_DIR
    t0 = time.time()
    built = False
    if not settings.rebuild:
        try:
            tabs = rev.load_tables(table_dir, settings.events, data_dir, me_root,
                                   which=("trials", "licks", "all_trials", "water", "counts"))
        except (rev.StaleTables, FileNotFoundError) as e:
            print(f"building the event tables: {e}")
            tabs = None
    else:
        tabs = None
    if tabs is None:
        tabs = rev.build_tables(settings.events, data_dir, me_root, table_dir, n_jobs=n_jobs)
        built = True
    tabs["table_dir"] = table_dir
    tabs["build_s"] = time.time() - t0 if built else np.nan
    return tabs


def _q(x, qs=(0.05, 0.25, 0.5, 0.75, 0.95)) -> dict:
    x = pd.Series(x).dropna()
    out = {"n": len(x), "mean": x.mean() if len(x) else np.nan}
    out.update({f"p{int(q * 100):02d}": x.quantile(q) if len(x) else np.nan for q in qs})
    return out


# --------------------------------------------------------------------------------------
# section: task facts
# --------------------------------------------------------------------------------------
def section_task_facts(inputs: dict, s: Settings) -> Dict[str, pd.DataFrame]:
    """Task structure and timing from df_trials and df_events of every session (raw; no model)."""
    tr, at, lk, w = inputs["trials"], inputs["all_trials"], inputs["licks"], inputs["water"]
    out = {}
    imm = tr["reward_delay_type"] == "immediate"

    # --- water after the choice lick, and when its absence is knowable
    ew = w[w["kind"] == "earned"].merge(tr[["ses_idx", "trial", "choice_lick_time", "reward_delay_type"]],
                                        on=["ses_idx", "trial"])
    ew["delay_ms"] = (ew["time"] - ew["choice_lick_time"]) * 1000
    # n counts water events (637 trials are both earned and auto water; the trial column below has 60,625)
    rows = [dict(measure="earned water event - choice lick (ms), n = water events", group=g, **_q(x["delay_ms"], (0.01, 0.05, 0.5, 0.95, 0.99)))
            for g, x in ew.groupby("reward_delay_type")]
    resp = tr
    rows.append(dict(measure="reward_time_in_session - choice_time (ms), earned non-auto", group="immediate",
                     **_q(resp.loc[imm, "earned_water_delay_s"] * 1000, (0.01, 0.05, 0.5, 0.95, 0.99))))
    rows.append(dict(measure="reward_outcome_time - choice_time (ms)", group="all",
                     **_q((resp["outcome_time"] - resp["choice_time"]) * 1000, (0.01, 0.05, 0.5, 0.95, 0.99))))
    # lick cycle: same-spout inter-lick intervals in the default stream, inside lick trains (80-500 ms)
    kd = lk[lk["kept_default"]].copy()
    kd["dt_same"] = kd.groupby(["ses_idx", "spout"])["time"].diff()
    cyc = kd.loc[(kd["dt_same"] > 0.08) & (kd["dt_same"] < 0.5), "dt_same"]
    rows.append(dict(measure="lick cycle: same-spout ILI in trains, 80-500 ms (ms), default stream", group="all",
                     **_q(cyc * 1000, (0.01, 0.05, 0.5, 0.95, 0.99))))
    sec = lk[(lk["kept_default"]) & lk["same_spout"].fillna(False).astype(bool) & ~lk["is_choice_lick"]]
    first_same = sec.groupby(["ses_idx", "trial"])["t_from_choice"].min().rename("lat").reset_index() \
        .merge(tr[["ses_idx", "trial", "failure", "success"]], on=["ses_idx", "trial"])
    for g in ("failure", "success"):
        rows.append(dict(measure="2nd chosen-spout lick - choice lick (ms)", group=g,
                         **_q(first_same.loc[first_same[g], "lat"] * 1000, (0.01, 0.05, 0.5, 0.95, 0.99))))
    out["reward_timing"] = pd.DataFrame(rows)
    ses_delay = tr.groupby(["subject", "ses_idx", "reward_delay_type"])["earned_water_delay_s"] \
        .agg(median="median", p95=lambda x: x.quantile(0.95), n="count").reset_index()
    out["reward_delay_sessions"] = ses_delay[ses_delay["reward_delay_type"] != "immediate"]

    # --- periods between a choice and the next go cue
    a = at.sort_values(["ses_idx", "trial"]).copy()
    a["iti_measured_minus_programmed"] = a["delay_start"] - a["bonsai_start"] - a["ITI_duration"]
    a["delay_measured"] = a["go_cue"] - a["delay_start"]
    a["prev_stop"] = a.groupby("ses_idx")["bonsai_stop"].shift(1)
    resp_a = a[a["animal_response"] < 2]
    rows = [dict(measure="bonsai_start - previous bonsai_stop (s)", group="all", **_q(a["bonsai_start"] - a["prev_stop"])),
            dict(measure="consumption: bonsai_stop - choice lick (s)", group="immediate",
                 **_q((tr["consumption_end"] - tr["choice_lick_time"])[imm])),
            dict(measure="consumption: bonsai_stop - choice lick (s)", group="reward-delay sessions",
                 **_q((tr["consumption_end"] - tr["choice_lick_time"])[~imm])),
            dict(measure="unanswered: bonsai_stop - go cue (s)", group="unanswered",
                 **_q((a["bonsai_stop"] - a["go_cue"])[a["animal_response"] == 2])),
            dict(measure="ITI: delay_start - bonsai_start - ITI_duration (s)", group="all",
                 **_q(a["iti_measured_minus_programmed"])),
            dict(measure="ITI: same, trials with a raw lick in the ITI (s)", group="lick in ITI",
                 **_q(a.loc[a["raw_licks_iti"] > 0, "iti_measured_minus_programmed"])),
            dict(measure="delay: go cue - first delay start (s), no lick in the delay window", group="no reset",
                 **_q(a.loc[a["n_resets"] == 0, "delay_measured"])),
            dict(measure="delay: go cue - first delay start (s), >= 1 lick in a delay window", group="reset",
                 **_q(a.loc[a["n_resets"] > 0, "delay_measured"])),
            dict(measure="delay: go cue - start of the last delay window (s), after resets", group="reset",
                 **_q(a.loc[a["n_resets"] > 0, "delay_len"]))]
    for c in ("ITI_duration", "delay_duration", "reward_consumption_duration", "response_duration"):
        rows.append(dict(measure=f"programmed {c} (s)", group="all", **_q(a[c])))
    out["periods"] = pd.DataFrame(rows)

    # --- choice -> next go cue (censoring time), overall, by outcome, per mouse
    c = tr[~tr["last_trial"]]
    rows = [dict(group="all responded", subject="all", **_q(c["censor_s"]))]
    for g in ("failure", "success"):
        rows.append(dict(group=g, subject="all", **_q(c.loc[c[g], "censor_s"])))
        for m, x in c[c[g]].groupby("subject"):
            rows.append(dict(group=g, subject=m, **_q(x["censor_s"])))
    out["censor"] = pd.DataFrame(rows)

    # --- the delay-reset rule
    err = a["sim_cue"] - a["go_cue"]
    reset_rows = [dict(check="simulated go cue within 50 ms of the recorded one", n=int((err.abs() <= s.events.sim_tol_s).sum()),
                       of=int(err.notna().sum()), sessions=a.loc[err.abs() > s.events.sim_tol_s, "ses_idx"].nunique(),
                       median_abs_err_ms=float(err.abs().median() * 1000))]
    out["reset_rule_check"] = pd.DataFrame(reset_rows)
    c = c.assign(resets=c["next_delay_resets"].clip(upper=5))
    out["cue_postponement"] = pd.DataFrame([dict(group=g, resets=int(k), **_q(x["cue_postponed_s"]))
                                            for g in ("failure", "success") for k, x in c[c[g]].groupby("resets")])
    out["reset_share"] = pd.DataFrame([dict(group=g, n=int(c[g].sum()),
                                            share_with_reset=float((c.loc[c[g], "next_delay_resets"] > 0).mean()))
                                       for g in ("failure", "success")])

    # --- task variants
    var = []
    for col in ("curriculum", "task_stage", "block_min", "block_max"):
        for v, x in at.groupby(col, dropna=False):
            var.append(dict(variable=col, value=str(v), sessions=x["ses_idx"].nunique(), mice=x["subject"].nunique(),
                            trials=len(x)))
    for v, x in tr.groupby("reward_delay_type"):
        var.append(dict(variable="reward_delay_type (responded trials)", value=v, sessions=x["ses_idx"].nunique(),
                        mice=x["subject"].nunique(), trials=len(x)))
    pp = at.assign(pair=at["reward_probabilityL"].round(3).astype(str) + "/" + at["reward_probabilityR"].round(3).astype(str))
    for v, x in pp.groupby("pair"):
        var.append(dict(variable="reward probability L/R", value=v, sessions=x["ses_idx"].nunique(),
                        mice=x["subject"].nunique(), trials=len(x)))
    blen = at.groupby(["ses_idx", "block"]).size()
    last_blk = at.groupby("ses_idx")["block"].transform("max")
    full = at[at["block"] < last_blk].groupby(["ses_idx", "block"]).size()
    var.append(dict(variable="block length (trials), blocks before the last of each session", value=
                    f"median {full.median():.0f}, 5-95% {full.quantile(.05):.0f}-{full.quantile(.95):.0f}",
                    sessions=at["ses_idx"].nunique(), mice=at["subject"].nunique(), trials=int(len(full))))
    out["variants"] = pd.DataFrame(var)

    # --- baiting and the model columns
    a2 = at.sort_values(["ses_idx", "trial"]).copy()
    r2 = a2[a2["animal_response"] < 2]
    bait_ch = np.where(r2["animal_response"] == 0, r2["bait_left"], r2["bait_right"])
    nx = a2.groupby("ses_idx")[["bait_left", "bait_right"]].shift(-1)
    a2["next_bait_left"], a2["next_bait_right"] = nx["bait_left"], nx["bait_right"]
    f = tr[tr["failure"]].merge(a2[["ses_idx", "trial", "next_bait_left", "next_bait_right"]], on=["ses_idx", "trial"])
    f_next_other = np.where(f["choice"] == 0, f["next_bait_right"], f["next_bait_left"])
    ok = pd.notna(f_next_other)
    persist = f.loc[ok & f["bait_other"].to_numpy(bool)]
    nxt_o = f_next_other[ok & f["bait_other"].to_numpy(bool)]
    checks = [
        dict(check="earned_reward == bait of the chosen side on the same row", value=float((bait_ch == r2["earned"]).mean()),
             n=len(r2)),
        dict(check="failure: other side baited on this row (bait_other)", value=float(f["bait_other"].mean()), n=len(f)),
        dict(check="failure, other side baited: still baited on the next row", value=float(np.mean(nxt_o.astype(bool))),
             n=int(len(persist))),
        dict(check="failure: chosen side baited on the next row (re-baited by chance)",
             value=float(np.nanmean(np.where(f["choice"] == 0, f["next_bait_left"], f["next_bait_right"]).astype(float))),
             n=len(f)),
    ]
    m = tr.dropna(subset=["Q_left", "Q_right", "Q_chosen", "RPE_earned"])
    qch = np.where(m["choice"] == 0, m["Q_left"], m["Q_right"])
    checks += [
        dict(check="Q_chosen == Q of the chosen side on the same row (max abs diff)", value=float(np.max(np.abs(qch - m["Q_chosen"]))), n=len(m)),
        dict(check="RPE_earned == earned - Q_chosen (max abs diff)", value=float(np.max(np.abs(m["earned"].astype(float) - m["Q_chosen"] - m["RPE_earned"]))), n=len(m)),
        dict(check="P_chosen == L_prob or R_prob of the chosen side (max abs diff)",
             value=float(np.nanmax(np.abs(np.where(m["choice"] == 0, m["L_prob"], m["R_prob"]) - m["P_chosen"]))), n=len(m)),
    ]
    cp = tr.dropna(subset=["Cprobstay", "p_other_next_model"])
    checks.append(dict(check="1 - Cprobstay == next responded trial's P(other side) (max abs diff)",
                       value=float(np.max(np.abs(1 - cp["Cprobstay"] - cp["p_other_next_model"]))), n=len(cp)))
    checks.append(dict(check="Cprobstay NaN when the next row is unanswered (share)",
                       value=float(tr.loc[~tr["next_trial_answered"], "Cprobstay"].isna().mean()),
                       n=int((~tr["next_trial_answered"]).sum())))
    checks.append(dict(check="Cprobstay present when the next row is answered (share)",
                       value=float(tr.loc[tr["next_trial_answered"] & tr["RPE_earned"].notna(), "Cprobstay"].notna().mean()),
                       n=int((tr["next_trial_answered"] & tr["RPE_earned"].notna()).sum())))
    # does Q of the next responded row move with this outcome? (sign of the update on the chosen side)
    nq = tr.groupby("ses_idx")[["Q_left", "Q_right"]].shift(-1)
    dq = np.where(tr["choice"] == 0, nq["Q_left"] - tr["Q_left"], nq["Q_right"] - tr["Q_right"])
    sel = np.isfinite(dq) & tr["RPE_earned"].notna().to_numpy()
    checks.append(dict(check="sign(next row's Q_chosen-side change) == sign(RPE_earned) (share)",
                       value=float((np.sign(dq[sel]) == np.sign(tr["RPE_earned"].to_numpy()[sel])).mean()), n=int(sel.sum())))
    out["model_and_bait_checks"] = pd.DataFrame(checks)

    # --- auto water, no-response trials, unexplained water
    au = at[at["auto_water"]]
    aw = w[w["kind"] == "auto"].merge(at[["ses_idx", "trial", "go_cue", "choice_lick_time", "animal_response"]],
                                       on=["ses_idx", "trial"])
    rows = [dict(measure="auto-water trials", n=len(au), sessions=au["ses_idx"].nunique(), mice=au["subject"].nunique(),
                 value=float((au["animal_response"] < 2).mean()), note="value = share answered"),
            dict(measure="auto water event - go cue (s), median", n=len(aw), sessions=aw["ses_idx"].nunique(),
                 mice=aw["subject"].nunique(), value=float((aw["time"] - aw["go_cue"]).median()), note=""),
            dict(measure="auto water event - choice lick (s), median, answered", n=int(aw["choice_lick_time"].notna().sum()),
                 sessions=aw["ses_idx"].nunique(), mice=aw["subject"].nunique(),
                 value=float((aw["time"] - aw["choice_lick_time"]).median()), note="negative: water before the choice"),
            dict(measure="auto water events on the left spout (share)", n=len(aw), sessions=aw["ses_idx"].nunique(),
                 mice=aw["subject"].nunique(), value=float((aw["spout"] == 0).mean()), note=""),
            dict(measure="auto water on both spouts on one trial", n=int(((au["left_reward_type"] == "manual")
                                                                        & (au["right_reward_type"] == "manual")).sum()),
                 sessions=np.nan, mice=np.nan, value=np.nan, note=""),
            dict(measure="next trial's auto water before the next go cue (responded trials)",
                 n=int(tr["next_auto_water_before_cue"].sum()), sessions=np.nan, mice=np.nan, value=np.nan, note="")]
    ign = at.sort_values(["ses_idx", "trial"]).copy()
    ign["next_ignored"] = ign.groupby("ses_idx")["animal_response"].shift(-1) == 2
    ign["has_next"] = ign.groupby("ses_idx")["animal_response"].shift(-1).notna()
    rows.append(dict(measure="unanswered trials", n=int((at["animal_response"] == 2).sum()), sessions=at["ses_idx"].nunique(),
                     mice=at["subject"].nunique(), value=float((at["animal_response"] == 2).mean()), note="value = share of all trials"))
    for g in ("failure", "success"):
        x = ign.merge(tr[["ses_idx", "trial", g]], on=["ses_idx", "trial"])
        x = x[x[g] & x["has_next"]]
        rows.append(dict(measure=f"after a {g}: next trial unanswered (share)", n=len(x), sessions=x["ses_idx"].nunique(),
                         mice=x["subject"].nunique(), value=float(x["next_ignored"].mean()), note=""))
    rows.append(dict(measure="trials with a raw lick between go cue and choice lick", n=int((at["raw_licks_cue_to_choice"] > 0).sum()),
                     sessions=np.nan, mice=np.nan, value=np.nan, note="the choice is the first lick after the cue"))
    for k, x in w.groupby("kind"):
        rows.append(dict(measure=f"water events: {k}", n=len(x), sessions=x["ses_idx"].nunique(), mice=x["subject"].nunique(),
                         value=np.nan, note=""))
    rows.append(dict(measure="unexplained water inside a responded trial's choice -> next-cue interval",
                     n=int(tr["water_unexplained_in_interval"].sum()), sessions=int((tr["water_unexplained_in_interval"] > 0).groupby(tr["ses_idx"]).any().sum()),
                     mice=np.nan, value=float(tr.loc[tr["failure"], "water_unexplained_in_interval"].sum()),
                     note="value = how many of them after a default failure"))
    out["auto_noresponse_water"] = pd.DataFrame(rows)
    # unexplained water: the nearest lick
    un = w[w["kind"] == "unexplained"].copy()
    near = []
    for ses, g in un.groupby("ses_idx"):
        l = lk[lk["ses_idx"] == ses]
        tl, sl = l["time"].to_numpy(), l["spout"].to_numpy()
        for _, r in g.iterrows():
            j = np.argmin(np.abs(tl - r["time"])) if len(tl) else None
            near.append(dict(ses_idx=ses, subject=r["subject"], time=r["time"], spout=r["spout"], trial=r["trial"],
                             nearest_lick_dt=r["time"] - tl[j] if j is not None else np.nan,
                             nearest_lick_same_spout=bool(sl[j] == r["spout"]) if j is not None else None))
    out["unexplained_water"] = pd.DataFrame(near)
    return out


# --------------------------------------------------------------------------------------
# section: lick QC
# --------------------------------------------------------------------------------------
def section_lick_qc(inputs: dict, s: Settings) -> Dict[str, pd.DataFrame]:
    """Lickometer checks before trusting spout identity."""
    lk, tr = inputs["licks"], inputs["trials"]
    out = {}
    lk = lk.sort_values(["ses_idx", "lick_idx"])
    g = lk.groupby("ses_idx")
    prev_sp = g["spout"].shift(1)
    dt = lk["dt_prev_any"]
    kind = np.where(prev_sp.isna(), None, np.where(prev_sp == lk["spout"], "same spout", "other spout"))
    edges = np.asarray(s.ili_bins_s)
    b = np.digitize(dt.to_numpy(), edges) - 1
    h = pd.DataFrame(dict(subject=lk["subject"], kind=kind, bin=b)).dropna()
    h = h[(h["bin"] >= 0) & (h["bin"] < len(edges) - 1)]
    hist = h.groupby(["subject", "kind", "bin"]).size().rename("n").reset_index()
    hist["lo_s"], hist["hi_s"] = edges[hist["bin"]], edges[hist["bin"] + 1]
    out["ili_hist"] = hist
    fixed = [0, 1e-3, 0.01, 0.04, 0.08, 0.1, 0.12, 0.25, 0.5, 1.0, np.inf]
    tab = pd.crosstab(pd.cut(dt, fixed, right=False), kind).reset_index()
    tab.columns = ["interval_s"] + list(tab.columns[1:])
    tab["interval_s"] = tab["interval_s"].astype(str)
    out["ili_table"] = tab

    # near-simultaneous pairs and intrusions per session
    ses = lk.groupby(["subject", "ses_idx"]).agg(licks=("time", "size"), right=("spout", "sum"),
                                                xtalk_sim=("xtalk_sim", "sum"), intrusion=("intrusion", "sum"),
                                                intrusion_strict=("intrusion_strict", "sum"),
                                                removed_40ms=("kept_40ms", lambda x: int((~x).sum()))).reset_index()
    ses["frac_right"] = ses["right"] / ses["licks"]
    same_dup = lk[(dt == 0) & (kind == "same spout")].groupby("ses_idx").size()
    cross_dup = lk[(dt == 0) & (kind == "other spout")].groupby("ses_idx").size()
    ses["dup_same_spout"] = ses["ses_idx"].map(same_dup).fillna(0).astype(int)
    ses["dup_cross_spout"] = ses["ses_idx"].map(cross_dup).fillna(0).astype(int)
    # busiest second (licks in any 1 s window, default stream)
    mx = {}
    for sid, x in lk[lk["kept_default"]].groupby("ses_idx"):
        t = np.sort(x["time"].to_numpy())
        mx[sid] = int((np.searchsorted(t, t + 1.0, "left") - np.arange(len(t))).max()) if len(t) else 0
    ses["max_licks_per_s"] = ses["ses_idx"].map(mx)
    ses["one_spout_silent"] = np.minimum(ses["frac_right"], 1 - ses["frac_right"]) < s.silent_spout_frac
    ses["implausible_rate"] = ses["max_licks_per_s"] > s.max_rate_hz
    ch = tr.groupby("ses_idx").agg(choice_unmatched=("choice_lick_time", lambda x: int(x.isna().sum())),
                                   choice_spout_mismatch=("choice_lick_spout", lambda x: 0))
    mism = tr[tr["choice_lick_spout"].notna() & (tr["choice_lick_spout"] != tr["choice"])].groupby("ses_idx").size()
    ses["choice_unmatched"] = ses["ses_idx"].map(ch["choice_unmatched"]).fillna(0).astype(int)
    ses["choice_spout_mismatch"] = ses["ses_idx"].map(mism).fillna(0).astype(int)
    out["session_qc"] = ses
    out["mouse_qc"] = ses.groupby("subject").agg(sessions=("ses_idx", "size"), licks=("licks", "sum"),
                                                 xtalk_sim=("xtalk_sim", "sum"), intrusion=("intrusion", "sum"),
                                                 removed_40ms=("removed_40ms", "sum")).reset_index() \
        .assign(xtalk_per_1000=lambda d: 1000 * d["xtalk_sim"] / d["licks"],
                intrusion_per_1000=lambda d: 1000 * d["intrusion"] / d["licks"])

    # what each rule does to other-spout licks inside responded intervals
    li = lk[lk["trial"].notna() & ~lk["is_choice_lick"]]
    oth = li[~li["same_spout"].astype(bool)]
    rows = []
    for nm, x in (("all intervals", oth), ("after a default failure", oth.merge(tr.loc[tr.failure, ["ses_idx", "trial"]])),
                  ("after a default success", oth.merge(tr.loc[tr.success, ["ses_idx", "trial"]]))):
        rows.append(dict(group=nm, other_spout_licks_raw=len(x), removed_by_40ms=int((~x["kept_40ms"]).sum()),
                         xtalk_sim=int((x["xtalk_sim"] & x["kept_40ms"]).sum()),
                         intrusion=int(x["intrusion"].sum()), intrusion_strict=int(x["intrusion_strict"].sum()),
                         kept_r40=int(x["kept_r40"].sum()), kept_default=int(x["kept_default"].sum()),
                         kept_strict=int(x["kept_strict"].sum())))
    out["rule_effect_licks"] = pd.DataFrame(rows)
    # trial level: does the rule change whether there is a first other-spout lick, or its time?
    rows = []
    for g_ in ("failure", "success"):
        x = tr[tr[g_]]
        for alt in ("r40", "strict"):
            a_, d_ = x[f"first_other_lat_{alt}"], x["first_other_lat"]
            rows.append(dict(group=g_, compared=f"default vs {alt}", trials=len(x),
                             with_lick_default=int(d_.notna().sum()), with_lick_alt=int(a_.notna().sum()),
                             only_default=int((d_.notna() & a_.isna()).sum()), only_alt=int((a_.notna() & d_.isna()).sum()),
                             both_time_differs=int((d_.notna() & a_.notna() & ((d_ - a_).abs() > 1e-9)).sum())))
    out["rule_effect_trials"] = pd.DataFrame(rows)

    # does the 40 ms rule remove a real first other-spout lick? raw first other-spout lick after a failure, removed
    rows = []
    first_raw = oth.sort_values("time").groupby(["ses_idx", "trial"]).head(1)
    fr = first_raw.merge(tr.loc[tr.failure, ["ses_idx", "trial"]])
    rem = fr[~fr["kept_40ms"]]
    # removed, and is another other-spout lick within one cycle after it (the removed one started a real run)?
    nxt_other = []
    for _, r in rem.iterrows():
        o2 = oth[(oth["ses_idx"] == r["ses_idx"]) & (oth["trial"] == r["trial"]) & (oth["time"] > r["time"])]
        nxt_other.append(o2["time"].min() - r["time"] if len(o2) else np.nan)
    rem = rem.assign(next_other_after_s=nxt_other)
    rows.append(dict(check="failures whose raw first other-spout lick is removed by the 40 ms rule", n=len(rem),
                     of=len(fr), note=f"median gap to the previous lick {1000 * rem['dt_prev_any'].median():.1f} ms; "
                                      f"followed by another other-spout lick within 0.25 s in {int((rem['next_other_after_s'] < 0.25).sum())}"))
    # spout assignment: near-simultaneous pairs where the context (neighbouring licks) matches the member dropped
    pr = _pair_context(lk)
    rows.append(dict(check="near-simultaneous cross-spout pairs (< 1 ms)", n=len(pr), of=np.nan,
                     note=f"earlier member left in {pr['first_spout'].eq(0).mean():.0%}"))
    rows.append(dict(check="  pairs whose neighbours (within 0.5 s) match the KEPT member only", n=int((pr.ctx_kept & ~pr.ctx_dropped).sum()),
                     of=len(pr), note=""))
    rows.append(dict(check="  pairs whose neighbours match the DROPPED member only (spout possibly mis-assigned)",
                     n=int((~pr.ctx_kept & pr.ctx_dropped).sum()), of=len(pr), note=""))
    rows.append(dict(check="  pairs at a choice lick", n=int(pr["at_choice"].sum()), of=len(pr), note="the choice lick is kept"))
    out["rule_checks"] = pd.DataFrame(rows)

    # the intrusion threshold: span of A-B-A (other spout between) vs A-A-A (same spout) in the r40 stream minus xtalk
    base = lk[lk["kept_40ms"] & ~lk["xtalk_sim"]].sort_values(["ses_idx", "time"])
    gb = base.groupby("ses_idx")
    p_sp, n_sp = gb["spout"].shift(1), gb["spout"].shift(-1)
    span = gb["time"].shift(-1) - gb["time"].shift(1)
    pat = np.where((p_sp != base["spout"]) & (n_sp != base["spout"]), "A-B-A (between two other-spout licks)",
                   np.where((p_sp == base["spout"]) & (n_sp == base["spout"]), "A-A-A (same spout)", "other"))
    sb = [0, 0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.5, 0.7, 1.0, np.inf]
    sp_tab = pd.crosstab(pd.cut(span, sb, right=False), pat).reset_index()
    sp_tab.columns = ["span_s"] + list(sp_tab.columns[1:])
    sp_tab["span_s"] = sp_tab["span_s"].astype(str)
    out["intrusion_span"] = sp_tab
    out["span_values"] = pd.DataFrame(dict(span=span.to_numpy(), pattern=pat))
    out["span_values"] = out["span_values"][(out["span_values"]["pattern"] != "other") & (out["span_values"]["span"] < 1.0)]
    return out


def _pair_context(lk: pd.DataFrame) -> pd.DataFrame:
    """Near-simultaneous cross-spout pairs: which member the neighbouring licks (within 0.5 s, outside the pair)
    are on, and which member the default rule keeps."""
    rows = []
    for ses, l in lk.groupby("ses_idx"):
        t, sp, xt, ch = l["time"].to_numpy(), l["spout"].to_numpy(), l["xtalk_sim"].to_numpy(), l["is_choice_lick"].to_numpy()
        for i in np.where(xt)[0]:
            # the pair partner: the adjacent lick on the other spout within 1 ms
            j = i - 1 if i > 0 and abs(t[i] - t[i - 1]) < 1e-3 and sp[i - 1] != sp[i] else i + 1
            a_, b_ = min(i, j), max(i, j)
            kept, dropped = sp[j], sp[i]
            nb = []
            if a_ - 1 >= 0 and t[a_] - t[a_ - 1] < 0.5:
                nb.append(sp[a_ - 1])
            if b_ + 1 < len(t) and t[b_ + 1] - t[b_] < 0.5:
                nb.append(sp[b_ + 1])
            rows.append(dict(ses_idx=ses, first_spout=sp[a_], ctx_kept=kept in nb, ctx_dropped=dropped in nb,
                             at_choice=bool(ch[a_] or ch[b_])))
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------------------
# section: events
# --------------------------------------------------------------------------------------
def section_events(inputs: dict, s: Settings) -> Dict[str, pd.DataFrame]:
    """Counts and the raw first-other-spout-lick distributions after unrewarded and rewarded choices."""
    tr = inputs["trials"]
    out = {"counts": inputs["counts"]}
    rows = []
    for g in ("failure", "success"):
        x = tr[tr[g] & ~tr["last_trial"]]
        rows.append(dict(group=g, subject="all", trials=len(x), with_other_lick=int(x["first_other_lat"].notna().sum()),
                         share=float(x["first_other_lat"].notna().mean()), **{f"lat_{k}": v for k, v in
                                                                             _q(x["first_other_lat"]).items() if k != "n"}))
        for m, y in x.groupby("subject"):
            rows.append(dict(group=g, subject=m, trials=len(y), with_other_lick=int(y["first_other_lat"].notna().sum()),
                             share=float(y["first_other_lat"].notna().mean()), **{f"lat_{k}": v for k, v in
                                                                                 _q(y["first_other_lat"]).items() if k != "n"}))
    out["first_other_summary"] = pd.DataFrame(rows)
    per_ses = tr[(tr["failure"] | tr["success"]) & ~tr["last_trial"]].groupby(["subject", "ses_idx", "success"]) \
        .agg(trials=("trial", "size"), with_other=("first_other_lat", lambda x: int(x.notna().sum()))).reset_index()
    per_ses["share"] = per_ses["with_other"] / per_ses["trials"]
    out["first_other_session"] = per_ses
    f = tr[tr["regret"]]
    out["regret_period"] = f.groupby("first_other_period").size().rename("n").reset_index() \
        .assign(share=lambda d: d["n"] / d["n"].sum())
    return out


# --------------------------------------------------------------------------------------
# plots (one panel each; ax=None makes a figure)
# --------------------------------------------------------------------------------------

def plot_water_delay(tables: dict, ax=None):
    """Earned water after the choice lick, per session variant (log ms)."""
    ax = _ax(ax)
    inp = tables["_inputs"]
    w, tr = inp["water"], inp["trials"]
    ew = w[w["kind"] == "earned"].merge(tr[["ses_idx", "trial", "choice_lick_time", "reward_delay_type"]], on=["ses_idx", "trial"])
    d = (ew["time"] - ew["choice_lick_time"]) * 1000
    bins = np.logspace(-0.5, 4, 60)
    for g, c in (("immediate", "#333333"), ("delay_0_1s", "#E69F00"), ("delay_1_8s", "#CC79A7")):
        x = d[ew["reward_delay_type"] == g]
        ax.hist(x.clip(bins[0], bins[-1]), bins, histtype="step", lw=1.5, color=c,
                label=f"{g} ({ew.loc[ew.reward_delay_type == g, 'ses_idx'].nunique()} sessions, n={len(x)})")
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlabel("earned water event after the choice lick (ms)"); ax.set_ylabel("water events")
    ax.set_title("Water comes ~2 ms after the choice lick\n(except in 13 reward-delay sessions)", fontsize=9)
    ax.legend(fontsize=6, frameon=False)
    return ax


def plot_censor(tables: dict, ax=None):
    """Choice lick to next go cue, failures vs successes."""
    ax = _ax(ax)
    tr = tables["_inputs"]["trials"]
    bins = np.arange(4, 40.5, 0.5)
    for g in ("failure", "success"):
        x = tr.loc[tr[g] & ~tr["last_trial"], "censor_s"]
        ax.hist(x.clip(upper=bins[-1]), bins, histtype="step", lw=1.5, color=COLOR[g], density=True,
                label=f"{g} (n={len(x)}, median {x.median():.1f} s)")
    ax.set_xlabel("choice lick to next go cue (s; last bin = 40 s or more)"); ax.set_ylabel("density")
    ax.set_title("Time available for a regret lick\n(3 s consumption + ITI + 1 s delay, or longer)", fontsize=9)
    ax.legend(fontsize=7, frameon=False)
    return ax


def plot_postponement(tables: dict, ax=None):
    """Postponement of the next go cue by the number of licks that fell in a delay window (failures)."""
    ax = _ax(ax)
    tr = tables["_inputs"]["trials"]
    x = tr[tr["failure"] & ~tr["last_trial"]]
    k = x["next_delay_resets"].clip(upper=5).astype(int)
    data = [x.loc[k == i, "cue_postponed_s"].to_numpy() for i in range(6)]
    ax.boxplot(data, positions=range(6), widths=0.6, showfliers=False, medianprops=dict(color="#333333"))
    ax.set_xticks(range(6)); ax.set_xticklabels(["0", "1", "2", "3", "4", "5+"])
    top = ax.get_ylim()[1]
    for i, dd in enumerate(data):
        ax.text(i, top * 0.99, f"n={len(dd)}", ha="center", va="top", fontsize=6)
    ax.set_xlabel("licks in a delay window (each restarts the ITI)"); ax.set_ylabel("next go cue postponed (s)")
    ax.set_title("Licking in the delay window postpones the cue\n(after failures; ITI licks do not)", fontsize=9)
    return ax


def plot_ili(tables: dict, ax=None):
    """Inter-lick intervals, same vs other spout (raw stream, all sessions), log time from 10 us."""
    ax = _ax(ax)
    h = tables["lick_qc/ili_hist"].groupby(["kind", "bin", "lo_s", "hi_s"])["n"].sum().reset_index()
    for k, c in (("same spout", COLOR["chosen"]), ("other spout", COLOR["other"])):
        x = h[h["kind"] == k]
        ax.step(np.r_[x["lo_s"], x["hi_s"].iloc[-1:]], np.r_[x["n"], x["n"].iloc[-1:]], where="post", color=c, lw=1.5,
                label=f"previous lick on the {k} (n={int(x['n'].sum())})")
    for v, lab in ((1e-3, "1 ms"), (0.04, "40 ms")):
        ax.axvline(v, color="#999999", lw=0.8, ls="--"); ax.text(v * 1.1, 3, lab, fontsize=6, rotation=90, va="bottom")
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlabel("interval to the previous lick (s)"); ax.set_ylabel("licks per bin")
    ax.set_title("Inter-lick intervals: cross-spout pairs < 1 ms are one contact", fontsize=9)
    ax.legend(fontsize=6, frameon=False, loc="upper left")
    return ax


def plot_span(tables: dict, ax=None):
    """Span between the neighbours of a lick: between two other-spout licks vs inside a same-spout train."""
    ax = _ax(ax)
    sv = tables["lick_qc/span_values"]
    bins = np.arange(0, 1.0001, 0.02)
    for p, c in (("A-A-A (same spout)", COLOR["chosen"]), ("A-B-A (between two other-spout licks)", COLOR["other"])):
        x = sv.loc[sv["pattern"] == p, "span"]
        ax.hist(x, bins, histtype="step", lw=1.5, color=c, density=True, label=f"{p}, n={len(x)}")
    ax.legend(fontsize=6, frameon=False, loc="upper right")
    ax.axvline(0.25, color="#333333", ls="--", lw=0.8); ax.text(0.25, ax.get_ylim()[1] * 0.6, "default 0.25 s ", fontsize=6, ha="right")
    ax.axvline(0.40, color="#999999", ls=":", lw=0.8); ax.text(0.40, ax.get_ylim()[1] * 0.5, " strict 0.40 s", fontsize=6)
    ax.set_xlabel("previous to next lick around a lick (s)"); ax.set_ylabel("density")
    ax.set_title("A contact inside one lick cycle of the other\nspout's train is not a separate lick", fontsize=9)
    return ax


def plot_rule_effect(tables: dict, ax=None):
    """Failures with an other-spout lick under each rule, and other-spout licks after failures."""
    ax = _ax(ax)
    tr = tables["_inputs"]["trials"]
    f = tr[tr["failure"]]
    vals = [f["first_other_lat_r40"].notna().sum(), f["first_other_lat"].notna().sum(), f["first_other_lat_strict"].notna().sum()]
    ax.bar(range(3), vals, color=COLOR["rule"], width=0.6)
    for i, v in enumerate(vals):
        ax.text(i, v, f"{v}\n({v / len(f):.1%})", ha="center", va="bottom", fontsize=7)
    ax.set_xticks(range(3)); ax.set_xticklabels(["r40\n(shared 40 ms)", "default\n(+ cross-talk)", "strict\n(span 0.4 s)"], fontsize=7)
    ax.set_ylabel("failures with an other-spout lick"); ax.set_ylim(0, max(vals) * 1.2)
    ax.set_title(f"Effect of the identity rule (n={len(f)} failures)", fontsize=9)
    return ax


def plot_raster(tables: dict, ses_idx: str, group: str = "failure", ax=None, settings: Settings = Settings()):
    """Kept licks (default rule) around each choice of one session, sorted by the first other-spout latency."""
    ax = _ax(ax, (3.2, 4))
    inp = tables["_inputs"]
    tr = inp["trials"]
    lk = inp["licks"]
    x = tr[(tr["ses_idx"] == ses_idx) & tr[group] & ~tr["last_trial"]].copy()
    x["key"] = x["first_other_lat"].fillna(np.inf)
    x = x.sort_values(["key", "censor_s"]).reset_index(drop=True)
    l = lk[(lk["ses_idx"] == ses_idx) & lk["kept_default"]]
    lt, ls = l["time"].to_numpy(), l["spout"].to_numpy()
    a, b = settings.raster_window_s
    for i, r in x.iterrows():
        t0 = r["choice_lick_time"]
        m = (lt >= t0 + a) & (lt < min(t0 + b, r["next_cue"]))         # licks up to the next go cue only
        tt, ss = lt[m] - t0, ls[m]
        ax.scatter(tt[ss == r["choice"]], np.full((ss == r["choice"]).sum(), i), s=1.2, color=COLOR["chosen"], lw=0)
        ax.scatter(tt[ss != r["choice"]], np.full((ss != r["choice"]).sum(), i), s=2.5, color=COLOR["other"], lw=0)
        ax.plot([r["censor_s"]] * 2, [i - 0.5, i + 0.5], color=COLOR["cue"], lw=0.8)
    ax.axvline(0, color="#999999", lw=0.6)
    ax.set_xlim(a, b); ax.set_ylim(len(x) - 0.5, -0.5)
    ax.set_xlabel("s from the choice lick"); ax.set_ylabel(f"{group} trials (sorted)")
    ax.set_title(f"{ses_idx}\nafter a {group}: n={len(x)}, {x['first_other_lat'].notna().mean():.0%} with an other-spout lick",
                 fontsize=7)
    return ax


def plot_latency_hist(tables: dict, ax=None, log: bool = True, settings: Settings = Settings()):
    """First other-spout lick latency from the choice lick, failures vs successes (trials with one)."""
    ax = _ax(ax)
    tr = tables["_inputs"]["trials"]
    bins = np.asarray(settings.latency_bins_s) if log else np.arange(0, 20.01, 0.25)
    for g in ("failure", "success"):
        x = tr.loc[tr[g], "first_other_lat"].dropna()
        ax.hist(x, bins, histtype="step", lw=1.5, color=COLOR[g],
                label=f"after a {g}: {len(x)} of {int(tr[g].sum())} trials")
    if log:
        ax.set_xscale("log")
    ax.set_xlabel("first other-spout lick after the choice lick (s)"); ax.set_ylabel("trials per bin")
    ax.set_title("First other-spout lick latency" + (" (log time)" if log else " (0-20 s)"), fontsize=9)
    ax.legend(fontsize=7, frameon=False)
    return ax


def plot_share_by_mouse(tables: dict, ax=None):
    """Share of trials with an other-spout lick before the next cue, per mouse, failures vs successes."""
    ax = _ax(ax)
    d = tables["events/first_other_summary"]
    d = d[d["subject"] != "all"].pivot(index="subject", columns="group", values="share")
    for _, r in d.iterrows():
        ax.plot([0, 1], [r["success"], r["failure"]], color="#bbbbbb", lw=0.8, zorder=1)
    ax.scatter(np.zeros(len(d)), d["success"], color=COLOR["success"], s=18, zorder=2)
    ax.scatter(np.ones(len(d)), d["failure"], color=COLOR["failure"], s=18, zorder=2)
    ax.set_xticks([0, 1]); ax.set_xticklabels(["after success", "after failure"]); ax.set_xlim(-0.4, 1.4)
    ax.set_ylabel("share of trials with an other-spout\nlick before the next go cue")
    hi = int((d["failure"] > d["success"]).sum())
    ax.set_title(f"Per mouse (n={len(d)}; failure > success in {hi})", fontsize=9)
    return ax


def plot_latency_by_mouse(tables: dict, ax=None):
    """Median first other-spout latency per mouse (trials with one), failures vs successes."""
    ax = _ax(ax)
    d = tables["events/first_other_summary"]
    d = d[d["subject"] != "all"].pivot(index="subject", columns="group", values="lat_p50")
    for _, r in d.iterrows():
        ax.plot([0, 1], [r["success"], r["failure"]], color="#bbbbbb", lw=0.8, zorder=1)
    ax.scatter(np.zeros(len(d)), d["success"], color=COLOR["success"], s=18, zorder=2)
    ax.scatter(np.ones(len(d)), d["failure"], color=COLOR["failure"], s=18, zorder=2)
    ax.set_yscale("log"); ax.set_xticks([0, 1]); ax.set_xticklabels(["after success", "after failure"]); ax.set_xlim(-0.4, 1.4)
    ax.set_ylabel("median latency of the first\nother-spout lick (s, trials with one)")
    ax.set_title(f"Per mouse (n={len(d)})", fontsize=9)
    return ax


def example_sessions(tables: dict, settings: Settings = Settings()) -> list:
    """The session with the most default failures of each of ``example_mice`` mice (largest first, immediate)."""
    tr = tables["_inputs"]["trials"]
    n = tr[tr["failure"]].groupby(["subject", "ses_idx"]).size().reset_index(name="n")
    best = n.sort_values("n", ascending=False).drop_duplicates("subject")
    return best["ses_idx"].head(settings.example_mice).tolist()


# ======================================================================================
# PHASE 2, SECTION spout_identity (supporting)
# ======================================================================================
def _date(ses_idx: str) -> str:
    return str(ses_idx).split("_", 1)[1] if "_" in str(ses_idx) else ""


def _channel_table(trials: pd.DataFrame, licks: pd.DataFrame, rows: pd.Series, s: SpoutIdentitySettings) -> pd.DataFrame:
    """Per session: kept licks (identity ``s.rule``, choice lick not counted) in [0, window_s) after the choice lick of
    the ``rows`` trials, as a 2 x 2 of the chosen side (L / R) by the lick channel (L / R): counts, the share of each
    side's licks on each channel, and the share of trials with a lick on the channel not chosen."""
    m = (licks[f"kept_{s.rule}"].to_numpy(bool) & ~licks["is_choice_lick"].to_numpy(bool)
         & licks["trial"].notna().to_numpy() & (licks["t_from_choice"].to_numpy(float) >= 0)
         & (licks["t_from_choice"].to_numpy(float) < s.window_s))
    lk = licks.loc[m, ["ses_idx", "trial", "spout"]].astype({"trial": "int64"})
    tr = trials.loc[rows.to_numpy(bool), ["subject", "ses_idx", "trial", "choice"]].astype({"trial": "int64"})
    x = lk.merge(tr, on=["ses_idx", "trial"])
    cnt = x.groupby(["ses_idx", "choice", "spout"]).size().unstack(["choice", "spout"], fill_value=0)
    out = pd.DataFrame(index=tr["ses_idx"].unique())
    for c, cn in ((0, "L"), (1, "R")):
        for sp, sn in ((0, "L"), (1, "R")):
            out[f"chose{cn}_lick{sn}"] = cnt[(c, sp)] if (c, sp) in cnt.columns else 0
        tot = out[f"chose{cn}_lickL"] + out[f"chose{cn}_lickR"]
        for sn in ("L", "R"):
            out[f"chose{cn}_share_lick{sn}"] = out[f"chose{cn}_lick{sn}"] / tot.where(tot > 0)
    out = out.fillna({c: 0 for c in out.columns if "share" not in c})
    n_other = out["choseL_lickR"] + out["choseR_lickL"]
    n_all = n_other + out["choseL_lickL"] + out["choseR_lickR"]
    out["other_channel_share"] = n_other / n_all.where(n_all > 0)
    x["other"] = x["spout"] != x["choice"]
    per_trial = x.groupby(["ses_idx", "trial"])["other"].any()
    n_tr = tr.groupby("ses_idx").size()
    out["n_trials"] = n_tr.reindex(out.index).fillna(0).astype(int)
    out["trials_with_other_channel_lick"] = per_trial.groupby(level=0).sum().reindex(out.index).fillna(0).astype(int)
    out["share_trials_other_channel"] = out["trials_with_other_channel_lick"] / out["n_trials"].where(out["n_trials"] > 0)
    out.index.name = "ses_idx"
    return out.reset_index()


def section_spout_identity(inputs: dict, settings: Settings) -> Dict[str, pd.DataFrame]:
    """Per-session evidence on spout identity, every session one row; the suspect sessions beside their neighbours.

    Measures: (i) choices (``animal_response``) per side, earned rewards per side, water-valve events per side and
    the share of earned-water events whose valve is the chosen side; (ii) rewarded trials: kept licks in
    [0, ``window_s``) after the choice lick by chosen side x lick channel; (iii) the channel of the first raw lick at or
    after the go cue against the choice column; (iv) the 2 x 2 of (ii) for unrewarded trials. Rewarded = earned water,
    not an auto-water trial; unrewarded = no water delivered, not auto water.
    """
    s = settings.identity
    tr, lk, w = inputs["trials"], inputs["licks"], inputs["water"]
    sus = rev.suspect_spout_sessions(tr)
    ses = tr.groupby(["subject", "ses_idx"]).agg(
        n_answered=("trial", "size"), choice_left=("choice", lambda x: int((x == 0).sum())),
        choice_right=("choice", lambda x: int((x == 1).sum())), reward_delay_type=("reward_delay_type", "first"),
        session_ordinal=("session_ordinal", "first")).reset_index()
    ses["date"] = ses["ses_idx"].map(_date)
    earned = tr["earned"].astype(bool) & ~tr["auto_water"].astype(bool)
    e = tr[earned].groupby("ses_idx")["choice"].agg(earned_left=lambda x: int((x == 0).sum()),
                                                     earned_right=lambda x: int((x == 1).sum()))
    ses = ses.merge(e.reset_index(), on="ses_idx", how="left")
    vc = w.groupby(["ses_idx", "kind", "spout"]).size().unstack(["kind", "spout"], fill_value=0)
    for kind in ("earned", "auto", "unexplained"):
        for sp, sn in ((0, "left"), (1, "right")):
            ses[f"valve_{kind}_{sn}"] = ses["ses_idx"].map(vc[(kind, sp)] if (kind, sp) in vc.columns else {}).fillna(0).astype(int)
    ew = w[w["kind"] == "earned"].dropna(subset=["trial"]).astype({"trial": "int64"}) \
        .merge(tr[["ses_idx", "trial", "choice"]].astype({"trial": "int64"}), on=["ses_idx", "trial"])
    ses["valve_matches_choice"] = ses["ses_idx"].map((ew["spout"] == ew["choice"]).groupby(ew["ses_idx"]).mean())
    # (iii) the first raw lick at or after the go cue (minus a 5 ms tolerance)
    agree = {}
    for sid, g in tr.groupby("ses_idx"):
        l = lk[lk["ses_idx"] == sid].sort_values("time")
        t, sp = l["time"].to_numpy(), l["spout"].to_numpy()
        j = np.searchsorted(t, g["go_cue"].to_numpy(float) - s.first_lick_tol_s, "left")
        ok = j < len(t)
        agree[sid] = (float(np.mean(sp[j[ok]] == g["choice"].to_numpy()[ok])) if ok.any() else np.nan, int(ok.sum()))
    ses["first_lick_matches_choice"] = ses["ses_idx"].map({k: v[0] for k, v in agree.items()})
    ses["first_lick_n"] = ses["ses_idx"].map({k: v[1] for k, v in agree.items()})
    # (ii) and (iv)
    unrew = ~tr["rewarded"].astype(bool) & ~tr["auto_water"].astype(bool)
    for label, rows in (("rewarded", earned), ("unrewarded", unrew)):
        c = _channel_table(tr, lk, rows, s).set_index("ses_idx")
        c.columns = [f"{label}_{k}" for k in c.columns]
        ses = ses.merge(c.reset_index(), on="ses_idx", how="left")
    ses = ses.merge(sus[["ses_idx", "share_other_within", "suspect"]], on="ses_idx", how="left")
    ses["suspect"] = ses["suspect"].fillna(False).astype(bool)
    ses = ses.sort_values(["subject", "session_ordinal"]).reset_index(drop=True)
    # rankings: the most suspicious first on each measure
    measures = {"rewarded_other_channel_share": False, "unrewarded_other_channel_share": False,
                "rewarded_share_trials_other_channel": False, "share_other_within": False,
                "first_lick_matches_choice": True, "valve_matches_choice": True}
    rank_rows = []
    for meas, ascending in measures.items():
        r = ses.dropna(subset=[meas]).sort_values(meas, ascending=ascending).reset_index(drop=True)
        for i, row in r.head(s.top_n).iterrows():
            rank_rows.append(dict(measure=meas, rank=i + 1, subject=row["subject"], ses_idx=row["ses_idx"],
                                  value=row[meas], suspect=row["suspect"], n_sessions_ranked=len(r)))
        ses[f"rank_{meas}"] = ses[meas].rank(ascending=ascending, method="min")
    # neighbours of each suspect session (same mouse)
    nb = []
    for _, r in ses[ses["suspect"]].iterrows():
        m = ses[ses["subject"] == r["subject"]].reset_index(drop=True)
        i = int(np.where(m["ses_idx"] == r["ses_idx"])[0][0])
        for j in range(max(0, i - s.neighbours), min(len(m), i + s.neighbours + 1)):
            nb.append(m.iloc[j].to_dict())
    neighbours = pd.DataFrame(nb).drop_duplicates("ses_idx").sort_values("session_ordinal") if nb else pd.DataFrame()
    counts = pd.DataFrame([dict(step="sessions in the event table", sessions=len(ses), mice=ses["subject"].nunique()),
                           dict(step="suspect under the default rule", sessions=int(ses["suspect"].sum()),
                                mice=ses.loc[ses["suspect"], "subject"].nunique())])
    return dict(sessions=ses, ranking=pd.DataFrame(rank_rows), neighbours=neighbours, counts=counts)


def spout_identity_text(tables: dict) -> str:
    """Plain-words evidence for each suspect session (``suspect_evidence.md``), from the section's tables."""
    ses = tables["spout_identity/sessions"]
    others = ses[~ses["suspect"]]
    lines = ["# Spout identity: evidence per suspect session", "",
             "Generated by `analysis/regret_licks.py`, section `spout_identity`. Licks: kept licks (default identity "
             "rule), choice lick not counted, 0-1 s after the choice lick. Rewarded = earned water, not auto water. "
             "Full table: `sessions.csv`; top 10 per measure: `ranking.csv`; the suspect sessions next to their "
             "neighbours: `neighbours.csv`.", ""]
    for _, r in ses[ses["suspect"]].iterrows():
        lines += [f"## {r['ses_idx']}", "",
                  f"- Choice column: {r['choice_left']} left, {r['choice_right']} right of {r['n_answered']} answered; "
                  f"earned rewards {r['earned_left']:.0f} left, {r['earned_right']:.0f} right.",
                  f"- Valves: earned water {r['valve_earned_left']} left, {r['valve_earned_right']} right; the valve is the "
                  f"chosen side in {100 * r['valve_matches_choice']:.1f} % of earned-water events (other sessions: "
                  f"min {100 * others['valve_matches_choice'].min():.1f} %).",
                  f"- First lick after the go cue on the chosen channel: {100 * r['first_lick_matches_choice']:.1f} % "
                  f"(other sessions: min {100 * others['first_lick_matches_choice'].min():.1f} %, median "
                  f"{100 * others['first_lick_matches_choice'].median():.1f} %).",
                  f"- Rewarded trials, licks 0-1 s after the choice: after a LEFT choice {100 * r['rewarded_choseL_share_lickR']:.1f} % "
                  f"of licks on the right channel; after a RIGHT choice {100 * r['rewarded_choseR_share_lickL']:.1f} % on the "
                  f"left channel; {100 * r['rewarded_share_trials_other_channel']:.1f} % of {r['rewarded_n_trials']:.0f} "
                  f"rewarded trials have a lick on the channel not chosen (other sessions: max "
                  f"{100 * others['rewarded_share_trials_other_channel'].max():.1f} %, median "
                  f"{100 * others['rewarded_share_trials_other_channel'].median():.1f} %).",
                  f"- Unrewarded trials: after a left choice {100 * r['unrewarded_choseL_share_lickR']:.1f} % of licks on "
                  f"the right channel, after a right choice {100 * r['unrewarded_choseR_share_lickL']:.1f} % on the left; "
                  f"{100 * r['unrewarded_share_trials_other_channel']:.1f} % of {r['unrewarded_n_trials']:.0f} trials with "
                  f"an other-channel lick (other sessions: max {100 * others['unrewarded_share_trials_other_channel'].max():.1f} %).",
                  ""]
    rk = tables["spout_identity/ranking"]
    lines += ["## Does any other session come close?", ""]
    for meas, g in rk.groupby("measure", sort=False):
        top = g[~g["suspect"]].head(1)
        if len(top):
            t = top.iloc[0]
            lines.append(f"- `{meas}`: the most extreme non-suspect session is {t['ses_idx']} (rank {int(t['rank'])}, "
                         f"value {t['value']:.3f}).")
    return "\n".join(lines) + "\n"


def plot_spout_identity(tables: dict, ax=None):
    """Share of rewarded trials with a lick on the channel not chosen (0-1 s) per session, sessions in order per mouse;
    suspect sessions marked."""
    ax = _ax(ax, (10, 3.5))
    ses = tables["spout_identity/sessions"].reset_index(drop=True)
    x = np.arange(len(ses))
    y = ses["rewarded_share_trials_other_channel"]
    ax.scatter(x[~ses["suspect"]], y[~ses["suspect"]], s=8, color=COLOR["failure"], label="sessions")
    ax.scatter(x[ses["suspect"]], y[ses["suspect"]], s=30, color="#D55E00", label="suspect (rule: > 50 %)")
    for _, (i, sid) in enumerate(zip(x[ses["suspect"]], ses.loc[ses["suspect"], "ses_idx"])):
        ax.annotate(sid, (i, y[i]), fontsize=6, xytext=(4, -10), textcoords="offset points")
    b = np.where(ses["subject"].to_numpy()[1:] != ses["subject"].to_numpy()[:-1])[0]
    for bb in b:
        ax.axvline(bb + 0.5, color="#dddddd", lw=0.6)
    ax.set_xlabel("session (grouped by mouse, in session order)")
    ax.set_ylabel("rewarded trials with a lick on the\nchannel not chosen, 0-1 s (share)")
    ax.set_title(f"Spout identity per session ({len(ses)} sessions, {ses['subject'].nunique()} mice)", fontsize=9)
    ax.legend(fontsize=7, frameon=False)
    return ax


# ======================================================================================
# PHASE 2, SECTION single_contact (supporting)
# ======================================================================================
def single_contact_frame(trials: pd.DataFrame, licks: pd.DataFrame, settings: Settings) -> tuple:
    """Failure and success trials with the first other-spout lick (default definition) and its neighbours
    (:func:`sequence_frame` of section ``sequence``), the kind of the lick (``run``: the two-or-more definition
    ``min_other_licks=2`` finds the same lick; ``single``: otherwise) and its position in the chosen-spout train."""
    sc = settings.single
    bs = dataclasses.replace(settings.behavior, early_boundary_s=sc.early_max_s, boundary_from_data=False)
    df, st = sequence_frame(trials, licks, bs)
    d2 = rev.first_other_lick(trials, licks, dataclasses.replace(bs.definition, name="min2", min_other_licks=2,
                                                                  run_window_s=sc.run_window_s))
    t2 = d2["event_time"].to_numpy()[_trial_rows(trials, df)]
    df["kind"] = np.where(~df["has_event"], None,
                          np.where(np.abs(df["event_time"].to_numpy(float) - t2) < 1e-9, "run", "single"))
    gp, gn = df["gap_prev_s"].to_numpy(float), df["gap_next_s"].to_numpy(float)
    pc = (df["prev_spout"].to_numpy() == "C") & (gp < sc.train_gap_s)
    nc = (df["next_spout"].to_numpy() == "C") & (gn < sc.train_gap_s)
    df["train_position"] = np.select([pc & nc, pc & ~nc, ~pc], ["inside a chosen train", "ends the chosen train",
                                                               "after a pause (> 0.25 s)"], None)
    df["follow"] = np.select([df["next_spout"].to_numpy() == "C", df["next_spout"].to_numpy() == "O"],
                             ["back to the chosen spout", "another other-spout lick"], "nothing before the cue")
    df["early"] = df["has_event"] & (df["event_lat"] < sc.early_max_s)
    # ordinary chosen -> chosen interval, consumption period, inside a train, before any other-spout lick
    cc = st[(st["spout_rel"] == "C") & (st["prev_spout"] == "C") & ~st["is_choice"] & ~st["after_event"]
            & (st["period"] == "consumption") & (st["gap_prev_s"] < sc.ili_max_s)]
    return df, cc


def section_single_contact(inputs: dict, settings: Settings) -> Dict[str, pd.DataFrame]:
    """Single early other-spout contacts against runs of two or more: timing relative to the lick cycle, what follows,
    position in the chosen-spout train, and P(switch next) by kind (failures, and successes as the control).

    The lick table has no contact duration (the lickometer gives one time per contact), so the evidence is timing only.
    """
    sc = settings.single
    df, cc = single_contact_frame(inputs["trials"], inputs["licks"], settings)
    cyc = cc.groupby("subject")["gap_prev_s"].agg(cycle_s="median", n_intervals="size")
    ev = df[df["early"]].copy()
    ev["cycle_s"] = ev["subject"].map(cyc["cycle_s"])
    ev["gap_over_cycle"] = ev["gap_prev_s"] / ev["cycle_s"]
    ev["within_cycle"] = (ev["gap_over_cycle"] - 1).abs() <= sc.cycle_tol
    counts = _counts_rows(df, "failure / success trials (default trial sets)") + \
        _counts_rows(ev, f"with an early (< {sc.early_max_s:g} s) first other-spout lick")
    for (g, k), x in ev.groupby(["group", "kind"]):
        counts.append(dict(step=f"early, kind {k}", group=g, mice=x["subject"].nunique(),
                           sessions=x["ses_idx"].nunique(), trials=len(x)))
    # (i) interval from the preceding chosen-spout lick
    gm = ev.groupby(["group", "kind", "subject"]).agg(
        n=("gap_prev_s", "size"), gap_median_s=("gap_prev_s", "median"), cycle_s=("cycle_s", "first"),
        share_within_cycle=("within_cycle", "mean"), share_shorter=("gap_over_cycle", lambda v: float((v < 1 - sc.cycle_tol).mean())),
        share_longer=("gap_over_cycle", lambda v: float((v > 1 + sc.cycle_tol).mean()))).reset_index()
    gp = ev.groupby(["group", "kind"]).agg(
        n=("gap_prev_s", "size"), mice=("subject", "nunique"), gap_median_s=("gap_prev_s", "median"),
        share_within_cycle=("within_cycle", "mean")).reset_index()
    ordinary = cyc.reset_index().assign(ordinary_p25=cc.groupby("subject")["gap_prev_s"].quantile(.25).to_numpy(),
                                        ordinary_p75=cc.groupby("subject")["gap_prev_s"].quantile(.75).to_numpy())
    edges = np.round(np.arange(0, 1.0001, 0.02), 3)
    hist = []
    for (g, k), x in ev.groupby(["group", "kind"]):
        h = np.histogram(x["gap_prev_s"].clip(upper=edges[-1] - 1e-9), edges)[0]
        hist.append(pd.DataFrame(dict(group=g, what=f"chosen lick -> {k} other-spout contact", lo=edges[:-1],
                                      hi=edges[1:], n=h, frac=h / max(h.sum(), 1))))
    h = np.histogram(cc["gap_prev_s"], edges)[0]
    hist.append(pd.DataFrame(dict(group="all", what="chosen -> chosen (consumption, in a train)", lo=edges[:-1],
                                  hi=edges[1:], n=h, frac=h / max(h.sum(), 1))))
    hist = pd.concat(hist, ignore_index=True)
    # (ii) what follows, (iii) position in the train: per mouse shares, mean over mice, pooled
    share_rows = []
    for col in ("follow", "train_position"):
        c = ev.groupby(["group", "kind", "subject", col]).size().rename("n").reset_index()
        tot = c.groupby(["group", "kind", "subject"])["n"].transform("sum")
        c["share"] = c["n"] / tot
        full = c.pivot_table(index=["group", "kind", "subject"], columns=col, values="share", fill_value=0) \
            .reset_index().melt(id_vars=["group", "kind", "subject"], var_name="level", value_name="share")
        summ = full.groupby(["group", "kind", "level"]).agg(share_mouse_mean=("share", "mean"),
                                                            n_mice=("share", "size")).reset_index()
        pooled = ev.groupby(["group", "kind"])[col].value_counts(normalize=True).rename("share_pooled").reset_index() \
            .rename(columns={col: "level"})
        nn = ev.groupby(["group", "kind"])[col].value_counts().rename("n").reset_index().rename(columns={col: "level"})
        share_rows.append(summ.merge(pooled, on=["group", "kind", "level"], how="outer")
                          .merge(nn, on=["group", "kind", "level"], how="outer").assign(measure=col))
    shares = pd.concat(share_rows, ignore_index=True)
    back = ev[ev["follow"] == "back to the chosen spout"].groupby(["group", "kind"])["gap_next_s"] \
        .agg(n="size", median_s="median").reset_index().assign(measure="interval to the return to the chosen spout")
    # (iv) P(switch next) by Phase 1 class (section sequence) and by kind, per mouse
    sw_rows, tests = [], []
    sw = ev[ev["switch_next"].notna()]
    for split in ("fol_class", "kind"):
        p = sw.groupby(["group", "subject", split])["switch_next"].agg(["mean", "size"]).reset_index() \
            .rename(columns={split: "level", "mean": "p_switch", "size": "n"})
        p["split"] = split
        sw_rows.append(p)
        pp = p[p["n"] >= sc.min_trials_cell]
        for g, x in pp.groupby("group"):
            w_ = x.pivot(index="subject", columns="level", values="p_switch")
            levels = list(w_.columns)
            for i, a in enumerate(levels):
                for b in levels[i + 1:]:
                    d = (w_[a] - w_[b]).dropna()
                    mean, pv, n = sst.wilcoxon_animals(d.to_numpy())
                    tests.append(dict(group=g, split=split, a=a, b=b, mean_a=float(w_.loc[d.index, a].mean()),
                                      mean_b=float(w_.loc[d.index, b].mean()), mean_diff=mean, p_wilcoxon=pv,
                                      n_mice=n, mice_a_gt_b=int((d > 0).sum())))
    swm = pd.concat(sw_rows, ignore_index=True)
    sws = swm[swm["n"] >= sc.min_trials_cell].groupby(["group", "split", "level"]).agg(
        p_switch_mouse_mean=("p_switch", "mean"), n_mice=("p_switch", "size"), n_trials=("n", "sum")).reset_index()
    pooled_n = swm.groupby(["group", "split", "level"])["n"].sum().rename("n_trials_all_mice")
    sws = sws.merge(pooled_n.reset_index(), on=["group", "split", "level"], how="right")
    return dict(gap_mouse=gm, gap_pooled=gp, ordinary_cycle=ordinary, gap_hist=hist, shares=shares, return_interval=back,
                switch_mouse=swm, switch_summary=sws, switch_tests=pd.DataFrame(tests), counts=pd.DataFrame(counts))


def plot_single_contact(tables: dict, axs=None):
    """Four panels: interval from the preceding chosen-spout lick (single vs run vs ordinary chosen->chosen); per
    mouse share within the lick cycle; what follows; P(switch next) by kind per mouse (failures and successes)."""
    import matplotlib.pyplot as plt
    if axs is None:
        _, axs = plt.subplots(1, 4, figsize=(18, 4))
    h = tables["single_contact/gap_hist"]
    ax = _ax(axs[0])
    for what, col in (("chosen -> chosen (consumption, in a train)", "#999999"),
                      ("chosen lick -> single other-spout contact", "#56B4E9"),
                      ("chosen lick -> run other-spout contact", COLOR["other"])):
        x = h[(h["what"] == what) & (h["group"].isin(["failure", "all"]))]
        ax.step(x["lo"], x["frac"], where="post", color=col, lw=1.5, label=f"{what} (n={int(x['n'].sum())})")
    ax.set_xlabel("interval from the preceding chosen-spout lick (s)"); ax.set_ylabel("share per 20 ms bin")
    ax.set_title("Early regret licks after failures: interval from the\npreceding chosen-spout lick", fontsize=9)
    ax.legend(fontsize=6, frameon=False)
    ax = _ax(axs[1])
    gm = tables["single_contact/gap_mouse"]
    for i, (g, k) in enumerate((("failure", "single"), ("failure", "run"), ("success", "single"), ("success", "run"))):
        v = gm[(gm["group"] == g) & (gm["kind"] == k) & (gm["n"] >= 10)]["share_within_cycle"]
        ax.scatter(np.full(len(v), i) + np.random.default_rng(0).uniform(-0.1, 0.1, len(v)), v, s=10,
                   color=COLOR[g], zorder=3)
        ax.plot([i - 0.25, i + 0.25], [v.mean()] * 2, color="k", lw=2)
    ax.set_xticks(range(4), ["fail\nsingle", "fail\nrun", "succ\nsingle", "succ\nrun"])
    ax.set_ylabel("share within the mouse's lick\ncycle +/- 30 % (mice, >= 10 licks)")
    ax.set_title("Timed like a lick in the train?", fontsize=9)
    ax = _ax(axs[2])
    sh = tables["single_contact/shares"]
    sh = sh[(sh["measure"] == "follow") & (sh["group"] == "failure")]
    levels = ["back to the chosen spout", "another other-spout lick", "nothing before the cue"]
    cols = ["#333333", COLOR["other"], "#bbbbbb"]
    for i, k in enumerate(("single", "run")):
        bottom = 0.0
        for lev, c in zip(levels, cols):
            v = sh[(sh["kind"] == k) & (sh["level"] == lev)]["share_mouse_mean"]
            v = float(v.iloc[0]) if len(v) else 0.0
            ax.bar(i, v, bottom=bottom, color=c, width=0.6, label=lev if i == 0 else None)
            bottom += v
    ax.set_xticks([0, 1], ["single contact", "run (>= 2 in 0.5 s)"])
    ax.set_ylabel("share (mean over mice)"); ax.set_ylim(0, 1.05)
    ax.set_title("After failures: the next lick after the contact", fontsize=9)
    ax.legend(fontsize=6, frameon=False, loc="lower right")
    ax = _ax(axs[3])
    sm = tables["single_contact/switch_mouse"]
    sm = sm[(sm["split"] == "fol_class") & (sm["n"] >= 10)]
    order = list(FOL_CLASSES)
    for j, g in enumerate(("failure", "success")):
        for i, lev in enumerate(order):
            v = sm[(sm["group"] == g) & (sm["level"] == lev)]["p_switch"]
            x0 = i + (j - 0.5) * 0.35
            ax.scatter(np.full(len(v), x0), v, s=8, color=COLOR[g], alpha=0.7)
            ax.plot([x0 - 0.12, x0 + 0.12], [v.mean()] * 2, color="k", lw=1.5)
    ax.set_xticks(range(len(order)), [o.replace("_", "\n") for o in order], fontsize=7)
    ax.set_ylabel("P(switch on the next trial)")
    ax.set_title("P(switch) by class of the early first other-spout lick\n(grey failures, orange successes; "
                 "mice with >= 10)", fontsize=9)
    return axs


# ======================================================================================
# PHASE 2, SECTION robustness (sensitivity)
# ======================================================================================
def _masked_trials(trials: pd.DataFrame, keep: np.ndarray) -> pd.DataFrame:
    """The event table with every row outside ``keep`` taken out of the trial sets (its ``next_cue`` set to NaN, the
    one column :func:`shared.regret_events.trial_sets` keeps a row by; history, model and lick columns unchanged)."""
    t = trials.copy()
    t.loc[~np.asarray(keep, bool), "next_cue"] = np.nan
    return t


def robustness_variants(settings: Settings, trials: pd.DataFrame) -> List[dict]:
    """Every robustness variant: ``family``, ``variant``, the ``settings`` to run with, the event table (``trials``,
    masked for subsets), ``cls`` (the class the "early" headlines take: early / all / late) and ``sites`` (a site
    filter for the DA-hemisphere subsets, or None). Behaviour variants run with a fixed boundary
    (``robustness.early_boundary_s``), so the default row equals the working definition."""
    r = settings.robustness
    eb = r.early_boundary_s
    base_b = dataclasses.replace(settings.behavior, early_boundary_s=eb, boundary_from_data=False)
    base = dataclasses.replace(settings, behavior=base_b,
                               predict=dataclasses.replace(settings.predict, early_late_s=eb),
                               neural=dataclasses.replace(settings.neural, early_max_s=eb))

    def with_def(d):
        return dataclasses.replace(base, behavior=dataclasses.replace(base.behavior, definition=d),
                                   predict=dataclasses.replace(base.predict, definition=d),
                                   neural=dataclasses.replace(base.neural, regret=d))

    def with_rule(rule):
        return dataclasses.replace(base, behavior=dataclasses.replace(base.behavior, trial_set_rule=rule),
                                   predict=dataclasses.replace(base.predict, trial_set_rule=rule),
                                   neural=dataclasses.replace(base.neural, trial_rule=rule))

    d0 = base.behavior.definition
    ru = base.behavior.trial_set_rule
    out = []
    for fam, name in r.variants:
        v = dict(family=fam, variant=name, settings=base, trials=trials, cls="early", sites=None)
        if name == "default":
            pass
        elif name == "strict":
            v["settings"] = with_def(dataclasses.replace(d0, name="strict", rule="strict"))
        elif name == "r40":
            v["settings"] = with_def(dataclasses.replace(d0, name="r40", rule="r40"))
        elif name == "two_or_more":
            v["settings"] = with_def(dataclasses.replace(d0, name="min2", min_other_licks=2))
        elif name == "from_0.2s":
            v["settings"] = with_def(dataclasses.replace(d0, name="from_0.2s", lat_min_s=0.2))
        elif name == "boundary_1.5s":
            v["settings"] = dataclasses.replace(
                base, behavior=dataclasses.replace(base.behavior, early_boundary_s=1.5),
                predict=dataclasses.replace(base.predict, early_late_s=1.5),
                neural=dataclasses.replace(base.neural, early_max_s=1.5))
        elif name == "any_before_cue":
            v["cls"] = "all"
        elif name == "late_only":
            v["cls"] = "late"
        elif name == "auto_water_back":
            v["settings"] = with_rule(dataclasses.replace(ru, auto_water="include", after_auto_water="include"))
        elif name == "reward_delay_in":
            v["settings"] = with_rule(dataclasses.replace(ru, reward_delay_sessions="include"))
        elif name == "suspect_in":
            v["settings"] = with_rule(dataclasses.replace(ru, suspect_spout_sessions="include"))
        elif name in ("side_left", "side_right"):
            v["trials"] = _masked_trials(trials, trials["choice"].to_numpy() == (0 if name == "side_left" else 1))
        elif name in ("session_first_half", "session_second_half"):
            first = trials["trial_frac"].to_numpy(float) < 0.5
            v["trials"] = _masked_trials(trials, first if name == "session_first_half" else ~first)
        elif name in ("earlier_sessions", "later_sessions"):
            so = trials.groupby(["subject", "ses_idx"])["session_ordinal"].first().reset_index()
            so["early_half"] = so["session_ordinal"] <= so.groupby("subject")["session_ordinal"].transform("median")
            eh = trials["ses_idx"].map(so.set_index("ses_idx")["early_half"]).to_numpy(bool)
            v["trials"] = _masked_trials(trials, eh if name == "earlier_sessions" else ~eh)
        elif name == "stage":
            for st in sorted(trials["task_stage"].dropna().unique()):
                out.append(dict(v, variant=f"stage_{st}", trials=_masked_trials(trials, (trials["task_stage"] == st).to_numpy())))
            continue
        elif name == "video_only":
            v["trials"] = _masked_trials(trials, trials["me_bottom_ok"].to_numpy(bool))
        elif name == "DA_hemisphere":
            for hemi in ("L", "R"):
                out.append(dict(v, variant=f"DA_hemisphere_{hemi}", sites=hemi))
            continue
        else:
            raise ValueError(f"unknown robustness variant {name!r}")
        out.append(v)
    return out


def _mouse_stat(per_mouse: pd.Series) -> dict:
    """Mean over mice, Wilcoxon p, n, and the leave-one-mouse-out range of the mean."""
    v = per_mouse.dropna()
    mean, p, n = sst.wilcoxon_animals(v.to_numpy(float))
    lomo = [float(v.drop(m).mean()) for m in v.index] if n > 2 else []
    return dict(value=mean, p=p, n_mice=n, mice_pos=int((v > 0).sum()), mice_neg=int((v < 0).sum()),
                lomo_min=min(lomo) if lomo else np.nan, lomo_max=max(lomo) if lomo else np.nan)


def _hl(rows: list, mice: list, headline: str, v: dict, per_mouse: pd.Series, n_trials, **extra):
    st = _mouse_stat(per_mouse)
    rows.append(dict(headline=headline, family=v["family"], variant=v["variant"], n_trials=n_trials, **st, **extra))
    for m, x in per_mouse.dropna().items():
        mice.append(dict(headline=headline, family=v["family"], variant=v["variant"], subject=str(m), value=float(x)))


def robustness_behavior(v: dict, inputs: dict, settings: Settings) -> Tuple[list, list]:
    """Behaviour headlines of one variant, from sections ``incidence``, ``timing`` and ``next_choice``."""
    bs = v["settings"].behavior
    T, lk = v["trials"], inputs["licks"]
    cls = {"early": "early", "all": "any", "late": "late"}[v["cls"]]
    rows, mice = [], []
    inc = section_incidence(T, lk, bs)
    m = inc["mouse"][inc["mouse"]["cls"] == cls].pivot(index="subject", columns="group", values="frac")
    pooled = inc["pooled"][inc["pooled"]["cls"] == cls].set_index("group")
    _hl(rows, mice, "1. incidence after failure - after success (share of trials)", v,
        m["failure"] - m["success"], int(pooled.loc["failure", "trials"]),
        value_a=float(m["failure"].mean()), value_b=float(m["success"].mean()), cls=cls,
        n_trials_success=int(pooled.loc["success", "trials"]))
    if v["cls"] == "early":
        tim = section_timing(T, lk, bs)
        hz = tim["hazard"]
        a, b = settings.robustness.hazard_window_s
        hz = hz[(hz["subject"] != "pooled") & (hz["lo"] >= a - 1e-9) & (hz["hi"] <= b + 1e-9)]
        g = hz.groupby(["subject", "group"])[["n_events", "exposure_s"]].sum()
        rate = (g["n_events"] / g["exposure_s"]).unstack("group")
        log2hr = np.log2(rate["failure"] / rate["success"]).replace([np.inf, -np.inf], np.nan)
        _hl(rows, mice, f"2. hazard ratio failure / success, {a:g}-{b:g} s (log2)", v, log2hr,
            int(pooled.loc["failure", "trials"]), value_a=float(rate["failure"].mean()),
            value_b=float(rate["success"].mean()), cls="first other-spout lick of the definition")
    nc = section_next_choice(T, lk, bs)
    bc = nc["by_class"]
    bc = bc[(bc["cls"] == cls) & (bc["group"] == "failure") & (bc["n"] >= bs.min_trials_cell)]
    w = bc.pivot(index="subject", columns="level", values="p_switch")
    if "with" in w and "none" in w:
        w = w[["with", "none"]].dropna()            # mice with both cells (value_a / value_b on the same mice)
        _hl(rows, mice, "3. P(switch next) with - without (no other-spout lick), failures", v, w["with"] - w["none"],
            int(bc.loc[bc["level"] == "with", "n"].sum()), value_a=float(w["with"].mean()),
            value_b=float(w["none"].mean()), cls=cls)
    return rows, mice


def robustness_predict(v: dict, inputs: dict, settings: Settings, log_path: Optional[str] = None) -> Tuple[list, list]:
    """Prediction headlines of one variant, from sections ``predict_windows`` and ``predict_conditional`` on a design
    restricted to the class and last-lick indicators (other spout)."""
    ps = v["settings"].predict
    T, lk = v["trials"], inputs["licks"]
    D = build_design(T, lk, ps, sliding=False, log_path=log_path, families=("class", "last_lick"))
    keep = ["other|class|early", "other|class|late", "other|class|any", "other|last_lick|last lick other"]
    D["ind"], D["avail"] = D["ind"][keep], D["avail"][keep]
    ws = predict_windows(T, lk, ps, design=D)["window_scores"]
    cond = predict_conditional(T, lk, ps, design=D)["conditional_scores"]
    rows, mice = [], []
    f = ws[(ws["rowset"] == "failure") & (ws["spout"] == "other") & (ws["family"] == "class")]
    for win in ("any", "early", "late"):
        x = f[f["window"] == win].set_index("subject")
        _hl(rows, mice, f"4. added prediction over B2, {win} other-spout lick, failures (mbit / trial)", v,
            1000 * x["d_bits"], int(x["n_rows"].sum()), n_event=int(x["n_event"].sum()), cls=win)
    sc = ws[(ws["spout"] == "other") & (ws["family"] == "class") & (ws["window"] == "early")]
    w = sc.pivot(index="subject", columns="rowset", values="coef")
    if "failure" in w and "success" in w:
        w = w[["failure", "success"]].dropna()      # mice scored after both outcomes
        _hl(rows, mice, "5. per-lick strength, early: log-odds after failure - after success", v,
            w["failure"] - w["success"], int(sc["n_rows"].sum()), value_a=float(w["failure"].mean()),
            value_b=float(w["success"].mean()), cls="early")
    c = cond[(cond["rowset"] == "failure") & (cond["test"] == "early | late + last lick other")].set_index("subject")
    if "d_bits" in c:
        _hl(rows, mice, "6. early given late + last lick other, failures (mbit / trial)", v, 1000 * c["d_bits"],
            int(c["n_rows"].sum()), n_event=int(c["n_event"].sum()), cls="early")
    return rows, mice


def robustness_neural(v: dict, inp: dict, dips: pd.DataFrame, settings: Settings) -> Tuple[list, list]:
    """DA and NE headlines of one variant: R+ - matched R- in the before / after windows, early and late, from
    :func:`neural_trial_frame`, :func:`neural_lick` and :func:`lick_summary` (full matching)."""
    s = v["settings"].neural
    regions = list(s.signals)
    iv = dict(inp, trials=v["trials"])
    if v["sites"] is not None:
        sites = inp["sites"].copy()
        da = sites["region"] == "latNAcc"
        n_da = sites[da & sites["kept"]].groupby("subject").size()
        two = sites["subject"].map(n_da).fillna(0) >= 2
        sites.loc[da & ~(two & sites["channel"].str.contains(f"({v['sites']})", regex=False)), "kept"] = False
        iv["sites"] = sites
        regions = ["latNAcc"]
    tf = neural_trial_frame(iv, s)
    lk = neural_lick(iv, tf, s, regions, "failure", matchings=("full",), keep_traces=False)
    m, _ = lick_summary(lk, iv, s, regions, dips)
    rows, mice = [], []
    if m.empty:
        return rows, mice
    m = m[(m["source_kind"] == "signal") & (m["quantity"] == "diff") & (m["matching"] == "full")]
    classes = [("early", "early" if v["cls"] == "early" else v["cls"])]
    if v["cls"] == "early":
        classes.append(("late", "late"))
    for reg in regions:
        sig = {"latNAcc": "DA", "PL": "NE"}.get(reg, reg)
        for label, cls in classes:
            for win in ("before", "after"):
                x = m[(m["region"] == reg) & (m["cls"] == cls) & (m["window"] == win)].set_index("subject")
                _hl(rows, mice, f"7. {sig} {label} R+ - R-, {win} window (z)", v, x["value"], int(x["n_trials"].sum()),
                    cls=cls)
    return rows, mice


def section_robustness(inputs: dict, settings: Settings, log: Callable = print, inp_neural: Optional[dict] = None,
                       dips: Optional[pd.DataFrame] = None, log_path: Optional[str] = None) -> Dict[str, pd.DataFrame]:
    """Every Phase 1 headline under each variant of :func:`robustness_variants` (same section functions, other
    settings or a masked event table). Returns ``robustness`` (one row per headline x variant: value = mean over mice
    of the per-mouse quantity, Wilcoxon p, mice with each sign, n trials, leave-one-mouse-out range), ``mouse`` (the
    per-mouse values), ``auto_water_counts`` and ``verdicts`` (per headline: does any variant change the sign of the
    mean or the majority sign of the mice?)."""
    r = settings.robustness
    tr = inputs["trials"]
    variants = robustness_variants(settings, tr)
    rows, mice = [], []
    t0 = time.time()
    for v in variants:
        if "behavior" in r.parts and v["sites"] is None:
            a, b = robustness_behavior(v, inputs, settings)
            rows += a; mice += b
            log(f"robustness behaviour {v['variant']}: {time.time() - t0:.0f} s")
        if "predict" in r.parts and v["sites"] is None and v["cls"] == "early":
            a, b = robustness_predict(v, inputs, settings, log_path)
            rows += a; mice += b
            log(f"robustness prediction {v['variant']}: {time.time() - t0:.0f} s")
    if "neural" in r.parts:
        s = settings.neural
        inp = inp_neural if inp_neural is not None else neural_load_inputs(s, NEURAL_CACHE_DIR, tables=inputs)
        if dips is None:
            dips = neural_dips(inp, s)
        for v in variants:
            if v["family"] not in r.neural_families:
                continue
            a, b = robustness_neural(v, inp, dips, settings)
            rows += a; mice += b
            log(f"robustness neural {v['variant']}: {time.time() - t0:.0f} s")
    rob = pd.DataFrame(rows)
    mouse = pd.DataFrame(mice)
    # default value and sign per headline
    d = rob[rob["variant"] == "default"].set_index("headline")["value"]
    rob["default_value"] = rob["headline"].map(d)
    sign = np.sign(rob["default_value"])
    rob["mice_with_default_sign"] = np.where(sign > 0, rob["mice_pos"], np.where(sign < 0, rob["mice_neg"], np.nan))
    rob["sign_changed"] = np.sign(rob["value"]) != sign
    rob["lomo_sign_changed"] = (np.sign(rob["lomo_min"]) != sign) | (np.sign(rob["lomo_max"]) != sign)
    ver = []
    for h, g in rob.groupby("headline", sort=False):
        ch = g[g["sign_changed"] & g["value"].notna()]
        maj = g[(g["mice_with_default_sign"] < g["n_mice"] / 2)]
        ver.append(dict(headline=h, default_value=float(g["default_value"].iloc[0]), n_variants=len(g),
                        min_value=float(g["value"].min()), max_value=float(g["value"].max()),
                        variants_sign_changed=";".join(ch["variant"]), variants_minority_sign=";".join(maj["variant"]),
                        variants_p_above_005=";".join(g.loc[g["p"] > 0.05, "variant"]),
                        lomo_sign_changed=";".join(g.loc[g["lomo_sign_changed"], "variant"])))
    # auto water: the trials the variant puts back
    ru = settings.behavior.trial_set_rule
    a0 = rev.trial_sets(tr, ru)
    a1 = rev.trial_sets(tr, dataclasses.replace(ru, auto_water="include", after_auto_water="include"))
    aw = []
    for g in ("failure", "success"):
        added = a1[g] & ~a0[g]
        aw.append(dict(group=g, default=int(a0[g].sum()), auto_water_back=int(a1[g].sum()), added=int(added.sum()),
                       added_auto_water_trials=int((added & tr["auto_water"].astype(bool)).sum()),
                       added_after_auto_water=int((added & tr["after_auto_water"].astype(bool)).sum()),
                       added_sessions=tr.loc[added, "ses_idx"].nunique(), added_mice=tr.loc[added, "subject"].nunique()))
    return dict(robustness=rob, mouse=mouse, verdicts=pd.DataFrame(ver), auto_water_counts=pd.DataFrame(aw))


def plot_robustness(tables: dict, headline: str, ax=None):
    """One headline: variants as rows, the per-mouse values (dots) and their mean (black), default marked."""
    rob = tables["robustness/robustness"]
    mouse = tables["robustness/mouse"]
    r = rob[rob["headline"] == headline].reset_index(drop=True)
    ax = _ax(ax, (6, 0.32 * len(r) + 1.5))
    for i, row in r.iterrows():
        mv = mouse[(mouse["headline"] == headline) & (mouse["variant"] == row["variant"])]["value"]
        ax.scatter(mv, np.full(len(mv), i), s=6, color="#bbbbbb", zorder=2)
        ax.plot([row["lomo_min"], row["lomo_max"]], [i, i], color="#0072B2", lw=3, alpha=0.5, zorder=3)
        ax.scatter([row["value"]], [i], s=22, color="k" if row["variant"] != "default" else "#D55E00", zorder=4)
    ax.axvline(0, color="#999999", lw=0.6)
    if len(r):
        ax.axvline(r["default_value"].iloc[0], color="#D55E00", lw=0.8, ls="--")
    ax.set_yticks(range(len(r)), [f"{v} ({f}; {int(n)} mice, {int(m) if np.isfinite(m) else 0} with the default "
                                  f"sign, p={p:.2g})" for v, f, n, m, p in
                                  zip(r["variant"], r["family"], r["n_mice"], r["mice_with_default_sign"], r["p"])],
                  fontsize=6)
    ax.invert_yaxis()
    ax.set_xlabel("value (grey: mice; black: mean over mice; blue: leave-one-mouse-out range)")
    ax.set_title(f"{headline}\n(orange: default, dashed: default value)", fontsize=8)
    return ax


# ======================================================================================
# RUNNERS: the Phase 1 groups and the registry
# ======================================================================================
BEHAVIOR_ROLE = {"incidence": "primary", "timing": "primary", "sequence": "primary", "mice": "primary",
                 "states": "supporting", "next_choice": "primary", "definitions": "sensitivity"}
PREDICT_FUNCS = {"predict_raw": predict_raw, "predict_baselines": predict_baselines, "predict_windows": predict_windows,
                 "predict_full": predict_full, "predict_conditional": predict_conditional,
                 "predict_sliding": predict_sliding, "predict_variants": predict_variants}
PREDICT_ROLE = {"predict_raw": "primary", "predict_baselines": "primary", "predict_windows": "primary",
                "predict_full": "primary", "predict_conditional": "primary", "predict_sliding": "supporting",
                "predict_variants": "sensitivity"}
NEURAL_ROLE = {"neural": "primary", "neural_variants": "sensitivity", "neural_medNAcc": "supporting",
               "neural_kinds": "supporting"}

#: definitions of the lick-aligned windows (column ``window_definition`` of ``neural/summary_lick``)
WINDOW_DEFINITIONS = {
    "before": "-0.5 to 0 s from the (pseudo-)event lick, every sample (for L < 0.5 s it reaches back before the choice "
              "lick)",
    "before_postchoice": "the before window with the samples before each trial's choice lick removed on R+ and R- "
                         "(only the part after the choice lick)",
    "after": "0 to +1 s from the (pseudo-)event lick",
    "prelick": "outcome-aligned: from 0.2 s after the choice lick to L, both trials cut at choice + L",
}
LICK_RATE_DEFINITION = ("lick rate: kept non-choice licks per 50 ms bin centred on each 20 Hz lag (Hz); a bin is "
                        "missing unless it lies wholly before the trial's next go cue")


def neural_dips(inp: dict, s: NeuralSettings, regions: Optional[Sequence[str]] = None) -> pd.DataFrame:
    """The per-mouse omission dip (outcome-aligned view, :func:`omission_dip`) on the default trial frame."""
    regions = list(s.signals) if regions is None else list(regions)
    tf = neural_trial_frame(inp, s)
    out = neural_outcome(inp, tf, s, regions)
    return omission_dip(out["dip_traces"], out["lags"], inp, s, regions)[0]


def run_neural(inputs: dict, settings: Settings, sections: Sequence[str], cache_dir: str,
               log: Callable = print) -> Tuple[dict, dict]:
    """The neural sections. Returns (tables keyed ``<section>/<table>``, objects for the figures)."""
    s = settings.neural
    t0 = time.time()
    inp = neural_load_inputs(s, cache_dir, tables=inputs)
    log(f"neural inputs loaded {time.time() - t0:.0f}s")
    regions = list(s.signals)
    tabs, objs = {}, dict(inp=inp)
    dips = None
    if "neural" in sections:
        res = neural_run(s, inp, regions, log)
        res["site_counts"], res["sites"] = inp["site_counts"], inp["sites"]
        # outcome-aligned pre-lick difference on trials with L > pre_lick_long_s
        tfw = res["lk"]["windows"]
        long_ = tfw[(tfw.window == "prelick") & (tfw.L > s.pre_lick_long_s) & (tfw.cls == "all")].assign(cls="L>1s")
        m_long = pd.concat([_mouse_values(long_, reg, inp, "diff", ["cls", "matching", "window"]).assign(
            region=reg, source_kind="signal", quantity="diff") for reg in regions], ignore_index=True)
        res["mouse_prelick_long"] = m_long
        res["summary_prelick_long"] = neural_summarize(m_long, ["region", "cls", "matching"], res["dips"], s.ci)
        # same-spout control matched like the pseudo-events (RPE bin, previous outcome, time in session)
        res["ss_full"] = neural_same_spout(inp, res["tf"], s, regions, s_matching="full")
        res["mouse_same_fullmatch"], res["summary_same_fullmatch"] = same_spout_summary(
            res["ss_full"], inp, s, regions, res["dips"])
        log(f"same-spout (full matching) done {time.time() - t0:.0f}s")
        # window definitions, and the chosen-spout licks before an early regret lick under each definition
        res["summary_lick"]["window_definition"] = res["summary_lick"]["window"].map(WINDOW_DEFINITIONS)
        cl = res["summary_lick"]
        cl = cl[(cl.source_kind == "lick_chosen") & (cl.matching == "full")
                & cl.window.isin(["before", "before_postchoice", "prelick"])].copy()
        cl["lick_rate_definition"] = LICK_RATE_DEFINITION
        res["chosen_licks_before_lick"] = cl
        res["window_definitions"] = pd.DataFrame([dict(window=k, definition=v) for k, v in WINDOW_DEFINITIONS.items()]
                                                 + [dict(window="lick rate", definition=LICK_RATE_DEFINITION)])
        for name in ("counts", "latencies", "dips", "dip_traces_mouse", "latmove", "mouse_lick", "summary_lick",
                     "mouse_success", "summary_success", "mouse_dod", "summary_dod", "mouse_same", "summary_same",
                     "found_mouse", "balance", "site_counts", "sites", "mouse_prelick_long", "summary_prelick_long",
                     "mouse_same_fullmatch", "summary_same_fullmatch", "chosen_licks_before_lick", "window_definitions"):
            tabs[f"neural/{name}"] = res[name]
        tabs["neural/outcome_session_traces"] = res["out"]["traces"]
        tabs["neural/lick_session_traces"] = res["lk"]["traces"]
        tabs["neural/lick_success_session_traces"] = res["lks"]["traces"]
        tabs["neural/same_spout_session_traces"] = res["ss"]["traces"]
        tabs["neural/lick_trial_windows"] = res["lk"]["windows"]
        tabs["neural/lick_success_trial_windows"] = res["lks"]["windows"]
        tabs["neural/same_spout_trial_windows"] = res["ss"]["windows"]
        tabs["neural/same_spout_found"] = res["ss"]["found"]
        tabs["neural/same_spout_fullmatch_found"] = res["ss_full"]["found"]
        tabs["neural/lick_pairs"] = res["lk"]["pairs"]
        objs["res"] = res
        dips = res["dips"]
    if dips is None and any(x in sections for x in ("neural_variants", "neural_kinds", "robustness")):
        dips = neural_dips(inp, s, regions)
    objs["dips"] = dips
    if "neural_variants" in sections:
        vs = [("default", None, None)]
        vs += [(n, d, None) for n, d in s.variants]
        vs += [("auto_water_included", None, s.sensitivity_rule)]
        vs = [(n, d, r, s) for n, d, r in vs]
        vs += [(f"early_boundary_{b:g}s", None, None, dataclasses.replace(s, early_max_s=b))
               for b in s.sensitivity_early_max_s]
        tabs["neural_variants/summary_variants"] = pd.concat(
            [run_variant(inp, ss_, regions, dips, n, d, r) for n, d, r, ss_ in vs], ignore_index=True)
        log(f"neural variants done {time.time() - t0:.0f}s")
    if "neural_medNAcc" in sections:
        sup = list(s.supp_signals)
        r2 = neural_run(s, inp, sup, log)
        for name in ("summary_lick", "summary_same", "summary_dod", "dips", "latmove"):
            tabs[f"neural_medNAcc/{name}"] = r2[name]
        objs["supp"] = r2
        log(f"neural medNAcc done {time.time() - t0:.0f}s")
    if "neural_kinds" in sections:
        frames = regret_kinds(inp, s)
        lks, sss, summ, counts = {}, {}, [], []
        for k, tf in frames.items():
            lks[k] = neural_lick(inp, tf, s, regions, "failure", matchings=("full",))
            if k in ("default", "min2"):
                sss[k] = neural_same_spout(inp, tf, s, regions)
            _, sm = lick_summary(lks[k], inp, s, regions, dips, dict(variant=k))
            summ.append(sm)
            f = tf[tf.outcome == "failure"]
            for reg in regions:
                ps = _panel_sessions(inp, reg)
                ff = f[f.ses_idx.isin(ps)]
                for cls in NEURAL_CLASSES:
                    rp = ff[_cls_mask(ff.L, cls, s) & (ff.censor_s > ff.L + s.after_margin_s)]
                    counts.append(dict(variant=k, region=reg, cls=cls, trials=len(rp), sessions=rp.ses_idx.nunique(),
                                       mice=rp.subject.nunique()))
            log(f"neural kinds {k} done {time.time() - t0:.0f}s")
        tabs["neural_kinds/kinds_summary_lick"] = pd.concat(summ, ignore_index=True)
        tabs["neural_kinds/kinds_counts"] = pd.DataFrame(counts)
        ss_summ = []
        for k, ss in sss.items():
            for reg in regions:
                m = _mouse_values(ss["windows"], reg, inp, "rplus_minus_same", ["cls", "window"])
                ss_summ.append(neural_summarize(m.assign(region=reg), ["region", "cls", "window"], dips, s.ci)
                               .assign(variant=k))
        tabs["neural_kinds/kinds_summary_same"] = pd.concat(ss_summ, ignore_index=True)
        objs["kinds"] = dict(lks=lks, sss=sss, out2=neural_outcome(inp, frames["min2"], s, regions))
    return tabs, objs


def run_predict(inputs: dict, settings: Settings, sections: Sequence[str], n_jobs: int = 1,
                log_path: Optional[str] = None) -> dict:
    """The prediction sections on one shared design (``build_design``); with ``predict_windows`` also the per-lick
    strength tables (using ``predict_variants``' scores when that section runs too)."""
    global N_JOBS
    N_JOBS = n_jobs
    ps = settings.predict
    events, licks = inputs["trials"], inputs["licks"]
    design = build_design(events, licks, ps, log_path=log_path)
    out = {}
    for name in PREDICT_FUNCS:
        if name not in sections:
            continue
        t0 = time.time()
        kw = dict(log_path=log_path) if name == "predict_variants" else {}
        res = PREDICT_FUNCS[name](events, licks, ps, design=design, **kw)
        out.update({f"{name}/{k}": v for k, v in res.items()})
        _log(f"section {name}: {time.time() - t0:.0f} s", log_path)
    if "predict_windows/window_scores" in out:
        res = strength_tables(out["predict_windows/window_scores"], out.get("predict_variants/variant_scores"))
        out.update({f"predict_windows/{k}": v for k, v in res.items()})
    return out


def _phase0(fn):
    return lambda inputs, settings, ctx: fn(inputs, settings)


#: name -> (group, kind). Groups: phase0 / behavior / predict / neural run through their runners; the Phase 2
#: sections through ``section_<name>(inputs, settings)``.
SECTIONS: Dict[str, tuple] = {
    "task_facts": ("phase0", "primary"), "lick_qc": ("phase0", "primary"), "events": ("phase0", "primary"),
    **{k: ("behavior", v) for k, v in BEHAVIOR_ROLE.items()},
    **{k: ("predict", v) for k, v in PREDICT_ROLE.items()},
    **{k: ("neural", v) for k, v in NEURAL_ROLE.items()},
    "spout_identity": ("phase2", "supporting"), "single_contact": ("phase2", "supporting"),
    "robustness": ("phase2", "sensitivity"),
}
PHASE0_FUNCS = {"task_facts": section_task_facts, "lick_qc": section_lick_qc, "events": section_events}
PHASE2_FUNCS = {"spout_identity": section_spout_identity, "single_contact": section_single_contact}
DEFAULT_SECTIONS = tuple(k for k in SECTIONS if k != "robustness")


def run(settings: Settings = Settings(), data_dir: str = DATA_DIR, me_root: str = ME_ROOT,
        out_dir: Optional[str] = None, sections: Optional[Sequence[str]] = None, n_jobs: int = 1,
        table_dir: Optional[str] = None, log: Callable = print) -> Dict[str, pd.DataFrame]:
    """Every requested section's tables (``<section>/<table>`` keys) plus ``_inputs`` (the event tables) and
    ``_objects`` (traces and settings the figures need). No plotting.

    Parameters
    ----------
    settings : Settings
    data_dir, me_root : str
        Raw data (only used if the event tables must be built).
    out_dir : str
        Where the neural trace store is kept (``<out_dir>/neural/traces_cache.pkl``); default ``MAIN_DIR``.
    sections : sequence of str
        Keys of :data:`SECTIONS` (default every section but ``robustness``).
    n_jobs : int
        Worker processes over mice in the prediction sections (and for building the event tables).
    table_dir : str
        The event tables (default ``shared.regret_events.TABLE_DIR``; never rebuilt unless ``settings.rebuild``).
    """
    out_dir = out_dir or MAIN_DIR
    secs = list(sections or DEFAULT_SECTIONS)
    for x in secs:
        if x not in SECTIONS:
            raise ValueError(f"unknown section {x!r}")
    inputs = load_inputs(settings, data_dir, me_root, table_dir or rev.TABLE_DIR, n_jobs=n_jobs)
    res = {"_inputs": inputs}
    objs = {}
    t0 = time.time()
    for name in secs:
        if SECTIONS[name][0] == "phase0":
            res.update({f"{name}/{k}": v for k, v in PHASE0_FUNCS[name](inputs, settings).items()})
            log(f"{name} done {time.time() - t0:.0f}s")
    b = [x for x in secs if SECTIONS[x][0] == "behavior"]
    if b:
        br = behavior_run(settings.behavior, b, tables=inputs)
        objs["behavior_settings"] = br.pop("_settings")
        br.pop("_events"); br.pop("_licks")
        res.update(br)
        log(f"behaviour sections done {time.time() - t0:.0f}s")
    p = [x for x in secs if SECTIONS[x][0] == "predict"]
    log_dir = os.path.join(out_dir, "logs")
    os.makedirs(log_dir, exist_ok=True)
    if p:
        res.update(run_predict(inputs, settings, p, n_jobs, os.path.join(log_dir, "predict_log.txt")))
        log(f"prediction sections done {time.time() - t0:.0f}s")
    nsec = [x for x in secs if SECTIONS[x][0] == "neural"]
    if nsec or ("robustness" in secs and "neural" in settings.robustness.parts):
        tabs, objs["neural"] = run_neural(inputs, settings, nsec + (["robustness"] if "robustness" in secs else []),
                                          os.path.join(out_dir, "neural"), log)
        res.update(tabs)
    for name in secs:
        if name in PHASE2_FUNCS:
            res.update({f"{name}/{k}": v for k, v in PHASE2_FUNCS[name](inputs, settings).items()})
            log(f"{name} done {time.time() - t0:.0f}s")
    if "robustness" in secs:
        nob = objs.get("neural", {})
        res.update({f"robustness/{k}": v for k, v in section_robustness(
            inputs, settings, log, nob.get("inp"), nob.get("dips"), os.path.join(log_dir, "robustness_log.txt")).items()})
    res["_objects"] = objs
    return res


# --------------------------------------------------------------------------------------
# figures of each group (called by main)
# --------------------------------------------------------------------------------------
def figures_phase0(res: dict, fig_dir: str, settings: Settings, secs: Sequence[str]):
    """Phase 0 figures (task timing, lick QC, rasters, first other-spout lick)."""
    import matplotlib.pyplot as plt

    def save(fig, name):
        fig.tight_layout()
        fig.savefig(os.path.join(fig_dir, f"{name}.png"), dpi=150)
        plt.close(fig)

    if "task_facts" in secs:
        fig, axs = plt.subplots(1, 3, figsize=(14, 4))
        plot_water_delay(res, axs[0]); plot_censor(res, axs[1]); plot_postponement(res, axs[2])
        save(fig, "1_task_timing")
    if "lick_qc" in secs:
        fig, axs = plt.subplots(1, 3, figsize=(14, 4))
        plot_ili(res, axs[0]); plot_span(res, axs[1]); plot_rule_effect(res, axs[2])
        save(fig, "2_lick_qc")
    if "events" in secs:
        ex = example_sessions(res, settings)
        fig, axs = plt.subplots(2, len(ex), figsize=(3.4 * len(ex), 9))
        for j, s_ in enumerate(ex):
            plot_raster(res, s_, "failure", axs[0, j], settings)
            plot_raster(res, s_, "success", axs[1, j], settings)
        fig.text(0.5, 0.005, "black: chosen spout, green: other spout, blue tick: next go cue; licks drawn up to the next go cue "
                 "(default identity rule); trials sorted by the first other-spout latency, then by the cue",
                 ha="center", fontsize=8)
        save(fig, "3_example_rasters")
        fig, axs = plt.subplots(1, 4, figsize=(17, 4))
        plot_latency_hist(res, axs[0], log=True, settings=settings); plot_latency_hist(res, axs[1], log=False, settings=settings)
        plot_share_by_mouse(res, axs[2]); plot_latency_by_mouse(res, axs[3])
        save(fig, "4_first_other_lick")


def figures_behavior(res: dict, fig_dir: str, s: BehaviorSettings):
    """The behaviour figures (``1_incidence`` ... ``8_example_rasters``); ``s`` = the settings the sections used."""
    import matplotlib.pyplot as plt

    def save(fig, name):
        fig.tight_layout()
        fig.savefig(os.path.join(fig_dir, f"{name}.png"), dpi=130)
        plt.close(fig)

    res = dict(res, _settings=s, _events=res["_inputs"]["trials"], _licks=res["_inputs"]["licks"])
    have = {k.split("/")[0] for k in res if not k.startswith("_")}
    if "incidence" in have:
        fig, axs = plt.subplots(1, 4, figsize=(17, 4))
        plot_incidence_mice(res, axs[0], "any"); plot_incidence_mice(res, axs[1], "early")
        plot_incidence_classes(res, axs[2]); plot_incidence_sessions(res, axs[3])
        n = res["incidence/pooled"].query("cls == 'any'").set_index("group")
        fig.suptitle(f"1. Incidence: an other-spout lick between the choice and the next go cue "
                     f"(failures {int(n.loc['failure', 'trials'])} trials, successes {int(n.loc['success', 'trials'])}; "
                     f"{int(n.loc['failure', 'mice'])} mice, {int(n.loc['failure', 'sessions'])} sessions)", fontsize=10)
        save(fig, "1_incidence")
    if "timing" in have:
        fig, axs = plt.subplots(2, 3, figsize=(16, 8.5))
        plot_km(res, axs[0, 0], s); plot_hazard(res, axs[0, 1], s); plot_hazard_ratio(res, axs[0, 2], s)
        plot_rates(res, axs[1, 0], "choice"); plot_rates(res, axs[1, 1], "next_cue"); plot_first_from_cue(res, axs[1, 2])
        fig.suptitle("2. Timing of the first other-spout lick, censored at the next go cue (grey band: < 1 lick cycle "
                     "after the choice lick, absence of water already knowable; dotted: early / late boundary)", fontsize=10)
        save(fig, "2_timing")
    if "sequence" in have:
        fig, axs = plt.subplots(2, 3, figsize=(17, 9))
        plot_class_by_latency(res, axs[0, 0], "failure"); plot_class_by_latency(res, axs[0, 1], "success")
        plot_class_incidence(res, axs[0, 2]); plot_chosen_before(res, axs[1, 0]); plot_gap(res, axs[1, 1], s)
        plot_sequences(res, axs[1, 2])
        fig.suptitle(f"3. The lick sequence (classes of the first other-spout lick by its neighbours: run = another "
                     f"other-spout lick within {s.run_window_s} s; touch / single = one contact with chosen-spout licks "
                     f"within {s.train_gap_s} s after / before it)", fontsize=10)
        save(fig, "3_sequence")
    if "mice" in have:
        fig, axs = plt.subplots(2, 3, figsize=(17, 9))
        plot_mouse_incidence(res, axs[0, 0]); plot_session_trend(res, axs[0, 1], "frac_early")
        plot_session_trend(res, axs[0, 2], "frac_late"); plot_within_session(res, axs[1, 0])
        plot_variant(res, axs[1, 1]); plot_side(res, axs[1, 2])
        fig.suptitle(f"4. Which mice, sessions and moments (early = first other-spout lick < {s.early_boundary_s:.2g} s)",
                     fontsize=10)
        save(fig, "4_mice_sessions")
    if "states" in have:
        vars_ = list(STATE_VARS)
        fig = plt.figure(figsize=(18, 12))
        gs = fig.add_gridspec(4, 6)
        for i, v in enumerate(vars_):
            plot_state(res, v, fig.add_subplot(gs[i // 6, i % 6]))
        plot_coefs(res, fig.add_subplot(gs[3, 0:3]), "early")
        plot_coefs(res, fig.add_subplot(gs[3, 3:6]), "event_in_window")
        fig.suptitle(f"5. Early other-spout lick (< {s.early_boundary_s:.2g} s) by task state: within-mouse bins "
                     f"(grey after failure, orange after success; thin: mice); bottom: per-mouse logistic models "
                     f"(window {s.exposure_window_s:.0f} s; latents of poor-fit sessions excluded)", fontsize=10)
        save(fig, "5_task_states")
    if "next_choice" in have:
        fig, axs = plt.subplots(1, 2, figsize=(12, 4.5))
        plot_switch(res, axs[0]); plot_switch_latency(res, axs[1])
        fig.suptitle("6. Next choice, raw: P(switch to the other side on the next answered trial)", fontsize=10)
        save(fig, "6_next_choice")
    if "mice" in have:
        mice = raster_mice(res, s)
        fig, axs = plt.subplots(2, len(mice), figsize=(4.2 * len(mice), 12))
        for j, m in enumerate(mice):
            plot_behavior_raster(res["_events"], res["_licks"], m, s, axs[0, j], "failure")
            plot_behavior_raster(res["_events"], res["_licks"], m, s, axs[1, j], "success")
        fig.suptitle("Example rasters, 4 mice from low to high early-regret incidence (top: failures, bottom: "
                     "successes). Black |: chosen spout, green o: other spout, blue |: next go cue, grey: < 1 lick "
                     "cycle, dotted: early boundary", fontsize=10)
        save(fig, "8_example_rasters")
    if "definitions" in have:
        fig, axs = plt.subplots(1, 3, figsize=(16, 4.8))
        plot_definitions(res, axs)
        fig.suptitle(f"7. Candidate regret-lick definitions side by side (early = first other-spout lick < "
                     f"{s.early_boundary_s:.2g} s after the choice lick; 2licks = >= 2 other-spout licks within "
                     f"0.5 s; strict = 0.40 s intrusion rule)", fontsize=10)
        save(fig, "7_definitions")


def figures_predict(res: dict, fig_dir: str):
    """The prediction figures (``1_raw_switch_by_window`` ... ``6_failure_vs_success_strength``)."""
    import matplotlib.pyplot as plt
    tables = {k.split("/", 1)[1]: v for k, v in res.items() if k.startswith("predict_")}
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


def figures_neural(objs: dict, fig_dir: str, s: NeuralSettings, secs: Sequence[str]):
    """The neural figures (``2_outcome_aligned`` ... ``8_summary``, ``S1``/``S2`` medNAcc, ``9*`` kinds)."""
    import matplotlib.pyplot as plt
    inp = objs["inp"]
    regions = list(s.signals)
    if "neural" in secs and "res" in objs:
        res = objs["res"]
        figs = {
            "2_outcome_aligned.png": plot_outcome(res["out"], inp, s, regions),
            "2b_heatmaps.png": plot_heatmaps(res["out"], s),
            "3_lick_aligned_full.png": plot_lick_aligned(res["lk"], inp, s, regions, "full",
                                                         "Lick-aligned, failures: R+ vs R- matched on RPE bin, previous "
                                                         "outcome, time in session, at the same latency"),
            "3b_lick_aligned_latency_only.png": plot_lick_aligned(res["lk"], inp, s, regions, "latency",
                                                                  "Lick-aligned, failures: R+ vs R- matched on latency "
                                                                  "only"),
            "4_same_spout.png": plot_same_spout(res["ss"], inp, s, regions),
            "5_success_lick_aligned.png": plot_lick_aligned(res["lks"], inp, s, regions, "full",
                                                            "Control: other-spout licks after REWARDED choices, R+ vs "
                                                            "matched R- (successes)"),
            "6_omission_dip.png": plot_dip(res["dips"], res["dip_traces_mouse"], regions),
        }
        ml, ms, md = res["mouse_lick"], res["mouse_same"], res["mouse_dod"]
        pan = []
        for cls in NEURAL_CLASSES:
            for w in ("before", "before_postchoice", "after"):
                pan.append((f"{cls} {w}: R+-R-", dict(source_kind="signal", quantity="diff", cls=cls, matching="full",
                                                      window=w)))
        figs["3c_windows_per_mouse.png"] = plot_windows(ml, regions, pan, "R+ - matched R- per mouse (window means)")
        pan = []
        for cls in NEURAL_CLASSES:
            for w in ("before", "after"):
                pan.append((f"{cls} {w}: R+-S", dict(source_kind="signal", quantity="rplus_minus_same", cls=cls,
                                                     window=w)))
                pan.append((f"{cls} {w}: S-R-", dict(source_kind="signal", quantity="same_minus_rminus", cls=cls,
                                                     window=w)))
        if len(ms):
            figs["4b_same_spout_windows.png"] = plot_windows(ms, regions, pan, "Same-spout control per mouse")
        pan = []
        for cls in NEURAL_CLASSES:
            for w in ("before", "after"):
                pan.append((f"{cls} {w}: DoD", dict(source_kind="signal", cls=cls, window=w)))
        figs["5b_diff_of_diff.png"] = plot_windows(md, regions, pan,
                                                   "(failure R+ - R-) - (success R+ - R-) per mouse")
        pan = [(f"{cls} prelick", dict(source_kind="signal", quantity="diff", cls=cls, matching="full",
                                       window="prelick")) for cls in NEURAL_CLASSES]
        m_long = res["mouse_prelick_long"]
        pan.append(("L>1 s prelick", dict(cls="L>1s", matching="full")))
        figs["7_prelick.png"] = plot_windows(pd.concat([ml, m_long], ignore_index=True), regions, pan,
                                             "Outcome-aligned R+ - R- before the lick (0.2 s to L) per mouse")
        figs["8_summary.png"] = plot_summary(res["out"], res["lk"], res["ss"], ml, ms, inp, s, regions)
        figs["4c_same_spout_fullmatch.png"] = plot_same_spout(res["ss_full"], inp, s, regions)
        figs["4c_same_spout_fullmatch.png"].suptitle("Same-spout control matched like the pseudo-events (RPE bin, "
                                                     "previous outcome, time in session)", fontsize=9)
        for name, fig in figs.items():
            fig.savefig(os.path.join(fig_dir, name), dpi=130)
            plt.close(fig)
    if "neural_medNAcc" in secs and "supp" in objs:
        r2, sup = objs["supp"], list(s.supp_signals)
        f1 = plot_outcome(r2["out"], inp, s, sup)
        f2 = plot_lick_aligned(r2["lk"], inp, s, sup, "full", "Supplementary DA medNAcc: lick-aligned R+ vs R-")
        f1.savefig(os.path.join(fig_dir, "S1_medNAcc_outcome.png"), dpi=110)
        f2.savefig(os.path.join(fig_dir, "S2_medNAcc_lick_aligned.png"), dpi=110)
        plt.close(f1); plt.close(f2)
    if "neural_kinds" in secs and "kinds" in objs:
        lks, sss, out2 = objs["kinds"]["lks"], objs["kinds"]["sss"], objs["kinds"]["out2"]
        figs = {
            "9a_lick_aligned_default_vs_min2_early.png": plot_kinds_lick(
                lks, sss, inp, regions, ("default", "min2"), "early", True,
                "Early regret licks: default (first other-spout lick) vs two or more other-spout licks within 0.5 s; "
                "R+, matched R-, same-spout control S"),
            "9a2_lick_aligned_default_vs_min2_late.png": plot_kinds_lick(
                lks, sss, inp, regions, ("default", "min2"), "late", True,
                "Late regret licks: default vs two or more other-spout licks"),
            "9b_outcome_aligned_min2.png": plot_outcome(out2, inp, s, regions),
            "9d_single_vs_multi_early.png": plot_kinds_lick(
                lks, sss, inp, regions, ("single", "multi"), "early", False,
                "Early regret licks split: single contact (one other-spout lick in 0.5 s) vs first lick of a run of two "
                "or more; R+ and matched R-"),
            "9d2_single_vs_multi_all.png": plot_kinds_lick(
                lks, sss, inp, regions, ("single", "multi"), "all", False,
                "All regret licks split: single contact vs run of two or more"),
        }
        figs["9b_outcome_aligned_min2.png"].suptitle("Outcome-aligned, two-or-more-lick definition (min_other_licks=2): "
                                                     "dotted = mean event-lick time per latency bin", fontsize=9)
        for name, fig in figs.items():
            fig.savefig(os.path.join(fig_dir, name), dpi=120)
            plt.close(fig)


def figures_phase2(res: dict, fig_dir: str, secs: Sequence[str]):
    """Spout identity, single contact and robustness figures."""
    import matplotlib.pyplot as plt
    if "spout_identity" in secs:
        ax = plot_spout_identity(res)
        ax.figure.tight_layout(); ax.figure.savefig(os.path.join(fig_dir, "10_spout_identity.png"), dpi=130)
        plt.close(ax.figure)
    if "single_contact" in secs:
        fig, axs = plt.subplots(1, 4, figsize=(19, 4.3))
        plot_single_contact(res, axs)
        n = res["single_contact/counts"]
        fig.suptitle("Single early other-spout contact vs a run of two or more (first other-spout lick < 1 s; the lick "
                     "table has no contact duration, so timing only)", fontsize=10)
        fig.tight_layout(); fig.savefig(os.path.join(fig_dir, "11_single_contact.png"), dpi=130)
        plt.close(fig)
    if "robustness" in secs and "robustness/robustness" in res:
        rob = res["robustness/robustness"]
        for i, h in enumerate(rob["headline"].drop_duplicates()):
            ax = plot_robustness(res, h)
            ax.figure.tight_layout()
            ax.figure.savefig(os.path.join(fig_dir, f"12_robustness_{i:02d}.png"), dpi=130)
            plt.close(ax.figure)


def _write(df: pd.DataFrame, path_stem: str):
    """A table as CSV, or as parquet when it holds arrays (trace columns, written as lists) or > 50,000 rows."""
    arr = [c for c in df.columns if df[c].dtype == object and len(df) and isinstance(df[c].iloc[0], np.ndarray)]
    if arr or len(df) > 50000:
        df = df.copy()
        for c in arr:
            df[c] = df[c].map(lambda a: np.asarray(a, float).tolist())
        df.to_parquet(path_stem + ".parquet", index=False)
    else:
        df.to_csv(path_stem + ".csv", index=False)


def main(out_dir: Optional[str] = None, settings: Settings = Settings(), data_dir: str = DATA_DIR,
         me_root: str = ME_ROOT, sections: Optional[Sequence[str]] = None, n_jobs: int = 1) -> Dict[str, pd.DataFrame]:
    """Run, then write every table (``<out_dir>/<section>/<table>.csv`` or ``.parquet``), the figures
    (``<out_dir>/fig/<group>/*.png``), ``settings.json`` (the full settings and, per run, the sections and the
    behaviour settings the sections used) and the log (``<out_dir>/logs/``)."""
    import matplotlib
    matplotlib.use("Agg")
    out_dir = out_dir or MAIN_DIR
    os.makedirs(os.path.join(out_dir, "logs"), exist_ok=True)
    log_path = os.path.join(out_dir, "logs", "run_log.txt")

    def log(msg):
        _log(msg, log_path)

    t0 = time.time()
    secs = list(sections or DEFAULT_SECTIONS)
    log(f"run sections {secs}")
    res = run(settings, data_dir, me_root, out_dir, secs, n_jobs, log=log)
    for k, v in res.items():
        if k.startswith("_") or not isinstance(v, pd.DataFrame):
            continue
        sec, name = k.split("/", 1)
        os.makedirs(os.path.join(out_dir, sec), exist_ok=True)
        _write(v, os.path.join(out_dir, sec, name))
    if "spout_identity" in secs:
        with open(os.path.join(out_dir, "spout_identity", "suspect_evidence.md"), "w") as fh:
            fh.write(spout_identity_text(res))
    log(f"tables written {time.time() - t0:.0f}s")
    objs = res["_objects"]
    groups = {SECTIONS[x][0] for x in secs}
    for g in groups:
        fd = os.path.join(out_dir, "fig", g)
        os.makedirs(fd, exist_ok=True)
        if g == "phase0":
            figures_phase0(res, fd, settings, secs)
        elif g == "behavior":
            figures_behavior(res, fd, objs["behavior_settings"])
        elif g == "predict":
            figures_predict(res, fd)
        elif g == "neural":
            figures_neural(objs["neural"], fd, settings.neural, secs)
        elif g == "phase2":
            figures_phase2(res, fd, secs)
    log(f"figures written {time.time() - t0:.0f}s")
    path = os.path.join(out_dir, "settings.json")
    old = json.load(open(path)) if os.path.exists(path) else {}
    runs = old.get("runs", []) + [dict(sections=secs, run_s=round(time.time() - t0, 1), n_jobs=n_jobs,
                                       behavior_settings_used=_jsonable(objs.get("behavior_settings")),
                                       time=time.strftime("%Y-%m-%d %H:%M:%S"))]
    with open(path, "w") as fh:
        json.dump(dict(settings=_jsonable(settings), data_dir=data_dir, me_root=me_root, runs=runs), fh, indent=1,
                  default=str)
    return res


# --------------------------------------------------------------------------------------
# script entry point
#
# Usage. Run from ``code/dane``; as a module, because the file uses absolute imports of ``shared``. Set the job's
# environment first (outputs go under DANE_SCRATCH):
#
#     export DANE_SCRATCH=/root/capsule/scratch/dane/regret_licks OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
#            OPENBLAS_NUM_THREADS=1 MPLBACKEND=Agg
#
# From the command line:
#
#     python -m analysis.regret_licks                                   # every section but robustness -> <DANE_SCRATCH>/main/
#     python -m analysis.regret_licks --sections incidence timing        # some sections
#     python -m analysis.regret_licks --sections robustness --n-jobs 2   # the robustness table
#     python -m analysis.regret_licks --rebuild --n-jobs 4               # rebuild the event tables first
#
# From Python or a notebook:
#
#     from analysis import regret_licks as rl
#     res = rl.run(sections=["incidence"])            # dict of tidy tables, no plotting
#     rl.main()                                       # tables, PNGs and settings.json
#     s = rl.Settings(); s2 = dataclasses.replace(s, behavior=dataclasses.replace(s.behavior, early_boundary_s=1.5))
#     from shared import regret_events as rev
#     tabs = rev.load_tables(which=("trials", "licks"))  # the event and lick tables (key-checked)
#     rec = rev.load_record("808057_2025-08-22")         # one session's record (all 296 sessions are cached)
#
# ``sections`` are the keys of ``SECTIONS`` (default: all but robustness). ``n_jobs`` = worker processes over mice in
# the prediction sections (one BLAS thread each). Tables go to ``<out_dir>/<section>/``, figures to
# ``<out_dir>/fig/<group>/``; ``out_dir`` defaults to ``<DANE_SCRATCH>/main``. The event tables are read from
# ``<DANE_SCRATCH>/events`` and never rebuilt unless ``--rebuild``.
#
# Importing this module defines functions only; nothing below runs.
# --------------------------------------------------------------------------------------
if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description="Regret licks (every section; see the module docstring)")
    ap.add_argument("--out-dir", default=None)
    ap.add_argument("--data-dir", default=DATA_DIR)
    ap.add_argument("--me-root", default=ME_ROOT)
    ap.add_argument("--sections", nargs="*", default=None, choices=list(SECTIONS))
    ap.add_argument("--rebuild", action="store_true")
    ap.add_argument("--n-jobs", type=int, default=1)
    a = ap.parse_args()
    main(a.out_dir, Settings(rebuild=a.rebuild), a.data_dir, a.me_root, a.sections, a.n_jobs)
