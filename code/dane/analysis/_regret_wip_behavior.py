"""Regret licks, workstream A (Phase 1): the behavioural description (question 1). Work in progress.

What regret licks are and when they occur: how often, how soon after the failure, after how many chosen-spout
licks, in which mice, sessions and task states, and a proposed working definition with alternatives side by side.
Every regret-lick result is drawn next to the same quantity after REWARDED choices (the base rate of going to the
other spout between trials).

The regret lick of a trial and the trial sets come only from :mod:`shared.regret_events`
(``trial_sets(trials, TrialSetRule)``, ``first_other_lick(trials, licks, RegretDefinition)``,
``licks_in_window``); :class:`BehaviorSettings` holds the rule and the definitions, so a variant is a settings
change. Window lick rates (section ``timing``) and lick sequences (section ``sequence``) read the kept licks of the
same identity rule through ``regret_events._interval_licks`` plus the choice lick.

Sections (``section_<name>(events, licks, settings) -> dict[str, DataFrame]``, no plotting)
------------------------------------------------------------------------------------------
``incidence``    1. fraction of failures / successes with an other-spout lick before the next go cue (any, early,
                 late): pooled, per mouse, per session; Wilcoxon across mice; auto-water sensitivity.
``timing``       2. Kaplan-Meier time to the first other-spout lick, censored at the next go cue; hazard per bin
                 and the failure / success hazard ratio; lick rates aligned to the choice and to the next cue;
                 the data-derived boundary between the early (failure-specific) and late (between-trial) classes.
``sequence``     3. the lick sequence: chosen-spout licks before, the gap, the run of other-spout licks, the
                 return, the class of the first other-spout lick (run / touch inside a chosen train / touch then
                 back / single), the most frequent spout sequences.
``mice``         4. per mouse, over sessions, within session, by task variant, by chosen side and side bias.
``states``       5. incidence by task state (binned per mouse) and one descriptive logistic model per mouse.
``next_choice``  6. P(switch on the next answered trial) with vs without, raw only; by latency bin.
``definitions``  7. candidate definitions side by side (incidence after failure and success, ratio, P(switch)).

``main(out_dir=...)`` writes ``<out_dir>/<section>/<table>.csv`` (big frames parquet), ``<out_dir>/fig/*.png`` and
``settings.json``.
"""
from __future__ import annotations

import dataclasses
import json
import os
import time
from dataclasses import dataclass, field
from typing import Dict, Optional, Sequence

import numpy as np
import pandas as pd
from scipy import stats as sps

from shared import regret_events as rev
from shared import stats as sst

OUT_DIR = os.path.join(rev._paths.SCRATCH, "behavior")

#: colours (Okabe-Ito, as analysis/regret_licks.py): outcome and spout identity
COLOR = {"success": "#E69F00", "failure": "#555555", "chosen": "#333333", "other": "#009E73", "cue": "#0072B2",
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


def trial_frame(trials: pd.DataFrame, licks: pd.DataFrame, settings: BehaviorSettings,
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
    df = trial_frame(events, licks, settings)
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
    sens = trial_frame(events, licks, settings, rule=settings.sensitivity_rule, extra=("auto_water",))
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
    df = trial_frame(events, licks, settings, extra=("next_delay_resets", "cue_postponed_s"))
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
    df = trial_frame(events, licks, settings, definition=d)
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
    df = trial_frame(events, licks, settings, extra=("n_trials_session",))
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
    var = trial_frame(events, licks, settings,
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
    df = trial_frame(events, licks, settings, extra=(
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
    df = trial_frame(events, licks, settings)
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
        df = trial_frame(events, licks, settings, definition=d)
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
def _ax(ax, size=(4.5, 3.2)):
    import matplotlib.pyplot as plt
    if ax is None:
        _, ax = plt.subplots(figsize=size)
    ax.spines[["top", "right"]].set_visible(False)
    return ax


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
    ax.scatter(np.zeros(len(w)), w.success, color=COLOR["success"], s=14, zorder=3)
    ax.scatter(np.ones(len(w)), w.failure, color=COLOR["failure"], s=14, zorder=3)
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
    ax.scatter(w.success, w.failure, s=8, color=COLOR["failure"], alpha=0.6)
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
            ax.bar(x, v.mean(), 0.33, color=COLOR[g], alpha=0.8, label=f"after {g}" if i == 0 else None)
            ax.scatter(np.full(len(v), x) + np.random.default_rng(0).uniform(-0.07, 0.07, len(v)), v, s=6, color="k",
                       zorder=3)
    b = tables.get("_settings").early_boundary_s if "_settings" in tables else np.nan
    ax.set_xticks([0, 1, 2], [f"early\n(< {b:.2g} s)", f"late\n(>= {b:.2g} s)", "any"])
    ax.set_ylabel("fraction of trials (mouse means)")
    ax.legend(frameon=False, fontsize=8)
    ax.set_title("class of the first other-spout lick", fontsize=9)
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
            ax.plot(y.t, 1 - y.surv, color=COLOR[g], lw=0.5, alpha=0.35)
        s = tables["timing/km_summary"]
        s = s[(s.group == g) & (s.t <= tmax)]
        ax.plot(s.t, 1 - s["mean"], color=COLOR[g], lw=2.2, label=f"after {g} (mean of {int(s.n_mice.iloc[0])} mice)")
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
            ax.step(y.lo, y.hazard, where="post", color=COLOR[g], lw=0.4, alpha=0.15)
        s = tables["timing/hazard_summary"]
        s = s[s.hi <= tmax]
        ax.step(s.lo, s[f"hz_{g}_mean"], where="post", color=COLOR[g], lw=2.2, label=f"after {g}")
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
    ax.step(s.lo, 2 ** s.log2_hr_median, where="post", color=COLOR["cue"], lw=1.5, label="median mouse ratio")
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
            ax.step(xx, mm.to_numpy(), where="post" if align == "choice" else "pre", color=COLOR[g], lw=lw, ls=ls,
                    label=f"{g}, {'other' if sp == 'O' else 'chosen'} spout")
    ax.set_yscale("log")
    ax.set_ylim(1e-2, 10)
    if align == "choice":
        ax.set_xlabel("time from choice lick (s)")
    else:
        ax.axvspan(-1, 0, color=COLOR["cue"], alpha=0.12, lw=0, label="last delay window (no licks possible)")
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
        ax.step(-mm.index.to_numpy(), mm.to_numpy(), where="pre", color=COLOR[g], lw=2, label=f"after {g}")
    ax.axvspan(-1, 0, color=COLOR["cue"], alpha=0.12, lw=0, label="last delay window")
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
    ax.bar(x - 0.2, [ci.loc[c, "mean_a"] * 100 for c in names], 0.4, color=COLOR["failure"], label="after failure")
    ax.bar(x + 0.2, [ci.loc[c, "mean_b"] * 100 for c in names], 0.4, color=COLOR["success"], label="after success")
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
        ax.plot(x.value, x.frac, ls, marker="o", ms=3, color=COLOR[g],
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
        ax.step(x.lo, x.frac / (x.hi - x.lo), where="post", ls=ls, color=COLOR[g], lw=1.6,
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
        ax.bar(x + (j - 1.5) * 0.2, w.loc[order, (k, g)], 0.2, color=COLOR[g], hatch=hatch, edgecolor="w", lw=0,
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
            ax.plot(y.session_ordinal, y[measure], color=COLOR[g], lw=0.5, alpha=0.4)
        mm = x.groupby("session_ordinal")[measure].mean()
        cnt = x.groupby("session_ordinal").size()
        mm = mm[cnt >= 5]
        ax.plot(mm.index, mm.to_numpy(), color=COLOR[g], lw=2.2, label=f"after {g} (ordinals with >= 5 mice)")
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
            ax.plot(y.frac_bin, y[measure], color=COLOR[g], lw=0.5, alpha=0.4)
        mm = x.groupby("frac_bin")[measure].mean()
        ax.plot(mm.index, mm.to_numpy(), "o-", color=COLOR[g], lw=2.2, label=f"after {g}")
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
            ax.plot([0 + off, 1 + off], [r.immediate, r.delay], "o-", color=COLOR[g], lw=0.8, ms=4)
        ax.plot([], [], "o-", color=COLOR[g], label=f"after {g}")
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
            ax.plot([off, 1 + off], [r["preferred"], r["non-preferred"]], color=COLOR[g], lw=0.7, alpha=0.6)
        ax.plot([off, 1 + off], [x["preferred"].mean(), x["non-preferred"].mean()], "o-", color=COLOR[g], lw=2.2,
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
            ax.plot(y.x_mean, y[measure], color=COLOR[g], lw=0.4, alpha=0.35)
        mm = x.groupby("bin").agg(xm=("x_mean", "mean"), ym=(measure, "mean"))
        ax.plot(mm.xm, mm.ym, "o-", color=COLOR[g], lw=2, ms=3)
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
            ax.scatter(np.full(len(v), i + off) + rng.uniform(-0.05, 0.05, len(v)), v, s=5, color=COLOR[g], alpha=0.6)
            ax.plot([i + off - 0.12, i + off + 0.12], [v.mean()] * 2, color=COLOR[g], lw=2.5)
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
                ax.plot([xs, xs + 0.6], [r["none"], r["with"]], color=COLOR[g], lw=0.6, alpha=0.6)
            ax.plot([xs, xs + 0.6], [x["none"].mean(), x["with"].mean()], "o-", color=COLOR[g], lw=2.5)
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
            ax.plot(y.p, y.p_switch, color=COLOR[g], lw=0.4, alpha=0.4)
        mm = x.groupby("lat_bin").p_switch.mean()
        mm = mm.reindex([o for o in order if o in mm.index])
        ax.plot([pos[o] for o in mm.index], mm.to_numpy(), "o-", color=COLOR[g], lw=2.2, label=f"after {g}")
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


def plot_raster(events: pd.DataFrame, licks: pd.DataFrame, subject: str, settings: BehaviorSettings, ax=None,
                group: str = "failure"):
    """Kept licks by spout around a random sample of a mouse's failures (or successes), sorted by the first
    other-spout latency (default definition); trials without one at the bottom, sorted by the next cue."""
    ax = _ax(ax, (4, 6))
    df = trial_frame(events, licks, settings)
    df = df[(df.subject == subject) & (df.group == group)]
    rng = np.random.default_rng(settings.seed)
    pick = df.iloc[rng.choice(len(df), min(settings.raster_trials, len(df)), replace=False)]
    pick = pick.assign(k1=np.where(pick.has_event, pick.event_lat, np.inf)).sort_values(["k1", "censor_s"])
    st = _stream(licks, settings.definition.rule)
    st = st.merge(pick[["ses_idx", "trial"]].assign(row=np.arange(len(pick))), on=["ses_idx", "trial"])
    lo, hi = settings.raster_window_s
    st = st[(st.t_from_choice >= lo) & (st.t_from_choice <= hi)]
    for sp, c in (("C", COLOR["chosen"]), ("O", COLOR["other"])):
        x = st[st.spout_rel == sp]
        ax.scatter(x.t_from_choice, x.row, s=4 if sp == "C" else 7, marker="|" if sp == "C" else "o", color=c, lw=0.8)
    ax.scatter(pick.censor_s.clip(upper=hi), np.arange(len(pick)), marker="|", s=25, color=COLOR["cue"])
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
            ax.bar(x, v.mean(), 0.34, color=COLOR[g], alpha=0.85, label=f"after {g}" if i == 0 else None)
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
        ax.scatter([i + 0.15], [x.p_switch_with.mean()], color=COLOR["other"], edgecolor="k", zorder=3, s=20)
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
SECTIONS = {"incidence": section_incidence, "timing": section_timing, "sequence": section_sequence,
            "mice": section_mice, "states": section_states, "next_choice": section_next_choice,
            "definitions": section_definitions}
ORDER = ("incidence", "timing", "sequence", "mice", "states", "next_choice", "definitions")


def run(settings: BehaviorSettings = BehaviorSettings(), sections: Optional[Sequence[str]] = None,
        tables: Optional[dict] = None) -> dict:
    """Load the event and lick tables (key-checked) and run the sections in order. When ``boundary_from_data`` the
    early boundary of the settings is replaced by section ``timing``'s data-derived boundary before the sections
    after it; the settings used are returned under ``_settings``."""
    tabs = tables or rev.load_tables(which=("trials", "licks"))
    events, licks = tabs["trials"], tabs["licks"]
    secs = [s for s in ORDER if s in (sections or SECTIONS) and s in SECTIONS]
    if settings.boundary_from_data and "timing" not in secs and any(ORDER.index(s) > 1 for s in secs):
        secs = ["timing"] + secs
    res = {}
    for name in secs:
        if name == "incidence" and settings.boundary_from_data and "timing" in secs:
            continue   # run after the boundary is known
        out = SECTIONS[name](events, licks, settings)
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


def _jsonable(o):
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


def main(out_dir: Optional[str] = None, settings: BehaviorSettings = BehaviorSettings(),
         sections: Optional[Sequence[str]] = None) -> dict:
    """Run, then write tables (``<out_dir>/<section>/<table>.csv``; frames over 50,000 rows as parquet), figures
    (``<out_dir>/fig/*.png``) and ``settings.json``."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    out_dir = out_dir or OUT_DIR
    t0 = time.time()
    res = run(settings, sections)
    s = res["_settings"]
    fig_dir = os.path.join(out_dir, "fig")
    os.makedirs(fig_dir, exist_ok=True)
    for k, v in res.items():
        if k.startswith("_"):
            continue
        sec, name = k.split("/")
        d = os.path.join(out_dir, sec)
        os.makedirs(d, exist_ok=True)
        if len(v) > 50000:
            v.to_parquet(os.path.join(d, f"{name}.parquet"), index=False)
        else:
            v.to_csv(os.path.join(d, f"{name}.csv"), index=False)

    def save(fig, name):
        fig.tight_layout()
        fig.savefig(os.path.join(fig_dir, f"{name}.png"), dpi=130)
        plt.close(fig)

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
            plot_raster(res["_events"], res["_licks"], m, s, axs[0, j], "failure")
            plot_raster(res["_events"], res["_licks"], m, s, axs[1, j], "success")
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
    with open(os.path.join(out_dir, "settings.json"), "w") as fh:
        json.dump(dict(settings=_jsonable(s), settings_given=_jsonable(settings), sections=sorted(have),
                       run_s=round(time.time() - t0, 1)), fh, indent=1, default=str)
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
if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description="Regret licks, behavioural description (workstream A)")
    ap.add_argument("--out-dir", default=None)
    ap.add_argument("--sections", nargs="*", default=None)
    a = ap.parse_args()
    main(a.out_dir, BehaviorSettings(), a.sections)
