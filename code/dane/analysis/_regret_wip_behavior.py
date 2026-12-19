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
SECTIONS = {"incidence": section_incidence, "timing": section_timing, "definitions": section_definitions}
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
