"""Regret licks: what they are, when they occur, what predicts a switch, and their DA / NE correlates.

A *regret lick* is a lick on the spout NOT chosen, after an unrewarded choice, before the next go cue. The event and
lick tables, the identity rules for licks and the session records live in :mod:`shared.regret_events`; this file
holds the sections of the analysis. Phase 0 (2026-12-19) adds three sections:

``task_facts`` (primary)    the task as the raw data show it: when water comes after the choice lick and when its
                            absence is knowable; the periods between a choice and the next go cue and their programmed
                            durations; the delay-reset rule (a lick in the delay window restarts the ITI, so licking
                            postpones the next cue); task variants (all Uncoupled Baiting; 13 reward-delay sessions);
                            what ``bait_*`` and the model columns on a row mean; auto water; no-response trials.
``lick_qc`` (primary)       inter-lick intervals on the same versus different spouts; near-simultaneous cross-spout
                            pairs; one-lick intrusions inside a train on the other spout; what the shared 40 ms rule and
                            the identity rules remove; per-session lickometer oddities.
``events`` (primary)        builds (or loads, after the key check) the event table, the lick table and the counts; raw
                            first-other-spout-lick latencies after unrewarded and rewarded choices, per mouse.

Every choice sits in :class:`Settings` (the event definitions in its :class:`shared.regret_events.EventSettings`).
``run`` returns tidy tables and does no plotting; ``plot_*`` draw one panel each; ``main`` writes tables, PNGs and
``settings.json`` to ``<out_dir>/`` (tables in ``events/``, figures in ``events/fig/``).
"""
from __future__ import annotations

import dataclasses
import json
import os
import time
from dataclasses import dataclass, field
from typing import Callable, Dict, Optional, Sequence

import numpy as np
import pandas as pd

from shared import regret_events as rev

DATA_DIR = rev.DATA_DIR
ME_ROOT = rev.ME_ROOT
OUT_DIR = rev._paths.SCRATCH            # /root/capsule/scratch/dane/regret_licks with DANE_SCRATCH set

#: colours (Okabe-Ito): outcome and spout identity; signals use shared.style when they are drawn
COLOR = {"success": "#E69F00", "failure": "#7f7f7f", "chosen": "#333333", "other": "#009E73",
         "cue": "#0072B2", "rule": ["#333333", "#009E73", "#CC79A7"]}


@dataclass(frozen=True)
class Settings:
    """Every analytic choice of the regret-lick analysis (Phase 0 sections).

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
    example_sessions_per_mouse, example_mice : int
        Rasters: sessions of this many mice, the session with the most failures of each.
    raster_window_s : tuple
        s from the choice lick drawn in the rasters.
    latency_bins_s : tuple
        Log-spaced latency bin edges for the first-other-lick figure (10 ms to 60 s).
    """
    events: rev.EventSettings = field(default_factory=rev.EventSettings)
    rebuild: bool = False
    ili_bins_s: tuple = tuple(np.round(np.logspace(-5, 1, 61), 8))
    silent_spout_frac: float = 0.02
    max_rate_hz: float = 13.0
    example_mice: int = 4
    raster_window_s: tuple = (-1.0, 12.0)
    latency_bins_s: tuple = tuple(np.round(np.logspace(-2, np.log10(60), 41), 5))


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


#: name -> (function, role)
SECTIONS: Dict[str, tuple] = {
    "task_facts": (section_task_facts, "primary"),
    "lick_qc": (section_lick_qc, "primary"),
    "events": (section_events, "primary"),
}


def run(settings: Settings = Settings(), data_dir: str = DATA_DIR, me_root: str = ME_ROOT,
        out_dir: Optional[str] = None, sections: Optional[Sequence[str]] = None, n_jobs: int = 4) -> Dict[str, pd.DataFrame]:
    """Every section's tables (``<section>/<table>`` keys) plus ``inputs`` (the event tables). No plotting."""
    out_dir = out_dir or OUT_DIR
    inputs = load_inputs(settings, data_dir, me_root, os.path.join(out_dir, "events"), n_jobs=n_jobs)
    res = {"_inputs": inputs}
    for name in (sections or list(SECTIONS)):
        fn, _ = SECTIONS[name]
        for k, v in fn(inputs, settings).items():
            res[f"{name}/{k}"] = v
    return res


# --------------------------------------------------------------------------------------
# plots (one panel each; ax=None makes a figure)
# --------------------------------------------------------------------------------------
def _ax(ax, size=(4.5, 3.2)):
    import matplotlib.pyplot as plt
    if ax is None:
        _, ax = plt.subplots(figsize=size)
    ax.spines[["top", "right"]].set_visible(False)
    return ax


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


# --------------------------------------------------------------------------------------
# main
# --------------------------------------------------------------------------------------
def _jsonable(o):
    if dataclasses.is_dataclass(o):
        return {k: _jsonable(v) for k, v in dataclasses.asdict(o).items()}
    if isinstance(o, dict):
        return {k: _jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_jsonable(v) for v in o]
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    return o


def main(out_dir: Optional[str] = None, settings: Settings = Settings(), data_dir: str = DATA_DIR, me_root: str = ME_ROOT,
         sections: Optional[Sequence[str]] = None, n_jobs: int = 4) -> Dict[str, pd.DataFrame]:
    """Run, then write every table (``<out_dir>/events/<section>/<table>.csv``; big frames as parquet), the figures
    (``<out_dir>/events/fig/*.png``) and ``settings.json``."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    out_dir = out_dir or OUT_DIR
    t0 = time.time()
    res = run(settings, data_dir, me_root, out_dir, sections, n_jobs)
    ev = os.path.join(out_dir, "events")
    fig_dir = os.path.join(ev, "fig")
    os.makedirs(fig_dir, exist_ok=True)
    for k, v in res.items():
        if k.startswith("_"):
            continue
        sec, name = k.split("/")
        d = os.path.join(ev, sec)
        os.makedirs(d, exist_ok=True)
        if len(v) > 20000:
            v.to_parquet(os.path.join(d, f"{name}.parquet"), index=False)
        else:
            v.to_csv(os.path.join(d, f"{name}.csv"), index=False)
    secs = sections or list(SECTIONS)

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
    with open(os.path.join(ev, "settings.json"), "w") as fh:
        json.dump(dict(settings=_jsonable(settings), data_dir=data_dir, me_root=me_root, sections=list(secs),
                       run_s=round(time.time() - t0, 1), table_build_s=None if not np.isfinite(res["_inputs"]["build_s"]) else round(res["_inputs"]["build_s"], 1)), fh, indent=1, default=str)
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
#     python -m analysis.regret_licks                                  # every section, all sessions and mice
#     python -m analysis.regret_licks --sections task_facts lick_qc    # some sections
#     python -m analysis.regret_licks --rebuild --n-jobs 4             # rebuild the event tables first
#     python -m analysis.regret_licks --out-dir /root/capsule/scratch/dane/regret_licks
#
# From Python or a notebook:
#
#     from analysis import regret_licks as rl
#     res = rl.run()                                  # dict of tidy tables, no plotting
#     rl.main()                                       # tables, PNGs and settings.json
#     rl.main(sections=["events"])                    # one section
#     from shared import regret_events as rev
#     tabs = rev.load_tables(which=("trials", "licks"))  # the event and lick tables (key-checked)
#     rec = rev.load_record("808057_2025-08-22")         # one session's record (all 296 sessions are cached)
#
# ``sections`` are the keys of ``SECTIONS``: task_facts, lick_qc, events (default: all). ``n_jobs`` is at most 4.
# Tables go to ``<out_dir>/events/<section>/``, the event tables to ``<out_dir>/events/``, figures to
# ``<out_dir>/events/fig/``; ``out_dir`` defaults to DANE_SCRATCH. Subsets of mice are filters on the tables
# (column ``subject``); the tables always hold every session.
#
# Importing this module defines functions only; nothing below runs.
# --------------------------------------------------------------------------------------
if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description="Regret licks (Phase 0: task facts, lick QC, event tables)")
    ap.add_argument("--out-dir", default=None)
    ap.add_argument("--data-dir", default=DATA_DIR)
    ap.add_argument("--me-root", default=ME_ROOT)
    ap.add_argument("--sections", nargs="*", default=None, choices=list(SECTIONS))
    ap.add_argument("--rebuild", action="store_true")
    ap.add_argument("--n-jobs", type=int, default=4)
    a = ap.parse_args()
    main(a.out_dir, Settings(rebuild=a.rebuild), a.data_dir, a.me_root, a.sections, a.n_jobs)
