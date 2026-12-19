"""Regret licks: the one event table, the long lick table and the session-record cache (Phase 0, 2026-12-19).

A *regret lick* is a lick on the spout NOT chosen, after an unrewarded choice and before the next go cue. Every
regret-lick analysis (``analysis/regret_licks.py``, ``analysis/regret_licks_supp.py``) reads the tables built here,
so the definitions live in one place, in :class:`EventSettings`.

Task facts the definitions rest on (measured on all 296 sessions of ``DANE_bilateral``; ``regret_licks`` section
``task_facts``)
----------------------------------------------------------------------------------------------------------------------
* One trial is ``bonsai_start -> ITI (ITI_duration) -> delay (delay_duration = 1 s) -> go cue -> response window
  (1 s) -> choice lick -> reward consumption (3 s from the outcome) -> bonsai_stop = next trial's bonsai_start``.
  So the interval from a choice to the next go cue is: the rest of this trial's consumption period, then the NEXT
  row's ITI and delay.
* A lick inside the delay window restarts the ITI (the full ``ITI_duration`` of that row, then the 1 s delay); licks
  in the ITI or the consumption period change nothing. Licking therefore postpones the next go cue: the censoring
  time of a regret lick depends on licking. :func:`simulate_cue` reproduces every go cue from the raw licks.
* Water at an earned choice arrives ~2 ms after the choice lick, except in 13 *reward-delay sessions* (5 mice),
  where it comes after a random delay (0-1 s or 1-8 s) whether or not the mouse licks; there the mouse cannot know
  at the choice that no water will come. ``reward_delay_type`` names the session's variant.
* Auto water (``extra_reward``, the ``manual`` reward type) comes ~20 ms after the go cue, before the choice.

Spout identity (``lick_qc`` section): the lickometer gives 1,856 left/right pairs within 1 ms of each other (median
0.1 ms; same-spout intervals are never below 1 ms), and other-spout contacts that sit inside one cycle of a
regular train on the other spout. The rules, all carried as flags in the lick table:

``r40``      the shared rule only: 40 ms refractory on the merged left+right stream, each choice lick kept
             (:func:`shared.trial_table.kept_lick_mask`).
``default``  ``r40`` and not ``xtalk_sim`` (the later member of a cross-spout pair < ``xtalk_sim_s`` apart, or the
             earlier one when the later is the choice lick) and not ``intrusion`` (a lick whose neighbours in the
             ``r40`` stream, without ``xtalk_sim``, are both on the other spout and less than ``intrusion_span_s``
             apart: the other spout's train went on at its normal rhythm, so this contact was not a separate lick).
``strict``   ``default`` with the intrusion span widened to ``intrusion_span_strict_s`` (one-lick visits within
             about two lick cycles are dropped too).

Tables (``<out_dir>/``; :func:`build_tables`, read with :func:`load_tables`)
-------------------------------------------------------------------------------
``trials.parquet``      one row per responded trial of every session (nothing dropped; filters are flags)
``licks.parquet``       one row per lick of every session (nothing dropped)
``all_trials.parquet``  one row per trial (responded or not): the raw timing columns, the simulated go cue
``water.parquet``       one row per water-delivery event, matched to what caused it
``counts.csv``          n at every step;  ``columns.md``  one line per column;  ``key.json``  what built them

Session records (:func:`build_records`, read with :func:`load_records` / :func:`load_record`): every session of the
asset (FIP channels z-scored on the 20 Hz stored grid, bottom-camera ME where usable), one pickle per session plus
``index.parquet`` and ``key.json`` under ``<SCRATCH>/records/``.
"""
from __future__ import annotations

import dataclasses
import json
import os
import pickle
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from shared import paths as _paths
from shared import behavior as bh
from shared import config as cfg
from shared import fip_sessions as fsn
from shared import trial_table as s4
from shared.motion_energy import me_sessions
from shared.selection import session_table_from_asset

__all__ = ["EventSettings", "RULES", "TABLE_DIR", "RECORDS_DIR", "DATA_DIR", "ME_ROOT", "read_session",
           "lick_stream", "simulate_cue", "session_tables", "build_tables", "load_tables", "tables_key",
           "check_tables", "StaleTables", "build_records", "load_records", "load_record", "records_index",
           "records_key", "peri_event", "COLUMNS", "TrialSetRule", "trial_sets", "RegretDefinition",
           "first_other_lick", "licks_in_window", "selftest_definitions"]

DATA_DIR = "/root/capsule/data/DANE_bilateral"
ME_ROOT = "/root/capsule/data/fip_motion_energy_aligned"
#: the event tables and the session records, under DANE_SCRATCH (shared.paths)
TABLE_DIR = os.path.join(_paths.SCRATCH, "events")
RECORDS_DIR = os.path.join(_paths.SCRATCH, "records")

#: lick identity rules: name -> column suffix in the event table
RULES = {"default": "", "r40": "_r40", "strict": "_strict"}
LEFT, RIGHT = 0, 1
LICK_EVENT = {"left_lick_time": LEFT, "right_lick_time": RIGHT}
WATER_EVENT = {"left_reward_delivery_time": LEFT, "right_reward_delivery_time": RIGHT}
#: df_trials columns read for the event table
RAW_TRIAL_COLS = [
    "trial", "animal_response", "earned_reward", "extra_reward", "left_reward_type", "right_reward_type",
    "goCue_start_time_in_session", "choice_time_in_session", "reward_outcome_time_in_session",
    "reward_time_in_session", "delay_start_time_in_session", "bonsai_start_time_in_session",
    "bonsai_stop_time_in_session", "ITI_duration", "delay_duration", "reward_consumption_duration",
    "response_duration", "reward_probabilityL", "reward_probabilityR", "bait_left", "bait_right",
    "auto_train_curriculum_name", "auto_train_stage", "block_min", "block_max",
    "Q_left", "Q_right", "Q_chosen", "Q_unchosen", "RPE_earned", "L_prob", "R_prob", "P_chosen", "Cprobstay",
]
MODEL_COLS = ["Q_left", "Q_right", "Q_chosen", "Q_unchosen", "RPE_earned", "L_prob", "R_prob", "P_chosen",
              "Cprobstay"]


@dataclass(frozen=True)
class EventSettings:
    """Every choice that defines the event and lick tables. A table built with other settings is refused by
    :func:`load_tables`.

    Attributes
    ----------
    version : str
        Raised when the code changes what a table holds.
    refractory_s : float
        The shared refractory on the merged left+right stream (decided rule, review L-1), s.
    choice_tol_s : float
        A lick within this many s of ``choice_time_in_session`` is the trial's choice lick
        (:func:`shared.trial_table.choice_licks`).
    xtalk_sim_s : float
        Cross-spout pairs closer than this are one contact seen on both spouts (``xtalk_sim``). The
        near-simultaneous cluster has median 0.1 ms; same-spout intervals never go below 1 ms.
    intrusion_span_s : float
        ``intrusion`` (default rule): neighbours on the other spout less than this far apart. 0.25 s is the 95th
        percentile of same-spout inter-lick intervals (median lick cycle 0.164 s), i.e. one lick cycle.
    intrusion_span_strict_s : float
        The same for the ``strict`` rule: 0.40 s, about two lick cycles.
    bout_gap_s : float
        Lick bouts split at longer gaps (:data:`shared.trial_table.BOUT_GAP_S`).
    reward_delay_min_s : float
        A session whose median delay from the choice lick to earned water exceeds this is a reward-delay session.
    exclude_auto_water, exclude_after_auto_water, exclude_reward_delay_sessions : bool
        The default ``failure`` / ``success`` flags leave these trials out (the ingredients stay as columns).
    sim_tol_s : float
        :func:`simulate_cue` agrees with the recorded go cue when within this many s.
    """
    version: str = "regret_events 2026-12-19 v2: last trial (no next cue) out of failure/success, its lick columns missing"
    refractory_s: float = s4.REFRACTORY_V2_S
    choice_tol_s: float = 1e-3
    xtalk_sim_s: float = 1e-3
    intrusion_span_s: float = 0.25
    intrusion_span_strict_s: float = 0.40
    bout_gap_s: float = s4.BOUT_GAP_S
    reward_delay_min_s: float = 0.010
    exclude_auto_water: bool = True
    exclude_after_auto_water: bool = True
    exclude_reward_delay_sessions: bool = True
    sim_tol_s: float = 0.05


def _flag(x) -> np.ndarray:
    """A 0/1, bool or None column as plain bool (missing = False)."""
    return np.array([bool(v) if v is not None and v == v else False for v in pd.Series(x).tolist()], bool)


# --------------------------------------------------------------------------------------
# reading one session
# --------------------------------------------------------------------------------------
def read_session(path: str) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Raw ``(trials, licks, water)`` of one session folder.

    ``trials``: :data:`RAW_TRIAL_COLS` present (model columns missing -> NaN), sorted by trial. ``licks``:
    ``time, spout`` (0 left, 1 right), the lick rows of ``df_events`` in their stored order, stably sorted by time
    (the order :mod:`shared.trial_table` uses). ``water``: ``time, spout`` of the reward-delivery rows.
    """
    import pyarrow.parquet as pq
    tf = os.path.join(path, "df_trials.parquet")
    present = set(pq.ParquetFile(tf).schema_arrow.names)
    tr = pd.read_parquet(tf, columns=[c for c in RAW_TRIAL_COLS if c in present])
    for c in RAW_TRIAL_COLS:
        if c not in tr:
            tr[c] = np.nan
    tr = tr.sort_values("trial").reset_index(drop=True)
    ev = pd.read_parquet(os.path.join(path, "df_events.parquet"), columns=["timestamps", "event"])
    lk = ev[ev["event"].isin(list(LICK_EVENT))].sort_values("timestamps", kind="stable")
    licks = pd.DataFrame(dict(time=lk["timestamps"].to_numpy(float), spout=lk["event"].map(LICK_EVENT).to_numpy(int)))
    wt = ev[ev["event"].isin(list(WATER_EVENT))].sort_values("timestamps", kind="stable")
    water = pd.DataFrame(dict(time=wt["timestamps"].to_numpy(float), spout=wt["event"].map(WATER_EVENT).to_numpy(int)))
    return tr, licks, water


def lick_stream(licks: pd.DataFrame, trials: pd.DataFrame, s: EventSettings = EventSettings()) -> pd.DataFrame:
    """Every lick of a session with the identity flags (module docstring).

    Parameters
    ----------
    licks : DataFrame
        ``time, spout``, sorted by time (:func:`read_session`).
    trials : DataFrame
        The session's ``df_trials`` (``choice_time_in_session``, ``animal_response``, ...).

    Returns
    -------
    DataFrame
        ``time, spout, is_choice_lick, kept_40ms, xtalk_sim, intrusion, intrusion_strict, kept_default, kept_r40,
        kept_strict, dt_prev_any, dt_prev_other`` (gap to the previous lick on either / the other spout, raw stream).
    """
    t = licks["time"].to_numpy(float)
    sp = licks["spout"].to_numpy(int)
    n = len(t)
    choice_t = np.where(trials["animal_response"].to_numpy(float) < 2,
                        trials["choice_time_in_session"].to_numpy(float), np.nan)
    is_choice = s4.choice_licks(t, choice_t, tol=s.choice_tol_s)
    kept40 = s4.kept_lick_mask(t, trials, refractory_s=s.refractory_s)
    # near-simultaneous cross-spout pairs: the later member is the echo, unless it is the choice lick
    xt = np.zeros(n, bool)
    if n > 1:
        pair = (np.diff(t) < s.xtalk_sim_s) & (sp[1:] != sp[:-1])
        for i in np.where(pair)[0]:
            if is_choice[i + 1] and not is_choice[i]:
                xt[i] = True
            else:
                xt[i + 1] = True
    base = kept40 & ~xt

    def intrusions(span):
        idx = np.where(base)[0]
        out = np.zeros(n, bool)
        if len(idx) < 3:
            return out
        tt, ss = t[idx], sp[idx]
        k = np.arange(1, len(idx) - 1)
        hit = (ss[k - 1] != ss[k]) & (ss[k + 1] != ss[k]) & (tt[k + 1] - tt[k - 1] < span) & ~is_choice[idx[k]]
        out[idx[k[hit]]] = True
        return out

    intr, intr_strict = intrusions(s.intrusion_span_s), intrusions(s.intrusion_span_strict_s)
    dt_prev = np.r_[np.nan, np.diff(t)]
    last_other = np.full(n, np.nan)
    last = {LEFT: np.nan, RIGHT: np.nan}
    for i in range(n):
        last_other[i] = t[i] - last[1 - sp[i]]
        last[sp[i]] = t[i]
    return pd.DataFrame(dict(
        time=t, spout=sp, is_choice_lick=is_choice, kept_40ms=kept40, xtalk_sim=xt, intrusion=intr,
        intrusion_strict=intr_strict, kept_default=base & ~intr, kept_r40=kept40, kept_strict=base & ~intr_strict,
        dt_prev_any=dt_prev, dt_prev_other=last_other))


def simulate_cue(trials: pd.DataFrame, lick_times: np.ndarray) -> pd.DataFrame:
    """Each trial's go cue from the task rule: from ``bonsai_start``, wait ``ITI_duration``, then the delay
    (``delay_start - bonsai_start - ITI`` measured: the recorded delay start is used for the first delay window); a
    lick inside a delay window restarts the ITI from that lick. Uses every raw lick (the hardware sees them all).

    Returns
    -------
    DataFrame
        ``trial, sim_cue`` (s), ``n_resets`` (licks that restarted the ITI), ``first_delay_start``,
        ``last_delay_start`` (start of the delay window that ended in the cue), ``delay_len`` (the delay as
        measured on trials without a reset: cue - delay start).
    """
    lt = np.sort(np.asarray(lick_times, float))
    cue = trials["goCue_start_time_in_session"].to_numpy(float)
    ds0 = trials["delay_start_time_in_session"].to_numpy(float)
    bs = trials["bonsai_start_time_in_session"].to_numpy(float)
    iti = trials["ITI_duration"].to_numpy(float)
    # the delay as the rig runs it (programmed 1 s; measured 0.984 s on trials without a delay lick)
    delay_nom = trials["delay_duration"].to_numpy(float)
    rows = []
    for k in range(len(trials)):
        # ITI start offset: recorded delay start minus bonsai start minus ITI (a few ms)
        off = ds0[k] - bs[k] - iti[k]
        d = ds0[k]
        n_res = 0
        dl = delay_nom[k] - 0.016
        while True:
            j = np.searchsorted(lt, d, "left")
            if j < len(lt) and lt[j] < d + dl:
                n_res += 1
                d = lt[j] + iti[k] + off
                if n_res > 10000:
                    break
                continue
            break
        rows.append(dict(trial=trials["trial"].iat[k], sim_cue=d + dl, n_resets=n_res, first_delay_start=ds0[k],
                         last_delay_start=d))
    out = pd.DataFrame(rows)
    out["delay_len"] = cue - out["last_delay_start"].to_numpy()
    return out


# --------------------------------------------------------------------------------------
# one session -> tables
# --------------------------------------------------------------------------------------
def _block_index(tr: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray]:
    """Block number (0, 1, ...) and trials since the block began, from changes of the (pL, pR) pair."""
    pl, pr = tr["reward_probabilityL"].to_numpy(float), tr["reward_probabilityR"].to_numpy(float)
    change = np.r_[False, (pl[1:] != pl[:-1]) | (pr[1:] != pr[:-1])]
    blk = np.cumsum(change)
    first = pd.Series(np.arange(len(tr))).groupby(blk).transform("min").to_numpy()
    return blk, np.arange(len(tr)) - first


def _match_water(tr: pd.DataFrame, water: pd.DataFrame, choice_lick: np.ndarray) -> pd.DataFrame:
    """Each water-delivery event matched to its cause, within the trial whose [go cue, next go cue) holds it:
    ``earned`` (first event on the chosen side at or after the choice lick of an ``earned_reward`` trial),
    ``auto`` (an event on a side whose reward type is ``manual``), else ``unexplained``."""
    cue = tr["goCue_start_time_in_session"].to_numpy(float)
    nxt = np.r_[cue[1:], np.inf]
    w = water.copy()
    w["trial"] = pd.array([pd.NA] * len(w), dtype="Int64")
    w["kind"] = "outside trials"
    k = np.searchsorted(cue, w["time"].to_numpy(), "right") - 1
    used = np.zeros(len(w), bool)
    for i in np.unique(k[k >= 0]):
        sel = np.where(k == i)[0]
        w.loc[w.index[sel], "trial"] = int(tr["trial"].iat[i])
        w.loc[w.index[sel], "kind"] = "unexplained"
        resp = tr["animal_response"].iat[i] < 2
        if resp and bool(tr["earned_reward"].iat[i]):
            side = int(tr["animal_response"].iat[i])
            c = sel[(w["spout"].to_numpy()[sel] == side) & (w["time"].to_numpy()[sel] >= choice_lick[i] - 1e-3)
                    & ~used[sel]]
            if len(c):
                used[c[0]] = True
                w.loc[w.index[c[0]], "kind"] = "earned"
        for side, col in ((LEFT, "left_reward_type"), (RIGHT, "right_reward_type")):
            if tr[col].iat[i] == "manual":
                c = sel[(w["spout"].to_numpy()[sel] == side) & ~used[sel]]
                if len(c):
                    used[c[0]] = True
                    w.loc[w.index[c[0]], "kind"] = "auto"
    return w


def session_tables(args) -> dict:
    """``(ses_idx, subject, path, s, channels, me_ok)`` -> the session's rows of every table (see module)."""
    ses, subj, path, s, channels, me_ok = args
    tr, raw_licks, water = read_session(path)
    lk = lick_stream(raw_licks, tr, s)
    t_l, sp_l = lk["time"].to_numpy(), lk["spout"].to_numpy()
    n_tr = len(tr)
    resp = tr["animal_response"].to_numpy(float) < 2
    choice = np.where(resp, tr["animal_response"].to_numpy(float), np.nan)
    cue = tr["goCue_start_time_in_session"].to_numpy(float)
    next_cue = np.r_[cue[1:], np.nan]
    choice_t = np.where(resp, tr["choice_time_in_session"].to_numpy(float), np.nan)
    # the choice lick of each responded trial (NaN when no lick matches)
    choice_lick = np.full(n_tr, np.nan)
    ci = np.where(lk["is_choice_lick"].to_numpy())[0]
    if len(ci):
        for i in np.where(resp)[0]:
            j = ci[np.argmin(np.abs(t_l[ci] - choice_t[i]))]
            if abs(t_l[j] - choice_t[i]) <= s.choice_tol_s:
                choice_lick[i] = t_l[j]
    start = np.where(np.isfinite(choice_lick), choice_lick, choice_t)
    choice_lick_spout = np.full(n_tr, np.nan)
    for i in np.where(np.isfinite(choice_lick))[0]:
        choice_lick_spout[i] = sp_l[np.where(t_l == choice_lick[i])[0][0]]

    sim = simulate_cue(tr, raw_licks["time"].to_numpy())
    blk, since_blk = _block_index(tr)
    w = _match_water(tr, water, np.where(np.isfinite(start), start, cue))
    auto = _flag(tr["extra_reward"])
    rewarded = bh.reward_delivered(tr)
    earned = _flag(tr["earned_reward"])
    consumption_end = tr["bonsai_stop_time_in_session"].to_numpy(float)

    # ---- the lick table: trial of each lick ([choice lick, next go cue) of a responded trial) and its period
    lk_trial = np.full(len(lk), -1)
    for i in np.where(resp & np.isfinite(start))[0]:
        hi = next_cue[i] if np.isfinite(next_cue[i]) else np.inf
        m = (t_l >= start[i]) & (t_l < hi)
        lk_trial[m] = i
    has = lk_trial >= 0
    ti = np.where(has, lk_trial, 0)
    lk.insert(0, "ses_idx", ses)
    lk.insert(0, "subject", subj)
    lk.insert(2, "lick_idx", np.arange(len(lk)))
    lk["trial"] = pd.array(np.where(has, tr["trial"].to_numpy()[ti], -1), dtype="Int64")
    lk.loc[~has, "trial"] = pd.NA
    lk["t_from_choice"] = np.where(has, t_l - start[ti], np.nan)
    lk["t_to_next_cue"] = np.where(has, next_cue[ti] - t_l, np.nan)
    lk["same_spout"] = pd.array(np.where(has, sp_l == choice[ti], False), dtype="boolean")
    lk.loc[~has, "same_spout"] = pd.NA
    lk["is_choice_lick"] = lk["is_choice_lick"].to_numpy() & has & np.isclose(t_l, start[ti], atol=0, rtol=0)
    # period: consumption (before this trial's bonsai_stop), then the next trial's ITI or delay windows
    period = np.full(len(lk), None, dtype=object)
    sim_ds = {}
    lt_raw = raw_licks["time"].to_numpy()
    for i in np.where(resp & np.isfinite(start) & np.isfinite(next_cue))[0]:
        sel = np.where(lk_trial == i)[0]
        if not len(sel):
            continue
        # delay windows of trial i+1 (the ITI restarts at each lick in a delay window)
        if i + 1 not in sim_ds:
            sim_ds[i + 1] = _delay_windows(tr.iloc[i + 1], lt_raw)
        wins = sim_ds[i + 1]
        for j in sel:
            if t_l[j] < consumption_end[i]:
                period[j] = "consumption"
            elif any(a <= t_l[j] < b for a, b in wins):
                period[j] = "delay"
            else:
                period[j] = "iti"
    lk["period"] = period

    # ---- per responded trial: licks under each rule
    rows = []
    for i in np.where(resp)[0]:
        r = dict()
        sel = np.where(lk_trial == i)[0]
        for rule, suf in RULES.items():
            kmask = lk[f"kept_{rule}"].to_numpy()[sel] | lk["is_choice_lick"].to_numpy()[sel]
            ss = sel[kmask]
            r.update(_trial_licks(t_l[ss], sp_l[ss], lk["is_choice_lick"].to_numpy()[ss], period[ss], choice[i],
                                  start[i], next_cue[i], suf, full=(rule == "default"), bout_gap=s.bout_gap_s))
        rows.append(r)
    lick_cols = pd.DataFrame(rows)

    # ---- per responded trial: ids, times, outcome, model, history, next responded trial
    ridx = np.where(resp)[0]
    rch = choice[ridx]
    rrew = rewarded[ridx]
    other = 1 - rch
    pL, pR = tr["reward_probabilityL"].to_numpy(float), tr["reward_probabilityR"].to_numpy(float)
    bL, bR = _flag(tr["bait_left"]), _flag(tr["bait_right"])
    after_auto = np.r_[False, auto[:-1]]
    nxt_auto_before_cue = np.zeros(n_tr, bool)
    for i in range(n_tr - 1):
        wt = w[(w["kind"] == "auto") & (w["trial"] == tr["trial"].iat[i + 1])]["time"].to_numpy()
        nxt_auto_before_cue[i] = bool((wt < cue[i + 1]).any())
    unexpl = np.zeros(n_tr, int)
    for i in ridx:
        hi = next_cue[i] if np.isfinite(next_cue[i]) else np.inf
        m = (w["kind"] == "unexplained") & (w["time"] > start[i] + 1e-3) & (w["time"] < hi)
        unexpl[i] = int(m.sum())

    d = pd.DataFrame(dict(
        subject=subj, ses_idx=ses, trial=tr["trial"].to_numpy()[ridx].astype(int), row=ridx,
        n_trials_session=n_tr, trial_frac=ridx / max(n_tr - 1, 1),
        task_stage=tr["auto_train_stage"].to_numpy()[ridx], curriculum=tr["auto_train_curriculum_name"].to_numpy()[ridx],
        block=blk[ridx], trials_since_block_change=since_blk[ridx],
        p_reward_chosen=np.where(rch == LEFT, pL[ridx], pR[ridx]), p_reward_other=np.where(rch == LEFT, pR[ridx], pL[ridx]),
        bait_chosen=np.where(rch == LEFT, bL[ridx], bR[ridx]), bait_other=np.where(rch == LEFT, bR[ridx], bL[ridx]),
        go_cue=cue[ridx], choice_time=choice_t[ridx], choice_lick_time=choice_lick[ridx],
        choice_lick_spout=choice_lick_spout[ridx],
        outcome_time=tr["reward_outcome_time_in_session"].to_numpy(float)[ridx],
        reward_time=tr["reward_time_in_session"].to_numpy(float)[ridx],
        consumption_end=consumption_end[ridx],
        next_cue=next_cue[ridx], last_trial=~np.isfinite(next_cue[ridx]),
    ))
    nxt_i = np.minimum(ridx + 1, n_tr - 1)
    has_next = ridx + 1 < n_tr
    d["next_bonsai_start"] = np.where(has_next, tr["bonsai_start_time_in_session"].to_numpy(float)[nxt_i], np.nan)
    d["next_delay_start"] = np.where(has_next, tr["delay_start_time_in_session"].to_numpy(float)[nxt_i], np.nan)
    d["next_last_delay_start"] = np.where(has_next, sim["last_delay_start"].to_numpy()[nxt_i], np.nan)
    d["next_iti_duration"] = np.where(has_next, tr["ITI_duration"].to_numpy(float)[nxt_i], np.nan)
    d["next_delay_duration"] = np.where(has_next, tr["delay_duration"].to_numpy(float)[nxt_i], np.nan)
    d["reward_consumption_duration"] = tr["reward_consumption_duration"].to_numpy(float)[ridx]
    d["next_delay_resets"] = np.where(has_next, sim["n_resets"].to_numpy()[nxt_i], np.nan)
    sim_err = sim["sim_cue"].to_numpy() - cue
    d["next_cue_sim_err"] = np.where(has_next, sim_err[nxt_i], np.nan)
    d["censor_s"] = d["next_cue"] - d["choice_lick_time"].fillna(d["choice_time"])
    d["cue_postponed_s"] = d["next_cue"] - (d["next_delay_start"] + d["next_delay_duration"])
    # outcome
    d["choice"] = rch.astype(int)
    d["earned"] = earned[ridx]
    d["auto_water"] = auto[ridx]
    d["after_auto_water"] = after_auto[ridx]
    d["rewarded"] = rrew
    d["next_auto_water_before_cue"] = nxt_auto_before_cue[ridx]
    d["water_unexplained_in_interval"] = unexpl[ridx]
    d["earned_water_delay_s"] = np.where(earned[ridx] & ~auto[ridx], d["reward_time"] - d["choice_time"], np.nan)
    # model latents (row values: before this trial's choice; Cprobstay after its outcome, see columns.md)
    for c in MODEL_COLS:
        d[c] = tr[c].to_numpy(float)[ridx]
    # the next responded trial
    pos = np.arange(len(ridx))
    nr = np.r_[ridx[1:], -1]
    d["next_resp_trial"] = pd.array(np.where(nr >= 0, tr["trial"].to_numpy()[np.maximum(nr, 0)], -1), dtype="Int64")
    d.loc[nr < 0, "next_resp_trial"] = pd.NA
    d["n_unanswered_between"] = np.where(nr >= 0, nr - ridx - 1, np.nan)
    d["next_trial_answered"] = np.where(has_next, resp[nxt_i], False) & has_next
    nch = np.r_[rch[1:], np.nan]
    d["next_choice"] = nch
    d["switch_next"] = pd.array(np.where(np.isfinite(nch), (nch != rch).astype(float), np.nan), dtype="Float64")
    d.loc[~np.isfinite(nch), "switch_next"] = pd.NA
    # model probability of the other side on the next responded trial: from that trial's L_prob / R_prob
    Lp, Rp = tr["L_prob"].to_numpy(float), tr["R_prob"].to_numpy(float)
    nLp = np.where(nr >= 0, Lp[np.maximum(nr, 0)], np.nan)
    nRp = np.where(nr >= 0, Rp[np.maximum(nr, 0)], np.nan)
    d["p_other_next_model"] = np.where(rch == LEFT, nRp, nLp)
    # history over responded trials
    for k in (1, 2, 3):
        pr = np.r_[np.full(k, np.nan), rrew[:-k].astype(float)] if len(ridx) > k else np.full(len(ridx), np.nan)
        pc = np.r_[np.full(k, np.nan), rch[:-k]] if len(ridx) > k else np.full(len(ridx), np.nan)
        d[f"prev{k}_rewarded"] = pr[:len(ridx)]
        d[f"prev{k}_choice"] = pc[:len(ridx)]
    d["switch"] = np.where(np.isfinite(d["prev1_choice"]), (rch != d["prev1_choice"]).astype(float), np.nan)
    run = np.zeros(len(ridx))
    for p in pos:
        run[p] = 0 if rrew[p] else (run[p - 1] + 1 if p > 0 else 1)
    d["unrewarded_run"] = run
    last_w = -1
    since = np.full(n_tr, np.nan)
    for i in range(n_tr):
        since[i] = i - last_w if last_w >= 0 else np.nan
        if rewarded[i]:
            last_w = i
    d["trials_since_reward"] = since[ridx]
    # availability
    d["channels"] = ";".join(channels)
    for reg in cfg.REGION_ORDER:
        d[f"has_{reg}"] = any(cfg.region_of(c) == reg for c in channels)
    d["me_bottom_ok"] = ses in me_ok
    # a regret lick must come before the next go cue: the session's last trial has none, so its lick measures are
    # missing (check F1, 2026-12-19)
    lick_cols = lick_cols.reset_index(drop=True).astype(object)
    lick_cols.loc[d["last_trial"].to_numpy(bool), :] = None
    for c in lick_cols.columns:
        conv = pd.to_numeric(lick_cols[c], errors="coerce")
        if lick_cols[c].dropna().map(lambda v: isinstance(v, (int, float, np.integer, np.floating))
                                     and not isinstance(v, bool)).all():
            lick_cols[c] = conv.astype(float)
    d = pd.concat([d.reset_index(drop=True), lick_cols], axis=1)

    # ---- all trials (task facts)
    at = pd.DataFrame(dict(
        subject=subj, ses_idx=ses, trial=tr["trial"].to_numpy(int), animal_response=tr["animal_response"].to_numpy(float),
        earned=earned, auto_water=auto, rewarded=rewarded, go_cue=cue, choice_time=choice_t, choice_lick_time=choice_lick,
        outcome_time=tr["reward_outcome_time_in_session"].to_numpy(float),
        reward_time=tr["reward_time_in_session"].to_numpy(float),
        bonsai_start=tr["bonsai_start_time_in_session"].to_numpy(float), bonsai_stop=consumption_end,
        delay_start=tr["delay_start_time_in_session"].to_numpy(float),
        ITI_duration=tr["ITI_duration"].to_numpy(float), delay_duration=tr["delay_duration"].to_numpy(float),
        reward_consumption_duration=tr["reward_consumption_duration"].to_numpy(float),
        response_duration=tr["response_duration"].to_numpy(float),
        reward_probabilityL=pL, reward_probabilityR=pR, bait_left=bL, bait_right=bR, block=blk,
        task_stage=tr["auto_train_stage"].to_numpy(), curriculum=tr["auto_train_curriculum_name"].to_numpy(),
        block_min=tr["block_min"].to_numpy(float), block_max=tr["block_max"].to_numpy(float),
        left_reward_type=tr["left_reward_type"].astype(object).to_numpy(),
        right_reward_type=tr["right_reward_type"].astype(object).to_numpy(),
        L_prob=Lp, R_prob=Rp, Cprobstay=tr["Cprobstay"].to_numpy(float),
        Q_left=tr["Q_left"].to_numpy(float), Q_right=tr["Q_right"].to_numpy(float),
        sim_cue=sim["sim_cue"].to_numpy(), n_resets=sim["n_resets"].to_numpy(),
        last_delay_start=sim["last_delay_start"].to_numpy(), delay_len=sim["delay_len"].to_numpy(),
    ))
    # raw licks in each window of the trial (every contact, before any rule)
    at["raw_licks_iti"] = _count(lt_raw, at["bonsai_start"].to_numpy(), at["delay_start"].to_numpy())
    at["raw_licks_delay"] = _count(lt_raw, at["delay_start"].to_numpy(), cue)
    at["raw_licks_cue_to_choice"] = np.where(resp, _count(lt_raw, cue, np.where(np.isfinite(start), start, cue)), np.nan)
    w.insert(0, "ses_idx", ses)
    w.insert(0, "subject", subj)
    return dict(trials=d, licks=lk, all_trials=at, water=w)


def _count(t: np.ndarray, a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Number of sorted ``t`` in [a, b) (0 where a or b is NaN)."""
    a = np.where(np.isfinite(a), a, 0.0)
    b = np.where(np.isfinite(b), b, 0.0)
    return np.maximum(np.searchsorted(t, b, "left") - np.searchsorted(t, a, "left"), 0)


def _delay_windows(row: pd.Series, lt: np.ndarray) -> List[Tuple[float, float]]:
    """The delay windows ``[start, start + delay)`` of one trial under the reset rule (:func:`simulate_cue`)."""
    d = float(row["delay_start_time_in_session"])
    off = d - float(row["bonsai_start_time_in_session"]) - float(row["ITI_duration"])
    dl = float(row["delay_duration"]) - 0.016
    out = []
    for _ in range(10000):
        out.append((d, d + dl))
        j = np.searchsorted(lt, d, "left")
        if j < len(lt) and lt[j] < d + dl:
            d = lt[j] + float(row["ITI_duration"]) + off
            continue
        break
    return out


def _trial_licks(t, sp, is_choice, period, choice, start, next_cue, suf, full, bout_gap) -> dict:
    """Lick measures of one responded trial from its kept licks in [choice lick, next go cue) (sorted)."""
    nan = np.nan
    after = ~is_choice                      # the choice lick itself is not counted
    same = sp == choice
    oth = (sp != choice) & after
    r = {f"n_chosen{suf}": int((same & after).sum()), f"n_other{suf}": int(oth.sum())}
    if oth.any():
        j = int(np.argmax(oth))
        r[f"first_other_time{suf}"] = t[j]
        r[f"first_other_lat{suf}"] = t[j] - start
        r[f"n_chosen_before_other{suf}"] = int((same[:j] & after[:j]).sum())
    else:
        j = None
        r[f"first_other_time{suf}"] = nan
        r[f"first_other_lat{suf}"] = nan
        r[f"n_chosen_before_other{suf}"] = nan
    if not full:
        return r
    if j is not None:
        prev_same = np.where(same[:j])[0]
        r["gap_last_chosen_to_other"] = t[j] - t[prev_same[-1]] if len(prev_same) else nan
        run = 0
        for k in range(j, len(t)):
            if sp[k] == choice:
                break
            run += 1
        r["n_other_run"] = run
        r["chosen_after_other"] = bool(same[j + 1:].any())
        r["first_other_period"] = period[j]
        r["first_other_to_next_cue"] = next_cue - t[j]
    else:
        r.update(gap_last_chosen_to_other=nan, n_other_run=nan, chosen_after_other=None, first_other_period=None,
                 first_other_to_next_cue=nan)
    # first bout on the chosen spout from the choice lick: chosen-spout licks until a gap > bout_gap or an
    # other-spout lick
    n_b, last_b = 0, nan
    for k in range(len(t)):
        if sp[k] != choice or (n_b and t[k] - last_b > bout_gap):
            break
        n_b += 1
        last_b = t[k]
    r["bout_licks"] = n_b
    r["bout_duration"] = last_b - t[0] if n_b else nan
    if len(t):
        r["last_lick_to_next_cue"] = next_cue - t[-1]
        r["last_lick_spout"] = "chosen" if sp[-1] == choice else "other"
        r["last_lick_period"] = period[-1]
    else:
        r.update(last_lick_to_next_cue=nan, last_lick_spout=None, last_lick_period=None)
    return r


# --------------------------------------------------------------------------------------
# all sessions
# --------------------------------------------------------------------------------------
def _sessions(data_dir: str) -> pd.DataFrame:
    """``ses_idx, subject_id, path, channels`` of every session in the asset."""
    table = session_table_from_asset(data_dir)
    ch = table.groupby("ses_idx")["channel"].apply(lambda c: list(dict.fromkeys(c)))
    out = table[["ses_idx", "subject_id"]].drop_duplicates("ses_idx").sort_values("ses_idx").reset_index(drop=True)
    out["path"] = [os.path.join(data_dir, str(s_), x) for x, s_ in zip(out["ses_idx"], out["subject_id"])]
    out["channels"] = out["ses_idx"].map(ch)
    return out


def _add_session_columns(trials: pd.DataFrame, all_trials: pd.DataFrame, s: EventSettings,
                         data_dir: str = DATA_DIR) -> pd.DataFrame:
    """Session-level columns: ordinal by date within mouse, reward-delay variant, poor model fit; and the default
    ``failure`` / ``success`` flags."""
    from shared.stage4_trials import poor_fit_sessions
    ses = trials[["subject", "ses_idx"]].drop_duplicates().copy()
    ses["date"] = ses["ses_idx"].str.split("_").str[1]
    ses["session_ordinal"] = ses.groupby("subject")["date"].rank(method="first").astype(int)
    trials = trials.merge(ses[["ses_idx", "session_ordinal"]], on="ses_idx", how="left")
    med = trials.groupby("ses_idx")["earned_water_delay_s"].median()
    mx = trials.groupby("ses_idx")["earned_water_delay_s"].quantile(0.95)
    kind = pd.Series("immediate", index=med.index)
    kind[(med > s.reward_delay_min_s) & (mx <= 1.5)] = "delay_0_1s"
    kind[(med > s.reward_delay_min_s) & (mx > 1.5)] = "delay_1_8s"
    trials["reward_delay_type"] = trials["ses_idx"].map(kind).fillna("immediate")
    trials["poor_model_fit"] = trials["ses_idx"].isin(poor_fit_sessions(data_dir))
    base = ~trials["last_trial"].to_numpy(bool)          # no next go cue: no regret interval (check F1)
    if s.exclude_auto_water:
        base &= ~trials["auto_water"].to_numpy(bool)
    if s.exclude_after_auto_water:
        base &= ~trials["after_auto_water"].to_numpy(bool)
    no_delay = (trials["reward_delay_type"] == "immediate").to_numpy()
    rew = trials["rewarded"].to_numpy(bool)
    trials["failure_any_session"] = base & ~rew
    trials["success_any_session"] = base & rew
    keep = base & (no_delay if s.exclude_reward_delay_sessions else True)
    trials["failure"] = keep & ~rew
    trials["success"] = keep & rew
    trials["regret"] = trials["failure"] & trials["first_other_lat"].notna()
    return trials


def _counts(trials: pd.DataFrame, all_trials: pd.DataFrame) -> pd.DataFrame:
    rows = []

    def add(step, df, n_trials=None):
        rows.append(dict(step=step, sessions=df["ses_idx"].nunique(), mice=df["subject"].nunique(),
                         trials=len(df) if n_trials is None else n_trials))
    add("all trials (df_trials rows)", all_trials)
    add("responded (animal_response 0/1) = rows of trials.parquet", trials)
    add("  rewarded (water delivered)", trials[trials.rewarded])
    add("  unrewarded", trials[~trials.rewarded])
    add("  auto water on the trial", trials[trials.auto_water])
    add("  trial after an auto-water trial", trials[trials.after_auto_water])
    add("  neither (kept)", trials[~trials.auto_water & ~trials.after_auto_water])
    add("    in reward-delay sessions", trials[~trials.auto_water & ~trials.after_auto_water
                                              & (trials.reward_delay_type != "immediate")])
    add("  failure (default flag)", trials[trials.failure])
    add("  success (default flag)", trials[trials.success])
    add("  failure_any_session (with reward-delay sessions)", trials[trials.failure_any_session])
    f = trials[trials.failure]
    lt_ = trials[trials.last_trial]
    add("  failure, last trial of the session (no next cue; excluded)",
        lt_[~lt_.rewarded & ~lt_.auto_water & ~lt_.after_auto_water & (lt_.reward_delay_type == "immediate")])
    add("  failure, has a next go cue", f[~f.last_trial])
    add("  failure, has a next responded trial", f[f.next_resp_trial.notna()])
    add("  failure, next trial answered", f[f.next_trial_answered])
    add("  failure, model latents present (RPE_earned)", f[f.RPE_earned.notna()])
    add("  failure, model latents present and not poor_model_fit", f[f.RPE_earned.notna() & ~f.poor_model_fit])
    add("  failure with a first other-spout lick (regret, default rule)", f[f.first_other_lat.notna()])
    add("  failure with a first other-spout lick (r40 rule)", f[f.first_other_lat_r40.notna()])
    add("  failure with a first other-spout lick (strict rule)", f[f.first_other_lat_strict.notna()])
    s_ = trials[trials.success]
    add("  success with a first other-spout lick (default rule)", s_[s_.first_other_lat.notna()])
    for reg in cfg.REGION_ORDER:
        add(f"  failure, session has {reg}", f[f[f"has_{reg}"]])
    add("  failure, session has usable bottom-camera ME", f[f.me_bottom_ok])
    return pd.DataFrame(rows)


def tables_key(s: EventSettings, data_dir: str, me_root: str) -> dict:
    """What a built table depends on: the settings, the inputs and the shared lick rule's constants."""
    return dict(settings=dataclasses.asdict(s), data_dir=str(data_dir), me_root=str(me_root),
                trial_table_refractory=s4.REFRACTORY_V2_S, bout_gap=s4.BOUT_GAP_S)


class StaleTables(ValueError):
    """An event table without a key file, or built with other settings or inputs."""


def build_tables(s: EventSettings = EventSettings(), data_dir: str = DATA_DIR, me_root: str = ME_ROOT,
                 out_dir: str = TABLE_DIR, n_jobs: int = 4, sessions: Optional[Sequence[str]] = None,
                 write: bool = True) -> Dict[str, pd.DataFrame]:
    """Build ``trials``, ``licks``, ``all_trials``, ``water`` and ``counts`` for every session (or ``sessions``),
    in parallel (``n_jobs`` <= 4 processes), and write them with ``key.json`` and ``columns.md`` to ``out_dir``."""
    n_jobs = int(min(n_jobs, 4))
    ses = _sessions(data_dir)
    if sessions is not None:
        ses = ses[ses["ses_idx"].isin(set(sessions))]
    me_ok = set(me_sessions(me_root, "BottomCamera"))
    jobs = [(r.ses_idx, str(r.subject_id), r.path, s, r.channels, me_ok) for r in ses.itertuples()]
    if n_jobs > 1:
        with ProcessPoolExecutor(n_jobs) as ex:
            res = list(ex.map(session_tables, jobs))
    else:
        res = [session_tables(j) for j in jobs]
    out = {k: pd.concat([r[k] for r in res], ignore_index=True) for k in ("trials", "licks", "all_trials", "water")}
    out["trials"] = _add_session_columns(out["trials"], out["all_trials"], s, data_dir)
    out["counts"] = _counts(out["trials"], out["all_trials"])
    if write:
        os.makedirs(out_dir, exist_ok=True)
        for k in ("trials", "licks", "all_trials", "water"):
            out[k].to_parquet(os.path.join(out_dir, f"{k}.parquet"), index=False)
        out["counts"].to_csv(os.path.join(out_dir, "counts.csv"), index=False)
        with open(os.path.join(out_dir, "key.json"), "w") as fh:
            json.dump(dict(tables_key(s, data_dir, me_root),
                           sessions=None if sessions is None else sorted(sessions)), fh, indent=1)
        with open(os.path.join(out_dir, "columns.md"), "w") as fh:
            fh.write(columns_markdown(out))
    return out


def check_tables(out_dir: str, s: EventSettings, data_dir: str = DATA_DIR, me_root: str = ME_ROOT) -> dict:
    """The stored key if it matches; :class:`StaleTables` otherwise."""
    kp = os.path.join(out_dir, "key.json")
    if not os.path.exists(kp):
        raise StaleTables(f"{out_dir}: no key.json; rebuild with regret_events.build_tables")
    with open(kp) as fh:
        stored = json.load(fh)
    want = json.loads(json.dumps(tables_key(s, data_dir, me_root)))
    diff = sorted(k for k in want if stored.get(k) != want[k])
    if diff:
        detail = ""
        if "settings" in diff:
            detail = " (settings: " + ", ".join(sorted(k for k in want["settings"]
                                                      if stored.get("settings", {}).get(k) != want["settings"][k])) + ")"
        raise StaleTables(f"{out_dir}: table key differs in {diff}{detail}; rebuild it")
    return stored


def load_tables(out_dir: str = TABLE_DIR, s: EventSettings = EventSettings(), data_dir: str = DATA_DIR,
                me_root: str = ME_ROOT, which: Sequence[str] = ("trials", "licks")) -> Dict[str, pd.DataFrame]:
    """The built tables named in ``which`` (``trials``, ``licks``, ``all_trials``, ``water``, ``counts``) after the
    key check (:func:`check_tables`)."""
    check_tables(out_dir, s, data_dir, me_root)
    out = {}
    for k in which:
        out[k] = pd.read_csv(os.path.join(out_dir, "counts.csv")) if k == "counts" else \
            pd.read_parquet(os.path.join(out_dir, f"{k}.parquet"))
    return out


# --------------------------------------------------------------------------------------
# column descriptions
# --------------------------------------------------------------------------------------
COLUMNS = {
    "trials": {
        "subject, ses_idx, trial": "mouse, session (<subject>_<date>), df_trials trial number",
        "row": "0-based row of the trial in the session's df_trials (all trials, responded or not)",
        "n_trials_session": "trials in the session (all, responded or not)",
        "trial_frac": "row / (n_trials_session - 1): position in the session, 0 to 1",
        "session_ordinal": "1, 2, ... sessions of the mouse in date order (within this asset)",
        "task_stage, curriculum": "auto_train_stage (GRADUATED / STAGE_FINAL) and curriculum (Uncoupled Baiting everywhere)",
        "block": "reward-probability block, 0, 1, ...: a new block wherever (pL, pR) changes. Uncoupled task: each side changes on its own schedule (per side median 29 trials), so these combined blocks are shorter (median 16)",
        "trials_since_block_change": "trials (all) since the block began; 0 on its first trial",
        "p_reward_chosen, p_reward_other": "programmed reward probability of the chosen / other side on this trial",
        "bait_chosen, bait_other": "baited state of the chosen / other side on this trial, BEFORE its choice (bait_<side> row; earned_reward == bait_chosen on every trial). Uncoupled baiting: an unchosen baited side stays baited, so bait_other is still true at the next trial",
        "go_cue": "go cue, s, session clock (s from the first go cue)",
        "choice_time": "choice_time_in_session (the task's choice = first lick after the cue)",
        "choice_lick_time": "the lick matched to choice_time (nearest, within 1 ms); NaN when none (then choice_time is used). A lick up to ~4 ms before a go cue that the task scored as that trial's choice lick belongs to that (next) trial, not to the interval before it (43 trials)",
        "choice_lick_spout": "spout of that lick (0 left, 1 right); equals choice where present",
        "outcome_time": "reward_outcome_time_in_session (~0.5 ms before the choice lick)",
        "reward_time": "reward_time_in_session as stored (earned water, or auto water: then before the choice)",
        "consumption_end": "bonsai_stop of this trial = end of the reward-consumption period (3 s after the outcome; later in reward-delay sessions)",
        "next_cue": "the very next go cue (next df_trials row, answered or not); NaN on the session's last trial",
        "last_trial": "True on the session's last trial (no next go cue)",
        "next_bonsai_start": "start of the next trial = start of its ITI",
        "next_delay_start": "next trial's FIRST delay start (delay_start_time_in_session)",
        "next_last_delay_start": "start of the next trial's delay window that ended in the go cue (after resets)",
        "next_iti_duration, next_delay_duration": "programmed ITI and delay of the next trial (they set this interval)",
        "reward_consumption_duration": "programmed consumption period (3 s)",
        "next_delay_resets": "licks that fell in a delay window of the next trial and restarted its ITI (from all raw licks)",
        "next_cue_sim_err": "simulated minus recorded next go cue, s (reset rule check)",
        "censor_s": "next_cue - choice lick: the time a regret lick can occur in; NaN on the last trial. Depends on licking in the delay window",
        "cue_postponed_s": "next_cue - (next_delay_start + next_delay_duration): postponement of the cue by delay-window licks (~ -0.016 when none)",
        "choice": "0 left, 1 right",
        "earned": "earned_reward",
        "auto_water": "extra_reward on this trial (auto / manual water, delivered ~20 ms after the go cue, before the choice)",
        "after_auto_water": "the previous df_trials row (answered or not) had auto water",
        "rewarded": "water delivered on the trial: earned or auto (shared.behavior.reward_delivered)",
        "next_auto_water_before_cue": "auto water of the next trial delivered before the next go cue (in this interval)",
        "water_unexplained_in_interval": "water events after the choice lick and before the next cue that no earned / auto reward explains",
        "earned_water_delay_s": "water time - choice time on earned, non-auto trials (~2 ms; 0-1 s or 1-8 s in reward-delay sessions)",
        "reward_delay_type": "session variant: immediate / delay_0_1s / delay_1_8s (median earned water delay > 10 ms; 95th pct <= or > 1.5 s)",
        "poor_model_fit": "session flagged poor_model_fit in df_sess (shared.stage4_trials.poor_fit_sessions)",
        "failure": "DEFAULT failure: responded, no water, not auto_water, not after_auto_water, immediate-reward session, not the session's last trial (no next go cue)",
        "success": "the same with water",
        "failure_any_session, success_any_session": "as failure / success but reward-delay sessions included (last trials still out)",
        "regret": "failure with a first other-spout lick (default rule) before the next go cue",
        "Q_left, Q_right, Q_chosen, Q_unchosen": "model values on the row = BEFORE this trial's choice (Q of the next responded row updates with this outcome). In the 10 poor_model_fit sessions Q_chosen, Q_unchosen, P_chosen, RPE_earned, Cprobstay are NaN but Q_left, Q_right, L_prob, R_prob are finite: apply poor_model_fit explicitly",
        "RPE_earned": "earned_reward - Q_chosen",
        "L_prob, R_prob": "model probability of left / right on THIS trial, before its choice",
        "P_chosen": "L_prob or R_prob of the side chosen",
        "Cprobstay": "model probability of choosing the same side on the NEXT row after this outcome; NaN when the next row is unanswered and on every row of poor_model_fit sessions",
        "p_other_next_model": "model probability of the other side on the next responded trial (its L_prob / R_prob); 1 - Cprobstay where both exist",
        "next_resp_trial": "trial number of the next responded trial (NA if none)",
        "n_unanswered_between": "unanswered trials between this one and the next responded trial; NaN on the session's last answered trial",
        "next_trial_answered": "the very next df_trials row was answered",
        "next_choice": "choice of the next responded trial (NaN if none)",
        "switch_next": "next responded choice differs from this one (NA if none); agrees with shared.switch.switch_table",
        "prev{1,2,3}_rewarded, prev{1,2,3}_choice": "outcome (water delivered) and choice of the 1st, 2nd, 3rd previous responded trial",
        "switch": "this choice differs from the previous responded choice (NaN on the first)",
        "unrewarded_run": "consecutive unrewarded responded trials ending with this one (0 if rewarded)",
        "trials_since_reward": "df_trials rows since the last earlier row with water (any trial; the current row excluded: 1 = the previous row had water); NaN before the first",
        "channels": "FIP channels of the session, ';'-joined (df_fip spelling)",
        "has_PL, has_latNAcc, has_medNAcc": "the session recorded that region",
        "me_bottom_ok": "bottom-camera ME passes the screen (shared.motion_energy.me_sessions)",
        "n_chosen": "kept licks on the chosen spout after the choice lick, before the next go cue (choice lick not counted)",
        "n_other": "kept licks on the other spout in the same interval",
        "first_other_time": "time of the first other-spout lick (s, session clock); NaN if none",
        "first_other_lat": "first_other_time - choice lick, s",
        "n_chosen_before_other": "chosen-spout licks after the choice lick and before the first other-spout lick",
        "gap_last_chosen_to_other": "first other-spout lick - the last chosen-spout lick before it (the choice lick included), s",
        "n_other_run": "consecutive other-spout licks starting with the first (before the next chosen-spout lick)",
        "chosen_after_other": "a chosen-spout lick follows the first other-spout lick before the cue",
        "first_other_period": "task period of the first other-spout lick: consumption / iti / delay (a delay lick postponed the cue)",
        "first_other_to_next_cue": "next_cue - first_other_time, s",
        "bout_licks, bout_duration": "first bout on the chosen spout from the choice lick (choice lick included; ends at a gap > 0.7 s or an other-spout lick): licks, first to last lick (s)",
        "last_lick_to_next_cue, last_lick_spout, last_lick_period": "the last kept lick before the next cue: time before the cue, chosen / other, period",
        "*_r40, *_strict": "n_chosen, n_other, first_other_time, first_other_lat, n_chosen_before_other under the r40 and strict identity rules",
        "(lick columns on the last trial)": "every per-trial lick column above (and its _r40 / _strict twin) is NaN / None on the session's last trial (last_trial True: no next go cue)",
    },
    "licks": {
        "subject, ses_idx, lick_idx": "mouse, session, 0-based index of the lick in the session's time-sorted lick rows",
        "time": "s, session clock",
        "spout": "0 left, 1 right",
        "is_choice_lick": "the lick a responded trial's choice_time matches (within 1 ms), and it starts that trial's interval",
        "kept_40ms": "survives the shared 40 ms refractory on the merged stream (choice licks kept): the r40 rule",
        "xtalk_sim": "near-simultaneous cross-spout echo: the later of a left/right pair < 1 ms apart (the earlier when the later is the choice lick)",
        "intrusion": "kept_40ms, not xtalk_sim, and both neighbours (same stream) on the other spout less than 0.25 s apart",
        "intrusion_strict": "the same with 0.40 s",
        "kept_default, kept_r40, kept_strict": "kept under each identity rule (default = kept_40ms & ~xtalk_sim & ~intrusion)",
        "dt_prev_any, dt_prev_other": "s since the previous raw lick on either spout / on the other spout",
        "trial": "the responded trial whose [choice lick, next go cue) holds the lick; NA otherwise",
        "t_from_choice, t_to_next_cue": "s from that trial's choice lick / to its next go cue",
        "same_spout": "spout == that trial's choice (NA outside an interval)",
        "period": "consumption / iti / delay within the interval (delay = a lick in a delay window: it restarted the ITI); None outside",
    },
}


def columns_markdown(tables: Dict[str, pd.DataFrame]) -> str:
    """``columns.md``: one line per column of the event and lick tables (checked against the built columns)."""
    lines = ["# Regret-lick event tables: columns", "",
             "Built by `code/dane/shared/regret_events.py` (`build_tables`); load with",
             "`regret_events.load_tables(out_dir, EventSettings())`. Times are s on the session clock (s from the",
             "first go cue; the clock of df_events and the *_in_session columns). Choice coding 0 left, 1 right.", ""]
    for name in ("trials", "licks"):
        lines += [f"## {name}.parquet", ""]
        described = set()
        for k, v in COLUMNS[name].items():
            lines.append(f"- `{k}`: {v}")
            for part in k.replace("{1,2,3}", "").split(", "):
                described.add(part.strip())
        if name == "trials":
            missing = [c for c in tables[name].columns if c not in described
                       and not c.endswith(("_r40", "_strict")) and not c.startswith("prev")]
        else:
            missing = [c for c in tables[name].columns if c not in described]
        if missing:
            lines.append(f"- (not described above: {', '.join(missing)})")
        lines.append("")
    lines += ["## all_trials.parquet", "",
              "One row per df_trials row: raw timing columns, rewarded / earned / auto_water, reward types, model "
              "probabilities, the simulated go cue (`sim_cue`, `n_resets`, `last_delay_start`, `delay_len`) and raw "
              "lick counts in the ITI, the first delay window and between cue and choice.", "",
              "## water.parquet", "",
              "One row per water-delivery event: `time, spout, trial` (the row whose [go cue, next go cue) holds it) "
              "and `kind`: earned / auto / unexplained / outside trials.", ""]
    return "\n".join(lines)


# --------------------------------------------------------------------------------------
# session records (every session)
# --------------------------------------------------------------------------------------
def records_key(data_dir: str = DATA_DIR, me_root: str = ME_ROOT) -> dict:
    """Key of the record cache: :func:`shared.stage4_trials.records_key` with ``kind="regret_all_sessions"``."""
    from shared.stage4_trials import records_key as _rk
    return _rk("regret_all_sessions", data_dir, me_root)


def _read_record(args) -> dict:
    sel, data_dir, me_root, out_dir = args
    rec = fsn.load_sessions(sel, [data_dir], fs=s4.FS, window="stored", me_root=me_root, camera="BottomCamera",
                            me_norm=s4.ME_NORM, onset_fs=100.0, trial_cols=s4.TRIAL_COLS, verbose=False)[0]
    r = dict(ses_idx=rec["ses_idx"], subject=str(rec["subject_id"]), t0=float(rec["t0"]), n=int(rec["n"]),
             fs=float(rec["fs"]), channels=list(rec["channels"]),
             z={c: np.asarray(v, np.float32) for c, v in rec["z"].items()},
             me=None if rec["me"] is None else np.asarray(rec["me"], np.float32),
             me_status=rec["me_status"], me_onsets=rec["me_onsets"], licks=rec["licks"],
             lick_events=rec["lick_events"].reset_index(drop=True), trials=rec["trials"])
    with open(os.path.join(out_dir, f"{r['ses_idx']}.pkl"), "wb") as fh:
        pickle.dump(r, fh)
    return dict(ses_idx=r["ses_idx"], subject=r["subject"], t0=r["t0"], n=r["n"], fs=r["fs"],
                channels=";".join(r["channels"]), me_status=r["me_status"], me_ok=r["me_status"] == "ok",
                n_missing=int(sum((~np.isfinite(x)).sum() for x in r["z"].values())))


def build_records(data_dir: str = DATA_DIR, me_root: str = ME_ROOT, out_dir: str = RECORDS_DIR,
                  n_jobs: int = 4) -> pd.DataFrame:
    """One pickle per session (every session of the asset) under ``out_dir`` plus ``index.parquet`` and
    ``key.json``. Each record: ``ses_idx, subject, t0, n, fs, channels, z`` ({channel: z-scored dF/F on the 20 Hz
    stored grid, float32, NaN in gaps > 1 s}), ``me`` (bottom-camera ME, floor/SD scale, float32, or None),
    ``me_status``, ``me_onsets`` (s), ``licks`` (all raw lick times), ``lick_events``, ``trials`` (S-4's
    df_trials columns). Sample i is at ``t0 + i / fs``."""
    os.makedirs(out_dir, exist_ok=True)
    table = session_table_from_asset(data_dir)
    jobs = [(g[["ses_idx", "subject_id", "channel"]], data_dir, me_root, out_dir)
            for _, g in table.groupby("ses_idx")]
    with ProcessPoolExecutor(int(min(n_jobs, 4))) as ex:
        idx = pd.DataFrame(list(ex.map(_read_record, jobs)))
    idx.to_parquet(os.path.join(out_dir, "index.parquet"), index=False)
    with open(os.path.join(out_dir, "key.json"), "w") as fh:
        json.dump(records_key(data_dir, me_root), fh, indent=1)
    return idx


def _check_records(out_dir: str, data_dir: str, me_root: str) -> None:
    from shared.stage4_trials import StaleCache
    kp = os.path.join(out_dir, "key.json")
    if not os.path.exists(kp):
        raise StaleCache(f"{out_dir}: no key.json; rebuild with regret_events.build_records")
    with open(kp) as fh:
        stored = json.load(fh)
    want = json.loads(json.dumps(records_key(data_dir, me_root)))
    if stored != want:
        raise StaleCache(f"{out_dir}: record key differs in {sorted(k for k in want if stored.get(k) != want[k])}")


def records_index(out_dir: str = RECORDS_DIR, data_dir: str = DATA_DIR, me_root: str = ME_ROOT) -> pd.DataFrame:
    """``index.parquet`` of the record cache after the key check."""
    _check_records(out_dir, data_dir, me_root)
    return pd.read_parquet(os.path.join(out_dir, "index.parquet"))


def load_record(ses_idx: str, out_dir: str = RECORDS_DIR, check: bool = True, data_dir: str = DATA_DIR,
                me_root: str = ME_ROOT) -> dict:
    """One session's record (see :func:`build_records`)."""
    if check:
        _check_records(out_dir, data_dir, me_root)
    with open(os.path.join(out_dir, f"{ses_idx}.pkl"), "rb") as fh:
        return pickle.load(fh)


def load_records(sessions: Optional[Sequence[str]] = None, out_dir: str = RECORDS_DIR, data_dir: str = DATA_DIR,
                 me_root: str = ME_ROOT) -> List[dict]:
    """Records of ``sessions`` (default: all), after one key check."""
    idx = records_index(out_dir, data_dir, me_root)
    ses = idx["ses_idx"].tolist() if sessions is None else list(sessions)
    return [load_record(s_, out_dir, check=False) for s_ in ses]


# --------------------------------------------------------------------------------------
# helpers for the later phases
# --------------------------------------------------------------------------------------
def peri_event(x: np.ndarray, t0: float, fs: float, times: np.ndarray, lags: np.ndarray,
               stops: Optional[np.ndarray] = None, starts: Optional[np.ndarray] = None) -> np.ndarray:
    """Events x lags of ``x`` (a trace on the grid ``t0 + i / fs``) at ``times + lags``, nearest sample, no
    interpolation or smoothing. NaN off the grid, where ``x`` is NaN, at or after each event's ``stops`` (e.g. the
    next go cue) and before its ``starts`` (e.g. the choice lick, for a lag window that would reach back past it).
    Wraps :func:`shared.trial_table.peri`."""
    times = np.asarray(times, float)
    lags = np.asarray(lags, float)
    st = np.full(len(times), np.inf) if stops is None else np.asarray(stops, float)
    st = np.where(np.isfinite(st) | np.isinf(st), st, np.inf)
    out = s4.peri(np.asarray(x, float), t0, fs, times, st, lags)
    if starts is not None:
        tt = times[:, None] + lags[None, :]
        out[tt < np.asarray(starts, float)[:, None]] = np.nan
    return out


# --------------------------------------------------------------------------------------
# trial sets and the regret-lick definition (one function for every phase; added 2026-12-19, additive)
# --------------------------------------------------------------------------------------
@dataclass(frozen=True)
class TrialSetRule:
    """Which responded trials count as failures / successes.

    Attributes
    ----------
    auto_water : {"exclude", "include"}
        Trials with auto water. "include" counts them by ``rewarded`` (water delivered), i.e. as successes.
    after_auto_water : {"exclude", "include"}
        The trial after an auto-water row.
    reward_delay_sessions : {"exclude", "include"}
        Trials of the 13 reward-delay sessions (``reward_delay_type != "immediate"``).
    suspect_spout_sessions : {"exclude", "include"}
        Sessions where spout identity after the choice cannot be trusted (:func:`suspect_spout_sessions`): more than
        ``suspect_share`` of the rewarded trials (``success_any_session``, at least ``suspect_min_trials``) have an
        other-spout lick (default identity rule) within ``suspect_window_s`` of the choice lick. A mouse drinking
        water it just earned does not lick the other spout on nearly every rewarded trial (median session 1.4 %,
        next highest 19 %); in 816883's 2025-12-23 / 2025-12-24 sessions 97-100 % do and 91-97 % of the licks in
        the 2 s after a rewarded choice are on the unchosen spout, i.e. the spouts' signals are swapped or mixed.
    suspect_share, suspect_window_s, suspect_min_trials : float, float, int
        The rule's numbers (0.5, 1.0 s, 20 trials).
    """
    auto_water: str = "exclude"
    after_auto_water: str = "exclude"
    reward_delay_sessions: str = "exclude"
    suspect_spout_sessions: str = "exclude"
    suspect_share: float = 0.5
    suspect_window_s: float = 1.0
    suspect_min_trials: int = 20


def suspect_spout_sessions(trials: pd.DataFrame, share: float = 0.5, window_s: float = 1.0,
                           min_trials: int = 20) -> pd.DataFrame:
    """Sessions whose spout identity after the choice is unreliable (see :class:`TrialSetRule`).

    Parameters
    ----------
    trials : DataFrame
        ``trials.parquet``. The rewarded trials used are its ``success_any_session`` rows, so the rule does not
        depend on the other trial-set options.
    share : float
        A session is suspect when more than this share of those trials have a first other-spout lick
        (``first_other_lat``, default identity rule) earlier than ``window_s``...
    window_s : float
        ... s after the choice lick ...
    min_trials : int
        ... and it has at least this many such trials.

    Returns
    -------
    DataFrame
        One row per session: ``subject, ses_idx, n_rewarded, share_other_within, reward_delay_type, suspect``;
        only immediate-reward sessions can be suspect (in reward-delay sessions an early other-spout lick precedes
        the water).
    """
    s = trials[trials["success_any_session"].to_numpy(bool)]
    early = s["first_other_lat"].to_numpy(float) < window_s          # NaN compares False
    g = pd.DataFrame(dict(subject=s["subject"].to_numpy(), ses_idx=s["ses_idx"].to_numpy(), early=early)) \
        .groupby(["subject", "ses_idx"])["early"].agg(n_rewarded="size", share_other_within="mean").reset_index()
    allses = trials[["subject", "ses_idx"]].drop_duplicates()
    g = allses.merge(g, on=["subject", "ses_idx"], how="left")
    g["n_rewarded"] = g["n_rewarded"].fillna(0).astype(int)
    # only immediate-reward sessions can be judged: in a reward-delay session water comes 0-8 s after the choice, so
    # an other-spout lick within 1 s of a rewarded choice comes before the water and says nothing about the
    # lickometer (818580_2025-11-12, delay 1-8 s, has 55 % and is not a lickometer fault)
    rdt = trials.groupby("ses_idx")["reward_delay_type"].first()
    g["reward_delay_type"] = g["ses_idx"].map(rdt).to_numpy()
    g["suspect"] = (g["share_other_within"] > share) & (g["n_rewarded"] >= min_trials) \
        & (g["reward_delay_type"] == "immediate")
    return g.reset_index(drop=True)


def trial_sets(trials: pd.DataFrame, rule: TrialSetRule = TrialSetRule()) -> pd.DataFrame:
    """``failure`` and ``success`` flags of each row of the event table under ``rule``.

    Parameters
    ----------
    trials : DataFrame
        ``trials.parquet`` (one row per responded trial).
    rule : TrialSetRule

    Returns
    -------
    DataFrame
        Same index as ``trials``; boolean ``failure`` (no water delivered) and ``success`` (water delivered), False on
        a session's last trial (no next go cue). With ``suspect_spout_sessions="include"`` and the other options at
        their defaults it reproduces the table's ``failure`` / ``success`` columns; the default also leaves out the
        suspect-spout sessions (:func:`suspect_spout_sessions`).
    """
    for k in ("auto_water", "after_auto_water", "reward_delay_sessions", "suspect_spout_sessions"):
        v = getattr(rule, k)
        if v not in ("exclude", "include"):
            raise ValueError(f"TrialSetRule.{k} must be 'exclude' or 'include', not {v!r}")
    keep = np.isfinite(trials["next_cue"].to_numpy(float))   # the session's last trial has no regret interval
    if rule.auto_water == "exclude":
        keep &= ~trials["auto_water"].to_numpy(bool)
    if rule.after_auto_water == "exclude":
        keep &= ~trials["after_auto_water"].to_numpy(bool)
    if rule.reward_delay_sessions == "exclude":
        keep &= (trials["reward_delay_type"] == "immediate").to_numpy()
    if rule.suspect_spout_sessions == "exclude":
        sus = suspect_spout_sessions(trials, rule.suspect_share, rule.suspect_window_s, rule.suspect_min_trials)
        keep &= ~trials["ses_idx"].isin(set(sus.loc[sus["suspect"], "ses_idx"])).to_numpy()
    rew = trials["rewarded"].to_numpy(bool)
    return pd.DataFrame({"failure": keep & ~rew, "success": keep & rew}, index=trials.index)


@dataclass(frozen=True)
class RegretDefinition:
    """What counts as the event lick of a trial (:func:`first_other_lick`).

    Attributes
    ----------
    name : str
        Label of the variant.
    rule : {"default", "r40", "strict"}
        Lick identity rule (``kept_<rule>`` of the lick table).
    lat_min_s, lat_max_s : float
        Latency window from the choice lick, [min, max).
    min_before_cue_s : float
        The lick must come at least this long before the next go cue.
    periods : tuple of str
        Task periods allowed (``consumption``, ``iti``, ``delay``).
    min_other_licks : int
        At least this many licks on the event's spout within ``run_window_s`` starting with the event lick (itself
        included); 1 = no requirement.
    run_window_s : float
    """
    name: str = "any"
    rule: str = "default"
    lat_min_s: float = 0.0
    lat_max_s: float = float("inf")
    min_before_cue_s: float = 0.0
    periods: tuple = ("consumption", "iti", "delay")
    min_other_licks: int = 1
    run_window_s: float = 0.5


def _interval_licks(licks: pd.DataFrame, rule: str) -> pd.DataFrame:
    """Kept licks (identity ``rule``) inside a responded trial's interval, without the choice lick, sorted."""
    if rule not in RULES:
        raise ValueError(f"rule must be one of {list(RULES)}, not {rule!r}")
    m = licks["trial"].notna().to_numpy() & ~licks["is_choice_lick"].to_numpy(bool) \
        & licks[f"kept_{rule}"].to_numpy(bool)
    l = licks.loc[m, ["ses_idx", "trial", "time", "t_from_choice", "t_to_next_cue", "same_spout", "period"]].copy()
    l["trial"] = l["trial"].astype("int64")
    l["same_spout"] = l["same_spout"].astype(bool)
    return l.sort_values(["ses_idx", "trial", "time"], kind="stable").reset_index(drop=True)


def _before_counts(cand_key: np.ndarray, cand_t: np.ndarray, ref_key: np.ndarray, ref_t: np.ndarray) -> np.ndarray:
    """For each candidate (key, t): the number of references with the same key and time < t (vectorised:
    lexicographic search on (key, time))."""
    ref_key = np.asarray(ref_key, np.int64)
    ref_t = np.asarray(ref_t, float)
    order = np.lexsort((ref_t, ref_key))
    rk, rt = ref_key[order], ref_t[order]
    lo = np.searchsorted(rk, cand_key, "left")
    # rank of t inside the key's block: search on a combined monotone value (key block, then time)
    big = np.nanmax(np.abs(np.r_[rt, np.asarray(cand_t, float)])) * 4 + 10 if len(rt) else 1.0
    comb = rk * big + rt
    pos = np.searchsorted(comb, np.asarray(cand_key, np.int64) * big + np.asarray(cand_t, float), "left")
    return np.maximum(pos - lo, 0)


def first_other_lick(trials: pd.DataFrame, licks: pd.DataFrame, definition: RegretDefinition = RegretDefinition(),
                     spout: str = "other") -> pd.DataFrame:
    """The event lick of each trial under ``definition``: the first lick on the other spout (``spout="other"``) or
    the first chosen-spout lick other than the choice lick (``spout="chosen"``, same-spout controls) in
    [choice lick, next go cue) that passes the identity rule, latency window, time before the cue, period and run
    requirement.

    Parameters
    ----------
    trials : DataFrame
        ``trials.parquet``.
    licks : DataFrame
        ``licks.parquet`` (the long lick table).
    definition : RegretDefinition
    spout : {"other", "chosen"}

    Returns
    -------
    DataFrame
        Same index as ``trials``: ``has_next_cue``, ``has_event``, ``event_time`` (s, session clock), ``event_lat``
        (s from the choice lick), ``event_period``, ``n_chosen_before`` (kept chosen-spout licks after the choice
        lick and before the event), ``n_other_before`` (kept other-spout licks before the event: those that failed
        the definition when ``spout="other"``), ``event_to_next_cue``. The session's last trial (no next cue) has
        ``has_event`` False and NaN; without an event the counts are NaN.
    """
    if spout not in ("other", "chosen"):
        raise ValueError("spout must be 'other' or 'chosen'")
    d = definition
    l = _interval_licks(licks, d.rule)
    keys = pd.MultiIndex.from_frame(trials[["ses_idx", "trial"]].astype({"trial": "int64"}))
    lk_key = keys.get_indexer(pd.MultiIndex.from_frame(l[["ses_idx", "trial"]]))
    l = l[lk_key >= 0].copy()
    l["key"] = lk_key[lk_key >= 0]
    same = l["same_spout"].to_numpy()
    tgt = l[same] if spout == "chosen" else l[~same]
    tk, tt = tgt["key"].to_numpy(np.int64), tgt["time"].to_numpy()
    if d.min_other_licks > 1:
        # licks on the event's spout in [t, t + run_window_s) of the same trial, the lick itself included
        n_from = _before_counts(tk, tt + d.run_window_s, tk, tt) - _before_counts(tk, tt, tk, tt)
    else:
        n_from = np.ones(len(tgt), int)
    tl, tc = tgt["t_from_choice"].to_numpy(), tgt["t_to_next_cue"].to_numpy()
    ok = ((tl >= d.lat_min_s - 1e-12) & (tl < d.lat_max_s) & np.isfinite(tc) & (tc >= d.min_before_cue_s)
          & tgt["period"].isin(list(d.periods)).to_numpy() & (n_from >= d.min_other_licks))
    ev = tgt[ok].groupby("key", sort=False).head(1)
    n = len(trials)
    pos = ev["key"].to_numpy(np.int64)
    ev_time = np.full(n, np.nan); ev_time[pos] = ev["time"].to_numpy()
    ev_lat = np.full(n, np.nan); ev_lat[pos] = ev["t_from_choice"].to_numpy()
    ev_cue = np.full(n, np.nan); ev_cue[pos] = ev["t_to_next_cue"].to_numpy()
    ev_per = np.full(n, None, dtype=object); ev_per[pos] = ev["period"].to_numpy()
    n_ch = np.full(n, np.nan); n_ot = np.full(n, np.nan)
    lk_all, lt_all = l["key"].to_numpy(np.int64), l["time"].to_numpy()
    if len(pos):
        n_ch[pos] = _before_counts(pos, ev["time"].to_numpy(), lk_all[same], lt_all[same])
        n_ot[pos] = _before_counts(pos, ev["time"].to_numpy(), lk_all[~same], lt_all[~same])
    has_next = np.isfinite(trials["next_cue"].to_numpy(float))
    has = np.isfinite(ev_time) & has_next
    for a in (ev_time, ev_lat, ev_cue, n_ch, n_ot):
        a[~has] = np.nan
    ev_per[~has] = None
    return pd.DataFrame(dict(has_next_cue=has_next, has_event=has, event_time=ev_time, event_lat=ev_lat,
                             event_period=ev_per, n_chosen_before=n_ch, n_other_before=n_ot,
                             event_to_next_cue=ev_cue), index=trials.index)


def licks_in_window(trials: pd.DataFrame, licks: pd.DataFrame, t_min_s: float, t_max_s: float, spout: str = "other",
                    rule: str = "default", align: str = "choice") -> pd.Series:
    """Kept licks per trial in a window, cut at the next go cue (the choice lick itself is never counted).

    Parameters
    ----------
    trials, licks : DataFrame
        ``trials.parquet`` and ``licks.parquet``.
    t_min_s, t_max_s : float
        ``align="choice"``: latency from the choice lick in [t_min_s, t_max_s). ``align="next_cue"``: time to the
        next go cue in (t_min_s, t_max_s].
    spout : {"other", "chosen", "any"}
    rule : {"default", "r40", "strict"}
    align : {"choice", "next_cue"}

    Returns
    -------
    Series
        Same index as ``trials``; counts (float), NaN on the session's last trial (no next go cue).
    """
    l = _interval_licks(licks, rule)
    if spout == "other":
        l = l[~l["same_spout"]]
    elif spout == "chosen":
        l = l[l["same_spout"]]
    elif spout != "any":
        raise ValueError("spout must be 'other', 'chosen' or 'any'")
    if align == "choice":
        x = l["t_from_choice"].to_numpy()
        m = (x >= t_min_s - 1e-12) & (x < t_max_s)
    elif align == "next_cue":
        x = l["t_to_next_cue"].to_numpy()
        m = (x > t_min_s) & (x <= t_max_s)
    else:
        raise ValueError("align must be 'choice' or 'next_cue'")
    cnt = l[m].groupby(["ses_idx", "trial"]).size()
    keys = pd.MultiIndex.from_frame(trials[["ses_idx", "trial"]].astype({"trial": "int64"}))
    out = pd.Series(cnt.reindex(keys).fillna(0).to_numpy(float), index=trials.index)
    out[~np.isfinite(trials["next_cue"].to_numpy(float))] = np.nan
    return out


def _same(a, b) -> np.ndarray:
    a, b = np.asarray(a, float), np.asarray(b, float)
    return (np.isnan(a) & np.isnan(b)) | (a == b)


def selftest_definitions(out_dir: str = TABLE_DIR) -> pd.DataFrame:
    """The default trial sets and definitions against the built table's columns (single process). One row per
    comparison; raises AssertionError on any mismatch."""
    import time as _time
    tabs = load_tables(out_dir, which=("trials", "licks"))
    tr, lk = tabs["trials"], tabs["licks"]
    rows = []
    ts = trial_sets(tr, TrialSetRule(suspect_spout_sessions="include"))
    for c in ("failure", "success"):
        rows.append(dict(check=f"trial_sets(suspect include) == table {c}", n=len(tr),
                         mismatches=int((ts[c] != tr[c]).sum())))
    sus = suspect_spout_sessions(tr)
    bad_ses = set(sus.loc[sus["suspect"], "ses_idx"])
    print("suspect-spout sessions (share of rewarded trials with an other-spout lick < 1 s; n rewarded):")
    print(sus.sort_values("share_other_within", ascending=False).head(5).to_string(index=False))
    td = trial_sets(tr)
    in_bad = tr["ses_idx"].isin(bad_ses).to_numpy()
    for c in ("failure", "success"):
        diff = (td[c] != tr[c]).to_numpy()
        rows.append(dict(check=f"trial_sets default differs from table {c} only in suspect sessions "
                               f"(removed {int((tr[c].to_numpy() & ~td[c].to_numpy()).sum())} in {len(bad_ses)} sessions)",
                         n=len(tr), mismatches=int((diff & ~in_bad).sum() + (tr[c].to_numpy() & in_bad & td[c].to_numpy()).sum())))
    nxt = np.isfinite(tr["next_cue"].to_numpy(float))
    for rule, suf in RULES.items():
        t0 = _time.time()
        ev = first_other_lick(tr, lk, RegretDefinition(rule=rule))
        dt = _time.time() - t0
        for mine, col in (("event_time", "first_other_time"), ("event_lat", "first_other_lat"),
                          ("n_chosen_before", "n_chosen_before_other")):
            ok = _same(ev[mine].to_numpy()[nxt], tr[f"{col}{suf}"].to_numpy(float)[nxt])
            rows.append(dict(check=f"rule {rule}: {mine} == {col}{suf} (trials with a next cue)", n=int(nxt.sum()),
                             mismatches=int((~ok).sum()), seconds=round(dt, 1)))
    ev = first_other_lick(tr, lk)
    h = ev["has_event"].to_numpy()
    rows.append(dict(check="last trials: has_event all False", n=int((~nxt).sum()), mismatches=int(h[~nxt].sum())))
    rows.append(dict(check="default: event_period == first_other_period", n=int(h.sum()),
                     mismatches=int((ev["event_period"][h] != tr["first_other_period"][h]).sum())))
    rows.append(dict(check="default: event_to_next_cue == first_other_to_next_cue", n=int(h.sum()),
                     mismatches=int((~_same(ev["event_to_next_cue"][h], tr["first_other_to_next_cue"][h])).sum())))
    rows.append(dict(check="default: n_other_before == 0 (first other lick is the event)", n=int(h.sum()),
                     mismatches=int((ev["n_other_before"][h] != 0).sum())))
    for spout, col in (("other", "n_other"), ("chosen", "n_chosen")):
        w = licks_in_window(tr, lk, 0.0, np.inf, spout)
        rows.append(dict(check=f"licks_in_window({spout}, choice, [0, inf)) == {col}", n=int(nxt.sum()),
                         mismatches=int((w[nxt] != tr.loc[nxt, col]).sum())))
    w = licks_in_window(tr, lk, -np.inf, np.inf, "any", align="next_cue")
    rows.append(dict(check="licks_in_window(any, next_cue, all) == n_chosen + n_other", n=int(nxt.sum()),
                     mismatches=int((w[nxt] != (tr.loc[nxt, "n_chosen"] + tr.loc[nxt, "n_other"])).sum())))
    t0 = _time.time()
    v = first_other_lick(tr, lk, RegretDefinition(name="early_run", lat_max_s=2.0, min_other_licks=2, run_window_s=0.5))
    dt = _time.time() - t0
    e = v[v["has_event"]]
    # brute force on the trials of the variant: >= 2 other-spout licks in [t, t + 0.5 s)
    l = _interval_licks(lk, "default")
    l = l[~l["same_spout"]]
    brute = {}
    for (ses, trial), g in l.groupby(["ses_idx", "trial"]):
        t, lat, cue = g["time"].to_numpy(), g["t_from_choice"].to_numpy(), g["t_to_next_cue"].to_numpy()
        hit = [i for i in range(len(t)) if lat[i] < 2.0 and np.isfinite(cue[i])
               and ((t >= t[i]) & (t < t[i] + 0.5)).sum() >= 2]
        brute[(ses, trial)] = t[hit[0]] if hit else np.nan
    keys = pd.MultiIndex.from_frame(tr[["ses_idx", "trial"]].astype({"trial": "int64"}))
    ref = pd.Series(brute, dtype=float).reindex(keys).to_numpy()
    bad = int((~_same(v["event_time"].to_numpy(), ref)).sum())
    rows.append(dict(check="variant early_run (lat < 2 s, >= 2 other licks in 0.5 s) == brute force", n=len(e),
                     mismatches=bad, seconds=round(dt, 1)))
    c = first_other_lick(tr, lk, spout="chosen")
    lc = _interval_licks(lk, "default")
    f = lc[lc["same_spout"]].groupby(["ses_idx", "trial"])["t_from_choice"].min()
    keys = pd.MultiIndex.from_frame(tr[["ses_idx", "trial"]].astype({"trial": "int64"}))
    ref = f.reindex(keys).to_numpy()
    rows.append(dict(check="spout=chosen: event_lat == first chosen-spout lick after the choice lick", n=int(nxt.sum()),
                     mismatches=int((~_same(c["event_lat"].to_numpy()[nxt], ref[nxt])).sum())))
    res = pd.DataFrame(rows)
    assert (res["mismatches"] == 0).all(), res[res["mismatches"] > 0].to_string()
    return res


if __name__ == "__main__":
    # python -m shared.regret_events [--tables] [--records] [--n-jobs 4]
    import argparse
    ap = argparse.ArgumentParser(description="Build the regret-lick event tables and / or the session records")
    ap.add_argument("--tables", action="store_true")
    ap.add_argument("--records", action="store_true")
    ap.add_argument("--n-jobs", type=int, default=4)
    ap.add_argument("--selftest", action="store_true", help="check trial_sets / first_other_lick against the table")
    a = ap.parse_args()
    if a.selftest:
        print(selftest_definitions().to_string(index=False))
    if a.tables:
        t = build_tables(n_jobs=a.n_jobs)
        print(t["counts"].to_string(index=False))
    if a.records:
        print(build_records(n_jobs=a.n_jobs)["me_ok"].value_counts())
