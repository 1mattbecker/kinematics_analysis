"""
readiness_vigor.py — trial tables, inclusion rules and measures for the readiness-vs-vigor analyses.

Used by ``kin_09_readiness_vigor`` (A1, A2) and ``eph_10`` (A3); the plan is
``docs/readiness_vigor_plan.md``. Imported as ``rv``.

Readiness is the reaction time of a trial's first movement after the go cue (``latency_from_go`` of
``number_in_trial == 1``). Vigor is that movement's outbound peak speed adjusted for amplitude: the
residual of log ``out_peak_speed`` on log ``amplitude``, fit per session over the included trials.
``amplitude`` is the movement's largest distance from the jaw, where its outbound phase ends.

Trial types come from the task's own record, each session's ``trials.parquet`` (data-utils
``create_df_trials`` plus the library's columns): responded = ``animal_response`` in {0, 1} (judged by
the task against the session's response window); rewarded = ``earned_reward``. The lick and movement
flags ``cue_response`` and ``rewarded`` (basic-analysis) are not trial types: ``cue_response`` is the
first bout-starting lick within a fixed 1 s of the go cue, and ``rewarded`` marks the lick before any
reward delivery, auto and manual water included.

Trials whose outcome is not a task outcome (``extra_reward``: auto or manual water;
``reward_before_choice``) are excluded, as is the trial after each, whose previous outcome is then
undefined. ``outcome_block`` numbers the stretches between such trials, so trial-over-trial
differences and reward-history lags can avoid reaching across one.

numpy / pandas only.

Contents
--------
:func:`subject_of`, :func:`trial_outcomes`, :func:`spanned_trials`, :func:`engaged_through`,
:func:`first_movement_trials`, :func:`add_vigor`, :func:`build_trial_table`,
:func:`inclusion_summary`, :func:`reward_history`, :func:`movement_before_cue`
"""

from __future__ import annotations

from typing import Callable, Optional

import numpy as np
import pandas as pd

# RT floor: the trough between the early mode (0-20 ms, ~1.7% of first movements) and the main mode
# (rising from ~40 ms, peak at 80 ms) of the v0.5.3 first-movement RTs (kin_09 §2).
RT_FLOOR_S = 0.030
RT_FLOOR_CHECK_S = 0.050           # sensitivity check

AMPLITUDE_COL = "amplitude"        # primary amplitude for the vigor adjustment
AMPLITUDE_CHECK_COL = "out_path_length"

# Engagement: a session ends at the last ENGAGE_WINDOW-trial window with response rate >= ENGAGE_MIN_RATE.
ENGAGE_WINDOW = 20
ENGAGE_MIN_RATE = 0.5

MOVEMENT_COLS = ["movement_id", "latency_from_go", "out_peak_speed", "out_mean_speed",
                 "out_duration", "out_path_length", "amplitude", "displacement", "peak_speed"]


def subject_of(session: str) -> str:
    """Subject id of a session folder name (``behavior_<subject>_<date>_<time>``)."""
    return session.split("_")[1]


def _flag(series: pd.Series) -> pd.Series:
    """Nullable boolean column → plain bool, NA as False."""
    return series.astype("boolean").fillna(False).astype(bool)


def trial_outcomes(trials: pd.DataFrame) -> pd.DataFrame:
    """One row per trial of a session, from its ``trials.parquet``.

    Parameters
    ----------
    trials : pandas.DataFrame
        ``trial`` (column or index), ``goCue_start_time_in_session``, ``animal_response``
        (0 = left, 1 = right, 2 = no response), ``earned_reward``, ``extra_reward`` and, when
        present, ``reward_before_choice``.

    Returns
    -------
    pandas.DataFrame
        Indexed by ``trial`` (sorted): ``go_cue_time``, ``responded``, ``rewarded`` (earned),
        ``extra_reward``, ``reward_before_choice``, ``choice`` (0 left, 1 right, NaN no response),
        ``switch`` (the choice differs from the last choice made; NA without one),
        ``outcome_unusable`` (extra reward or reward before choice),
        ``after_unusable`` (the previous trial's outcome is unusable) and ``outcome_block``
        (increments at each unusable trial).
    """
    t = trials if "trial" in trials.columns else trials.rename_axis("trial").reset_index()
    t = t.sort_values("trial")
    responded = t["animal_response"].isin([0, 1]).to_numpy()
    out = pd.DataFrame({
        "go_cue_time": t["goCue_start_time_in_session"].to_numpy(float),
        "responded": responded,
        "rewarded": _flag(t["earned_reward"]).to_numpy() & responded,
        "extra_reward": _flag(t["extra_reward"]).to_numpy(),
        "reward_before_choice": (_flag(t["reward_before_choice"]).to_numpy()
                                 if "reward_before_choice" in t else False),
    }, index=pd.Index(t["trial"].astype(int).to_numpy(), name="trial"))
    # Choice and switching: the last choice made, skipping trials without a response.
    choice = t["animal_response"].where(t["animal_response"].isin([0, 1])).to_numpy()
    last_choice = pd.Series(choice).ffill().shift(1).to_numpy()
    out["choice"] = choice
    out["switch"] = pd.array(np.where(np.isfinite(choice) & np.isfinite(last_choice),
                                      choice != last_choice, pd.NA), dtype="boolean")
    out["outcome_unusable"] = out["extra_reward"] | out["reward_before_choice"]
    out["after_unusable"] = out["outcome_unusable"].shift(1, fill_value=False).astype(bool)
    out["outcome_block"] = out["outcome_unusable"].cumsum().to_numpy()
    return out


def spanned_trials(movements: pd.DataFrame, go_cue_time: pd.Series) -> np.ndarray:
    """Trials whose go cue falls inside a movement (``spans_go_cue``).

    Their first movement after the cue starts with the tongue already out, so its RT is not a
    reaction time. ``go_cue_time`` is indexed by trial; trials with a NaN go cue (no movement,
    when rebuilt from movements) cannot be matched and are not needed, having no first movement.
    """
    go = go_cue_time.dropna().sort_values()
    span = movements[movements["spans_go_cue"].astype(bool)]
    if span.empty or go.empty:
        return np.array([], dtype=int)
    times = go.to_numpy(float)
    lo = np.searchsorted(times, span["start_time"].to_numpy(float), side="left")
    hi = np.searchsorted(times, span["end_time"].to_numpy(float), side="right")
    hit = np.unique(np.concatenate([np.arange(a, b) for a, b in zip(lo, hi)] or [[]]).astype(int))
    return go.index.to_numpy()[hit].astype(int)


def engaged_through(responded, window: int = ENGAGE_WINDOW, min_rate: float = ENGAGE_MIN_RATE) -> int:
    """Position of the last trial of a session's engaged part.

    The end of the last full ``window``-trial window whose response rate is at least ``min_rate``;
    -1 when there is none. ``responded`` is in trial order.
    """
    r = pd.Series(np.asarray(responded, float)).rolling(window, min_periods=window).mean()
    ok = np.flatnonzero(r.to_numpy() >= min_rate)
    return int(ok[-1]) if len(ok) else -1


def first_movement_trials(movements: pd.DataFrame, trials: pd.DataFrame,
                          rt_floor_s: float = RT_FLOOR_S) -> pd.DataFrame:
    """One session → one row per trial: first-movement measures and inclusion flags.

    Columns: the :func:`trial_outcomes` columns; ``rt`` (first movement's ``latency_from_go``),
    ``rt_cueresponse`` (the cue-response movement's: first bout-starting lick within 1 s),
    ``first_is_cue_response``; the first movement's ``out_*``, ``amplitude``, ``displacement`` and
    ``peak_speed``; the flags ``spanned``, ``engaged``, ``below_floor``, ``no_outbound`` (no positive
    ``out_peak_speed`` or ``amplitude``) and ``include``: responded, a first movement, neither the
    trial's nor the previous trial's outcome unusable, and none of the other exclusions. Every trial
    of the task stays in the table: the excluded ones are reward history for A2.
    """
    out = trial_outcomes(trials)
    mv = movements[movements["trial"].notna()].copy()
    mv["trial"] = mv["trial"].astype(int)

    first = (mv[mv["number_in_trial"] == 1].sort_values("start_time")
             .drop_duplicates("trial").set_index("trial")[MOVEMENT_COLS])
    cue = (mv[_flag(mv["cue_response"])].sort_values("start_time")
           .drop_duplicates("trial").set_index("trial"))

    out = out.join(first.rename(columns={"latency_from_go": "rt"}))
    out["rt_cueresponse"] = cue["latency_from_go"].reindex(out.index)
    out["first_is_cue_response"] = (out["movement_id"] == cue["movement_id"].reindex(out.index)
                                    ).fillna(False).astype(bool)

    out["spanned"] = out.index.isin(spanned_trials(movements, out["go_cue_time"]))
    out["engaged"] = np.arange(len(out)) <= engaged_through(out["responded"])
    out["below_floor"] = out["rt"] < rt_floor_s
    out["no_outbound"] = ~((out["out_peak_speed"] > 0) & (out["amplitude"] > 0))

    out["include"] = (out["responded"] & out["rt"].notna() & ~out["spanned"]
                      & ~out["outcome_unusable"] & ~out["after_unusable"] & out["engaged"]
                      & ~out["below_floor"] & ~out["no_outbound"])
    return out


def add_vigor(table: pd.DataFrame, amplitude_col: str = AMPLITUDE_COL, out_col: str = "vigor",
              speed_col: str = "out_peak_speed") -> pd.DataFrame:
    """Amplitude-adjusted vigor: residual of log ``speed_col`` on log ``amplitude_col``.

    Fit by least squares per session over the included trials with both values positive; NaN on
    every other row. Adds ``out_col`` and returns a copy.
    """
    out = table.copy()
    out[out_col] = np.nan
    for _, g in out.groupby("session"):
        ok = g["include"] & (g[speed_col] > 0) & (g[amplitude_col] > 0)
        if ok.sum() < 3:
            continue
        x = np.log(g.loc[ok, amplitude_col].to_numpy(float))
        y = np.log(g.loc[ok, speed_col].to_numpy(float))
        slope, intercept = np.polyfit(x, y, 1)
        out.loc[ok[ok].index, out_col] = y - (intercept + slope * x)
    return out


def build_trial_table(movements: pd.DataFrame,
                      load_trials: Callable[[str], Optional[pd.DataFrame]],
                      rt_floor_s: float = RT_FLOOR_S) -> pd.DataFrame:
    """Every session's :func:`first_movement_trials`, pooled, with the measures of the plan.

    Parameters
    ----------
    movements : pandas.DataFrame
        Pooled movements (``kin_utils.POOLED_MOVEMENTS``) or a concatenation of sessions'
        ``movements.parquet`` with a ``session`` column.
    load_trials : callable
        ``session -> trials.parquet`` table, or None when the session has none (e.g.
        ``model_latents.load_session_trials``). Sessions without one are left out and listed in
        ``table.attrs["no_trials"]``.
    rt_floor_s : float
        RT floor (s).

    Returns
    -------
    pandas.DataFrame
        One row per (session, trial) with ``session``, ``subject``, ``trial``, ``log_rt``,
        ``log_rt_cueresponse``, ``vigor`` (amplitude-adjusted), ``vigor_path`` (adjusted for
        ``out_path_length``), the log raw speeds and duration, and the inclusion flags; None when
        no session has a trial table.
    """
    frames, missing = [], []
    for session, mv in movements.groupby("session", sort=True):
        trials = load_trials(session)
        if trials is None:
            missing.append(session)
            continue
        t = first_movement_trials(mv, trials, rt_floor_s=rt_floor_s).reset_index()
        t.insert(0, "session", session)
        frames.append(t)
    if not frames:
        return None
    table = pd.concat(frames, ignore_index=True)
    table.insert(1, "subject", table["session"].map(subject_of))

    table["log_rt"] = np.log(table["rt"].where(table["rt"] > 0))
    table["log_rt_cueresponse"] = np.log(table["rt_cueresponse"].where(table["rt_cueresponse"] > 0))
    for col in ("out_peak_speed", "out_mean_speed", "out_duration"):
        table[f"log_{col}"] = np.log(table[col].where(table[col] > 0))
    table = add_vigor(table, AMPLITUDE_COL, "vigor")
    table = add_vigor(table, AMPLITUDE_CHECK_COL, "vigor_path")
    table.attrs["no_trials"] = missing
    return table


def inclusion_summary(table: pd.DataFrame) -> pd.DataFrame:
    """Trials left after each inclusion step, in order, pooled and per session (median).

    Steps: all trials → responded → with a first movement → not spanned → a task outcome → the
    previous trial's outcome usable → engaged → at or above the RT floor → with an outbound phase.
    """
    steps = [
        ("all trials", pd.Series(True, index=table.index)),
        ("responded", table["responded"]),
        ("first movement", table["rt"].notna()),
        ("go cue not spanned", ~table["spanned"]),
        ("task outcome (no extra reward or reward before choice)", ~table["outcome_unusable"]),
        ("previous trial's outcome usable", ~table["after_unusable"]),
        ("engaged", table["engaged"]),
        ("RT >= floor", ~table["below_floor"]),
        ("outbound phase", ~table["no_outbound"]),
    ]
    keep = pd.Series(True, index=table.index)
    rows = []
    for name, cond in steps:
        keep &= cond.astype(bool)
        per_session = keep.groupby(table["session"]).sum()
        rows.append((name, int(keep.sum()), float(per_session.median())))
    return pd.DataFrame(rows, columns=["step", "trials", "median_per_session"]).set_index("step")


def reward_history(table: pd.DataFrame, tau: float, ignore_weight: float = 0.05) -> pd.Series:
    """Exponentially weighted earned reward over the trials before each trial.

    ``h[n] = sum_k (1 - a) a^(k-1) rewarded[n-k]`` with ``a = exp(-1/tau)`` (trials). A trial whose
    history reaches an unusable outcome (extra reward, reward before choice) at a lag whose weight
    is at least ``ignore_weight`` of the lag-1 weight gets NaN, the same rule as for discrete lags.

    Parameters
    ----------
    table : pandas.DataFrame
        :func:`build_trial_table` output (every trial of each session).
    tau : float
        Time constant (trials).

    Returns
    -------
    pandas.Series
        Aligned to ``table``'s index.
    """
    a = np.exp(-1.0 / tau)
    reach = max(1, int(np.ceil(np.log(ignore_weight) / np.log(a)))) if a > 0 else 1
    out = pd.Series(np.nan, index=table.index)
    for _, g in table.sort_values(["session", "trial"]).groupby("session"):
        rew = g["rewarded"].astype(float).to_numpy()
        bad = g["outcome_unusable"].to_numpy(bool)
        h = np.zeros(len(g))
        acc = 0.0
        for i in range(len(g)):
            h[i] = acc
            acc = a * acc + (1 - a) * (0.0 if bad[i] else rew[i])
        recent_bad = pd.Series(bad.astype(float)).rolling(reach, min_periods=1).max().shift(1, fill_value=0)
        h[recent_bad.to_numpy() > 0] = np.nan
        out.loc[g.index] = h
    return out


def movement_before_cue(movements: pd.DataFrame, table: pd.DataFrame,
                        window: tuple = (-1.0, 0.0)) -> pd.DataFrame:
    """Tongue movement before each go cue.

    Returns, aligned to ``table``'s index: ``move_in_window`` (a movement overlaps
    ``go_cue_time + window``) and ``time_since_last_move`` (go cue minus the end of the last
    movement ending before it; NaN if none). Spike counts in a pre-cue window should come from
    trials without movement there, since LC firing follows movement within ~100 ms.
    """
    flags = pd.DataFrame(index=table.index, columns=["move_in_window", "time_since_last_move"], dtype=float)
    for session, g in table.groupby("session"):
        m = movements[movements["session"] == session].sort_values("end_time")
        st, en = m["start_time"].to_numpy(float), m["end_time"].to_numpy(float)
        go = g["go_cue_time"].to_numpy(float)
        inside = np.array([float(np.any((st < t + window[1]) & (en > t + window[0]))) if np.isfinite(t)
                           else np.nan for t in go])
        k = np.searchsorted(en, go, side="right") - 1
        since = np.where((k >= 0) & np.isfinite(go), go - en[np.clip(k, 0, None)], np.nan)
        flags.loc[g.index, "move_in_window"] = inside
        flags.loc[g.index, "time_since_last_move"] = since
    return flags
