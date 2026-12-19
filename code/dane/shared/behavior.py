"""Task-behaviour events: lick bouts, instructed vs uninstructed split, task context.

Copied unchanged from ``behavior_utils`` on the ``movement-da-ne`` branch; only the functions
the movement analyses use.

Lick bouts come from the library (``aind_dynamic_foraging_basic_analysis.licks.annotation``,
bout gap ``BOUT_THRESHOLD`` = 0.7 s), so every analysis groups licks the same way.

Clock: session time (s from the first go cue), the clock of the ``*_in_session`` trial
columns and ``df_events['timestamps']``.
"""

from __future__ import annotations

from types import SimpleNamespace
from typing import Tuple

import numpy as np
import pandas as pd

from shared.signal import nearest_partner

__all__ = ["lick_bouts", "classify_bout_times", "label_context", "auto_water_no_response", "AUTO_NR_LABEL"]

#: context of the auto water given without a response (review CHK2-3)
AUTO_NR_LABEL = "auto water, no response"


def lick_bouts(df_events: pd.DataFrame) -> pd.DataFrame:
    """One row per lick bout, grouped by the library's ``annotate_lick_bouts``.

    Parameters
    ----------
    df_events : pandas.DataFrame
        ``timestamps`` and ``event``; rows with ``event`` ``left_lick_time`` /
        ``right_lick_time`` are the licks (other rows are ignored).

    Returns
    -------
    pandas.DataFrame
        ``bout_number, onset, offset, n_licks``.
    """
    from aind_dynamic_foraging_basic_analysis.licks import annotation

    events = df_events.sort_values("timestamps").reset_index(drop=True)
    licks = events[events["event"].isin(["left_lick_time", "right_lick_time"])]
    if licks.empty:
        return pd.DataFrame(columns=["bout_number", "onset", "offset", "n_licks"])
    annotated = annotation.annotate_lick_bouts(SimpleNamespace(df_events=events))
    g = annotated.groupby("bout_number")["timestamps"]
    return pd.DataFrame({"onset": g.min(), "offset": g.max(), "n_licks": g.size()}).reset_index()


def classify_bout_times(
    bout_times: np.ndarray,
    go_cue_times: np.ndarray,
    go_response_window_s: float,
    iti_min_post_cue_s: float,
    iti_min_pre_next_s: float,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Split bout onset times into within-trial (go-responsive) vs ITI classes
    relative to the surrounding go cues.

    A bout is **go-responsive** if it starts at or after the preceding go cue
    and within `go_response_window_s` of it. A bout is **ITI** if it starts
    more than `iti_min_post_cue_s` after the preceding go cue AND more than
    `iti_min_pre_next_s` before the next go cue. A bout lacking a preceding or
    following go cue, or falling in neither window, is excluded from both
    classes (this is deliberate — the gap between the two windows is a
    no-man's-land, not an ITI bout by a looser definition).

    Parameters
    ----------
    bout_times : array-like of float
        Bout onset times, in session time. Need not be pre-sorted.
    go_cue_times : array-like of float
        Go-cue onset times, in session time. Need not be pre-sorted.
    go_response_window_s : float
        Max time after the preceding go cue for a bout to count as
        go-responsive.
    iti_min_post_cue_s : float
        Min time after the preceding go cue for a bout to count as ITI.
    iti_min_pre_next_s : float
        Min time before the next go cue for a bout to count as ITI.

    Returns
    -------
    (go_responsive_times, iti_times) : tuple of np.ndarray
        Bout onset times in each class, sorted ascending.
    """
    bout_times = np.sort(np.asarray(bout_times, dtype=float))
    go_cues = np.sort(np.asarray(go_cue_times, dtype=float))

    prev_idx = np.searchsorted(go_cues, bout_times, side="right") - 1
    next_idx = prev_idx + 1
    has_prev = prev_idx >= 0
    has_next = next_idx < len(go_cues)

    dt_prev = np.full(len(bout_times), np.nan)
    dt_next = np.full(len(bout_times), np.nan)
    dt_prev[has_prev] = bout_times[has_prev] - go_cues[prev_idx[has_prev]]
    dt_next[has_next] = go_cues[next_idx[has_next]] - bout_times[has_next]

    go_resp_mask = has_prev & (dt_prev >= 0) & (dt_prev <= go_response_window_s)
    iti_mask = (
        has_prev & has_next
        & (dt_prev > iti_min_post_cue_s)
        & (dt_next > iti_min_pre_next_s)
    )

    return bout_times[go_resp_mask], bout_times[iti_mask]


def _flag(x) -> np.ndarray:
    return pd.to_numeric(x, errors="coerce").fillna(0).to_numpy(float) > 0


def reward_delivered(trials: pd.DataFrame) -> np.ndarray:
    """Whether the mouse got water on each trial: an earned reward or auto water (``extra_reward``), responded or not.

    The one definition of "rewarded" for reward history and the task model's outcome events (review H-1 / TM-1,
    Matt 2026-12-18: auto water that was delivered counts as a reward). Trial sets that leave auto-water trials out
    (``kept``) are unchanged by it. Raises if ``extra_reward`` is absent, so a table without it is never read as
    "no auto water"."""
    if "extra_reward" not in trials:
        raise KeyError("reward_delivered needs extra_reward (auto water) in the trial table")
    return _flag(trials["earned_reward"]) | _flag(trials["extra_reward"])


def reward_event_times(trials: pd.DataFrame) -> np.ndarray:
    """Time of each trial's outcome event (session clock): the outcome time of a responded trial; for a trial
    without a response that got water (auto water), the water's time (``reward_time_in_session``, else the go cue);
    NaN for an ignored trial without water. Stage 6's rule (``precue_state.session_inputs``, ``event_rule
    "reward_time"``), shared since review TM-1."""
    resp = (trials["animal_response"] < 2).to_numpy()
    out = trials["reward_outcome_time_in_session"].to_numpy(float)
    cue = trials["goCue_start_time_in_session"].to_numpy(float)
    rt = trials["reward_time_in_session"].to_numpy(float) if "reward_time_in_session" in trials \
        else np.full(len(trials), np.nan)
    water = np.where(np.isfinite(rt), rt, cue)
    return np.where(resp, out, np.where(reward_delivered(trials), water, np.nan))


def auto_water_no_response(trials: pd.DataFrame) -> np.ndarray:
    """Trials without a response that carry auto water (water ~19 ms after the go cue; review CHK2-2/3). Under H-1 they
    count as reward in reward history and in the task model's outcome events, but they are neither a no-outcome cue
    nor an ordinary rewarded trial, so they leave every no-response set and get their own context label."""
    responded = (trials["animal_response"] < 2).to_numpy()
    auto = pd.to_numeric(trials["extra_reward"], errors="coerce").fillna(0).to_numpy(float) > 0 \
        if "extra_reward" in trials else np.zeros(len(trials), bool)
    return ~responded & auto


def label_context(times, trials: pd.DataFrame, licks, outcome_win: Tuple[float, float] = (0.0, 1.5),
                  cue_win: Tuple[float, float] = (0.0, 1.5), lick_win_s: float = 1.0) -> np.ndarray:
    """Task context of each event time.

    In order of precedence: ``rewarded`` / ``unrewarded`` (within ``outcome_win`` after that
    outcome; rewarded = :func:`reward_delivered`, at :func:`reward_event_times`, so auto water after a response
    counts), ``auto water, no response`` (within ``outcome_win`` after the water of an unresponded auto-water
    trial, :data:`AUTO_NR_LABEL`, review CHK2-3; same precedence as an unrewarded outcome),
    ``cue, no response`` (within ``cue_win`` after the go cue of an ignored trial without water),
    ``licking`` (a lick within ±``lick_win_s``), ``quiet`` (none of these).

    Parameters
    ----------
    times : array_like
        Event times (session clock).
    trials : pandas.DataFrame
        ``animal_response`` (2 = no response), ``earned_reward``, ``extra_reward``,
        ``reward_outcome_time_in_session``, ``goCue_start_time_in_session`` (``reward_time_in_session``).
    licks : array_like
        Sorted lick times (either side).
    """
    times = np.asarray(times, float)
    responded = (trials["animal_response"] < 2).to_numpy()
    rewarded = reward_delivered(trials)
    out = reward_event_times(trials)
    cue = trials["goCue_start_time_in_session"].to_numpy(float)

    def within(ev, win):
        ev = np.sort(ev[np.isfinite(ev)])
        if len(ev) == 0:
            return np.zeros(len(times), bool)
        j = np.searchsorted(ev, times, side="right") - 1  # last event at or before t
        ok = j >= 0
        d = np.full(len(times), np.inf)
        d[ok] = times[ok] - ev[j[ok]]
        return (d >= win[0]) & (d <= win[1])

    labels = np.full(len(times), "quiet", dtype=object)
    _, lag = nearest_partner(times, licks)
    labels[np.abs(lag) <= lick_win_s] = "licking"
    auto_nr = auto_water_no_response(trials)
    labels[within(cue[~responded & ~rewarded], cue_win)] = "cue, no response"
    labels[within(out[auto_nr], outcome_win)] = AUTO_NR_LABEL
    labels[within(out[responded & ~rewarded], outcome_win)] = "unrewarded"
    labels[within(out[rewarded & ~auto_nr], outcome_win)] = "rewarded"
    return labels
