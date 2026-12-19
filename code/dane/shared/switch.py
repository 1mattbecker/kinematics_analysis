"""Trial types and the switch rule, shared by stage 4 and stage 6 (switch against stay, I-9).

* :func:`trial_outcomes` moved here unchanged from ``analysis/precue_state.py`` (2026-12-17), which imports it
  from here; it is ``readiness_vigor.trial_outcomes``: responded, earned reward, extra reward, reward before the
  choice, choice, ``switch`` (a responded trial's choice differs from the last responded trial's; no-response
  trials are skipped), unusable outcomes.
* :func:`switch_table`, :func:`switch_rows`, :func:`switch_cells` are the row building of
  ``fig/paper_2026_12/panel_switch.py`` (2026-12-14), moved without change so that stage 4's ``switch`` section
  (``outcome_coding_supp``) and stage 6's ``switch_precue`` section (``precue_state_supp``) use the same rows.
"""
from __future__ import annotations

from typing import Iterable, Sequence

import numpy as np
import pandas as pd

from shared import behavior as bh

__all__ = ["trial_outcomes", "earned_reward", "switch_table", "switch_history", "switch_rows", "switch_cells", "count_rows",
           "SIGNAL_NAME"]

SIGNAL_NAME = {"latNAcc": "DA", "PL": "NE", "medNAcc": "DA medNAcc", "ME": "ME"}


def _flag(series):
    """Nullable boolean column -> plain bool, NA as False."""
    return series.astype("boolean").fillna(False).astype(bool)


def trial_outcomes(trials):
    """One row per trial of a session (``readiness_vigor.trial_outcomes``): ``go_cue_time``,
    ``responded``, ``rewarded`` (water delivered, review H-1), ``extra_reward``, ``reward_before_choice``, ``choice``,
    ``switch``, ``outcome_unusable``, ``after_unusable``, ``outcome_block``; indexed by trial. The earned reward
    alone: :func:`earned_reward`."""
    t = trials if "trial" in trials.columns else trials.rename_axis("trial").reset_index()
    t = t.sort_values("trial")
    responded = t["animal_response"].isin([0, 1]).to_numpy()
    out = pd.DataFrame({
        "go_cue_time": t["goCue_start_time_in_session"].to_numpy(float),
        "responded": responded,
        "rewarded": bh.reward_delivered(t) & responded,    # water delivered (review H-1); auto-water trials
                                                             # stay out as outcome_unusable
        "extra_reward": _flag(t["extra_reward"]).to_numpy(),
        "reward_before_choice": (_flag(t["reward_before_choice"]).to_numpy()
                                 if "reward_before_choice" in t else False),
    }, index=pd.Index(t["trial"].astype(int).to_numpy(), name="trial"))
    choice = t["animal_response"].where(t["animal_response"].isin([0, 1])).to_numpy()
    last_choice = pd.Series(choice).ffill().shift(1).to_numpy()
    out["choice"] = choice
    out["switch"] = pd.array(np.where(np.isfinite(choice) & np.isfinite(last_choice),
                                      choice != last_choice, pd.NA), dtype="boolean")
    out["outcome_unusable"] = out["extra_reward"] | out["reward_before_choice"]
    out["after_unusable"] = out["outcome_unusable"].shift(1, fill_value=False).astype(bool)
    out["outcome_block"] = out["outcome_unusable"].cumsum().to_numpy()
    return out


def earned_reward(trials) -> pd.Series:
    """Earned reward of each responded trial (bool, indexed by trial as :func:`trial_outcomes`): the reward the
    behavioural model's Q and RPE are fitted on, without auto water (review CHK3-1)."""
    t = trials if "trial" in trials.columns else trials.rename_axis("trial").reset_index()
    t = t.sort_values("trial")
    responded = t["animal_response"].isin([0, 1]).to_numpy()
    return pd.Series(_flag(t["earned_reward"]).to_numpy() & responded,
                     index=pd.Index(t["trial"].astype(int).to_numpy(), name="trial"), name="earned")


def switch_table(recs: Iterable[dict], reward: str = "delivered") -> pd.DataFrame:
    """Per session and trial of the session records: ``switch`` (against the last responded trial),
    ``switch_next`` (the next responded trial's switch) and ``prev_rewarded`` (the last responded trial's reward:
    ``reward="delivered"``, the default, water delivered including auto water (review H-1: what the mouse got on the
    previous trial); ``"earned"``, the earned reward only (review CHK3-1, for comparison)); NaN where undefined."""
    if reward not in ("delivered", "earned"):
        raise ValueError(f"reward must be 'delivered' or 'earned', not {reward!r}")
    out = []
    for r in recs:
        o = trial_outcomes(r["trials"])
        if reward == "earned":
            o = o.assign(rewarded=earned_reward(r["trials"]))
        resp = o[o["responded"]]
        nxt = resp["switch"].shift(-1)
        prev_rew = resp["rewarded"].shift(1)
        x = pd.DataFrame(dict(ses_idx=r["ses_idx"], trial=o.index.to_numpy(), switch=o["switch"].astype("float")))
        x["switch_next"] = x["trial"].map(nxt.astype("float"))
        x["prev_rewarded"] = x["trial"].map(prev_rew.astype("float"))
        out.append(x)
    return pd.concat(out, ignore_index=True)


def switch_history(recs: Iterable[dict]) -> pd.DataFrame:
    """Per session and responded trial (new, I-9 fix round 2026-12-17; the check's ``common.load``): ``run`` = the
    responded trials on this side so far (1 = the first trial after a switch; NaN on the session's first response
    and on the 2nd and 3rd response when they continue it, whose start is unknown; from the 4th response of that
    first run on, its position, a lower bound that is >= 4 as the run terms need),
    ``back1`` = a switch to the side chosen 2 responses ago (A-B-A), ``back2`` = a switch to the side chosen 3
    responses ago that was not chosen 2 ago (A-B-B-A), ``switch_other`` = any other switch (side not chosen in the
    last 2 responses before the one just left). No-response trials are skipped, as for ``switch``. Where the sides
    chosen before a switch are unknown (the session's first 2-3 responses) the labels that depend on them are NaN
    (review SW-1)."""
    out = []
    for r in recs:
        o = trial_outcomes(r["trials"])
        resp = o[o["responded"]]
        ch = resp["choice"].to_numpy(float)
        n = len(ch)
        run = np.full(n, np.nan)
        first = True                                   # still in the session's first run (start unknown)
        for i in range(1, n):
            if ch[i] != ch[i - 1]:
                first = False
                run[i] = 1.0
            elif not first:
                run[i] = run[i - 1] + 1
            else:
                # review SW-1: a stay in the session's first run has run >= i + 1 (its start is unknown): only
                # ">= 4th trial on the side" is then known, so run is that lower bound from i + 1 = 4 on, NaN
                # before (2nd and 3rd response: could be the 2nd, 3rd or a later trial on the side)
                run[i] = float(i + 1) if i + 1 >= 4 else np.nan
        sw = np.r_[np.nan, (ch[1:] != ch[:-1]).astype(float)]
        ch2 = np.r_[np.full(2, np.nan), ch[:-2]] if n >= 2 else np.full(n, np.nan)
        ch3 = np.r_[np.full(3, np.nan), ch[:-3]] if n >= 3 else np.full(n, np.nan)
        ch2, ch3 = ch2[:n], ch3[:n]
        back1 = np.where(sw == 1, (ch2 == ch).astype(float), 0.0)
        back2 = np.where(sw == 1, ((ch2 != ch) & (ch3 == ch)).astype(float), 0.0)
        other = np.where(sw == 1, ((back1 == 0) & (back2 == 0)).astype(float), 0.0)
        bad = ~np.isfinite(sw)
        for a in (back1, back2, other):
            a[bad] = np.nan
        # review SW-1 (Matt 2026-12-18): NaN where the sides chosen before a switch are unknown. A switch whose
        # side 2 responses ago is unknown: all three NaN. Side 2 ago known and different, side 3 ago unknown:
        # back1 = 0 is known, back2 and switch_other are not.
        sw1 = sw == 1
        unk2 = sw1 & ~np.isfinite(ch2)
        unk3 = sw1 & np.isfinite(ch2) & (ch2 != ch) & ~np.isfinite(ch3)
        back1[unk2] = np.nan
        back2[unk2 | unk3] = np.nan
        other[unk2 | unk3] = np.nan
        out.append(pd.DataFrame(dict(ses_idx=r["ses_idx"], trial=resp.index.to_numpy(), run=run, back1=back1,
                                     back2=back2, switch_other=other)))
    return pd.concat(out, ignore_index=True)


def count_rows(step: str, d: pd.DataFrame, excluded: str = "", region_col: str = "region") -> pd.DataFrame:
    """Per region: mice, sites, sessions, trials (unique session x trial), site-trial rows (``common._count``)."""
    rows = []
    for reg, g in d.groupby(region_col):
        rows.append(dict(step=step, region=reg, signal=SIGNAL_NAME.get(reg, reg), mice=g["subject"].nunique(),
                         sites=g["site"].nunique() if "site" in g else np.nan,
                         sessions=g["ses_idx"].nunique(), trials=g.drop_duplicates(["ses_idx", "trial"]).shape[0],
                         site_trials=len(g), excluded=excluded))
    return pd.DataFrame(rows)


def switch_rows(s5: pd.DataFrame, recs: Iterable[dict], regions: Sequence[str]):
    """Stage 6 section 5's rows (stage 4's trial set) of ``regions`` with ``switch``, ``switch_next``,
    ``prev_rewarded`` and ``switch_x_reward``; rows without a switch value (a session's first response) dropped.
    Returns ``(rows, counts)``."""
    d = s5[s5["region"].isin(list(regions))].copy()
    counts = [count_rows("stage 4 trial set (stage 6 section 5 rows, unfiltered), DA and NE", d)]
    d = d.merge(switch_table(recs), on=["ses_idx", "trial"], how="left")
    d = d[d["switch"].notna()].copy()
    counts.append(count_rows("with a switch value (not the first response of the session)", d))
    d["subject"] = d["subject"].astype(str)
    d["rewarded"] = d["rewarded"].astype(bool)
    d["switch_x_reward"] = d["switch"] * d["rewarded"]
    return d, pd.concat(counts, ignore_index=True)


def switch_cells(d: pd.DataFrame, min_switch: int, min_per_outcome: int) -> set:
    """Site x session cells with ``min_switch`` or more switch trials and ``min_per_outcome`` in each outcome (a cell
    without switches would give the switch term a value of 0)."""
    g = d.groupby(["site", "ses_idx"])
    n = g["switch"].sum()
    n_rew = d[d["rewarded"]].groupby(["site", "ses_idx"])["switch"].sum().reindex(n.index, fill_value=0)
    n_unr = d[~d["rewarded"]].groupby(["site", "ses_idx"])["switch"].sum().reindex(n.index, fill_value=0)
    ok = (n >= min_switch) & (n_rew >= min_per_outcome) & (n_unr >= min_per_outcome)
    return set(ok[ok].index)
