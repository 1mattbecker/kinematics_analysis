"""
Large DA / NE transients between trials, by category, for the reverse-correlation clip reel.

Categories (peaks of the z-scored 20 Hz traces, ``transients.detect_transients``, prominence in z):

* ``both``     DA >= ``LARGE_PROM`` and NE >= ``LARGE_PROM``, peaks within +-``BOTH_WIN_S``;
               the event time is the mean of the two peaks.
* ``da_only``  DA >= ``LARGE_PROM`` with no NE peak >= ``PARTNER_PROM`` within +-``SOLO_WIN_S``.
* ``ne_only``  the same with DA and NE swapped.
* ``control``  ITI times on a ``CONTROL_STEP_S`` grid with no peak >= ``PARTNER_PROM`` in
               either signal within +-``SOLO_WIN_S``.

Large transients with a partner of ``PARTNER_PROM``-``LARGE_PROM`` z fall in no category
(counted as ``gap``).

Between trials (ITI): the event lies at least ``post_s`` after the previous trial's end (its
outcome, or its go cue when the mouse did not respond and there is no outcome time) and at
least ``PRE_CUE_S`` before the next go cue. Licks are not excluded. A clip runs from
``event - CLIP_PRE_S`` (not earlier than the previous trial's end) to ``event + CLIP_POST_S``
(not later than the next go cue - ``PRE_CUE_S``), so clips vary in length.

Run (from ``code/dane/``)::

    python -m analysis.iti_transient_events --data-dir /root/capsule/data/DANE_bilateral \
        --out-dir /root/capsule/scratch/dane/iti_reel --cache-dir /root/capsule/scratch/dane/cache
"""

import argparse
import os

import numpy as np
import pandas as pd

from analysis import transients as tr
from shared import signal as su
from shared.selection import session_table_from_asset

FS = tr.FS
LARGE_PROM = tr.LARGE_PROM      # 2 z
PARTNER_PROM = tr.PARTNER_PROM  # 1 z
MIN_SEP_S = tr.MIN_SEP_S
BOTH_WIN_S = 0.5                # both peaks within this
SOLO_WIN_S = 1.0                # "only": no partner-level peak within this
PRE_CUE_S = 0.5                 # clip and event end this long before the next go cue
POST_S_SWEEP = (1.0, 2.0, 3.0)  # buffers after the previous trial's end
CLIP_PRE_S, CLIP_POST_S = 3.0, 3.0
CONTROL_STEP_S = 1.0
CATEGORIES = ("both", "da_only", "ne_only", "control")


def trial_bounds(trials):
    """Previous-trial end and next go cue for each ITI: arrays ``(end, next_cue)``.

    ITI ``k`` runs from the end of trial ``k`` (outcome, else go cue) to the go cue of ``k+1``.
    """
    cue = trials["goCue_start_time_in_session"].to_numpy(float)
    out = trials["reward_outcome_time_in_session"].to_numpy(float)
    end = np.where(np.isfinite(out), np.fmax(out, cue), cue)
    return end[:-1], cue[1:]


def iti_position(times, end, next_cue):
    """For each time: ITI index (-1 if inside a trial or outside the task), seconds since that
    ITI began and seconds until its next go cue."""
    times = np.asarray(times, float)
    k = np.searchsorted(end, times, side="right") - 1
    ok = (k >= 0)
    k_safe = np.clip(k, 0, len(end) - 1)
    ok &= times < next_cue[k_safe]
    since = np.where(ok, times - end[k_safe], np.nan)
    until = np.where(ok, next_cue[k_safe] - times, np.nan)
    return np.where(ok, k, -1), since, until


def session_events(rec, roles):
    """Candidate events of one session (all categories, before the ITI rule)."""
    z = tr._z(rec, roles)
    det = {s: tr.detect_transients(z[s], FS, PARTNER_PROM, MIN_SEP_S) for s in ("da", "ne")}
    for s in det:
        det[s]["t"] = rec["t0"] + det[s]["i"] / FS
    rows = []
    t_da, t_ne = det["da"]["t"].to_numpy(), det["ne"]["t"].to_numpy()
    big_da = det["da"][det["da"]["prominence"] >= LARGE_PROM]
    big_ne = det["ne"][det["ne"]["prominence"] >= LARGE_PROM]
    # both: each large DA peak with its nearest large NE peak within BOTH_WIN_S (one row per DA peak)
    if len(big_da) and len(big_ne):
        idx, lag = su.nearest_partner(big_da["t"].to_numpy(), big_ne["t"].to_numpy())
        for (_, r), j, l in zip(big_da.iterrows(), idx, lag):
            if abs(l) <= BOTH_WIN_S:
                rows.append(dict(cat="both", t=r["t"] + l / 2, t_da=r["t"], t_ne=r["t"] + l,
                                 prom_da=r["prominence"], prom_ne=big_ne["prominence"].iloc[j]))
    # only / gap
    for s, o, big, t_o in (("da", "ne", big_da, t_ne), ("ne", "da", big_ne, t_da)):
        _, lag = su.nearest_partner(big["t"].to_numpy(), t_o)
        for (_, r), l in zip(big.iterrows(), lag):
            if abs(l) > SOLO_WIN_S:
                rows.append({"cat": f"{s}_only", "t": r["t"], f"t_{s}": r["t"],
                             f"prom_{s}": r["prominence"]})
            else:  # partner within SOLO_WIN_S; dropped below if it is a 'both' event
                rows.append({"cat": f"gap_{s}", "t": r["t"], f"t_{s}": r["t"],
                             f"prom_{s}": r["prominence"]})
    # control grid
    t_grid = np.arange(rec["t0"] + 1, rec["t0"] + rec["n"] / FS - 1, CONTROL_STEP_S)
    near = su.near_any(t_grid, t_da, -SOLO_WIN_S, SOLO_WIN_S) | su.near_any(t_grid, t_ne, -SOLO_WIN_S, SOLO_WIN_S)
    rows += [dict(cat="control", t=t) for t in t_grid[~near]]
    ev = pd.DataFrame(rows)
    # gap rows: large peaks in neither 'only' nor 'both' (partner within SOLO_WIN_S but not a
    # large partner within BOTH_WIN_S); a large DA peak already in 'both' is dropped from gap
    both_da = set(ev.loc[ev.cat == "both", "t_da"]) if "t_da" in ev else set()
    both_ne = set(ev.loc[ev.cat == "both", "t_ne"]) if "t_ne" in ev else set()
    drop = ((ev.cat == "gap_da") & ev.get("t_da", pd.Series(np.nan, index=ev.index)).isin(both_da)) | \
           ((ev.cat == "gap_ne") & ev.get("t_ne", pd.Series(np.nan, index=ev.index)).isin(both_ne))
    ev = ev[~drop].reset_index(drop=True)
    ev["subject"], ev["session"] = rec["subject_id"], rec["ses_idx"]
    ev["has_me"] = rec["me_status"] == "ok"
    end, next_cue = trial_bounds(rec["trials"])
    ev["iti"], ev["since_end"], ev["until_cue"] = iti_position(ev["t"].to_numpy(), end, next_cue)
    ev["iti_len"] = np.where(ev["iti"] >= 0, ev["since_end"] + ev["until_cue"], np.nan)
    return ev


def apply_iti_rule(ev, post_s):
    """Events in the ITI at least ``post_s`` after the trial end and ``PRE_CUE_S`` before the
    next cue, with their clip bounds."""
    keep = (ev["iti"] >= 0) & (ev["since_end"] >= post_s) & (ev["until_cue"] >= PRE_CUE_S)
    out = ev[keep].copy()
    out["clip_start"] = out["t"] - np.minimum(CLIP_PRE_S, out["since_end"])
    out["clip_end"] = out["t"] + np.minimum(CLIP_POST_S, out["until_cue"] - PRE_CUE_S)
    return out


def main(data_dir, out_dir, cache_dir=None, subjects=None):
    os.makedirs(out_dir, exist_ok=True)
    log = []
    table = session_table_from_asset(data_dir)
    kept, _ = tr.select_pairs(table, subjects, log=log)
    cache = os.path.join(cache_dir, "iti_reel_stored.pkl") if cache_dir else None
    recs, roles = tr.load(kept, data_dir, tr.ME_ROOT, tr.Z_WINDOW, cache, log, verbose=False)
    tr.print_log(log)
    ev = pd.concat([session_events(r, roles) for r in recs], ignore_index=True)
    ev.to_parquet(os.path.join(out_dir, "candidate_events.parquet"))
    itis = pd.concat([pd.DataFrame(dict(subject=r["subject_id"], session=r["ses_idx"],
                                        has_me=r["me_status"] == "ok",
                                        iti_len=np.subtract(*trial_bounds(r["trials"])[::-1])))
                      for r in recs], ignore_index=True)
    itis.to_parquet(os.path.join(out_dir, "iti_lengths.parquet"))
    return ev, itis, recs


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--cache-dir", default=None)
    a = ap.parse_args()
    main(a.data_dir, a.out_dir, a.cache_dir)
