"""M-12 leftovers: per-session inputs shared by the three follow-ups (``m12_leftovers.md``).

Per session, written to ``scratch/dane/m12/leftovers/cache/<session>.npz``:

- ``trial, go_cue, ev_t, ev_c``: every trial's outcome event as in ``m12_impulse.session_events`` (``R`` rewarded =
  earned or extra reward, at the outcome time; ``U`` responded and not rewarded, at the outcome time; ``N`` no
  response, at the go cue), coded 0/1/2.
- ``licks``: lick times (both spouts, session clock) after S-4 version 2's 40 ms refractory filter, the choice
  licks protected (``shared.trial_table.refractory_mask`` / ``choice_licks``), so the licks are the ones S-4 v2 counts.
- ``me, t0, fs``: bottom-camera ME on the session's FIP grid, ``floor_sd`` scale, exactly as S-4 builds it
  (``shared.fip_sessions.load_sessions``); absent when the camera fails the ME screen.

Run from ``code/dane``:  python ../../docs/dane_ports/m12_leftovers_cache.py [N_JOBS]
"""
from __future__ import annotations

import os
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "code", "dane"))
from shared import fip_sessions as fsn  # noqa: E402
from shared import motion_energy as me_mod  # noqa: E402
from shared.selection import session_table_from_asset  # noqa: E402
from shared.trial_table import (TRIAL_COLS, REFRACTORY_V2_S, choice_licks,  # noqa: E402
                                refractory_mask, trial_flags)

DATA = "/root/capsule/data/DANE_bilateral"
ME_ROOT = "/root/capsule/data/fip_motion_energy_aligned"
OUT = "/root/capsule/scratch/dane/m12/leftovers/cache"


def one(args):
    sel, me_ok = args
    ses = sel["ses_idx"].iloc[0]
    path = f"{OUT}/{ses}.npz"
    if os.path.exists(path):
        return ses, "cached"
    rec = fsn.load_sessions(sel, [DATA], fs=20.0, window="stored",
                            me_root=ME_ROOT if ses in me_ok else None, camera="BottomCamera",
                            me_norm="floor_sd", onset_fs=None, trial_cols=TRIAL_COLS, verbose=False)[0]
    tr = rec["trials"].sort_values("trial").reset_index(drop=True)
    t = trial_flags(tr)
    cue = t.go_cue.to_numpy(float)
    resp = t.responded.to_numpy(bool)
    rew = (tr.earned_reward.astype(float).fillna(0) + tr.extra_reward.astype(float).fillna(0)).to_numpy() > 0
    out_t = tr.reward_outcome_time_in_session.to_numpy(float)
    ev_t = np.where(resp, out_t, cue)
    ev_c = np.where(rew, 0, np.where(resp, 1, 2))
    le = rec["lick_events"].sort_values("timestamps", kind="stable")
    lt = le["timestamps"].to_numpy(float)
    keep = refractory_mask(lt, REFRACTORY_V2_S, choice_licks(lt, t.choice_time.to_numpy()))
    extra = {}
    if rec["me_status"] == "ok":
        extra = dict(me=rec["me"].astype(np.float32), t0=rec["t0"], fs=rec["fs"])
    np.savez(path, trial=t.trial.to_numpy(), go_cue=cue, ev_t=ev_t, ev_c=ev_c, licks=lt[keep],
             n_licks_raw=len(lt), **extra)
    return ses, rec["me_status"]


def main(n_jobs=8):
    os.makedirs(OUT, exist_ok=True)
    table = session_table_from_asset(DATA)
    me_ok = set(me_mod.me_sessions(ME_ROOT, "BottomCamera"))
    jobs = [(g[["ses_idx", "subject_id", "channel"]], me_ok) for _, g in table.groupby("ses_idx")]
    with ProcessPoolExecutor(n_jobs) as ex:
        res = list(ex.map(one, jobs))
    s = pd.Series(dict(res))
    print(len(s), "sessions;", s.value_counts().to_dict())


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 8)
