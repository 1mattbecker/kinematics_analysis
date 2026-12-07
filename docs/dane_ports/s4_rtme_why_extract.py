"""S-4 rt_me investigation, step 0: per-session cue-aligned ME snippets and onsets (cached).

Why does ``rt_me`` (first bottom-camera ME onset in [go cue, choice]) exist on only 7% of kept trials?
This reads every session with usable bottom-camera ME exactly as ``shared.trial_table`` does
(``fsn.load_sessions`` -> ``me_mod.motion_energy_to_session`` -> the 100 Hz z-scored onset trace) and
writes, per session, an ``.npz`` with

- ``z100``   (trials x 300) the 100 Hz session-z-scored onset trace, -2 .. +1 s from each go cue
- ``me500``  (trials x 1000) 500 Hz ME on the ``floor_sd`` scale (session floor, session SD), -1 .. +1 s
- ``onsets`` the onsets of the shared rule (``me_mod.me_onsets``, must equal the table's)
- ``cross``  every upward 2.5 SD crossing that stays above for 30 ms (the rule without the refractory)
- ``cross_raw`` every upward 2.5 SD crossing (no run length, no refractory)
- trial times (go cue, choice, previous choice, licks)

Run from ``code/dane``: ``python ../../docs/dane_ports/s4_rtme_why_extract.py [N_JOBS]``.
No shared code is changed.
"""
from __future__ import annotations

import os
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

sys.path.insert(0, os.getcwd())
from shared import fip_sessions as fsn  # noqa: E402
from shared import motion_energy as me_mod  # noqa: E402
from shared import signal as su  # noqa: E402
from shared import trial_table as tt  # noqa: E402
from shared.selection import session_table_from_asset  # noqa: E402

OUT = "/root/capsule/scratch/dane/s4/rtme_why/cache"
ONSET_FS = 100.0
LAG100 = np.arange(-200, 100)          # samples at 100 Hz: -2 .. +0.99 s
LAG500 = np.arange(-500, 500)          # samples at 500 Hz: -1 .. +0.998 s


def _session(args):
    sel = args
    ses = sel["ses_idx"].iloc[0]
    out = f"{OUT}/{ses}.npz"
    if os.path.exists(out):
        return ses, "cached"
    rec = fsn.load_sessions(sel, [tt.DATA_DIR], fs=tt.FS, window="stored", me_root=tt.ME_ROOT,
                            camera="BottomCamera", me_norm=tt.ME_NORM, onset_fs=ONSET_FS,
                            trial_cols=tt.TRIAL_COLS, verbose=False)[0]
    if rec["me_status"] != "ok":
        return ses, rec["me_status"]
    t = tt.trial_flags(rec["trials"])
    t_me, y, _ = me_mod.motion_energy_to_session(ses, rec["trials"], tt.ME_ROOT, camera="BottomCamera")
    # the onset trace exactly as me_mod.me_onsets builds it
    n_on = int(rec["n"] * ONSET_FS / rec["fs"])
    t100 = rec["t0"] + np.arange(n_on) / ONSET_FS
    raw100 = su.bin_to_grid(t_me, y, rec["t0"], ONSET_FS, n_on)
    z = su.zscore(raw100)
    onsets = su.threshold_onsets(t100, z, already_z=True, **me_mod.ME_ONSET_KW)
    assert np.allclose(onsets, rec["me_onsets"]), ses
    cross = su.threshold_onsets(t100, z, already_z=True, z_thresh=2.5, refractory=0.0, min_run_s=0.03)
    above = z > 2.5
    cross_raw = t100[np.where((~above[:-1]) & above[1:])[0] + 1]

    # cue-aligned snippets
    cue = t["go_cue"].to_numpy()
    i100 = np.rint((cue - rec["t0"]) * ONSET_FS).astype(int)[:, None] + LAG100
    ok = (i100 >= 0) & (i100 < n_on)
    z100 = np.where(ok, z[np.clip(i100, 0, n_on - 1)], np.nan).astype(np.float32)
    me_fs = 1.0 / np.median(np.diff(t_me))
    yfs = su.floor_scale(y, me_mod.ME_FLOOR_PCT)
    i500 = np.rint((cue - t_me[0]) * me_fs).astype(int)[:, None] + LAG500
    ok = (i500 >= 0) & (i500 < len(t_me))
    me500 = np.where(ok, yfs[np.clip(i500, 0, len(t_me) - 1)], np.nan).astype(np.float16)

    np.savez_compressed(
        out, trial=t["trial"].to_numpy(), go_cue=cue, choice_time=t["choice_time"].to_numpy(),
        kept=t["kept"].to_numpy(), rt=t["rt"].to_numpy(), z100=z100, me500=me500,
        onsets=onsets, cross=cross, cross_raw=cross_raw, licks=rec["licks"],
        me_fs=me_fs, t0=rec["t0"], z_mean=np.nanmean(raw100), z_sd=np.nanstd(raw100, ddof=1),
        t_first_cue=cue.min(), t_last_cue=cue.max(), t100_start=t100[0], t100_end=t100[-1],
        t_me_start=t_me[0], t_me_end=t_me[-1],
        frac_task_above=np.nanmean(z > 2.5),
    )
    return ses, "ok"


if __name__ == "__main__":
    n_jobs = int(sys.argv[1]) if len(sys.argv) > 1 else 6
    os.makedirs(OUT, exist_ok=True)
    table = session_table_from_asset(tt.DATA_DIR)
    ok = set(me_mod.me_sessions(tt.ME_ROOT, "BottomCamera"))
    jobs = [g[["ses_idx", "subject_id", "channel"]] for s, g in table.groupby("ses_idx") if s in ok]
    print(len(jobs), "sessions with usable bottom-camera ME")
    with ProcessPoolExecutor(n_jobs) as ex:
        res = list(ex.map(_session, jobs))
    print(pd.Series([r[1] for r in res]).value_counts())
