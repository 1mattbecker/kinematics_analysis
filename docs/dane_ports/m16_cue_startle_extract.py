"""M-16 cue_startle, step 0: per-session cue-aligned FIP and ME snippets (cached).

Is the cue-aligned NE (and DA) response tied to the cue-evoked ME step (``s4_rtme_why``)? This
reads the sessions of the site rule with ME (``shared.sites.select_sites_with_me``, as
``analysis.task_regression.select_sites``) exactly as ``shared.trial_table`` reads them
(``fsn.load_sessions``, ``stored`` grid, 20 Hz, ``floor_sd`` ME) and writes, per session, an ``.npz``:

- ``trial, go_cue, choice_time``                 trial times (session clock), as ``trial_table.trial_flags``
- ``fip_<ch>_grid``  (trials x 41)   the 20 Hz z-scored grid trace (``rec['z']``), -1 .. +1 s from the cue
- ``fip_<ch>_t`` / ``fip_<ch>_v`` (trials x 44)  the *native* df_fip samples in -1.1 .. +1.1 s: their exact
  time from the cue and their value z-scored with the grid's mean and SD (NaN padded). df_fip is
  20 Hz, but cue times fall at random phases of the FIP frame clock, so pooling trials by exact
  time gives a finer average than the grid.
- ``me_<trace>`` (trials x 2 fs)   ME at the camera rate on the ``floor_sd`` scale (session floor and
  SD over the task +- 30 s, as ``s4_rtme_why_extract``), -1 .. +1 s; ``me_<trace>_fs``.
  Traces: ``bottom`` (BottomCamera whole frame), ``side`` (SideCameraRight whole frame),
  ``whiskerpad`` (SideCameraRight ``whiskerpad_box``), each only where its camera passes the screen.

Run from ``code/dane``: ``python ../../docs/dane_ports/m16_cue_startle_extract.py [N_JOBS]``.
No shared code is changed.
"""
from __future__ import annotations

import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

sys.path.insert(0, os.getcwd())
from shared import config as cfg  # noqa: E402
from shared import fip_sessions as fsn  # noqa: E402
from shared import motion_energy as me_mod  # noqa: E402
from shared import signal as su  # noqa: E402
from shared import trial_table as tt  # noqa: E402
from shared.selection import session_table_from_asset  # noqa: E402
from shared.sites import select_sites_with_me  # noqa: E402

OUT = "/root/capsule/scratch/dane/m16/cache"
LAG20 = np.arange(-20, 21)             # grid samples, -1 .. +1 s
NATIVE_W = (-1.1, 1.1)
NATIVE_N = 44
ME_TRACES = {"bottom": ("BottomCamera", None), "side": ("SideCameraRight", None),
             "whiskerpad": ("SideCameraRight", "whiskerpad_box")}


def _session(args):
    rows, chans, side_ok = args
    ses = rows["ses_idx"].iloc[0]
    out = f"{OUT}/{ses}.npz"
    if os.path.exists(out):
        return ses, "cached"
    rec = fsn.load_sessions(rows, [tt.DATA_DIR], fs=tt.FS, window="stored", me_root=tt.ME_ROOT,
                            camera="BottomCamera", me_norm=tt.ME_NORM, onset_fs=None,
                            trial_cols=tt.TRIAL_COLS, verbose=False)[0]
    if rec["me_status"] != "ok":
        return ses, rec["me_status"]
    t = tt.trial_flags(rec["trials"])
    cue = t["go_cue"].to_numpy()
    res = dict(trial=t["trial"].to_numpy(), go_cue=cue, choice_time=t["choice_time"].to_numpy())

    fip = pd.read_parquet(os.path.join(rec["path"], "df_fip.parquet"), columns=["timestamps", "data", "event"])
    used = [c for c in rec["channels"] if cfg.fip_key(c) in {cfg.fip_key(x) for x in chans}]
    for ch in used:
        key = ch.rstrip("_")
        z = rec["z"][ch]
        i = np.rint((cue - rec["t0"]) * rec["fs"]).astype(int)[:, None] + LAG20
        ok = (i >= 0) & (i < rec["n"])
        res[f"fip_{key}_grid"] = np.where(ok, z[np.clip(i, 0, rec["n"] - 1)], np.nan).astype(np.float32)
        g = fip[fip["event"] == ch].sort_values("timestamps")
        g = g[np.isfinite(g["data"])]
        ts, v = g["timestamps"].to_numpy(), g["data"].to_numpy()
        mu, sd = np.nanmean(rec["dff"][ch]), np.nanstd(rec["dff"][ch].astype(float), ddof=1)
        vz = (v - mu) / sd
        T = np.full((len(cue), NATIVE_N), np.nan, np.float32)
        V = np.full((len(cue), NATIVE_N), np.nan, np.float32)
        a = np.searchsorted(ts, cue + NATIVE_W[0])
        b = np.searchsorted(ts, cue + NATIVE_W[1])
        for j in range(len(cue)):
            k = min(b[j] - a[j], NATIVE_N)
            T[j, :k] = ts[a[j]:a[j] + k] - cue[j]
            V[j, :k] = vz[a[j]:a[j] + k]
        res[f"fip_{key}_t"], res[f"fip_{key}_v"] = T, V
    res["channels"] = np.array([c.rstrip("_") for c in used])

    have = []
    for name, (cam, roi) in ME_TRACES.items():
        if cam == "SideCameraRight" and not side_ok:
            continue
        try:
            t_me, y, _ = me_mod.motion_energy_to_session(ses, rec["trials"], tt.ME_ROOT, camera=cam, roi=roi)
        except (FileNotFoundError, me_mod.MotionEnergyRefused) as e:  # no ROI / screened
            print(ses, name, e)
            continue
        fs = 1.0 / np.median(np.diff(t_me))
        yfs = su.floor_scale(y, me_mod.ME_FLOOR_PCT)
        lag = np.arange(-int(round(fs)), int(round(fs)))
        i = np.rint((cue - t_me[0]) * fs).astype(int)[:, None] + lag
        ok = (i >= 0) & (i < len(t_me))
        res[f"me_{name}"] = np.where(ok, yfs[np.clip(i, 0, len(t_me) - 1)], np.nan).astype(np.float16)
        res[f"me_{name}_fs"] = fs
        have.append(name)
    res["me_traces"] = np.array(have)
    np.savez_compressed(out, **res)
    return ses, "ok"


if __name__ == "__main__":
    n_jobs = int(sys.argv[1]) if len(sys.argv) > 1 else 4
    os.makedirs(OUT, exist_ok=True)
    table = session_table_from_asset(tt.DATA_DIR)
    me_ok = me_mod.me_sessions(tt.ME_ROOT, "BottomCamera")
    side_ok = set(me_mod.me_sessions(tt.ME_ROOT, "SideCameraRight"))
    log = []
    sites, load_rows, chans = select_sites_with_me(table, me_ok, need_me=True, detail_log=True, log=log)
    for step, n, a in log:
        print(f"{step:70s} {n:>6} {a}")
    sites.to_csv(f"{OUT}/../sites.csv", index=False)
    with open(f"{OUT}/../site_log.json", "w") as fh:
        json.dump([[s, int(n), (None if pd.isna(a) else int(a))] for s, n, a in log], fh, indent=1)
    jobs = [(g, chans[s], s in side_ok) for s, g in load_rows.groupby("ses_idx")]
    print(len(jobs), "sessions to read")
    with ProcessPoolExecutor(n_jobs) as ex:
        res = list(ex.map(_session, jobs))
    print(pd.Series([r[1] for r in res]).value_counts())
