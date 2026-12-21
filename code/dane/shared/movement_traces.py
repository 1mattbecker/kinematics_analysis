"""Sessions on their FIP grid with every movement trace: three camera ME traces and lick rate.

Moved here in the 2026-12 reorganization from ``docs/dane_ports/m14_effectors_raw.py`` (M-14:
``selection``, ``_extract``), so that ``analysis.signal_relations`` and its supplement read
sessions one way. Later stages use the same traces (ME on the bottom camera, lick rate).

Traces (all on the 20 Hz FIP grid, ME binned with :func:`shared.signal.bin_to_grid`):

``bottom``  bottom camera whole frame (``BottomCamera``), the default ME trace
``side``    side camera whole frame (``SideCameraRight``)
``wpad``    side camera whisker-pad ROI (``SideCameraRight``, ``roi="whiskerpad_box"``)
``lick``    lick rate (lickometer, both spouts; :func:`shared.coupling.lick_rate`)

Two ways to handle the part of the grid ME does not cover (``gaps``):

``"crop"`` (M-14, the default)
    Cut the session to the span where every requested ME trace is finite, fill internal empty
    bins by linear interpolation, then put ME on its scale. Nothing is invented at the edges. The span
    starts no earlier than the stored photometry (the grid's lead, 2026-12-21, is left out).
``"fill"`` (M-4, M-5, M-17: :func:`shared.motion_energy.me_on_grid`)
    Scale on the whole grid and set empty bins to the session mean on that scale.
"""

import hashlib
import os
import pickle
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from shared import coupling as cp
from shared import fip_sessions as fsn
from shared import movement_kernel as mk
from shared import motion_energy as me_mod
from shared import signal as su

__all__ = ["CAMERAS", "usable_sessions", "load_records", "traces_on_span", "me_filled"]

#: trace name -> (camera, roi)
CAMERAS = {"bottom": ("BottomCamera", None), "side": ("SideCameraRight", None),
           "wpad": ("SideCameraRight", "whiskerpad_box")}


def usable_sessions(me_root):
    """``{trace: set of ses_idx}`` whose camera (and ROI) pass the ME screen (M-14's rule)."""
    idx = me_mod.load_me_index(me_root)
    side = set(me_mod.me_sessions(me_root, "SideCameraRight"))
    wpad = set(idx[(idx["camera"] == "SideCameraRight") & (idx["status"] == "ok")
                   & idx["rois"].fillna("").str.contains("whiskerpad_box")]["ses_idx"])
    return {"bottom": set(me_mod.me_sessions(me_root, "BottomCamera")), "side": side, "wpad": wpad}


def _raw_me(rec, me_root, names):
    """Binned raw ME (NaN in empty bins) on the record's grid, per trace name."""
    out = {}
    for name in names:
        cam, roi = CAMERAS[name]
        t_me, y, _ = me_mod.motion_energy_to_session(rec["ses_idx"], rec["trials"], me_root,
                                                     camera=cam, roi=roi)
        # binned as the reader bins ME (the stored span exactly as on a grid starting there; 2026-12-21 lead)
        out[name] = me_mod.me_on_grid(t_me, y, rec["t0"], rec["fs"], rec["n"], n_lead=fsn.n_lead(rec))[1]
    return out


def _load_chunk(args):
    rows, roots, fs, window, me_root, me_names, cache_dir = args
    out = []
    for ses, sel in rows.groupby("ses_idx", sort=True):
        names = me_names.get(ses, ())
        key = (ses, tuple(sorted(sel["channel"])), tuple(roots), fs,
               window if isinstance(window, str) else tuple(window), me_root, tuple(names),
               fsn.cache_fingerprint())                     # review F-3: module constants in the key
        path = None
        if cache_dir:
            h = hashlib.md5(repr(key).encode()).hexdigest()[:16]
            path = os.path.join(cache_dir, f"{ses}_{h}.pkl")
            if os.path.exists(path):
                with open(path, "rb") as fh:
                    out.append(pickle.load(fh))
                continue
        rec = fsn.load_sessions(sel, roots, fs=fs, window=window, me_root=None, onset_fs=None,
                                verbose=False)[0]
        rec["me_raw_grid"] = _raw_me(rec, me_root, names) if names else {}
        if path:
            with open(path, "wb") as fh:
                pickle.dump(rec, fh)
        out.append(rec)
    return out


def load_records(rows, roots, me_root, me_names=None, fs=20.0, window="stored", n_jobs=4,
                 cache_dir=None):
    """Read sessions (:func:`shared.fip_sessions.load_sessions`, no ME) and add
    ``rec["me_raw_grid"]``: the binned raw ME of each trace in ``me_names[ses_idx]``.

    ``rows`` holds ``ses_idx, subject_id, channel``: the channels read set the stored-rows grid.
    Sessions run in ``n_jobs`` processes. Returns ``{ses_idx: record}``.
    """
    roots = [roots] if isinstance(roots, str) else list(roots)
    me_names = me_names or {}
    if cache_dir:
        os.makedirs(cache_dir, exist_ok=True)
    sessions = sorted(rows["ses_idx"].unique())
    chunks = [rows[rows["ses_idx"].isin(sessions[i::max(n_jobs, 1)])] for i in range(max(n_jobs, 1))]
    args = [(c, roots, fs, window, me_root, me_names, cache_dir) for c in chunks if len(c)]
    if n_jobs and n_jobs > 1 and len(args) > 1:
        with ProcessPoolExecutor(n_jobs) as ex:
            parts = list(ex.map(_load_chunk, args))
    else:
        parts = [_load_chunk(a) for a in args]
    return {r["ses_idx"]: r for part in parts for r in part}


def me_filled(rec, name, me_norm="floor_sd"):
    """ME on the whole grid on the scale ``me_norm`` (``me_on_grid``'s rule). Bins without video stay NaN
    (review M-1; until 2026-12-19 they held the session mean, hence the name). The scale is taken over the stored
    span (2026-12-21: not the grid's lead before the stored photometry) and applied to the whole grid."""
    raw = rec["me_raw_grid"][name]
    return me_mod.normalise_me(raw, me_norm, ref=raw[fsn.stored_slice(rec)])


def traces_on_span(rec, names, me_norm="floor_sd", lick_sigma_s=0.0, bout_kw=None,
                   float32=False, lick_refractory_s=None):
    """M-14's session dict: the grid cut to the span where every ME trace in ``names`` is
    finite, ME scaled after the cut. Internal empty bins stay NaN (review IMP-5, Matt 2026-12-18; until
    2026-12-19 they were interpolated) and are counted in ``n_internal_nan``.

    Returns ``ses_idx, subject_id, n_grid, n_used, n_internal_nan, t, z, <trace>..., lick,
    inside, outside, n_bouts, n_licks`` (``lick`` always; ``names`` may include it).
    ``float32`` stores z, ME and lick rate as float32, as M-14's cache did.

    ``lick`` is :func:`shared.movement_kernel.lick_rate` (review L-1: 40 ms refractory, choice lick kept, per 50 ms
    bin; ``lick_refractory_s`` 0 keeps every lick). ``lick_sigma_s`` must be 0: the Gaussian smoothing it set was
    acausal and is gone (until 2026-12-19: SD 0.1 s on all licks).
    """
    if lick_sigma_s:
        raise ValueError("lick_sigma_s: acausal lick smoothing was removed (review L-1); use 0")
    bout_kw = bout_kw or {}
    n, t0, fs = rec["n"], rec["t0"], rec["fs"]
    t = t0 + np.arange(n) / fs
    me_names = [m for m in names if m != "lick"]
    raw = {m: rec["me_raw_grid"][m] for m in me_names}
    finite = np.all([np.isfinite(v) for v in raw.values()], axis=0) if raw else np.ones(n, bool)
    finite &= fsn.stored_mask(rec)          # the span never includes the grid's lead (2026-12-21, option (iii))
    i0, i1 = np.argmax(finite), n - np.argmax(finite[::-1])
    sl = slice(i0, i1)
    tt = t[sl]
    dt = np.float32 if float32 else float
    out = dict(ses_idx=rec["ses_idx"], subject_id=rec["subject_id"], n_grid=n, n_used=i1 - i0,
               n_internal_nan=int((~finite[sl]).sum()), t=tt.astype(np.float64),
               z={ch: np.asarray(rec["z"][ch], float)[sl].astype(dt) for ch in rec["channels"]},
               trials=rec["trials"], licks=rec["licks"])
    for m, r in raw.items():
        out[m] = me_mod.normalise_me(r[sl], me_norm).astype(dt)
    out["lick"] = mk.lick_rate(rec, lick_refractory_s, fs=fs)[0][sl].astype(dt)
    out["inside"], out["outside"], out["n_bouts"] = cp.bout_masks(rec["licks"], tt, **bout_kw)
    out["n_licks"] = int(((rec["licks"] >= tt[0]) & (rec["licks"] <= tt[-1])).sum())
    return out


def effector_selection(table, usable, cams=("wpad", "side", "bottom"), regions=None,
                       min_sessions=None, log=None):
    """M-14's selection: the site rule (``shared.sites.select_sites_with_me``) counting only
    sessions where every camera trace in ``cams`` is usable. Appends ``(step, N, animals)`` to
    ``log``. Returns ``(sites, load_rows, chans)``."""
    from shared.sites import select_sites_with_me
    log = [] if log is None else log
    S = set(table["ses_idx"])
    subj = table.drop_duplicates("ses_idx").set_index("ses_idx")["subject_id"]
    me_ok = set.intersection(*[usable[c] for c in cams])
    for name, x in [("with usable bottom camera", usable["bottom"]),
                    ("with usable side camera", usable["side"]),
                    ("with side whisker-pad ROI", usable["wpad"]),
                    ("bottom and side usable", usable["bottom"] & usable["side"]),
                    (f"{', '.join(cams)} all usable", me_ok)]:
        x = x & S
        log.append((name, len(x), subj.loc[sorted(x)].nunique()))
    return select_sites_with_me(table, me_ok, regions=regions, min_sessions=min_sessions, log=log)


def session_rows(table, sessions, channels=None):
    """Rows of the session table to read: every recorded channel of ``sessions`` (``channels``
    None), or only ``{ses_idx: [channels]}``."""
    t = table[table["ses_idx"].isin(set(sessions))]
    if channels is not None:
        t = t[[c in channels.get(s, ()) for s, c in zip(t["ses_idx"], t["channel"])]]
    return t[["ses_idx", "subject_id", "channel"]].drop_duplicates()
