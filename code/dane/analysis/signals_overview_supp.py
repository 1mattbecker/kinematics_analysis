"""
Stage 1, supporting sections: the cue-aligned zoom (M-16), what the 3 Hz zero-phase filter does to timing, and the
check of our trace code against Rachel's functions (the ``fip_15`` port, traces only).

The primary sections are in ``analysis/signals_overview.py``; this file is the same entry point's supplement and
follows the same rules (imports ``shared/*`` and external libraries only).

Sections (``SECTIONS``; all supporting)
---------------------------------------
``cue_zoom``       Moved from ``docs/dane_ports/m16_cue_startle_extract.py`` and ``m16_cue_startle_raw.py``. Per
                   trial: bottom-camera ME at 500 Hz around the go cue (``me_pre`` mean -0.5..0 s; ``me_post`` mean
                   10..40 ms; ``step`` = post - pre; ``ratio`` = post / pre; ``me_lat`` the first time the 10 ms
                   smoothed ME stays 5 noise units above its pre-cue median for 10 ms). FIP from the native df_fip
                   samples (20 Hz, z-scored as the grid), minus the mean of -1..0 s; cue-aligned FIP averages
                   interpolate each trial's native samples onto a 10 ms grid (the cue falls at a random phase of the
                   FIP frame clock). Traces by responded / no response, ME-step terciles, RT terciles, "no step"
                   (ratio <= 1.1), still before the cue; half-max and peak times of the animal-mean traces;
                   within-session Spearman of the ME step (and pre- / post-cue ME) with the FIP response; FIP
                   response by ME-step group. Site rule counting only sessions with usable bottom-camera ME.
``filter_timing``  New: what a 2nd-order 3 Hz Butterworth applied forwards and backwards (``filtfilt``, the FIP
                   pipeline's last step) does to the 10 % point, the 50 % point and the peak of a step, of rises
                   with an indicator-like time constant and of a brief transient. States the limits once:
                   onsets cannot be read; half-rise times hold to about 10 ms; peaks come about 30 ms late; and the
                   FIP is sampled at 20 Hz.
``rachel_check``   Moved from ``analysis/task_responses.py`` (``source="notebook"``, traces only) and
                   ``docs/dane_ports/m7_fip15_check.py``: on the 3-channel curated asset, outcome-aligned
                   ``data_z_norm`` traces by our vectorised ETR (:func:`etr`) and by Rachel's
                   ``alignment.event_triggered_response``, trial by trial, and the by-outcome mouse traces.

Pooling: trial -> session mean -> site mean -> animal mean; mean +- SEM over animals; Wilcoxon over animals.
Nothing is random (strip jitter has seed 0).
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import os
import time
import warnings
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from typing import Optional, Tuple

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import signal as sps
from scipy.ndimage import uniform_filter1d
from scipy.stats import spearmanr, wilcoxon

from shared import paths as _paths
from shared import behavior as bh
from shared import config as cfg
from shared import fip_sessions as fsn
from shared import motion_energy as mem
from shared import signal as su
from shared import stats as st
from shared import style as sty
from shared import trial_table as s4
from shared.pairs import pair_filter
from shared.selection import session_table_from_asset
from shared.sites import select_sites_with_me

__all__ = ["Settings", "SuppSettings", "LEGACY", "SECTIONS", "run", "main", "plot_cue_zoom", "plot_cue_native_vs_grid",
           "plot_cue_timing", "plot_cue_step_rho", "plot_cue_step_groups", "plot_filter_timing",
           "plot_rachel_check"]

NAME = "supp"
DATA_DIR = "/root/capsule/data/DANE_bilateral"
DATA_DIR_3CH = "/root/capsule/data/DANE_3channels_curated"
ME_ROOT = "/root/capsule/data/fip_motion_energy_aligned"
TABLE_DIR = s4.TABLE_DIR
OUT_DIR = os.path.join(_paths.REORG, "signals_overview")
SECTIONS = {"cue_zoom": "supporting", "filter_timing": "supporting", "rachel_check": "supporting"}


@dataclass(frozen=True)
class Settings:
    """Every analytic choice of the supporting sections (M-16's and fip_15's own; ``LEGACY`` is the same)."""

    # --- cue_zoom (M-16) ---
    pre_me: Tuple[float, float] = (-0.5, 0.0)      #: pre-cue ME window, s
    post_me: Tuple[float, float] = (0.010, 0.040)  #: post-cue ME window (the ME step), s
    base_fip: Tuple[float, float] = (-1.0, 0.0)    #: FIP baseline, s from the cue (S-4's BASELINE_PRECUE)
    fip_windows: Tuple[Tuple[str, float, float], ...] = (
        ("0_0.1", 0.0, 0.1), ("0.1_0.3", 0.1, 0.3), ("0_0.3", 0.0, 0.3), ("0.3_0.6", 0.3, 0.6),
        ("0_0.5", 0.0, 0.5), ("0.5_1", 0.5, 1.0))
    primary_window: str = "0_0.3"                  #: the window of the main correlation figure
    nostep_ratio: float = 1.1                      #: "no ME step": me_post / me_pre <= this
    bigstep_ratio: float = 2.0                     #: "large step": ratio > this
    lat_k_noise: float = 5.0                       #: ME onset: 5 x the session's pre-cue noise above the median
    bin_s: float = 0.01                            #: grid of the cue-aligned FIP averages, s
    trace_w: Tuple[float, float] = (-1.0, 1.0)     #: span of that grid, s
    native_w: Tuple[float, float] = (-1.1, 1.1)    #: native FIP samples kept around each cue, s
    native_n: int = 44
    me_traces: Tuple[Tuple[str, str, Optional[str]], ...] = (
        ("bottom", "BottomCamera", None), ("side", "SideCameraRight", None),
        ("whiskerpad", "SideCameraRight", "whiskerpad_box"))
    # --- filter_timing ---
    filter_hz: float = 3.0                         #: the pipeline's noise filter: Butterworth, filtfilt
    filter_order: int = 2
    sim_fs: float = 1000.0                         #: simulation rate, Hz
    fip_fs: float = 20.0                           #: FIP sampling rate, Hz
    rise_taus_s: Tuple[float, ...] = (0.0, 0.02, 0.05, 0.1)   #: exponential rises (0 = a step)
    transients: Tuple[Tuple[float, float], ...] = ((0.03, 0.15), (0.05, 0.3), (0.1, 0.5))  #: rise, decay (s)
    # --- rachel_check (fip_15 port, traces) ---
    psth_t: Tuple[float, float] = (-1.0, 3.0)      #: outcome-aligned traces, s
    rachel_fs: float = 20.0
    rachel_data_col: str = "data_z_norm"
    rachel_max_sessions: Optional[int] = None      #: compare ETRs on the first k sessions (None: all)

    def to_json(self) -> str:
        return json.dumps(dataclasses.asdict(self), indent=1)


LEGACY = Settings()

#: the earlier name of ``Settings``, kept so old calls still work
SuppSettings = Settings

REGION = {"PL": "NE", "latNAcc": "DA"}
COL = {"NE": sty.region_color["PL"], "DA": sty.region_color["latNAcc"], "ME_bottom": "#333333",
       "ME_side": "#777777", "ME_whiskerpad": "#009E73"}
OUT_COLOR = {"rewarded": "#E69F00", "unrewarded": "0.45"}


def _quiet():
    ctx = warnings.catch_warnings()
    ctx.__enter__()
    warnings.simplefilter("ignore", RuntimeWarning)
    for msg in ("Sample size too small", "Exact p-value calculation", "An input array is constant"):
        warnings.filterwarnings("ignore", message=msg)
    return ctx


def _style_ax(ax):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    return ax


# ======================================================================================
# cue_zoom: per-session extraction (M-16 step 0) and per-trial measures (M-16 step 1)
# ======================================================================================
def _region(ch):
    return "PL" if ch.startswith("PL") else ("latNAcc" if ch.startswith("latNAcc") else "medNAcc")


def extract_session(rows, chans, side_ok, data_dir, me_root, s):
    """Cue-aligned snippets of one session, as M-16's cache held them: the 20 Hz grid z (``fip_<ch>_grid``,
    -1..+1 s), the native df_fip samples (``fip_<ch>_t`` / ``_v``, z-scored with the grid's mean and SD) and
    500 Hz ME on ``floor_sd`` (``me_<trace>``, -1..+1 s, stored as float16 as the cache did)."""
    ses = rows["ses_idx"].iloc[0]
    rec = fsn.load_sessions(rows, [data_dir], fs=s4.FS, window="stored", me_root=me_root, camera="BottomCamera",
                            me_norm=s4.ME_NORM, onset_fs=None, trial_cols=s4.TRIAL_COLS, verbose=False)[0]
    if rec["me_status"] != "ok":
        return None
    t = s4.trial_flags(rec["trials"])
    cue = t["go_cue"].to_numpy()
    res = dict(trial=t["trial"].to_numpy(), go_cue=cue, choice_time=t["choice_time"].to_numpy())
    fip = pd.read_parquet(os.path.join(rec["path"], "df_fip.parquet"), columns=["timestamps", "data", "event"])
    used = [c for c in rec["channels"] if cfg.fip_key(c) in {cfg.fip_key(x) for x in chans}]
    lag20 = np.arange(-20, 21)
    for ch in used:
        key = ch.rstrip("_")
        z = rec["z"][ch]
        i = np.rint((cue - rec["t0"]) * rec["fs"]).astype(int)[:, None] + lag20
        ok = (i >= 0) & (i < rec["n"])
        res[f"fip_{key}_grid"] = np.where(ok, z[np.clip(i, 0, rec["n"] - 1)], np.nan).astype(np.float32)
        g = fip[fip["event"] == ch].sort_values("timestamps")
        g = g[np.isfinite(g["data"])]
        ts, v = g["timestamps"].to_numpy(), g["data"].to_numpy()
        mu, sd = np.nanmean(rec["dff"][ch]), np.nanstd(rec["dff"][ch].astype(float), ddof=1)
        vz = (v - mu) / sd
        T = np.full((len(cue), s.native_n), np.nan, np.float32)
        V = np.full((len(cue), s.native_n), np.nan, np.float32)
        a = np.searchsorted(ts, cue + s.native_w[0])
        b = np.searchsorted(ts, cue + s.native_w[1])
        for j in range(len(cue)):
            k = min(b[j] - a[j], s.native_n)
            T[j, :k] = ts[a[j]:a[j] + k] - cue[j]
            V[j, :k] = vz[a[j]:a[j] + k]
        res[f"fip_{key}_t"], res[f"fip_{key}_v"] = T, V
    res["channels"] = np.array([c.rstrip("_") for c in used])
    have = []
    for name, cam, roi in s.me_traces:
        if cam == "SideCameraRight" and not side_ok:
            continue
        try:
            t_me, y, _ = mem.motion_energy_to_session(ses, rec["trials"], me_root, camera=cam, roi=roi)
        except (FileNotFoundError, mem.MotionEnergyRefused):
            continue
        fs = 1.0 / np.median(np.diff(t_me))
        yfs = su.floor_scale(y, mem.ME_FLOOR_PCT)
        lag = np.arange(-int(round(fs)), int(round(fs)))
        i = np.rint((cue - t_me[0]) * fs).astype(int)[:, None] + lag
        ok = (i >= 0) & (i < len(t_me))
        res[f"me_{name}"] = np.where(ok, yfs[np.clip(i, 0, len(t_me) - 1)], np.nan).astype(np.float16)
        res[f"me_{name}_fs"] = fs
        have.append(name)
    res["me_traces"] = np.array(have)
    return res


def r0_latency(me, base, noise, k=5.0, a=500, stop=600):
    """First sample in [cue, cue + 0.2 s] where the 10 ms-smoothed ME stays above ``base + k noise`` for 10 ms."""
    out = np.full(len(me), np.nan)
    above = me[:, a:stop] > (base + k * noise)[:, None]
    run = uniform_filter1d(above.astype(float), 5, axis=1, origin=-2) > 0.999
    first = np.argmax(run, axis=1)
    hit = run[np.arange(len(me)), first]
    out[hit] = first[hit] / 500
    return out


def _bins(s):
    return np.arange(s.trace_w[0], s.trace_w[1], s.bin_s) + s.bin_s / 2


def native_binned(T, V, bins):
    """Trials x bins: each trial's native samples linearly interpolated onto the 10 ms grid."""
    out = np.full((len(T), len(bins)), np.nan, np.float32)
    for j in range(len(T)):
        ok = np.isfinite(T[j]) & np.isfinite(V[j])
        if ok.sum() > 1:
            out[j] = np.interp(bins, T[j, ok], V[j, ok], left=np.nan, right=np.nan)
    return out


def win_mean(T, V, a, b):
    m = np.isfinite(T) & (T >= a) & (T < b)
    return np.where(m.any(1), np.nansum(np.where(m, V, 0), 1) / np.maximum(m.sum(1), 1), np.nan)


def session_measures(d, ses, tr, s):
    """Per-trial scalars and per-condition mean traces of one session (M-16 ``session``)."""
    subj = ses.split("_")[0]
    t = pd.DataFrame(dict(trial=d["trial"])).merge(tr, on="trial", how="left", validate="1:1")
    assert np.allclose(t.go_cue, d["go_cue"])
    t.insert(0, "ses", ses)
    t.insert(1, "subj", subj)
    me = d["me_bottom"].astype(np.float32)
    i_pre = slice(500 + int(round(s.pre_me[0] * 500)), 500 + int(round(s.pre_me[1] * 500)))
    i_post = slice(500 + int(round(s.post_me[0] * 500)), 500 + int(round(s.post_me[1] * 500)))
    pre = me[:, i_pre]
    t["me_pre"] = np.nanmean(pre, 1)
    t["me_post"] = np.nanmean(me[:, i_post], 1)
    t["step"] = t.me_post - t.me_pre
    t["ratio"] = t.me_post / t.me_pre
    # review IMP-5: a 10 ms smoothing window that holds a missing ME sample is missing (was a 0 sample)
    miss = ~np.isfinite(me)
    t["me_samples_missing"] = miss.sum(1)
    sm = uniform_filter1d(np.where(miss, 0, me), 5, axis=1)
    sm[uniform_filter1d(miss.astype(np.float32), 5, axis=1) > 1e-6] = np.nan
    base = np.nanmedian(sm[:, i_pre], 1)
    noise = np.nanmedian(1.4826 * np.nanmedian(np.abs(sm[:, i_pre] - base[:, None]), 1))
    t["me_lat"] = r0_latency(sm, base, noise, s.lat_k_noise)
    t["noresp"] = ~t.responded & ~t.auto_water_no_response     # review CHK2-2: no water either
    t["still"] = t.me_pre <= t.me_pre.median()
    k = t.kept.to_numpy()
    t["step_t"] = np.nan
    t.loc[k, "step_t"] = pd.qcut(t.loc[k, "step"].rank(method="first"), 3, labels=False).to_numpy() + 1
    t["rt_t"] = np.nan
    t.loc[k, "rt_t"] = pd.qcut(t.loc[k, "rt"].rank(method="first"), 3, labels=False).to_numpy() + 1
    t["lat_t"] = np.nan
    kl = k & t.me_lat.notna().to_numpy()
    if kl.sum() >= 30:
        t.loc[kl, "lat_t"] = pd.qcut(t.loc[kl, "me_lat"].rank(method="first"), 3, labels=False).to_numpy() + 1
    nr = t.noresp.to_numpy()
    t["step_nr"] = np.nan
    if nr.sum() >= 4:
        t.loc[nr, "step_nr"] = (t.loc[nr, "step"] > t.loc[nr, "step"].median()).astype(int).to_numpy() + 1
    r_ = t.ratio.to_numpy()
    still = t.still.to_numpy()
    nost, big = r_ <= s.nostep_ratio, r_ > s.bigstep_ratio
    conds = {
        "kept": k, "noresp": nr,
        "step1": t.step_t.eq(1).to_numpy(), "step2": t.step_t.eq(2).to_numpy(), "step3": t.step_t.eq(3).to_numpy(),
        "rt1": t.rt_t.eq(1).to_numpy(), "rt3": t.rt_t.eq(3).to_numpy(),
        "lat1": t.lat_t.eq(1).to_numpy(), "lat3": t.lat_t.eq(3).to_numpy(),
        "nostep": k & nost, "bigstep": k & big,
        "nr_small": t.step_nr.eq(1).to_numpy(), "nr_large": t.step_nr.eq(2).to_numpy(), "nr_nostep": nr & nost,
        "still_nostep": k & still & nost, "still_bigstep": k & still & big,
        "nr_still_nostep": nr & still & nost, "nr_still_step": nr & still & big,
    }
    traces = []

    def add(sig, site, arr, masks):
        for c, m in masks.items():
            if m.sum() == 0:
                continue
            traces.append(dict(ses=ses, subj=subj, signal=sig, site=site, cond=c, n=int(m.sum()),
                               trace=np.nanmean(arr[m], 0)))

    for name in d["me_traces"]:
        x = d[f"me_{name}"].astype(np.float32)
        if x.shape[1] != 1000:
            continue
        add(f"ME_{name}", f"ME_{name}", x, conds)
    bins = _bins(s)
    for ch in d["channels"]:
        reg = _region(str(ch))
        if reg not in REGION:
            continue
        sig, site = REGION[reg], f"{subj}|{ch}"
        T, V = d[f"fip_{ch}_t"], d[f"fip_{ch}_v"]
        b = win_mean(T, V, *s.base_fip)
        Vb = V - b[:, None]
        add(sig, site, native_binned(T, Vb, bins), conds)
        add(sig + "_grid", site, d[f"fip_{ch}_grid"] - b[:, None], conds)
        for w, a, e in s.fip_windows:
            t[f"{sig}|{site}|{w}"] = win_mean(T, Vb, a, e)
        t[f"{sig}|{site}|base"] = b
        t[f"{sig}|{site}|raw_0_0.5"] = win_mean(T, V, 0.0, 0.5)
    ch0 = d["channels"][0]
    T0 = d[f"fip_{ch0}_t"]
    t["fip_phase"] = np.where(T0 >= 0, T0, np.inf).min(1)
    return t, traces


def _cue_worker(args):
    rows, chans, side_ok, tr, data_dir, me_root, s = args
    d = extract_session(rows, chans, side_ok, data_dir, me_root, s)
    if d is None:
        return None
    return session_measures(d, rows["ses_idx"].iloc[0], tr, s)


def load_cue_sessions(s, data_dir=DATA_DIR, me_root=ME_ROOT, table_dir=TABLE_DIR, n_jobs=4, subjects=None,
                      counts=None):
    """Site rule with ME, then extraction and per-trial measures per session (``n_jobs`` processes)."""
    table = session_table_from_asset(data_dir)
    me_ok = mem.me_sessions(me_root, "BottomCamera")
    side_ok = set(mem.me_sessions(me_root, "SideCameraRight"))
    log = []
    sites, load_rows, chans = select_sites_with_me(table, me_ok, subjects, need_me=True, detail_log=True, log=log)
    if counts is not None:
        for step, n, a in log:
            counts.append(dict(section="cue_zoom", step=f"site rule: {step}", n=n, mice=a))
    s4.check_table(table_dir)                                   # review F-3: the table's key
    tr_all = pd.read_parquet(os.path.join(table_dir, "trials.parquet"))
    tr_by = {k: g.drop(columns=["subject", "ses_idx"]) for k, g in tr_all.groupby("ses_idx")}
    jobs = [(g, chans[k], k in side_ok, tr_by[k], data_dir, me_root, s) for k, g in load_rows.groupby("ses_idx")]
    if n_jobs > 1:
        with ProcessPoolExecutor(n_jobs) as ex:
            res = list(ex.map(_cue_worker, jobs))
    else:
        res = [_cue_worker(j) for j in jobs]
    res = [r for r in res if r is not None]
    T = [r[0] for r in res]
    TR = pd.DataFrame([x for r in res for x in r[1]])
    return T, TR, sites


# ---- pooling (M-16) ----
def animal_traces(TR, signal, cond, min_n=1):
    g = TR[(TR.signal == signal) & (TR.cond == cond) & (TR.n >= min_n)]
    if g.empty:
        return np.empty((0, 0)), []
    site = g.groupby(["subj", "site"]).trace.apply(lambda x: np.nanmean(np.vstack(x), 0))
    an = site.groupby(level=0).apply(lambda x: np.nanmean(np.vstack(x), 0))
    return np.vstack(an.to_numpy()), list(an.index)


def lags_of(signal, s):
    if signal.startswith("ME"):
        return np.arange(-500, 500) / 500
    if signal.endswith("_grid"):
        return np.arange(-20, 21) / 20
    return _bins(s)


def site_rho(T, sig, w, x="step", subset=None, min_n=20):
    """Within-session Spearman of ``x`` with the FIP response; session -> site -> animal."""
    rows = []
    for t in T:
        cols = [c for c in t.columns if c.startswith(f"{sig}|") and c.endswith(f"|{w}")]
        tt = t if subset is None else t[subset(t)]
        for c in cols:
            g = tt[[x, c]].dropna()
            if len(g) >= min_n:
                rows.append(dict(ses=t.ses.iloc[0], subj=t.subj.iloc[0], site=c.split("|")[1] + "|" + c.split("|")[2],
                                 n=len(g), rho=spearmanr(g[x], g[c])[0]))
    r = pd.DataFrame(rows)
    if r.empty:
        return r, pd.Series(dtype=float)
    return r, r.groupby(["subj", "site"]).rho.mean().groupby(level=0).mean()


def wil(x):
    x = np.asarray(x)
    x = x[np.isfinite(x)]
    if len(x) < 3:
        return np.nan
    return wilcoxon(x).pvalue


def half_max_latency(x, m, t0=0.0, t1=1.0):
    sel = (x >= t0) & (x <= t1)
    xs, ms = x[sel], m[sel]
    if not np.isfinite(ms).any():
        return np.nan, np.nan, np.nan
    ip = np.nanargmax(ms)
    pk = ms[ip]
    above = np.flatnonzero(ms[:ip + 1] >= pk / 2)
    return (xs[above[0]] if len(above) else np.nan), xs[ip], pk


TRACE_SIGNALS = ["ME_bottom", "ME_side", "ME_whiskerpad", "NE", "DA"]
TRACE_CONDS = ["kept", "noresp", "step1", "step2", "step3", "rt1", "rt3", "lat1", "lat3", "nostep", "bigstep",
               "nr_small", "nr_large", "nr_nostep", "still_nostep", "still_bigstep", "nr_still_nostep",
               "nr_still_step"]


def _subsets(s):
    return {
        "kept": (lambda t: t.kept, 20),
        "kept, RT > 0.3 s": (lambda t: t.kept & (t.rt > 0.3), 15),
        "no response": (lambda t: t.noresp, 10),
        "kept, still before cue": (lambda t: t.kept & t.still, 20),
        "kept, still, RT > 0.3 s": (lambda t: t.kept & t.still & (t.rt > 0.3), 10),
        "no response, still before cue": (lambda t: t.noresp & t.still, 8),
    }


def _step_groups(s):
    ns = s.nostep_ratio
    return [("kept step T1", lambda t: t.step_t == 1), ("kept step T2", lambda t: t.step_t == 2),
            ("kept step T3", lambda t: t.step_t == 3), (f"kept ratio <= {ns}", lambda t: t.kept & (t.ratio <= ns)),
            ("no resp small step", lambda t: t.step_nr == 1), ("no resp large step", lambda t: t.step_nr == 2),
            (f"no resp ratio <= {ns}", lambda t: t.noresp & (t.ratio <= ns)), ("no resp", lambda t: t.noresp),
            (f"kept still ratio <= {ns}", lambda t: t.kept & t.still & (t.ratio <= ns)),
            ("kept still ratio > 2", lambda t: t.kept & t.still & (t.ratio > 2)),
            (f"no resp still ratio <= {ns}", lambda t: t.noresp & t.still & (t.ratio <= ns)),
            ("no resp still ratio > 2", lambda t: t.noresp & t.still & (t.ratio > 2))]


def cue_tables(T, TR, s, counts=None):
    """Every M-16 table: trial scalars, animal-mean traces, latencies, step-vs-response and pre-cue rho,
    responses by step group and their differences, and a list of single numbers."""
    A = pd.concat([t[["ses", "subj", "trial", "kept", "responded", "noresp", "rt", "me_pre", "me_post", "step",
                      "ratio", "me_lat", "fip_phase"]] for t in T], ignore_index=True)
    nums = []

    def num(measure, value, n=np.nan):
        nums.append(dict(measure=measure, value=value, n=n))

    num("sessions", A.ses.nunique())
    num("mice", A.subj.nunique())
    num("trials", len(A))
    num("kept trials", int(A.kept.sum()))
    num("responded, not kept (dropped)", int((A.responded & ~A.kept).sum()))
    num("no-response trials", int(A.noresp.sum()))
    for sig in ("NE", "DA"):
        g = TR[(TR.signal == sig) & (TR.cond == "kept")]
        a = A[A.ses.isin(g.ses.unique())]
        num(f"{sig}: sessions", g.ses.nunique())
        num(f"{sig}: sites", g.site.nunique())
        num(f"{sig}: mice", g.subj.nunique())
        num(f"{sig}: kept trials", int(a.kept.sum()))
        num(f"{sig}: no-response trials", int(a.noresp.sum()))
    for sname in ("ME_side", "ME_whiskerpad"):
        g = TR[(TR.signal == sname) & (TR.cond == "kept")]
        num(f"{sname}: sessions", g.ses.nunique())
        num(f"{sname}: mice", g.subj.nunique())
    k = A[A.kept]
    num("RT (kept): median, s", k.rt.median())
    num("RT (kept): first quartile, s", k.rt.quantile(.25))
    num("RT (kept): third quartile, s", k.rt.quantile(.75))
    num("RT (kept): share < 0.3 s", np.mean(k.rt < 0.3))
    ph = A.fip_phase.dropna()
    ph = ph[np.isfinite(ph)]
    for q in (25, 50, 75):
        num(f"first FIP sample after the cue: {q}th percentile, ms", np.percentile(ph, q) * 1e3)
    for lab, a in (("kept", A[A.kept]), ("no response", A[A.noresp])):
        num(f"{lab}: me_pre median", a.me_pre.median())
        num(f"{lab}: me_post median", a.me_post.median())
        num(f"{lab}: step median", a.step.median())
        num(f"{lab}: ratio median", a.ratio.median())
        num(f"{lab}: share with ratio > 1.5", np.mean(a.ratio > 1.5))
        num(f"{lab}: share with ratio <= {s.nostep_ratio}", np.mean(a.ratio <= s.nostep_ratio))
        num(f"{lab}: ME onset found, share", a.me_lat.notna().mean())
        num(f"{lab}: ME onset median, ms", a.me_lat.median() * 1e3)
    rr = [spearmanr(g.me_pre, g.step)[0] for _, g in A[A.kept].groupby("ses") if len(g) > 20]
    num("within-session Spearman me_pre vs step (kept), median over sessions", np.median(rr), len(rr))
    rr = [spearmanr(g.step, g.rt, nan_policy="omit")[0] for _, g in A[A.kept].groupby("ses") if len(g) > 20]
    num("within-session Spearman step vs RT (kept), median over sessions", np.median(rr), len(rr))

    # animal-mean traces
    rows = []
    for sig in TRACE_SIGNALS + ["NE_grid", "DA_grid"]:
        for c in TRACE_CONDS:
            Am, subs = animal_traces(TR, sig, c)
            x = lags_of(sig, s)
            for a, row in zip(subs, Am):
                rows.append(pd.DataFrame(dict(signal=sig, cond=c, subject=a, lag_s=x, value=row)))
    traces = pd.concat(rows, ignore_index=True)

    # latencies of the animal-mean traces
    lat = []
    for sig in TRACE_SIGNALS:
        for c in ("kept", "noresp", "rt1", "rt3", "step1", "step3", "lat1", "lat3"):
            Am, subs = animal_traces(TR, sig, c)
            x = lags_of(sig, s)
            for a, row in zip(subs, Am):
                if sig.startswith("ME"):
                    row = row - np.nanmean(row[(x >= -0.5) & (x < 0)])
                hm, pk_t, pk = half_max_latency(x, row, 0.0, 1.0)
                lat.append(dict(signal=sig, cond=c, subj=a, half_max=hm, peak_t=pk_t, peak=pk))
    L = pd.DataFrame(lat)
    for sig in ("NE", "DA"):
        for c1, c2 in (("rt1", "rt3"), ("lat1", "lat3"), ("step1", "step3")):
            p = L[(L.signal == sig) & L.cond.isin([c1, c2])].pivot(index="subj", columns="cond", values="half_max").dropna()
            q = L[(L.signal == sig) & L.cond.isin([c1, c2])].pivot(index="subj", columns="cond", values="peak_t").dropna()
            num(f"{sig} {c1} vs {c2}: half-max difference, median over mice, ms", np.median(p[c2] - p[c1]) * 1e3, len(p))
            num(f"{sig} {c1} vs {c2}: half-max difference, Wilcoxon p", wil(p[c2] - p[c1]), len(p))
            num(f"{sig} {c1} vs {c2}: peak-time difference, median over mice, ms", np.median(q[c2] - q[c1]) * 1e3, len(q))
            num(f"{sig} {c1} vs {c2}: peak-time difference, Wilcoxon p", wil(q[c2] - q[c1]), len(q))

    # step vs response
    subsets = _subsets(s)
    R, RA = [], []
    for sig in ("NE", "DA"):
        for w, _, _ in s.fip_windows:
            for lab, (fn, mn) in subsets.items():
                for xname in ("step", "me_post", "ratio", "me_pre"):
                    r, an = site_rho(T, sig, w, x=xname, subset=fn, min_n=mn)
                    if r.empty:
                        continue
                    R.append(dict(signal=sig, window=w, subset=lab, x=xname, sessions=len(r), sites=r.site.nunique(),
                                  mice=len(an), trials=int(r.n.sum()), rho_ses_median=r.rho.median(),
                                  rho_animal_mean=an.mean(), rho_animal_median=an.median(), p=wil(an.to_numpy())))
                    if w == s.primary_window and xname != "ratio":
                        RA.extend(dict(signal=sig, window=w, subset=lab, x=xname, subject=a, rho=v)
                                  for a, v in an.items())
    R = pd.DataFrame(R)
    R2 = []
    for sig in ("NE", "DA"):
        for w in ("base", "raw_0_0.5"):
            for lab in ("kept", "no response"):
                for xname in ("me_pre", "me_post", "step"):
                    r, an = site_rho(T, sig, w, x=xname, subset=subsets[lab][0], min_n=subsets[lab][1])
                    R2.append(dict(signal=sig, y=w, subset=lab, x=xname, sessions=len(r), mice=len(an),
                                   rho_animal_mean=an.mean(), p=wil(an.to_numpy())))
    R2 = pd.DataFrame(R2)
    still = pd.concat([t[["me_pre", "me_post", "step", "ratio", "kept", "noresp", "still"]] for t in T])
    for lab, m in (("kept", still.kept), ("no response", still.noresp)):
        a = still[m & still.still]
        num(f"still before cue, {lab}: trials", len(a))
        num(f"still before cue, {lab}: share with ratio <= {s.nostep_ratio}", np.mean(a.ratio <= s.nostep_ratio))

    # response by step group
    G = []
    for sig in ("NE", "DA"):
        for w in ("0_0.3", "0_0.5", "0.3_0.6"):
            for t in T:
                cols = [c for c in t.columns if c.startswith(f"{sig}|") and c.endswith(f"|{w}")]
                for c in cols:
                    site = "|".join(c.split("|")[1:3])
                    for gname, fn in _step_groups(s):
                        v = t.loc[fn(t), c].dropna()
                        if len(v):
                            G.append(dict(signal=sig, window=w, group=gname, subj=t.subj.iloc[0], site=site,
                                          ses=t.ses.iloc[0], n=len(v), mean=v.mean()))
    G = pd.DataFrame(G)
    Ga = G.groupby(["signal", "window", "group", "subj", "site"])["mean"].mean().groupby(
        ["signal", "window", "group", "subj"]).mean().reset_index()
    Gs = Ga.groupby(["signal", "window", "group"])["mean"].agg(["size", "mean", "sem"])
    Gs["p_vs0"] = Ga.groupby(["signal", "window", "group"])["mean"].apply(lambda v: wil(v.to_numpy()))
    Gs["trials"] = G.groupby(["signal", "window", "group"]).n.sum()
    D = []
    ns = s.nostep_ratio
    for sig in ("NE", "DA"):
        for w in ("0_0.3", "0_0.5"):
            p = Ga[(Ga.signal == sig) & (Ga.window == w)].pivot(index="subj", columns="group", values="mean")
            for a, b in (("kept step T3", "kept step T1"), ("no resp large step", "no resp small step"),
                         ("kept still ratio > 2", f"kept still ratio <= {ns}"),
                         ("no resp still ratio > 2", f"no resp still ratio <= {ns}")):
                d_ = (p[a] - p[b]).dropna()
                D.append(dict(signal=sig, window=w, contrast=f"{a} − {b}", mean=d_.mean(), sem=d_.sem(), n=len(d_),
                              p=wil(d_.to_numpy())))
    return dict(cue_trials=A, cue_traces=traces, cue_latencies=L, cue_step_rho=R,
                cue_step_rho_animals=pd.DataFrame(RA), cue_pre_me_rho=R2,
                cue_step_groups=Gs.reset_index(), cue_step_group_animals=Ga, cue_step_contrasts=pd.DataFrame(D),
                cue_numbers=pd.DataFrame(nums))


# ======================================================================================
# filter_timing (new)
# ======================================================================================
def filter_timing(s):
    """Times of the 10 % point, the 50 % point and the peak of test signals before and after the FIP pipeline's
    zero-phase low-pass (Butterworth, ``filter_order``, ``filter_hz``, ``filtfilt``), simulated at ``sim_fs``.

    Shapes: a step (rise time constant 0) and exponential rises ``1 - exp(-t / tau)`` (each a "rise"), and a brief
    transients (differences of exponentials, ``transients`` = rise and decay time constants). Returns one row per
    shape and filter state, times in ms from the event, and the shifts (filtered - original)."""
    fs = s.sim_fs
    t = np.arange(-2.0, 3.0, 1 / fs)
    b, a = sps.butter(s.filter_order, s.filter_hz, fs=fs)
    shapes = {}
    for tau in s.rise_taus_s:
        x = (t >= 0).astype(float) if tau == 0 else np.where(t >= 0, 1 - np.exp(-np.clip(t, 0, None) / tau), 0.0)
        shapes[("step" if tau == 0 else f"rise tau {tau * 1e3:.0f} ms")] = x
    for tr_, td in s.transients:
        x = np.where(t >= 0, np.exp(-np.clip(t, 0, None) / td) - np.exp(-np.clip(t, 0, None) / tr_), 0.0)
        shapes[f"transient rise {tr_ * 1e3:.0f} / decay {td * 1e3:.0f} ms"] = x / x.max()
    rows = []
    for name, x in shapes.items():
        y = sps.filtfilt(b, a, x)
        r = dict(shape=name)
        for lab, v in (("original", x), ("filtered", y)):
            pk = int(np.argmax(v)) if "transient" in name else None
            top = v[pk] if pk is not None else v[-1]
            stop = pk if pk is not None else len(v) - 1
            for frac in (0.1, 0.5):
                i = np.flatnonzero(v[:stop + 1] >= frac * top)
                r[f"{lab} {int(frac * 100)}% (ms)"] = t[i[0]] * 1e3 if len(i) else np.nan
            r[f"{lab} peak (ms)"] = t[pk] * 1e3 if pk is not None else np.nan
        for k in ("10%", "50%", "peak"):
            r[f"shift {k} (ms)"] = r[f"filtered {k} (ms)"] - r[f"original {k} (ms)"]
        rows.append(r)
    out = pd.DataFrame(rows)
    out["fip_sample_interval_ms"] = 1e3 / s.fip_fs
    return out, t, shapes, (b, a)


# ======================================================================================
# rachel_check: our ETR vs Rachel's (fip_15 port, traces only)
# ======================================================================================
def time_array(t_start, t_end, fs, include_endpoint=True):
    """Relative times as ``alignment.get_time_array`` builds them."""
    step = 1 / fs
    n_steps = (t_end - t_start) / step
    if n_steps != int(n_steps):
        n_steps = int(n_steps)
        t_end = t_start + n_steps * step
        include_endpoint = True
    if include_endpoint:
        n_steps += 1
    return np.linspace(t_start, t_end, int(n_steps), endpoint=include_endpoint)


def etr(t, y, events, t_start, t_end, fs, include_endpoint=True, censor=True):
    """Event-aligned values (one row per event, in the order given): ``y`` linearly interpolated at
    event + lag from the samples within one mean interval of the window, NaN outside; with ``censor``, lags past
    the next event and before the previous one (neighbours from ``events``) are NaN. This is
    ``event_triggered_response(..., interpolate=True, censor=True)`` without the tidy frame. Returns ``(lags, values)``."""
    t = np.asarray(t, float)
    y = np.asarray(y, float)
    o = np.argsort(t, kind="stable")
    t, y = t[o], y[o]
    lags = time_array(t_start, t_end, fs, include_endpoint)
    events = np.asarray(events, float)
    order = np.argsort(events, kind="stable")
    ev = events[order]
    dt = np.diff(t).mean()
    out = np.full((len(ev), len(lags)), np.nan)
    i0 = np.searchsorted(t, ev + t_start - dt, "left")
    i1 = np.searchsorted(t, ev + t_end + dt, "right")
    for k, e in enumerate(ev):
        if i1[k] <= i0[k]:
            continue
        x = t[i0[k]:i1[k]] - e
        v = y[i0[k]:i1[k]]
        if np.isnan(v).any():
            raise ValueError(f"NaN value in data slice, at event time {e}")
        r = np.interp(lags, x, v)
        r[(lags < x[0]) | (lags > x[-1])] = np.nan
        out[k] = r
    if censor and len(ev):
        d = np.diff(ev)
        back = -np.minimum(abs(t_start), np.r_[np.inf, d])
        fwd = np.minimum(t_end, np.r_[d, np.inf])
        out[(lags[None, :] < back[:, None]) | (lags[None, :] > fwd[:, None])] = np.nan
    res = np.empty_like(out)
    res[order] = out
    return lags, res


def rachel_sessions(data_dir_3ch, s, counts=None):
    """Pair rule on the 3-channel asset, then per session and signal the outcome-aligned ``data_z_norm``
    traces of responded trials by :func:`etr` (as ``task_responses.notebook_session``). Returns
    ``(trials, items)``: responded trials without extra water (``rewarded``), and one item per session x signal."""
    table = session_table_from_asset(data_dir_3ch)
    kept, animals = pair_filter(table)
    if counts is not None:
        counts.append(dict(section="rachel_check", step="3-channel asset: pair rule, sessions", n=len(kept),
                           mice=kept["subject_id"].nunique()))
    paths = fsn.session_paths(kept, [data_dir_3ch])
    path_of = dict(zip(paths["ses_idx"], paths["path"]))
    tabs, items = [], []
    align, cue = "choice_time_in_session", "goCue_start_time_in_session"
    for r in kept.sort_values(["subject_id", "ses_idx"]).itertuples():
        path = path_of[r.ses_idx]
        fip = pd.read_parquet(os.path.join(path, "df_fip.parquet"), columns=["timestamps", s.rachel_data_col, "event"])
        tr = pd.read_parquet(os.path.join(path, "df_trials.parquet"))
        out = tr[[c for c in ("trial", "animal_response", "earned_reward", "extra_reward") if c in tr]].copy()
        resp = tr[(tr["animal_response"] < 2) & tr[align].notna() & tr[cue].notna()].sort_values(align)
        for sig, ch in (("da", cfg.fip_key(r.da)), ("ne", cfg.fip_key(r.ne))):
            d = fip[fip["event"] == ch]
            lags, P = etr(d["timestamps"].to_numpy(), d[s.rachel_data_col].to_numpy(), resp[align].to_numpy(),
                          *s.psth_t, s.rachel_fs)
            items.append(dict(subject=str(r.subject_id), site=cfg.site_id(r.subject_id, ch), region=sig, sig=sig,
                              session=r.ses_idx, trials=resp["trial"].to_numpy(), lags=lags, M=P.astype(np.float32),
                              path=path, channel=ch, events=resp[align].to_numpy()))
        out.insert(0, "subject", str(r.subject_id))
        out.insert(1, "session", r.ses_idx)
        tabs.append(out)
    T = pd.concat(tabs, ignore_index=True)
    T["responded"] = T["animal_response"] < 2
    T["extra"] = T["extra_reward"].fillna(0).astype(bool)
    T["rewarded"] = bh.reward_delivered(T) & T["responded"].to_numpy()   # water delivered (review H-1)
    trials = T[T["responded"] & ~T["extra"]].copy()
    if counts is not None:
        counts.append(dict(section="rachel_check", step="responded trials without extra water", trials=len(trials),
                           mice=trials["subject"].nunique()))
    return trials, items


def group_traces(items, trials, min_trials=3):
    """By-outcome mean traces: trials -> session -> site -> animal (copy of the main entry point's
    ``group_traces`` with the by-outcome selection, so this file imports no other analysis file)."""
    acc = {}
    by_ses = {k: g.set_index("trial") for k, g in trials.groupby("session")}
    for it in items:
        t = by_ses.get(it["session"])
        if t is None:
            continue
        row_of = {tr: i for i, tr in enumerate(it["trials"])}
        for grp, ids in {"rewarded": t.index[t["rewarded"]], "unrewarded": t.index[~t["rewarded"]]}.items():
            rows = [row_of[x] for x in ids if x in row_of]
            if len(rows) < min_trials:
                continue
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                m = np.nanmean(it["M"][rows], 0)
            acc.setdefault((it["sig"], grp), []).append((it["site"], m))
    out = {}
    for key, v in acc.items():
        site, arr = zip(*v)
        sites, s_mean = st.group_means(arr, site)
        out[key] = st.group_means(s_mean, [x.split("|")[0] for x in sites])
    return out


def compare_with_rachel(items, s):
    """Per session x signal: largest |our ETR - Rachel's ETR| over every trial and lag, and NaN agreement."""
    from aind_dynamic_foraging_data_utils import alignment
    rows = []
    sel = items if s.rachel_max_sessions is None else \
        [i for i in items if i["session"] in sorted({x["session"] for x in items})[:s.rachel_max_sessions]]
    fip_cache = {}
    for it in sel:
        if it["path"] not in fip_cache:
            fip_cache = {it["path"]: pd.read_parquet(os.path.join(it["path"], "df_fip.parquet"),
                                                     columns=["timestamps", s.rachel_data_col, "event"])}
        d = fip_cache[it["path"]]
        d = d[d["event"] == it["channel"]]
        e = alignment.event_triggered_response(d, "timestamps", s.rachel_data_col, it["events"], t_start=s.psth_t[0],
                                               t_end=s.psth_t[1], output_sampling_rate=s.rachel_fs, censor=True)
        M = e.pivot(index="event_number", columns="time", values=s.rachel_data_col)
        R = M.reindex(range(len(it["events"]))).to_numpy(np.float32)
        ours = it["M"]
        both = np.isfinite(R) & np.isfinite(ours)
        rows.append(dict(session=it["session"], subject=it["subject"], signal=it["sig"], trials=len(ours),
                         values=int(both.sum()), nan_mismatch=int((np.isfinite(R) != np.isfinite(ours)).sum()),
                         max_abs_diff=float(np.max(np.abs(R[both] - ours[both]))) if both.any() else np.nan,
                         lags_equal=bool(np.allclose(M.columns.to_numpy(float), it["lags"]))))
    return pd.DataFrame(rows)


# ======================================================================================
# run
# ======================================================================================
def run(settings=Settings(), data_dir=DATA_DIR, me_root=ME_ROOT, table_dir=TABLE_DIR, data_dir_3ch=DATA_DIR_3CH,
        sections=None, n_jobs=4, subjects=None, verbose=True):
    """Compute the supporting ``sections`` (default all). Returns a dict of tidy DataFrames incl. ``counts``."""
    sections = list(SECTIONS) if sections is None else list(sections)
    counts, out = [], {}
    t0 = time.time()
    ctx = _quiet()
    try:
        if "cue_zoom" in sections:
            T, TR, sites = load_cue_sessions(settings, data_dir, me_root, table_dir, n_jobs, subjects, counts)
            out.update(cue_tables(T, TR, settings, counts))
            out["cue_sites"] = sites
            if verbose:
                print(f"  cue_zoom: {len(T)} sessions ({time.time() - t0:.0f} s)")
        if "filter_timing" in sections:
            out["filter_timing"], tt, shapes, (b, a) = filter_timing(settings)
            out["filter_shapes"] = pd.concat(
                [pd.DataFrame(dict(shape=k, t=tt, original=x, filtered=sps.filtfilt(b, a, x)))
                 .query("t > -0.6 and t < 1.0") for k, x in shapes.items()], ignore_index=True)
        if "rachel_check" in sections:
            trials, items = rachel_sessions(data_dir_3ch, settings, counts)
            d = group_traces(items, trials)
            lags = items[0]["lags"]
            out["rachel_traces"] = pd.concat(
                [pd.DataFrame(dict(signal=sig, group=grp, subject=sj, lag_s=lags, value=tr))
                 for (sig, grp), (subs, arr) in d.items() for sj, tr in zip(subs, np.atleast_2d(arr))],
                ignore_index=True)
            out["rachel_etr_compare"] = compare_with_rachel(items, settings)
            if verbose:
                c = out["rachel_etr_compare"]
                print(f"  rachel_check: {len(c)} session x signal; max |diff| {c['max_abs_diff'].max():.2e}; "
                      f"NaN mismatches {int(c['nan_mismatch'].sum())}")
    finally:
        ctx.__exit__(None, None, None)
    out["counts"] = pd.DataFrame(counts)
    out["sections"] = pd.DataFrame([dict(section=k, status=v, computed=k in sections) for k, v in SECTIONS.items()])
    if verbose:
        print(f"{NAME}: computed {sections} in {time.time() - t0:.0f} s")
    return out


# ======================================================================================
# plots
# ======================================================================================
def _band(ax, x, A, color, label, ls="-"):
    A = np.atleast_2d(A)
    if A.size == 0:
        return
    m, sem, _ = st.mean_sem(A)
    ax.plot(x, m, color=color, lw=1.1, ls=ls, label=f"{label} (n={len(A)})")
    ax.fill_between(x, m - sem, m + sem, color=color, alpha=0.2, lw=0)


def _cue_arr(tr, sig, cond):
    d = tr[(tr["signal"] == sig) & (tr["cond"] == cond)]
    if d.empty:
        return np.empty(0), np.empty((0, 0))
    w = d.pivot_table(index="subject", columns="lag_s", values="value", aggfunc="first")
    return w.columns.to_numpy(float), w.to_numpy(float)


CUE_SPLITS = [("responded vs no response", [("kept", "responded (kept)", "-"), ("noresp", "no response", "--")]),
              ("ME-step terciles (kept, within session)", [("step1", "small step", ":"), ("step2", "middle", "--"),
                                                           ("step3", "large step", "-")]),
              ("lick-RT terciles (kept, within session)", [("rt1", "fast", "-"), ("rt3", "slow", "--")]),
              ("ME step absent (kept)", [("nostep", "ratio <= 1.1", "--"), ("bigstep", "ratio > 2", "-")]),
              ("still before the cue", [("still_nostep", "kept, ratio <= 1.1", "--"), ("still_bigstep", "kept, ratio > 2", "-"),
                                        ("nr_still_nostep", "no resp, ratio <= 1.1", ":"),
                                        ("nr_still_step", "no resp, ratio > 2", "-.")])]


def plot_cue_zoom(tables, ax=None, xlim=(-0.2, 0.6), signals=("ME_bottom", "ME_whiskerpad", "NE", "DA")):
    """Cue-aligned ME (500 Hz) and FIP (native samples interpolated to 10 ms, minus -1..0 s), by trial split."""
    tr = tables["cue_traces"]
    if ax is None:
        fig, ax = plt.subplots(len(signals), len(CUE_SPLITS), figsize=(3.4 * len(CUE_SPLITS), 2.4 * len(signals) + 0.6),
                               sharex=True, squeeze=False)
    else:
        ax = np.asarray(ax).reshape(len(signals), len(CUE_SPLITS))
        fig = ax[0, 0].figure
    for j, (title, conds) in enumerate(CUE_SPLITS):
        for i, sig in enumerate(signals):
            a = ax[i, j]
            for c, lab, ls in conds:
                x, A = _cue_arr(tr, sig, c)
                _band(a, x, A, COL[sig], lab, ls)
            a.axvline(0, color="#999999", lw=0.5)
            a.set_xlim(*xlim)
            if i == 0:
                a.set_title(title, fontsize=8)
            if j == 0:
                a.set_ylabel(sig.replace("_", " ") + ("\n(SD above floor)" if sig.startswith("ME") else "\n(z, minus −1..0 s)"),
                             fontsize=8)
            lo, hi = a.get_ylim()  # free band above the traces, legend in it
            a.set_ylim(lo, hi + 0.5 * (hi - lo))
            a.legend(fontsize=5.5, frameon=False, loc="upper center", ncol=2, columnspacing=1.0, handlelength=1.8)
            _style_ax(a)
    for a in ax[-1]:
        a.set_xlabel("s from go cue")
    fig.suptitle("Cue-aligned ME and FIP (mean ± SEM over mice; FIP from native 20 Hz samples, 3 Hz zero-phase "
                 "filtered: onsets cannot be read)", x=0.01, ha="left", fontsize=9)
    fig.tight_layout()
    return fig


def plot_cue_native_vs_grid(tables, ax=None):
    """The cue-aligned average from native samples (interpolated to 10 ms) against the 20 Hz grid."""
    tr = tables["cue_traces"]
    if ax is None:
        fig, ax = plt.subplots(1, 2, figsize=(8, 2.8))
    else:
        fig = np.atleast_1d(ax)[0].figure
    for a, sig in zip(np.atleast_1d(ax), ("NE", "DA")):
        for c, ls in (("kept", "-"), ("noresp", "--")):
            x, A = _cue_arr(tr, sig, c)
            _band(a, x, A, COL[sig], f"{c}, native samples", ls)
            xg, Ag = _cue_arr(tr, sig + "_grid", c)
            if Ag.size:
                a.plot(xg, np.nanmean(Ag, 0), "o", ms=2, color="k", label="20 Hz grid" if c == "kept" else None)
        a.set_xlim(-0.3, 1)
        a.axvline(0, color="#999999", lw=0.5)
        a.set_title(sig, fontsize=9)
        a.set_xlabel("s from go cue")
        a.set_ylabel("z, minus −1..0 s")
        a.legend(fontsize=6, frameon=False)
        _style_ax(a)
    fig.tight_layout()
    return fig


def plot_cue_timing(tables, ax=None):
    """Animal-mean traces scaled to their peak in 0..1 s: responded, no response, and NE/DA by ME-onset tercile."""
    tr = tables["cue_traces"]
    if ax is None:
        fig, ax = plt.subplots(1, 3, figsize=(11, 3.6))
    else:
        fig = np.atleast_1d(ax)[0].figure
    ax = np.atleast_1d(ax)

    def scaled(sig, c):
        x, A = _cue_arr(tr, sig, c)
        if A.size == 0:
            return x, None
        m = np.nanmean(A, 0)
        if sig.startswith("ME"):
            m = m - np.nanmean(m[(x >= -0.5) & (x < 0)])
        return x, m / np.nanmax(m[(x >= 0) & (x <= 1)])

    for a, c, title in zip(ax[:2], ("kept", "noresp"), ("responded (kept)", "no response")):
        for sig in ("ME_bottom", "ME_whiskerpad", "NE", "DA"):
            x, m = scaled(sig, c)
            if m is not None:
                a.plot(x, m, color=COL[sig], lw=1, label=sig.replace("_", " "))
        a.set_title(title, fontsize=9)
    for cc, ls in (("lat1", "-"), ("lat3", "--")):
        for sig in ("ME_bottom", "NE", "DA"):
            x, m = scaled(sig, cc)
            if m is not None:
                ax[2].plot(x, m, color=COL[sig], ls=ls, lw=1,
                           label=f"{sig.replace('_', ' ')}, {'early' if cc == 'lat1' else 'late'} ME onset")
    ax[2].set_title("by ME-onset tercile", fontsize=9)
    for k, a in enumerate(ax):
        a.set_xlim(-0.2, 1)
        a.axvline(0, color="#999999", lw=0.5)
        a.axhline(0, color="#cccccc", lw=0.5)
        a.set_xlabel("s from go cue")
        a.legend(fontsize=6, frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.24), ncol=2)
        _style_ax(a)
    ax[0].set_ylabel("mean / its peak in 0..1 s")
    fig.tight_layout()
    return fig


def plot_cue_step_rho(tables, ax=None, window="0_0.3"):
    """Per-mouse within-session Spearman of the FIP response with the ME step, pre-cue ME and post-cue ME."""
    R, RA = tables["cue_step_rho"], tables["cue_step_rho_animals"]
    if ax is None:
        fig, ax = plt.subplots(2, 1, figsize=(10, 5.4), sharey=True)
    else:
        fig = np.atleast_1d(ax)[0].figure
    xs = (("step", COL["ME_bottom"]), ("me_pre", "#999999"), ("me_post", "#009E73"))
    subsets = list(_subsets(LEGACY))
    rng = np.random.default_rng(0)
    for a, sig in zip(np.atleast_1d(ax), ("NE", "DA")):
        ticks, labels = [], []
        for i, lab in enumerate(subsets):
            for j, (xname, c) in enumerate(xs):
                v = RA[(RA.signal == sig) & (RA.window == window) & (RA.subset == lab) & (RA.x == xname)]["rho"]
                r = R[(R.signal == sig) & (R.window == window) & (R.subset == lab) & (R.x == xname)]
                if v.empty:
                    continue
                xx = i * 4 + j
                a.scatter(xx + rng.uniform(-.15, .15, len(v)), v, s=8, color=c, label=xname if i == 0 else None)
                a.plot([xx - .3, xx + .3], [v.mean()] * 2, color="k", lw=1)
                a.text(xx, 0.5, f"{r['p'].iloc[0]:.2g}", ha="center", fontsize=5.5)
            ticks.append(i * 4 + 1)
            labels.append(lab.replace(", ", ",\n"))
        a.set_xticks(ticks)
        a.set_xticklabels(labels, fontsize=6)
        a.axhline(0, color="#cccccc", lw=0.5)
        a.set_ylim(-0.45, 0.55)
        a.set_title(f"{sig} response {window.replace('_', '–')} s vs bottom-camera ME: within-session Spearman ρ, "
                    "session → site → mouse (points: mice; bar: mean; Wilcoxon p above)", fontsize=8, loc="left")
        a.set_ylabel("Spearman ρ")
        a.legend(fontsize=6, frameon=False, loc="lower right")
        _style_ax(a)
    fig.tight_layout()
    return fig


def plot_cue_step_groups(tables, ax=None, window="0_0.3"):
    """FIP response 0-0.3 s by ME-step group, per mouse."""
    Ga = tables["cue_step_group_animals"]
    groups = ["kept step T1", "kept step T2", "kept step T3", "kept ratio <= 1.1", "no resp small step",
              "no resp large step", "no resp ratio <= 1.1"]
    if ax is None:
        fig, ax = plt.subplots(1, 2, figsize=(9.5, 3.0))
    else:
        fig = np.atleast_1d(ax)[0].figure
    xs = [0, 1, 2, 3, 4, 5, 6.2]
    for a, sig in zip(np.atleast_1d(ax), ("NE", "DA")):
        p = Ga[(Ga.signal == sig) & (Ga.window == window)].pivot(index="subj", columns="group", values="mean") \
            .reindex(columns=groups)
        for _, row in p.iterrows():
            a.plot(range(3), row.iloc[:3], color="#cccccc", lw=0.6)
            a.plot(range(4, 6), row.iloc[4:6], color="#cccccc", lw=0.6)
        for xx, g in zip(xs, groups):
            a.scatter(np.full(p[g].notna().sum(), xx), p[g].dropna(), s=8, color=COL[sig])
            a.plot([xx - .3, xx + .3], [p[g].mean()] * 2, color="k")
        a.set_xticks(xs)
        a.set_xticklabels(["T1", "T2", "T3", "no\nstep", "no resp\nsmall", "no resp\nlarge", "no resp\nno step"],
                          fontsize=6)
        a.axhline(0, color="#cccccc", lw=0.5)
        a.set_title(f"{sig} response {window.replace('_', '–')} s by ME step (points: mice)", fontsize=8, loc="left")
        a.set_ylabel("z, minus −1..0 s")
        _style_ax(a)
    fig.tight_layout()
    return fig


def plot_filter_timing(tables, ax=None):
    """Test signals before (thin) and after (thick) the 3 Hz zero-phase filter, with the 20 Hz FIP samples."""
    d = tables["filter_shapes"]
    shapes = list(d["shape"].unique())
    ncol = 4
    nrow = int(np.ceil(len(shapes) / ncol))
    if ax is None:
        fig, ax = plt.subplots(nrow, ncol, figsize=(3.2 * ncol, 2.6 * nrow), sharey=True, squeeze=False)
    else:
        fig = np.atleast_1d(ax).flat[0].figure
    ax = np.asarray(ax).ravel()
    for a in ax[len(shapes):]:
        a.set_visible(False)
    ft = tables["filter_timing"].set_index("shape")
    for a, sh in zip(ax, shapes):
        g = d[d["shape"] == sh]
        a.plot(g["t"], g["original"], color="0.6", lw=1, label="original")
        a.plot(g["t"], g["filtered"], color="k", lw=1.6, label="3 Hz filtfilt")
        smp = g.iloc[::50]
        a.plot(smp["t"], smp["filtered"], "o", ms=2.5, color=_OKABE_ITO_BLUE, label="20 Hz samples")
        a.axvline(0, color="#999999", lw=0.5)
        r = ft.loc[sh]
        a.set_title(f"{sh}\n10%: {r['shift 10% (ms)']:+.0f} ms, 50%: {r['shift 50% (ms)']:+.0f} ms"
                    + (f", peak: {r['shift peak (ms)']:+.0f} ms" if np.isfinite(r["shift peak (ms)"]) else ""),
                    fontsize=7, loc="left")
        a.set_xlabel("s from event")
        _style_ax(a)
    ax[0].legend(fontsize=6, frameon=False)
    fig.suptitle("What the FIP pipeline's 3 Hz zero-phase filter does to timing (simulated)", x=0.01, ha="left",
                 fontsize=9)
    fig.tight_layout()
    return fig


_OKABE_ITO_BLUE = "#0072B2"


def plot_rachel_check(tables, ax=None):
    """Outcome-aligned ``data_z_norm`` traces (our ETR) by outcome on the 3-channel mice, and the largest
    difference from Rachel's ETR per session."""
    tr, cmp_ = tables["rachel_traces"], tables["rachel_etr_compare"]
    if ax is None:
        fig, ax = plt.subplots(1, 3, figsize=(12, 3.2))
    else:
        fig = np.atleast_1d(ax)[0].figure
    ax = np.atleast_1d(ax)
    for a, sig in zip(ax[:2], ("da", "ne")):
        for grp in ("rewarded", "unrewarded"):
            d = tr[(tr["signal"] == sig) & (tr["group"] == grp)]
            w = d.pivot_table(index="subject", columns="lag_s", values="value")
            _band(a, w.columns.to_numpy(float), w.to_numpy(float), OUT_COLOR[grp], grp)
        a.axvline(0, color="k", lw=0.5)
        a.set(xlabel="time from choice (s)", ylabel="data_z_norm", title=f"{sig.upper()} (3-channel mice)")
        a.legend(fontsize=7, frameon=False)
        _style_ax(a)
    a = ax[2]
    v = cmp_["max_abs_diff"].to_numpy(float)
    a.scatter(np.arange(len(v)), v, s=8, color="k")
    a.set(xlabel="session x signal", ylabel="max |ours − Rachel's ETR| (z)")
    a.set_title(f"{len(v)} session x signal, {int(cmp_['trials'].sum()) // 2} trials:\nlargest difference "
                f"{np.nanmax(v):.1e}; NaN in different places: {int(cmp_['nan_mismatch'].sum())}", fontsize=8)
    if np.nanmax(v) == 0:
        a.set_ylim(-1e-12, 1e-12)
    _style_ax(a)
    fig.tight_layout()
    return fig


FIGURES = {
    "cue_zoom": [("fig_cue_zoom", plot_cue_zoom), ("fig_cue_native_vs_grid", plot_cue_native_vs_grid),
                 ("fig_cue_timing", plot_cue_timing), ("fig_cue_step_rho", plot_cue_step_rho),
                 ("fig_cue_step_groups", plot_cue_step_groups)],
    "filter_timing": [("fig_filter_timing", plot_filter_timing)],
    "rachel_check": [("fig_rachel_check", plot_rachel_check)],
}


def write_tables(tables, folder):
    os.makedirs(folder, exist_ok=True)
    for name, tab in tables.items():
        if not isinstance(tab, pd.DataFrame):
            continue
        t = tab.copy()
        for c in t.columns:
            if t[c].dtype == object:
                t[c] = t[c].astype(str)
        t.to_parquet(os.path.join(folder, f"{name}.parquet"), index=False)
        if len(t) <= 5000:
            t.to_csv(os.path.join(folder, f"{name}.csv"), index=False)


def main(out_dir=OUT_DIR, settings=Settings(), data_dir=DATA_DIR, me_root=ME_ROOT, table_dir=TABLE_DIR,
         data_dir_3ch=DATA_DIR_3CH, sections=None, n_jobs=4, subjects=None, name=NAME, verbose=True):
    """Run the supporting sections and write ``<out_dir>/<name>/``: tables, PNG figures, settings.json."""
    matplotlib.use("Agg")
    folder = os.path.join(out_dir, name)
    os.makedirs(folder, exist_ok=True)
    with open(os.path.join(folder, "settings.json"), "w") as fh:
        fh.write(settings.to_json())
    tables = run(settings, data_dir, me_root, table_dir, data_dir_3ch, sections, n_jobs, subjects, verbose)
    write_tables(tables, folder)
    for sec in tables["sections"].loc[tables["sections"]["computed"], "section"]:
        for fname, fn in FIGURES[sec]:
            fig = fn(tables)
            fig.savefig(os.path.join(folder, f"{fname}.png"), dpi=150, bbox_inches="tight")
            plt.close(fig)
            if verbose:
                print("saved", os.path.join(folder, f"{fname}.png"))
    return tables


# --------------------------------------------------------------------------------------
# script entry point
#
# Usage. Run from ``code/dane/`` (``code/`` upstream) as a module:
#
#     python -m analysis.signals_overview_supp                             # all three supporting sections
#     python -m analysis.signals_overview_supp --sections filter_timing    # one section (seconds)
#     python -m analysis.signals_overview_supp --sections cue_zoom --subjects 800886 818586 --n-jobs 4
#
# From Python:  from analysis import signals_overview_supp as sos; tables = sos.run(sections=["cue_zoom"])
#
# ``sections``: cue_zoom, filter_timing, rachel_check (default all). ``data_dir``: DANE_bilateral (cue_zoom);
# ``data_dir_3ch``: DANE_3channels_curated (rachel_check, the asset fip_15 ran on); ``me_root``: the ME table;
# ``table_dir``: the S-4 trial table (read only). Outputs go to ``<out_dir>/supp/`` (default
# /root/capsule/scratch/dane/reorg/signals_overview/): one parquet per table (small ones also CSV), fig_*.png, settings.json.
# cue_zoom reads 500 Hz ME for ~260 sessions (about 5 min on 4 processes).
#
# Importing this module defines functions only; nothing below runs.
# --------------------------------------------------------------------------------------
if __name__ == "__main__":
    p = argparse.ArgumentParser(description=main.__doc__.split("\n")[0])
    p.add_argument("--data-dir", default=DATA_DIR)
    p.add_argument("--data-dir-3ch", default=DATA_DIR_3CH)
    p.add_argument("--me-root", default=ME_ROOT)
    p.add_argument("--table-dir", default=TABLE_DIR)
    p.add_argument("--out-dir", default=OUT_DIR)
    p.add_argument("--sections", nargs="+", choices=list(SECTIONS))
    p.add_argument("--subjects", nargs="+")
    p.add_argument("--name", default=NAME)
    p.add_argument("--n-jobs", type=int, default=4)
    a = p.parse_args()
    main(a.out_dir, Settings(), a.data_dir, a.me_root, a.table_dir, a.data_dir_3ch, a.sections, a.n_jobs,
         a.subjects, a.name)
