"""
Stage 2, supporting sections: opposite hemisphere, transients, the go-cue check.

Companion of :mod:`analysis.signal_relations` (stage 2 of ``docs/dane_consolidation.md``; results in
``docs/dane_results/stage2_signal_relations.md``). Kept in a second file by the README's file-size
rule; same import rule (``shared/*`` and external libraries only).

Sections (all ``supporting``)
-----------------------------
``opposite_hemisphere`` (M-17, ``docs/dane_ports/m17_contralateral_raw.py``)
    Sessions with latNAcc DA on both sides and a PL NE fiber. One unit per (session, NE fiber):
    DA from the NAc on the NE fiber's side ("same") or the other side ("opposite"), each against
    NE and against ME (zero-lag r, peak r, coherence, shift nulls), DA_R x DA_L, and the zero-lag
    r of task residuals (``shared.task_model.task_residuals``, M-6's kernels, no ME). Primary units:
    the NE fiber on the pair rule's side; sessions with NE on both sides swap the hemisphere.
``transients`` (M-5, ``analysis/transients.py``, from ``fip_11``)
    Large DA and NE transients (prominence >= 2 z) with and without a partner in the other signal
    (>= 1 z within ±0.5 s): rate, solo fraction against a circular-shift chance level,
    chance-corrected coupling, by size and task context, the threshold sweep, matched-pair lag and
    size correlation, and ME around each group. Pair rule.
``gocue_check`` (M-14 check, ``docs/dane_ports/m14_gocue_check.py``)
    DA and NE against each movement trace outside lick bouts, with and without the cue periods
    (go cue −0.5 to +3 s), on the ``effectors`` rows of the main file.
"""

import argparse
import dataclasses
import json
import os
import time
import warnings
from dataclasses import dataclass
from typing import Tuple

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.gridspec import GridSpec
from scipy import signal as sps
from scipy import stats

from shared import trial_table as s4
from shared import paths as _paths
from shared import behavior as bu
from shared import config as cfg
from shared import coupling as cp
from shared import fip_sessions as fsn
from shared import movement_traces as mt
from shared import signal as su
from shared import stats as st
from shared import style as sty
from shared import task_model as tm
from shared.pairs import pair_filter
from shared.selection import session_table_from_asset
from shared.stats import shift_p, shift_z

__all__ = ["Settings", "LEGACY", "SECTIONS", "run", "main", "plot_same_vs_opposite", "plot_da_lr",
           "plot_rate", "plot_fractions", "plot_coupling", "plot_size_curve", "plot_context",
           "plot_peak_traces", "plot_lag", "plot_amplitude", "plot_me_traces", "plot_me_strip",
           "plot_gocue_xcorr"]

SECTIONS = {"opposite_hemisphere": "supporting", "transients": "supporting",
            "gocue_check": "supporting"}
DATA_DIR = "/root/capsule/data/DANE_bilateral"
ME_ROOT = "/root/capsule/data/fip_motion_energy_aligned"
OUT_DIR = _paths.REORG
NAME = "signal_relations/supp"


@dataclass(frozen=True)
class Settings:
    """Every analytic choice of the supporting sections."""
    fs: float = 20.0
    window: object = "stored"
    #: "all" recorded channels set the grid, or only the section's ("selected": M-5, M-17)
    grid_channels: str = "all"
    me_norm: str = "floor_sd"
    seed: int = 0
    #: "session": one generator per session (seeded by session); "legacy": each old scheme
    #: (M-5 one serial generator; M-17 ``[seed, i]`` by session index)
    rng_scheme: str = "session"
    pair_min_sessions: int = 3
    # -- opposite hemisphere (M-17; M-4's measures)
    maxlag_s: float = 3.0
    n_shift: int = 200
    min_shift_s: float = 60.0
    coh_nperseg: int = 1024
    coh_band_hz: Tuple[float, float] = (0.02, 2.0)
    coh_method: str = "fft"
    coh_bands: Tuple = (("0.02–0.1 Hz", (1 / 51.2, 0.1)), ("0.1–0.5 Hz", (0.1, 0.5)),
                        ("0.5–2 Hz", (0.5, 2.0)))
    task_kernel_s: Tuple[float, float] = (-1.0, 4.0)
    # -- transients (M-5)
    large_prom: float = 2.0
    partner_prom: float = 1.0
    match_win_s: float = 0.5
    min_sep_s: float = 0.5
    tr_n_shift: int = 100
    tr_min_shift_s: float = 30.0
    prom_bins: Tuple[float, ...] = (2.0, 2.5, 3.0, 4.0, np.inf)
    prom_sweep: Tuple[float, ...] = (1.5, 2.0, 2.5, 3.0)
    peak_win: Tuple[float, float] = (-0.5, 0.5)
    min_events: int = 3
    min_amp_pairs: int = 20
    # -- go-cue check (M-14 rows and masks)
    effector_traces: Tuple[str, ...] = ("lick", "wpad", "side", "bottom")
    lick_sigma_s: float = 0.0          #: must be 0 (review L-1: until 2026-12-19 a Gaussian SD 0.1 s, all licks)
    bout_gap_s: float = 0.7
    bout_pad_s: float = 0.025
    outside_guard_s: float = 0.5
    cue_pre_s: float = 0.5
    cue_post_s: float = 3.0
    effector_float32: bool = False
    site_regions: Tuple[str, ...] = ("latNAcc", "medNAcc", "PL")


#: the old modules' choices (M-17, M-5, M-14 go-cue check)
LEGACY = Settings(grid_channels="selected", rng_scheme="legacy", coh_method="scipy",
                  effector_float32=True)

DA = "latNAcc({})-DA"
NE = "PL({})-LCAxonCa"
OTHER = {"L": "R", "R": "L"}
SIGNALS = ("da", "ne")
CONTEXTS = ["rewarded", "unrewarded", "cue, no response", "licking", "quiet"]
GROUPS = [("da", True), ("da", False), ("ne", True), ("ne", False)]
GROUP_LABEL = {("da", True): "DA with NE", ("da", False): "DA solo",
               ("ne", True): "NE with DA", ("ne", False): "NE solo"}
SIG_COLOR = {"da": sty.region_color["latNAcc"], "ne": sty.region_color["PL"], "me": "0.25"}
#: contexts: rewarded orange and unrewarded grey (the outcome colours), licking green (the lick colour); none
#: is a signal colour
CONTEXT_COLOR = {"rewarded": "#E69F00", "unrewarded": "0.55", "cue, no response": "#AA4499",
                 "licking": "#009E73", "quiet": "0.2"}
NULL_COLOR = "#9b9b9b"
TRACE_COLOR = {"lick": "#009E73", "wpad": "#CC79A7", "side": "0.6", "bottom": "0.3"}
#: go-cue check masks: greys and line style, not the DA / NE colours
CUE_MASK_STYLE = {"out": dict(color="0.6", ls="-", lw=2.4), "out_nocue": dict(color="k", ls="-", lw=1.2),
                  "nocue": dict(color="k", ls="--", lw=1.2)}


def _count(log, section, step, sessions, units, mice):
    log.append(dict(section=section, step=step, sessions=sessions, units=units, mice=mice))


def _load(table, sessions, channels, s, data_dir, me_root, usable, n_jobs, cache_dir):
    if s.grid_channels == "all":
        channels = None
    rows = mt.session_rows(table, sessions, channels)
    names = {x: tuple(n for n in ("bottom", "side", "wpad") if x in usable[n])
             for x in rows["ses_idx"].unique()}
    recs = mt.load_records(rows, data_dir, me_root, names, s.fs, s.window, n_jobs, cache_dir)
    # no section here uses a lag or window reaching before the stored photometry: the records as they were before
    # the grid's lead (2026-12-21, option (iii)), so shift nulls, spans and spectra are unchanged
    return {k: fsn.crop_to_stored(r) for k, r in recs.items()}


def _me(rec, s):
    return mt.me_filled(rec, "bottom", s.me_norm) if "bottom" in rec["me_raw_grid"] else None


def _r_present(a, b):
    """Pearson r over the samples where both are present (review F-1 / IMP-2)."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    ok = np.isfinite(a) & np.isfinite(b)
    return np.corrcoef(a[ok], b[ok])[0, 1]


def _m4_row(r):
    """``shared.coupling.pair_measures``' "all" row under M-4's column names."""
    out = dict(r)
    out.update(peak_r_effect=r["peak_effect"], p_xc=r["p_peak"], z_xc=r["z_peak"])
    return out


# ======================================================================================
# opposite hemisphere (M-17)
# ======================================================================================
UNIT_PAIRS = [("ne_da_same", "ne", "da_same"), ("ne_da_opp", "ne", "da_opp"),
              ("da_same_me", "da_same", "me"), ("da_opp_me", "da_opp", "me"), ("ne_me", "ne", "me")]
SESSION_PAIRS = [("daR_daL", "da_R", "da_L")]
MEAS = ["r0", "peak_r", "peak_lag", "peak_r_effect", "p_xc", "coh_band", "coh_effect", "p_coh"]
COMPARE = [
    ("DA×NE zero-lag r", "r0|ne_da_same", "r0|ne_da_opp"),
    ("DA×NE peak r (signed)", "peak_r|ne_da_same", "peak_r|ne_da_opp"),
    ("DA×NE |peak r|", "abs_peak_r|ne_da_same", "abs_peak_r|ne_da_opp"),
    ("DA×NE peak lag (s, + NE later)", "peak_lag|ne_da_same", "peak_lag|ne_da_opp"),
    ("DA×NE |peak r| − null", "peak_r_effect|ne_da_same", "peak_r_effect|ne_da_opp"),
    ("DA×NE coherence 0.02–2 Hz − null", "coh_effect|ne_da_same", "coh_effect|ne_da_opp"),
    ("DA×NE task-residual r0", "res_r0_ne_da_same", "res_r0_ne_da_opp"),
    ("DA×ME zero-lag r", "r0|da_same_me", "r0|da_opp_me"),
    ("DA×ME peak r (signed)", "peak_r|da_same_me", "peak_r|da_opp_me"),
    ("DA×ME |peak r|", "abs_peak_r|da_same_me", "abs_peak_r|da_opp_me"),
    ("DA×ME peak lag (s, + DA later)", "peak_lag|da_same_me", "peak_lag|da_opp_me"),
    ("DA×ME |peak r| − null", "peak_r_effect|da_same_me", "peak_r_effect|da_opp_me"),
    ("DA×ME coherence 0.02–2 Hz − null", "coh_effect|da_same_me", "coh_effect|da_opp_me"),
    ("task R² of DA", "r2_da_same", "r2_da_opp"),
]


def m17_inventory(table, usable):
    """M-17's per-mouse inventory and the sessions with DA on both sides and >= 1 NE fiber."""
    t = table
    w = pd.crosstab([t["subject_id"].astype(str), t["ses_idx"]], t["channel"]).astype(bool)
    for c in [DA.format("L"), DA.format("R"), NE.format("L"), NE.format("R"), "medNAcc(R)-DA"]:
        if c not in w:
            w[c] = False
    w["both_da"] = w[DA.format("L")] & w[DA.format("R")]
    w["any_ne"] = w[NE.format("L")] | w[NE.format("R")]
    w["me"] = [x in usable["bottom"] for x in w.index.get_level_values(1)]
    w["use"] = w["both_da"] & w["any_ne"]
    g = lambda col: col.groupby(level=0).sum()  # noqa: E731
    per = pd.DataFrame({
        "sessions": w.groupby(level=0).size(), "DA_L": g(w[DA.format("L")]),
        "DA_R": g(w[DA.format("R")]), "medNAcc_R": g(w["medNAcc(R)-DA"]), "DA_both": g(w["both_da"]),
        "NE_L": g(w[NE.format("L")]), "NE_R": g(w[NE.format("R")]), "bottom_ME": g(w["me"]),
        "DA_both+NE": g(w["use"]), "  of which NE_L": g(w["use"] & w[NE.format("L")]),
        "  of which NE_R": g(w["use"] & w[NE.format("R")]),
        "  of which NE both": g(w["use"] & w[NE.format("L")] & w[NE.format("R")]),
        "DA_both+NE+ME": g(w["use"] & w["me"])}).astype(int)
    per.index.name = "mouse"
    mice = lambda m: w[m].index.get_level_values(0).nunique()  # noqa: E731
    log = [("session table", len(w), w.index.get_level_values(0).nunique()),
           ("latNAcc DA on both sides", int(w["both_da"].sum()), mice(w["both_da"])),
           ("... and >= 1 PL NE fiber", int(w["use"].sum()), mice(w["use"])),
           ("... units (session x NE side)", int((w["use"] & w[NE.format("L")]).sum()
                                                 + (w["use"] & w[NE.format("R")]).sum()), mice(w["use"])),
           ("... with usable bottom-camera ME", int((w["use"] & w["me"]).sum()), mice(w["use"] & w["me"]))]
    use = w[w["use"]].reset_index()[["subject_id", "ses_idx"]]
    return per, log, use


def _m17_session(args):
    rec, me, xs_draw, s = args
    z = rec["z"]
    sig = {"da_L": z[DA.format("L")], "da_R": z[DA.format("R")]}
    ne_sides = [x for x in ("L", "R") if NE.format(x) in z]
    rows, res_rows = [], []

    def measures(a, b):
        xs, cs = xs_draw()
        r, _ = cp.pair_measures(np.asarray(a, float), np.asarray(b, float), s.fs, xs, cs,
                                maxlag_s=s.maxlag_s, nperseg=s.coh_nperseg, band_hz=s.coh_band_hz,
                                bands=dict(s.coh_bands), coh_method=s.coh_method)
        return _m4_row(r["all"])

    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="Mean of empty slice")
        for name, a, b in SESSION_PAIRS:
            rows.append(dict(ne_side="-", pair=name, **measures(sig[a], sig[b])))
        for x in ne_sides:
            u = dict(ne=z[NE.format(x)], da_same=sig[f"da_{x}"], da_opp=sig[f"da_{OTHER[x]}"])
            if me is not None:
                u["me"] = me
            for name, a, b in UNIT_PAIRS:
                if a in u and b in u:
                    rows.append(dict(ne_side=x, pair=name, **measures(u[a], u[b])))
            base = dict(t0=rec["t0"], fs=rec["fs"], trials=rec["trials"],
                        licks=s4.kept_licks(rec["licks"], rec["trials"]))   # the one lick rule (review L-1)
            rs = tm.task_residuals(dict(base, da=u["da_same"], ne=u["ne"]), s.task_kernel_s)
            ro = tm.task_residuals(dict(base, da=u["da_opp"], ne=u["ne"]), s.task_kernel_s)
            res_rows.append(dict(ne_side=x,
                                 res_r0_ne_da_same=_r_present(rs["ne_res"], rs["da_res"]),
                                 res_r0_ne_da_opp=_r_present(ro["ne_res"], ro["da_res"]),
                                 res_r0_da_same_da_opp=_r_present(rs["da_res"], ro["da_res"]),
                                 r2_da_same=rs["da_r2"], r2_da_opp=ro["da_r2"], r2_ne=rs["ne_r2"]))
    for r in rows + res_rows:
        r.update(subject=rec["subject_id"], session=rec["ses_idx"])
    return rows, res_rows


class _Draw:
    """Hands out (xcorr, coherence) shift pairs from one generator, as M-4's pair_measures drew."""

    def __init__(self, seed, n, s):
        self.rng, self.n, self.s = np.random.default_rng(seed), n, s

    def __call__(self):
        f = lambda: su.circular_shifts(self.n, self.s.fs, self.s.n_shift, self.s.min_shift_s, self.rng)  # noqa: E731
        return f(), f()


def _m17_job(args):
    rec, me, seed, s = args
    return _m17_session((rec, me, _Draw(seed, rec["n"], s), s))


def _units_table(sess, res):
    s_ = sess.pivot_table(index=["subject", "session", "ne_side"], columns="pair", values=MEAS)
    s_.columns = [f"{m}|{p}" for m, p in s_.columns]
    s_ = s_.reset_index()
    dd = s_[s_["ne_side"] == "-"].drop(columns="ne_side").dropna(axis=1, how="all")
    u = s_[s_["ne_side"] != "-"].dropna(axis=1, how="all").merge(dd, on=["subject", "session"])
    u = u.merge(res, on=["subject", "session", "ne_side"])
    for side in ("same", "opp"):
        for name in (f"ne_da_{side}", f"da_{side}_me"):
            u[f"abs_peak_r|{name}"] = u[f"peak_r|{name}"].abs()
            u[f"sig_xc|{name}"] = (u[f"p_xc|{name}"] < 0.05).astype(float).where(u[f"p_xc|{name}"].notna())
    return u


def _m17_animal(u):
    num = [c for c in u.columns if c not in ("subject", "session", "ne_side", "pair_side")]
    per_session = u.groupby(["subject", "session"])[num].mean().reset_index()
    per_animal = per_session.groupby("subject")[num].mean()
    per_animal["n_sessions"] = per_session.groupby("subject").size()
    per_animal["n_sessions_me"] = per_session.groupby("subject")["r0|da_same_me"].count()
    return per_session, per_animal


def _m17_compare(per_animal, per_session):
    rows = []
    for label, a, b in COMPARE:
        pa = per_animal[[a, b]].dropna()
        d = pa[a] - pa[b]
        ps = per_session[["subject", a, b]].dropna()
        ds = ps[a] - ps[b]
        p = stats.wilcoxon(d).pvalue if len(d) >= 2 and (d != 0).any() else np.nan
        rows.append({"measure": label, "same (mean of mice)": pa[a].mean(), "opposite": pa[b].mean(),
                     "same − opp": d.mean(), "mice same > opp": f"{int((d > 0).sum())}/{len(d)}",
                     "Wilcoxon p (mice)": p, "sessions same > opp": f"{int((ds > 0).sum())}/{len(ds)}",
                     "ratio opp/same": pa[b].mean() / pa[a].mean()})
    return pd.DataFrame(rows)


def run_opposite(s, table, usable, data_dir, me_root, log, n_jobs, cache_dir):
    sec = "opposite_hemisphere"
    per, inv_log, use = m17_inventory(table, usable)
    for step, n, m in inv_log:
        _count(log, sec, step, n, np.nan, m)
    chans = [DA.format("L"), DA.format("R"), NE.format("L"), NE.format("R")]
    recs = _load(table, use["ses_idx"], {x: chans for x in use["ses_idx"]}, s, data_dir, me_root,
                 usable, n_jobs, cache_dir)
    order = sorted(recs)
    args = []
    for i, x in enumerate(order):
        rec = recs[x]
        seed = [s.seed, i] if s.rng_scheme == "legacy" else cp.session_seed(s.seed, rec["subject_id"], x)
        args.append((rec, _me(rec, s), seed, s))
    if n_jobs and n_jobs > 1:
        from concurrent.futures import ProcessPoolExecutor
        with ProcessPoolExecutor(n_jobs) as ex:
            out = list(ex.map(_m17_job, args))
    else:
        out = [_m17_job(a) for a in args]
    sess = pd.DataFrame([r for o in out for r in o[0]])
    res = pd.DataFrame([r for o in out for r in o[1]])
    u = _units_table(sess, res)
    _, animals = pair_filter(table, s.pair_min_sessions)
    side_used = animals["side_used"].astype(str)
    u["pair_side"] = u["subject"].map(side_used)
    prim = u[u["ne_side"] == u["pair_side"]].copy()
    other = u[u["ne_side"] != u["pair_side"]].copy()
    _count(log, sec, "primary units: NE fiber on the pair rule's side", prim["session"].nunique(),
           len(prim), prim["subject"].nunique())
    _count(log, sec, "  of which with usable ME", int(prim["r0|da_same_me"].notna().sum()),
           int(prim["r0|da_same_me"].notna().sum()), prim.loc[prim["r0|da_same_me"].notna(), "subject"].nunique())
    _count(log, sec, "units on the other NE side (swap check)", other["session"].nunique(), len(other),
           other["subject"].nunique())
    per_session, per_animal = _m17_animal(prim)
    both = u[u["session"].isin(other["session"])]
    cols = ["subject", "session", "ne_side", "r0|ne_da_same", "r0|ne_da_opp", "res_r0_ne_da_same",
            "res_r0_ne_da_opp", "peak_lag|ne_da_same", "peak_lag|ne_da_opp"]
    return dict(opp_inventory=per.reset_index(), opp_pair_measures=sess, opp_task_residual=res,
                opp_units=u, opp_per_session=per_session, opp_per_animal=per_animal.reset_index(),
                opp_same_vs_opposite=_m17_compare(per_animal, per_session),
                opp_ne_both_sides=both[cols].reset_index(drop=True))


# ======================================================================================
# transients (M-5)
# ======================================================================================
def detect_transients(x, fs, prominence=2.0, min_sep_s=0.5):
    """Peaks of a z-scored trace with at least ``prominence`` (``i``, ``prominence``, ``height``). With missing
    samples (review F-1), within each finite run on its own, so no peak or prominence spans a gap."""
    x = np.asarray(x)
    if np.isfinite(x).all():
        i, props = sps.find_peaks(x, prominence=prominence, distance=max(1, int(min_sep_s * fs)))
        return pd.DataFrame(dict(i=i, prominence=props["prominences"], height=x[i]))
    parts = []
    for a, z in su.finite_runs(x):
        i, props = sps.find_peaks(x[a:z], prominence=prominence, distance=max(1, int(min_sep_s * fs)))
        parts.append(pd.DataFrame(dict(i=i + a, prominence=props["prominences"], height=x[a:z][i])))
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(dict(i=[], prominence=[], height=[]))


def shift_times(times, span, shift):
    """Circularly shift event times by ``shift`` s within ``span``; sorted."""
    lo, hi = span
    return np.sort(lo + np.mod(np.asarray(times, float) - lo + shift, hi - lo))


def coincidence_null(times, refs, lo, hi, span, n_shift, min_shift_s, rng):
    """Fraction of ``times`` with a ref in ``[t + lo, t + hi]`` after circularly shifting ``refs``
    by at least ``min_shift_s``; draws nothing (NaNs) when ``times`` is empty."""
    times = np.asarray(times, float)
    refs = np.asarray(refs, float)
    refs = refs[(refs >= span[0]) & (refs < span[1])]
    out = np.full(n_shift, np.nan)
    if len(times) == 0:
        return out
    for k, sh in enumerate(rng.uniform(min_shift_s, span[1] - span[0] - min_shift_s, n_shift)):
        out[k] = su.near_any(times, shift_times(refs, span, sh), lo, hi).mean()
    return out


def large_transients(z_a, z_b, t0, s):
    """Large transients of ``z_a`` and whether ``z_b`` has a partner (``i, t, prominence, lag,
    partner``)."""
    det_a = detect_transients(z_a, s.fs, s.partner_prom, s.min_sep_s)
    det_b = detect_transients(z_b, s.fs, s.partner_prom, s.min_sep_s)
    big = det_a[det_a["prominence"] >= s.large_prom].reset_index(drop=True)
    big["t"] = t0 + big["i"] / s.fs
    _, lag = su.nearest_partner(big["t"].to_numpy(), t0 + det_b["i"].to_numpy() / s.fs)
    big["lag"] = lag
    big["partner"] = np.abs(lag) <= s.match_win_s
    return big[["i", "t", "prominence", "lag", "partner"]]


def _tz(rec, roles):
    r = roles[rec["ses_idx"]]
    return {"da": rec["z"][r["da"]], "ne": rec["z"][r["ne"]]}


def _rng_for(s, rng, rec, stage):
    if s.rng_scheme == "legacy":
        return rng
    return np.random.default_rng(cp.session_seed(s.seed, rec["subject_id"], rec["ses_idx"]) + [stage])


def compute_transients(recs, roles, s, rng):
    trans_rows, pair_rows = [], []
    for rec in recs:
        z = _tz(rec, roles)
        g = _rng_for(s, rng, rec, 0)
        # recorded time: samples where both signals are present (missing samples out, review F-1)
        dur = int(np.sum(np.isfinite(z["da"]) & np.isfinite(z["ne"]))) / s.fs
        det = {x: detect_transients(z[x], s.fs, s.partner_prom, s.min_sep_s) for x in SIGNALS}
        for x in SIGNALS:
            d = det[x]
            d["t"] = rec["t0"] + d["i"] / s.fs
            d["context"] = bu.label_context(d["t"].to_numpy(), rec["trials"], rec["licks"])
            d["sig"], d["subject"], d["session"] = x, rec["subject_id"], rec["ses_idx"]
            trans_rows.append(d)
        for x, o in (("da", "ne"), ("ne", "da")):
            big = det[x][det[x]["prominence"] >= s.large_prom]
            idx, lag = su.nearest_partner(big["t"].to_numpy(), det[o]["t"].to_numpy())
            null = coincidence_null(big["t"].to_numpy(), det[o]["t"].to_numpy(), -s.match_win_s,
                                    s.match_win_s, (rec["t0"], rec["t0"] + dur), s.tr_n_shift,
                                    s.tr_min_shift_s, g)
            obs = np.mean(np.abs(lag) <= s.match_win_s) if len(big) else np.nan
            pair_rows.append(pd.DataFrame(dict(
                subject=rec["subject_id"], session=rec["ses_idx"], sig=x, t=big["t"].values,
                prominence=big["prominence"].values, context=big["context"].values, lag=lag,
                partner_prom=det[o]["prominence"].to_numpy()[idx] if len(det[o]) else np.nan,
                null_frac=np.nanmean(null), p_couple=shift_p(obs, null), z_couple=shift_z(obs, null),
                dur=dur)))
    transients = pd.concat(trans_rows, ignore_index=True)
    paired = pd.concat(pair_rows, ignore_index=True)
    paired["matched"] = paired["lag"].abs() <= s.match_win_s
    paired["solo"] = ~paired["matched"]
    return transients, paired


def _session_table(paired):
    rows = []
    for (subj, sess, sig), g in paired.groupby(["subject", "session", "sig"]):
        matched, chance = g["matched"].mean(), g["null_frac"].iloc[0]
        rows.append(dict(subject=subj, session=sess, sig=sig, n_large=len(g),
                         rate_per_min=len(g) / g["dur"].iloc[0] * 60, solo_frac=1 - matched,
                         chance_solo=1 - chance, coupling=(matched - chance) / (1 - chance),
                         p_couple=g["p_couple"].iloc[0], z_couple=g["z_couple"].iloc[0]))
    return pd.DataFrame(rows)


def _animal_table(solo_sess):
    a = (solo_sess.groupby(["subject", "sig"])
         [["rate_per_min", "solo_frac", "chance_solo", "coupling"]].mean().unstack("sig"))
    a.columns = [f"{m}_{x}" for m, x in a.columns]
    for x in SIGNALS:
        a[f"shared_frac_{x}"] = 1 - a[f"solo_frac_{x}"]
        a[f"chance_shared_{x}"] = 1 - a[f"chance_solo_{x}"]
    return a


def _per_animal(solo_sess):
    rows = []
    for (subj, sig), g in solo_sess.groupby(["subject", "sig"]):
        r = dict(subject=subj, sig=sig, n_sessions=len(g))
        for c in ("rate_per_min", "solo_frac", "coupling", "z_couple"):
            r.update({f"{c}_median": g[c].median(), f"{c}_min": g[c].min(), f"{c}_max": g[c].max()})
        r["frac_p_lt_05"] = (g["p_couple"] < 0.05).mean()
        rows.append(r)
    return pd.DataFrame(rows)


def _eta_lags(s):
    return np.arange(-2.0, 3.0 + 1e-9, 1 / s.fs)


def _peak_traces(recs, roles, paired, s):
    lags = _eta_lags(s)
    eta = {}
    for subj in sorted({r["subject_id"] for r in recs}):
        acc = {}
        for rec in (r for r in recs if r["subject_id"] == subj):
            z = _tz(rec, roles)
            g = paired[paired["session"] == rec["ses_idx"]]
            for x in SIGNALS:
                for solo in (True, False):
                    t = g[(g["sig"] == x) & (g["solo"] == solo)]["t"].to_numpy()
                    if len(t) < s.min_events:
                        continue
                    for o in SIGNALS:
                        acc.setdefault((x, solo, o), []).append(
                            np.nanmean(su.peri_event_grid(z[o], rec["t0"], s.fs, t, lags), 0))
        for k, v in acc.items():
            eta.setdefault(k, []).append((subj, np.mean(v, 0)))
    rows = [pd.DataFrame(dict(peak_sig=k[0], solo=k[1], trace_sig=k[2], subject=subj, lag_s=lags, value=y))
            for k, v in eta.items() for subj, y in v]
    return pd.concat(rows, ignore_index=True)


def _threshold_sweep(recs, roles, s):
    rows = []
    for thr in s.prom_sweep:
        for rec in recs:
            z = _tz(rec, roles)
            det = {x: detect_transients(z[x], s.fs, prominence=min(thr, s.partner_prom)) for x in SIGNALS}
            for x, o in (("da", "ne"), ("ne", "da")):
                big = det[x][det[x]["prominence"] >= thr]
                _, lag = su.nearest_partner(big["i"].to_numpy() / s.fs, det[o]["i"].to_numpy() / s.fs)
                rows.append(dict(thr=thr, subject=rec["subject_id"], session=rec["ses_idx"], sig=x,
                                 solo=np.mean(np.abs(lag) > s.match_win_s) if len(big) else np.nan,
                                 rate=len(big) / (int(np.sum(np.isfinite(z["da"]) & np.isfinite(z["ne"]))) / s.fs) * 60))
    animal = pd.DataFrame(rows).groupby(["thr", "subject", "sig"])[["solo", "rate"]].mean()
    return animal, animal.groupby(level=["thr", "sig"]).agg(["mean", "sem"])


LAG_BINS = np.arange(-1.55, 1.55 + 1e-9, 0.1)


def _lag_histograms(recs, paired, transients, s, rng):
    subjects = sorted({r["subject_id"] for r in recs})
    lag_hist, lag_null = [], []
    for subj in subjects:
        h_obs, h_null = [], []
        for rec in (r for r in recs if r["subject_id"] == subj):
            g_ = _rng_for(s, rng, rec, 1)
            g = paired[(paired["session"] == rec["ses_idx"]) & (paired["sig"] == "da")]
            h_obs.append(np.histogram(g["lag"], LAG_BINS)[0] / max(len(g), 1))
            ne_t = transients[(transients["session"] == rec["ses_idx"])
                              & (transients["sig"] == "ne")]["t"].to_numpy()
            dur = rec["n"] / s.fs
            shifted = shift_times(ne_t, (rec["t0"], rec["t0"] + dur),
                                  g_.uniform(s.tr_min_shift_s, dur - s.tr_min_shift_s))
            _, l0 = su.nearest_partner(g["t"].to_numpy(), shifted)
            h_null.append(np.histogram(l0, LAG_BINS)[0] / max(len(g), 1))
        lag_hist.append(np.mean(h_obs, 0))
        lag_null.append(np.mean(h_null, 0))
    return subjects, np.array(lag_hist), np.array(lag_null)


def _lag_summary(subjects, lag_hist, lag_null, s):
    centers = LAG_BINS[:-1] + 0.05
    excess = lag_hist - lag_null
    in_win = np.abs(centers) <= s.match_win_s
    pos = np.clip(excess[:, in_win], 0, None)
    return pd.DataFrame({"lag_centre_s": (pos * centers[in_win]).sum(1) / pos.sum(1),
                         "excess_matched": excess[:, in_win].sum(1)},
                        index=pd.Index(subjects, name="subject"))


def _amplitude_coupling(paired, s):
    mp = paired[(paired["sig"] == "da") & paired["matched"]]
    rows = []
    for (subj, ctx), g in mp.groupby(["subject", "context"]):
        rows.append(dict(subject=subj, context=ctx, n=len(g),
                         rho=stats.spearmanr(g["prominence"], g["partner_prom"])[0]
                         if len(g) >= s.min_amp_pairs else np.nan))
    long = pd.DataFrame(rows)
    rho = long.pivot(index="subject", columns="context", values="rho")
    rho = rho[[c for c in CONTEXTS if c in rho and rho[c].notna().any()]]
    n = long.pivot(index="subject", columns="context", values="n")
    return rho, n[[c for c in CONTEXTS if c in n]]


def _me_around(me_recs, roles, s):
    lags = _eta_lags(s)
    traces = {g: [] for g in GROUPS}
    rows = []
    for rec, me in me_recs:
        z = _tz(rec, roles)
        r = dict(subject=rec["subject_id"], session=rec["ses_idx"])
        for x, o in (("da", "ne"), ("ne", "da")):
            big = large_transients(z[x], z[o], rec["t0"], s)
            for partner in (True, False):
                t = big.loc[big["partner"] == partner, "t"].to_numpy()
                r[f"n {GROUP_LABEL[(x, partner)]}"] = len(t)
                if len(t) < s.min_events:
                    continue
                traces[(x, partner)].append(
                    (rec["subject_id"], np.nanmean(su.peri_event_grid(me, rec["t0"], s.fs, t, lags), 0)))
                r[GROUP_LABEL[(x, partner)]] = np.nanmean(su.window_mean_grid(me, rec["t0"], s.fs, t, *s.peak_win))
        rows.append(r)
    return pd.DataFrame(rows), traces


def _me_peaks(traces, s):
    lags = _eta_lags(s)
    in_win = (lags >= s.peak_win[0]) & (lags <= s.peak_win[1])
    rows, curves = [], []
    for g in GROUPS:
        if not traces[g]:
            continue
        subj, tr = zip(*traces[g])
        labels, avg = st.group_means(tr, subj)
        for a, x in zip(labels, avg):
            k = int(np.nanargmax(x[in_win]))
            rows.append(dict(subject=a, group=GROUP_LABEL[g], peak=x[in_win][k], peak_time=lags[in_win][k]))
            curves.append(pd.DataFrame(dict(group=GROUP_LABEL[g], subject=a, lag_s=lags, value=x)))
    long = pd.DataFrame(rows)
    cols = [GROUP_LABEL[g] for g in GROUPS]
    return (long.pivot(index="subject", columns="group", values="peak")[cols],
            long.pivot(index="subject", columns="group", values="peak_time")[cols],
            pd.concat(curves, ignore_index=True))


PEAK_COMPARISONS = (("NE solo", "DA solo"), ("NE with DA", "DA with NE"),
                    ("DA solo", "DA with NE"), ("NE solo", "NE with DA"))


def _row(section, measure, v):
    v = pd.Series(v, dtype=float)
    m, p, n = st.wilcoxon_animals(v)
    sem = v.std(ddof=1) / np.sqrt(v.notna().sum()) if v.notna().sum() > 1 else np.nan
    return dict(section=section, measure=measure, mean=m, sem=sem, p=p,
                animals_positive=f"{int((v > 0).sum())}/{n}")


def run_transients(s, table, usable, data_dir, me_root, log, n_jobs, cache_dir):
    sec = "transients"
    _count(log, sec, "session table", table["ses_idx"].nunique(), np.nan, table["subject_id"].nunique())
    kept, animals = pair_filter(table, s.pair_min_sessions)
    _count(log, sec, "same-side DA+NE pairs (session x side)", int(animals[["L", "R"]].sum().sum()),
           np.nan, len(animals))
    _count(log, sec, f"pair rule: one side per animal, >= {s.pair_min_sessions} sessions", len(kept),
           len(kept), kept["subject_id"].nunique())
    rd = _load(table, kept["ses_idx"], {r.ses_idx: [r.da, r.ne] for r in kept.itertuples()}, s,
               data_dir, me_root, usable, n_jobs, cache_dir)
    recs = [rd[x] for x in sorted(rd)]
    roles = {r.ses_idx: {"da": r.da, "ne": r.ne} for r in kept.itertuples()}
    me_recs = [(r, _me(r, s)) for r in recs if r["ses_idx"] in usable["bottom"]]
    _count(log, sec, "with usable bottom-camera ME (ME around transients)", len(me_recs), len(me_recs),
           len({r["subject_id"] for r, _ in me_recs}))
    rng = np.random.default_rng(s.seed)
    with warnings.catch_warnings():
        for msg in ("Mean of empty slice", "Sample size too small", "Exact p-value calculation",
                    "invalid value encountered"):
            warnings.filterwarnings("ignore", message=msg)
        transients, paired = compute_transients(recs, roles, s, rng)
        solo_sess = _session_table(paired)
        solo_animal = _animal_table(solo_sess)
        p = paired.assign(prom_bin=pd.cut(paired["prominence"], list(s.prom_bins), right=False))
        size_curve = p.groupby(["subject", "sig", "prom_bin"], observed=True)["solo"].mean().unstack("prom_bin")
        ctx = paired.groupby(["subject", "sig", "context"])["solo"].mean().unstack("context")
        eta = _peak_traces(recs, roles, paired, s)
        sweep_animal, sweep = _threshold_sweep(recs, roles, s)
        subjects, lag_hist, lag_null = _lag_histograms(recs, paired, transients, s, rng)
        lag = _lag_summary(subjects, lag_hist, lag_null, s)
        amp, amp_n = _amplitude_coupling(paired, s)
        me_sess, me_traces = _me_around(me_recs, roles, s)
        me_animal = st.animal_means(me_sess, [GROUP_LABEL[g] for g in GROUPS], by_session=False)
        me_animal["DA: solo − with NE"] = me_animal["DA solo"] - me_animal["DA with NE"]
        me_animal["NE: solo − with DA"] = me_animal["NE solo"] - me_animal["NE with DA"]
        peak, peak_time, me_curves = _me_peaks(me_traces, s)
        cmp_rows = []
        for x, y in PEAK_COMPARISONS:
            d = peak[x] - peak[y]
            m, pv, n = st.wilcoxon_animals(d)
            cmp_rows.append(dict(comparison=f"{x} − {y}", mean_diff=m, p=pv,
                                 animals_positive=f"{int((d > 0).sum())}/{n}"))
        a = solo_animal
        num = [_row("1", "large DA transients / min", a["rate_per_min_da"]),
               _row("1", "large NE transients / min", a["rate_per_min_ne"]),
               _row("1", "DA solo fraction", a["solo_frac_da"]), _row("1", "NE solo fraction", a["solo_frac_ne"]),
               _row("1", "DA shared fraction", a["shared_frac_da"]),
               _row("1", "NE shared fraction", a["shared_frac_ne"]),
               _row("1", "DA chance solo fraction", a["chance_solo_da"]),
               _row("1", "NE chance solo fraction", a["chance_solo_ne"]),
               _row("1", "DA → NE chance-corrected coupling", a["coupling_da"]),
               _row("1", "NE → DA chance-corrected coupling", a["coupling_ne"]),
               _row("3", "transient lag, centre of excess (s, + = NE later)", lag["lag_centre_s"])]
        num += [_row("3", f"matched-pair size ρ, {c}", amp[c]) for c in amp]
        num += [_row("4", f"ME −0.5 to +0.5 s, {c}", me_animal[c]) for c in me_animal]
        num += [_row("4", f"peak ME, {c}", peak[c]) for c in peak]
        num += [_row("4", f"time of peak ME, {c}", peak_time[c]) for c in peak_time]
        num += [_row("4", f"peak ME, {x} − {y}", peak[x] - peak[y]) for x, y in PEAK_COMPARISONS]
    for x in SIGNALS:
        d = transients[transients["sig"] == x]
        pp = paired[paired["sig"] == x]
        _count(log, sec, f"{x.upper()} peaks >= {s.partner_prom:g} z (partner level)", d["session"].nunique(),
               len(d), d["subject"].nunique())
        _count(log, sec, f"{x.upper()} large peaks >= {s.large_prom:g} z", pp["session"].nunique(), len(pp),
               pp["subject"].nunique())
        _count(log, sec, "  with a partner", np.nan, int(pp["matched"].sum()), np.nan)
        _count(log, sec, "  solo", np.nan, int(pp["solo"].sum()), np.nan)
    for g in GROUPS:
        col = f"n {GROUP_LABEL[g]}"
        if col in me_sess:
            ok = me_sess[col] >= s.min_events
            _count(log, sec, f"ME sessions with >= {s.min_events} '{GROUP_LABEL[g]}'", int(ok.sum()),
                   np.nan, me_sess.loc[ok, "subject"].nunique())
    for c in amp_n:
        ok = amp_n[c] >= s.min_amp_pairs
        _count(log, sec, f"size rho, {c}: animals with >= {s.min_amp_pairs} matched pairs", np.nan,
               np.nan, int(ok.sum()))
    centers = LAG_BINS[:-1] + 0.05
    lag_long = pd.concat([pd.DataFrame(dict(kind=k, subject=subj, lag_s=centers, value=y))
                          for k, arr in (("observed", lag_hist), ("shifted NE train", lag_null))
                          for subj, y in zip(subjects, arr)], ignore_index=True)
    return dict(tr_numbers=pd.DataFrame(num), tr_sessions=solo_sess, tr_animals=solo_animal.reset_index(),
                tr_per_animal_sessions=_per_animal(solo_sess),
                tr_solo_by_size=size_curve.reset_index().rename(columns=str),
                tr_solo_by_context_animal=ctx.reset_index(),
                tr_solo_by_context=ctx.groupby(level="sig").mean()[CONTEXTS].reset_index(),
                tr_threshold_sweep=sweep.reset_index().pipe(lambda d: d.set_axis(
                    ["_".join(map(str, c)).strip("_") for c in d.columns], axis=1)),
                tr_lag_by_animal=lag.reset_index(), tr_lag_hist=lag_long,
                tr_size_rho_by_animal=amp.reset_index(), tr_me_sessions=me_sess,
                tr_me_by_animal=me_animal.reset_index(), tr_me_peak_by_animal=peak.reset_index(),
                tr_me_peak_time_by_animal=peak_time.reset_index(), tr_me_peak_comparisons=pd.DataFrame(cmp_rows),
                tr_peak_traces=eta, tr_me_traces=me_curves, tr_large_transients=paired)


# ======================================================================================
# go-cue check (M-14)
# ======================================================================================
def _gocue_job(args):
    d, chans, regions, s = args
    rng = np.random.default_rng(cp.session_seed(s.seed, d["subject_id"], d["ses_idx"]))
    n = len(d["t"])
    shifts = su.circular_shifts(n, s.fs, s.n_shift, s.min_shift_s, rng)
    nocue = cp.cue_mask(d["trials"]["goCue_start_time_in_session"].to_numpy(), np.asarray(d["t"], float),
                        s.cue_pre_s, s.cue_post_s)
    masks = {"out": d["outside"], "out_nocue": d["outside"] & nocue, "nocue": nocue}
    rows, curves = [], []
    base = dict(ses_idx=d["ses_idx"], subject_id=d["subject_id"], frac_out=d["outside"].mean(),
                frac_out_nocue=masks["out_nocue"].mean(), frac_nocue=nocue.mean())
    for ch in chans:
        y = np.asarray(d["z"][ch], float)
        sb = dict(base, channel=ch, region=regions[ch], site=cfg.site_id(d["subject_id"], ch))
        for a in s.effector_traces:
            r, c = cp.pair_measures(y, np.asarray(d[a], float), s.fs, shifts, None, masks,
                                    maxlag_s=s.maxlag_s)
            for mk in masks:
                rows.append(dict(sb, trace=a, mask=mk, **{k: r[mk][k] for k in cp.MEASURES_R}))
                curves.append(dict(sb, trace=a, mask=mk, xc=np.asarray(c["xc"][mk], np.float32)))
    return rows, curves


def run_gocue(s, table, usable, data_dir, me_root, log, n_jobs, cache_dir):
    sec = "gocue_check"
    cams = [x for x in s.effector_traces if x != "lick"]
    sub = []
    sites, load_rows, chans = mt.effector_selection(table, usable, cams, list(s.site_regions), None, sub)
    for step, n, a in sub:
        _count(log, sec, step, n, np.nan, a)
    sessions = sorted(load_rows["ses_idx"].unique())
    rd = _load(table, sessions, load_rows.groupby("ses_idx")["channel"].agg(list).to_dict(), s, data_dir,
               me_root, usable, n_jobs, cache_dir)
    bout_kw = dict(gap_s=s.bout_gap_s, pad_s=s.bout_pad_s, guard_s=s.outside_guard_s)
    regions = {ch: cfg.region_of(ch) for chs in chans.values() for ch in chs}
    args = []
    for x in sessions:
        d = mt.traces_on_span(rd[x], tuple(cams), s.me_norm, s.lick_sigma_s, bout_kw, float32=s.effector_float32)
        args.append((d, [c for c in chans[x] if c in d["z"]], regions, s))
    if n_jobs and n_jobs > 1:
        from concurrent.futures import ProcessPoolExecutor
        with ProcessPoolExecutor(n_jobs) as ex:
            res = list(ex.map(_gocue_job, args))
    else:
        res = [_gocue_job(a) for a in args]
    rows = pd.DataFrame([x for r in res for x in r[0]])
    cur = [x for r in res for x in r[1]]
    _count(log, sec, "sessions analysed", rows["ses_idx"].nunique(), len(rows.drop_duplicates(["ses_idx", "channel"])),
           rows["subject_id"].nunique())
    cols = ["r0", "peak_r", "peak_lag", "peak_effect", "r0_effect"]
    an = rows.groupby(["region", "trace", "mask", "site", "subject_id"])[cols].mean().reset_index()
    an = an.groupby(["region", "trace", "mask", "subject_id"])[cols].mean().reset_index()
    summ = []
    for (rg, tr_, mk), g in an.groupby(["region", "trace", "mask"]):
        for col in ("r0", "peak_effect", "peak_r"):
            m, p, n = st.wilcoxon_animals(g[col])
            v = g[col].to_numpy(float)
            summ.append(dict(region=rg, trace=tr_, mask=mk, measure=col, mean=m,
                             sem=np.nanstd(v, ddof=1) / np.sqrt(np.isfinite(v).sum()), p=p,
                             mice_positive=f"{int((v > 0).sum())}/{n}", n_mice=n))
        summ.append(dict(region=rg, trace=tr_, mask=mk, measure="peak_lag (median of mice)",
                         mean=g["peak_lag"].median(), n_mice=len(g)))
    cdf = pd.DataFrame([{k: v for k, v in c.items() if k != "xc"} for c in cur])
    X = np.stack([c["xc"] for c in cur]).astype(float)
    lags = np.arange(-int(round(s.maxlag_s * s.fs)), int(round(s.maxlag_s * s.fs)) + 1) / s.fs
    crows = []
    for (rg, tr_, mk), g in cdf.groupby(["region", "trace", "mask"]):
        xc = X[g.index.to_numpy()]
        site = {si: np.nanmean(xc[(g["site"] == si).to_numpy()], 0) for si in g["site"].unique()}
        subj = g.drop_duplicates("site").set_index("site")["subject_id"]
        M = np.stack([np.nanmean([site[si] for si in subj[subj == m_].index], 0) for m_ in subj.unique()])
        m, sem, _ = st.mean_sem(M)
        crows.append(pd.DataFrame(dict(region=rg, trace=tr_, mask=mk, lag_s=lags, mean=m, sem=sem, n_mice=len(M))))
    return dict(cue_session_site=rows, cue_animal=an, cue_summary=pd.DataFrame(summ),
                cue_curves=pd.concat(crows, ignore_index=True))


# ======================================================================================
# run
# ======================================================================================
def run(settings=Settings(), data_dir=DATA_DIR, me_root=ME_ROOT, table_dir=None, sections=None,
        n_jobs=4, subjects=None, cache_dir=None):
    """Compute the supporting sections (default: all); a dict of tidy tables, no plotting.
    ``table_dir`` is not used in stage 2."""
    s = settings
    sections = list(SECTIONS) if sections is None else list(sections)
    table = session_table_from_asset(data_dir)
    if subjects is not None:
        table = table[table["subject_id"].astype(str).isin([str(x) for x in subjects])]
    usable = mt.usable_sessions(me_root)
    log, out = [], {}
    args = (s, table, usable, data_dir, me_root, log, n_jobs, cache_dir)
    if "opposite_hemisphere" in sections:
        out.update(run_opposite(*args))
    if "transients" in sections:
        out.update(run_transients(*args))
    if "gocue_check" in sections:
        out.update(run_gocue(*args))
    out["counts"] = pd.DataFrame(log)
    return out


# ======================================================================================
# plots
# ======================================================================================
def _ax(ax):
    if ax is None:
        _, ax = plt.subplots(figsize=(5, 4))
    ax.spines[["top", "right"]].set_visible(False)
    return ax


def _strip(ax, df, cols, labels, colors, ylabel, title=None, zero=True, connect=True):
    rng = np.random.default_rng(0)
    x = np.arange(len(cols))
    if connect:
        for _, row in df[list(cols)].iterrows():
            ax.plot(x, row.values, color="0.8", lw=0.8, zorder=1)
    for k, c in enumerate(cols):
        v = df[c].to_numpy(float)
        ax.scatter(x[k] + (rng.random(len(v)) - 0.5) * 0.15, v, s=18, color=colors[k], zorder=2, lw=0)
        m, p, _ = st.wilcoxon_animals(v)
        ax.plot([x[k] - 0.25, x[k] + 0.25], [m, m], color="k", lw=2, zorder=3)
        ax.text(x[k], 1.02, st.stars(p), transform=ax.get_xaxis_transform(), ha="center", fontsize=8)
    if zero:
        ax.axhline(0, color="0.5", lw=0.8, ls=":")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=30, ha="right", fontsize=8)
    ax.set_ylabel(ylabel)
    if title:
        ax.set_title(title, loc="left", pad=14, fontsize=9)


#: mouse colours of the opposite-hemisphere figure: none is DA blue, NE vermillion or rewarded orange
MOUSE_HUES = ["#009E73", "#CC79A7", "#000000", "#8C564B", "#999933", "#7F7F7F"]


def _mouse_colors(subjects):
    """``{subject: colour}`` from :data:`MOUSE_HUES`, in sorted subject order (same in every panel)."""
    return {m: MOUSE_HUES[k % len(MOUSE_HUES)] for k, m in enumerate(sorted(subjects))}


def plot_same_vs_opposite(t, ax=None, measure="DA×NE zero-lag r"):
    """Per mouse (thick) and session (thin): a measure with same-side vs opposite-side DA."""
    ax = _ax(ax)
    label, a, b = next(c for c in COMPARE if c[0] == measure)
    pa = t["opp_per_animal"].set_index("subject")
    ps = t["opp_per_session"]
    hue = _mouse_colors(ps["subject"].unique())
    for m in pa.index:
        g = ps[ps["subject"] == m][[a, b]].dropna()
        ax.plot(np.c_[np.zeros(len(g)), np.ones(len(g))].T, g.to_numpy().T, color=hue[m], lw=0.4, alpha=0.35)
        if np.isfinite(pa.loc[m, [a, b]].to_numpy(float)).all():
            ax.plot([0, 1], pa.loc[m, [a, b]], "-o", color=hue[m], lw=1.8, ms=5, label=f"{m} ({len(g)})")
    ax.set_xticks([0, 1], ["same", "opposite"])
    ax.set_xlim(-0.35, 1.35)
    ax.set_title(label, fontsize=9, loc="left")
    ax.axhline(0, color="0.7", lw=0.6)
    return ax


def plot_da_lr(t, ax=None):
    """DA_R × DA_L zero-lag r per session, by mouse."""
    ax = _ax(ax)
    ps = t["opp_per_session"]
    mice = sorted(ps["subject"].unique())
    hue = _mouse_colors(mice)
    for k, m in enumerate(mice):
        v = ps.loc[ps["subject"] == m, "r0|daR_daL"].dropna()
        ax.scatter(np.full(len(v), k) + (np.random.default_rng(k).random(len(v)) - .5) * .3, v, s=10, alpha=.6,
                   color=hue[m])
        ax.plot([k - .3, k + .3], [v.mean()] * 2, color="k", lw=2)
    ax.set_xticks(range(len(mice)), mice, rotation=40, fontsize=7)
    ax.set_title("DA_R × DA_L zero-lag r", fontsize=9, loc="left")
    return ax


def plot_rate(t, ax=None):
    """Large transients per minute per mouse."""
    ax = _ax(ax)
    _strip(ax, t["tr_animals"], ["rate_per_min_da", "rate_per_min_ne"], ["DA", "NE"],
           [SIG_COLOR["da"], SIG_COLOR["ne"]], "large transients / min", "rate", zero=False)
    return ax


def plot_fractions(t, ax=None):
    """Solo fraction and its chance level per mouse."""
    ax = _ax(ax)
    _strip(ax, t["tr_animals"], ["solo_frac_da", "chance_solo_da", "solo_frac_ne", "chance_solo_ne"],
           ["DA solo", "DA chance", "NE solo", "NE chance"],
           [SIG_COLOR["da"], NULL_COLOR, SIG_COLOR["ne"], NULL_COLOR], "fraction of large transients",
           "solo (no partner ≥ 1 z within ±0.5 s)", zero=False, connect=False)
    return ax


def plot_coupling(t, ax=None):
    """Chance-corrected coupling per mouse."""
    ax = _ax(ax)
    _strip(ax, t["tr_animals"], ["coupling_da", "coupling_ne"], ["DA → NE", "NE → DA"],
           [SIG_COLOR["da"], SIG_COLOR["ne"]], "(obs − chance) / (1 − chance)", "chance-corrected coupling")
    return ax


def plot_size_curve(t, ax=None):
    """Solo fraction by prominence bin, mean ± SEM over mice."""
    ax = _ax(ax)
    c = t["tr_solo_by_size"]
    bins = [x for x in c.columns if x not in ("subject", "sig")]
    for x in SIGNALS:
        m, sem, _ = st.mean_sem(c[c["sig"] == x][bins].to_numpy(float))
        ax.errorbar(np.arange(len(m)), m, sem, color=SIG_COLOR[x], marker="o", ms=4, capsize=2, label=x.upper())
    ax.set_xticks(range(len(bins)))
    ax.set_xticklabels(["2–2.5", "2.5–3", "3–4", "≥4"][:len(bins)])
    ax.set(xlabel="prominence (z)", ylabel="solo fraction")
    ax.set_title("solo fraction by size", loc="left", fontsize=9)
    ax.legend(fontsize=7)
    return ax


def plot_context(t, ax=None):
    """Solo fraction by task context (mean over mice)."""
    ax = _ax(ax)
    c = t["tr_solo_by_context"].set_index("sig")
    xx = np.arange(len(CONTEXTS))
    for k, x in enumerate(SIGNALS):
        ax.bar(xx + (k - 0.5) * 0.38, c.loc[x, CONTEXTS], width=0.36, color=SIG_COLOR[x], label=x.upper())
    ax.set_xticks(xx)
    ax.set_xticklabels(CONTEXTS, rotation=25, ha="right", fontsize=8)
    ax.set_ylabel("solo fraction")
    ax.set_title("solo fraction by task context", loc="left", fontsize=9)
    ax.legend(fontsize=7)
    return ax


def plot_peak_traces(t, ax=None, sig="ne"):
    """DA and NE around large peaks of ``sig``, with (solid) and without (dashed) a partner."""
    ax = _ax(ax)
    e = t["tr_peak_traces"]
    for solo, ls in ((False, "-"), (True, "--")):
        for o in SIGNALS:
            g = e[(e["peak_sig"] == sig) & (e["solo"] == solo) & (e["trace_sig"] == o)]
            an = g.pivot(index="subject", columns="lag_s", values="value")
            if an.empty:
                continue
            m, sem, _ = st.mean_sem(an.to_numpy())
            x = an.columns.to_numpy()
            ax.plot(x, m, color=SIG_COLOR[o], ls=ls, lw=1.2,
                    label=f"{o.upper()}, {'solo' if solo else 'with partner'}")
            ax.fill_between(x, m - sem, m + sem, color=SIG_COLOR[o], alpha=0.15, lw=0)
    ax.axvline(0, color="k", lw=0.5)
    ax.set(xlabel=f"time from large {sig.upper()} peak (s)", ylabel="z")
    ax.set_title(f"traces around large {sig.upper()} peaks", loc="left", fontsize=9)
    ax.legend(fontsize=6.5, frameon=False)
    return ax


def plot_lag(t, ax=None):
    """Nearest NE peak − large DA peak, observed vs a shifted NE train (mean ± SEM over mice)."""
    ax = _ax(ax)
    h = t["tr_lag_hist"]
    for kind, col in (("observed", "k"), ("shifted NE train", "0.6")):
        an = h[h["kind"] == kind].pivot(index="subject", columns="lag_s", values="value")
        m, sem, _ = st.mean_sem(an.to_numpy())
        x = an.columns.to_numpy()
        ax.plot(x, m, color=col, label=kind)
        ax.fill_between(x, m - sem, m + sem, color=col, alpha=0.2, lw=0)
    ax.axvline(0, color="k", lw=0.5, ls=":")
    ax.set(xlabel="nearest NE peak − DA peak (s)", ylabel="fraction of large DA transients")
    ax.set_title("transient lag (+ = NE later)", loc="left", fontsize=9)
    ax.legend(fontsize=7)
    return ax


def plot_amplitude(t, ax=None):
    """Spearman ρ of matched DA and NE prominence per mouse, by context."""
    ax = _ax(ax)
    amp = t["tr_size_rho_by_animal"].set_index("subject")
    _strip(ax, amp, list(amp.columns), list(amp.columns), [CONTEXT_COLOR[c] for c in amp.columns],
           "Spearman ρ, DA vs NE prominence", "matched-pair size, by context", connect=False)
    return ax


def plot_me_traces(t, ax=None, sig="ne"):
    """ME around large ``sig`` transients, with and without partner."""
    ax = _ax(ax)
    c = t["tr_me_traces"]
    for partner, ls in ((True, "-"), (False, "--")):
        an = c[c["group"] == GROUP_LABEL[(sig, partner)]].pivot(index="subject", columns="lag_s", values="value")
        m, sem, _ = st.mean_sem(an.to_numpy())
        x = an.columns.to_numpy()
        ax.plot(x, m, color=SIG_COLOR[sig], ls=ls, label=GROUP_LABEL[(sig, partner)])
        ax.fill_between(x, m - sem, m + sem, color=SIG_COLOR[sig], alpha=0.15, lw=0)
    ax.axvline(0, color="k", lw=0.5)
    ax.set(xlabel=f"time from large {sig.upper()} peak (s)", ylabel="ME (SD above session floor)")
    ax.set_title(f"ME around large {sig.upper()} transients", loc="left", fontsize=9)
    ax.legend(fontsize=7)
    return ax


def plot_me_strip(t, ax=None):
    """ME mean −0.5…+0.5 s per mouse and group."""
    ax = _ax(ax)
    cols = [GROUP_LABEL[g] for g in GROUPS]
    _strip(ax, t["tr_me_by_animal"], cols, cols, [SIG_COLOR["da"]] * 2 + [SIG_COLOR["ne"]] * 2,
           "ME, −0.5 to +0.5 s", "ME at transients", connect=False)
    return ax


def plot_gocue_xcorr(t, ax=None, region="latNAcc", trace="bottom", legend=False):
    """Masked cross-correlation outside lick bouts, with and without the cue periods."""
    ax = _ax(ax)
    c = t["cue_curves"]
    lab = {"out": "outside lick bouts", "out_nocue": "outside bouts and cue periods",
           "nocue": "outside cue periods"}
    n = 0
    for mk in ("out", "out_nocue", "nocue"):
        g = c[(c["region"] == region) & (c["trace"] == trace) & (c["mask"] == mk)]
        if g.empty:
            continue
        sty_ = CUE_MASK_STYLE[mk]
        ax.plot(g["lag_s"], g["mean"], color=sty_["color"], ls=sty_["ls"], lw=sty_["lw"], label=lab[mk])
        ax.fill_between(g["lag_s"], g["mean"] - g["sem"], g["mean"] + g["sem"], color=sty_["color"], alpha=0.15,
                        lw=0)
        n = int(g["n_mice"].iloc[0])
    ax.axhline(0, color="k", lw=0.5)
    ax.axvline(0, color="k", lw=0.5)
    sig = "DA" if region != "PL" else "NE"
    ax.set(xlabel="lag (s, + = signal later)", ylabel="r")
    tlab = {"lick": "lick rate", "wpad": "whisker pad", "side": "side whole frame",
            "bottom": "bottom whole frame"}
    ax.set_title(f"{sig} ({region}) × {tlab.get(trace, trace)} ({n} mice)"
                 + ("\n(outside cue periods only)" if trace == "lick" else ""),
                 loc="left", fontsize=9)
    if legend:
        ax.legend(fontsize=7, frameon=False, loc="upper left", bbox_to_anchor=(1.0, 1.0))
    return ax


def fig_opposite(t):
    fig = plt.figure(figsize=(15, 7.5))
    gs = GridSpec(2, 4, figure=fig, hspace=0.6, wspace=0.35)
    for k, m in enumerate(["DA×NE zero-lag r", "DA×NE coherence 0.02–2 Hz − null", "DA×NE task-residual r0",
                           "DA×ME zero-lag r", "DA×ME coherence 0.02–2 Hz − null", "task R² of DA"]):
        ax = plot_same_vs_opposite(t, fig.add_subplot(gs[k // 3, k % 3]), m)
        if k == 0:
            ax.legend(fontsize=6, frameon=False)
    plot_da_lr(t, fig.add_subplot(gs[0, 3]))
    fig.suptitle("Supporting, opposite hemisphere: DA from the NAc on the NE fiber's side (same) vs the "
                 "other NAc (opposite); thick = mouse, thin = sessions", x=0.01, ha="left")
    return fig


def fig_transients(t):
    fig = plt.figure(figsize=(17, 12))
    gs = GridSpec(3, 4, figure=fig, hspace=0.7, wspace=0.4)
    plot_rate(t, fig.add_subplot(gs[0, 0]))
    plot_fractions(t, fig.add_subplot(gs[0, 1]))
    plot_coupling(t, fig.add_subplot(gs[0, 2]))
    plot_size_curve(t, fig.add_subplot(gs[0, 3]))
    plot_context(t, fig.add_subplot(gs[1, 0]))
    plot_peak_traces(t, fig.add_subplot(gs[1, 1]), "da")
    plot_peak_traces(t, fig.add_subplot(gs[1, 2]), "ne")
    plot_lag(t, fig.add_subplot(gs[1, 3]))
    plot_amplitude(t, fig.add_subplot(gs[2, 0]))
    plot_me_traces(t, fig.add_subplot(gs[2, 1]), "da")
    plot_me_traces(t, fig.add_subplot(gs[2, 2]), "ne")
    plot_me_strip(t, fig.add_subplot(gs[2, 3]))
    n = t["tr_sessions"]
    fig.suptitle(f"Supporting, transients: large (≥ 2 z) DA and NE transients with and without a partner "
                 f"({n['session'].nunique()} sessions, {n['subject'].nunique()} mice; points = mice)",
                 x=0.01, ha="left")
    return fig


def fig_gocue(t):
    fig = plt.figure(figsize=(18, 7))
    gs = GridSpec(2, 4, figure=fig, hspace=0.6, wspace=0.35, right=0.84)
    for i, rg in enumerate(("latNAcc", "PL")):
        for j, tr_ in enumerate(("lick", "wpad", "side", "bottom")):
            plot_gocue_xcorr(t, fig.add_subplot(gs[i, j]), rg, tr_, legend=(i == 0 and j == 3))
    fig.suptitle("Supporting, go-cue check: masked cross-correlation outside lick bouts, with and without "
                 "the cue periods (go cue −0.5 to +3 s); mean ± SEM over mice. Lick rate is 0 outside bouts, so "
                 "only its 'outside cue periods' curve exists", x=0.01, ha="left")
    return fig


FIGURES = (("supp_opposite_hemisphere", fig_opposite, "opp_per_animal"),
           ("supp_transients", fig_transients, "tr_animals"),
           ("supp_gocue_check", fig_gocue, "cue_curves"))


def main(out_dir=OUT_DIR, data_dir=DATA_DIR, me_root=ME_ROOT, settings=Settings(), sections=None,
         n_jobs=4, subjects=None, cache_dir=None, name=NAME, verbose=True):
    """Run, then write ``<out_dir>/<name>/``: tables, PNG figures and ``settings.json``."""
    matplotlib.use("Agg")
    t0 = time.time()
    d = os.path.join(out_dir, name)
    os.makedirs(d, exist_ok=True)
    t = run(settings, data_dir, me_root, sections=sections, n_jobs=n_jobs, subjects=subjects,
            cache_dir=cache_dir)
    for k, v in t.items():
        if k in ("tr_large_transients", "cue_session_site", "tr_peak_traces"):
            v.to_parquet(os.path.join(d, f"{k}.parquet"))
        else:
            v.to_csv(os.path.join(d, f"{k}.csv"), index=False)
    for fname, fn, need in FIGURES:
        if need in t:
            fig = fn(t)
            fig.savefig(os.path.join(d, f"{fname}.png"), dpi=150, bbox_inches="tight")
            plt.close(fig)
    with open(os.path.join(d, "settings.json"), "w") as fh:  # identical between runs of the same settings
        json.dump(dict(settings={k: (list(v) if isinstance(v, tuple) else v)
                                 for k, v in dataclasses.asdict(settings).items()},
                       sections=sections or list(SECTIONS), section_status=SECTIONS,
                       data_dir=data_dir, me_root=me_root),
                  fh, indent=1, default=str)
    with open(os.path.join(d, "run_info.json"), "w") as fh:
        json.dump(dict(run_seconds=round(time.time() - t0), n_jobs=n_jobs,
                       finished=time.strftime("%Y-%m-%d %H:%M:%S")), fh, indent=1)
    if verbose:
        print(t["counts"].to_string(index=False))
        print(f"wrote {d} in {time.time() - t0:.0f} s")
    return t


# --------------------------------------------------------------------------------------
# script entry point
#
# Usage. Run from ``code/dane/`` (``code/`` upstream), as a module.
#
# From the command line:
#
#     python -m analysis.signal_relations_supp                                # all, defaults
#     python -m analysis.signal_relations_supp --subjects 800886 815334       # a subset of mice
#     python -m analysis.signal_relations_supp --regions latNAcc PL           # go-cue check rows
#     python -m analysis.signal_relations_supp --sections transients          # one section
#     python -m analysis.signal_relations_supp --legacy                       # M-5 / M-17 / M-14
#     python -m analysis.signal_relations_supp --out-dir OUT --n-jobs 4 --cache-dir CACHE
#
# From Python or a notebook:
#
#     from analysis import signal_relations_supp as sp
#     sp.main()                                                   # everything
#     sp.main(subjects=["815334"], sections=["opposite_hemisphere"])
#     sp.main(settings=sp.LEGACY, name="signal_relations/supp_legacy")
#     t = sp.run(sections=["gocue_check"])                        # tables only
#
# ``subjects``: subject ids (default all). ``regions`` (``Settings.site_regions``: PL, latNAcc,
# medNAcc) restricts the go-cue check's site rule; the opposite-hemisphere section is fixed to
# latNAcc DA on both sides + PL NE, transients to the pair rule. ``sections``:
# opposite_hemisphere, transients, gocue_check (all supporting). Outputs go to
# ``<out_dir>/<name>/`` (default /root/capsule/scratch/dane/reorg/signal_relations/supp/):
# opp_*.csv, tr_*.csv (+ tr_large_transients.parquet, tr_peak_traces.parquet), cue_*.csv
# (+ cue_session_site.parquet), counts.csv; supp_opposite_hemisphere.png, supp_transients.png,
# supp_gocue_check.png; settings.json; run_info.json (run time).
#
# Importing this module defines functions only; nothing below runs.
# --------------------------------------------------------------------------------------
if __name__ == "__main__":
    p = argparse.ArgumentParser(description=main.__doc__.split("\n")[0])
    p.add_argument("--data-dir", default=DATA_DIR)
    p.add_argument("--me-root", default=ME_ROOT)
    p.add_argument("--out-dir", default=OUT_DIR)
    p.add_argument("--subjects", nargs="+")
    p.add_argument("--regions", nargs="+", choices=list(cfg.REGION_ORDER))
    p.add_argument("--sections", nargs="+", choices=list(SECTIONS))
    p.add_argument("--legacy", action="store_true")
    p.add_argument("--n-jobs", type=int, default=4)
    p.add_argument("--cache-dir", default=None)
    p.add_argument("--name", default=NAME)
    a = p.parse_args()
    st_ = LEGACY if a.legacy else Settings()
    if a.regions:
        st_ = dataclasses.replace(st_, site_regions=tuple(a.regions))
    main(a.out_dir, a.data_dir, a.me_root, st_, a.sections, a.n_jobs, a.subjects, a.cache_dir, a.name)
