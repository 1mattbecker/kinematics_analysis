"""
Stage 2: how do DA, NE and movement relate, and through which movement?

Entry point of stage 2 of ``docs/dane_consolidation.md``. Results: ``docs/dane_results/
stage2_signal_relations.md``. Supporting sections (opposite hemisphere, transients, the go-cue
check) are in :mod:`analysis.signal_relations_supp`.

Sections
--------
``correlation`` (primary)
    Zero-lag Pearson r and coherence of DA–NE, DA–ME, NE–ME and each signal with lick rate, for
    all time and separately inside and outside lick bouts (coherence: all time only; a Welch
    segment of 51 s does not fit between bouts). Each session's r against circular shifts of one
    trace. DA–NE on the pair rule; DA and NE against movement on the site rule (sessions with a
    usable bottom camera count). From M-4 (``signal_correlation``) and M-14 §2.
``effectors`` (primary)
    Which movement each signal follows (M-14 §1–2): lick rate, bottom camera, side camera,
    whisker pad. The traces among themselves (r inside / outside bouts, level and variance) and
    DA and NE against each trace, on identical rows: the site rule counting sessions where all
    three camera traces are usable.
``side_camera`` (sensitivity)
    The side camera's whole frame in place of the bottom camera, on the ``effectors`` rows.
``peak_r`` (sensitivity)
    Peak r and its lag (M-4's measures) next to zero-lag r. Peak r is the largest |r| within
    ±3 s with its sign; it flips sign in sessions with weak coupling, and peak lags are not
    interpretable (the FIP traces carry a 3 Hz zero-phase filter; indicator kinetics differ).

M-14 §3 (unique variance of each trace in a lagged regression) belongs to stage 3 and is not
here: ``docs/dane_ports/m14_effectors_raw.py`` (``cv_r2_models``, ``_models``, section 3 of
``_analyse``).

Signals: DA (``latNAcc``, also ``medNAcc`` on the site rule) and NE (``PL``) are the asset's
``data`` column (dF/F) z-scored over the grid; ME on ``floor_sd`` (SDs above the session's 1st
percentile); lick rate in Hz. Averaging: session -> site -> mouse; Wilcoxon over mice.

``Settings()`` holds the agreed defaults; ``LEGACY`` reproduces the old modules (M-4 for
``correlation``; ``effectors`` is M-14 under both, apart from M-14's float32 cache).
"""

import argparse
import dataclasses
import json
import os
import time
import warnings
from dataclasses import dataclass
from typing import Optional, Tuple

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.gridspec import GridSpec

from shared import fip_sessions as fsn
from shared import movement_kernel as mk
from shared import paths as _paths
from shared import config as cfg
from shared import coupling as cp
from shared import movement_traces as mt
from shared import signal as su
from shared import stats as st
from shared import style as sty
from shared import trial_table as s4
from shared.pairs import pair_filter
from shared.selection import session_table_from_asset
from shared.sites import select_sites_with_me

__all__ = ["Settings", "LEGACY", "SECTIONS", "run", "main", "plot_example", "plot_r0",
           "plot_coherence", "plot_coherence_bands", "plot_movement_pairs", "plot_signal_traces",
           "plot_in_out", "plot_side_vs_bottom", "plot_peak_vs_r0", "plot_xcorr"]

SECTIONS = {"correlation": "primary", "effectors": "primary", "side_camera": "sensitivity",
            "peak_r": "sensitivity"}

DATA_DIR = "/root/capsule/data/DANE_bilateral"
ME_ROOT = "/root/capsule/data/fip_motion_energy_aligned"
OUT_DIR = _paths.REORG
NAME = "signal_relations"


@dataclass(frozen=True)
class Settings:
    """Every analytic choice of stage 2 (defaults agreed 2026-12-10, README "Agreed defaults")."""
    #: grid rate, Hz, and the z-score window (``"stored"`` rows, or (pre, post) s around cues)
    fs: float = 20.0
    window: object = "stored"
    #: which channels set a session's stored-rows grid: "all" recorded (one grid per session,
    #: whatever the section) or "selected" (only the section's channels, as M-4 / M-5 / M-17)
    grid_channels: str = "all"
    #: ME scale and camera of the default ME trace (``shared.movement_traces.CAMERAS`` key)
    me_norm: str = "floor_sd"
    me_trace: str = "bottom"
    #: grid not covered by ME: "crop" to the ME span (M-14) or "fill" with the mean (M-4)
    me_gaps: str = "crop"
    #: rows for DA and NE against movement: "site" (site rule, one signal) or "pair" (M-4)
    movement_selection: str = "site"
    site_regions: Tuple[str, ...] = ("latNAcc", "medNAcc", "PL")
    #: sessions a site needs (None: ``cfg.MIN_SESSIONS``) / a pair-rule animal needs
    min_sessions: Optional[int] = None
    pair_min_sessions: int = 3
    #: pairs against movement (``PAIR_AB`` keys); DA–NE is always run on the pair rule
    movement_pairs: Tuple[str, ...] = ("da_me", "ne_me", "da_lick", "ne_lick", "me_lick")
    #: masks: all time, inside lick bouts, outside (> guard from any bout)
    masks: Tuple[str, ...] = ("all", "in", "out")
    #: cross-correlation lags, shift null
    maxlag_s: float = 3.0
    n_shift: int = 200
    min_shift_s: float = 60.0
    #: coherence: Welch segment, tested band, named bands ([lo, hi)), implementation
    coherence: bool = True
    coh_nperseg: int = 1024
    coh_band_hz: Tuple[float, float] = (0.02, 2.0)
    coh_bands: Tuple = (("0.02–0.1 Hz", (1 / 51.2, 0.1)), ("0.1–0.5 Hz", (0.1, 0.5)),
                        ("0.5–2 Hz", (0.5, 2.0)))
    coh_method: str = "fft"
    #: random shifts: "session" (one generator per session, seeded by session; M-14) or "serial"
    #: (one generator in M-4's order, so a session's null depends on the selection)
    rng_scheme: str = "session"
    seed: int = 0
    #: measures compared pair against pair (Wilcoxon over mice)
    compare_measures: Tuple[str, ...] = ("r0", "coh_effect")
    #: lick rate smoothing and lick bouts (M-14)
    lick_sigma_s: float = 0.0          #: must be 0 (review L-1: until 2026-12-19 a Gaussian SD 0.1 s, all licks)
    #: correlation section only (Fig 2d; Decision 1, Matt 2026-12-21): the ZERO-LAG r with licking (r0, r0_effect,
    #: r0_null_sd, p_r0 of every signal x lick pair, every mask) uses a lick trace that is a Gaussian of this SD (s,
    #: unit area, licks/s) centred on each kept lick time (``shared.trial_table.kept_licks``, as the L-1 rate) and
    #: summed, evaluated at the grid sample times: one step, no binning first. Symmetric, so for zero-lag r only;
    #: the peak / lag measures, cross-correlation curves and coherence keep the L-1 rate
    #: (``shared.movement_kernel.lick_rate``), whose r0 is kept beside it as ``r0_binrate``. Replaces the
    #: checker-3 test setting ``corr_lick_sigma_s`` (bin, then smooth), removed 2026-12-21.
    corr_lick_sd_s: float = 0.1
    #: the Gaussian is cut at this many SDs from each lick (contributions beyond are 0)
    corr_lick_truncate_sd: float = 5.0
    bout_gap_s: float = 0.7
    bout_pad_s: float = 0.025
    outside_guard_s: float = 0.5
    #: effectors: traces compared, the sensitivity camera, M-14's float32 storage
    effector_traces: Tuple[str, ...] = ("lick", "wpad", "side", "bottom")
    sensitivity_trace: str = "side"
    effector_float32: bool = False
    #: example session for the trace figure
    example_session: str = "800886_2025-09-03"
    example_window_s: float = 90.0


#: M-4 (``signal_correlation``) for ``correlation``; M-14 for ``effectors``
LEGACY = Settings(grid_channels="selected", me_gaps="fill", movement_selection="pair",
                  movement_pairs=("ne_da", "da_me", "ne_me"), masks=("all",), coh_method="scipy",
                  rng_scheme="serial", compare_measures=("peak_r", "coh_effect"),
                  effector_float32=True)

#: (a, b) of each pair: + lag = a later than b
PAIR_AB = {"ne_da": ("ne", "da"), "da_me": ("da", "me"), "ne_me": ("ne", "me"),
           "da_lick": ("da", "lick"), "ne_lick": ("ne", "lick"), "me_lick": ("me", "lick")}
PAIR_LABEL = {"ne_da": "DA–NE", "da_me": "DA–ME", "ne_me": "NE–ME", "da_lick": "DA–lick rate",
              "ne_lick": "NE–lick rate", "me_lick": "ME–lick rate"}
MASK_LABEL = {"all": "all time", "in": "inside lick bouts", "out": "outside lick bouts"}
DA_REGIONS = ("latNAcc", "medNAcc")
TRACE_LABEL = {"lick": "lick rate", "wpad": "whisker pad (side)", "side": "side whole frame",
               "bottom": "bottom whole frame"}
SIG_COLOR = {"da": sty.region_color["latNAcc"], "ne": sty.region_color["PL"], "me": "0.3",
             "lick": "#009E73"}
#: movement traces: bottom frame = the ME colour, side frame mid grey (as stage 1's side camera), lick rate green,
#: whisker pad pink. Each colour has one meaning across the stage 2 figures.
TRACE_COLOR = {"lick": SIG_COLOR["lick"], "wpad": "#CC79A7", "side": "0.6", "bottom": SIG_COLOR["me"]}
#: pairs: colours that are not a signal colour (DA blue, NE vermillion, ME dark grey, lick green) or a trace colour
PAIR_COLOR = {"ne_da": "k", "da_me": "#999933", "ne_me": "#AA4499",
              "da_lick": "#CCBB44", "ne_lick": "#8C510A", "me_lick": "#882255"}
#: masks by grey level and fill: all time filled dark, inside lick bouts filled mid grey, outside open mid grey
MASK_STYLE = {"all": dict(color="0.1"), "in": dict(color="0.55"),
              "out": dict(facecolor="none", edgecolor="0.55", linewidths=0.8)}
FLIP_COLOR = "k"      #: peak r of opposite sign to zero-lag r (others light grey)
NULL_COLOR = "#9b9b9b"
SUMMARY_MEASURES = [("r0", "p_r0"), ("r0_binrate", None), ("r0_effect", "p_r0"), ("peak_r", "p_peak"),
                    ("peak_lag", None), ("peak_effect", "p_peak")]
COH_SUMMARY = [("coh_band", "p_coh"), ("coh_effect", "p_coh")]


# --------------------------------------------------------------------------------------
# small helpers
# --------------------------------------------------------------------------------------
def _bands(s):
    return dict(s.coh_bands)


def _signal_of(region):
    return "da" if region in DA_REGIONS else "ne"


def _count(log, section, step, sessions, units, mice):
    log.append(dict(section=section, step=step, sessions=sessions, units=units, mice=mice))


def _map(fn, args, n_jobs):
    if n_jobs and n_jobs > 1 and len(args) > 1:
        from concurrent.futures import ProcessPoolExecutor
        with ProcessPoolExecutor(n_jobs) as ex:
            return list(ex.map(fn, args))
    return [fn(a) for a in args]


def _shifts(n, s, rng):
    return su.circular_shifts(n, s.fs, s.n_shift, s.min_shift_s, rng)


class _Loader:
    """Reads each session once per channel set (one set per session with ``grid_channels="all"``)
    with every usable camera trace binned on its grid."""

    def __init__(self, table, data_dir, me_root, s, usable, n_jobs, cache_dir):
        self.table, self.data_dir, self.me_root, self.s = table, data_dir, me_root, s
        self.usable, self.n_jobs, self.cache_dir = usable, n_jobs, cache_dir
        self.recs = {}

    def get(self, sessions, channels=None):
        if self.s.grid_channels == "all":
            channels = None
        rows = mt.session_rows(self.table, sessions, channels)
        keys = {ses: (ses, tuple(sorted(g["channel"]))) for ses, g in rows.groupby("ses_idx")}
        todo = [ses for ses, k in keys.items() if k not in self.recs]
        if todo:
            names = {ses: tuple(n for n in ("bottom", "side", "wpad") if ses in self.usable[n])
                     for ses in todo}
            got = mt.load_records(rows[rows["ses_idx"].isin(todo)], self.data_dir, self.me_root,
                                  names, self.s.fs, self.s.window, self.n_jobs, self.cache_dir)
            for ses, rec in got.items():
                self.recs[keys[ses]] = rec
        return {ses: self.recs[k] for ses, k in keys.items() if k in self.recs}


# --------------------------------------------------------------------------------------
# selection
# --------------------------------------------------------------------------------------
def select_pairs(table, s, log, section):
    """Pair rule (``shared.pairs.pair_filter``): same-side latNAcc DA + PL NE, one side per
    animal, >= ``pair_min_sessions``."""
    _count(log, section, "session table", table["ses_idx"].nunique(), np.nan,
           table["subject_id"].nunique())
    kept, animals = pair_filter(table, s.pair_min_sessions)
    _count(log, section, "same-side DA+NE pairs (session x side)", int(animals[["L", "R"]].sum().sum()),
           np.nan, len(animals))
    for subj, r in animals[~animals["kept"]].iterrows():
        _count(log, section, f"  dropped animal {subj}: {r['n_used']} sessions on side "
               f"{r['side_used']}", int(r["n_used"]), np.nan, 1)
    _count(log, section, f"pair rule: one side per animal, >= {s.pair_min_sessions} sessions",
           len(kept), len(kept), kept["subject_id"].nunique())
    return kept, animals


def select_sites(table, me_ok, s, log, section, label):
    """Site rule (``shared.sites.select_sites_with_me``) counting only sessions in ``me_ok``."""
    sub = []
    sites, load_rows, chans = select_sites_with_me(table, me_ok, regions=list(s.site_regions),
                                                   min_sessions=s.min_sessions, log=sub)
    for step, n, a in sub:
        _count(log, section, f"{label}: {step}", n, np.nan, a)
    return sites, load_rows, chans


# --------------------------------------------------------------------------------------
# per session (runs in worker processes)
# --------------------------------------------------------------------------------------
def lick_gauss(licks, t, sd_s=0.1, truncate_sd=5.0):
    """Lick trace for zero-lag correlations (Decision 1, Matt 2026-12-21): the sum over ``licks`` (s) of a Gaussian
    of SD ``sd_s`` with unit area (so the unit is licks/s) centred on each lick, evaluated at the times ``t`` (a
    uniform grid), cut at ``truncate_sd`` SDs. One step: licks are not binned first. Symmetric (acausal), so it is
    used only for zero-lag r."""
    t = np.asarray(t, float)
    out = np.zeros(len(t))
    licks = np.asarray(licks, float)
    if not len(t) or not len(licks):
        return out
    fs = (len(t) - 1) / (t[-1] - t[0]) if len(t) > 1 else 1.0
    half = int(np.ceil(truncate_sd * sd_s * fs)) + 1
    j0 = np.round((licks - t[0]) * fs).astype(np.int64)
    off = np.arange(-half, half + 1)
    j = j0[:, None] + off[None, :]
    ok = (j >= 0) & (j < len(t))
    jc = np.clip(j, 0, len(t) - 1)
    d = t[jc] - licks[:, None]
    w = np.exp(-0.5 * (d / sd_s) ** 2) / (sd_s * np.sqrt(2 * np.pi))
    w[~ok | (np.abs(d) > truncate_sd * sd_s)] = 0.0
    np.add.at(out, jc.ravel(), w.ravel())
    return out


def _bundle(rec, s, with_me, corr=False):
    """Traces of one session for ``correlation``: z (per channel), ``me``, ``lick``, masks, on
    the stored span of the grid or (``me_gaps="crop"`` with ME) on the ME span inside it (2026-12-21: the grid's lead
    before the stored photometry is never part of the bundle). ``corr``: the correlation section's bundle, which adds
    ``lick_r0`` (:func:`lick_gauss` on the kept licks, for the zero-lag r with licking; Decision 1)."""
    bout_kw = dict(gap_s=s.bout_gap_s, pad_s=s.bout_pad_s, guard_s=s.outside_guard_s)
    if with_me and s.me_gaps == "crop":
        d = mt.traces_on_span(rec, (s.me_trace,), s.me_norm, s.lick_sigma_s, bout_kw)
        out = dict(z=d["z"], me=d[s.me_trace], lick=d["lick"],
                   inside=d["inside"], outside=d["outside"], n=d["n_used"], t=d["t"])
    else:
        sl = fsn.stored_slice(rec)
        t = (rec["t0"] + np.arange(rec["n"]) / s.fs)[sl]
        inside, outside, _ = cp.bout_masks(rec["licks"], t, **bout_kw)
        if s.lick_sigma_s:
            raise ValueError("lick_sigma_s: acausal lick smoothing was removed (review L-1); use 0")
        lick = mk.lick_rate(rec, fs=s.fs)[0][sl]                        # the one lick rate (review L-1)
        out = dict(z={c: np.asarray(v)[sl] for c, v in rec["z"].items()}, lick=lick,
                   inside=inside, outside=outside, n=len(t), t=t)
        if with_me:
            out["me"] = mt.me_filled(rec, s.me_trace, s.me_norm)[sl]
    if corr:
        kept = s4.kept_licks(np.asarray(rec["licks"], float), rec["trials"], mk.LICK_REFRACTORY_S, True)
        out["lick_r0"] = lick_gauss(kept, out["t"], s.corr_lick_sd_s, s.corr_lick_truncate_sd)
    return out


#: the zero-lag measures a lick pair takes from :func:`lick_gauss` (Decision 1); the rest keep the L-1 rate
R0_MEASURES = ("r0", "r0_null_sd", "r0_effect", "p_r0")


def _corr_job(args):
    """All units and pairs of one session. ``units``: (meta, {sig: trace key}, [(pair, xc
    shifts, coh shifts, coh_ab)])."""
    b, units, s = args
    masks = {"all": None, "in": b["inside"], "out": b["outside"]}
    masks = {m: masks[m] for m in s.masks}
    rows, curves, f = [], [], None
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="Mean of empty slice")
        warnings.filterwarnings("ignore", message="invalid value encountered")
        for meta, sig, jobs in units:
            tr = {k: (b["z"][v] if k in ("da", "ne") else b[k]) for k, v in sig.items()}
            for pair, xs, cs, coh_ab in jobs:
                a_, b_ = PAIR_AB[pair]
                cab = None if coh_ab is None else (tr[coh_ab[0]], tr[coh_ab[1]])
                r, c = cp.pair_measures(np.asarray(tr[a_], float), np.asarray(tr[b_], float),
                                        s.fs, xs, cs if s.coherence else None, masks, cab,
                                        s.maxlag_s, s.coh_nperseg, s.coh_band_hz, _bands(s),
                                        s.coh_method)
                if "lick" in (a_, b_) and "lick_r0" in b:
                    # Decision 1: zero-lag r with the direct Gaussian lick trace (same shifts, same masks); the
                    # L-1 rate's r0 is kept as r0_binrate, its peak / lag / curves / coherence stay as they are
                    ga = b["lick_r0"] if a_ == "lick" else np.asarray(tr[a_], float)
                    gb = b["lick_r0"] if b_ == "lick" else np.asarray(tr[b_], float)
                    rg, _ = cp.pair_measures(ga, gb, s.fs, xs, None, masks, None, s.maxlag_s)
                    for m in masks:
                        r[m]["r0_binrate"] = r[m]["r0"]
                        r[m].update({k: rg[m][k] for k in R0_MEASURES})
                for m in masks:
                    rows.append(dict(meta, pair=pair, mask=m, **r[m]))
                    curves.append(dict(meta, pair=pair, mask=m, xc=c["xc"][m],
                                       xc_null=c["xc_null"][m],
                                       coh=c.get("coh") if m == "all" else None,
                                       coh_null=c.get("coh_null") if m == "all" else None))
                if "f" in c:
                    f = c["f"]
    return rows, curves, (f if s.coherence and rows else None)


# --------------------------------------------------------------------------------------
# section: correlation
# --------------------------------------------------------------------------------------
def _correlation_jobs(s, loader, table, usable, log, subjects):
    """Builds the per-session jobs of both row sets in the order a serial generator draws."""
    sec = "correlation"
    kept, animals = select_pairs(table, s, log, sec)
    pair_ch = {r.ses_idx: [r.da, r.ne] for r in kept.itertuples()}
    recs = loader.get(kept["ses_idx"], pair_ch)
    _count(log, sec, "DA–NE: pair sessions read", len(recs), len(recs),
           len({r["subject_id"] for r in recs.values()}))
    roles = {r.ses_idx: (r.da, r.ne, r.side) for r in kept.itertuples()}

    # movement rows
    me_ok = usable[s.me_trace]
    if s.movement_selection == "pair":
        mov_sessions = [x for x in sorted(recs) if x in me_ok]
        dropped = len(recs) - len(mov_sessions)
        _count(log, sec, f"movement: pair sessions without usable {s.me_trace} ME", dropped,
               np.nan, np.nan)
        mov_units = {x: [("pair", {"da": roles[x][0], "ne": roles[x][1]})] for x in mov_sessions}
        mov_recs = recs
    else:
        sites, load_rows, chans = select_sites(table, me_ok, s, log, sec, "movement")
        mov_sessions = sorted(chans)
        mov_recs = loader.get(mov_sessions, load_rows.groupby("ses_idx")["channel"].agg(list).to_dict())
        mov_units = {}
        for x in mov_sessions:
            got = [c for c in chans[x] if c in mov_recs[x]["z"]]
            mov_units[x] = [(c, {_signal_of(cfg.region_of(c)): c}) for c in got]
    _count(log, sec, f"movement: sessions with usable {s.me_trace} ME", len(mov_sessions),
           sum(len(v) for v in mov_units.values()),
           len({mov_recs[x]["subject_id"] for x in mov_sessions}))

    rng = np.random.default_rng(s.seed) if s.rng_scheme == "serial" else None
    jobs = []
    # DA–NE on every pair session (M-4 section 1: xcorr (ne, da), coherence (da, ne))
    for x in sorted(recs):
        rec = recs[x]
        b = _bundle(rec, s, with_me=False, corr=True)
        g = rng if rng is not None else np.random.default_rng(cp.session_seed(s.seed, rec["subject_id"], x))
        xs, cs = _shifts(b["n"], s, g), _shifts(b["n"], s, g)
        da, ne, side = roles[x]
        meta = dict(set="dane", session=x, subject=rec["subject_id"], site=f"{rec['subject_id']}|{side}",
                    channel=f"{da}+{ne}", region="pair")
        jobs.append((b, [(meta, {"da": da, "ne": ne}, [("ne_da", xs, cs, ("da", "ne"))])], s))
    # against movement
    for x in mov_sessions:
        rec = mov_recs[x]
        b = _bundle(rec, s, with_me=True, corr=True)
        g = rng if rng is not None else np.random.default_rng(cp.session_seed(s.seed, rec["subject_id"], x))
        shared_xs = shared_cs = None
        if rng is None:
            shared_xs, shared_cs = _shifts(b["n"], s, g), _shifts(b["n"], s, g)
        units = []
        for unit, sig in mov_units[x]:
            pairs = [p for p in s.movement_pairs if p != "me_lick"
                     and set(PAIR_AB[p]) - {"me", "lick"} <= set(sig)]
            plist = []
            for p in pairs:
                if rng is not None:
                    plist.append((p, _shifts(b["n"], s, g), _shifts(b["n"], s, g), None))
                else:
                    plist.append((p, shared_xs, shared_cs, None))
            if unit == "pair":
                da, ne, side = roles[x]
                meta = dict(set="movement", session=x, subject=rec["subject_id"],
                            site=f"{rec['subject_id']}|{side}", channel=f"{da}+{ne}", region="pair")
            else:
                meta = dict(set="movement", session=x, subject=rec["subject_id"],
                            site=cfg.site_id(rec["subject_id"], unit), channel=unit,
                            region=cfg.region_of(unit))
            units.append((meta, dict(sig, me="me", lick="lick"), plist))
        if "me_lick" in s.movement_pairs:
            xs = _shifts(b["n"], s, g) if rng is not None else shared_xs
            cs = _shifts(b["n"], s, g) if rng is not None else shared_cs
            meta = dict(set="movement", session=x, subject=rec["subject_id"],
                        site=f"{rec['subject_id']}|ME", channel="ME", region="ME")
            units.append((meta, {"me": "me", "lick": "lick"}, [("me_lick", xs, cs, None)]))
        jobs.append((b, units, s))
    return jobs, kept, animals


def _animal(rows, keys, cols):
    """session -> site -> animal means."""
    site = rows.groupby(keys + ["site", "subject"], dropna=False)[cols].mean().reset_index()
    return site.groupby(keys + ["subject"], dropna=False)[cols].mean().reset_index()


def _summary_row(keys, v, unit_vals, pvals):
    v = pd.Series(v, dtype=float)
    m, p, n = st.wilcoxon_animals(v)
    out = dict(keys, mean=m, sem=v.std(ddof=1) / np.sqrt(v.notna().sum()) if v.notna().sum() > 1
               else np.nan, p=p, mice_positive=f"{int((v > 0).sum())}/{n}", n_mice=n,
               n_units=int(pd.Series(unit_vals).notna().sum()), units_p_lt_05="")
    if pvals is not None:
        d = pd.DataFrame({"v": unit_vals, "p": pvals}).dropna()
        out["units_p_lt_05"] = f"{int((d['p'] < 0.05).sum())}/{len(d)}"
    return out


def _summaries(rows, animal, s, keys):
    out = []
    coh = [("coh_band", "p_coh"), ("coh_effect", "p_coh")] + \
        [(f"coh_effect[{b}]", f"p_coh[{b}]") for b in _bands(s)] + \
        [(f"coh[{b}]", f"p_coh[{b}]") for b in _bands(s)]
    for k, g in rows.groupby(keys, sort=False):
        kd = dict(zip(keys, k))
        ga = animal[np.logical_and.reduce([animal[c] == v for c, v in kd.items()])]
        meas = SUMMARY_MEASURES + (coh if kd.get("mask") == "all" else [])
        for col, pcol in meas:
            if col not in g or g[col].notna().sum() == 0:
                continue
            per_mouse = ga.groupby("subject")[col].mean()
            out.append(_summary_row(dict(kd, measure=col), per_mouse, g[col].to_numpy(),
                                    g[pcol].to_numpy() if pcol in g else None))
    return pd.DataFrame(out)


def _comparisons(animal, s):
    """Pair against pair within a row set (Wilcoxon on per-mouse differences); and, per pair,
    outside minus all time and inside minus outside for r0."""
    rows = []
    for set_, ga in animal.groupby("set"):
        ga = ga[ga["region"].isin(["pair", "latNAcc", "PL", "ME"])]
        pairs = [p for p in dict.fromkeys(["ne_da"] + list(s.movement_pairs)) if p in set(ga["pair"])]
        allm = ga[ga["mask"] == "all"]
        groups = list(s.compare_measures) + [f"coh_effect[{b}]" for b in _bands(s)]
        for meas in groups:
            if meas not in allm:
                continue
            wide = allm.pivot_table(index="subject", columns="pair", values=meas, dropna=False)
            for i, x in enumerate(pairs):
                for y in pairs[i + 1:]:
                    if x not in wide or y not in wide:
                        continue
                    d = wide[x] - wide[y]
                    m, p, n = st.wilcoxon_animals(d)
                    rows.append(dict(set=set_, measure=meas, comparison=f"{PAIR_LABEL[x]} − {PAIR_LABEL[y]}",
                                     mean_diff=m, p=p, animals_positive=f"{int((d > 0).sum())}/{n}"))
        for p_ in pairs:
            w = ga[ga["pair"] == p_].pivot_table(index="subject", columns="mask", values="r0")
            for x, y in (("out", "all"), ("in", "out")):
                if x in w and y in w:
                    d = w[x] - w[y]
                    m, p, n = st.wilcoxon_animals(d)
                    rows.append(dict(set=set_, measure=f"r0, {MASK_LABEL[x]} − {MASK_LABEL[y]}",
                                     comparison=PAIR_LABEL[p_], mean_diff=m, p=p,
                                     animals_positive=f"{int((d > 0).sum())}/{n}"))
    return pd.DataFrame(rows)


def _curve_tables(meta, curves, f, lags):
    """Animal-mean cross-correlation and coherence curves (session -> site -> animal), and the
    null rows: mean over animals of the animal-mean per-session percentiles."""
    xrows, crows = [], []
    for k, idx in meta.groupby(["set", "region", "pair", "mask"]).groups.items():
        sub = meta.loc[idx]
        for kind, store, xname, x in (("xc", xrows, "lag_s", lags), ("coh", crows, "freq_hz", f)):
            if kind == "coh" and (k[3] != "all" or f is None):
                continue
            vals = [curves[i][kind] for i in idx]
            nulls = [curves[i][kind + "_null"] for i in idx]
            if vals[0] is None:
                continue
            site_lab = sub["site"].to_numpy()
            sl, sv = st.group_means(vals, site_lab)
            _, sn = st.group_means(nulls, site_lab)
            subj_of = dict(zip(sub["site"], sub["subject"]))
            al, av = st.group_means(list(sv), [subj_of[x_] for x_ in sl])
            _, an = st.group_means(list(sn), [subj_of[x_] for x_ in sl])
            base = dict(zip(["set", "region", "pair", "mask"], k))
            for subj, y in zip(al, av):
                store.append(pd.DataFrame(dict(base, kind="animal", subject=subj, **{xname: x}, value=y)))
            null = an.mean(0)
            labels = ["null 2.5%", "null 97.5%"] if kind == "xc" else ["null 95%"]
            for lab, y in zip(labels, np.atleast_2d(null)):
                store.append(pd.DataFrame(dict(base, kind="null", subject=lab, **{xname: x}, value=y)))
    return (pd.concat(xrows, ignore_index=True) if xrows else pd.DataFrame(),
            pd.concat(crows, ignore_index=True) if crows else pd.DataFrame())


def run_correlation(s, loader, table, usable, log, n_jobs, subjects=None):
    jobs, kept, animals = _correlation_jobs(s, loader, table, usable, log, subjects)
    out = _map(_corr_job, jobs, n_jobs)
    rows = pd.DataFrame([r for o in out for r in o[0]])
    curves = [c for o in out for c in o[1]]
    f = next((o[2] for o in out if o[2] is not None), None)
    meta = rows[["set", "session", "subject", "site", "channel", "region", "pair", "mask"]]
    lags = np.arange(-int(round(s.maxlag_s * s.fs)), int(round(s.maxlag_s * s.fs)) + 1) / s.fs
    xcurves, ccurves = _curve_tables(meta, curves, f, lags)
    keys = ["set", "region", "pair", "mask"]
    num = [c for c in rows.columns if c not in meta.columns]
    animal = _animal(rows, keys, num)
    summary = _summaries(rows, animal, s, keys)
    for (set_, pair), g in rows[rows["mask"] == rows["mask"].iloc[0]].groupby(["set", "pair"]):
        _count(log, "correlation", f"{set_}: {PAIR_LABEL[pair]} (session x unit)", g["session"].nunique(),
               len(g), g["subject"].nunique())
    return dict(corr_sessions=rows, corr_animals=animal, corr_summary=summary,
                corr_comparisons=_comparisons(animal, s), xcorr_curves=xcurves,
                coherence_curves=ccurves, pair_rule=animals.reset_index()), kept


# --------------------------------------------------------------------------------------
# section: effectors (M-14 sections 1-2)
# --------------------------------------------------------------------------------------
def _eff_job(args):
    """M-14's ``_analyse`` without its regression (section 3, stage 3)."""
    d, chans, regions, s = args
    traces = list(s.effector_traces)
    rng = np.random.default_rng(cp.session_seed(s.seed, d["subject_id"], d["ses_idx"]))
    masks = {"all": None, "in": d["inside"], "out": d["outside"]}
    n = len(d["t"])
    shifts = _shifts(n, s, rng)
    rows_mm, rows_var, rows_sig, curves = [], [], [], []
    base = dict(ses_idx=d["ses_idx"], subject_id=d["subject_id"])
    tr = {k: np.asarray(d[k], float) for k in traces}
    for i, a in enumerate(traces):
        for b in traces[i + 1:]:
            row = dict(base, pair=f"{a}~{b}")
            for mk, m in masks.items():
                mm = np.ones(n, bool) if m is None else m
                mm = mm & np.isfinite(tr[a]) & np.isfinite(tr[b])        # missing samples out (review IMP-5)
                row[f"r0_{mk}"] = np.corrcoef(tr[a][mm], tr[b][mm])[0, 1]
            lags, xc = su.norm_xcorr(tr[a], tr[b], s.fs, s.maxlag_s)
            k = int(np.argmax(np.abs(xc)))
            row.update(peak_r=xc[k], peak_lag=lags[k])
            rows_mm.append(row)
            curves.append(dict(base, kind="mm", pair=f"{a}~{b}", mask="all", xc=xc.astype(np.float32)))
    for a in traces:
        x = tr[a]
        dev2 = (x - np.nanmean(x)) ** 2                     # missing samples (NaN) left out (review IMP-5)
        rows_var.append(dict(base, trace=a, frac_time_in=d["inside"].mean(),
                             frac_time_out=d["outside"].mean(), mean_in=np.nanmean(x[d["inside"]]),
                             mean_out=np.nanmean(x[d["outside"]]), sd_in=np.nanstd(x[d["inside"]]),
                             sd_out=np.nanstd(x[d["outside"]]),
                             var_share_in=np.nansum(dev2[d["inside"]]) / np.nansum(dev2),
                             var_share_out=np.nansum(dev2[d["outside"]]) / np.nansum(dev2)))
    for ch in chans:
        y = np.asarray(d["z"][ch], float)
        sb = dict(base, channel=ch, region=regions[ch], site=cfg.site_id(d["subject_id"], ch))
        for a in traces:
            r, c = cp.pair_measures(y, tr[a], s.fs, shifts, None, masks, maxlag_s=s.maxlag_s)
            for mk in masks:
                rows_sig.append(dict(sb, trace=a, mask=mk, **{k: r[mk][k] for k in cp.MEASURES_R}))
                curves.append(dict(sb, kind="sig", trace=a, mask=mk,
                                   xc=np.asarray(c["xc"][mk], np.float32)))
    sess = dict(base, n_used=n, n_grid=d["n_grid"], n_internal_nan=d["n_internal_nan"],
                n_licks=d["n_licks"], n_bouts=d["n_bouts"], frac_in=d["inside"].mean(),
                frac_out=d["outside"].mean())
    return sess, rows_mm, rows_var, rows_sig, curves


def effector_data(s, loader, table, usable, log, section="effectors"):
    """M-14's selection and session dicts: the site rule counting sessions with every camera
    trace of ``effector_traces`` usable; traces cut to their common span."""
    cams = [t for t in s.effector_traces if t != "lick"]
    sub = []
    sites, load_rows, chans = mt.effector_selection(table, usable, cams, list(s.site_regions),
                                                    s.min_sessions, sub)
    for step, n, a in sub:
        _count(log, section, step, n, np.nan, a)
    sessions = sorted(load_rows["ses_idx"].unique())
    recs = loader.get(sessions, load_rows.groupby("ses_idx")["channel"].agg(list).to_dict())
    bout_kw = dict(gap_s=s.bout_gap_s, pad_s=s.bout_pad_s, guard_s=s.outside_guard_s)
    data = [mt.traces_on_span(recs[x], tuple(cams), s.me_norm, s.lick_sigma_s, bout_kw,
                              float32=s.effector_float32) for x in sessions if x in recs]
    regions = {ch: cfg.region_of(ch) for chs in chans.values() for ch in chs}
    args = []
    for d in data:
        cs = [c for c in chans[d["ses_idx"]] if c in d["z"]]
        for c in set(chans[d["ses_idx"]]) - set(cs):
            _count(log, section, f"  channel not in df_fip: {d['ses_idx']} {c}", 1, 1, np.nan)
        args.append((d, cs, regions, s))
    return data, args, sites


def _curve_stats(cdf, X, keys):
    """session -> site (if any) -> animal mean ± SEM curves per ``keys`` group."""
    out = []
    for k, g in cdf.groupby(keys):
        xc = X[g.index.to_numpy()]
        if "site" in g:
            site = {si: np.nanmean(xc[(g["site"] == si).to_numpy()], 0) for si in g["site"].unique()}
            subj = g.drop_duplicates("site").set_index("site")["subject_id"]
            an = np.stack([np.nanmean([site[si] for si in subj[subj == m].index], 0)
                           for m in subj.unique()])
        else:
            an = np.stack([np.nanmean(xc[(g["subject_id"] == m).to_numpy()], 0)
                           for m in g["subject_id"].unique()])
        mean, sem, n = st.mean_sem(an)
        out.append((dict(zip(keys, k if isinstance(k, tuple) else (k,))), mean, sem, an.shape[0]))
    return out


def run_effectors(s, loader, table, usable, log, n_jobs):
    data, args, sites = effector_data(s, loader, table, usable, log)
    res = _map(_eff_job, args, n_jobs)
    sess = pd.DataFrame([r[0] for r in res])
    mm = pd.DataFrame([x for r in res for x in r[1]])
    var = pd.DataFrame([x for r in res for x in r[2]])
    sig = pd.DataFrame([x for r in res for x in r[3]])
    curves = [x for r in res for x in r[4]]
    _count(log, "effectors", "sessions analysed", len(sess), len(sess), sess["subject_id"].nunique())
    for rg in s.site_regions:
        g = sig[(sig["region"] == rg) & (sig["trace"] == s.effector_traces[0]) & (sig["mask"] == "all")]
        _count(log, "effectors", f"  {rg}: session x site fits", g["ses_idx"].nunique(), len(g),
               g["subject_id"].nunique())
    # animal tables (session -> site -> animal)
    scols = ["r0", "peak_r", "peak_lag", "peak_effect", "r0_effect", "p_peak", "p_r0"]
    site = sig.groupby(["region", "trace", "mask", "site", "subject_id"])[scols].mean().reset_index()
    sig_an = site.groupby(["region", "trace", "mask", "subject_id"])[scols].mean().reset_index()
    mcols = ["r0_all", "r0_in", "r0_out", "peak_r", "peak_lag"]
    mm_an = mm.groupby(["pair", "subject_id"])[mcols].mean().reset_index()
    vcols = ["mean_in", "mean_out", "sd_in", "sd_out", "var_share_in", "var_share_out",
             "frac_time_in", "frac_time_out"]
    var_an = var.groupby(["trace", "subject_id"])[vcols].mean().reset_index()
    summ = []
    for k, g in sig_an.groupby(["region", "trace", "mask"]):
        for col in ("r0", "peak_effect", "peak_r", "peak_lag"):
            if g[col].notna().sum() == 0:      # lick rate outside bouts: undefined (rate is 0)
                continue
            ss = sig[(sig["region"] == k[0]) & (sig["trace"] == k[1]) & (sig["mask"] == k[2])]
            summ.append(_summary_row(dict(region=k[0], trace=k[1], mask=k[2], measure=col),
                                     g[col].to_numpy(), ss[col].to_numpy(),
                                     ss["p_r0" if col == "r0" else "p_peak"].to_numpy()
                                     if col != "peak_lag" else None))
    for k, g in mm_an.groupby("pair"):
        for col in mcols:
            if g[col].notna().sum() == 0:
                continue
            summ.append(_summary_row(dict(region="movement", trace=k, mask=col.split("_")[-1]
                                          if col.startswith("r0") else "all", measure=col),
                                     g[col].to_numpy(), mm[mm["pair"] == k][col].to_numpy(), None))
    for k, g in var_an.groupby("trace"):
        with np.errstate(divide="ignore"):
            v = np.log2(g["sd_in"] / g["sd_out"]).replace([np.inf, -np.inf], np.nan)
        if v.notna().sum() == 0:              # lick rate: SD outside bouts is 0
            continue
        summ.append(_summary_row(dict(region="movement", trace=k, mask="in/out",
                                      measure="log2 SD inside / outside"), v.to_numpy(), None, None))
    # curves
    cdf = pd.DataFrame([{k: v for k, v in c.items() if k != "xc"} for c in curves])
    X = np.stack([c["xc"] for c in curves]).astype(float)
    lags = np.arange(-int(round(s.maxlag_s * s.fs)), int(round(s.maxlag_s * s.fs)) + 1) / s.fs
    crow = []
    sig_c = cdf[cdf["kind"] == "sig"]
    for keys, mean, sem, n in _curve_stats(sig_c, X, ["region", "trace", "mask"]):
        crow.append(pd.DataFrame(dict(keys, kind="sig", lag_s=lags, mean=mean, sem=sem, n_mice=n)))
    mm_c = cdf[cdf["kind"] == "mm"].drop(columns=["site"], errors="ignore")
    for keys, mean, sem, n in _curve_stats(mm_c, X, ["pair"]):
        crow.append(pd.DataFrame(dict(keys, kind="mm", lag_s=lags, mean=mean, sem=sem, n_mice=n)))
    ex = data[0] if data else None
    return dict(effector_sessions=sess, movement_pairs=mm, movement_in_out=var,
                signal_movement=sig, signal_movement_animals=sig_an, movement_pairs_animals=mm_an,
                movement_in_out_animals=var_an, effector_summary=pd.DataFrame(summ),
                effector_curves=pd.concat(crow, ignore_index=True), effector_sites=sites), data


# --------------------------------------------------------------------------------------
# sensitivity sections
# --------------------------------------------------------------------------------------
def side_vs_bottom(t, s):
    """Per mouse: r0 with the side camera (``sensitivity_trace``) minus the bottom camera, on the
    ``effectors`` rows; Wilcoxon over mice."""
    a = t["signal_movement_animals"]
    rows = []
    for (rg, mk), g in a.groupby(["region", "mask"]):
        w = g.pivot(index="subject_id", columns="trace", values="r0")
        if s.me_trace not in w or s.sensitivity_trace not in w:
            continue
        d = w[s.sensitivity_trace] - w[s.me_trace]
        m, p, n = st.wilcoxon_animals(d)
        rows.append(dict(region=rg, mask=mk, r0_bottom=w[s.me_trace].mean(),
                         r0_side=w[s.sensitivity_trace].mean(), side_minus_bottom=m, p=p,
                         mice_side_higher=f"{int((d > 0).sum())}/{n}",
                         max_abs_mouse_diff=float(np.nanmax(np.abs(d)))))
    return pd.DataFrame(rows)


def peak_vs_r0(rows):
    """Per row set, pair and mask: how often peak r has the opposite sign of r0, and the spread
    of the peak lag over mice."""
    out = []
    for k, g in rows.groupby(["set", "region", "pair", "mask"]):
        g = g.dropna(subset=["r0", "peak_r"])
        flip = np.sign(g["peak_r"]) != np.sign(g["r0"])
        lag_m = g.groupby("subject")["peak_lag"].median()
        out.append(dict(zip(["set", "region", "pair", "mask"], k), n_units=len(g),
                        units_sign_flip=int(flip.sum()), mice_with_flip=g.loc[flip, "subject"].nunique(),
                        mean_r0=g["r0"].mean(), mean_peak_r=g["peak_r"].mean(),
                        mean_abs_peak_minus_abs_r0=(g["peak_r"].abs() - g["r0"].abs()).mean(),
                        units_lag_ge_0_5s=int((g["peak_lag"].abs() >= 0.5).sum()),
                        mouse_median_lag_min=lag_m.min(), mouse_median_lag_max=lag_m.max()))
    return pd.DataFrame(out)


# --------------------------------------------------------------------------------------
# run
# --------------------------------------------------------------------------------------
def _example(s, loader, table, usable, kept):
    """Example traces (long table): DA, NE, bottom ME and lick rate of the example session, its go cues and its kept
    lick times (``trace == "lick"``, drawn as ticks)."""
    x = s.example_session
    if x not in set(kept["ses_idx"]) or x not in usable[s.me_trace]:
        x = next((y for y in sorted(kept["ses_idx"]) if y in usable[s.me_trace]), None)
    if x is None:
        return pd.DataFrame()
    r = next(kept[kept["ses_idx"] == x].itertuples())
    rec = loader.get([x], {x: [r.da, r.ne]})[x]
    b = _bundle(rec, s, with_me=True)
    mid = len(b["t"]) // 2
    sl = slice(mid, mid + int(s.example_window_s * s.fs))
    parts = []
    for name, y in (("DA", b["z"][r.da]), ("NE", b["z"][r.ne]), ("ME", b["me"]), ("lick rate", b["lick"]),
                    ("inside lick bout", b["inside"].astype(float))):
        parts.append(pd.DataFrame(dict(session=x, trace=name, t=b["t"][sl], value=np.asarray(y, float)[sl])))
    cues = rec["trials"]["goCue_start_time_in_session"].dropna().to_numpy()
    cues = cues[(cues >= b["t"][sl][0]) & (cues <= b["t"][sl][-1])]
    parts.append(pd.DataFrame(dict(session=x, trace="go cue", t=cues, value=1.0)))
    # the lick times themselves (kept licks, as the L-1 rate), drawn as ticks (Decision 1c, Matt 2026-12-21)
    lk = s4.kept_licks(np.asarray(rec["licks"], float), rec["trials"], mk.LICK_REFRACTORY_S, True)
    lk = lk[(lk >= b["t"][sl][0]) & (lk <= b["t"][sl][-1])]
    parts.append(pd.DataFrame(dict(session=x, trace="lick", t=lk, value=1.0)))
    return pd.concat(parts, ignore_index=True)


def run(settings=Settings(), data_dir=DATA_DIR, me_root=ME_ROOT, table_dir=None, sections=None,
        n_jobs=4, subjects=None, cache_dir=None):
    """Compute the sections (default: all) and return a dict of tidy tables (no plotting).

    ``table_dir`` (the S-4 trial table) is not used in stage 2. ``subjects`` restricts the
    session table. ``cache_dir`` caches each session's read (FIP + ME on its grid).
    """
    s = settings
    sections = list(SECTIONS) if sections is None else list(sections)
    table = session_table_from_asset(data_dir)
    if subjects is not None:
        table = table[table["subject_id"].astype(str).isin([str(x) for x in subjects])]
    usable = mt.usable_sessions(me_root)
    loader = _Loader(table, data_dir, me_root, s, usable, n_jobs, cache_dir)
    if s.grid_channels == "all":   # one read of every session any section needs
        loader.get(sorted(table["ses_idx"].unique()))
    log, out = [], {}
    if "correlation" in sections or "peak_r" in sections:
        t, kept = run_correlation(s, loader, table, usable, log, n_jobs, subjects)
        out.update(t)
        out["example_traces"] = _example(s, loader, table, usable, kept)
    if "effectors" in sections or "side_camera" in sections:
        t, _ = run_effectors(s, loader, table, usable, log, n_jobs)
        out.update(t)
    if "side_camera" in sections:
        out["side_vs_bottom"] = side_vs_bottom(out, s)
    if "peak_r" in sections:
        out["peak_vs_r0"] = peak_vs_r0(out["corr_sessions"])
    out["counts"] = pd.DataFrame(log)
    return out


# --------------------------------------------------------------------------------------
# plots: each panel takes the tables and an ax
# --------------------------------------------------------------------------------------
def _ax(ax):
    if ax is None:
        _, ax = plt.subplots(figsize=(5, 4))
    ax.spines[["top", "right"]].set_visible(False)
    return ax


def _strip(ax, groups, colors, labels, seed=0):
    """Mouse points per group, a black bar at the mean, Wilcoxon stars against 0."""
    rng = np.random.default_rng(seed)
    for i, v in enumerate(groups):
        v = np.asarray(v, float)
        v = v[np.isfinite(v)]
        ax.scatter(i + (rng.random(len(v)) - 0.5) * 0.3, v, s=16, color=colors[i], alpha=0.8, lw=0)
        if len(v):
            m, p, _ = st.wilcoxon_animals(v)
            ax.plot([i - 0.25, i + 0.25], [m, m], color="k", lw=2)
            ax.text(i, 1.0, st.stars(p), transform=ax.get_xaxis_transform(), ha="center",
                    va="bottom", fontsize=7)
    ax.set_xticks(range(len(groups)))
    ax.set_xticklabels(labels, rotation=30, ha="right", fontsize=8)
    ax.axhline(0, color="0.6", lw=0.8, ls=":")


def _corr_pairs(t):
    a = t["corr_animals"]
    out = []
    for p in ["ne_da"] + [x for x in PAIR_AB if x != "ne_da"]:
        for set_, region in (("dane", "pair"), ("movement", "latNAcc"), ("movement", "PL"),
                             ("movement", "ME"), ("movement", "pair")):
            g = a[(a["set"] == set_) & (a["region"] == region) & (a["pair"] == p)]
            if len(g) and not any(o[0] == p for o in out):
                out.append((p, set_, region))
    return out


def plot_example(t, ax=None):
    """Example session: DA, NE, bottom ME over 90 s and the licks as ticks; green = inside lick bouts."""
    ax = _ax(ax)
    ex = t["example_traces"]
    if ex.empty:
        return ax
    offs = {"DA": 0, "NE": -5, "ME": -10}
    cols = {"DA": SIG_COLOR["da"], "NE": SIG_COLOR["ne"], "ME": SIG_COLOR["me"], "lick": SIG_COLOR["lick"]}
    for name, off in offs.items():
        g = ex[ex["trace"] == name]
        y = g["value"].to_numpy()
        if name == "ME":
            y = (y - y.mean()) / y.std()
        ax.plot(g["t"], y + off, color=cols[name], lw=0.8)
        ax.text(g["t"].iloc[0] - 1.0, off, name + " (z)", fontsize=7, color=cols[name], ha="right",
                va="center")  # left of the traces, not on them
    # licks as ticks at their times, not as a rate (Decision 1c, Matt 2026-12-21)
    lk = ex[ex["trace"] == "lick"]["t"]
    ax.plot(lk, np.full(len(lk), -15.0), "|", color=cols["lick"], ms=8, mew=0.8)
    t_first = ex[ex["trace"] == "DA"]["t"].iloc[0]
    ax.text(t_first - 1.0, -15, "licks", fontsize=7, color=cols["lick"], ha="right", va="center")
    ins = ex[ex["trace"] == "inside lick bout"]
    ax.fill_between(ins["t"], 0, 1, where=ins["value"] > 0, color="#009E73", alpha=0.12, lw=0,
                    transform=ax.get_xaxis_transform())
    for c in ex[ex["trace"] == "go cue"]["t"]:
        ax.axvline(c, color="0.5", lw=0.6, ls=":")
    ax.set_yticks([])
    ax.set_xlabel("session time (s); green = inside lick bouts, dotted = go cue")
    ax.set_title(f"example session {ex['session'].iloc[0]} (traces offset; ME z-scored for display; "
                 "ticks = licks)", loc="left", fontsize=9)
    return ax


def plot_r0(t, ax=None, mask="all", measure="r0"):
    """Zero-lag r per mouse for every pair in one mask (DA–NE on the pair rule; the rest on the
    site rule)."""
    ax = _ax(ax)
    a = t["corr_animals"]
    groups, colors, labels = [], [], []
    for p, set_, region in _corr_pairs(t):
        g = a[(a["set"] == set_) & (a["region"] == region) & (a["pair"] == p) & (a["mask"] == mask)]
        if not len(g) or measure not in g:
            continue
        groups.append(g[measure])
        colors.append(PAIR_COLOR[p])
        labels.append(f"{PAIR_LABEL[p]} ({len(g)})")
    _strip(ax, groups, colors, labels)
    ax.set_ylabel("zero-lag r (mouse means)" if measure == "r0" else measure)
    ax.set_title(MASK_LABEL[mask], loc="left", fontsize=9, pad=12)
    return ax


def plot_coherence(t, ax=None):
    """Coherence spectra, mean ± SEM over mice, with each pair's 95% shift null (dashed)."""
    ax = _ax(ax)
    c = t["coherence_curves"]
    if c.empty:
        return ax
    for p, set_, region in _corr_pairs(t):
        g = c[(c["set"] == set_) & (c["region"] == region) & (c["pair"] == p)]
        an = g[g["kind"] == "animal"].pivot(index="subject", columns="freq_hz", values="value")
        if an.empty:
            continue
        f = an.columns.to_numpy()
        sel = (f >= 0.02) & (f <= 2.0)
        m, sem, _ = st.mean_sem(an.to_numpy())
        ax.plot(f[sel], m[sel], color=PAIR_COLOR[p], lw=1.4, label=PAIR_LABEL[p])
        ax.fill_between(f[sel], (m - sem)[sel], (m + sem)[sel], color=PAIR_COLOR[p], alpha=0.2, lw=0)
        nl = g[g["kind"] == "null"].sort_values("freq_hz")["value"].to_numpy()
        ax.plot(f[sel], nl[sel], color=PAIR_COLOR[p], lw=0.8, ls="--")
    ax.plot([], [], color="0.4", lw=0.8, ls="--", label="95% shift null (same colour)")
    ax.set_xscale("log")
    ax.set(xlabel="frequency (Hz)", ylabel="coherence")
    ax.legend(fontsize=7, frameon=False, title="pair (colour)", title_fontsize=7, loc="upper right")
    return ax


def plot_coherence_bands(t, ax=None):
    """Coherence minus shift null by band, mean ± SEM over mice, per pair."""
    ax = _ax(ax)
    a = t["corr_animals"]
    bands = [c[len("coh_effect["):-1] for c in a.columns if c.startswith("coh_effect[")]
    for p, set_, region in _corr_pairs(t):
        g = a[(a["set"] == set_) & (a["region"] == region) & (a["pair"] == p) & (a["mask"] == "all")]
        if g.empty:
            continue
        m, sem, _ = st.mean_sem(g[[f"coh_effect[{b}]" for b in bands]].to_numpy())
        ax.errorbar(np.arange(len(bands)), m, sem, color=PAIR_COLOR[p], marker="o", ms=4, capsize=2,
                    label=PAIR_LABEL[p])
    ax.set_xticks(range(len(bands)))
    ax.set_xticklabels(bands, fontsize=8)
    ax.axhline(0, color="0.6", lw=0.8, ls=":")
    ax.set_ylabel("coherence − shift null")
    ax.legend(fontsize=7, frameon=False)
    return ax


def plot_movement_pairs(t, ax=None):
    """Movement traces among themselves: zero-lag r per mouse, all / inside / outside bouts."""
    ax = _ax(ax)
    a = t["movement_pairs_animals"]
    pairs = list(dict.fromkeys(t["movement_pairs"]["pair"]))
    w = 0.25
    rng = np.random.default_rng(0)
    for j, mk in enumerate(("all", "in", "out")):
        for i, p in enumerate(pairs):
            v = a[a["pair"] == p][f"r0_{mk}"].to_numpy(float)
            st_ = MASK_STYLE[mk]
            ax.scatter(i + (j - 1) * w + rng.uniform(-.05, .05, len(v)), v, s=12, alpha=0.9,
                       **({"lw": 0, **st_} if "edgecolor" not in st_ else st_),
                       label=MASK_LABEL[mk] if i == 0 else None)
    ax.set_xticks(range(len(pairs)))
    ax.set_xticklabels([" × ".join(TRACE_LABEL[x] for x in p.split("~")) for p in pairs],
                       rotation=30, ha="right", fontsize=7)
    ax.set_ylabel("zero-lag r (mouse means)")
    ax.axhline(0, color="0.6", lw=0.8)
    ax.legend(fontsize=7, frameon=False)
    return ax


def plot_signal_traces(t, ax=None, region="latNAcc", mask="all"):
    """Zero-lag r of DA (or NE) with each movement trace, mouse means."""
    ax = _ax(ax)
    a = t["signal_movement_animals"]
    traces = list(dict.fromkeys(t["signal_movement"]["trace"]))
    groups = [a[(a["region"] == region) & (a["mask"] == mask) & (a["trace"] == x)]["r0"] for x in traces]
    _strip(ax, groups, [TRACE_COLOR[x] for x in traces], [TRACE_LABEL[x] for x in traces])
    sig = "DA" if region in DA_REGIONS else "NE"
    n = a[(a["region"] == region)]["subject_id"].nunique()
    ax.set_title(f"{sig} ({region}, {n} mice), {MASK_LABEL[mask]}", loc="left", fontsize=9, pad=12)
    ax.set_ylabel("zero-lag r")
    return ax


def plot_in_out(t, ax=None):
    """Share of each trace's session variance inside vs outside lick bouts (dotted: share of time)."""
    ax = _ax(ax)
    a = t["movement_in_out_animals"]
    traces = list(dict.fromkeys(t["movement_in_out"]["trace"]))
    for i, x in enumerate(traces):
        g = a[a["trace"] == x]
        for _, r in g.iterrows():
            ax.plot([i - 0.15, i + 0.15], [r["var_share_in"], r["var_share_out"]], color=TRACE_COLOR[x],
                    alpha=0.5, lw=0.8)
        ax.scatter([i - 0.15] * len(g), g["var_share_in"], color=TRACE_COLOR[x], s=10)
        ax.scatter([i + 0.15] * len(g), g["var_share_out"], color=TRACE_COLOR[x], s=10, facecolor="none")
    ax.axhline(a["frac_time_in"].mean(), color="k", ls=":", lw=0.8, label="share of time inside bouts")
    ax.axhline(a["frac_time_out"].mean(), color="0.6", ls=":", lw=0.8, label="share of time outside bouts")
    ax.legend(fontsize=6, frameon=False, loc="lower left", bbox_to_anchor=(0.0, 1.0))  # above the panel
    ax.set_xticks(range(len(traces)))
    ax.set_xticklabels([TRACE_LABEL[x] for x in traces], rotation=20, fontsize=7)
    ax.set_ylabel("share of session variance\n(filled: inside bouts; open: outside)")
    return ax


def plot_side_vs_bottom(t, ax=None, mask="all"):
    """Per mouse r0 with the bottom camera (left) and the side camera (right), DA and NE."""
    ax = _ax(ax)
    a = t["signal_movement_animals"]
    for i, rg in enumerate(("latNAcc", "PL")):
        w = a[(a["region"] == rg) & (a["mask"] == mask)].pivot(index="subject_id", columns="trace",
                                                               values="r0")
        if "bottom" not in w or "side" not in w:
            continue
        c = SIG_COLOR["da" if rg == "latNAcc" else "ne"]
        for _, r in w.iterrows():
            ax.plot([2 * i, 2 * i + 1], [r["bottom"], r["side"]], "-o", color=c, ms=3, lw=0.8, alpha=0.7)
    ax.set_xticks([0, 1, 2, 3])
    ax.set_xticklabels(["DA bottom", "DA side", "NE bottom", "NE side"], fontsize=8)
    ax.set_ylabel("zero-lag r with ME (mouse means)")
    ax.set_title(f"{MASK_LABEL[mask]} (effector set: DA latNAcc, NE PL; lines = mice)", loc="left", fontsize=9)
    return ax


def plot_peak_vs_r0(t, ax=None, pair="ne_da"):
    """Per unit: peak r (largest |r| within ±3 s, signed) against zero-lag r."""
    ax = _ax(ax)
    r = t["corr_sessions"]
    sets = [x for x in _corr_pairs(t) if x[0] == pair]
    if not sets:
        return ax
    _, set_, region = sets[0]
    g = r[(r["set"] == set_) & (r["region"] == region) & (r["pair"] == pair) & (r["mask"] == "all")]
    flip = np.sign(g["peak_r"]) != np.sign(g["r0"])
    ax.scatter(g["r0"], g["peak_r"], s=8, color=np.where(flip, FLIP_COLOR, "0.75"), lw=0)
    lim = np.nanmax(np.abs(g[["r0", "peak_r"]].to_numpy())) * 1.05
    ax.plot([-lim, lim], [-lim, lim], color="0.7", lw=0.6)
    ax.axhline(0, color="0.7", lw=0.6)
    ax.axvline(0, color="0.7", lw=0.6)
    ax.set(xlabel="zero-lag r", ylabel="peak r (±3 s)")
    unit = "sessions" if region in ("pair", "ME") else "session × site fits"
    ax.set_title(f"{PAIR_LABEL[pair]} ({region} rows): {int(flip.sum())}/{len(g)} {unit}\n"
                 "with peak r of opposite sign to zero-lag r (black)", loc="left", fontsize=9)
    return ax


def plot_xcorr(t, ax=None, mask="all"):
    """Cross-correlation, mean ± SEM over mice, per pair (+ lag = first signal later)."""
    ax = _ax(ax)
    c = t["xcorr_curves"]
    for p, set_, region in _corr_pairs(t):
        g = c[(c["set"] == set_) & (c["region"] == region) & (c["pair"] == p) & (c["mask"] == mask)
              & (c["kind"] == "animal")]
        an = g.pivot(index="subject", columns="lag_s", values="value")
        if an.empty:
            continue
        m, sem, _ = st.mean_sem(an.to_numpy())
        x = an.columns.to_numpy()
        ax.plot(x, m, color=PAIR_COLOR[p], lw=1.3, label=PAIR_LABEL[p])
        ax.fill_between(x, m - sem, m + sem, color=PAIR_COLOR[p], alpha=0.2, lw=0)
    ax.axvline(0, color="k", lw=0.5, ls=":")
    ax.axhline(0, color="k", lw=0.5)
    ax.set(xlabel="lag (s; + = first named signal later)", ylabel="r")
    ax.set_title(MASK_LABEL[mask], loc="left", fontsize=9)
    ax.legend(fontsize=7, frameon=False, title="pair (colour)", title_fontsize=7)
    return ax


# --------------------------------------------------------------------------------------
# figures
# --------------------------------------------------------------------------------------
def fig_correlation(t):
    fig = plt.figure(figsize=(15, 11))
    gs = GridSpec(3, 3, figure=fig, hspace=0.75, wspace=0.3, height_ratios=[1.1, 1, 1])
    plot_example(t, fig.add_subplot(gs[0, :]))
    masks = sorted(set(t["corr_animals"]["mask"]), key=["all", "in", "out"].index)
    for j, mk in enumerate(masks):
        plot_r0(t, fig.add_subplot(gs[1, j]), mk)
    plot_coherence(t, fig.add_subplot(gs[2, :2]))
    plot_coherence_bands(t, fig.add_subplot(gs[2, 2]))
    fig.suptitle("Stage 2, correlation (primary): zero-lag r per mouse (DA–NE: pair rule; against "
                 "movement: site rule) and coherence (dashed: 95% shift null)", x=0.01, ha="left")
    return fig


def fig_effectors(t):
    fig = plt.figure(figsize=(15, 13))
    gs = GridSpec(3, 3, figure=fig, hspace=0.75, wspace=0.3)
    plot_movement_pairs(t, fig.add_subplot(gs[0, :2]))
    plot_in_out(t, fig.add_subplot(gs[0, 2]))
    masks = [m for m in ("all", "in", "out") if m in set(t["signal_movement"]["mask"])]
    for i, rg in enumerate(("latNAcc", "PL")):
        axes = [fig.add_subplot(gs[1 + i, j]) for j in range(len(masks))]
        for ax, mk in zip(axes, masks):
            plot_signal_traces(t, ax, rg, mk)
        lo = min(ax.get_ylim()[0] for ax in axes)
        hi = max(ax.get_ylim()[1] for ax in axes)
        for ax in axes:
            ax.set_ylim(lo, hi)   # one scale per signal, so all / in / out compare by eye
    n = t["effector_sessions"]
    fig.suptitle(f"Stage 2, effectors (primary): which movement each signal follows "
                 f"({len(n)} sessions, {n['subject_id'].nunique()} mice, identical rows)", x=0.01, ha="left")
    return fig


def fig_sensitivity(t):
    fig = plt.figure(figsize=(15, 8.5))
    gs = GridSpec(2, 3, figure=fig, hspace=0.55, wspace=0.3)
    if "side_vs_bottom" in t:
        plot_side_vs_bottom(t, fig.add_subplot(gs[0, 0]), "all")
        plot_side_vs_bottom(t, fig.add_subplot(gs[0, 1]), "out")
    if "peak_vs_r0" in t:
        plot_xcorr(t, fig.add_subplot(gs[0, 2]))
        for j, p in enumerate(("ne_da", "da_me", "ne_me")):
            plot_peak_vs_r0(t, fig.add_subplot(gs[1, j]), p)
    fig.suptitle("Stage 2, sensitivity: side camera instead of bottom (top left); peak r and lag "
                 "(top right, bottom)", x=0.01, ha="left")
    return fig


FIGURES = (("correlation", fig_correlation, ("corr_animals",)),
           ("effectors", fig_effectors, ("signal_movement",)),
           ("sensitivity", fig_sensitivity, ("signal_movement", "corr_animals")))


def _jsonable(s):
    return {k: (list(v) if isinstance(v, tuple) else v) for k, v in dataclasses.asdict(s).items()}


def main(out_dir=OUT_DIR, data_dir=DATA_DIR, me_root=ME_ROOT, settings=Settings(), sections=None,
         n_jobs=4, subjects=None, cache_dir=None, name=NAME, verbose=True):
    """Run, then write ``<out_dir>/<name>/``: tables (CSV; session-level tables as parquet), PNG
    figures and ``settings.json``. Returns the tables."""
    matplotlib.use("Agg")
    t0 = time.time()
    d = os.path.join(out_dir, name)
    os.makedirs(d, exist_ok=True)
    t = run(settings, data_dir, me_root, sections=sections, n_jobs=n_jobs, subjects=subjects,
            cache_dir=cache_dir)
    for k, v in t.items():
        if k in ("corr_sessions", "signal_movement", "xcorr_curves", "coherence_curves"):
            v.to_parquet(os.path.join(d, f"{k}.parquet"))
        else:
            v.to_csv(os.path.join(d, f"{k}.csv"), index=False)
    for fname, fn, need in FIGURES:
        if all(k in t for k in need):
            fig = fn(t)
            fig.savefig(os.path.join(d, f"{fname}.png"), dpi=150, bbox_inches="tight")
            plt.close(fig)
    with open(os.path.join(d, "settings.json"), "w") as fh:  # identical between runs of the same settings
        json.dump(dict(settings=_jsonable(settings), sections=sections or list(SECTIONS),
                       section_status=SECTIONS, data_dir=data_dir, me_root=me_root), fh, indent=1)
    with open(os.path.join(d, "run_info.json"), "w") as fh:
        json.dump(dict(run_seconds=round(time.time() - t0), n_jobs=n_jobs,
                       finished=time.strftime("%Y-%m-%d %H:%M:%S")), fh, indent=1)
    if verbose:
        print(t["counts"].to_string(index=False))
        if "corr_summary" in t:
            cs = t["corr_summary"]
            print(cs[cs["measure"].isin(["r0", "coh_effect"])].to_string(index=False))
        print(f"wrote {d} in {time.time() - t0:.0f} s")
    return t


# --------------------------------------------------------------------------------------
# script entry point
#
# Usage. Run from ``code/dane/`` (``code/`` upstream); as a module, because the file uses
# absolute imports of ``shared`` that break if it is run by path.
#
# From the command line:
#
#     python -m analysis.signal_relations                                   # all subjects, defaults
#     python -m analysis.signal_relations --subjects 800886 818586          # a subset of mice
#     python -m analysis.signal_relations --regions latNAcc PL              # site-rule regions
#     python -m analysis.signal_relations --sections correlation peak_r     # some sections
#     python -m analysis.signal_relations --legacy                          # M-4 / M-14 choices
#     python -m analysis.signal_relations --data-dir /data/DANE_bilateral --me-root \
#         /data/fip_motion_energy_aligned --out-dir /scratch --n-jobs 4 --cache-dir /scratch/cache
#
# From Python or a notebook:
#
#     from analysis import signal_relations as sr
#     sr.main()                                                    # everything, agreed defaults
#     sr.main(subjects=["800886"])                                 # one mouse
#     sr.main(settings=sr.Settings(site_regions=("PL",)))          # one region (site rule)
#     sr.main(settings=sr.LEGACY, name="signal_relations/legacy")  # the old modules' choices
#     t = sr.run(sections=["effectors"])                           # tables only, no files
#
# ``subjects``: subject ids (default all). ``regions`` (``Settings.site_regions``): PL, latNAcc,
# medNAcc (``shared.config.REGION_ORDER``; default all three); it restricts the site rule only,
# DA–NE always uses the pair rule (latNAcc DA + PL NE). ``sections``: correlation, effectors
# (primary), side_camera, peak_r (sensitivity); supporting sections are in
# ``analysis.signal_relations_supp``. Outputs go to ``<out_dir>/<name>/`` (default
# /root/capsule/scratch/dane/reorg/signal_relations/): counts.csv, corr_summary.csv,
# corr_animals.csv, corr_comparisons.csv, corr_sessions.parquet, xcorr_curves.parquet,
# coherence_curves.parquet, example_traces.csv, pair_rule.csv, effector_*.csv, movement_*.csv,
# signal_movement.parquet, signal_movement_animals.csv, side_vs_bottom.csv, peak_vs_r0.csv;
# correlation.png, effectors.png, sensitivity.png; settings.json; run_info.json (run time). About 10 min on 4
# processes.
#
# Importing this module (e.g. from a notebook) defines functions only; nothing below runs.
# --------------------------------------------------------------------------------------
if __name__ == "__main__":
    p = argparse.ArgumentParser(description=main.__doc__.split("\n")[0])
    p.add_argument("--data-dir", default=DATA_DIR)
    p.add_argument("--me-root", default=ME_ROOT)
    p.add_argument("--out-dir", default=OUT_DIR)
    p.add_argument("--subjects", nargs="+")
    p.add_argument("--regions", nargs="+", choices=list(cfg.REGION_ORDER))
    p.add_argument("--sections", nargs="+", choices=list(SECTIONS))
    p.add_argument("--legacy", action="store_true", help="the old modules' choices (LEGACY)")
    p.add_argument("--n-jobs", type=int, default=4)
    p.add_argument("--cache-dir", default=None)
    p.add_argument("--name", default=NAME)
    a = p.parse_args()
    st_ = LEGACY if a.legacy else Settings()
    if a.regions:
        st_ = dataclasses.replace(st_, site_regions=tuple(a.regions))
    main(a.out_dir, a.data_dir, a.me_root, st_, a.sections, a.n_jobs, a.subjects, a.cache_dir, a.name)
