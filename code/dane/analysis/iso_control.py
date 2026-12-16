"""
A-1: the isosbestic (Iso) channel as a control for motion artefact in DA, NE and their relation to movement.

DA is dLight in lateral nucleus accumbens (latNAcc), NE is GCaMP in LC axons in prelimbic cortex (PL). The curated
trace every stage reads (``df_fip['data']``, ``dff-bright_mc-iso-IRLS``) is the bleach-corrected sensor (G) minus
``beta`` x the bleach-corrected Iso, low-passed at 3 Hz. Iso (415 nm excitation) is taken as the sensor's
ligand-independent fluorescence, so it carries what light, fibre and tissue movement do to both wavelengths. This
module runs three traces of every DA and NE site through the stage views that relate the signals to movement:

``corrected``    the curated trace (what every stage uses), z-scored per session (= the stage's ``z``)
``uncorrected``  G at the bleach-only stage (before the iso regression), in signal SDs
``iso``          Iso at the bleach-only stage, in signal SDs
``iso_selfz``    Iso z-scored by its own SD (secondary display only; Iso's SD is mostly noise)

"Signal SDs": a trace minus its session mean, divided by the SD of that session's corrected trace on the grid,
so an Iso deflection reads on the axis of the stage figures. All three come from :mod:`shared.iso` (cache of the
processed NWBs); the corrected trace from the cache equals the asset's ``data`` exactly (checked per session).
Because the correction is linear, corrected = uncorrected - beta x Iso (in these units, up to a constant), so
every linear measure here decomposes the same way.

Sections (``SECTIONS``; status in brackets)
-------------------------------------------
``check``      [supporting] the cache against the asset on the stage grid; the iso coefficient and Iso's size
                            by region (raw); one example session (raw traces)
``events``     [primary]    stage 1 section 3: go cue (rewarded / unrewarded / no response) and the three
                            between-trial events (lick bout, ME onset with licking, ME onset without licking);
                            response = mean 0..1 s minus mean -1..-0.2 s; session -> site -> mouse
``movement``   [primary]    stage 2: r with bottom-camera ME at lag 0 and cross-correlation (+-4 s), all time,
                            inside and outside lick bouts; null = circular shifts >= 60 s
``model``      [primary]    stage 3: task events + licks + ME (FIR -1..+4 s, ridge 1e-3, 5 contiguous folds);
                            R^2 of ME added last, licks added last, alone; the full model's ME and lick kernels
``tail``       [primary]    stage 6 section 1: pre-cue level (-1..0 s before the go cue) by time since the last
                            outcome, after a reward vs after no reward, on stage 6's stored trial rows
``summary``    [primary]    each headline: corrected / uncorrected / Iso, and Iso as a fraction of corrected

Selection: stages 1-3's site rule (``shared.sites.select_sites_with_me``, need_me=True, >= 5 sessions with usable
bottom-camera ME) for ``events``, ``movement``, ``model``; stage 6's stored ``site_trials`` (its site rule,
need_me=False; its inclusion) for ``tail``. Only latNAcc (DA) and PL (NE) sites; medNAcc (2 mice) is left out.

Copied from analysis files (README rule: no analysis imports another): ``context_events``, ``_since_last``,
``_response``, ``_eta`` and ``apply_refractory`` from ``signals_overview``; the Gram-matrix cross-validated R^2
(``Fitter.r2_cv``) and the model column groups from ``encoding_model``; the lick rule of
``encoding_model.filtered_licks``. Each is the minimum the views need, unchanged in what it computes.

Results: ``docs/dane_results/iso_control.md``.
"""

from __future__ import annotations

import os

# one BLAS thread per process: the sessions run in worker processes (as encoding_model)
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse  # noqa: E402
import dataclasses
import json
import os
import warnings
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from typing import Dict, Optional, Sequence, Tuple

import matplotlib
import matplotlib.pyplot as plt
import matplotlib.ticker  # noqa: F401
import numpy as np
import pandas as pd

from shared import behavior as bu
from shared import config as cfg
from shared import coupling as cp
from shared import fip_sessions as fsn
from shared import iso
from shared import motion_energy as mem
from shared import signal as su
from shared import stats as st
from shared import style as sty
from shared import task_model as tm
from shared import trial_table as s4
from shared.selection import session_table_from_asset
from shared.sites import select_sites_with_me

__all__ = ["Settings", "SECTIONS", "run", "main", "plot_example", "plot_check", "plot_events", "plot_events_selfz",
           "plot_movement", "plot_model", "plot_kernels", "plot_tail", "plot_summary"]

NAME = "iso_control"
DATA_DIR = "/root/capsule/data/DANE_bilateral"
ME_ROOT = "/root/capsule/data/fip_motion_energy_aligned"
OUT_DIR = "/root/capsule/scratch/dane/r_iso_control"
STAGE_DIR = "/root/capsule/scratch/dane/reorg"      # stored stage outputs: read only

SECTIONS = {"check": "supporting", "events": "primary", "movement": "primary", "model": "primary",
            "tail": "primary", "summary": "primary"}
REGIONS = ("latNAcc", "PL")
SIG = {"latNAcc": "DA", "PL": "NE"}
TRACES = ("corrected", "uncorrected", "iso", "iso_selfz")
MAIN_TRACES = ("corrected", "uncorrected", "iso")
TRACE_LABEL = {"corrected": "corrected (stage trace)", "uncorrected": "uncorrected sensor", "iso": "Iso",
               "iso_selfz": "Iso, own SD"}
ISO_COLOR = "#009E73"
CTX_TASK = ["task: rewarded", "task: unrewarded", "task: no response"]
CTX_ITI = ["ITI: lick bout", "ITI: ME onset with licking", "ITI: ME onset without licking"]
CTX_KINDS = CTX_TASK + CTX_ITI
EVENTS = ["go cue", "rewarded outcome", "unrewarded outcome"]
MODEL_EVENTS = EVENTS + ["lick"]
MODELS = ["E", "L", "M", "E+L", "E+M", "L+M", "E+L+M"]


@dataclass(frozen=True)
class Settings:
    """Every analytic choice of A-1; each default is the stage's own."""
    fs: float = 20.0
    camera: str = "BottomCamera"
    me_norm: str = "floor_sd"
    onset_fs: float = 100.0
    min_sessions: int = 5
    regions: Tuple[str, ...] = REGIONS
    lick_refractory_s: float = 0.040
    # --- events (stage 1 section 3) ---
    instructed_s: float = 2.0
    lick_win: Tuple[float, float] = (-0.5, 1.0)
    pre_win: Tuple[float, float] = (-1.0, -0.2)
    resp_win: Tuple[float, float] = (0.0, 1.0)
    min_events: int = 3
    span_post_s: float = 10.0
    eta_lags: Tuple[float, float] = (-2.0, 3.0)
    events_in_grid: bool = True
    drop_auto_water: bool = True
    # --- movement (stage 2) ---
    maxlag_s: float = 4.0
    min_shift_s: float = 60.0
    bout_gap_s: float = 0.7
    bout_pad_s: float = 0.025
    outside_guard_s: float = 0.5
    # --- model (stage 3) ---
    kernel_s: Tuple[float, float] = (-1.0, 4.0)
    me_lags_s: Tuple[float, float] = (-1.0, 4.0)
    ridge: float = 1e-3
    n_folds: int = 5
    # --- tail (stage 6 section 1) ---
    tail_bins: Tuple[float, ...] = (5, 6, 7, 8, 10, 13, 20, 60)
    tail_min_bin: int = 20
    baseline_win: Tuple[float, float] = (-1.0, 0.0)
    tail_summary_bins: Tuple[float, float] = (5.0, 13.0)   #: the summary row averages these bins
    # --- example ---
    example_session: str = "818586_2026-01-20"
    example_span: Tuple[float, float] = (900.0, 960.0)

    def to_json(self) -> str:
        return json.dumps(dataclasses.asdict(self), indent=1)


class Counts:
    """n at every filter: section, step, sessions, sites, mice, n."""

    def __init__(self):
        self.rows = []

    def add(self, section, step, sessions=np.nan, sites=np.nan, mice=np.nan, n=np.nan):
        self.rows.append(dict(section=section, step=step, sessions=sessions, sites=sites, mice=mice, n=n))

    def frame(self):
        return pd.DataFrame(self.rows, columns=["section", "step", "sessions", "sites", "mice", "n"])


# ======================================================================================
# copied from signals_overview (stage 1): licks, events, responses
# ======================================================================================
def apply_refractory(rec, refractory_s):
    """Stage 1's lick filter: drop licks within ``refractory_s`` of the last kept lick (choice licks kept)."""
    le = rec["lick_events"].sort_values("timestamps", kind="stable")
    t = le["timestamps"].to_numpy(float)
    choice = rec["trials"]["choice_time_in_session"].to_numpy(float) \
        if "choice_time_in_session" in rec["trials"] else np.empty(0)
    keep = s4.refractory_mask(t, refractory_s, s4.choice_licks(t, choice))
    rec["licks_dropped"] = int((~keep).sum())
    rec["lick_events"] = le[keep]
    rec["licks"] = np.sort(le["timestamps"].to_numpy()[keep])
    return rec


def _lags(span, fs):
    return np.arange(span[0], span[1] + 1e-9, 1 / fs)


def _since_last(sorted_ev, t):
    t = np.asarray(t, float)
    j = np.searchsorted(sorted_ev, t, side="right") - 1
    d = np.full(len(t), np.inf)
    d[j >= 0] = t[j >= 0] - sorted_ev[j[j >= 0]]
    return d


def context_events(rec, s: Settings):
    """Stage 1's ``context_events`` (the six event kinds), without its timing table."""
    tr = rec["trials"]
    cues = tr["goCue_start_time_in_session"].to_numpy(float)
    resp = (tr["animal_response"] < 2).to_numpy()
    rewarded = tr["earned_reward"].fillna(0).astype(bool).to_numpy() & resp
    auto = tr["extra_reward"].fillna(0).astype(float).to_numpy() > 0
    span = (np.nanmin(cues), np.nanmax(cues) + s.span_post_s)
    if s.events_in_grid:
        span = (max(span[0], rec["t0"]), min(span[1], rec["t0"] + (rec["n"] - 1) / rec["fs"]))
    ok = np.isfinite(cues) & (cues >= span[0]) & (cues < span[1])
    if s.drop_auto_water:
        ok &= ~auto
    ev = {"task: rewarded": cues[ok & rewarded], "task: unrewarded": cues[ok & resp & ~rewarded],
          "task: no response": cues[ok & ~resp]}
    good_cues = np.sort(cues[np.isfinite(cues)])
    le = rec["lick_events"]
    bouts = bu.lick_bouts(le[(le.timestamps >= span[0]) & (le.timestamps < span[1])]).sort_values("onset")
    _, iti_bouts = bu.classify_bout_times(bouts["onset"], good_cues, go_response_window_s=s.instructed_s,
                                          iti_min_post_cue_s=s.instructed_s, iti_min_pre_next_s=0.0)
    ev["ITI: lick bout"] = iti_bouts
    licks = np.asarray(rec["licks"], float)
    on, off = bouts["onset"].to_numpy(float), bouts["offset"].to_numpy(float)
    k = np.clip(np.searchsorted(on, licks, side="right") - 1, 0, None)
    lick_iti = (np.searchsorted(on, licks, side="right") > 0) & (licks <= off[k] + 1e-9) & np.isin(on, iti_bouts)[k] \
        if len(on) else np.zeros(len(licks), bool)
    me_on = rec["me_onsets"] if rec["me_onsets"] is not None else np.empty(0)
    me_on = me_on[(me_on >= span[0]) & (me_on < span[1])]
    has_lick = su.near_any(me_on, licks, *s.lick_win)
    ctx = bu.label_context(me_on, tr, licks)
    ev["ITI: ME onset without licking"] = me_on[~has_lick & (ctx == "quiet")]
    after_cue = _since_last(good_cues, me_on) > s.instructed_s
    before_next = np.searchsorted(good_cues, me_on, side="right") < len(good_cues)
    i0 = np.searchsorted(licks, me_on + s.lick_win[0], side="left")
    i1 = np.searchsorted(licks, me_on + s.lick_win[1], side="right")
    all_iti = np.array([c > a and bool(lick_iti[a:c].all()) for a, c in zip(i0, i1)], bool)
    task_ctx = np.isin(ctx, ["rewarded", "unrewarded", "cue, no response"])
    ev["ITI: ME onset with licking"] = me_on[has_lick & after_cue & before_next & ~task_ctx & all_iti]
    return {kd: ev[kd] for kd in CTX_KINDS}


def _eta(x, rec, t, s):
    return np.nanmean(su.peri_event_grid(x, rec["t0"], s.fs, t, _lags(s.eta_lags, s.fs)), 0)


def _response(x, rec, t, s):
    return np.nanmean(su.window_mean_grid(x, rec["t0"], s.fs, t, *s.resp_win)
                      - su.window_mean_grid(x, rec["t0"], s.fs, t, *s.pre_win))


# ======================================================================================
# copied from encoding_model (stage 3): licks, column groups, cross-validated R^2
# ======================================================================================
def model_licks(rec, s: Settings):
    """``encoding_model.filtered_licks``: refractory filter, the responded trials' choice lick kept."""
    t = np.sort(np.asarray(rec["licks_all"], float))
    forced = s4.choice_licks(t, s4.trial_flags(rec["trials"])["choice_time"].to_numpy())
    return t[s4.refractory_mask(t, s.lick_refractory_s, keep=forced)]


def model_groups(s: Settings, n_events: int):
    """Column groups of ``[S | M]``: E (three task events), L (lick), M (ME lags); intercept index."""
    n_k = int(round(s.kernel_s[1] * s.fs)) - int(round(s.kernel_s[0] * s.fs))
    me_i = np.arange(int(round(s.me_lags_s[0] * s.fs)), int(round(s.me_lags_s[1] * s.fs)) + 1)
    icpt = n_events * n_k
    groups = {"E": np.arange(0, 3 * n_k), "L": np.arange(3 * n_k, 4 * n_k), "M": icpt + 1 + np.arange(len(me_i))}

    def cols(model):
        toks = [t for t in model.split("+") if t]
        return np.sort(np.r_[np.concatenate([groups[t] for t in toks]), icpt]).astype(int)
    return cols, groups, icpt, n_k, me_i


def fit_models(S, M, Y, s: Settings, models: Sequence[str], cols_of):
    """Cross-validated R^2 (``n_folds`` contiguous blocks, training Gram = full - fold, pooled SSE / SST around
    each training fold's mean: ``encoding_model.Fitter.r2_cv``) and full-session coefficients of each model."""
    Y = np.asarray(Y, float)
    n = len(Y)
    edges = np.linspace(0, n, s.n_folds + 1).astype(int)

    def gram(a, z):
        Sa, Ma, Ya = S[a:z], M[a:z], Y[a:z]
        SM = np.asarray(Sa.T @ Ma)
        G = np.block([[(Sa.T @ Sa).toarray(), SM], [SM.T, Ma.T @ Ma]])
        return G, np.r_[np.asarray(Sa.T @ Ya), Ma.T @ Ya]
    G, b = gram(0, n)
    ysum = Y.sum(0)
    folds = []
    for a, z in zip(edges[:-1], edges[1:]):
        Gf, bf = gram(a, z)
        yf = Y[a:z]
        folds.append((Gf, bf, np.einsum("ij,ij->j", yf, yf), yf.sum(0), z - a))
    r2, beta = {}, {}
    for m in models:
        c = cols_of(m)
        I = s.ridge * np.eye(len(c))
        sse = np.zeros(Y.shape[1])
        sst = np.zeros(Y.shape[1])
        for Gf, bf, yyf, sf, nf in folds:
            bt = np.linalg.solve((G - Gf)[np.ix_(c, c)] + I, (b - bf)[c])
            sse += yyf - 2 * np.einsum("ij,ij->j", bt, bf[c]) + np.einsum("ij,ij->j", bt, Gf[np.ix_(c, c)] @ bt)
            ybar = (ysum - sf) / (n - nf)
            sst += yyf - 2 * ybar * sf + nf * ybar ** 2
        r2[m] = 1.0 - sse / sst
        beta[m] = np.linalg.solve(G[np.ix_(c, c)] + I, b[c])
    return r2, beta


# ======================================================================================
# selection
# ======================================================================================
def select(s: Settings, data_dir: str, me_root: str, counts: Counts, sessions=None):
    """Stage 1-3 site rule (usable bottom-camera ME counts), DA and NE sites only."""
    table = session_table_from_asset(data_dir)
    if sessions is not None:
        table = table[table["ses_idx"].isin(set(sessions))]
    me_ok = set(mem.me_sessions(me_root, s.camera))
    log = []
    sites, load_rows, chans = select_sites_with_me(table, me_ok, None, s.min_sessions, need_me=True,
                                                   regions=list(cfg.REGION_ORDER), log=log)
    for step, n, a in log:
        counts.add("selection", f"site rule: {step}", sessions=n, mice=a)
    sites = sites[sites["region"].isin(s.regions)]
    chans = {k: [c for c in v if cfg.region_of(c) in s.regions] for k, v in chans.items()}
    chans = {k: v for k, v in chans.items() if v}
    for region in s.regions:
        g = sites[sites["region"] == region]
        nses = sum(any(cfg.region_of(c) == region for c in v) for v in chans.values())
        counts.add("selection", f"{SIG[region]} ({region}) sites kept", sessions=nses, sites=len(g),
                   mice=g["subject_id"].nunique())
    return table, sites, chans


def _region(ch):
    try:
        return cfg.region_of(ch)
    except Exception:  # noqa: BLE001 (a channel outside the config's map)
        return "other"


# ======================================================================================
# per session (worker)
# ======================================================================================
def _traces(rec, ch, grid):
    sig = iso.signal_sds(grid[ch])
    return {"corrected": np.asarray(rec["z"][ch], float), "uncorrected": sig["g_unc"], "iso": sig["iso"],
            "iso_selfz": iso.self_z(grid[ch]["iso"])}, float(np.max(np.abs(sig["g_cor"] - rec["z"][ch])))


def session_job(args) -> dict:
    """Read one session, attach the Iso cache, compute every section's per-session rows."""
    ses, subject, rows, chans_me, tail_rows, s, data_dir, me_root, cache_dir, sections = args
    warnings.simplefilter("ignore")
    rec = fsn.load_sessions(rows, [data_dir], fs=s.fs, window="stored", me_root=me_root, camera=s.camera,
                            me_norm=s.me_norm, onset_fs=s.onset_fs, trial_cols=s4.TRIAL_COLS, verbose=False)[0]
    rec["licks_all"] = np.sort(np.asarray(rec["licks"], float))
    apply_refractory(rec, s.lick_refractory_s)
    want = sorted(set(chans_me) | (set(tail_rows["channel"]) if tail_rows is not None else set()))
    grid = iso.on_grid(rec, cache_dir, want)
    out = dict(session=ses, subject=str(subject), check=[], events=[], eta=[], movement=[], xc=[], model=[],
               kern=[], tail=[], example=None)
    tr = {}
    for ch in want:
        if ch not in grid:
            out["check"].append(dict(session=ses, subject=str(subject), channel=ch, cached=False))
            continue
        tr[ch], dmax = _traces(rec, ch, grid)
        out["check"].append(dict(session=ses, subject=str(subject), channel=ch, region=cfg.region_of(ch),
                                 cached=True, max_abs_diff_z=dmax, sd_iso_sig=float(np.std(tr[ch]["iso"], ddof=1)),
                                 sd_unc_sig=float(np.std(tr[ch]["uncorrected"], ddof=1)),
                                 r_iso_cor=float(np.corrcoef(tr[ch]["iso"], tr[ch]["corrected"])[0, 1]),
                                 r_iso_unc=float(np.corrcoef(tr[ch]["iso"], tr[ch]["uncorrected"])[0, 1])))
    has_me = rec["me_status"] == "ok"
    use = [c for c in chans_me if c in tr] if has_me else []
    meta = lambda ch: dict(session=ses, subject=str(subject), site=cfg.site_id(subject, ch),  # noqa: E731
                           region=cfg.region_of(ch))

    if "events" in sections and use:
        ev = context_events(rec, s)
        for ch in use:
            for kind, t in ev.items():
                for trace, x in tr[ch].items():
                    r = dict(meta(ch), kind=kind, trace=trace, n_events=len(t), response=np.nan)
                    if len(t) >= s.min_events:
                        r["response"] = _response(x, rec, t, s)
                        out["eta"].append(dict(meta(ch), kind=kind, trace=trace, eta=_eta(x, rec, t, s)))
                    out["events"].append(r)

    if "movement" in sections and use:
        raw = rec["me_raw"]
        fin = np.isfinite(raw)
        i0, i1 = int(np.argmax(fin)), len(raw) - int(np.argmax(fin[::-1]))
        r_ = raw[i0:i1].copy()
        bad = ~np.isfinite(r_)
        if bad.any():
            r_[bad] = np.interp(np.flatnonzero(bad), np.flatnonzero(~bad), r_[~bad])
        me = mem.normalise_me(r_, s.me_norm)
        t = rec["t0"] + np.arange(i0, i1) / s.fs
        inside, outside, _ = cp.bout_masks(rec["licks_all"], t, s.bout_gap_s, s.bout_pad_s, s.outside_guard_s)
        masks = {"all": np.ones(len(t), bool), "in": inside, "out": outside}
        n = len(t)
        K = int(round(s.maxlag_s * s.fs))
        k_lag = np.r_[np.arange(n - K, n), np.arange(0, K + 1)]
        lo = int(s.min_shift_s * s.fs)
        null_k = np.arange(lo, n - lo)
        for ch in use:
            for trace in MAIN_TRACES:
                x = tr[ch][trace][i0:i1]
                for mname, m in masks.items():
                    xc = cp.masked_circular_r(x, me, m)
                    null = xc[null_k]
                    r0 = xc[0]
                    # slope of the trace (signal SDs) on z-scored ME = r x the trace's SD in the mask: the coupling
                    # on the stage's axis (r alone is scale-free, so a small Iso with a large r looks larger than it is)
                    sd_x = float(np.std(x[m], ddof=1)) if m.sum() > 2 else np.nan
                    out["movement"].append(dict(meta(ch), trace=trace, mask=mname, n_samples=int(m.sum()), r0=r0,
                                                sd_trace=sd_x, slope_sig=r0 * sd_x,
                                                null_sd=float(np.nanstd(null)),
                                                p_r0=float((1 + np.sum(np.abs(null) >= abs(r0))) / (1 + np.isfinite(null).sum()))
                                                if np.isfinite(r0) else np.nan))
                    out["xc"].append(dict(meta(ch), trace=trace, mask=mname, xc=xc[k_lag]))

    if "model" in sections and use:
        pair = {"da": rec["z"][use[0]], "ne": rec["z"][use[0]], "t0": rec["t0"], "fs": rec["fs"],
                "trials": rec["trials"], "licks": model_licks(rec, s), "me": rec["me"]}
        S = tm.event_design(pair, s.kernel_s, tm.task_events(pair, MODEL_EVENTS))
        M = tm.lagged_columns(rec["me"], s.fs, s.me_lags_s)
        cols_of, groups, icpt, n_k, me_i = model_groups(s, len(MODEL_EVENTS))
        keys = [(ch, trace) for ch in use for trace in MAIN_TRACES]
        Y = np.column_stack([tr[ch][trace] for ch, trace in keys])
        r2, beta = fit_models(S, M, Y, s, MODELS, cols_of)
        full_cols = cols_of("E+L+M")
        pos = {c: k for k, c in enumerate(full_cols)}
        kt = np.arange(int(round(s.kernel_s[0] * s.fs)), int(round(s.kernel_s[1] * s.fs))) / s.fs
        for j, (ch, trace) in enumerate(keys):
            r = dict(meta(ch), trace=trace, n_samples=rec["n"], var=float(np.var(Y[:, j], ddof=1)))
            for m in MODELS:
                r[f"R2cv[{m}]"] = r2[m][j]
            out["model"].append(r)
            B = beta["E+L+M"][:, j]
            for name, idx, lags in [("ME", groups["M"], me_i / s.fs), ("lick", groups["L"], kt)] + \
                    [(e, np.arange(k * n_k, (k + 1) * n_k), kt) for k, e in enumerate(EVENTS)]:
                out["kern"].append(dict(meta(ch), trace=trace, regressor=name, lag=lags,
                                        weight=B[[pos[c] for c in idx]]))

    if "tail" in sections and tail_rows is not None and len(tail_rows):
        cue = tail_rows["go_cue_time"].to_numpy(float)
        for ch, g in tail_rows.groupby("channel"):
            if ch not in tr:
                continue
            idx = g.index
            for trace in MAIN_TRACES:
                pre = su.window_mean_grid(tr[ch][trace], rec["t0"], s.fs, g["go_cue_time"].to_numpy(float),
                                          *s.baseline_win)
                out["tail"].append(pd.DataFrame(dict(session=ses, subject=str(subject), site=g["site"].to_numpy(),
                                                     region=g["region"].to_numpy(), trial=g["trial"].to_numpy(),
                                                     trace=trace, pre=pre, pre_stage=g["pre"].to_numpy(),
                                                     since_outcome=g["since_outcome"].to_numpy(),
                                                     R=g["prev_rewarded"].to_numpy(float))))
        del cue

    if ses == s.example_session and use:
        a, b = s.example_span
        t = rec["t0"] + np.arange(rec["n"]) / s.fs
        sl = (t >= a) & (t <= b)
        ex = dict(t=t[sl], me=rec["me"][sl] if has_me else None, licks=rec["licks"][(rec["licks"] >= a) & (rec["licks"] <= b)],
                  cues=rec["trials"]["goCue_start_time_in_session"].to_numpy(float), traces={})
        for ch in use:
            ex["traces"][ch] = {k: v[sl] for k, v in tr[ch].items()}
        out["example"] = ex
    return out


# ======================================================================================
# aggregation
# ======================================================================================
def _mice(df, value, keys):
    """session -> site -> mouse means of ``value`` within ``keys``."""
    site = df.groupby(keys + ["subject", "site"], observed=True)[value].mean().reset_index()
    return site.groupby(keys + ["subject"], observed=True)[value].mean().reset_index()


def _summ(mouse, value, keys):
    rows = []
    for k, g in mouse.groupby(keys, observed=True):
        v = g[value].to_numpy(float)
        m, p, n = st.wilcoxon_animals(v)
        rows.append(dict(zip(keys, k if isinstance(k, tuple) else (k,)), mean=m,
                         sem=np.nanstd(v, ddof=1) / np.sqrt(n) if n > 1 else np.nan, p=p, n_mice=n,
                         n_positive=int((v > 0).sum())))
    return pd.DataFrame(rows)


def _stack_traces(rows, col, keys):
    """Per-session arrays -> site means -> mouse means; long table with ``lag_i`` index."""
    d = pd.DataFrame(rows)
    if d.empty:
        return d
    out = []
    for k, g in d.groupby(keys + ["subject"], observed=True):
        sites = [np.nanmean(np.stack(gs[col].to_list()), 0) for _, gs in g.groupby("site")]
        out.append(dict(zip(keys + ["subject"], k), arr=np.nanmean(np.stack(sites), 0)))
    return pd.DataFrame(out)


def run(settings: Settings = Settings(), data_dir: str = DATA_DIR, me_root: str = ME_ROOT,
        cache_dir: str = iso.CACHE_DIR, stage_dir: str = STAGE_DIR, sections=None, n_jobs: int = 4,
        sessions=None) -> Dict[str, pd.DataFrame]:
    """All sections; returns tidy tables (``counts`` included). No plotting."""
    s = settings
    secs = list(SECTIONS) if sections is None else list(sections)
    counts = Counts()
    index = iso.read_index(cache_dir)
    for status, g in index.drop_duplicates("ses_idx").groupby("status"):
        counts.add("cache", f"sessions {status} in the Iso cache", sessions=len(g), mice=g["subject_id"].nunique())
    ok = index[index["status"] == "ok"]
    counts.add("cache", "channels (session x fibre) in the cache", sessions=ok["ses_idx"].nunique(),
               mice=ok["subject_id"].nunique(), n=len(ok))
    table, sites, chans = select(s, data_dir, me_root, counts, sessions)

    # stage 6's stored trial rows (read only): included site-trials, previous trial responded
    tail = None
    if "tail" in secs:
        st6 = pd.read_parquet(os.path.join(stage_dir, "precue_state", "site_trials.parquet"))
        if sessions is not None:
            st6 = st6[st6["session"].isin(set(sessions))]
        counts.add("tail", "stage 6 site_trials rows (stored)", sessions=st6["session"].nunique(),
                   mice=st6["subject"].nunique(), n=len(st6))
        st6 = st6[st6["region"].isin(s.regions)]
        counts.add("tail", "DA (latNAcc) and NE (PL) rows", sessions=st6["session"].nunique(),
                   sites=st6["site"].nunique(), mice=st6["subject"].nunique(), n=len(st6))
        st6 = st6[st6["include"]]
        counts.add("tail", "included (stage 6: fip_19 rule, >= 50 trials per session x site)",
                   sessions=st6["session"].nunique(), sites=st6["site"].nunique(), mice=st6["subject"].nunique(),
                   n=len(st6))
        st6 = st6[st6["prev_responded"] & np.isfinite(st6["since_outcome"]) & np.isfinite(st6["pre"])]
        counts.add("tail", "previous trial responded, finite pre and time since outcome",
                   sessions=st6["session"].nunique(), sites=st6["site"].nunique(), mice=st6["subject"].nunique(),
                   n=len(st6))
        tail = st6.reset_index(drop=True)

    ses_all = sorted(set(chans) | (set(tail["session"]) if tail is not None else set()))
    jobs = []
    for x in ses_all:
        rows = table[table["ses_idx"] == x][["ses_idx", "subject_id", "channel"]]
        jobs.append((x, rows["subject_id"].iloc[0], rows, chans.get(x, []),
                     tail[tail["session"] == x] if tail is not None else None, s, data_dir, me_root, cache_dir, secs))
    print(f"{len(jobs)} sessions to read")
    if n_jobs > 1:
        with ProcessPoolExecutor(n_jobs) as ex:
            outs = list(ex.map(session_job, jobs, chunksize=2))
    else:
        outs = [session_job(j) for j in jobs]
    res = {}
    chk = pd.DataFrame([r for o in outs for r in o["check"]])
    res["check_sessions"] = chk
    counts.add("check", "site channels read / not in the cache", sessions=chk["session"].nunique(),
               n=f"{int(chk['cached'].sum())} / {int((~chk['cached']).sum())}")
    counts.add("check", "largest |corrected from cache - stage z| on the grid", n=float(chk["max_abs_diff_z"].max()))
    beta = index[index["status"] == "ok"].copy()
    beta["region"] = beta["channel"].map(_region)
    res["cache_index"] = beta
    example = next((o["example"] for o in outs if o["example"] is not None), None)
    res["_example"] = example

    if "events" in secs:
        ev = pd.DataFrame([r for o in outs for r in o["events"]])
        res["events_sessions"] = ev
        for kind in CTX_KINDS:
            g = ev[(ev["kind"] == kind) & (ev["trace"] == "corrected")]
            for region in s.regions:
                gr = g[g["region"] == region]
                gv = gr[gr["response"].notna()]
                counts.add("events", f"{SIG[region]} {kind}: site-sessions with >= {s.min_events} events / events",
                           sessions=gv["session"].nunique(), sites=gv["site"].nunique(), mice=gv["subject"].nunique(),
                           n=int(gv["n_events"].sum()))
        mouse = _mice(ev.dropna(subset=["response"]), "response", ["region", "kind", "trace"])
        res["events_mouse"] = mouse
        res["events_summary"] = _summ(mouse, "response", ["region", "kind", "trace"])
        eta = _stack_traces([r for o in outs for r in o["eta"]], "eta", ["region", "kind", "trace"])
        res["_eta"] = eta
        lags = _lags(s.eta_lags, s.fs)
        res["events_traces"] = pd.concat([pd.DataFrame(dict(region=r.region, kind=r.kind, trace=r.trace,
                                                            subject=r.subject, lag_s=lags, value=r.arr))
                                          for r in eta.itertuples()], ignore_index=True)
    if "movement" in secs:
        mv = pd.DataFrame([r for o in outs for r in o["movement"]])
        res["movement_sessions"] = mv
        for region in s.regions:
            g = mv[(mv["region"] == region) & (mv["trace"] == "corrected") & (mv["mask"] == "all")]
            counts.add("movement", f"{SIG[region]}: site-sessions with usable ME", sessions=g["session"].nunique(),
                       sites=g["site"].nunique(), mice=g["subject"].nunique())
        mouse = _mice(mv, "r0", ["region", "trace", "mask"])
        res["movement_mouse"] = mouse.merge(_mice(mv, "slope_sig", ["region", "trace", "mask"]),
                                            on=["region", "trace", "mask", "subject"])
        res["movement_summary"] = _summ(mouse, "r0", ["region", "trace", "mask"])
        res["movement_slope_summary"] = _summ(res["movement_mouse"], "slope_sig", ["region", "trace", "mask"])
        sig_frac = mv.assign(sig=mv["p_r0"] < 0.05).groupby(["region", "trace", "mask"])["sig"].mean()
        res["movement_summary"] = res["movement_summary"].merge(
            sig_frac.rename("frac_sessions_p05").reset_index(), on=["region", "trace", "mask"])
        xc = _stack_traces([r for o in outs for r in o["xc"]], "xc", ["region", "trace", "mask"])
        K = int(round(s.maxlag_s * s.fs))
        lags = np.arange(-K, K + 1) / s.fs
        res["movement_xcorr"] = pd.concat([pd.DataFrame(dict(region=r.region, trace=r.trace, mask=r.mask,
                                                             subject=r.subject, lag_s=lags, value=r.arr))
                                           for r in xc.itertuples()], ignore_index=True)
    if "model" in secs:
        md = pd.DataFrame([r for o in outs for r in o["model"]])
        full = md["R2cv[E+L+M]"]
        md["ME added last"] = full - md["R2cv[E+L]"]
        md["licks added last"] = full - md["R2cv[E+M]"]
        md["events added last"] = full - md["R2cv[L+M]"]
        md["ME alone"] = md["R2cv[M]"]
        md["events alone"] = md["R2cv[E]"]
        md["licks alone"] = md["R2cv[L]"]
        md["all three"] = full
        meas = ["ME added last", "licks added last", "events added last", "ME alone", "licks alone", "events alone",
                "all three"]
        # explained variance in signal SD^2 (R^2 x the trace's variance in signal SDs; the corrected trace has 1):
        # R^2 alone is relative to each trace's own variance, which for Iso is small
        for q in list(meas):
            md[f"{q} [signal SD²]"] = md[q] * md["var"]
        meas += [f"{q} [signal SD²]" for q in meas]
        res["model_sessions"] = md
        for region in s.regions:
            g = md[(md["region"] == region) & (md["trace"] == "corrected")]
            counts.add("model", f"{SIG[region]}: site x session fits", sessions=g["session"].nunique(),
                       sites=g["site"].nunique(), mice=g["subject"].nunique(), n=len(g))
        long = md.melt(id_vars=["session", "subject", "site", "region", "trace"], value_vars=meas,
                       var_name="measure", value_name="value")
        mouse = _mice(long, "value", ["region", "trace", "measure"])
        res["model_mouse"] = mouse
        res["model_summary"] = _summ(mouse, "value", ["region", "trace", "measure"])
        kern = _stack_traces([r for o in outs for r in o["kern"]], "weight", ["region", "trace", "regressor"])
        lag_of = {r["regressor"]: r["lag"] for o in outs for r in o["kern"][:6]}
        res["model_kernels"] = pd.concat([pd.DataFrame(dict(region=r.region, trace=r.trace, regressor=r.regressor,
                                                            subject=r.subject, lag_s=lag_of[r.regressor], value=r.arr))
                                          for r in kern.itertuples()], ignore_index=True)
    if "tail" in secs:
        tl = pd.concat([d for o in outs for d in o["tail"]], ignore_index=True)
        cor = tl[tl["trace"] == "corrected"]
        counts.add("tail", "rows matched to a cached trace (per trace)", sessions=tl["session"].nunique(),
                   sites=tl["site"].nunique(), mice=tl["subject"].nunique(), n=len(cor))
        counts.add("tail", "largest |corrected pre - stage 6 stored pre|",
                   n=float(np.nanmax(np.abs(cor["pre"] - cor["pre_stage"]))))
        tl["tbin"] = pd.cut(tl["since_outcome"], list(s.tail_bins))
        mm = (tl.groupby(["region", "trace", "R", "tbin", "subject"], observed=True)
              .agg(pre=("pre", "mean"), n=("pre", "size")).reset_index())
        n_before = len(mm)
        mm = mm[mm["n"] >= s.tail_min_bin]
        counts.add("tail", f"mouse x bin x outcome cells with >= {s.tail_min_bin} trials (of all cells, per trace)",
                   n=f"{len(mm) // len(MAIN_TRACES)} of {n_before // len(MAIN_TRACES)}")
        res["tail_bins"] = mm
        piv = mm.pivot_table(index=["region", "trace", "tbin", "subject"], columns="R", values="pre",
                             observed=True).dropna()
        piv["diff"] = piv[1.0] - piv[0.0]
        dm = piv.reset_index()[["region", "trace", "tbin", "subject", "diff"]]
        dm["tbin"] = dm["tbin"].astype(str)
        res["tail_diff_mouse"] = dm
        res["tail_diff"] = _summ(dm, "diff", ["region", "trace", "tbin"])
        lo, hi = s.tail_summary_bins
        keep = [str(b) for b in pd.cut(pd.Series([]), list(s.tail_bins)).cat.categories
                if b.left >= lo and b.right <= hi]
        avg = dm[dm["tbin"].isin(keep)].groupby(["region", "trace", "subject"])["diff"].mean().reset_index()
        avg["tbin"] = f"{lo:g}-{hi:g} s (mean of bins)"
        res["tail_diff"] = pd.concat([res["tail_diff"], _summ(avg, "diff", ["region", "trace", "tbin"])],
                                     ignore_index=True)
    res["counts"] = counts.frame()
    if "summary" in secs:
        res["summary"] = summary_table(res)
    return res


def summary_table(res) -> pd.DataFrame:
    """One row per headline quantity x signal: corrected, uncorrected, Iso (mouse means) and Iso / corrected."""
    rows = []

    def add(section, quantity, region, tab, filt, col="mean"):
        g = tab
        for k, v in filt.items():
            g = g[g[k] == v]
        g = g[g["region"] == region].set_index("trace")
        if not set(MAIN_TRACES) <= set(g.index):
            return
        r = dict(section=section, quantity=quantity, signal=SIG[region])
        for t in MAIN_TRACES:
            r[t] = g.at[t, col]
            r[f"{t} mice +"] = f"{g.at[t, 'n_positive']}/{g.at[t, 'n_mice']}"
            r[f"{t} p"] = g.at[t, "p"]
        r["iso / corrected"] = r["iso"] / r["corrected"] if r["corrected"] else np.nan
        r["uncorrected / corrected"] = r["uncorrected"] / r["corrected"] if r["corrected"] else np.nan
        rows.append(r)
    for region in REGIONS:
        if "events_summary" in res:
            for kind in CTX_KINDS:
                add("events (stage 1)", f"response, {kind}", region, res["events_summary"], {"kind": kind})
        if "movement_summary" in res:
            for m, lab in (("all", "all time"), ("in", "inside lick bouts"), ("out", "outside lick bouts")):
                add("movement (stage 2)", f"r with ME, lag 0, {lab}", region, res["movement_summary"], {"mask": m})
                add("movement (stage 2)", f"slope on z-scored ME (r x SD, signal SDs), {lab}", region,
                    res["movement_slope_summary"], {"mask": m})
        if "model_summary" in res:
            for q in ("ME alone", "ME added last", "licks added last", "events added last", "all three",
                      "ME alone [signal SD²]", "ME added last [signal SD²]", "licks added last [signal SD²]",
                      "all three [signal SD²]"):
                add("model (stage 3)", f"cv R², {q}", region, res["model_summary"], {"measure": q})
        if "tail_diff" in res:
            for b in res["tail_diff"]["tbin"].unique():
                if b in ("(5, 6]", "(8, 10]", "(13, 20]") or "mean" in b:
                    add("tail (stage 6)", f"pre-cue, reward − no reward, {b} s after the outcome", region,
                        res["tail_diff"], {"tbin": b})
    return pd.DataFrame(rows)


# ======================================================================================
# plots
# ======================================================================================
TRACE_STYLE = {"corrected": dict(ls="-", lw=1.8), "uncorrected": dict(ls="--", lw=1.4),
               "iso": dict(ls="-", lw=1.4), "iso_selfz": dict(ls=":", lw=1.4)}


def _color(region, trace):
    return ISO_COLOR if trace.startswith("iso") else sty.region_color[region]


def _style(ax):
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    ax.tick_params(labelsize=8)


def _band(ax, x, arr, color, label=None, **kw):
    arr = np.atleast_2d(np.stack(arr))
    m = np.nanmean(arr, 0)
    se = np.nanstd(arr, 0, ddof=1) / np.sqrt(np.sum(np.isfinite(arr), 0)) if len(arr) > 1 else 0 * m
    ax.plot(x, m, color=color, label=label, **kw)
    ax.fill_between(x, m - se, m + se, color=color, alpha=0.18, lw=0)


def plot_example(tables, ax=None):
    """Raw: one session, 60 s: ME, then per site the corrected, uncorrected and Iso traces (signal SDs)."""
    ex = tables["_example"]
    chs = list(ex["traces"])
    fig, axs = plt.subplots(1 + len(chs), 1, figsize=(9, 1.8 * (1 + len(chs))), sharex=True)
    t = ex["t"]
    axs[0].plot(t, ex["me"], color="0.25", lw=1)
    axs[0].set_ylabel("ME (SD > floor)", fontsize=8)
    for c in ex["cues"]:
        if t[0] <= c <= t[-1]:
            for a in axs:
                a.axvline(c, color="0.6", lw=0.8, ls=":")
    axs[0].plot(ex["licks"], np.full(len(ex["licks"]), np.nanmax(ex["me"]) * 1.05), "|", color="k", ms=5)
    for a, ch in zip(axs[1:], chs):
        region = cfg.region_of(ch)
        for trace in MAIN_TRACES:
            a.plot(t, ex["traces"][ch][trace], color=_color(region, trace), label=TRACE_LABEL[trace],
                   **TRACE_STYLE[trace])
        a.set_ylabel(f"{SIG[region]} {ch}\n(signal SDs)", fontsize=8)
        a.legend(fontsize=7, frameon=False, loc="upper right", ncol=3)
    axs[-1].set_xlabel("session time (s); dotted = go cue; ticks = licks", fontsize=8)
    for a in axs:
        _style(a)
    fig.suptitle(f"Raw: {tables['settings_example']} — corrected vs uncorrected vs Iso", fontsize=9)
    fig.tight_layout()
    return fig


def plot_check(tables, ax=None):
    """Raw: iso coefficient beta and Iso's SD in signal SDs, per site-session, by region."""
    chk = tables["check_sessions"]
    idx = tables["cache_index"]
    fig, axs = plt.subplots(1, 3, figsize=(11, 3.2))
    for k, region in enumerate(REGIONS):
        b = idx[idx["region"] == region]["beta"]
        axs[0].hist(b, bins=np.linspace(0, 3.4, 35), color=sty.region_color[region], alpha=0.6,
                    label=f"{SIG[region]} ({(b == 0).mean():.0%} at 0, n {len(b)})")
        g = chk[chk["region"] == region]
        axs[1].hist(g["sd_iso_sig"], bins=np.logspace(-2, 1, 40), color=sty.region_color[region], alpha=0.6,
                    label=SIG[region])
        axs[2].hist(g["r_iso_unc"], bins=np.linspace(-1, 1, 41), color=sty.region_color[region], alpha=0.6,
                    label=SIG[region])
    axs[0].set_xlabel("iso coefficient β (pipeline)", fontsize=8)
    axs[1].set_xscale("log")
    axs[1].set_xlabel("SD of Iso, in signal SDs", fontsize=8)
    axs[2].set_xlabel("r(Iso, uncorrected sensor), whole session", fontsize=8)
    for a in axs:
        a.set_ylabel("site-sessions", fontsize=8)
        a.legend(fontsize=7, frameon=False)
        _style(a)
    fig.tight_layout()
    return fig


def _events_fig(tables, traces, title):
    eta = tables["_eta"]
    lags = None
    fig, axs = plt.subplots(2, len(CTX_KINDS), figsize=(16, 5.2), sharex=True, sharey="row")
    for i, region in enumerate(REGIONS):
        for j, kind in enumerate(CTX_KINDS):
            a = axs[i, j]
            for trace in traces:
                g = eta[(eta["region"] == region) & (eta["kind"] == kind) & (eta["trace"] == trace)]
                if g.empty:
                    continue
                arr = g["arr"].to_list()
                lags = np.linspace(-2, 3, len(arr[0]))
                _band(a, lags, arr, _color(region, trace), TRACE_LABEL[trace], **TRACE_STYLE[trace])
            a.axvline(0, color="0.6", lw=0.8)
            a.axhline(0, color="0.8", lw=0.6)
            if i == 0:
                a.set_title(kind.replace("ITI", "between trials"), fontsize=8)
            if j == 0:
                a.set_ylabel(f"{SIG[region]} ({region})", fontsize=9)
            _style(a)
    axs[0, 0].legend(fontsize=7, frameon=False)
    for a in axs[1]:
        a.set_xlabel("s from event", fontsize=8)
    fig.suptitle(title, fontsize=9)
    fig.tight_layout()
    return fig


def plot_events(tables, ax=None):
    return _events_fig(tables, MAIN_TRACES, "Stage 1 events: mean ± SEM over mice; y in signal SDs "
                                            "(corrected = stage z; uncorrected and Iso scaled by the corrected SD)")


def plot_events_selfz(tables, ax=None):
    return _events_fig(tables, ("corrected", "iso_selfz"), "Secondary: Iso z-scored by its own SD (inflates Iso: "
                                                           "its SD is mostly noise)")


def plot_movement(tables, ax=None):
    xc = tables["movement_xcorr"]
    fig, axs = plt.subplots(2, 3, figsize=(11, 5.4), sharex=True, sharey="row")
    for i, region in enumerate(REGIONS):
        for j, (m, lab) in enumerate((("all", "all time"), ("in", "inside lick bouts"), ("out", "outside lick bouts"))):
            a = axs[i, j]
            for trace in MAIN_TRACES:
                g = xc[(xc["region"] == region) & (xc["mask"] == m) & (xc["trace"] == trace)]
                arr = [gg["value"].to_numpy() for _, gg in g.groupby("subject")]
                lags = g[g["subject"] == g["subject"].iloc[0]]["lag_s"].to_numpy()
                _band(a, lags, arr, _color(region, trace), TRACE_LABEL[trace], **TRACE_STYLE[trace])
            a.axvline(0, color="0.6", lw=0.8)
            a.axhline(0, color="0.8", lw=0.6)
            if i == 0:
                a.set_title(lab, fontsize=9)
            if j == 0:
                a.set_ylabel(f"{SIG[region]}: r with ME", fontsize=9)
            _style(a)
    axs[0, 0].legend(fontsize=7, frameon=False)
    for a in axs[1]:
        a.set_xlabel("lag (s; + = signal later than ME)", fontsize=8)
    fig.tight_layout()
    return fig


def plot_model(tables, ax=None):
    mm = tables["model_mouse"]
    meas = ["ME alone", "ME added last", "licks added last", "events added last"]
    fig, axs = plt.subplots(1, 2, figsize=(11, 3.6))
    rng = np.random.default_rng(0)
    for a, region in zip(axs, REGIONS):
        for j, q in enumerate(meas):
            for k, trace in enumerate(MAIN_TRACES):
                v = mm[(mm["region"] == region) & (mm["measure"] == q) & (mm["trace"] == trace)]["value"].to_numpy()
                x = j + (k - 1) * 0.25
                c = _color(region, trace)
                a.bar(x, np.mean(v), 0.22, color=c, alpha=0.35 if trace != "corrected" else 0.7,
                      hatch="//" if trace == "uncorrected" else None, edgecolor=c,
                      label=TRACE_LABEL[trace] if j == 0 else None)
                a.plot(x + rng.uniform(-0.06, 0.06, len(v)), v, "o", ms=2.5, color="0.2")
        a.set_xticks(range(len(meas)))
        a.set_xticklabels(meas, fontsize=8)
        a.axhline(0, color="0.6", lw=0.6)
        a.set_ylabel("cross-validated R²", fontsize=8)
        a.set_title(f"{SIG[region]} ({region}); dots = mice", fontsize=9)
        a.legend(fontsize=7, frameon=False)
        _style(a)
    fig.tight_layout()
    return fig


def plot_kernels(tables, ax=None):
    kn = tables["model_kernels"]
    regs = ["ME", "lick", "go cue", "rewarded outcome"]
    fig, axs = plt.subplots(2, len(regs), figsize=(13, 5.2), sharex=False)
    for i, region in enumerate(REGIONS):
        for j, rg in enumerate(regs):
            a = axs[i, j]
            for trace in MAIN_TRACES:
                g = kn[(kn["region"] == region) & (kn["regressor"] == rg) & (kn["trace"] == trace)]
                arr = [gg["value"].to_numpy() for _, gg in g.groupby("subject")]
                lags = g[g["subject"] == g["subject"].iloc[0]]["lag_s"].to_numpy()
                _band(a, lags, arr, _color(region, trace), TRACE_LABEL[trace], **TRACE_STYLE[trace])
            a.axvline(0, color="0.6", lw=0.8)
            a.axhline(0, color="0.8", lw=0.6)
            if i == 0:
                a.set_title(f"{rg} kernel (full model)", fontsize=9)
            if j == 0:
                a.set_ylabel(f"{SIG[region]}: weight (signal SDs per unit)", fontsize=8)
            _style(a)
    axs[0, 0].legend(fontsize=7, frameon=False)
    for a in axs[1]:
        a.set_xlabel("lag (s)", fontsize=8)
    fig.tight_layout()
    return fig


def plot_tail(tables, ax=None):
    d = tables["tail_diff"]
    d = d[~d["tbin"].str.contains("mean")]
    fig, axs = plt.subplots(1, 2, figsize=(10, 3.4), sharey=True)
    for a, region in zip(axs, REGIONS):
        for trace in MAIN_TRACES:
            g = d[(d["region"] == region) & (d["trace"] == trace)]
            mids = [np.mean([float(x) for x in b.strip("(]").split(",")]) for b in g["tbin"]]
            o = np.argsort(mids)
            x = np.array(mids)[o]
            m, se = g["mean"].to_numpy()[o], g["sem"].to_numpy()[o]
            a.errorbar(x, m, se, color=_color(region, trace), label=TRACE_LABEL[trace], capsize=2,
                       marker="o", ms=3, **TRACE_STYLE[trace])
        a.axhline(0, color="0.6", lw=0.6)
        a.set_xscale("log")
        a.set_xticks([5, 7, 10, 15, 30])
        a.set_xticklabels(["5", "7", "10", "15", "30"])
        a.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
        a.set_xlabel("time since the last outcome at the go cue (s, bin centre)", fontsize=8)
        a.set_title(f"{SIG[region]}: pre-cue level, after reward − after no reward", fontsize=9)
        a.legend(fontsize=7, frameon=False)
        _style(a)
    axs[0].set_ylabel("signal SDs (mean ± SEM over mice)", fontsize=8)
    fig.tight_layout()
    return fig


def plot_summary(tables, ax=None):
    sm = tables["summary"]
    fig, axs = plt.subplots(1, 2, figsize=(12, 0.32 * len(sm) / 2 + 1.5), sharex=True)
    for a, sig in zip(axs, ("DA", "NE")):
        g = sm[(sm["signal"] == sig) & sm["section"].isin(["events (stage 1)", "tail (stage 6)"])].reset_index(drop=True)
        y = np.arange(len(g))[::-1]
        for trace, off in zip(MAIN_TRACES, (0.22, 0, -0.22)):
            a.barh(y + off, g[trace], 0.2, color=_color("latNAcc" if sig == "DA" else "PL", trace),
                   alpha=0.8 if trace != "uncorrected" else 0.45, label=TRACE_LABEL[trace])
        a.set_yticks(y)
        a.set_yticklabels([q.replace("response, ", "").replace("pre-cue, ", "") for q in g["quantity"]], fontsize=7)
        a.axvline(0, color="0.5", lw=0.6)
        a.set_xlabel("signal SDs (mouse mean)", fontsize=8)
        a.set_title(sig, fontsize=9)
        a.legend(fontsize=7, frameon=False)
        _style(a)
    fig.tight_layout()
    return fig


FIGURES = {"fig1_example": ("check", plot_example), "fig2_check": ("check", plot_check),
           "fig3_events": ("events", plot_events), "fig3b_events_iso_selfz": ("events", plot_events_selfz),
           "fig4_movement": ("movement", plot_movement), "fig5_model": ("model", plot_model),
           "fig5b_kernels": ("model", plot_kernels), "fig6_tail": ("tail", plot_tail),
           "fig7_summary": ("summary", plot_summary)}


def main(out_dir: str = OUT_DIR, settings: Settings = Settings(), data_dir: str = DATA_DIR, me_root: str = ME_ROOT,
         cache_dir: str = iso.CACHE_DIR, sections=None, n_jobs: int = 4, sessions=None, figures: bool = True) -> dict:
    """Run, then write tables (CSV), figures (PNG) and ``settings.json`` to ``out_dir``."""
    matplotlib.use("Agg")
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "settings.json"), "w") as fh:
        fh.write(settings.to_json())
    res = run(settings, data_dir, me_root, cache_dir, STAGE_DIR, sections, n_jobs, sessions)
    res["settings_example"] = settings.example_session
    for k, v in res.items():
        if k.startswith("_") or not isinstance(v, pd.DataFrame):
            continue
        v.to_csv(os.path.join(out_dir, f"{k}.csv"), index=False)
    if figures:
        secs = list(SECTIONS) if sections is None else list(sections)
        for name, (sec, fn) in FIGURES.items():
            if sec not in secs:
                continue
            try:
                fig = fn(res)
            except (KeyError, TypeError, IndexError) as e:
                print(f"  figure {name} skipped: {e!r}")
                continue
            fig.savefig(os.path.join(out_dir, f"{name}.png"), dpi=150, bbox_inches="tight")
            plt.close(fig)
    print(res["counts"].to_string(index=False))
    return res


# Usage
# -----
# Command line (from code/dane; build the Iso cache first, once):
#   python -c "from shared import iso; iso.build_cache('/root/capsule/data/DANE_bilateral')"
#   python -m analysis.iso_control                                # every section
#   python -m analysis.iso_control --sections check events --sessions 818586_2026-01-20 --out-dir /tmp/x
# Notebook:
#   from analysis import iso_control as ic
#   res = ic.run(ic.Settings(), sections=["events"])   # tables only
#   fig = ic.plot_events(res)
# Output: <out-dir> (default /root/capsule/scratch/dane/r_iso_control/): one CSV per table, the PNGs of FIGURES,
# settings.json. Reads the stored stage 6 site_trials (STAGE_DIR, never written).
if __name__ == "__main__":
    p = argparse.ArgumentParser(description="A-1: isosbestic control")
    p.add_argument("--out-dir", default=OUT_DIR)
    p.add_argument("--data-dir", default=DATA_DIR)
    p.add_argument("--me-root", default=ME_ROOT)
    p.add_argument("--cache-dir", default=iso.CACHE_DIR)
    p.add_argument("--sections", nargs="*", default=None, choices=list(SECTIONS))
    p.add_argument("--n-jobs", type=int, default=4)
    p.add_argument("--sessions", nargs="*", default=None)
    a = p.parse_args()
    main(a.out_dir, Settings(), a.data_dir, a.me_root, a.cache_dir, a.sections, a.n_jobs, a.sessions)
