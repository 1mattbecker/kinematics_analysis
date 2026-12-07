"""M-14 movement_effectors, step 1: raw look at licks vs whisker pad vs whole frame against DA and NE.

Which effector carries the movement relation of DA and NE? Four movement traces on the 20 Hz FIP grid:

- ``lick``    lick rate (lickometer, both spouts), counts per bin x fs, Gaussian sigma 0.1 s
- ``wpad``    side camera whisker-pad ROI ME (``SideCameraRight``, ``roi="whiskerpad_box"``), floor_sd
- ``side``    side camera whole-frame ME, floor_sd
- ``bottom``  bottom camera whole-frame ME, floor_sd (the trace M-2..M-7 use)

Sections (each per session, then session -> site -> animal):

1. Movement traces among themselves: zero-lag r (all time, inside lick bouts, outside), cross-correlation
   (all time), and mean / SD / share of variance inside vs outside lick bouts.
2. Each trace x DA and x NE: zero-lag r and peak r / lag (+ lag = DA/NE later) against a circular-shift null,
   for all time (``analysis.signal_correlation.xcorr_shift_null``), inside and outside lick bouts (the same
   shift null with the Pearson r computed on the masked samples only, by FFT).
3. Unique contributions: DA (NE) on lagged traces (-1..2 s, ``shared.task_model.lagged_columns``), each
   alone, all four, and all minus each; 5-fold contiguous-block cross-validated R^2.

Selection: site rule per signal (``shared.sites.select_sites_with_me``, as ``analysis.task_regression``),
counting only sessions where the bottom camera, the side camera and its whisker-pad ROI are all usable.

Run from ``code/dane``: ``python ../../docs/dane_ports/m14_effectors_raw.py [N_JOBS]`` (default 4).
Writes figures, tables and the printed output to ``/root/capsule/scratch/dane/m14/``; a per-session cache to
``/root/capsule/scratch/dane/m14/cache/``. No shared code is changed.
"""
from __future__ import annotations

import os
import pickle
import sys
from concurrent.futures import ProcessPoolExecutor

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")      # one thread per worker process

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy import stats  # noqa: E402
from scipy.ndimage import gaussian_filter1d  # noqa: E402

sys.path.insert(0, os.getcwd())
from shared import config as cfg  # noqa: E402
from shared import fip_sessions as fsn  # noqa: E402
from shared import motion_energy as me_mod  # noqa: E402
from shared import signal as su  # noqa: E402
from shared import task_model as tm  # noqa: E402
from shared.selection import session_table_from_asset  # noqa: E402
from shared.sites import select_sites_with_me  # noqa: E402
from analysis.signal_correlation import xcorr_shift_null  # noqa: E402

DATA_DIR = "/root/capsule/data/DANE_bilateral"
ME_ROOT = "/root/capsule/data/fip_motion_energy_aligned"
OUT = "/root/capsule/scratch/dane/m14"
CACHE = f"{OUT}/cache"
FS = 20.0
ME_NORM = "floor_sd"
LICK_SIGMA_S = 0.1          # Gaussian smoothing of the lick rate
BOUT_GAP_S = 0.7            # lick bouts split at gaps > 0.7 s (as bu.lick_bouts)
BOUT_PAD_S = 0.025          # half a bin either side of a bout, so a 1-lick bout keeps its bin
OUTSIDE_GUARD_S = 0.5       # "outside" = more than this from any bout (both sides)
MAXLAG_S = 3.0
N_SHIFT = 200
MIN_SHIFT_S = 60.0
REG_LAGS_S = (-1.0, 2.0)
N_FOLDS = 5
RIDGE = 1e-3
SEED = 0
TRACES = ["lick", "wpad", "side", "bottom"]
TLABEL = {"lick": "lick rate", "wpad": "whisker pad (side)", "side": "side whole frame",
          "bottom": "bottom whole frame"}
TCOLOR = {"lick": "#009E73", "wpad": "#CC79A7", "side": "#E69F00", "bottom": "0.3"}
MASKS = ["all", "in", "out"]
MLABEL = {"all": "all time", "in": "inside lick bouts", "out": "outside lick bouts"}
REGIONS = ["latNAcc", "medNAcc", "PL"]
RLABEL = {"latNAcc": "DA lat NAc", "medNAcc": "DA med NAc", "PL": "NE PL"}
K_LAG = int(round(MAXLAG_S * FS))
LAGS = np.arange(-K_LAG, K_LAG + 1) / FS


# --------------------------------------------------------------------------------------
# selection and extraction
# --------------------------------------------------------------------------------------
def selection(log):
    table = session_table_from_asset(DATA_DIR)
    idx = me_mod.load_me_index(ME_ROOT)
    bottom = set(me_mod.me_sessions(ME_ROOT, "BottomCamera"))
    side = set(me_mod.me_sessions(ME_ROOT, "SideCameraRight"))
    wpad = set(idx[(idx["camera"] == "SideCameraRight") & (idx["status"] == "ok")
                   & idx["rois"].fillna("").str.contains("whiskerpad_box")]["ses_idx"])
    S = set(table["ses_idx"])
    subj = table.drop_duplicates("ses_idx").set_index("ses_idx")["subject_id"]
    for name, s in [("  with usable bottom camera", bottom), ("  with usable side camera", side),
                    ("  with side whisker-pad ROI", wpad), ("  bottom and side usable", bottom & side),
                    ("  bottom, side and whisker pad usable", bottom & side & wpad)]:
        s = s & S
        log.append((name, len(s), subj.loc[sorted(s)].nunique()))
    sites, load_rows, chans = select_sites_with_me(table, bottom & side & wpad, regions=REGIONS, log=log)
    return sites, load_rows, chans


def lick_rate(licks, t0, n):
    k = np.floor((np.asarray(licks, float) - t0) * FS + 0.5).astype(np.int64)
    k = k[(k >= 0) & (k < n)]
    counts = np.bincount(k, minlength=n).astype(float) * FS
    return gaussian_filter1d(counts, LICK_SIGMA_S * FS, mode="constant")


def bout_masks(licks, t):
    licks = np.sort(np.asarray(licks, float))
    inside = np.zeros(len(t), bool)
    near = np.zeros(len(t), bool)
    if len(licks) == 0:
        return inside, ~near, 0
    breaks = np.where(np.diff(licks) > BOUT_GAP_S)[0]
    on = np.r_[licks[0], licks[breaks + 1]]
    off = np.r_[licks[breaks], licks[-1]]
    for a, b in zip(on, off):
        inside |= (t >= a - BOUT_PAD_S) & (t <= b + BOUT_PAD_S)
        near |= (t >= a - OUTSIDE_GUARD_S) & (t <= b + OUTSIDE_GUARD_S)
    return inside, ~near, len(on)


def _extract(sel):
    ses = sel["ses_idx"].iloc[0]
    path = f"{CACHE}/{ses}.pkl"
    if os.path.exists(path):
        return ses, "cached"
    rec = fsn.load_sessions(sel, [DATA_DIR], fs=FS, window="stored", me_root=None, onset_fs=None,
                            verbose=False)[0]
    n, t0 = rec["n"], rec["t0"]
    t = t0 + np.arange(n) / FS
    raw = {}
    for name, cam, roi in [("bottom", "BottomCamera", None), ("side", "SideCameraRight", None),
                           ("wpad", "SideCameraRight", "whiskerpad_box")]:
        t_me, y, _ = me_mod.motion_energy_to_session(ses, rec["trials"], ME_ROOT, camera=cam, roi=roi)
        raw[name] = su.bin_to_grid(t_me, y, t0, FS, n)
    finite = np.all([np.isfinite(v) for v in raw.values()], axis=0)
    i0, i1 = np.argmax(finite), n - np.argmax(finite[::-1])        # common ME span
    sl = slice(i0, i1)
    tt = t[sl]
    out = dict(ses_idx=ses, subject_id=rec["subject_id"], n_grid=n, n_used=i1 - i0,
               n_internal_nan=int((~finite[sl]).sum()), t=tt.astype(np.float64),
               z={ch: np.asarray(rec["z"][ch], float)[sl].astype(np.float32) for ch in rec["channels"]})
    for name, r in raw.items():
        r = r[sl]
        bad = ~np.isfinite(r)
        if bad.any():
            r = r.copy()
            r[bad] = np.interp(np.flatnonzero(bad), np.flatnonzero(~bad), r[~bad])
        out[name] = me_mod.normalise_me(r, ME_NORM).astype(np.float32)
    out["lick"] = lick_rate(rec["licks"], t0, n)[sl].astype(np.float32)
    out["inside"], out["outside"], out["n_bouts"] = bout_masks(rec["licks"], tt)
    out["n_licks"] = int(((rec["licks"] >= tt[0]) & (rec["licks"] <= tt[-1])).sum())
    with open(path, "wb") as fh:
        pickle.dump(out, fh)
    return ses, "ok"


def load_cache(sessions):
    out = []
    for s in sessions:
        with open(f"{CACHE}/{s}.pkl", "rb") as fh:
            out.append(pickle.load(fh))
    return out


# --------------------------------------------------------------------------------------
# masked correlation with a circular-shift null
# --------------------------------------------------------------------------------------
def _cc(x, y):
    """sum_t x[t + k] y[t] for every circular k."""
    n = len(x)
    return np.fft.irfft(np.fft.rfft(x) * np.conj(np.fft.rfft(y)), n)


def masked_circular_r(a, b, m):
    """Pearson r of (a[t + k], b[t]) over t with m[t], for every circular shift k of ``a``."""
    a = np.asarray(a, float)
    b = np.asarray(b, float)
    m = np.asarray(m, float)
    N = m.sum()
    Sb, Sbb = (m * b).sum(), (m * b * b).sum()
    Sa, Saa, Sab = _cc(a, m), _cc(a * a, m), _cc(a, m * b)
    num = Sab - Sa * Sb / N
    var_b = Sbb - Sb ** 2 / N
    if N < 3 or var_b <= 1e-9 * max(Sbb, 1e-300):
        return np.full(len(a), np.nan)      # movement trace constant in the mask (lick rate outside bouts)
    den = np.sqrt(np.clip((Saa - Sa ** 2 / N) * var_b, 1e-300, None))
    return num / den


def masked_measures(a, b, m, shifts):
    """r0, peak r / lag over +-MAXLAG_S and the shift null (a = DA/NE, b = movement; + lag = a later)."""
    n = len(a)
    if m is None:
        lags, xc, null = xcorr_shift_null(a, b, FS, MAXLAG_S, len(shifts), MIN_SHIFT_S,
                                          _Fixed(shifts))
        # xcorr_shift_null shifts b rather than a: the same null distribution
    else:
        circ = masked_circular_r(a, b, m)
        lag_i = np.arange(-K_LAG, K_LAG + 1)
        xc = circ[lag_i % n]
        null = circ[(shifts[:, None] + lag_i[None, :]) % n]
    if not np.isfinite(xc).any():
        return {k: np.nan for k in ("r0", "peak_r", "peak_lag", "null_peak", "peak_effect", "p_peak",
                                    "r0_null_sd", "r0_effect", "p_r0")}, xc
    k = int(np.argmax(np.abs(xc)))
    null_peak = np.abs(null).max(1)
    null_r0 = null[:, K_LAG]
    return dict(r0=xc[K_LAG], peak_r=xc[k], peak_lag=LAGS[k],
                null_peak=np.median(null_peak), peak_effect=abs(xc[k]) - np.median(null_peak),
                p_peak=(1 + (null_peak >= abs(xc[k])).sum()) / (1 + len(null_peak)),
                r0_null_sd=null_r0.std(), r0_effect=xc[K_LAG] - null_r0.mean(),
                p_r0=(1 + (np.abs(null_r0) >= abs(xc[K_LAG])).sum()) / (1 + len(null_r0))), xc


class _Fixed:
    """Returns pre-drawn shifts to ``su.circular_shifts`` (so all masks use the same shifts)."""

    def __init__(self, shifts):
        self.s = shifts

    def integers(self, lo, hi, size=None):
        return self.s


# --------------------------------------------------------------------------------------
# regression
# --------------------------------------------------------------------------------------
def cv_r2_models(y, blocks, models):
    """5-fold contiguous-block CV R^2 of ``y`` on column subsets of [blocks..., intercept]."""
    X = np.hstack(blocks + [np.ones((len(y), 1))])
    n = len(y)
    edges = np.linspace(0, n, N_FOLDS + 1).astype(int)
    G = X.T @ X
    b = X.T @ y
    sse = {name: 0.0 for name in models}
    sst = 0.0
    for f in range(N_FOLDS):
        te = slice(edges[f], edges[f + 1])
        Xt, yt = X[te], y[te]
        Gtr, btr = G - Xt.T @ Xt, b - Xt.T @ yt
        ntr = n - (edges[f + 1] - edges[f])
        ybar = (y.sum() - yt.sum()) / ntr
        sst += ((yt - ybar) ** 2).sum()
        for name, cols in models.items():
            Gs = Gtr[np.ix_(cols, cols)]
            reg = RIDGE * np.trace(Gs) / len(cols) * np.eye(len(cols))
            reg[-1, -1] = 0.0                     # intercept (always last) unpenalised
            beta = np.linalg.solve(Gs + reg, btr[cols])
            sse[name] += ((yt - Xt[:, cols] @ beta) ** 2).sum()
    return {name: 1 - sse[name] / sst for name in models}


def _models(n_lag):
    cols = {tr: list(range(i * n_lag, (i + 1) * n_lag)) for i, tr in enumerate(TRACES)}
    icpt = [len(TRACES) * n_lag]
    models = {tr: cols[tr] + icpt for tr in TRACES}
    models["all"] = sum((cols[tr] for tr in TRACES), []) + icpt
    for tr in TRACES:
        models[f"all-{tr}"] = sum((cols[o] for o in TRACES if o != tr), []) + icpt
    models["me3"] = models["all-lick"]
    return models


# --------------------------------------------------------------------------------------
# per session
# --------------------------------------------------------------------------------------
def _analyse(args):
    s, chans, regions = args
    rng = np.random.default_rng([SEED, int(s["subject_id"]), int(s["ses_idx"][-10:].replace("-", ""))])
    masks = {"all": None, "in": s["inside"], "out": s["outside"]}
    n = len(s["t"])
    shifts = su.circular_shifts(n, FS, N_SHIFT, MIN_SHIFT_S, rng)
    rows_mm, rows_var, rows_sig, rows_reg, curves = [], [], [], [], []
    base = dict(ses_idx=s["ses_idx"], subject_id=s["subject_id"])
    tr = {k: np.asarray(s[k], float) for k in TRACES}
    # 1. movement x movement
    for i, a in enumerate(TRACES):
        for b in TRACES[i + 1:]:
            row = dict(base, pair=f"{a}~{b}")
            for mk, m in masks.items():
                mm = np.ones(n, bool) if m is None else m
                row[f"r0_{mk}"] = np.corrcoef(tr[a][mm], tr[b][mm])[0, 1]
            lags, xc = su.norm_xcorr(tr[a], tr[b], FS, MAXLAG_S)
            k = int(np.argmax(np.abs(xc)))
            row.update(peak_r=xc[k], peak_lag=lags[k])
            rows_mm.append(row)
            curves.append(dict(base, kind="mm", pair=f"{a}~{b}", mask="all", xc=xc.astype(np.float32)))
    for a in TRACES:
        x = tr[a]
        dev2 = (x - x.mean()) ** 2
        row = dict(base, trace=a, frac_time_in=s["inside"].mean(), frac_time_out=s["outside"].mean(),
                   mean_in=x[s["inside"]].mean(), mean_out=x[s["outside"]].mean(),
                   sd_in=x[s["inside"]].std(), sd_out=x[s["outside"]].std(),
                   var_share_in=dev2[s["inside"]].sum() / dev2.sum(),
                   var_share_out=dev2[s["outside"]].sum() / dev2.sum())
        rows_var.append(row)
    # 2. signal x movement
    for ch in chans:
        y = np.asarray(s["z"][ch], float)
        sb = dict(base, channel=ch, region=regions[ch], site=cfg.site_id(s["subject_id"], ch))
        for a in TRACES:
            for mk, m in masks.items():
                meas, xc = masked_measures(y, tr[a], m, shifts)
                rows_sig.append(dict(sb, trace=a, mask=mk, **meas))
                curves.append(dict(sb, kind="sig", trace=a, mask=mk, xc=np.asarray(xc, np.float32)))
        # 3. regression
        blocks = [tm.lagged_columns(su.zscore(tr[a]), FS, REG_LAGS_S) for a in TRACES]
        n_lag = blocks[0].shape[1]
        r2 = cv_r2_models(y - y.mean(), blocks, _models(n_lag))
        row = dict(sb, **{f"R2_{k}": v for k, v in r2.items()})
        for a in TRACES:
            row[f"unique_{a}"] = r2["all"] - r2[f"all-{a}"]
        rows_reg.append(row)
    sess = dict(base, n_used=n, n_grid=s["n_grid"], n_internal_nan=s["n_internal_nan"],
                n_licks=s["n_licks"], n_bouts=s["n_bouts"], frac_in=s["inside"].mean(),
                frac_out=s["outside"].mean())
    return sess, rows_mm, rows_var, rows_sig, rows_reg, curves


# --------------------------------------------------------------------------------------
# pooling
# --------------------------------------------------------------------------------------
def to_animal(df, keys, cols):
    """session -> site (if 'site' in df) -> animal means."""
    if "site" in df:
        site = df.groupby(keys + ["site", "subject_id"], dropna=False)[cols].mean().reset_index()
        return site, site.groupby(keys + ["subject_id"], dropna=False)[cols].mean().reset_index()
    return None, df.groupby(keys + ["subject_id"], dropna=False)[cols].mean().reset_index()


def summ(x):
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    if len(x) == 0:
        return "n=0"
    sem = x.std(ddof=1) / np.sqrt(len(x)) if len(x) > 1 else np.nan
    p = stats.wilcoxon(x).pvalue if len(x) >= 5 else np.nan
    return f"{x.mean():+.3f} ± {sem:.3f} (n={len(x)}, +{(x > 0).sum()}, p={p:.2g})"


def _style(ax):
    ax.spines[["top", "right"]].set_visible(False)


def strip(ax, df, groups, col, colors, labels):
    for i, g in enumerate(groups):
        v = df.loc[df["_g"] == g, col].to_numpy(float)
        jit = np.random.default_rng(i).uniform(-0.15, 0.15, len(v))
        ax.scatter(i + jit, v, s=14, color=colors[i], alpha=0.7, lw=0)
        if len(v):
            m = np.nanmean(v)
            se = np.nanstd(v, ddof=1) / np.sqrt(np.isfinite(v).sum()) if len(v) > 1 else 0
            ax.errorbar(i + 0.3, m, se, fmt="o", color="k", ms=4, capsize=2)
    ax.set_xticks(range(len(groups)))
    ax.set_xticklabels(labels, rotation=30, ha="right", fontsize=8)
    ax.axhline(0, color="0.7", lw=0.8)
    _style(ax)


# --------------------------------------------------------------------------------------
def main(n_jobs=4):
    os.makedirs(CACHE, exist_ok=True)
    log = []
    sites, load_rows, chans = selection(log)
    sessions = sorted(load_rows["ses_idx"].unique())
    jobs = [load_rows[load_rows["ses_idx"] == s] for s in sessions]
    with ProcessPoolExecutor(n_jobs) as ex:
        status = list(ex.map(_extract, jobs))
    bad = [s for s in status if s[1] not in ("ok", "cached")]
    for s in bad:
        log.append((f"  extraction failed {s[0]}: {s[1]}", 1, np.nan))
    sess_data = load_cache([s for s, st in status if st in ("ok", "cached")])
    regions = {ch: cfg.region_of(ch) for chs in chans.values() for ch in chs}
    args = []
    for s in sess_data:
        cs = [c for c in chans[s["ses_idx"]] if c in s["z"]]
        lost = set(chans[s["ses_idx"]]) - set(cs)
        for c in lost:
            log.append((f"  channel not in df_fip: {s['ses_idx']} {c}", 1, np.nan))
        args.append((s, cs, regions))
    with ProcessPoolExecutor(n_jobs) as ex:
        res = list(ex.map(_analyse, args))
    sess = pd.DataFrame([r[0] for r in res])
    mm = pd.DataFrame([x for r in res for x in r[1]])
    var = pd.DataFrame([x for r in res for x in r[2]])
    sig = pd.DataFrame([x for r in res for x in r[3]])
    reg = pd.DataFrame([x for r in res for x in r[4]])
    curves = [x for r in res for x in r[5]]
    log.append(("sessions analysed", len(sess), sess["subject_id"].nunique()))
    for reg_name in REGIONS:
        g = reg[reg["region"] == reg_name]
        log.append((f"  {reg_name}: session x site fits (sites)", len(g), g["subject_id"].nunique()))
        log.append((f"  {reg_name}: sites", g["site"].nunique(), g["subject_id"].nunique()))
    logdf = pd.DataFrame(log, columns=["step", "N", "animals"])
    for name, t in dict(counts=logdf, sessions=sess, movement_pairs=mm, movement_in_out=var,
                        signal_movement=sig, regression=reg, sites=sites).items():
        t.to_csv(f"{OUT}/{name}.csv", index=False)
    with open(f"{OUT}/curves.pkl", "wb") as fh:
        pickle.dump(curves, fh)

    P = []  # printed lines
    pr = P.append
    pr("== counts ==")
    pr(logdf.to_string(index=False))
    pr(f"\nGrid used (common ME span): median {sess['n_used'].median() / FS / 60:.1f} min per session; "
       f"cropped from the stored grid: median {(sess['n_grid'] - sess['n_used']).median() / FS:.0f} s; "
       f"internal NaN bins filled: {sess['n_internal_nan'].sum()} over all sessions")
    pr(f"Time inside lick bouts: median {sess['frac_in'].median():.3f} (IQR {sess['frac_in'].quantile(.25):.3f}"
       f"-{sess['frac_in'].quantile(.75):.3f}); outside (> {OUTSIDE_GUARD_S} s from a bout): median "
       f"{sess['frac_out'].median():.3f}; bouts per session median {sess['n_bouts'].median():.0f}, "
       f"licks {sess['n_licks'].median():.0f}")

    # 1. movement x movement, animal means
    pr("\n== 1. movement traces among themselves (animal means over sessions; mean ± SEM across animals) ==")
    cols = ["r0_all", "r0_in", "r0_out", "peak_r", "peak_lag"]
    _, mm_an = to_animal(mm, ["pair"], cols)
    for p, g in mm_an.groupby("pair", sort=False):
        pr(f"{p:14s} r0 all {summ(g['r0_all'])}\n{'':14s} r0 in  {summ(g['r0_in'])}\n{'':14s} r0 out "
           f"{summ(g['r0_out'])}\n{'':14s} peak r {summ(g['peak_r'])}, peak lag (+ = first later) "
           f"{summ(g['peak_lag'])}")
    vcols = ["mean_in", "mean_out", "sd_in", "sd_out", "var_share_in", "var_share_out", "frac_time_in",
             "frac_time_out"]
    _, var_an = to_animal(var, ["trace"], vcols)
    pr("\nInside vs outside lick bouts (animal means): mean, SD, share of the session's variance (sum of "
       "squared deviations from the session mean) vs share of time")
    for a in TRACES:
        g = var_an[var_an["trace"] == a]
        pr(f"{a:7s} mean in {g['mean_in'].mean():.2f} / out {g['mean_out'].mean():.2f}; SD in "
           f"{g['sd_in'].mean():.2f} / out {g['sd_out'].mean():.2f}; var share in {g['var_share_in'].mean():.3f}"
           f" (time {g['frac_time_in'].mean():.3f}), out {g['var_share_out'].mean():.3f} (time "
           f"{g['frac_time_out'].mean():.3f}); SD in/out ratio {summ(np.log2(g['sd_in'] / g['sd_out']))} (log2)")

    # 2. signal x movement
    pr("\n== 2. DA / NE x each trace (session -> site -> animal; mean ± SEM across animals; + lag = DA/NE later)"
       " ==")
    scols = ["r0", "peak_r", "peak_lag", "peak_effect", "r0_effect", "p_peak", "p_r0"]
    sig_site, sig_an = to_animal(sig, ["region", "trace", "mask"], scols)
    for rg in REGIONS:
        for mk in MASKS:
            for a in TRACES:
                g = sig_an[(sig_an["region"] == rg) & (sig_an["mask"] == mk) & (sig_an["trace"] == a)]
                ss = sig[(sig["region"] == rg) & (sig["mask"] == mk) & (sig["trace"] == a)]
                pr(f"{rg:8s} {mk:3s} {a:7s} r0 {summ(g['r0'])} | peak r {g['peak_r'].mean():+.3f} at "
                   f"{g['peak_lag'].median():+.2f} s (median of animals) | peak − null {summ(g['peak_effect'])}"
                   f" | sessions p_peak<0.05: {(ss['p_peak'] < 0.05).mean():.2f}, p_r0<0.05: "
                   f"{(ss['p_r0'] < 0.05).mean():.2f}")
        pr("")

    # 3. regression
    pr("== 3. CV R^2 of DA / NE on lagged traces (-1..2 s), animal means ==")
    rcols = [c for c in reg.columns if c.startswith("R2_") or c.startswith("unique_")]
    reg_site, reg_an = to_animal(reg, ["region"], rcols)
    for rg in REGIONS:
        g = reg_an[reg_an["region"] == rg]
        pr(f"-- {rg} ({len(g)} animals, {reg_site[reg_site['region'] == rg].shape[0]} sites, "
           f"{(reg['region'] == rg).sum()} session fits)")
        for a in TRACES + ["me3", "all"]:
            pr(f"  R2 {a:7s} {summ(g[f'R2_{a}'])}")
        for a in TRACES:
            pr(f"  unique {a:7s} {summ(g[f'unique_{a}'])}")
        pr(f"  sum of unique / R2 all: {(g[[f'unique_{a}' for a in TRACES]].sum(1) / g['R2_all']).mean():.2f}")
    text = "\n".join(P)
    print(text)
    with open(f"{OUT}/m14_effectors_raw_output.txt", "w") as fh:
        fh.write(text + "\n")

    figures(sess_data, chans, mm, mm_an, var_an, sig_an, curves, reg_an)


# --------------------------------------------------------------------------------------
def figures(sess_data, chans, mm, mm_an, var_an, sig_an, curves, reg_an):
    # 0. example session: the one with a latNAcc and a PL site, median lick count
    ex = None
    for s in sorted(sess_data, key=lambda s: s["ses_idx"]):
        rs = {cfg.region_of(c) for c in chans[s["ses_idx"]]}
        if {"latNAcc", "PL"} <= rs:
            ex = s
            break
    if ex is not None:
        da = [c for c in chans[ex["ses_idx"]] if cfg.region_of(c) == "latNAcc"][0]
        ne = [c for c in chans[ex["ses_idx"]] if cfg.region_of(c) == "PL"][0]
        t = ex["t"]
        mid = len(t) // 2
        sl = slice(mid, mid + int(90 * FS))
        fig, axes = plt.subplots(6, 1, figsize=(10, 8), sharex=True)
        rows = [("DA " + da, ex["z"][da], "#D55E00"), ("NE " + ne, ex["z"][ne], "#0072B2")] + \
               [(TLABEL[a], ex[a], TCOLOR[a]) for a in TRACES]
        for ax, (lab, y, c) in zip(axes, rows):
            ax.plot(t[sl], y[sl], color=c, lw=0.8)
            ax.set_ylabel(lab, fontsize=7, rotation=0, ha="right")
            ins = ex["inside"][sl]
            ax.fill_between(t[sl], 0, 1, where=ins, color="#009E73", alpha=0.12,
                            transform=ax.get_xaxis_transform(), lw=0)
            _style(ax)
        axes[-1].set_xlabel("session time (s); green = inside lick bouts")
        fig.suptitle(f"{ex['ses_idx']}: 90 s of the four movement traces with DA and NE "
                     "(z; ME floor_sd; lick rate Hz)", fontsize=9)
        fig.savefig(f"{OUT}/fig0_example_traces.png", dpi=150, bbox_inches="tight")
        plt.close(fig)

    # 1. movement x movement
    pairs = list(dict.fromkeys(mm["pair"]))
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    d = []
    for mk in MASKS:
        x = mm_an[["pair", "subject_id", f"r0_{mk}"]].rename(columns={f"r0_{mk}": "v"})
        d.append(x.assign(mask=mk))
    d = pd.concat(d)
    w = 0.25
    for j, mk in enumerate(MASKS):
        for i, p in enumerate(pairs):
            v = d[(d["mask"] == mk) & (d["pair"] == p)]["v"].to_numpy()
            axes[0].scatter(i + (j - 1) * w + np.random.default_rng(i).uniform(-.05, .05, len(v)), v, s=10,
                            color=["0.2", "#009E73", "#CC79A7"][j], alpha=0.7, lw=0,
                            label=MLABEL[mk] if i == 0 else None)
    axes[0].set_xticks(range(len(pairs)))
    axes[0].set_xticklabels([p.replace("~", " × ") for p in pairs], rotation=30, ha="right", fontsize=8)
    axes[0].set_ylabel("zero-lag r (animal means)")
    axes[0].axhline(0, color="0.7", lw=0.8)
    axes[0].legend(fontsize=7, frameon=False)
    _style(axes[0])
    cdf = pd.DataFrame([c for c in curves if c["kind"] == "mm"])
    for p in pairs:
        g = cdf[cdf["pair"] == p]
        an = np.stack([np.mean(np.stack(gg["xc"].to_list()), 0) for _, gg in g.groupby("subject_id")])
        m, se = an.mean(0), an.std(0, ddof=1) / np.sqrt(len(an))
        axes[1].plot(LAGS, m, label=p.replace("~", " × "))
        axes[1].fill_between(LAGS, m - se, m + se, alpha=0.2)
    axes[1].set_xlabel("lag (s; + = first trace later)")
    axes[1].set_ylabel("r")
    axes[1].legend(fontsize=7, frameon=False)
    _style(axes[1])
    fig.suptitle("1. Movement traces among themselves", fontsize=10)
    fig.savefig(f"{OUT}/fig1_movement_pairs.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    # 1b. inside vs outside variation
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
    for i, a in enumerate(TRACES):
        g = var_an[var_an["trace"] == a]
        for k, (col_in, col_out) in enumerate([("sd_in", "sd_out"), ("var_share_in", "var_share_out")]):
            ax = axes[k]
            for _, r in g.iterrows():
                ax.plot([i - 0.15, i + 0.15], [r[col_in], r[col_out]], color=TCOLOR[a], alpha=0.5, lw=0.8)
            ax.scatter([i - 0.15] * len(g), g[col_in], color=TCOLOR[a], s=10)
            ax.scatter([i + 0.15] * len(g), g[col_out], color=TCOLOR[a], s=10, facecolor="none")
    tin = var_an.groupby("trace")["frac_time_in"].mean().mean()
    tout = var_an.groupby("trace")["frac_time_out"].mean().mean()
    axes[1].axhline(tin, color="#009E73", ls=":", lw=0.8)
    axes[1].axhline(tout, color="0.5", ls=":", lw=0.8)
    axes[0].set_ylabel("SD within (trace units)")
    axes[0].set_yscale("log")
    axes[1].set_ylabel("share of session variance\n(dotted: share of time)")
    for ax in axes:
        ax.set_xticks(range(4))
        ax.set_xticklabels([TLABEL[a] for a in TRACES], rotation=20, fontsize=8)
        _style(ax)
    fig.suptitle("1b. Inside (filled, left) vs outside (open, right) lick bouts, animal means", fontsize=10)
    fig.savefig(f"{OUT}/fig1b_in_vs_out.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    # 2. signal x movement: r0 strips and xcorr curves
    fig, axes = plt.subplots(2, 3, figsize=(13, 7), sharey="row")
    for i, rg in enumerate(["latNAcc", "PL"]):
        for j, mk in enumerate(MASKS):
            ax = axes[i, j]
            g = sig_an[(sig_an["region"] == rg) & (sig_an["mask"] == mk)].copy()
            g["_g"] = g["trace"]
            strip(ax, g, TRACES, "r0", [TCOLOR[a] for a in TRACES], [TLABEL[a] for a in TRACES])
            ax.set_title(f"{RLABEL[rg]}, {MLABEL[mk]}", fontsize=9)
            if j == 0:
                ax.set_ylabel("zero-lag r (animal means)")
    fig.suptitle("2. Zero-lag r of DA / NE with each movement trace", fontsize=10)
    fig.savefig(f"{OUT}/fig2_signal_r0.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    cdf = pd.DataFrame([c for c in curves if c["kind"] == "sig"])
    fig, axes = plt.subplots(2, 3, figsize=(13, 6.5), sharex=True)
    for i, rg in enumerate(["latNAcc", "PL"]):
        for j, mk in enumerate(MASKS):
            ax = axes[i, j]
            for a in TRACES:
                g = cdf[(cdf["region"] == rg) & (cdf["mask"] == mk) & (cdf["trace"] == a)]
                site = {k: np.mean(np.stack(gg["xc"].to_list()), 0) for k, gg in g.groupby("site")}
                subj = pd.Series({k: k.split("|")[0] for k in site})
                an = np.stack([np.mean([site[k] for k in subj[subj == s].index], 0) for s in subj.unique()])
                m, se = an.mean(0), an.std(0, ddof=1) / np.sqrt(len(an))
                ax.plot(LAGS, m, color=TCOLOR[a], label=TLABEL[a])
                ax.fill_between(LAGS, m - se, m + se, color=TCOLOR[a], alpha=0.2, lw=0)
            ax.axhline(0, color="0.7", lw=0.8)
            ax.axvline(0, color="0.7", lw=0.8)
            ax.set_title(f"{RLABEL[rg]}, {MLABEL[mk]}", fontsize=9)
            _style(ax)
            if i == 1:
                ax.set_xlabel("lag (s; + = DA/NE later)")
            if j == 0:
                ax.set_ylabel("r")
    axes[0, 0].legend(fontsize=7, frameon=False)
    fig.suptitle("2b. Cross-correlation of DA / NE with each movement trace (animal mean ± SEM)", fontsize=10)
    fig.savefig(f"{OUT}/fig2b_signal_xcorr.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    # 3. regression
    fig, axes = plt.subplots(2, 2, figsize=(11, 7))
    for i, rg in enumerate(["latNAcc", "PL"]):
        g = reg_an[reg_an["region"] == rg]
        long = pd.concat([g[["subject_id"]].assign(_g=a, v=g[f"R2_{a}"]) for a in TRACES + ["me3", "all"]])
        strip(axes[i, 0], long, TRACES + ["me3", "all"], "v",
              [TCOLOR[a] for a in TRACES] + ["#56B4E9", "k"],
              [TLABEL[a] for a in TRACES] + ["3 ME traces", "all four"])
        axes[i, 0].set_ylabel(f"{RLABEL[rg]}\nCV R² (animal means)")
        long = pd.concat([g[["subject_id"]].assign(_g=a, v=g[f"unique_{a}"]) for a in TRACES])
        strip(axes[i, 1], long, TRACES, "v", [TCOLOR[a] for a in TRACES], [TLABEL[a] for a in TRACES])
        axes[i, 1].set_ylabel("unique R² (all − all without it)")
    axes[0, 0].set_title("alone / together", fontsize=9)
    axes[0, 1].set_title("unique", fontsize=9)
    fig.suptitle("3. DA / NE on lagged movement traces (−1…2 s), 5-fold contiguous-block CV", fontsize=10)
    fig.tight_layout()
    fig.savefig(f"{OUT}/fig3_regression.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 4)
