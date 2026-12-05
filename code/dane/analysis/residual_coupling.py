"""
What is left of the DA-NE correlation once the task and movement (ME) are removed, and on
which timescales does it live?

Moved from ``fip_13_task_me_regression.ipynb`` sections 4-5 (``movement-da-ne`` branch);
sections 1-3 of that notebook (variance explained, the model in one session, kernels) are
M-3 ``task_regression``:

4. Zero-lag Pearson r of DA and NE per session under four residualizations: raw (z-scored),
   minus lagged ME, minus the task model, minus task + ME (the residuals of
   :func:`shared.task_model.task_residuals`; ME lags ``ME_LAGS_S``, task kernels ``KERNEL_S``).
5. The same r after band-pass filtering into five bands (``BANDS``), for the raw traces and
   the task residuals, each against ``N_NULL`` circular shifts of NE by at least
   ``MIN_SHIFT_BAND_S``; the cross-correlation (+-``MAXLAG_S``) of the raw traces and the task
   residuals; one session's slow components.

Added here (new, not in the notebook; kept out of the notebook comparison):

6. **Covariance decomposition** (the plan's "correlation of the ME-predicted parts"; Matt's
   definition, 2026-12-05). DA and NE are z-scored and fit with the same design, so in
   sample ``cov(DA, NE) = cov(DA_fit, NE_fit) + cov(DA_res, NE_res) + cross``, with
   ``cross = cov(DA_fit, NE_res) + cov(DA_res, NE_fit)`` ~0 (exactly 0 without the 1e-3
   ridge); the cross terms are computed, not assumed. Covariances are population moments
   (``mean`` of centred products). Models (``COV_MODELS``): ``task``, ``me`` (ME alone),
   ``task_me`` (task + ME; the same fit is "ME + task").

   * Order C (task first, then ME): ``dcov_fit_me_after_task = cov_fit[task_me] -
     cov_fit[task]`` (= ``-(cov_res[task_me] - cov_res[task])`` up to the cross terms).
   * Order D (ME first, then task): ``cov_fit[me]`` (ME first) and ``dcov_fit_task_after_me =
     cov_fit[task_me] - cov_fit[me]``; ``cov_fit[task]`` is the task first.
   * Null: ME circularly shifted (``N_SHIFT_ME`` shifts of at least ``MIN_SHIFT_ME_S``, the
     draws of fip_13 section 1) for both ME increments: ``cov_fit[task_me, shifted ME] -
     cov_fit[task]`` and ``cov_fit[me, shifted ME]``. Per session the null median, observed
     minus it, and a two-sided shift p.
   * Split of the change in residual r between two models a -> b (``DR_STEPS``), with
     ``r = c / s`` (``c`` residual covariance, ``s`` = sd(DA_res) * sd(NE_res))::

         dr = (c_b - c_a) / s_a  +  c_b * (1 / s_b - 1 / s_a)
              numerator part        denominator part

     exact. ``raw`` is the z-scored pair (no fit).

Signals and selection
---------------------
DA (``latNAcc(<side>)-DA``) and NE (``PL(<side>)-LCAxonCa``) are the asset's ``data``
column (dF/F) z-scored over the grid (:mod:`shared.fip_sessions`). ME is the bottom camera
on ``ME_NORM`` (SDs above the session's 1st percentile), empty bins set to the session mean.
Selection is the pair rule with ME: :func:`shared.pairs.pair_filter` (same-side latNAcc DA +
PL NE, one side per animal, >= 3 sessions), then the sessions whose bottom camera passes the ME
screen. Session values are averaged within animal; tests are Wilcoxon signed-rank on animal
means; bands are SEM over animals.

Random draws
------------
One generator (``SEED``), drawn in fip_13's order before any fitting: the ME shifts of every
session (fip_13 section 1's null, used here for section 6), then per session the band-null
shifts (raw, then residual). So a seed gives the notebook's band null exactly, and sessions
can then run in parallel (``n_jobs``) without changing any number.

The band correlation and cross-correlation helpers (:func:`norm_xcorr`,
:func:`circular_xcorr`, :func:`band_corr_with_null`) are copied from the flat
``signal_utils``; ``band_corr_with_null`` also accepts pre-drawn shifts.
"""

import argparse
import os
import time
import warnings

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.gridspec import GridSpec
from scipy import signal as sps

from shared import fip_sessions as fsn
from shared import stats as st
from shared import style as sty
from shared import task_model as tm
from shared.pairs import PAIR_MIN_SESSIONS, pair_filter
from shared.selection import session_table_from_asset

__all__ = [
    "FS", "CAMERA", "ME_NORM", "KERNEL_S", "ME_LAGS_S", "BANDS", "BAND_NAMES", "N_NULL",
    "MIN_SHIFT_BAND_S", "MAXLAG_S", "N_SHIFT_ME", "MIN_SHIFT_ME_S", "SEED", "Z_WINDOW",
    "NOTEBOOK_WINDOW", "ME_ROOT", "RESIDUALIZATIONS", "COV_MODELS", "DR_STEPS", "norm_xcorr",
    "circular_xcorr", "band_corr_with_null", "select_pairs", "load", "session_fits",
    "coupling_row", "band_row", "xcorr_row", "cov_terms", "cov_decomposition", "draw_shifts",
    "session_measures", "run", "numbers_table", "cov_numbers", "plot_coupling", "plot_bands",
    "plot_xcorr", "plot_slow", "plot_cov_components", "plot_me_increment_null",
    "plot_dr_split", "fig_coupling", "fig_timescales", "fig_cov_decomposition", "main",
]

# --------------------------------------------------------------------------------------
# Per-figure choices (fip_13's setup cell)
# --------------------------------------------------------------------------------------
#: grid rate, Hz
FS = 20.0
#: ME camera
CAMERA = "BottomCamera"
#: ME scale (``shared.motion_energy.normalise_me``)
ME_NORM = "floor_sd"
#: task-event kernels (go cue, rewarded / unrewarded outcome, lick), s
KERNEL_S = (-1.0, 4.0)
#: ME regressors: the signal may follow ME by up to 2 s, or lead it by 1 s
ME_LAGS_S = (-1.0, 2.0)
#: section 5 bands (Hz) and their names (band-pass period)
BANDS = [(1 / 600, 1 / 120), (1 / 120, 1 / 30), (1 / 30, 1 / 8), (1 / 8, 0.5), (0.5, 2.0)]
BAND_NAMES = ["2–10 min", "30 s–2 min", "8–30 s", "2–8 s", "0.5–2 s"]
#: circular shifts per session for the band null, and the smallest shift, s
N_NULL = 200
MIN_SHIFT_BAND_S = 120.0
#: residual cross-correlation lags, +- s
MAXLAG_S = 3.0
#: section 6's ME-shift null = fip_13 section 1's: shifts per session, smallest shift (s)
N_SHIFT_ME = 10
MIN_SHIFT_ME_S = 60.0
#: seed of the one generator
SEED = 0
#: section 5c's slow components: low-pass cutoff, Hz
SLOW_HZ = 1 / 120
#: z-score window and grid (``shared.fip_sessions``): the stored rows
Z_WINDOW = "stored"
#: the notebook's grid, first go cue - 5 s to last go cue + 10 s (padded); for checks
NOTEBOOK_WINDOW = (5.0, 10.0)
#: ME table on Code Ocean
ME_ROOT = "/data/fip_motion_energy_aligned"

#: section 4's residualizations: column -> label
RESIDUALIZATIONS = {"raw": "raw", "minus_me": "− ME", "minus_task": "− task",
                    "minus_task_me": "− task − ME"}
#: section 6's models: name -> key of :func:`session_fits` (``raw`` = no fit)
COV_MODELS = {"raw": None, "task": "task", "me": "me_only", "task_me": "both"}
#: section 6's steps for the split of the change in residual r: name -> (a, b, label)
DR_STEPS = {"task_to_task_me": ("task", "task_me", "− task → − task − ME (C)"),
            "me_to_task_me": ("me", "task_me", "− ME → − ME − task (D)"),
            "raw_to_task": ("raw", "task", "raw → − task (C)"),
            "raw_to_me": ("raw", "me", "raw → − ME (D)")}

K_LAG = int(round(MAXLAG_S * FS))
LAGS = np.arange(-K_LAG, K_LAG + 1) / FS

# colors: DA and NE take their region color from shared.style (as the other ports)
_NEUTRAL = "#666666"
NULL_COLOR = "#9b9b9b"
SIG_COLOR = {"da": sty.region_color["latNAcc"], "ne": sty.region_color["PL"]}
ME_COLOR = "#CC79A7"     # Okabe-Ito reddish purple (ME is not in shared.style yet, S-8)
TASK_COLOR = "#56B4E9"   # Okabe-Ito sky blue


# --------------------------------------------------------------------------------------
# band correlation and cross-correlation (from signal_utils, unchanged)
# --------------------------------------------------------------------------------------
def _zscore(y, ddof=1):
    y = np.asarray(y, float)
    sd = np.nanstd(y, ddof=ddof)
    if not np.isfinite(sd) or sd == 0:
        return y - np.nanmean(y)
    return (y - np.nanmean(y)) / sd


def norm_xcorr(a, b, fs, maxlag=MAXLAG_S):
    """Normalized cross-correlation on one grid: ``out[lag] = mean_t(a[t + lag] * b[t])``
    with ``a``, ``b`` z-scored, over the overlap at each lag. + lag = ``a`` follows ``b``.
    Returns ``(lags_s, r)``."""
    a, b = _zscore(a), _zscore(b)
    n = len(a)
    k = int(round(maxlag * fs))
    lags = np.arange(-k, k + 1)
    out = np.empty(len(lags), float)
    for i, lag in enumerate(lags):
        if lag >= 0:
            out[i] = np.nanmean(a[lag:] * b[:n - lag])
        else:
            out[i] = np.nanmean(a[:n + lag] * b[-lag:])
    return lags / float(fs), out


def circular_xcorr(a, b):
    """Circular normalized cross-correlation at every shift (FFT); ``out[0]`` is the zero-lag
    Pearson r and ``out[s]`` that r with ``b`` shifted back by ``s`` samples."""
    a = np.asarray(a, float)
    b = np.asarray(b, float)
    a = (a - a.mean()) / a.std()
    b = (b - b.mean()) / b.std()
    n = len(a)
    return np.fft.irfft(np.fft.rfft(a) * np.conj(np.fft.rfft(b)), n) / n


def _shifts(n, fs, n_shift, min_shift_s, rng):
    """``n_shift`` circular shifts (samples) of at least ``min_shift_s`` either way."""
    rng = rng if rng is not None else np.random.default_rng(SEED)
    lo = int(round(min_shift_s * fs))
    if n - 2 * lo < 1:
        raise ValueError("signal of %d samples is too short for a %.0f-s minimum shift"
                         % (n, min_shift_s))
    return rng.integers(lo, n - lo, size=n_shift)


def band_corr_with_null(a, b, fs, bands=BANDS, min_shift_s=MIN_SHIFT_BAND_S, n_null=N_NULL,
                        rng=None, shifts=None):
    """Zero-lag r of two signals within each band (zero-phase 2nd-order Butterworth
    band-pass), with a null that shifts ``b`` circularly by at least ``min_shift_s``.

    ``shifts`` (samples) may be drawn beforehand (the only change from the flat version, so
    sessions can run in parallel with the same draws); otherwise drawn here from ``rng``.

    Returns ``(r, null)``, shapes ``(n_bands,)`` and ``(n_bands, n_null)``.
    """
    if shifts is None:
        shifts = _shifts(len(a), fs, n_null, min_shift_s, rng)
    n_null = len(shifts)
    r = np.full(len(bands), np.nan)
    null = np.full((len(bands), n_null), np.nan)
    for k, (f_lo, f_hi) in enumerate(bands):
        sos = sps.butter(2, [f_lo, f_hi], btype="band", fs=fs, output="sos")
        cc = circular_xcorr(sps.sosfiltfilt(sos, a), sps.sosfiltfilt(sos, b))
        r[k] = cc[0]
        null[k] = cc[shifts]
    return r, null


# --------------------------------------------------------------------------------------
# selection and loading
# --------------------------------------------------------------------------------------
def _roots(data_dir):
    return [data_dir] if isinstance(data_dir, (str, os.PathLike)) else list(data_dir)


def print_log(log):
    print(pd.DataFrame(log, columns=["step", "N", "animals"]).to_string(index=False))


def select_pairs(table, subjects=None, min_sessions=PAIR_MIN_SESSIONS, log=None):
    """Pair rule on the session table. Returns ``(kept, animals)``; appends N at each step
    to ``log``."""
    log = [] if log is None else log
    log.append(("session table: sessions", table["ses_idx"].nunique(), table["subject_id"].nunique()))
    if subjects is not None:
        table = table[table["subject_id"].astype(str).isin([str(s) for s in subjects])]
        log.append(("subjects requested: sessions", table["ses_idx"].nunique(),
                    table["subject_id"].nunique()))
    kept, animals = pair_filter(table, min_sessions)
    log.append(("same-side DA+NE pairs (session x side)", int(animals[["L", "R"]].sum().sum()),
                len(animals)))
    for subj, r in animals[~animals["kept"]].iterrows():
        log.append((f"  dropped animal {subj}: {r['n_used']} pair sessions < {min_sessions}",
                    int(r["n_used"]), 1))
    log.append((f"one side per animal, >= {min_sessions} sessions", len(kept),
                kept["subject_id"].nunique()))
    return kept, animals


def load(kept, data_dir, me_root=ME_ROOT, window=Z_WINDOW, cache_path=None, log=None,
         verbose=True):
    """Read the kept pairs and keep those with a usable bottom camera.

    Returns ``(records, roles)``: one record per session with ME (:mod:`shared.fip_sessions`,
    ``ses_idx`` order) and ``{ses_idx: {"da": channel, "ne": channel, "side": side}}``.
    """
    log = [] if log is None else log
    sel = pd.concat([kept[["ses_idx", "subject_id"]].assign(channel=kept[c]) for c in ("da", "ne")],
                    ignore_index=True)
    recs = fsn.load_sessions(sel, _roots(data_dir), fs=FS, window=window, me_root=me_root,
                             camera=CAMERA, me_norm=ME_NORM, onset_fs=None,
                             cache_path=cache_path, verbose=False)
    log.append(("sessions read", len(recs), len({r["subject_id"] for r in recs})))
    no_me = pd.Series([r["me_status"].split(":")[0] for r in recs if r["me_status"] != "ok"],
                      dtype=object).value_counts()
    for why, k in no_me.items():
        log.append((f"  dropped, no usable bottom-camera ME: {why}", int(k), np.nan))
    me = [r for r in recs if r["me_status"] == "ok"]
    log.append(("with usable bottom-camera ME (analysed)", len(me),
                len({r["subject_id"] for r in me})))
    per_animal = pd.Series([r["subject_id"] for r in me], dtype=object).value_counts().sort_index()
    for subj, k in per_animal.items():
        log.append((f"  {subj}", int(k), 1))
    roles = {s: {"da": d, "ne": n, "side": side}
             for s, d, n, side in zip(kept["ses_idx"], kept["da"], kept["ne"], kept["side"])}
    if verbose:
        print_log(log)
    return me, roles


# --------------------------------------------------------------------------------------
# compute
# --------------------------------------------------------------------------------------
def session_fits(pair):
    """fip_13 section 1's three fits of one session: ``task`` (FIR task model), ``me_only``
    (lagged ME + intercept), ``both`` (task + lagged ME). Each is
    :func:`shared.task_model.task_residuals`' dict."""
    me_cols = tm.lagged_columns(pair["me"], FS, ME_LAGS_S)
    return dict(task=tm.task_residuals(pair, KERNEL_S),
                me_only=tm.task_residuals(pair, KERNEL_S, extra=me_cols, task=False),
                both=tm.task_residuals(pair, KERNEL_S, extra=me_cols))


def _resid(fits, name):
    """DA and NE after the residualization ``name`` (a key of :data:`RESIDUALIZATIONS`)."""
    if name == "raw":
        f = fits["task"]
        return f["da"], f["ne"]
    f = fits[{"minus_me": "me_only", "minus_task": "task", "minus_task_me": "both"}[name]]
    return f["da_res"], f["ne_res"]


def coupling_row(pair, fits):
    """Section 4: zero-lag DA-NE r under each residualization (plus the fits' R², which pick
    the example session)."""
    row = {name: np.corrcoef(*_resid(fits, name))[0, 1] for name in RESIDUALIZATIONS}
    # 'raw' is the notebook's np.corrcoef(p["z"]["da"], p["z"]["ne"]): task_residuals z-scores
    # the same traces again, which leaves r unchanged
    for s in ("da", "ne"):
        row.update({f"{s}_r2_task": fits["task"][f"{s}_r2"],
                    f"{s}_r2_me": fits["me_only"][f"{s}_r2"],
                    f"{s}_r2_task_me": fits["both"][f"{s}_r2"]})
    return row


def band_row(fits, shifts_raw, shifts_res):
    """Section 5: band r of the raw traces and of the task residuals with their nulls (NE
    shifted by ``shifts_raw`` / ``shifts_res``), and whole-signal r of raw, residual and
    fitted parts.

    Returns ``(row, nulls)``; ``nulls`` = ``{"raw": (n_bands, N_NULL), "res": ...}``.
    """
    f = fits["task"]
    r_raw, n_raw = band_corr_with_null(f["da"], f["ne"], FS, BANDS, shifts=shifts_raw)
    r_res, n_res = band_corr_with_null(f["da_res"], f["ne_res"], FS, BANDS, shifts=shifts_res)
    row = dict(r_all_raw=np.corrcoef(f["da"], f["ne"])[0, 1],
               r_all_res=np.corrcoef(f["da_res"], f["ne_res"])[0, 1],
               r_all_fit=np.corrcoef(f["da_fit"], f["ne_fit"])[0, 1])
    for k, b in enumerate(BAND_NAMES):
        for kind, r, nul in (("raw", r_raw, n_raw), ("res", r_res, n_res)):
            row[f"r_{kind}[{b}]"] = r[k]
            row[f"null_{kind}_median[{b}]"] = np.median(nul[k])
            # two-sided shift p of the session: |null| >= |r|
            row[f"p_{kind}[{b}]"] = (1 + int(np.sum(np.abs(nul[k]) >= abs(r[k])))) / (1.0 + N_NULL)
    return row, dict(raw=n_raw, res=n_res)


def xcorr_row(fits):
    """Section 5b: cross-correlation of NE with DA (+ lag = NE later), raw and task residual."""
    f = fits["task"]
    _, xc_res = norm_xcorr(f["ne_res"], f["da_res"], FS, maxlag=MAXLAG_S)
    _, xc_raw = norm_xcorr(f["ne"], f["da"], FS, maxlag=MAXLAG_S)
    return dict(xc_raw=xc_raw, xc_res=xc_res)




# --------------------------------------------------------------------------------------
# 6. covariance decomposition (new, not in fip_13)
# --------------------------------------------------------------------------------------
def _cov(x, y):
    """Population covariance (mean of centred products)."""
    return float(np.mean((x - x.mean()) * (y - y.mean())))


def cov_terms(f):
    """Covariance terms of one fit (a :func:`shared.task_model.task_residuals` dict; ``None``
    entries treated as no fit, i.e. the z-scored pair is the residual).

    Returns ``cov_total, cov_fit, cov_res, cross, sd_da_res, sd_ne_res, r_res``.
    """
    zd, zn = f["da"], f["ne"]
    if "da_fit" not in f:
        fd, fn = np.zeros_like(zd), np.zeros_like(zn)
    else:
        fd, fn = f["da_fit"], f["ne_fit"]
    rd, rn = zd - fd, zn - fn
    sd_d, sd_n = float(np.std(rd)), float(np.std(rn))
    c_res = _cov(rd, rn)
    return dict(cov_total=_cov(zd, zn), cov_fit=_cov(fd, fn), cov_res=c_res,
                cross=_cov(fd, rn) + _cov(rd, fn), sd_da_res=sd_d, sd_ne_res=sd_n,
                r_res=c_res / (sd_d * sd_n))


def cov_decomposition(pair, fits, me_shifts):
    """Section 6 for one session.

    Returns ``(models, row)``: ``models`` one dict per model of :data:`COV_MODELS`
    (:func:`cov_terms`), and ``row`` the increments (orders C and D), their shifted-ME nulls
    and the split of the change in residual r for each step of :data:`DR_STEPS`.
    """
    t = fits["task"]
    terms = {m: cov_terms(dict(da=t["da"], ne=t["ne"]) if key is None else fits[key])
             for m, key in COV_MODELS.items()}
    cf = {m: terms[m]["cov_fit"] for m in terms}
    row = dict(me_after_task=cf["task_me"] - cf["task"], me_first=cf["me"],
               task_first=cf["task"], task_after_me=cf["task_me"] - cf["me"],
               max_abs_cross=max(abs(terms[m]["cross"]) for m in terms))
    # null: ME circularly shifted, as fip_13 section 1
    null_after, null_first = [], []
    for s in me_shifts:
        cols = tm.lagged_columns(np.roll(pair["me"], s), FS, ME_LAGS_S)
        null_after.append(cov_terms(tm.task_residuals(pair, KERNEL_S, extra=cols))["cov_fit"]
                          - cf["task"])
        null_first.append(cov_terms(tm.task_residuals(pair, KERNEL_S, extra=cols,
                                                      task=False))["cov_fit"])
    for name, nul in (("me_after_task", np.array(null_after)), ("me_first", np.array(null_first))):
        obs = row[name]
        row[f"{name}_null"] = float(np.median(nul))
        row[f"{name}_vs_null"] = obs - float(np.median(nul))
        row[f"{name}_p"] = (1 + int(np.sum(np.abs(nul) >= abs(obs)))) / (1.0 + len(nul))
    # split of the change in residual r (exact): dr = dc / s_a + c_b (1 / s_b - 1 / s_a)
    for step, (a, b, _) in DR_STEPS.items():
        ca, cb = terms[a]["cov_res"], terms[b]["cov_res"]
        sa = terms[a]["sd_da_res"] * terms[a]["sd_ne_res"]
        sb = terms[b]["sd_da_res"] * terms[b]["sd_ne_res"]
        row.update({f"dr[{step}]": cb / sb - ca / sa, f"num[{step}]": (cb - ca) / sa,
                    f"den[{step}]": cb * (1 / sb - 1 / sa), f"s_ratio[{step}]": sa / sb})
    return terms, row


# --------------------------------------------------------------------------------------
# run
# --------------------------------------------------------------------------------------
def draw_shifts(ns, seed=SEED):
    """Every random draw, in fip_13's order: the ME shifts of all sessions (section 1), then
    per session the band-null shifts (raw, residual). ``ns`` = samples per session."""
    rng = np.random.default_rng(seed)
    lo = int(MIN_SHIFT_ME_S * FS)
    me = [rng.integers(lo, n - lo, N_SHIFT_ME) for n in ns]
    band = [(_shifts(n, FS, N_NULL, MIN_SHIFT_BAND_S, rng), _shifts(n, FS, N_NULL, MIN_SHIFT_BAND_S, rng))
            for n in ns]
    return me, band


def session_measures(pair, n, me_shifts, band_shifts):
    """Sections 4-6 of one session (a :func:`shared.task_model.as_pair` dict)."""
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="Mean of empty slice")
        fits = session_fits(pair)
        row = dict(subject=pair["subject"], session=pair["session"], n_samples=n,
                   **coupling_row(pair, fits))
        brow, nul = band_row(fits, *band_shifts)
        row.update(brow)
        terms, crow = cov_decomposition(pair, fits, me_shifts)
    models = [dict(subject=pair["subject"], session=pair["session"], model=m, **v)
              for m, v in terms.items()]
    return dict(row=row, nulls=nul, xc=xcorr_row(fits), cov_models=models,
                cov_row=dict(subject=pair["subject"], session=pair["session"], **crow))


def run(recs, roles, seed=SEED, n_jobs=1, verbose=False):
    """Sections 4-6 on loaded records with ME.

    Returns a dict of tidy tables (``sessions``, ``animals``, ``bands``, ``numbers``,
    ``xcorr_curves``, ``cov_models``, ``cov_sessions``, ``cov_animals``, ``cov_numbers``) and
    the arrays the plots use (``band_raw``, ``band_res``, ``gm_null_raw``, ``gm_null_res``,
    ``xc_raw_animal``, ``xc_res_animal``, ``example``). ``n_jobs`` > 1 runs sessions in
    parallel (joblib); the numbers do not depend on it.
    """
    t_start = time.time()
    me_shifts, band_shifts = draw_shifts([r["n"] for r in recs], seed)
    pairs = [tm.as_pair(r, roles[r["ses_idx"]]) for r in recs]
    args = list(zip(pairs, [r["n"] for r in recs], me_shifts, band_shifts))
    if n_jobs > 1:
        from joblib import Parallel, delayed
        out = Parallel(n_jobs=n_jobs, verbose=5 if verbose else 0)(
            delayed(session_measures)(*a) for a in args)
    else:
        out = []
        for i, a in enumerate(args):
            out.append(session_measures(*a))
            if verbose and (i + 1) % 10 == 0:
                print(f"  {i + 1} / {len(args)} sessions ({time.time() - t_start:.0f} s)",
                      flush=True)
    sess = pd.DataFrame([o["row"] for o in out])
    subjects = sess["subject"].tolist()
    nulls_raw = [o["nulls"]["raw"] for o in out]
    nulls_res = [o["nulls"]["res"] for o in out]
    xcs = [o["xc"] for o in out]

    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="Sample size too small")
        warnings.filterwarnings("ignore", message="Exact p-value calculation")
        warnings.filterwarnings("ignore", message="Mean of empty slice")
        # section 4
        animals = st.animal_means(sess, list(RESIDUALIZATIONS), by_session=False)
        animals["task_me_minus_task"] = animals["minus_task_me"] - animals["minus_task"]
        animals["me_minus_raw"] = animals["minus_me"] - animals["raw"]
        # section 5
        rcols = [f"r_raw[{b}]" for b in BAND_NAMES]
        ecols = [f"r_res[{b}]" for b in BAND_NAMES]
        labs, band_raw = st.group_means(sess[rcols].to_numpy(), subjects)
        _, band_res = st.group_means(sess[ecols].to_numpy(), subjects)
        # null of the grand mean: shift draw k averaged over sessions, then animals
        gm_null_raw = st.group_means(nulls_raw, subjects)[1].mean(0)
        gm_null_res = st.group_means(nulls_res, subjects)[1].mean(0)
        whole = st.animal_means(sess, ["r_all_raw", "r_all_res", "r_all_fit", "da_r2_task",
                                       "ne_r2_task"], by_session=False)
        for k, b in enumerate(BAND_NAMES):
            animals[f"raw, {b}"] = band_raw[:, k]
            animals[f"task-residual, {b}"] = band_res[:, k]
        animals = animals.join(whole)
        bands = _bands_table(band_raw, band_res, gm_null_raw, gm_null_res)
        _, xc_raw_animal = st.group_means([x["xc_raw"] for x in xcs], subjects)
        _, xc_res_animal = st.group_means([x["xc_res"] for x in xcs], subjects)
        animals["xc_res_peak_lag"] = LAGS[np.argmax(np.abs(xc_res_animal), 1)]
        animals["xc_raw_peak_lag"] = LAGS[np.argmax(np.abs(xc_raw_animal), 1)]
        numbers = numbers_table(animals, sess)
        # section 6 (new)
        cov_models = pd.DataFrame([m for o in out for m in o["cov_models"]])
        cov_sess = pd.DataFrame([o["cov_row"] for o in out])
        cov_animal = _cov_animal(cov_models, cov_sess)
        cov_nums = cov_numbers(cov_animal, cov_sess)

    xcorr_curves = pd.concat(
        [pd.DataFrame({"kind": kind, "subject": s, "lag_s": LAGS, "value": y})
         for kind, arr in (("raw", xc_raw_animal), ("task-residual", xc_res_animal))
         for s, y in zip(labs, arr)], ignore_index=True)
    # example (fip_13 section 2): the session whose NE R² gain from ME is closest to the median
    d_r2 = (sess["ne_r2_task_me"] - sess["ne_r2_task"]).to_numpy()
    ex = recs[int(np.argmin(np.abs(d_r2 - np.median(d_r2))))]
    r = roles[ex["ses_idx"]]
    example = dict(session=ex["ses_idx"], t=ex["t0"] + np.arange(ex["n"]) / ex["fs"],
                   da=ex["z"][r["da"]], ne=ex["z"][r["ne"]])
    if verbose:
        print(f"  sessions done ({time.time() - t_start:.0f} s)", flush=True)
    return dict(sessions=sess, animals=animals, bands=bands, numbers=numbers,
                xcorr_curves=xcorr_curves, band_raw=band_raw, band_res=band_res,
                gm_null_raw=gm_null_raw, gm_null_res=gm_null_res, xc_raw_animal=xc_raw_animal,
                xc_res_animal=xc_res_animal, subjects=labs, example=example,
                cov_models=cov_models, cov_sessions=cov_sess, cov_animals=cov_animal,
                cov_numbers=cov_nums, n_animals=len(labs), n_sessions=len(sess))


def _bands_table(band_raw, band_res, gm_null_raw, gm_null_res):
    """The notebook's section 5 table: mean over animals, grand-mean null 2.5-97.5 %,
    Wilcoxon p, animals positive."""
    rows = []
    for k, b in enumerate(BAND_NAMES):
        row = dict(band=b, f_lo_hz=BANDS[k][0], f_hi_hz=BANDS[k][1])
        for kind, arr, nul in (("raw", band_raw, gm_null_raw), ("residual", band_res, gm_null_res)):
            m, p, n = st.wilcoxon_animals(arr[:, k])
            lo, hi = np.percentile(nul[k], [2.5, 97.5])
            row.update({f"{kind}_r": m, f"{kind}_null_2.5": lo, f"{kind}_null_97.5": hi,
                        f"{kind}_p": p, f"{kind}_positive": f"{int((arr[:, k] > 0).sum())}/{n}"})
        rows.append(row)
    return pd.DataFrame(rows).set_index("band")


def _row(section, measure, animals, col, sess=None, p_col=None):
    """Mean over animals, SEM, Wilcoxon p, animals positive; sessions with shift p < 0.05."""
    v = animals[col]
    m, p, n = st.wilcoxon_animals(v)
    out = dict(section=section, measure=measure, mean=m,
               sem=v.std(ddof=1) / np.sqrt(v.notna().sum()), p=p,
               animals_positive=f"{int((v > 0).sum())}/{n}", n_animals=n, sessions_p_lt_05="")
    if sess is not None and p_col is not None:
        out["sessions_p_lt_05"] = f"{int((sess[p_col] < 0.05).sum())}/{int(sess[p_col].notna().sum())}"
    return out


def numbers_table(animals, sess=None):
    """The notebook's section 6 rows for sections 4 and 5 (plus SEM and n)."""
    S = [_row("4", f"DA–NE r, {c}", animals, c) for c in RESIDUALIZATIONS]
    S += [_row("4", "DA–NE r: (− task − ME) minus (− task)", animals, "task_me_minus_task"),
          _row("4", "DA–NE r: (− ME) minus raw", animals, "me_minus_raw")]
    S += [_row("5", f"DA–NE r, raw, {b}", animals, f"raw, {b}", sess, f"p_raw[{b}]")
          for b in BAND_NAMES]
    S += [_row("5", f"DA–NE r, task-residual, {b}", animals, f"task-residual, {b}", sess,
               f"p_res[{b}]") for b in BAND_NAMES]
    S += [_row("5", f"whole-signal r, {c}", animals, c)
          for c in ("r_all_raw", "r_all_res", "r_all_fit")]
    return pd.DataFrame(S).set_index(["section", "measure"])




COV_TERMS = ["cov_total", "cov_fit", "cov_res", "cross", "sd_da_res", "sd_ne_res", "r_res"]


def _cov_animal(cov_models, cov_sess):
    """Per-animal means: one column per model x term (``<term>[<model>]``) and every
    per-session column of ``cov_sess``."""
    wide = cov_models.pivot_table(index=["subject", "session"], columns="model", values=COV_TERMS)
    wide.columns = [f"{t}[{m}]" for t, m in wide.columns]
    wide = wide.reset_index().merge(cov_sess, on=["subject", "session"])
    cols = [c for c in wide.columns if c not in ("subject", "session")]
    out = st.animal_means(wide, cols, by_session=False)
    for m in COV_MODELS:
        out[f"sd_product[{m}]"] = (wide.assign(v=wide[f"sd_da_res[{m}]"] * wide[f"sd_ne_res[{m}]"])
                                   .groupby("subject")["v"].mean())
    return out


def cov_numbers(cov_animal, cov_sess):
    """Section 6 rows: covariance terms per model, the ME and task increments in both orders
    against the shifted-ME null, and the split of the change in residual r."""
    S = []
    for m in ("raw", "task", "me", "task_me"):
        lab = {"raw": "raw (no fit)", "task": "task", "me": "ME alone",
               "task_me": "task + ME"}[m]
        S += [_row("6", f"{lab}: {t}", cov_animal, f"{t}[{m}]")
              for t in COV_TERMS if not (m == "raw" and t in ("cov_fit", "cross"))]
    S += [_row("6", "C: task first, cov_fit[task]", cov_animal, "task_first"),
          _row("6", "C: ME after task, Δcov_fit", cov_animal, "me_after_task", cov_sess,
               "me_after_task_p"),
          _row("6", "C: ME after task, shifted-ME null median", cov_animal, "me_after_task_null"),
          _row("6", "C: ME after task minus null", cov_animal, "me_after_task_vs_null"),
          _row("6", "D: ME first, cov_fit[me]", cov_animal, "me_first", cov_sess, "me_first_p"),
          _row("6", "D: ME first, shifted-ME null median", cov_animal, "me_first_null"),
          _row("6", "D: ME first minus null", cov_animal, "me_first_vs_null"),
          _row("6", "D: task after ME, Δcov_fit", cov_animal, "task_after_me")]
    for step, (_, _, lab) in DR_STEPS.items():
        S += [_row("6", f"{lab}: Δr", cov_animal, f"dr[{step}]"),
              _row("6", f"{lab}: numerator part Δc / s_before", cov_animal, f"num[{step}]"),
              _row("6", f"{lab}: denominator part c_after (1/s_after − 1/s_before)", cov_animal,
                   f"den[{step}]"),
              _row("6", f"{lab}: s_before / s_after", cov_animal, f"s_ratio[{step}]")]
    out = pd.DataFrame(S).set_index(["section", "measure"])
    # with N_SHIFT_ME shifts the smallest p is 1 / (1 + N_SHIFT_ME) > 0.05, so for the ME
    # increments count the sessions whose |value| is above every shift instead
    for meas, col in (("C: ME after task, Δcov_fit", "me_after_task_p"),
                      ("D: ME first, cov_fit[me]", "me_first_p")):
        k = int((cov_sess[col] <= 1 / (1 + N_SHIFT_ME) + 1e-12).sum())
        out.loc[("6", meas), "sessions_p_lt_05"] = f"{k}/{len(cov_sess)} beyond every shift"
    out.attrs["max_abs_cross"] = float(cov_sess["max_abs_cross"].max())
    return out


# --------------------------------------------------------------------------------------
# plot
# --------------------------------------------------------------------------------------
def _style_ax(ax):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    return ax


def _strip(ax, df, cols, labels, colors, ylabel, title=None, seed=0, connect=True):
    """Per-animal points per measure (joined by grey lines), the mean as a bar, Wilcoxon stars
    against zero."""
    rng = np.random.default_rng(seed)
    x = np.arange(len(cols))
    if connect:
        for _, row in df[list(cols)].iterrows():
            ax.plot(x, row.values, color="0.8", lw=0.8, zorder=1)
    for k, c in enumerate(cols):
        v = df[c].to_numpy(float)
        ax.scatter(x[k] + (rng.random(len(v)) - 0.5) * 0.15, v, s=18, color=colors[k], zorder=2,
                   edgecolor="none")
        m, p, _ = st.wilcoxon_animals(v)
        ax.plot([x[k] - 0.25, x[k] + 0.25], [m, m], color="k", lw=2, zorder=3)
        ax.text(x[k], 1.02, st.stars(p), transform=ax.get_xaxis_transform(), ha="center",
                fontsize=8)
    ax.axhline(0, color=_NEUTRAL, lw=0.8, ls=":")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=30, ha="right")
    ax.set_ylabel(ylabel)
    if title:
        ax.set_title(title, loc="left", pad=16)
    _style_ax(ax)


def plot_coupling(ax, res):
    """Section 4: DA-NE zero-lag r per animal under each residualization."""
    _strip(ax, res["animals"], list(RESIDUALIZATIONS), list(RESIDUALIZATIONS.values()),
           ["k"] * 4, "DA–NE r (zero lag)",
           title=f"DA–NE correlation with task and movement removed ({res['n_animals']} animals)")


def plot_bands(ax, res, seed=0):
    """Section 5a: band r per animal, raw and task residual, with the 95 % shift null of the
    grand mean as a bar."""
    rng = np.random.default_rng(seed)
    x = np.arange(len(BANDS))
    for arr, nul, col, lab, dx in ((res["band_raw"], res["gm_null_raw"], "0.55", "raw", -0.12),
                                   (res["band_res"], res["gm_null_res"], "k", "task-residual", 0.12)):
        for k in range(len(BANDS)):
            ax.scatter(np.full(len(arr), x[k] + dx) + (rng.random(len(arr)) - 0.5) * 0.08,
                       arr[:, k], s=12, color=col, alpha=0.6, edgecolor="none")
            lo, hi = np.percentile(nul[k], [2.5, 97.5])
            ax.plot([x[k] + dx] * 2, [lo, hi], color=col, lw=6, alpha=0.18, solid_capstyle="butt")
        ax.plot(x + dx, arr.mean(0), color=col, marker="_", ms=18, mew=2.5, ls="-", lw=1, label=lab)
    ax.axhline(0, color=_NEUTRAL, lw=0.8, ls=":")
    ax.set_xticks(x)
    ax.set_xticklabels(BAND_NAMES)
    ax.set_xlabel("timescale (band-pass period)")
    ax.set_ylabel("DA–NE r (zero lag)")
    ax.set_title("a   correlation by timescale\n    points = animals, bar = 95% shift null of the mean",
                 loc="left")
    ax.legend()
    _style_ax(ax)


def _mean_sem(ax, x, arr, color, label):
    m, sem, _ = st.mean_sem(np.atleast_2d(arr))
    ax.plot(x, m, color=color, lw=sty.GROUP_LINEWIDTH, label=label)
    if len(arr) > 1:
        ax.fill_between(x, m - sem, m + sem, color=color, alpha=0.2, lw=0)


def plot_xcorr(ax, res):
    """Section 5b: NE x DA cross-correlation, raw and task residual (+ lag = NE later)."""
    _mean_sem(ax, LAGS, res["xc_raw_animal"], "0.6", "raw")
    _mean_sem(ax, LAGS, res["xc_res_animal"], "k", "task-residual")
    ax.axvline(0, color="k", lw=0.5, ls=":")
    ax.axhline(0, color="k", lw=0.5, ls=":")
    ax.set_xlabel("lag (s, + = NE later)")
    ax.set_ylabel("r")
    ax.set_title("b   cross-correlation", loc="left")
    ax.legend(fontsize=7)
    _style_ax(ax)


def plot_slow(ax, res):
    """Section 5c: the example session's DA and NE low-passed below ``SLOW_HZ``."""
    ex = res["example"]
    sos = sps.butter(2, SLOW_HZ, btype="low", fs=FS, output="sos")
    for s in ("da", "ne"):
        ax.plot(ex["t"] / 60, sps.sosfiltfilt(sos, ex[s]), color=SIG_COLOR[s], label=s.upper())
    ax.set_xlabel("session time (min)")
    ax.set_ylabel("z, low-passed < 1/120 Hz")
    ax.set_title(f"c   slow components, {ex['session']}", loc="left")
    ax.legend(fontsize=7)
    _style_ax(ax)




def plot_cov_components(ax, res):
    """Section 6a (new): the DA-NE covariance split by model and order, per animal: total;
    order C (task first, ME after task); order D (ME first, task after ME); the residual
    after task + ME; the cross terms. C's two parts + residual + cross = total, and so for D."""
    ca = res["cov_animals"]
    cols = ["cov_total[raw]", "task_first", "me_after_task", "me_first", "task_after_me",
            "cov_res[task_me]", "cross[task_me]"]
    labels = ["total", "C: task\nfirst", "C: ME\nafter task", "D: ME\nfirst",
              "D: task\nafter ME", "residual\n(task + ME)", "cross\nterms"]
    colors = ["0.3", TASK_COLOR, ME_COLOR, ME_COLOR, TASK_COLOR, "k", "0.6"]
    _strip(ax, ca, cols, labels, colors, "DA–NE covariance (z units)",
           title="a   DA–NE covariance by model and order", connect=False)
    for x0 in (0.5, 2.5, 4.5):
        ax.axvline(x0, color="0.9", lw=0.8, zorder=0)
    ax.set_xticklabels(labels, rotation=0, fontsize=7)


def plot_me_increment_null(ax, res):
    """Section 6b (new): ME's increment in shared predicted covariance, after the task (C) and
    first (D), against the same with ME circularly shifted (median of the shifts)."""
    ca = res["cov_animals"]
    cols = ["me_after_task", "me_after_task_null", "me_first", "me_first_null"]
    _strip(ax, ca, cols, ["C: ME after\ntask", "shifted\nME", "D: ME\nfirst", "shifted\nME"],
           [ME_COLOR, NULL_COLOR, ME_COLOR, NULL_COLOR], "Δ cov(DA_fit, NE_fit)",
           title="b   ME increment vs shifted ME", connect=False)
    ax.set_xticklabels(ax.get_xticklabels(), rotation=0, fontsize=7)


def plot_dr_split(ax, res, steps=("task_to_task_me", "me_to_task_me")):
    """Section 6c (new): change in residual DA-NE r when the second block enters, split into
    the numerator part (Δ residual covariance / s_before) and the denominator part
    (c_after (1/s_after - 1/s_before))."""
    ca = res["cov_animals"]
    cols, labels, colors = [], [], []
    for s in steps:
        short = {"task_to_task_me": "C: + ME", "me_to_task_me": "D: + task",
                 "raw_to_task": "C: task", "raw_to_me": "D: ME"}[s]
        cols += [f"dr[{s}]", f"num[{s}]", f"den[{s}]"]
        labels += [f"{short}\nΔr", "numerator", "denominator"]
        colors += ["k", "#E69F00", "#009E73"]
    _strip(ax, ca, cols, labels, colors, "Δ residual DA–NE r",
           title="c   Δr = Δc / s_before + c_after (1/s_after − 1/s_before)", connect=False)
    for x0 in np.arange(3, len(cols), 3) - 0.5:
        ax.axvline(x0, color="0.9", lw=0.8, zorder=0)
    ax.set_xticklabels(labels, rotation=0, fontsize=7)


def fig_coupling(res):
    fig, ax = plt.subplots(figsize=(6, 4.5))
    plot_coupling(ax, res)
    fig.tight_layout()
    return fig


def fig_timescales(res):
    fig = plt.figure(figsize=(17, 4.8))
    gs = GridSpec(1, 3, figure=fig, wspace=0.35, top=0.82, width_ratios=[2, 1, 1])
    plot_bands(fig.add_subplot(gs[0]), res)
    plot_xcorr(fig.add_subplot(gs[1]), res)
    plot_slow(fig.add_subplot(gs[2]), res)
    fig.suptitle(f"DA–NE correlation by timescale, raw and with the task removed "
                 f"({res['n_animals']} animals)", x=0.01, ha="left")
    return fig


def fig_cov_decomposition(res):
    fig = plt.figure(figsize=(19, 4.8))
    gs = GridSpec(1, 3, figure=fig, wspace=0.3, top=0.8, width_ratios=[1.5, 0.9, 1.3])
    plot_cov_components(fig.add_subplot(gs[0]), res)
    plot_me_increment_null(fig.add_subplot(gs[1]), res)
    plot_dr_split(fig.add_subplot(gs[2]), res)
    mx = res["cov_numbers"].attrs.get("max_abs_cross", np.nan)
    fig.suptitle("New (not in fip_13): DA–NE covariance decomposition, task first (C) and ME "
                 f"first (D) ({res['n_animals']} animals, {res['n_sessions']} sessions; "
                 f"max |cross| over sessions {mx:.1e})", x=0.01, ha="left")
    return fig


# --------------------------------------------------------------------------------------
# main
# --------------------------------------------------------------------------------------
FIGURES = (("coupling", fig_coupling), ("timescales", fig_timescales),
           ("cov_decomposition", fig_cov_decomposition))


def main(data_dir, me_root=ME_ROOT, out_dir="/scratch", subjects=None, window=Z_WINDOW,
         seed=SEED, n_jobs=1, cache_dir=None, fig_name="residual_coupling", verbose=True):
    """Compute sections 4-6, write the tables to ``<out_dir>/<fig_name>/``, then plot.

    ``data_dir`` is the FIP asset root, or a list of roots. ``window`` defaults to the stored
    rows; ``window=NOTEBOOK_WINDOW`` reproduces fip_13's grid. ``n_jobs`` sessions run in
    parallel. Returns the dict of :func:`run` plus ``log`` (N at each step).
    """
    matplotlib.use("Agg")  # here, not at import, so notebooks keep their own backend
    t_start = time.time()
    fig_dir = os.path.join(out_dir, fig_name)
    os.makedirs(fig_dir, exist_ok=True)
    log = []
    table = pd.concat([session_table_from_asset(r) for r in _roots(data_dir)], ignore_index=True)
    kept, animals = select_pairs(table, subjects, log=log)
    if kept.empty:
        print_log(log)
        raise SystemExit("no sessions survive the pair rule")
    cache_path = None
    if cache_dir:
        tag = "stored" if isinstance(window, str) else "_".join(str(w) for w in window)
        cache_path = os.path.join(cache_dir, f"{fig_name}_{tag}.pkl")
    recs, roles = load(kept, data_dir, me_root, window, cache_path, log, verbose=verbose)
    if not recs:
        raise SystemExit("no pair session has usable ME")
    res = run(recs, roles, seed, n_jobs, verbose=verbose)
    res["log"] = pd.DataFrame(log, columns=["step", "N", "animals"])
    res["pair_rule"] = animals

    tables = dict(numbers=res["numbers"], sessions=res["sessions"], animals=res["animals"],
                  bands=res["bands"], xcorr_curves=res["xcorr_curves"],
                  cov_numbers=res["cov_numbers"], cov_models=res["cov_models"],
                  cov_sessions=res["cov_sessions"], cov_animals=res["cov_animals"],
                  counts=res["log"], pair_rule=animals)
    indexed = ("numbers", "animals", "bands", "cov_numbers", "cov_animals", "pair_rule")
    for name, tab in tables.items():
        tab.to_csv(os.path.join(fig_dir, f"{name}.csv"), index=name in indexed)
    for name, make in FIGURES:
        fig = make(res)
        for ext in ("png", "pdf"):
            fig.savefig(os.path.join(fig_dir, f"{name}.{ext}"), dpi=150, bbox_inches="tight")
        plt.close(fig)
        if verbose:
            print("saved", os.path.join(fig_dir, f"{name}.png"))
    if verbose:
        fmt = lambda v: f"{v:.3g}"  # noqa: E731
        print(res["numbers"].to_string(float_format=fmt))
        print(res["bands"].to_string(float_format=fmt))
        print(res["cov_numbers"].to_string(float_format=fmt))
        print(f"max |cross| over sessions: {res['cov_numbers'].attrs['max_abs_cross']:.3g}")
        print(f"example session {res['example']['session']}; run time {time.time() - t_start:.0f} s")
    return res


# --------------------------------------------------------------------------------------
# script entry point
#
# Usage. Run from ``code/dane/`` (``code/`` upstream); as a module, because the file uses
# absolute imports of ``shared`` that break if it is run by path.
#
# From the command line:
#
#     python -m analysis.residual_coupling --data-dir /data/DANE_bilateral/ \
#         --me-root /data/fip_motion_energy_aligned --n-jobs 6
#     python -m analysis.residual_coupling --data-dir /data/DANE_bilateral/ --subjects 800886
#
# Reproducing fip_13 sections 4-5 on Code Ocean (the CSV-curated 3-channel asset; see
# docs/dane_ports/m6_residual_coupling.md):
#
#     python -m analysis.residual_coupling --data-dir /root/capsule/data/DANE_3channels_curated \
#         --me-root /root/capsule/data/fip_motion_energy_aligned \
#         --out-dir /root/capsule/scratch/dane --notebook-window
#
# From Python or a notebook:
#
#     from analysis import residual_coupling as rc
#     rc.main("/data/DANE_bilateral/")                                     # all subjects
#     rc.main("/data/DANE_bilateral/", subjects=["800886"])                # a subset
#     rc.main(root, window=rc.NOTEBOOK_WINDOW)                             # fip_13's grid
#     res = rc.run(recs, roles, n_jobs=6)                                  # tables only, no files
#
# ``subjects`` is a list of subject ids (default: all). Selection is the pair rule (same-side
# latNAcc DA + PL NE, one side per animal, >= 3 sessions), then sessions with a usable bottom
# camera. ``window`` is "stored" (default, z-score over the stored rows) or (pre_s, post_s)
# around the first / last go cue (padded, as fip_13). ``seed`` seeds the one generator (ME
# shifts, then band-null shifts, in fip_13's order). ``n_jobs`` runs sessions in parallel
# (joblib; same numbers). ``me_root`` is the ME table folder. Outputs go to
# ``<out_dir>/<fig_name>/`` (default ``/scratch/residual_coupling/``): numbers.csv,
# sessions.csv, animals.csv, bands.csv, xcorr_curves.csv, cov_{numbers,models,sessions,
# animals}.csv, counts.csv, pair_rule.csv, and coupling, timescales, cov_decomposition as
# .png (dpi 150) and .pdf. ``--cache-dir`` caches the loaded sessions.
#
# Importing this module (e.g. from a notebook) defines functions only; nothing below runs.
# --------------------------------------------------------------------------------------
if __name__ == "__main__":
    p = argparse.ArgumentParser(description=main.__doc__.split("\n")[0])
    p.add_argument("--data-dir", required=True, nargs="+", help="FIP asset root(s)")
    p.add_argument("--me-root", default=ME_ROOT)
    p.add_argument("--out-dir", default="/scratch")
    p.add_argument("--subjects", nargs="+", help="subject ids; default is all")
    p.add_argument("--notebook-window", action="store_true", help="fip_13's grid (for checks)")
    p.add_argument("--seed", type=int, default=SEED)
    p.add_argument("--n-jobs", type=int, default=1)
    p.add_argument("--cache-dir", default=None)
    p.add_argument("--fig-name", default="residual_coupling")
    a = p.parse_args()
    main(a.data_dir if len(a.data_dir) > 1 else a.data_dir[0], a.me_root, a.out_dir, a.subjects,
         NOTEBOOK_WINDOW if a.notebook_window else Z_WINDOW, a.seed, a.n_jobs, a.cache_dir,
         a.fig_name)
