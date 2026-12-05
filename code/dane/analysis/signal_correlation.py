"""
How closely do DA, NE and motion energy (ME) co-vary over a session, at what lag, and on
which timescales?

Moved from ``fip_10_correlation.ipynb`` (``movement-da-ne`` branch):

1. DA x NE in every pair session: normalized cross-correlation within +-``MAXLAG_S`` and
   magnitude-squared coherence (Welch, ``COH_NPERSEG`` samples = 51.2 s), each against
   ``N_SHIFT`` circular shifts by at least ``MIN_SHIFT_S``.
2. DA-NE, DA-ME and NE-ME on the sessions whose bottom camera passes the ME screen: the
   same measures per pair, pair against pair, and coherence in three bands (``COH_BANDS``).
3. Numbers: mean of animal means, Wilcoxon p against zero, animals positive, sessions above
   their own shift null.

Measures per session and pair ``(a, b)``
----------------------------------------
* ``peak_r``: the largest |r| within +-3 s, with its sign; ``peak_lag`` its lag
  (+ = ``a`` later than ``b``); ``r0`` the zero-lag r.
* ``peak_r_effect``: peak |r| minus the null's median peak |r|; ``p_xc`` = (1 + shifts with
  null peak |r| >= observed) / (1 + ``N_SHIFT``); ``z_xc`` the same in null SDs.
* ``coh_band``: mean coherence over ``COH_BAND_HZ`` (0.02-2 Hz); ``coh_effect`` minus the
  null's median; ``p_coh``, ``z_coh`` as above. ``coh[<band>]`` / ``coh_effect[<band>]`` /
  ``p_coh[<band>]`` per band of ``COH_BANDS`` (bins ``[lo, hi)``).

The null shifts ``b`` circularly against ``a``, which keeps each trace's autocorrelation and
removes their alignment. Pairs (``PAIRS``): ``("ne", "da")`` (+ = NE later),
``("da", "me")`` (+ = DA later), ``("ne", "me")`` (+ = NE later). Section 1 runs the
coherence as ``(da, ne)`` (NE shifted), as the notebook did.

The cross-correlation and coherence nulls (:func:`xcorr_shift_null`,
:func:`coherence_shift_null`, :func:`shift_p`, :func:`shift_z`) are ported here from the flat
``signal_utils`` / ``stats_utils`` unchanged; no other module uses them yet. One random
generator (``SEED``) is drawn in the notebook's order (section 1 over all sessions, then
section 2), so the same sessions in the same order give the notebook's nulls exactly.

Signals and selection
---------------------
DA (``latNAcc(<side>)-DA``) and NE (``PL(<side>)-LCAxonCa``) are the asset's ``data``
column (dF/F) z-scored over the grid (:mod:`shared.fip_sessions`). ME is the bottom camera
on ``ME_NORM`` (SDs above the session's 1st percentile), empty bins set to the session mean.
Selection is the pair rule (:func:`shared.pairs.pair_filter`: same-side latNAcc DA + PL NE,
one side per animal, >= 3 sessions). Session values are averaged within animal; tests are
Wilcoxon signed-rank on animal means; bands are SEM over animals.
"""

import argparse
import os
import re
import warnings

import matplotlib
import matplotlib.ticker
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.gridspec import GridSpec
from scipy import signal as sps

from shared import fip_sessions as fsn
from shared import stats as st
from shared import style as sty
from shared.pairs import PAIR_MIN_SESSIONS, pair_filter
from shared.selection import session_table_from_asset

__all__ = [
    "FS", "CAMERA", "ME_NORM", "MAXLAG_S", "N_SHIFT", "MIN_SHIFT_S", "COH_NPERSEG",
    "COH_BAND_HZ", "COH_BANDS", "PAIRS", "SEED", "EXAMPLE_SESSION", "Z_WINDOW",
    "NOTEBOOK_WINDOW", "ME_ROOT", "norm_xcorr", "circular_xcorr", "xcorr_shift_null",
    "coherence_shift_null", "shift_p", "shift_z", "select_pairs", "load", "pair_measures",
    "compute_da_ne", "compute_pairs", "numbers_table", "run", "plot_example_traces",
    "plot_xcorr", "plot_coherence", "plot_strip_by_animal", "plot_strip_by_measure",
    "plot_da_ne", "plot_pairs_example", "plot_pairs_summary", "plot_signal_me",
    "plot_pairs_bands", "main",
]

# --------------------------------------------------------------------------------------
# Per-figure choices (fip_10's setup cell)
# --------------------------------------------------------------------------------------
#: grid rate, Hz
FS = 20.0
#: ME camera
CAMERA = "BottomCamera"
#: ME scale (``shared.motion_energy.normalise_me``)
ME_NORM = "floor_sd"
#: cross-correlation lags, +- s
MAXLAG_S = 3.0
#: circular shifts per session and pair
N_SHIFT = 200
#: smallest circular shift, s
MIN_SHIFT_S = 60.0
#: Welch segment, samples (51.2 s at 20 Hz)
COH_NPERSEG = 1024
#: coherence band tested; DA power at 2 Hz is ~1% of its low-frequency power
COH_BAND_HZ = (0.02, 2.0)
#: coherence by band: slow/state, trial rate (~0.15 Hz), within trial. The first band starts
#: at the first non-zero Welch bin (1 / 51.2 s); bins are [lo, hi).
COH_BANDS = {"0.02–0.1 Hz": (1 / 51.2, 0.1), "0.1–0.5 Hz": (0.1, 0.5), "0.5–2 Hz": (0.5, 2.0)}
#: (a, b): + lag = a later than b
PAIRS = [("ne", "da"), ("da", "me"), ("ne", "me")]
#: seed of the one generator drawn for every null
SEED = 0
#: the example session (the notebook's: DA-NE peak r closest to the median)
EXAMPLE_SESSION = "800886_2025-09-03"
EXAMPLE_WINDOW_S, EXAMPLE_ZOOM_S = 180.0, 20.0
#: z-score window and grid (``shared.fip_sessions``): the stored rows
Z_WINDOW = "stored"
#: the notebook's grid, first go cue - 5 s to last go cue + 10 s (padded); for checks
NOTEBOOK_WINDOW = (5.0, 10.0)
#: ME table on Code Ocean
ME_ROOT = "/data/fip_motion_energy_aligned"

K_LAG = int(round(MAXLAG_S * FS))
LAGS = np.arange(-K_LAG, K_LAG + 1) / FS
MEASURES = ["peak_r", "peak_lag", "r0", "peak_r_effect", "coh_band", "coh_effect"]
BAND_NAMES = list(COH_BANDS)

# colors: DA and NE take their region color from shared.style (as movement_responses).
# ME and the DA-NE pair are not in shared.style, so they are set here.
_OKABE_ITO = {"orange": "#E69F00", "reddish_purple": "#CC79A7"}
_NEUTRAL = "#666666"
NULL_COLOR = "#9b9b9b"
SIG_COLOR = {"da": sty.region_color["latNAcc"], "ne": sty.region_color["PL"], "me": "0.25"}
SIG_LABEL = {"da": "DA (NAc dLight)", "ne": "NE (PL LC-axon GCaMP)", "me": "ME (bottom camera)"}
PAIR_KEY = {pr: f"{pr[0]}_{pr[1]}" for pr in PAIRS}
PAIR_LABEL = {("ne", "da"): "DA–NE", ("da", "me"): "DA–ME", ("ne", "me"): "NE–ME"}
PAIR_COLOR = {("ne", "da"): _OKABE_ITO["reddish_purple"], ("da", "me"): SIG_COLOR["da"],
              ("ne", "me"): SIG_COLOR["ne"]}
ME_UNIT = {"zscore": "z", "sd": "SD", "floor_sd": "SD above p1"}
CUE = "goCue_start_time_in_session"
_ANIMAL_HUES = ["#E69F00", "#56B4E9", "#009E73", "#0072B2", "#D55E00", "#CC79A7", "#000000",
                "#999933", "#882255"]
_ANIMAL_MARKERS = ["o", "s", "^", "D", "v", "P", "X", "*", "h"]


# --------------------------------------------------------------------------------------
# cross-correlation and coherence with circular-shift nulls (from signal_utils / stats_utils)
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
    """Circular normalized cross-correlation at every shift (FFT); index ``k`` matches
    :func:`norm_xcorr`'s lag ``k``."""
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


def xcorr_shift_null(a, b, fs, maxlag=MAXLAG_S, n_shift=N_SHIFT, min_shift_s=MIN_SHIFT_S,
                     rng=None):
    """:func:`norm_xcorr` plus a circular-shift null of the whole curve (``b`` shifted).

    Returns ``(lags_s, r, null)`` with ``null`` of shape ``(n_shift, len(lags_s))``.
    """
    lags, r = norm_xcorr(a, b, fs, maxlag)
    circ = circular_xcorr(a, b)
    n = len(circ)
    lag_i = np.round(lags * fs).astype(np.int64)
    shifts = _shifts(n, fs, n_shift, min_shift_s, rng)
    return lags, r, circ[(shifts[:, None] + lag_i[None, :]) % n]


def coherence_shift_null(a, b, fs, nperseg=COH_NPERSEG, n_shift=N_SHIFT,
                         min_shift_s=MIN_SHIFT_S, rng=None):
    """Magnitude-squared coherence (Welch) plus a circular-shift null (``b`` rolled).

    Returns ``(f, coh, null)`` with ``null`` of shape ``(n_shift, len(f))`` (float32).
    """
    a = np.asarray(a, float)
    b = np.asarray(b, float)
    f, coh = sps.coherence(a, b, fs=fs, nperseg=nperseg)
    shifts = _shifts(len(b), fs, n_shift, min_shift_s, rng)
    null = np.empty((n_shift, len(f)), np.float32)
    for i, s in enumerate(shifts):
        null[i] = sps.coherence(a, np.roll(b, s), fs=fs, nperseg=nperseg)[1]
    return f, coh, null


def shift_p(obs, null):
    """One-sided p of ``obs`` against a null sample: ``(1 + #{null >= obs}) / (1 + n)``."""
    null = np.asarray(null, float)
    null = null[np.isfinite(null)]
    return (1 + int(np.sum(null >= obs))) / (1.0 + len(null))


def shift_z(obs, null):
    """``obs`` in SDs of the null above the null mean."""
    null = np.asarray(null, float)
    null = null[np.isfinite(null)]
    if len(null) < 2 or np.std(null) == 0:
        return np.nan
    return float((obs - np.mean(null)) / np.std(null))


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
        log.append((f"  dropped animal {subj}: {r['n_used']} sessions on side {r['side_used']}",
                    int(r["n_used"]), 1))
    log.append((f"one side per animal, >= {min_sessions} sessions", len(kept),
                kept["subject_id"].nunique()))
    return kept, animals


def load(kept, data_dir, me_root=ME_ROOT, window=Z_WINDOW, cache_path=None, log=None,
         verbose=True):
    """Read the kept pairs (all of them; section 1 needs no ME).

    Returns ``(records, roles)``: one record per session (:mod:`shared.fip_sessions`) and
    ``{ses_idx: {"da": channel, "ne": channel, "side": side}}``.
    """
    log = [] if log is None else log
    sel = pd.concat([kept[["ses_idx", "subject_id"]].assign(channel=kept[c]) for c in ("da", "ne")],
                    ignore_index=True)
    recs = fsn.load_sessions(sel, _roots(data_dir), fs=FS, window=window, me_root=me_root,
                             camera=CAMERA, me_norm=ME_NORM, onset_fs=None,
                             cache_path=cache_path, verbose=False)
    log.append(("sessions read (section 1)", len(recs), len({r["subject_id"] for r in recs})))
    no_me = pd.Series([r["me_status"].split(":")[0] for r in recs if r["me_status"] != "ok"],
                      dtype=object).value_counts()
    for why, k in no_me.items():
        log.append((f"  no usable ME: {why}", int(k), np.nan))
    me = [r for r in recs if r["me_status"] == "ok"]
    log.append(("with usable ME (section 2)", len(me), len({r["subject_id"] for r in me})))
    roles = {s: {"da": d, "ne": n, "side": side}
             for s, d, n, side in zip(kept["ses_idx"], kept["da"], kept["ne"], kept["side"])}
    if verbose:
        print_log(log)
    return recs, roles


def _signals(rec, roles):
    r = roles[rec["ses_idx"]]
    out = {"da": rec["z"][r["da"]], "ne": rec["z"][r["ne"]]}
    if rec["me"] is not None:
        out["me"] = rec["me"]
    return out


# --------------------------------------------------------------------------------------
# compute
# --------------------------------------------------------------------------------------
def pair_measures(a, b, rng, coh_ab=None, keep_null=False):
    """Section 1/2 measures of one session and pair ``(a, b)`` (+ lag = ``a`` later).

    The cross-correlation is ``(a, b)`` with ``b`` shifted; the coherence is ``coh_ab``
    (default ``(a, b)``), its second signal shifted. Draws from ``rng`` in the notebook's
    order (cross-correlation shifts, then coherence shifts).

    Returns ``(row, curves)``: the measures, and ``xc``, ``coh``, ``f`` plus the null
    (full with ``keep_null``; else its 2.5/97.5 and 95th percentiles).
    """
    _, cc, null = xcorr_shift_null(a, b, FS, MAXLAG_S, N_SHIFT, MIN_SHIFT_S, rng)
    ca, cb = (a, b) if coh_ab is None else coh_ab
    f, coh, coh_null = coherence_shift_null(ca, cb, FS, COH_NPERSEG, N_SHIFT, MIN_SHIFT_S, rng)
    in_band = (f >= COH_BAND_HZ[0]) & (f <= COH_BAND_HZ[1])
    k = int(np.argmax(np.abs(cc)))
    null_peaks = np.abs(null).max(1)
    band_obs, band_null = coh[in_band].mean(), coh_null[:, in_band].mean(1)
    row = dict(peak_r=cc[k], peak_lag=LAGS[k], r0=cc[K_LAG], null_peak=np.median(null_peaks),
               null_peak_95=np.percentile(null_peaks, 95),
               peak_r_effect=abs(cc[k]) - np.median(null_peaks),
               p_xc=shift_p(abs(cc[k]), null_peaks), z_xc=shift_z(abs(cc[k]), null_peaks),
               coh_band=band_obs, coh_null=np.median(band_null),
               coh_effect=band_obs - np.median(band_null), p_coh=shift_p(band_obs, band_null),
               z_coh=shift_z(band_obs, band_null))
    for name, (lo, hi) in COH_BANDS.items():
        m = (f >= lo - 1e-9) & (f < hi)
        b_obs, b_null = coh[m].mean(), coh_null[:, m].mean(1)
        row.update({f"coh[{name}]": b_obs, f"coh_effect[{name}]": b_obs - np.median(b_null),
                    f"p_coh[{name}]": shift_p(b_obs, b_null)})
    curves = dict(f=f, xc=cc, coh=coh)
    if keep_null:
        curves.update(xc_null=null, coh_null=coh_null)
    else:
        curves.update(xc_null=np.percentile(null, [2.5, 97.5], axis=0),
                      coh_null=np.percentile(coh_null, 95, axis=0))
    return row, curves


class _Replay:
    """Stands in for the generator inside one session's fits: returns shift arrays drawn
    beforehand, in the order the fits ask for them. This lets sessions run in parallel
    with exactly the draws a serial run would make."""

    def __init__(self, draws):
        self._draws = list(draws)

    def integers(self, lo, hi, size=None):
        out = self._draws.pop(0)
        if len(out) != size or out.min() < lo or out.max() >= hi:
            raise RuntimeError("pre-drawn shifts do not match the fit's request")
        return out


def _map_sessions(fn, args, n_jobs=1):
    """``[fn(*a) for a in args]``, across ``n_jobs`` processes (joblib) when > 1."""
    if n_jobs is not None and n_jobs != 1 and len(args) > 1:
        from joblib import Parallel, delayed
        return Parallel(n_jobs=n_jobs)(delayed(fn)(*a) for a in args)
    return [fn(*a) for a in args]


def _da_ne_session(z, draws):
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="Mean of empty slice")
        return pair_measures(z["ne"], z["da"], _Replay(draws), coh_ab=(z["da"], z["ne"]),
                             keep_null=True)


def _pairs_session(z, draws):
    out = []
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="Mean of empty slice")
        for k, (a, b) in enumerate(PAIRS):
            out.append(pair_measures(z[a], z[b], _Replay(draws[2 * k:2 * k + 2])))
    return out


def compute_da_ne(recs, roles, rng, n_jobs=1):
    """Section 1: DA x NE in every session. Returns ``(sessions, curves)``; ``curves`` holds
    per-session ``xc``, ``coh`` and full nulls, ``subjects`` and ``f``.

    All shifts are drawn from ``rng`` first, in the serial order (per session: the
    cross-correlation shifts, then the coherence shifts); the fits then run across
    ``n_jobs`` processes. The numbers do not depend on ``n_jobs``."""
    sigs = [_signals(rec, roles) for rec in recs]
    draws = [[_shifts(len(z["ne"]), FS, N_SHIFT, MIN_SHIFT_S, rng),   # xcorr: (ne, da)
              _shifts(len(z["ne"]), FS, N_SHIFT, MIN_SHIFT_S, rng)]   # coherence: (da, ne)
             for z in sigs]
    out = _map_sessions(_da_ne_session, list(zip(sigs, draws)), n_jobs)
    rows, cur = [], dict(xc=[], xc_null=[], coh=[], coh_null=[], subjects=[])
    for rec, (row, c) in zip(recs, out):
        rows.append(dict(subject=rec["subject_id"], session=rec["ses_idx"], **row))
        for k in ("xc", "xc_null", "coh", "coh_null"):
            cur[k].append(c[k])
        cur["subjects"].append(rec["subject_id"])
        cur["f"] = c["f"]
    return pd.DataFrame(rows), cur


def compute_pairs(recs, roles, rng, n_jobs=1):
    """Section 2: the three pairs on the sessions with ME (``rec["me"]`` set). Returns
    ``(sessions, curves)``: one row per session x pair; ``curves[pair]`` per-session lists.

    Shifts are drawn from ``rng`` first in the serial order (per session, per pair:
    cross-correlation, then coherence), then sessions run across ``n_jobs`` processes."""
    sigs = [_signals(rec, roles) for rec in recs]
    draws = [[d for a, b in PAIRS
              for d in (_shifts(len(z[a]), FS, N_SHIFT, MIN_SHIFT_S, rng),
                        _shifts(len(z[b]), FS, N_SHIFT, MIN_SHIFT_S, rng))]
             for z in sigs]
    out = _map_sessions(_pairs_session, list(zip(sigs, draws)), n_jobs)
    rows = []
    cur = {pr: dict(xc=[], xc_null=[], coh=[], coh_null=[]) for pr in PAIRS}
    subjects, sessions = [], []
    f = None
    for rec, per_pair in zip(recs, out):
        subjects.append(rec["subject_id"])
        sessions.append(rec["ses_idx"])
        for (a, b), (row, c) in zip(PAIRS, per_pair):
            rows.append(dict(subject=rec["subject_id"], session=rec["ses_idx"],
                             pair=PAIR_KEY[(a, b)], **row))
            for k in ("xc", "xc_null", "coh", "coh_null"):
                cur[(a, b)][k].append(c[k])
            f = c["f"]
    cur["subjects"], cur["sessions"] = subjects, sessions
    cur["f"] = f if recs else None
    return pd.DataFrame(rows), cur


def _wide_animal(pair_sess, measures):
    wide = pair_sess.pivot_table(index=["subject", "session"], columns="pair", values=measures)
    wide.columns = [f"{m}_{pk}" for m, pk in wide.columns]
    return st.animal_means(wide.reset_index(), list(wide.columns), by_session=False)


def _compare(animal, measure_fmt, groups):
    """Pair against pair: Wilcoxon on per-animal differences. ``measure_fmt(group, pair)``
    gives the column."""
    rows = []
    for g in groups:
        for i, x in enumerate(PAIRS):
            for y in PAIRS[i + 1:]:
                d = animal[measure_fmt(g, x)] - animal[measure_fmt(g, y)]
                m, p, n = st.wilcoxon_animals(d)
                rows.append(dict(measure=g, comparison=f"{PAIR_LABEL[x]} − {PAIR_LABEL[y]}",
                                 mean_diff=m, p=p, animals_positive=f"{int((d > 0).sum())}/{n}"))
    return pd.DataFrame(rows)


def _row(section, measure, df, col, p=None):
    """Mean of animal means, Wilcoxon p, SEM over animals, animals positive, sessions above
    their own null (where a per-session test exists)."""
    v = df.groupby("subject")[col].mean()
    m, pv, n = st.wilcoxon_animals(v)
    out = dict(section=section, measure=measure, mean=m,
               sem=v.std(ddof=1) / np.sqrt(v.notna().sum()), p=pv,
               animals_positive=f"{int((v > 0).sum())}/{n}", n_animals=n,
               n_sessions=int(df[col].notna().sum()), sessions_p_lt_05="")
    if p is not None:
        d = df[[col, p]].dropna()
        out["sessions_p_lt_05"] = f"{int((d[p] < 0.05).sum())}/{len(d)}"
    return out


def numbers_table(dane_sess, pair_sess):
    """Section 3 (the notebook's rows), plus section 2's zero-lag r, peak |r| effect and raw
    coherence (printed in the notebook's section 2, not in its section 3)."""
    S = [_row("1", "DA–NE peak r", dane_sess, "peak_r", "p_xc"),
         _row("1", "DA–NE peak |r| minus shift-null median", dane_sess, "peak_r_effect", "p_xc"),
         _row("1", "DA–NE peak lag (s, + = NE later)", dane_sess, "peak_lag"),
         _row("1", "DA–NE zero-lag r", dane_sess, "r0"),
         _row("1", "DA–NE coherence 0.02–2 Hz", dane_sess, "coh_band", "p_coh"),
         _row("1", "DA–NE coherence 0.02–2 Hz minus shift-null median", dane_sess, "coh_effect",
              "p_coh")]
    for pr in PAIRS:
        g = pair_sess[pair_sess.pair == PAIR_KEY[pr]]
        lab = PAIR_LABEL[pr]
        S += [_row("2", f"{lab} peak r", g, "peak_r", "p_xc"),
              _row("2", f"{lab} peak lag (s)", g, "peak_lag"),
              _row("2", f"{lab} zero-lag r", g, "r0"),
              _row("2", f"{lab} peak |r| minus shift-null median", g, "peak_r_effect", "p_xc"),
              _row("2", f"{lab} coherence 0.02–2 Hz", g, "coh_band", "p_coh"),
              _row("2", f"{lab} coherence 0.02–2 Hz minus null", g, "coh_effect", "p_coh")]
        S += [_row("2", f"{lab} coherence minus null, {b}", g, f"coh_effect[{b}]", f"p_coh[{b}]")
              for b in COH_BANDS]
    return pd.DataFrame(S).set_index(["section", "measure"])


def _curve_tables(dane_cur, pair_cur, f):
    """Long tables of the animal-mean curves and the null bands (for figures elsewhere)."""
    xrows, crows = [], []

    def add(rows, x_name, x, section, pair, subjects, arr, kind="animal"):
        for subj, y in zip(subjects, arr):
            rows.append(pd.DataFrame({"section": section, "pair": pair, "kind": kind,
                                      "subject": subj, x_name: x, "value": y}))

    labs, xa = st.group_means(dane_cur["xc"], dane_cur["subjects"])
    add(xrows, "lag_s", LAGS, "1", "DA–NE", labs, xa)
    labs, ca = st.group_means(dane_cur["coh"], dane_cur["subjects"])
    add(crows, "freq_hz", f, "1", "DA–NE", labs, ca)
    for pr in PAIRS:
        c = pair_cur[pr]
        labs, xa = st.group_means(c["xc"], pair_cur["subjects"])
        add(xrows, "lag_s", LAGS, "2", PAIR_LABEL[pr], labs, xa)
        labs, ca = st.group_means(c["coh"], pair_cur["subjects"])
        add(crows, "freq_hz", f, "2", PAIR_LABEL[pr], labs, ca)
        lo_hi = st.group_means(c["xc_null"], pair_cur["subjects"])[1].mean(0)
        add(xrows, "lag_s", LAGS, "2", PAIR_LABEL[pr], ["null 2.5%", "null 97.5%"], lo_hi, "null")
        add(crows, "freq_hz", f, "2", PAIR_LABEL[pr], ["null 95%"],
            [st.group_means(c["coh_null"], pair_cur["subjects"])[1].mean(0)], "null")
    return pd.concat(xrows, ignore_index=True), pd.concat(crows, ignore_index=True)


def run(recs, roles, seed=SEED, example=EXAMPLE_SESSION, n_jobs=1):
    """Sections 1-3 on loaded records (section 2 on those with ME). ``n_jobs`` > 1 runs the
    sessions' fits in parallel (joblib); the numbers do not depend on it.

    Returns a dict of tidy tables (``dane_sess``, ``dane_animal``, ``pair_sess``,
    ``pair_animal``, ``band_animal``, ``pair_cmp``, ``band_cmp``, ``numbers``,
    ``xcorr_curves``, ``coherence_curves``) and the arrays the plots use.
    """
    rng = np.random.default_rng(seed)
    me_recs = [r for r in recs if r["me"] is not None]
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="Mean of empty slice")
        warnings.filterwarnings("ignore", message="Sample size too small")
        warnings.filterwarnings("ignore", message="Exact p-value calculation")
        dane_sess, dane_cur = compute_da_ne(recs, roles, rng, n_jobs)
        pair_sess, pair_cur = compute_pairs(me_recs, roles, rng, n_jobs)
        f = dane_cur["f"]
        dane_animal = st.animal_means(dane_sess, ["peak_r", "peak_lag", "r0", "null_peak",
                                                  "peak_r_effect", "coh_band", "coh_effect"],
                                      by_session=False)
        pair_animal = _wide_animal(pair_sess, MEASURES)
        band_animal = _wide_animal(pair_sess, [f"coh_effect[{b}]" for b in BAND_NAMES])
        pair_cmp = _compare(pair_animal, lambda m, pr: f"{m}_{PAIR_KEY[pr]}",
                            ["peak_r", "coh_effect"])
        band_cmp = _compare(band_animal, lambda b, pr: f"coh_effect[{b}]_{PAIR_KEY[pr]}",
                            BAND_NAMES).rename(columns={"measure": "band"})
        numbers = numbers_table(dane_sess, pair_sess)
        xcorr_curves, coherence_curves = _curve_tables(dane_cur, pair_cur, f)
    ex = next((r for r in recs if r["ses_idx"] == example), None)
    if ex is None:  # the session whose DA-NE peak r is closest to the median
        i = int(np.argmin(np.abs(dane_sess.peak_r - dane_sess.peak_r.median())))
        ex = recs[i]
    ex_sig = _signals(ex, roles)
    example_rec = dict(session=ex["ses_idx"], side=roles[ex["ses_idx"]]["side"],
                       t=ex["t0"] + np.arange(ex["n"]) / ex["fs"], trials=ex["trials"], **ex_sig)
    return dict(dane_sess=dane_sess, dane_animal=dane_animal, dane_cur=dane_cur,
                pair_sess=pair_sess, pair_animal=pair_animal, pair_cur=pair_cur,
                band_animal=band_animal, pair_cmp=pair_cmp, band_cmp=band_cmp, numbers=numbers,
                xcorr_curves=xcorr_curves, coherence_curves=coherence_curves, f=f,
                example=example_rec, n_animals=dane_sess["subject"].nunique(),
                n_me_animals=pair_sess["subject"].nunique() if len(pair_sess) else 0,
                n_sessions=len(dane_sess), n_me_sessions=pair_sess["session"].nunique()
                if len(pair_sess) else 0)


def per_animal_table(df, effect, p=None, z=None):
    """The notebook's per-animal table: sessions, median / min / max of ``effect``; fraction
    of sessions with p < 0.05; median / min / max of the shift-null z."""
    rows = []
    for subj, g in df.groupby("subject"):
        e = g[effect].dropna()
        r = dict(subject=subj, n_sessions=len(e), median=e.median(), min=e.min(), max=e.max())
        if p is not None:
            r["frac_p_lt_05"] = (g.loc[e.index, p] < 0.05).mean()
        if z is not None:
            zv = g.loc[e.index, z]
            r.update(z_median=zv.median(), z_min=zv.min(), z_max=zv.max())
        rows.append(r)
    return pd.DataFrame(rows).set_index("subject")


# --------------------------------------------------------------------------------------
# plot
# --------------------------------------------------------------------------------------
def _style_ax(ax):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    return ax


def plot_mean_sem(ax, x, arr, color, label=None, lw=sty.GROUP_LINEWIDTH, alpha=0.2):
    """Mean +- SEM across the rows of ``arr`` (animals), NaN-aware."""
    a = np.atleast_2d(np.asarray(arr, float))
    if a.size == 0:
        return
    m, sem, _ = st.mean_sem(a)
    ax.plot(x, m, color=color, lw=lw, label=label)
    if a.shape[0] > 1:
        ax.fill_between(x, m - sem, m + sem, color=color, alpha=alpha, lw=0)


def _animal_curves(cur, key, subjects):
    return st.group_means(cur[key], subjects)[1]


def plot_example_traces(ax, ex, win, shade=None, ax_me=None, legend=False):
    """DA and NE (z) of the example session in ``win``, with go cue and reward ticks; ME on
    ``ax_me`` if given."""
    t = ex["t"]
    m = (t >= win[0]) & (t < win[1])
    for s in ("da", "ne"):
        ax.plot(t[m], ex[s][m], color=SIG_COLOR[s], lw=1.0, label=SIG_LABEL[s])
    tr = ex["trials"]
    for col, sel, c, lab, yy in ((CUE, np.ones(len(tr), bool), _NEUTRAL, "go cue", 1.0),
                                 ("reward_outcome_time_in_session",
                                  tr["earned_reward"].fillna(0).astype(bool).to_numpy(),
                                  _OKABE_ITO["orange"], "reward", 0.95)):
        tt = tr.loc[sel, col].dropna().to_numpy()
        tt = tt[(tt >= win[0]) & (tt < win[1])]
        ax.plot(tt, np.full(len(tt), yy), "|", color=c, ms=7, mew=1.2, label=lab,
                transform=ax.get_xaxis_transform(), clip_on=False)
    axes = [ax]
    if ax_me is not None and "me" in ex:
        ax_me.plot(t[m], ex["me"][m], color=SIG_COLOR["me"], lw=1.0, label=SIG_LABEL["me"])
        ax_me.set_ylabel(f"ME ({ME_UNIT[ME_NORM]})")
        ax.tick_params(labelbottom=False)
        axes.append(ax_me)
    for a in axes:
        if shade:
            a.axvspan(*shade, color=NULL_COLOR, alpha=0.2, lw=0)
        a.set_xlim(win)
        _style_ax(a)
    axes[-1].set_xlabel("time from first go cue (s)")
    axes[-1].xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(5))
    ax.set_ylabel("DA, NE (z)")
    if legend:
        h, lab = ax.get_legend_handles_labels()
        if len(axes) > 1:
            h2, l2 = ax_me.get_legend_handles_labels()
            h, lab = h + h2, lab + l2
        ax.legend(h, lab, loc="lower right", bbox_to_anchor=(1.0, 1.08), ncol=5, frameon=False,
                  fontsize=8)


def plot_xcorr(ax, curves, color, label, null=None, animals=True, xlabel="lag (s)"):
    """Mean +- SEM over animals of ``curves`` (animals x lags), grey animal curves, and a
    null band ``(lo, hi)``."""
    if null is not None:
        ax.fill_between(LAGS, null[0], null[1], color=NULL_COLOR, alpha=0.35, lw=0,
                        label="shift null (95%)")
    if animals:
        for c in curves:
            ax.plot(LAGS, c, color="0.78", lw=0.7)
    plot_mean_sem(ax, LAGS, curves, color, label)
    ax.axvline(0, color="k", lw=0.5, ls=":")
    ax.axhline(0, color="k", lw=0.5)
    ax.set(xlabel=xlabel, ylabel="r")
    ax.legend(fontsize=7, loc="upper left", frameon=False)
    _style_ax(ax)


def plot_coherence(ax, f, curves, color, label, null=None, animals=True, fmax=COH_BAND_HZ[1],
                   null_color=None):
    """Mean +- SEM coherence over animals (log frequency) with a dashed 95% null."""
    sel = (f >= COH_BAND_HZ[0]) & (f <= fmax)
    if animals:
        for c in curves:
            ax.plot(f[sel], c[sel], color="0.78", lw=0.7)
    plot_mean_sem(ax, f[sel], np.asarray(curves)[:, sel], color, label)
    if null is not None:
        ax.plot(f[sel], null[sel], color=null_color or color, lw=1.2, ls="--", alpha=0.8,
                label="95% shift null" if null_color else None)
    ax.set_xscale("log")
    ax.set(xlabel="frequency (Hz)", ylabel="coherence")
    ax.legend(fontsize=7, loc="upper right", frameon=False)
    _style_ax(ax)


def plot_strip_by_animal(ax, df, col, order, ylabel, null_col=None, p_col=None, seed=0):
    """A point per session grouped by animal, a black tick at the animal mean; the session's
    null 95th percentile as a grey dash; sessions with p < 0.05 above each animal."""
    rng = np.random.default_rng(seed)
    for x, subj in enumerate(order):
        color, marker = (_ANIMAL_HUES[x % len(_ANIMAL_HUES)],
                         _ANIMAL_MARKERS[x % len(_ANIMAL_MARKERS)])
        g = df[df["subject"] == subj]
        xs = x + (rng.random(len(g)) - 0.5) * 0.35
        if null_col is not None:
            ax.scatter(xs, g[null_col].to_numpy() * np.sign(g[col].to_numpy()), s=40, marker="_",
                       color=NULL_COLOR, lw=1.5, zorder=1)
        ax.scatter(xs, g[col], s=14, color=color, marker=marker, alpha=0.7, lw=0, zorder=2)
        ax.plot([x - 0.3, x + 0.3], [g[col].mean()] * 2, color="k", lw=2, zorder=3)
        if p_col is not None:
            ax.text(x, 1.01, "%d/%d" % (int((g[p_col] < 0.05).sum()), len(g)), ha="center",
                    fontsize=7, transform=ax.get_xaxis_transform())
    ax.axhline(0, color="k", lw=0.5, ls=":")
    ax.set_xticks(range(len(order)))
    ax.set_xticklabels([f"{s} ({int((df['subject'] == s).sum())})" for s in order], rotation=45,
                       ha="right", fontsize=7)
    ax.set_ylabel(ylabel)
    _style_ax(ax)


def plot_strip_by_measure(ax, df, cols, labels, colors, ylabel, title=None, seed=0):
    """Per-animal points per measure joined by grey lines, the mean as a bar, Wilcoxon stars
    against zero."""
    rng = np.random.default_rng(seed)
    x = np.arange(len(cols))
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
    ax.set_xticklabels(labels)
    ax.set_ylabel(ylabel)
    if title:
        ax.set_title(title, loc="left", pad=14)
    _style_ax(ax)


def _windows(ex):
    t_mid = 0.5 * (ex["t"][0] + ex["t"][-1])
    return ((t_mid - EXAMPLE_WINDOW_S / 2, t_mid + EXAMPLE_WINDOW_S / 2),
            (t_mid - EXAMPLE_ZOOM_S / 2, t_mid + EXAMPLE_ZOOM_S / 2))


def plot_da_ne(res):
    """Section 1 figure: example traces, cross-correlation and coherence (example and over
    animals), peak r and lag per session by animal."""
    cur, ex, f = res["dane_cur"], res["example"], res["f"]
    sess = res["dane_sess"]
    i = list(sess["session"]).index(ex["session"])
    ex_row = sess.iloc[i]
    subj = cur["subjects"]
    fig = plt.figure(figsize=(16, 13))
    gs = GridSpec(3, 3, figure=fig, hspace=0.6, wspace=0.3, top=0.92)
    win_a, win_z = _windows(ex)
    ax = fig.add_subplot(gs[0, :2])
    plot_example_traces(ax, ex, win_a, shade=win_z, legend=True)
    ax.set_title(f"a   example session {ex['session']} ({ex['side']})", loc="left")
    ax = fig.add_subplot(gs[0, 2])
    plot_example_traces(ax, ex, win_z)
    ax.set_title(f"b   zoom, {EXAMPLE_ZOOM_S:.0f} s", loc="left")

    ax = fig.add_subplot(gs[1, 0])
    plot_xcorr(ax, cur["xc"][i][None], "k", "observed",
               null=np.percentile(cur["xc_null"][i], [2.5, 97.5], axis=0), animals=False,
               xlabel="lag (s, + = NE later)")
    ax.plot(ex_row.peak_lag, ex_row.peak_r, "o", color="k", ms=7)
    ax.set_title(f"c   example: peak r = {ex_row.peak_r:+.2f} at {ex_row.peak_lag:+.2f} s",
                 loc="left")
    ax = fig.add_subplot(gs[1, 1])
    null_grand = _animal_curves(cur, "xc_null", subj).mean(0)
    plot_xcorr(ax, _animal_curves(cur, "xc", subj), "k", "mean over animals",
               null=np.percentile(null_grand, [2.5, 97.5], axis=0), xlabel="lag (s, + = NE later)")
    ax.set_title(f"d   mean over animals (n = {res['n_animals']}); grey = animals", loc="left")
    ax = fig.add_subplot(gs[1, 2])
    plot_coherence(ax, f, cur["coh"][i][None], "k", "observed",
                   null=np.percentile(cur["coh_null"][i], 95, axis=0), animals=False,
                   null_color=NULL_COLOR)
    ax.set_title(f"e   example coherence (0.02–2 Hz mean: p = {ex_row.p_coh:.3f})", loc="left")
    ax = fig.add_subplot(gs[2, 0])
    plot_coherence(ax, f, _animal_curves(cur, "coh", subj), "k", "mean over animals",
                   null=np.percentile(_animal_curves(cur, "coh_null", subj).mean(0), 95, axis=0),
                   null_color=NULL_COLOR)
    ax.set_title(f"f   coherence, mean over animals (n = {res['n_animals']})", loc="left")

    order = list(res["dane_animal"]["peak_r"].sort_values().index)
    ax = fig.add_subplot(gs[2, 1])
    plot_strip_by_animal(ax, sess, "peak_r", order, "peak r", null_col="null_peak_95", p_col="p_xc")
    ax.set_title("g   peak r per session\n(grey dash: the session's null 95th pct)", loc="left",
                 pad=14)
    ax = fig.add_subplot(gs[2, 2])
    plot_strip_by_animal(ax, sess, "peak_lag", order, "peak lag (s, + = NE later)")
    ax.set_title("h   peak lag per session, by animal", loc="left", pad=14)
    fig.suptitle(f"1. DA × NE cross-correlation and coherence — {res['n_sessions']} sessions, "
                 f"{res['n_animals']} animals", x=0.01, ha="left")
    return fig


def plot_pairs_example(res):
    """Section 2, one session: traces with ME, the three cross-correlations and coherences."""
    ex, cur, f = res["example"], res["pair_cur"], res["f"]
    if ex["session"] not in cur["sessions"]:
        return None
    i = cur["sessions"].index(ex["session"])
    rows = res["pair_sess"][res["pair_sess"].session == ex["session"]].set_index("pair")
    fig = plt.figure(figsize=(16, 10))
    gs = GridSpec(3, 3, figure=fig, height_ratios=[1.0, 0.6, 1.3], hspace=0.25, wspace=0.28,
                  top=0.9)
    gsb = GridSpec(3, 3, figure=fig, height_ratios=[1.0, 0.6, 1.3], hspace=0.55, wspace=0.28,
                   top=0.9)
    win_a, win_z = _windows(ex)
    ax = fig.add_subplot(gs[0, :2])
    plot_example_traces(ax, ex, win_a, shade=win_z, ax_me=fig.add_subplot(gs[1, :2], sharex=ax),
                        legend=True)
    ax.set_title(f"a   {EXAMPLE_WINDOW_S:.0f} s", loc="left", pad=24)
    ax = fig.add_subplot(gs[0, 2])
    plot_example_traces(ax, ex, win_z, ax_me=fig.add_subplot(gs[1, 2], sharex=ax))
    ax.set_title(f"b   zoom, {EXAMPLE_ZOOM_S:.0f} s", loc="left", pad=24)

    ax = fig.add_subplot(gsb[2, 0])
    for pr in PAIRS:
        lo, hi = cur[pr]["xc_null"][i]
        ax.fill_between(LAGS, lo, hi, color=PAIR_COLOR[pr], alpha=0.12, lw=0)
        r = rows.loc[PAIR_KEY[pr]]
        ax.plot(LAGS, cur[pr]["xc"][i], color=PAIR_COLOR[pr], lw=2,
                label=f"{PAIR_LABEL[pr]}: r = {r.peak_r:+.2f} at {r.peak_lag:+.2f} s")
        ax.plot(r.peak_lag, r.peak_r, "o", color=PAIR_COLOR[pr], ms=7)
    ax.axvline(0, color="k", lw=0.5, ls=":")
    ax.axhline(0, color="k", lw=0.5)
    ax.set(xlabel="lag (s); + = NE later (DA–NE, NE–ME), DA later (DA–ME)", ylabel="r")
    ax.set_ylim(top=1.5 * rows["peak_r"].abs().max())
    ax.set_title("c   cross-correlation (bands: shift null 95%)", loc="left")
    ax.legend(fontsize=8, loc="upper left", frameon=False)
    _style_ax(ax)

    ax = fig.add_subplot(gsb[2, 1])
    sel = (f >= COH_BAND_HZ[0]) & (f <= COH_BAND_HZ[1])
    for pr in PAIRS:
        r = rows.loc[PAIR_KEY[pr]]
        ax.semilogx(f[sel], cur[pr]["coh"][i][sel], color=PAIR_COLOR[pr], lw=1.4,
                    label=f"{PAIR_LABEL[pr]}: {r.coh_band:.2f} (null {r.coh_band - r.coh_effect:.2f})")
        ax.semilogx(f[sel], cur[pr]["coh_null"][i][sel], color=PAIR_COLOR[pr], lw=1, ls="--",
                    alpha=0.7)
    ax.set(xlabel="frequency (Hz)", ylabel="coherence")
    ax.set_title("d   coherence (dashed: shift null 95%)", loc="left")
    ax.legend(fontsize=8, loc="upper right", frameon=False, title="mean 0.02–2 Hz",
              title_fontsize=8)
    _style_ax(ax)

    ax = fig.add_subplot(gsb[2, 2])
    ax.axis("off")
    cells = [[PAIR_LABEL[pr]] + [f"{rows.loc[PAIR_KEY[pr], c]:+.2f}" for c in ("peak_r", "peak_lag", "r0")]
             + [f"{rows.loc[PAIR_KEY[pr], 'coh_effect']:.2f}"] for pr in PAIRS]
    tbl = ax.table(cellText=cells, colLabels=["pair", "peak r", "lag (s)", "r at 0", "coh − null"],
                   loc="center", cellLoc="center")
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(10)
    tbl.scale(1, 2.2)
    for k, pr in enumerate(PAIRS):
        tbl[k + 1, 0].get_text().set_color(PAIR_COLOR[pr])
    ax.set_title("e   this session", loc="left")
    fig.suptitle(f"2. DA, NE and ME: one session ({ex['session']}, {ex['side']})", x=0.01,
                 ha="left")
    return fig


def plot_pairs_summary(res):
    """Section 2 over animals: cross-correlation and coherence of each pair, and per-animal
    peak r, lag and coherence."""
    cur, f, subj = res["pair_cur"], res["f"], res["pair_cur"]["subjects"]
    fig = plt.figure(figsize=(16, 10))
    gs = GridSpec(2, 6, figure=fig, hspace=0.55, wspace=0.9, top=0.9)
    ax = fig.add_subplot(gs[0, :3])
    nulls = [_animal_curves(cur[pr], "xc_null", subj).mean(0) for pr in PAIRS]
    ax.fill_between(LAGS, np.min([n[0] for n in nulls], 0), np.max([n[1] for n in nulls], 0),
                    color=NULL_COLOR, alpha=0.35, lw=0, label="shift null (95%)")
    for pr in PAIRS:
        plot_mean_sem(ax, LAGS, _animal_curves(cur[pr], "xc", subj), PAIR_COLOR[pr], PAIR_LABEL[pr])
    ax.axvline(0, color="k", lw=0.5, ls=":")
    ax.axhline(0, color="k", lw=0.5)
    ax.set(xlabel="lag (s); + = NE later (DA–NE, NE–ME), DA later (DA–ME)", ylabel="r")
    ax.set_title(f"a   cross-correlation, mean ± SEM over animals (n = {res['n_me_animals']})",
                 loc="left")
    ax.legend(fontsize=8, loc="upper left", frameon=False)
    _style_ax(ax)
    ax = fig.add_subplot(gs[0, 3:])
    for pr in PAIRS:
        plot_coherence(ax, f, _animal_curves(cur[pr], "coh", subj), PAIR_COLOR[pr], PAIR_LABEL[pr],
                       null=_animal_curves(cur[pr], "coh_null", subj).mean(0), animals=False)
    ax.set_title("b   coherence, mean ± SEM over animals (dashed: shift null 95%)", loc="left")
    labels = [PAIR_LABEL[pr] for pr in PAIRS]
    colors = [PAIR_COLOR[pr] for pr in PAIRS]
    for k, (m, ylab, title) in enumerate((("peak_r", "peak r", "c   peak r"),
                                          ("peak_lag", "peak lag (s)", "d   lag of the peak"),
                                          ("coh_effect", "coherence − shift null",
                                           "e   coherence 0.02–2 Hz"))):
        ax = fig.add_subplot(gs[1, 2 * k:2 * k + 2])
        plot_strip_by_measure(ax, res["pair_animal"], [f"{m}_{PAIR_KEY[pr]}" for pr in PAIRS],
                              labels, colors, ylab, title)
    fig.suptitle(f"2. DA, NE and ME: cross-correlation and coherence of each pair — "
                 f"{res['n_me_sessions']} sessions, {res['n_me_animals']} animals "
                 "(points = animals; stars: Wilcoxon against 0)", x=0.01, ha="left")
    return fig


def plot_signal_me(res):
    """DA x ME and NE x ME, each animal's curve."""
    cur, subj = res["pair_cur"], res["pair_cur"]["subjects"]
    fig = plt.figure(figsize=(9, 4.6))
    gs = GridSpec(1, 2, figure=fig, wspace=0.35, top=0.82)
    for j, s in enumerate(("da", "ne")):
        ax = fig.add_subplot(gs[j])
        c = cur[(s, "me")]
        plot_xcorr(ax, _animal_curves(c, "xc", subj), SIG_COLOR[s], "mean over animals",
                   null=_animal_curves(c, "xc_null", subj).mean(0),
                   xlabel=f"lag (s, + = {s.upper()} later than ME)")
        ax.set_title(f"{'ab'[j]}   {s.upper()} × ME cross-correlation", loc="left")
    fig.suptitle(f"2. Each signal against ME; grey = animals (n = {res['n_me_animals']})", x=0.01,
                 ha="left")
    return fig


def plot_pairs_bands(res):
    """Coherence by band: spectra with the bands, band profile per pair, one panel per band."""
    cur, f, subj = res["pair_cur"], res["f"], res["pair_cur"]["subjects"]
    band_animal = res["band_animal"]
    fig = plt.figure(figsize=(16, 10))
    gs = GridSpec(2, 6, figure=fig, hspace=0.55, wspace=0.9, top=0.9)
    ax = fig.add_subplot(gs[0, :3])
    for k, (lo, hi) in enumerate(COH_BANDS.values()):
        if k % 2 == 0:
            ax.axvspan(lo, hi, color=NULL_COLOR, alpha=0.15, lw=0)
    sel = (f > 0) & (f < 2.0)
    for pr in PAIRS:
        plot_mean_sem(ax, f[sel], _animal_curves(cur[pr], "coh", subj)[:, sel], PAIR_COLOR[pr],
                      PAIR_LABEL[pr])
    for name, (lo, hi) in COH_BANDS.items():
        ax.text(np.sqrt(lo * hi), 1.02, name, transform=ax.get_xaxis_transform(), ha="center",
                fontsize=8)
    ax.set_xscale("log")
    ax.set(xlabel="frequency (Hz)", ylabel="coherence")
    ax.set_title(f"a   coherence, mean ± SEM over animals (n = {res['n_me_animals']}), bands marked",
                 loc="left", pad=18)
    ax.legend(fontsize=8, loc="upper right", frameon=False)
    _style_ax(ax)
    ax = fig.add_subplot(gs[0, 3:])
    xb = np.arange(len(BAND_NAMES))
    for pr in PAIRS:
        plot_mean_sem(ax, xb, band_animal[[f"coh_effect[{b}]_{PAIR_KEY[pr]}" for b in BAND_NAMES]]
                      .to_numpy(), PAIR_COLOR[pr], PAIR_LABEL[pr])
    ax.set_xticks(xb)
    ax.set_xticklabels(BAND_NAMES)
    ax.set_xlim(-0.3, len(BAND_NAMES) - 0.7)
    ax.axhline(0, color=_NEUTRAL, lw=0.8, ls=":")
    ax.set_ylabel("coherence − shift null")
    ax.set_title("b   band profile of each pair (mean ± SEM over animals)", loc="left", pad=18)
    ax.legend(fontsize=8, loc="upper right", frameon=False)
    _style_ax(ax)
    labels = [PAIR_LABEL[pr] for pr in PAIRS]
    colors = [PAIR_COLOR[pr] for pr in PAIRS]
    y_hi = band_animal.max().max() * 1.1
    for k, b in enumerate(BAND_NAMES):
        ax = fig.add_subplot(gs[1, 2 * k:2 * k + 2])
        plot_strip_by_measure(ax, band_animal, [f"coh_effect[{b}]_{PAIR_KEY[pr]}" for pr in PAIRS],
                              labels, colors, "coherence − shift null", f"{'cde'[k]}   {b}")
        ax.set_ylim(-0.02, y_hi)
    fig.suptitle(f"2. DA, NE and ME: coherence of each pair by frequency band — "
                 f"{res['n_me_sessions']} sessions, {res['n_me_animals']} animals "
                 "(points = animals; stars: Wilcoxon against 0)", x=0.01, ha="left")
    return fig


# --------------------------------------------------------------------------------------
# main
# --------------------------------------------------------------------------------------
FIGURES = (("da_ne", plot_da_ne), ("pairs_example", plot_pairs_example),
           ("pairs_summary", plot_pairs_summary), ("signal_me_xcorr", plot_signal_me),
           ("pairs_bands", plot_pairs_bands))


def main(data_dir, out_dir="/scratch", subjects=None, me_root=ME_ROOT, window=Z_WINDOW,
         seed=SEED, cache_dir=None, fig_name="signal_correlation", verbose=True, n_jobs=1):
    """Compute sections 1-3, write the tables to ``<out_dir>/<fig_name>/``, then plot.

    ``data_dir`` is the FIP asset root, or a list of roots. ``window`` defaults to the stored
    rows; pass ``window=NOTEBOOK_WINDOW`` to reproduce fip_10's grid. ``n_jobs`` sessions run
    in parallel; the numbers do not depend on it. Returns the results dict of :func:`run`
    plus ``log`` (N at each step).
    """
    matplotlib.use("Agg")  # here, not at import, so notebooks keep their own backend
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
    res = run(recs, roles, seed, n_jobs=n_jobs)
    res["log"] = pd.DataFrame(log, columns=["step", "N", "animals"])
    res["animals"] = animals

    tables = dict(numbers=res["numbers"], sessions_da_ne=res["dane_sess"],
                  sessions_pairs=res["pair_sess"], animals_da_ne=res["dane_animal"],
                  animals_pairs=res["pair_animal"], animals_bands=res["band_animal"],
                  pair_comparisons=res["pair_cmp"], band_comparisons=res["band_cmp"],
                  xcorr_curves=res["xcorr_curves"], coherence_curves=res["coherence_curves"],
                  counts=res["log"], pair_rule=animals)
    for name, tab in tables.items():
        tab.to_csv(os.path.join(fig_dir, f"{name}.csv"),
                   index=name in ("numbers", "animals_da_ne", "animals_pairs", "animals_bands",
                                  "pair_rule"))
    for name, plot in FIGURES:
        fig = plot(res)
        if fig is None:
            continue
        for ext in ("png", "pdf"):
            fig.savefig(os.path.join(fig_dir, f"{name}.{ext}"), dpi=150, bbox_inches="tight")
        plt.close(fig)
        if verbose:
            print("saved", os.path.join(fig_dir, f"{name}.png"))
    if verbose:
        print(res["numbers"].to_string(float_format=lambda v: f"{v:.3g}"))
    return res


# --------------------------------------------------------------------------------------
# script entry point
#
# Usage. Run from ``code/dane/`` (``code/`` upstream); as a module, because the file uses
# absolute imports of ``shared`` that break if it is run by path.
#
# From the command line:
#
#     python -m analysis.signal_correlation --data-dir /data/DANE_bilateral/
#     python -m analysis.signal_correlation --data-dir /data/DANE_bilateral/ --subjects 800886
#     python -m analysis.signal_correlation --data-dir /data/DANE_bilateral/ --notebook-window
#     python -m analysis.signal_correlation --data-dir ROOT_A ROOT_B --me-root PATH --out-dir OUT
#
# Reproducing fip_10 on Code Ocean (the CSV-curated 3-channel asset; see
# docs/dane_ports/m4_signal_correlation.md):
#
#     python -m analysis.signal_correlation --data-dir /root/capsule/data/DANE_3channels_curated \
#         --me-root /root/capsule/data/fip_motion_energy_aligned \
#         --out-dir /root/capsule/scratch/dane --notebook-window
#
# From Python or a notebook:
#
#     from analysis import signal_correlation as sc
#     sc.main("/data/DANE_bilateral/")                                  # all subjects
#     sc.main("/data/DANE_bilateral/", subjects=["800886"])             # a subset
#     sc.main("/data/DANE_bilateral/", window=sc.NOTEBOOK_WINDOW)       # fip_10's grid
#     res = sc.run(recs, roles)                                         # tables only, no files
#
# ``subjects`` is a list of subject ids (default: all). Selection is the pair rule only
# (same-side latNAcc DA + PL NE, one side per animal, >= 3 sessions); there is no regions
# argument. ``window`` is "stored" (default, z-score over the stored rows) or
# (pre_s, post_s) around the first / last go cue (padded, as fip_10). ``seed`` seeds the one
# generator all shift nulls draw from. ``me_root`` is the ME table folder (default
# /data/fip_motion_energy_aligned). Outputs go to ``<out_dir>/<fig_name>/`` (default
# ``/scratch/signal_correlation/``): numbers.csv, sessions_da_ne.csv, sessions_pairs.csv,
# animals_{da_ne,pairs,bands}.csv, {pair,band}_comparisons.csv, {xcorr,coherence}_curves.csv,
# counts.csv, pair_rule.csv, and da_ne, pairs_example, pairs_summary, signal_me_xcorr,
# pairs_bands as .png (dpi 150) and .pdf. ``--cache-dir`` caches the loaded sessions.
# ``--n-jobs N`` (``n_jobs=N``) fits N sessions at a time; all shifts are drawn first, in
# the serial order, so every number is the same for any N.
#
# Importing this module (e.g. from a notebook) defines functions only; nothing below runs.
# --------------------------------------------------------------------------------------
if __name__ == "__main__":
    p = argparse.ArgumentParser(description=main.__doc__.split("\n")[0])
    p.add_argument("--data-dir", required=True, nargs="+", help="FIP asset root(s)")
    p.add_argument("--out-dir", default="/scratch")
    p.add_argument("--subjects", nargs="+", help="subject ids; default is all")
    p.add_argument("--me-root", default=ME_ROOT)
    p.add_argument("--notebook-window", action="store_true", help="fip_10's grid (for checks)")
    p.add_argument("--seed", type=int, default=SEED)
    p.add_argument("--cache-dir", default=None)
    p.add_argument("--fig-name", default="signal_correlation")
    p.add_argument("--n-jobs", type=int, default=1,
                   help="sessions in parallel (joblib); results do not depend on it")
    a = p.parse_args()
    main(a.data_dir if len(a.data_dir) > 1 else a.data_dir[0], a.out_dir, a.subjects, a.me_root,
         NOTEBOOK_WINDOW if a.notebook_window else Z_WINDOW, a.seed, a.cache_dir, a.fig_name,
         n_jobs=a.n_jobs)
