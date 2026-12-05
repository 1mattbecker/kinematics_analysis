"""
Large DA and NE transients: shared, solo, and the movement around them.

Moved from ``fip_11_transients.ipynb`` (``kinematics_analysis``):

1. Shared and solo transients: rate of large transients, solo (and shared) fraction against
   chance, chance-corrected coupling, solo fraction by size and by task context, and both
   traces around each group of peaks.
2. Detection threshold: rate and solo fraction at other prominence thresholds.
3. Matched pairs: lag between partners (against a shifted NE train) and the correlation of
   their sizes within task context.
4. Movement (ME) around large transients: window mean and peak of the animal-average trace.
5. Numbers: mean over animals, Wilcoxon p against zero, animals positive.

Definitions
-----------
Transients are peaks of each z-scored trace (``scipy.signal.find_peaks``) at least
``MIN_SEP_S`` apart. A transient is **large** at prominence >= ``LARGE_PROM`` z. It has a
**partner** when the other signal has a peak of prominence >= ``PARTNER_PROM`` z within
+-``MATCH_WIN_S`` s, and is **solo** otherwise (shared = 1 - solo). Chance is the matched
fraction when the other signal's peak train is circularly shifted within the session
(``N_SHIFT`` shifts per session and direction, each >= 30 s); the chance-corrected coupling
is (observed - chance) / (1 - chance). Task context is :func:`shared.behavior.label_context`
at the peak time.

Signals
-------
DA and NE are the asset's ``data`` column (dF/F) z-scored over ``window``
(:mod:`shared.fip_sessions`), never ``data_z`` / ``data_z_norm``. ME is the bottom camera on
``ME_NORM`` (SDs above the session's 1st percentile).

Selection and averaging
-----------------------
The pair rule (:func:`shared.pairs.pair_filter`: same-side latNAcc DA + PL NE, one side per
animal, >= 3 sessions). Sections 1-3 use every pair session; section 4 only those whose
bottom camera passes the ME screen. Session values are averaged within animal; tests are
Wilcoxon signed-rank on animal means; bands are SEM over animals. + lag = NE later.

Random nulls use one generator (``SEED``), consumed in the notebook's order: section 1's
shift nulls (session order, DA then NE), then section 3's single shift per session
(subjects sorted, sessions sorted).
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
from scipy import stats

from shared import behavior as bu
from shared import fip_sessions as fsn
from shared import signal as su
from shared import stats as st
from shared import style as sty
from shared.pairs import PAIR_MIN_SESSIONS, pair_filter
from shared.selection import session_table_from_asset

__all__ = [
    "FS", "CAMERA", "ME_NORM", "LARGE_PROM", "PARTNER_PROM", "MATCH_WIN_S", "MIN_SEP_S",
    "N_SHIFT", "MIN_SHIFT_S", "PROM_BINS", "PROM_SWEEP", "CONTEXTS", "LAG_BINS", "ETA_LAGS",
    "PEAK_WIN", "MIN_EVENTS", "MIN_AMP_PAIRS", "EXAMPLE_SESSION", "SNIP_S", "SEED", "Z_WINDOW",
    "NOTEBOOK_WINDOW", "ME_ROOT", "GROUPS", "GROUP_LABEL",
    "detect_transients", "shift_times", "coincidence_null", "shift_p", "shift_z",
    "large_transients", "select_pairs", "load", "compute_transients", "session_table",
    "animal_table", "size_curve", "solo_by_context", "peak_traces", "threshold_sweep",
    "lag_histograms", "amplitude_coupling", "me_around_transients", "me_peaks",
    "numbers_table", "run", "plot_schematic", "plot_rate", "plot_fractions", "plot_coupling",
    "plot_size_curve", "plot_context", "plot_peak_traces", "plot_lag", "plot_amplitude",
    "plot_me_traces", "plot_me_strip", "plot_me_peak", "plot_me_peak_time", "fig_section1",
    "fig_matched_pairs", "fig_me", "fig_me_peak", "main",
]

# --------------------------------------------------------------------------------------
# Per-figure choices (fip_11's setup cell)
# --------------------------------------------------------------------------------------
#: grid rate, Hz
FS = 20.0
#: ME camera and scale (``shared.motion_energy.normalise_me``)
CAMERA = "BottomCamera"
ME_NORM = "floor_sd"
#: z prominence of a "large" transient
LARGE_PROM = 2.0
#: z prominence that counts as a partner in the other signal
PARTNER_PROM = 1.0
#: a partner must peak within +- this many s
MATCH_WIN_S = 0.5
#: minimum spacing of peaks in one signal, s
MIN_SEP_S = 0.5
#: circular shifts per session and direction for the chance level, and the smallest shift, s
N_SHIFT = 100
MIN_SHIFT_S = 30.0
#: prominence bins of the size curve (section 1e) and thresholds of the sweep (section 2)
PROM_BINS = [2.0, 2.5, 3.0, 4.0, np.inf]
PROM_SWEEP = [1.5, 2.0, 2.5, 3.0]
CONTEXTS = ["rewarded", "unrewarded", "cue, no response", "licking", "quiet"]
#: lag histogram bins: 0.1 s, centred on the 20 Hz sample grid
LAG_BINS = np.arange(-1.55, 1.55 + 1e-9, 0.1)
#: lags of the traces around transient peaks, s
ETA_LAGS = np.arange(-2.0, 3.0 + 1e-9, 1 / FS)
#: ME window around the transient peak (section 4), s
PEAK_WIN = (-0.5, 0.5)
#: a session enters a group's traces / ME values with at least this many transients of it
MIN_EVENTS = 3
#: an animal x context enters the matched-pair size correlation with at least this many pairs
MIN_AMP_PAIRS = 20
#: example session of the schematic (fip_10's) and its window length, s
EXAMPLE_SESSION = "800886_2025-09-03"
SNIP_S = 20.0
#: seed of the one generator behind every random null
SEED = 0
#: z-score window and grid (``shared.fip_sessions``): the stored rows
Z_WINDOW = "stored"
#: the notebook's grid, first go cue - 5 s to last go cue + 10 s (padded); for checks
NOTEBOOK_WINDOW = (5.0, 10.0)
#: ME table on Code Ocean
ME_ROOT = "/data/fip_motion_energy_aligned"

SIGNALS = ("da", "ne")
GROUPS = [("da", True), ("da", False), ("ne", True), ("ne", False)]
GROUP_LABEL = {("da", True): "DA with NE", ("da", False): "DA solo",
               ("ne", True): "NE with DA", ("ne", False): "NE solo"}

# colors: DA and NE take their region color from shared.style (color = region). ME, chance
# and the contexts are not in shared.style, so they are set here.
_OKABE_ITO = {"orange": "#E69F00", "sky_blue": "#56B4E9", "bluish_green": "#009E73",
              "blue": "#0072B2", "vermillion": "#D55E00", "reddish_purple": "#CC79A7"}
_NEUTRAL = "#666666"
NULL_COLOR = "#9b9b9b"
SIG_COLOR = {"da": sty.region_color["latNAcc"], "ne": sty.region_color["PL"], "me": "0.25"}
SIG_LABEL = {"da": "DA (NAc dLight)", "ne": "NE (PL LC-axon GCaMP)", "me": "ME (bottom camera)"}
CONTEXT_COLOR = {"rewarded": _OKABE_ITO["vermillion"], "unrewarded": "0.45",
                 "cue, no response": _OKABE_ITO["bluish_green"], "licking": _OKABE_ITO["orange"],
                 "quiet": "0.2"}
ME_UNIT = {"zscore": "z", "sd": "SD", "floor_sd": "SD above p1"}[ME_NORM]


# --------------------------------------------------------------------------------------
# helpers ported from signal_utils / stats_utils / fip_utils (flat modules)
# --------------------------------------------------------------------------------------
def detect_transients(x, fs, prominence=2.0, min_sep_s=0.5):
    """Peaks of a z-scored trace with at least ``prominence`` of prominence.

    Prominence (height above the higher of the two flanking minima) scores a transient
    against its local surround. Returns ``i`` (sample), ``prominence``, ``height``.
    """
    x = np.asarray(x)
    i, props = sps.find_peaks(x, prominence=prominence, distance=max(1, int(min_sep_s * fs)))
    return pd.DataFrame(dict(i=i, prominence=props["prominences"], height=x[i]))


def shift_times(times, span, shift):
    """Circularly shift event times by ``shift`` s within ``span``; returned sorted."""
    lo, hi = span
    times = np.asarray(times, float)
    return np.sort(lo + np.mod(times - lo + shift, hi - lo))


def coincidence_null(times, refs, lo, hi, span, n_shift=N_SHIFT, min_shift_s=MIN_SHIFT_S,
                     rng=None):
    """Fraction of ``times`` with a ref in ``[time + lo, time + hi]`` after circularly
    shifting ``refs`` within ``span`` by at least ``min_shift_s``; ``n_shift`` values.

    Draws nothing from ``rng`` (and returns NaNs) when ``times`` is empty.
    """
    rng = rng if rng is not None else np.random.default_rng(SEED)
    times = np.asarray(times, float)
    refs = np.asarray(refs, float)
    refs = refs[(refs >= span[0]) & (refs < span[1])]
    out = np.full(n_shift, np.nan)
    if len(times) == 0:
        return out
    for k, s in enumerate(rng.uniform(min_shift_s, span[1] - span[0] - min_shift_s, n_shift)):
        out[k] = su.near_any(times, shift_times(refs, span, s), lo, hi).mean()
    return out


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


def large_transients(z_a, z_b, t0, fs, large_prom=LARGE_PROM, partner_prom=PARTNER_PROM,
                     match_win_s=MATCH_WIN_S, min_sep_s=MIN_SEP_S):
    """Large transients of ``z_a`` and whether ``z_b`` has a partner (section 1 rule).

    One row per large transient: ``i``, ``t`` (s), ``prominence``, ``lag`` (s to the nearest
    ``z_b`` peak, + = later), ``partner`` (bool).
    """
    det_a = detect_transients(z_a, fs, partner_prom, min_sep_s)
    det_b = detect_transients(z_b, fs, partner_prom, min_sep_s)
    big = det_a[det_a["prominence"] >= large_prom].reset_index(drop=True)
    big["t"] = t0 + big["i"] / fs
    _, lag = su.nearest_partner(big["t"].to_numpy(), t0 + det_b["i"].to_numpy() / fs)
    big["lag"] = lag
    big["partner"] = np.abs(lag) <= match_win_s
    return big[["i", "t", "prominence", "lag", "partner"]]


# --------------------------------------------------------------------------------------
# selection and loading
# --------------------------------------------------------------------------------------
def _roots(data_dir):
    return [data_dir] if isinstance(data_dir, (str, os.PathLike)) else list(data_dir)


def print_log(log):
    print(pd.DataFrame(log, columns=["step", "N", "animals"]).to_string(index=False))


def select_pairs(table, subjects=None, min_sessions=PAIR_MIN_SESSIONS, log=None):
    """Pair rule on the session table. Returns the kept pairs (``ses_idx, subject_id, side,
    da, ne``) and the per-animal table; appends N at each step to ``log``."""
    log = [] if log is None else log
    log.append(("session table: sessions", table["ses_idx"].nunique(), table["subject_id"].nunique()))
    if subjects is not None:
        table = table[table["subject_id"].astype(str).isin([str(s) for s in subjects])]
        log.append(("subjects requested: sessions", table["ses_idx"].nunique(),
                    table["subject_id"].nunique()))
    kept, animals = pair_filter(table, min_sessions)
    n_inv = int(animals[["L", "R"]].sum().sum())
    log.append(("same-side DA+NE pairs (session x side)", n_inv, len(animals)))
    for subj, r in animals[~animals["kept"]].iterrows():
        log.append((f"  dropped animal {subj}: {r['n_used']} pair sessions < {min_sessions}",
                    int(r["n_used"]), 1))
    log.append((f"one side per animal, >= {min_sessions} sessions", len(kept),
                kept["subject_id"].nunique()))
    return kept, animals


def load(kept, data_dir, me_root=ME_ROOT, window=Z_WINDOW, cache_path=None, log=None,
         verbose=True):
    """Read the kept pairs (all of them; ME where the camera passes the screen).

    Returns ``(records, roles)``: one record per session (:mod:`shared.fip_sessions`, in
    ``ses_idx`` order) and ``{ses_idx: {"da": channel, "ne": channel}}``.
    """
    log = [] if log is None else log
    sel = pd.concat([kept[["ses_idx", "subject_id"]].assign(channel=kept[c]) for c in ("da", "ne")],
                    ignore_index=True)
    recs = fsn.load_sessions(sel, _roots(data_dir), fs=FS, window=window, me_root=me_root,
                             camera=CAMERA, me_norm=ME_NORM, onset_fs=None,
                             cache_path=cache_path, verbose=False)
    log.append(("sessions read (sections 1-3)", len(recs), len({r["subject_id"] for r in recs})))
    no_me = pd.Series([r["me_status"].split(":")[0] for r in recs if r["me_status"] != "ok"],
                      dtype=object).value_counts()
    for why, k in no_me.items():
        log.append((f"  no ME (left out of section 4): {why}", int(k), np.nan))
    me_recs = [r for r in recs if r["me_status"] == "ok"]
    log.append(("with usable bottom-camera ME (section 4)", len(me_recs),
                len({r["subject_id"] for r in me_recs})))
    roles = {s: {"da": d, "ne": n} for s, d, n in zip(kept["ses_idx"], kept["da"], kept["ne"])}
    if verbose:
        print_log(log)
    return recs, roles


def _z(rec, roles):
    r = roles[rec["ses_idx"]]
    return {"da": rec["z"][r["da"]], "ne": rec["z"][r["ne"]]}


def _subjects(recs):
    return sorted({r["subject_id"] for r in recs})


# --------------------------------------------------------------------------------------
# 1. shared and solo transients
# --------------------------------------------------------------------------------------
def compute_transients(recs, roles, rng):
    """Detect transients, match large ones to the other signal, and draw the shift null.

    Returns ``(transients, paired)``: every peak >= ``PARTNER_PROM`` (``i, prominence,
    height, t, context, sig, subject, session``), and one row per large transient
    (``subject, session, sig, t, prominence, context, lag, partner_prom, null_frac,
    p_couple, z_couple, dur, matched, solo``). ``rng`` is consumed in session order.
    """
    trans_rows, pair_rows = [], []
    for rec in recs:
        z = _z(rec, roles)
        dur = rec["n"] / FS
        det = {s: detect_transients(z[s], FS, PARTNER_PROM, MIN_SEP_S) for s in SIGNALS}
        for s in SIGNALS:
            d = det[s]
            d["t"] = rec["t0"] + d["i"] / FS
            d["context"] = bu.label_context(d["t"].to_numpy(), rec["trials"], rec["licks"])
            d["sig"], d["subject"], d["session"] = s, rec["subject_id"], rec["ses_idx"]
            trans_rows.append(d)
        for s, o in (("da", "ne"), ("ne", "da")):
            big = det[s][det[s]["prominence"] >= LARGE_PROM]
            idx, lag = su.nearest_partner(big["t"].to_numpy(), det[o]["t"].to_numpy())
            null = coincidence_null(big["t"].to_numpy(), det[o]["t"].to_numpy(), -MATCH_WIN_S,
                                    MATCH_WIN_S, span=(rec["t0"], rec["t0"] + dur),
                                    n_shift=N_SHIFT, rng=rng)
            obs = np.mean(np.abs(lag) <= MATCH_WIN_S) if len(big) else np.nan
            pair_rows.append(pd.DataFrame(dict(
                subject=rec["subject_id"], session=rec["ses_idx"], sig=s, t=big["t"].values,
                prominence=big["prominence"].values, context=big["context"].values, lag=lag,
                partner_prom=det[o]["prominence"].to_numpy()[idx] if len(det[o]) else np.nan,
                null_frac=np.nanmean(null), p_couple=shift_p(obs, null),
                z_couple=shift_z(obs, null), dur=dur)))
    transients = pd.concat(trans_rows, ignore_index=True)
    paired = pd.concat(pair_rows, ignore_index=True)
    paired["matched"] = paired["lag"].abs() <= MATCH_WIN_S
    paired["solo"] = ~paired["matched"]
    return transients, paired


def session_table(paired):
    """Per session x signal: rate of large transients, solo fraction, chance, coupling."""
    rows = []
    for (subj, sess, sig), g in paired.groupby(["subject", "session", "sig"]):
        matched, chance = g["matched"].mean(), g["null_frac"].iloc[0]
        rows.append(dict(subject=subj, session=sess, sig=sig,
                         n_large=len(g), rate_per_min=len(g) / g["dur"].iloc[0] * 60,
                         solo_frac=1 - matched, chance_solo=1 - chance,
                         coupling=(matched - chance) / (1 - chance),
                         p_couple=g["p_couple"].iloc[0], z_couple=g["z_couple"].iloc[0]))
    return pd.DataFrame(rows)


def animal_table(solo_sess):
    """Animal means of :func:`session_table`, one column per measure x signal, with the
    shared fractions (1 - solo) added."""
    a = (solo_sess.groupby(["subject", "sig"])
         [["rate_per_min", "solo_frac", "chance_solo", "coupling"]].mean().unstack("sig"))
    a.columns = [f"{m}_{s}" for m, s in a.columns]
    for s in SIGNALS:
        a[f"shared_frac_{s}"] = 1 - a[f"solo_frac_{s}"]
        a[f"chance_shared_{s}"] = 1 - a[f"chance_solo_{s}"]
    return a


def per_animal(solo_sess):
    """The notebook's per-animal tables: per animal x signal, sessions and the median, min
    and max across sessions of rate, solo fraction and coupling; the share of sessions with
    shift p < 0.05 and the median, min and max of the shift z."""
    rows = []
    for (subj, sig), g in solo_sess.groupby(["subject", "sig"]):
        r = dict(subject=subj, sig=sig, n_sessions=len(g))
        for c in ("rate_per_min", "solo_frac", "coupling", "z_couple"):
            r.update({f"{c}_median": g[c].median(), f"{c}_min": g[c].min(), f"{c}_max": g[c].max()})
        r["frac_p_lt_05"] = (g["p_couple"] < 0.05).mean()
        rows.append(r)
    return pd.DataFrame(rows)


def size_curve(paired):
    """Solo fraction per animal x signal x prominence bin (rows ``(subject, sig)``)."""
    p = paired.assign(prom_bin=pd.cut(paired["prominence"], PROM_BINS, right=False))
    return p.groupby(["subject", "sig", "prom_bin"], observed=True)["solo"].mean().unstack("prom_bin")


def solo_by_context(paired):
    """Solo fraction per animal x signal x context (rows ``(subject, sig)``)."""
    return paired.groupby(["subject", "sig", "context"])["solo"].mean().unstack("context")


def peak_traces(recs, roles, paired):
    """Section 1g-h: DA and NE traces around large peaks of one signal, by partner.

    Returns ``{(sig, solo, trace_sig): (n_animals, n_lags)}``: per session the mean over that
    group's peaks (sessions with >= ``MIN_EVENTS``), then the mean over an animal's sessions.
    """
    eta = {}
    for subj in _subjects(recs):
        acc = {}
        for rec in (r for r in recs if r["subject_id"] == subj):
            z = _z(rec, roles)
            g = paired[paired["session"] == rec["ses_idx"]]
            for s in SIGNALS:
                for solo in (True, False):
                    t = g[(g["sig"] == s) & (g["solo"] == solo)]["t"].to_numpy()
                    if len(t) < MIN_EVENTS:
                        continue
                    for o in SIGNALS:
                        acc.setdefault((s, solo, o), []).append(
                            np.nanmean(su.peri_event_grid(z[o], rec["t0"], FS, t, ETA_LAGS), 0))
        for k, v in acc.items():
            eta.setdefault(k, []).append(np.mean(v, 0))
    return {k: np.array(v) for k, v in eta.items()}


# --------------------------------------------------------------------------------------
# 2. detection threshold
# --------------------------------------------------------------------------------------
def threshold_sweep(recs, roles):
    """Solo fraction and rate of large transients at each ``PROM_SWEEP`` threshold (partner
    threshold ``min(thr, PARTNER_PROM)``). Returns ``(animal, summary)``: animal means, and
    mean and SEM over animals per threshold x signal."""
    rows = []
    for thr in PROM_SWEEP:
        for rec in recs:
            z = _z(rec, roles)
            det = {s: detect_transients(z[s], FS, prominence=min(thr, PARTNER_PROM)) for s in SIGNALS}
            for s, o in (("da", "ne"), ("ne", "da")):
                big = det[s][det[s]["prominence"] >= thr]
                _, lag = su.nearest_partner(big["i"].to_numpy() / FS, det[o]["i"].to_numpy() / FS)
                rows.append(dict(thr=thr, subject=rec["subject_id"], session=rec["ses_idx"], sig=s,
                                 solo=np.mean(np.abs(lag) > MATCH_WIN_S) if len(big) else np.nan,
                                 rate=len(big) / (rec["n"] / FS) * 60))
    animal = pd.DataFrame(rows).groupby(["thr", "subject", "sig"])[["solo", "rate"]].mean()
    summary = animal.groupby(level=["thr", "sig"]).agg(["mean", "sem"])
    return animal, summary


# --------------------------------------------------------------------------------------
# 3. matched pairs: lag and size
# --------------------------------------------------------------------------------------
def lag_histograms(recs, paired, transients, rng):
    """Histogram of nearest NE peak - large DA peak per animal, and the same against the NE
    train circularly shifted once per session (``rng``, subjects then sessions sorted).

    Returns ``(subjects, lag_hist, lag_null)``, arrays ``(n_animals, len(LAG_BINS) - 1)``.
    """
    subjects = _subjects(recs)
    lag_hist, lag_null = [], []
    for subj in subjects:
        h_obs, h_null = [], []
        for rec in (r for r in recs if r["subject_id"] == subj):
            g = paired[(paired["session"] == rec["ses_idx"]) & (paired["sig"] == "da")]
            h_obs.append(np.histogram(g["lag"], LAG_BINS)[0] / max(len(g), 1))
            ne_t = transients[(transients["session"] == rec["ses_idx"])
                              & (transients["sig"] == "ne")]["t"].to_numpy()
            dur = rec["n"] / FS
            shifted = shift_times(ne_t, (rec["t0"], rec["t0"] + dur),
                                  rng.uniform(MIN_SHIFT_S, dur - MIN_SHIFT_S))
            _, l0 = su.nearest_partner(g["t"].to_numpy(), shifted)
            h_null.append(np.histogram(l0, LAG_BINS)[0] / max(len(g), 1))
        lag_hist.append(np.mean(h_obs, 0))
        lag_null.append(np.mean(h_null, 0))
    return subjects, np.array(lag_hist), np.array(lag_null)


def lag_summary(subjects, lag_hist, lag_null):
    """Per animal: centre of mass of the positive excess (observed - shifted) within the
    match window (s, + = NE later), and the summed excess matched fraction there."""
    centers = LAG_BINS[:-1] + 0.05
    excess = lag_hist - lag_null
    in_win = np.abs(centers) <= MATCH_WIN_S
    pos = np.clip(excess[:, in_win], 0, None)
    return pd.DataFrame({"lag_centre_s": (pos * centers[in_win]).sum(1) / pos.sum(1),
                         "excess_matched": excess[:, in_win].sum(1)},
                        index=pd.Index(subjects, name="subject"))


def amplitude_coupling(paired):
    """Spearman rho of DA and partner NE prominence for matched large-DA pairs, per animal x
    context with >= ``MIN_AMP_PAIRS`` pairs. Returns ``(rho, n_pairs)``, animals x contexts."""
    mp = paired[(paired["sig"] == "da") & paired["matched"]]
    rows = []
    for (subj, ctx), g in mp.groupby(["subject", "context"]):
        rows.append(dict(subject=subj, context=ctx, n=len(g),
                         rho=stats.spearmanr(g["prominence"], g["partner_prom"])[0]
                         if len(g) >= MIN_AMP_PAIRS else np.nan))
    long = pd.DataFrame(rows)
    rho = long.pivot(index="subject", columns="context", values="rho")
    rho = rho[[c for c in CONTEXTS if c in rho and rho[c].notna().any()]]
    n = long.pivot(index="subject", columns="context", values="n")
    return rho, n[[c for c in CONTEXTS if c in n]]


# --------------------------------------------------------------------------------------
# 4. movement around large transients
# --------------------------------------------------------------------------------------
def me_around_transients(me_recs, roles):
    """ME around large transients by group (``GROUPS``), sessions with usable ME.

    Returns ``(sess, traces)``: per session the ME mean over ``PEAK_WIN`` per group (NaN
    below ``MIN_EVENTS`` transients) and the transient counts ``n <group>``;
    ``traces[group]`` = ``[(subject, session-mean ME trace)]``.
    """
    traces = {g: [] for g in GROUPS}
    rows = []
    for rec in me_recs:
        z = _z(rec, roles)
        r = dict(subject=rec["subject_id"], session=rec["ses_idx"])
        for s, o in (("da", "ne"), ("ne", "da")):
            big = large_transients(z[s], z[o], rec["t0"], FS)
            for partner in (True, False):
                t = big.loc[big["partner"] == partner, "t"].to_numpy()
                r[f"n {GROUP_LABEL[(s, partner)]}"] = len(t)
                if len(t) < MIN_EVENTS:
                    continue
                traces[(s, partner)].append(
                    (rec["subject_id"],
                     np.nanmean(su.peri_event_grid(rec["me"], rec["t0"], FS, t, ETA_LAGS), 0)))
                r[GROUP_LABEL[(s, partner)]] = np.nanmean(
                    su.window_mean_grid(rec["me"], rec["t0"], FS, t, *PEAK_WIN))
        rows.append(r)
    return pd.DataFrame(rows), traces


def animal_traces(per_session):
    """``[(subject, trace)]`` -> ``(n_animals, n_lags)``: session traces averaged within animal."""
    if not per_session:
        return np.empty((0, len(ETA_LAGS)))
    subj, traces = zip(*per_session)
    return st.group_means(traces, subj)[1]


def me_peaks(traces):
    """Per animal and group: maximum of the animal-average ME trace within ``PEAK_WIN`` and
    its time. Returns ``(peak, peak_time)``, animals x groups."""
    in_win = (ETA_LAGS >= PEAK_WIN[0]) & (ETA_LAGS <= PEAK_WIN[1])
    rows = []
    for g in GROUPS:
        if not traces[g]:
            continue
        subj, tr = zip(*traces[g])
        labels, avg = st.group_means(tr, subj)
        for a, x in zip(labels, avg):
            k = int(np.nanargmax(x[in_win]))
            rows.append(dict(subject=a, group=GROUP_LABEL[g], peak=x[in_win][k],
                             peak_time=ETA_LAGS[in_win][k]))
    long = pd.DataFrame(rows)
    cols = [GROUP_LABEL[g] for g in GROUPS]
    return (long.pivot(index="subject", columns="group", values="peak")[cols],
            long.pivot(index="subject", columns="group", values="peak_time")[cols])


PEAK_COMPARISONS = (("NE solo", "DA solo"), ("NE with DA", "DA with NE"),
                    ("DA solo", "DA with NE"), ("NE solo", "NE with DA"))


def peak_comparisons(peak):
    """Peak ME group against group: Wilcoxon on animal differences."""
    rows = []
    for x, y in PEAK_COMPARISONS:
        d = peak[x] - peak[y]
        m, p, n = st.wilcoxon_animals(d)
        rows.append(dict(comparison=f"{x} − {y}", mean_diff=m, p=p,
                         animals_positive=f"{int((d > 0).sum())}/{n}"))
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------------------
# 5. numbers and run
# --------------------------------------------------------------------------------------
def _row(section, measure, v):
    v = pd.Series(v, dtype=float)
    m, p, n = st.wilcoxon_animals(v)
    sem = v.std(ddof=1) / np.sqrt(v.notna().sum()) if v.notna().sum() > 1 else np.nan
    return dict(section=section, measure=measure, mean=m, sem=sem, p=p,
                animals_positive=f"{int((v > 0).sum())}/{n}")


def numbers_table(res):
    """The notebook's section 5 table (plus SEM over animals and the section 4 extras: time
    of peak ME and the group-against-group peak comparisons)."""
    a = res["solo_animal"]
    rows = [_row("1", "large DA transients / min", a["rate_per_min_da"]),
            _row("1", "large NE transients / min", a["rate_per_min_ne"]),
            _row("1", "DA solo fraction", a["solo_frac_da"]),
            _row("1", "NE solo fraction", a["solo_frac_ne"]),
            _row("1", "DA shared fraction", a["shared_frac_da"]),
            _row("1", "NE shared fraction", a["shared_frac_ne"]),
            _row("1", "DA chance solo fraction", a["chance_solo_da"]),
            _row("1", "NE chance solo fraction", a["chance_solo_ne"]),
            _row("1", "DA → NE chance-corrected coupling", a["coupling_da"]),
            _row("1", "NE → DA chance-corrected coupling", a["coupling_ne"]),
            _row("3", "transient lag, centre of excess (s, + = NE later)", res["lag"]["lag_centre_s"])]
    rows += [_row("3", f"matched-pair size ρ, {c}", res["amp"][c]) for c in res["amp"]]
    rows += [_row("4", f"ME −0.5 to +0.5 s, {c}", res["me_animal"][c]) for c in res["me_animal"]]
    rows += [_row("4", f"peak ME, {c}", res["me_peak"][c]) for c in res["me_peak"]]
    rows += [_row("4", f"time of peak ME, {c}", res["me_peak_time"][c]) for c in res["me_peak_time"]]
    rows += [_row("4", f"peak ME, {x} − {y}", res["me_peak"][x] - res["me_peak"][y])
             for x, y in PEAK_COMPARISONS]
    return pd.DataFrame(rows).set_index(["section", "measure"])


def transient_counts(transients, paired, me_sess, amp_n):
    """N of transients and of what each step keeps (for the counts table)."""
    log = []
    for s in SIGNALS:
        d = transients[transients["sig"] == s]
        p = paired[paired["sig"] == s]
        log.append((f"{s.upper()} peaks >= {PARTNER_PROM:g} z (partner level)", len(d),
                    d["subject"].nunique()))
        log.append((f"{s.upper()} large peaks >= {LARGE_PROM:g} z", len(p), p["subject"].nunique()))
        log.append((f"  with a partner", int(p["matched"].sum()), np.nan))
        log.append((f"  solo", int(p["solo"].sum()), np.nan))
    for g in GROUPS:
        col = f"n {GROUP_LABEL[g]}"
        if col in me_sess:
            ok = me_sess[col] >= MIN_EVENTS
            log.append((f"section 4 sessions with >= {MIN_EVENTS} '{GROUP_LABEL[g]}'", int(ok.sum()),
                        me_sess.loc[ok, "subject"].nunique()))
    if amp_n is not None and len(amp_n):
        for c in amp_n:
            ok = amp_n[c] >= MIN_AMP_PAIRS
            log.append((f"size rho, {c}: animals with >= {MIN_AMP_PAIRS} matched pairs",
                        int(ok.sum()), int(ok.sum())))
    return log


def run(recs, roles, seed=SEED, rng=None):
    """Sections 1-5 on loaded records (all pair sessions; section 4 uses those with ME).

    Returns a dict of tidy tables and traces; no plotting. ``rng`` (default
    ``np.random.default_rng(seed)``) is consumed by section 1, then section 3.
    """
    rng = np.random.default_rng(seed) if rng is None else rng
    with warnings.catch_warnings():
        for msg in ("Mean of empty slice", "Sample size too small", "Exact p-value calculation",
                    "invalid value encountered"):
            warnings.filterwarnings("ignore", message=msg)
        transients, paired = compute_transients(recs, roles, rng)
        solo_sess = session_table(paired)
        solo_animal = animal_table(solo_sess)
        sc = size_curve(paired)
        ctx = solo_by_context(paired)
        eta = peak_traces(recs, roles, paired)
        sweep_animal, sweep = threshold_sweep(recs, roles)
        subjects, lag_hist, lag_null = lag_histograms(recs, paired, transients, rng)
        lag = lag_summary(subjects, lag_hist, lag_null)
        amp, amp_n = amplitude_coupling(paired)
        me_recs = [r for r in recs if r["me_status"] == "ok"]
        me_sess, me_traces = me_around_transients(me_recs, roles)
        me_animal = st.animal_means(me_sess, [GROUP_LABEL[g] for g in GROUPS], by_session=False)
        me_animal["DA: solo − with NE"] = me_animal["DA solo"] - me_animal["DA with NE"]
        me_animal["NE: solo − with DA"] = me_animal["NE solo"] - me_animal["NE with DA"]
        peak, peak_time = me_peaks(me_traces)
        res = dict(transients=transients, paired=paired, solo_sess=solo_sess,
                   solo_animal=solo_animal, per_animal=per_animal(solo_sess), size_curve=sc,
                   context_animal=ctx, context=ctx.groupby(level="sig").mean()[CONTEXTS],
                   eta=eta, sweep_animal=sweep_animal, sweep=sweep, lag_hist=lag_hist,
                   lag_null=lag_null, lag=lag, amp=amp, amp_n=amp_n, me_sess=me_sess,
                   me_traces=me_traces, me_animal=me_animal, me_peak=peak,
                   me_peak_time=peak_time, me_peak_cmp=peak_comparisons(peak),
                   n_animals=len(subjects), n_me_animals=len({r["subject_id"] for r in me_recs}),
                   n_sessions=len(recs), n_me_sessions=len(me_recs))
        res["numbers"] = numbers_table(res)
        res["transient_log"] = transient_counts(transients, paired, me_sess, amp_n)
    return res


# --------------------------------------------------------------------------------------
# plot (each panel takes an ax)
# --------------------------------------------------------------------------------------
def _style_ax(ax):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    return ax


def plot_mean_sem(ax, x, arr, color, label=None, ls="-", lw=sty.GROUP_LINEWIDTH, alpha=0.2):
    """Mean +- SEM across the rows of ``arr`` (animals), NaN-aware."""
    a = np.atleast_2d(np.asarray(arr, float))
    if a.size == 0:
        return
    m, sem, _ = st.mean_sem(a)
    ax.plot(x, m, color=color, lw=lw, ls=ls, label=label)
    if a.shape[0] > 1:
        ax.fill_between(x, m - sem, m + sem, color=color, alpha=alpha, lw=0)


def strip_by_measure(ax, df, cols, labels, colors, ylabel, title=None, connect=True, zero=True,
                     seed=0):
    """Per-animal points per measure, the mean as a bar, Wilcoxon stars against zero; lines
    join one animal's points when ``connect``."""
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
        ax.text(x[k], 1.02, st.stars(p), transform=ax.get_xaxis_transform(), ha="center", fontsize=8)
    if zero:
        ax.axhline(0, color=_NEUTRAL, lw=0.8, ls=":")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=30, ha="right")
    ax.set_ylabel(ylabel)
    if title:
        ax.set_title(title, loc="left", pad=16)
    _style_ax(ax)


def schematic_window(res, rec):
    """The notebook's schematic window: the ``SNIP_S`` window nearest the session middle
    that holds a shared DA peak, a solo DA peak and a solo NE peak (None if there is none)."""
    t_end = rec["t0"] + (rec["n"] - 1) / FS
    t_mid = 0.5 * (rec["t0"] + t_end)
    g = res["paired"][res["paired"]["session"] == rec["ses_idx"]]
    best = None
    for w0 in np.arange(rec["t0"] + 5, t_end - SNIP_S, 2.0):
        w = g[(g["t"] >= w0 + 2) & (g["t"] < w0 + SNIP_S - 2)]
        ok = (((w["sig"] == "da") & w["matched"]).any() and ((w["sig"] == "da") & w["solo"]).any()
              and ((w["sig"] == "ne") & w["solo"]).any())
        if ok and (best is None or abs(w0 - t_mid) < abs(best - t_mid)):
            best = w0
    return None if best is None else (best, best + SNIP_S)


def plot_schematic(ax, res, rec, roles, win, marks=("solo",)):
    """Panel a: both traces in ``win`` with partner-level and large peaks, prominence bars,
    the match window around each large DA peak and the solo / shared labels in ``marks``."""
    z = _z(rec, roles)
    t = rec["t0"] + np.arange(rec["n"]) / FS
    m = (t >= win[0]) & (t < win[1])
    offset = {"da": 0.0, "ne": -6.0}
    tr_s = res["transients"][res["transients"]["session"] == rec["ses_idx"]]
    pr_s = res["paired"][res["paired"]["session"] == rec["ses_idx"]]
    for s in SIGNALS:
        y = z[s] + offset[s]
        ax.plot(t[m], y[m], color=SIG_COLOR[s], lw=1.1, label=SIG_LABEL[s])
        d = tr_s[(tr_s["sig"] == s) & (tr_s["t"] >= win[0]) & (tr_s["t"] < win[1])]
        large, small = d[d["prominence"] >= LARGE_PROM], d[d["prominence"] < LARGE_PROM]
        ax.scatter(small["t"], y[small["i"].to_numpy()], s=28, facecolor="white",
                   edgecolor=SIG_COLOR[s], lw=1.2, zorder=4,
                   label=f"{s.upper()} partner-level ({PARTNER_PROM:g}–{LARGE_PROM:g} z)")
        ax.scatter(large["t"], y[large["i"].to_numpy()], s=36, color=SIG_COLOR[s], zorder=4,
                   label=f"{s.upper()} large (≥ {LARGE_PROM:g} z)")
        for _, r in large.iterrows():
            ax.plot([r["t"], r["t"]], [y[int(r["i"])] - r["prominence"], y[int(r["i"])]],
                    color=SIG_COLOR[s], lw=1.6, alpha=0.6)
        lab = pr_s[(pr_s["sig"] == s) & (pr_s["t"] >= win[0]) & (pr_s["t"] < win[1])]
        for _, r in lab.iterrows():
            mark = "solo" if r["solo"] else "shared"
            if mark in marks:
                ax.annotate(mark, (r["t"], y[int(round((r["t"] - rec["t0"]) * FS))]),
                            xytext=(0, 10), textcoords="offset points", ha="center", fontsize=8,
                            color=SIG_COLOR[s])
    da_large = pr_s[(pr_s["sig"] == "da") & (pr_s["t"] >= win[0]) & (pr_s["t"] < win[1])]
    for k, (_, r) in enumerate(da_large.iterrows()):
        ax.axvspan(r["t"] - MATCH_WIN_S, r["t"] + MATCH_WIN_S, color="0.85", alpha=0.6, lw=0,
                   zorder=0, label=f"±{MATCH_WIN_S:g} s match window" if k == 0 else None)
    if len(da_large):
        r = da_large.iloc[0]
        i = int(round((r["t"] - rec["t0"]) * FS))
        ax.annotate("prominence", (r["t"], z["da"][i] - r["prominence"] / 2), xytext=(8, 0),
                    textcoords="offset points", fontsize=8, va="center", color=SIG_COLOR["da"])
    ax.set_xlim(win)
    ax.set_yticks([])
    ax.set_xlabel("time from first go cue (s)")
    ax.set_ylabel("z (NE offset below DA)")
    ax.legend(fontsize=7, ncol=4, loc="lower right", bbox_to_anchor=(1.0, 1.02), frameon=False)
    _style_ax(ax)


def plot_rate(ax, res):
    """Panel b: large transients per minute per animal."""
    strip_by_measure(ax, res["solo_animal"], ["rate_per_min_da", "rate_per_min_ne"], ["DA", "NE"],
                     [SIG_COLOR["da"], SIG_COLOR["ne"]], "large transients / min",
                     title="b   rate", zero=False)


def plot_fractions(ax, res, view="solo"):
    """Panel c: solo (or shared) fraction and its chance level per animal."""
    w = "shared" if view == "shared" else "solo"
    strip_by_measure(ax, res["solo_animal"],
                     [f"{w}_frac_da", f"chance_{w}_da", f"{w}_frac_ne", f"chance_{w}_ne"],
                     [f"DA {w}", "DA chance", f"NE {w}", "NE chance"],
                     [SIG_COLOR["da"], NULL_COLOR, SIG_COLOR["ne"], NULL_COLOR],
                     "fraction of large transients",
                     title=(f"c   shared (partner ≥ {PARTNER_PROM:g} z)" if w == "shared"
                            else f"c   solo (no partner ≥ {PARTNER_PROM:g} z)"),
                     zero=False, connect=False)


def plot_coupling(ax, res):
    """Panel d: chance-corrected coupling per animal."""
    strip_by_measure(ax, res["solo_animal"], ["coupling_da", "coupling_ne"], ["DA → NE", "NE → DA"],
                     [SIG_COLOR["da"], SIG_COLOR["ne"]], "(obs − chance) / (1 − chance)",
                     title="d   chance-corrected coupling")


def plot_size_curve(ax, res, view="solo"):
    """Panel e: solo (or shared) fraction by prominence bin, mean +- SEM over animals."""
    w = "shared" if view == "shared" else "solo"
    curve = 1 - res["size_curve"] if w == "shared" else res["size_curve"]
    x = np.arange(len(PROM_BINS) - 1)
    for s in SIGNALS:
        c = curve.xs(s, level="sig")
        m, sem, _ = st.mean_sem(c.to_numpy(float))
        ax.errorbar(x[:len(m)], m, sem, color=SIG_COLOR[s], marker="o", ms=4, capsize=2,
                    label=s.upper())
    ax.set_xticks(x)
    ax.set_xticklabels(["2–2.5", "2.5–3", "3–4", "≥4"])
    ax.set_xlabel("transient prominence (z)")
    ax.set_ylabel(f"{w} fraction")
    ax.set_title(f"e   {w} fraction by size", loc="left", pad=16)
    ax.legend()
    _style_ax(ax)


def plot_context(ax, res, view="solo"):
    """Panel f: solo (or shared) fraction by task context, mean over animals."""
    w = "shared" if view == "shared" else "solo"
    frac = 1 - res["context"] if w == "shared" else res["context"]
    xx = np.arange(len(CONTEXTS))
    for k, s in enumerate(SIGNALS):
        ax.bar(xx + (k - 0.5) * 0.38, frac.loc[s], width=0.36, color=SIG_COLOR[s], label=s.upper())
    ax.set_xticks(xx)
    ax.set_xticklabels(CONTEXTS, rotation=25, ha="right")
    ax.set_ylabel(f"{w} fraction of large transients")
    ax.set_title(f"f   {w} fraction by task context (mean over animals)", loc="left")
    ax.legend(fontsize=7)
    _style_ax(ax)


def plot_peak_traces(ax, res, sig, view="solo", letter="g"):
    """Panels g-h: DA and NE traces around large peaks of ``sig``, with and without partner."""
    ax.axvspan(-MATCH_WIN_S, MATCH_WIN_S, color="0.9", lw=0, zorder=0,
               label=f"±{MATCH_WIN_S:g} s match window")
    for solo, ls in ((False, "-"), (True, "--")):
        for o in SIGNALS:
            if (sig, solo, o) in res["eta"]:
                which = (f"solo {sig.upper()} peaks" if solo else
                         f"shared {sig.upper()} peaks" if view == "shared"
                         else f"{sig.upper()} peaks with partner")
                plot_mean_sem(ax, ETA_LAGS, res["eta"][(sig, solo, o)], SIG_COLOR[o],
                              f"{o.upper()} trace, {which}", ls=ls)
    ax.axvline(0, color="k", lw=0.5)
    ax.set_xlabel(f"time from {sig.upper()} peak (s)")
    ax.set_ylabel("z")
    ax.set_title(f"{letter}   traces around large {sig.upper()} peaks", loc="left")
    ax.legend(fontsize=6.5, loc="upper right", frameon=False, handlelength=1.8, borderaxespad=0.2)
    _style_ax(ax)


def plot_lag(ax, res):
    """Section 3a: lag histogram (nearest NE peak - large DA peak) against the shifted NE train."""
    centers = LAG_BINS[:-1] + 0.05
    for arr, col, lab in ((res["lag_hist"], "k", "observed"), (res["lag_null"], "0.6", "shifted NE train")):
        plot_mean_sem(ax, centers, arr, col, lab)
    ax.axvline(0, color="k", lw=0.5, ls=":")
    ax.axvspan(-MATCH_WIN_S, MATCH_WIN_S, color=_OKABE_ITO["reddish_purple"], alpha=0.07, lw=0)
    ax.set_xlabel("nearest NE peak − DA peak (s)")
    ax.set_ylabel("fraction of large DA transients")
    ax.set_title("a   transient lag (+ = NE later)", loc="left")
    ax.legend(fontsize=7)
    _style_ax(ax)


def plot_amplitude(ax, res):
    """Section 3b: Spearman rho of matched-pair prominences per animal, by context."""
    amp = res["amp"]
    strip_by_measure(ax, amp, list(amp.columns), list(amp.columns),
                     [CONTEXT_COLOR[c] for c in amp.columns], "Spearman ρ, DA vs NE prominence",
                     title="b   matched-pair size, by context", connect=False)


def plot_me_traces(ax, res, sig, letter="a"):
    """Section 4a-b: ME around large ``sig`` transients, with and without partner."""
    for partner, ls in ((True, "-"), (False, "--")):
        plot_mean_sem(ax, ETA_LAGS, animal_traces(res["me_traces"][(sig, partner)]), SIG_COLOR[sig],
                      GROUP_LABEL[(sig, partner)], ls=ls)
    ax.axvline(0, color="k", lw=0.5)
    ax.set_xlabel(f"time from large {sig.upper()} peak (s)")
    ax.set_ylabel(f"ME ({ME_UNIT})")
    ax.set_title(f"{letter}   ME around large {sig.upper()} transients", loc="left")
    ax.legend(fontsize=7)
    _style_ax(ax)


_GROUP_COLORS = [SIG_COLOR["da"], SIG_COLOR["da"], SIG_COLOR["ne"], SIG_COLOR["ne"]]


def plot_me_strip(ax, res):
    """Section 4c: ME mean over ``PEAK_WIN`` per animal and group."""
    cols = [GROUP_LABEL[g] for g in GROUPS]
    strip_by_measure(ax, res["me_animal"], cols, cols, _GROUP_COLORS,
                     f"ME ({ME_UNIT}), −0.5 to +0.5 s", title="c   ME, mean −0.5 to +0.5 s",
                     connect=False)


def plot_me_peak(ax, res):
    """Section 4d: peak of the animal-average ME trace within ``PEAK_WIN``."""
    cols = [GROUP_LABEL[g] for g in GROUPS]
    strip_by_measure(ax, res["me_peak"], cols, cols, _GROUP_COLORS,
                     f"peak ME ({ME_UNIT}) within ±0.5 s", title="d   peak ME", connect=False)


def plot_me_peak_time(ax, res):
    """Section 4e: time of that peak."""
    cols = [GROUP_LABEL[g] for g in GROUPS]
    strip_by_measure(ax, res["me_peak_time"], cols, cols, _GROUP_COLORS, "time of peak ME (s)",
                     title="e   when ME peaks (+ = after the transient)", connect=False)


def fig_section1(res, rec=None, roles=None, win=None, view="solo"):
    """Section 1 figure (solo or shared view). ``rec``/``roles``/``win``: the schematic's
    session; without them panel a is left empty."""
    fig = plt.figure(figsize=(17.5, 13))
    gs = GridSpec(3, 4, figure=fig, hspace=0.6, wspace=0.4, top=0.9, height_ratios=[1.1, 1, 1])
    row3 = gs[2, :].subgridspec(1, 3, width_ratios=[1.3, 1.35, 1.35], wspace=0.3)
    ax = fig.add_subplot(gs[0, :])
    if rec is not None and win is not None:
        plot_schematic(ax, res, rec, roles, win,
                       marks=("shared", "solo") if view == "shared" else ("solo",))
        ax.set_title(f"a   example ({rec['ses_idx']}): detection, prominence, match window",
                     loc="left", pad=28)
    else:
        ax.axis("off")
        ax.set_title(f"a   example session {EXAMPLE_SESSION} not in the selection", loc="left")
    plot_rate(fig.add_subplot(gs[1, 0]), res)
    plot_fractions(fig.add_subplot(gs[1, 1]), res, view)
    plot_coupling(fig.add_subplot(gs[1, 2]), res)
    plot_size_curve(fig.add_subplot(gs[1, 3]), res, view)
    plot_context(fig.add_subplot(row3[0]), res, view)
    plot_peak_traces(fig.add_subplot(row3[1]), res, "da", view, "g")
    plot_peak_traces(fig.add_subplot(row3[2]), res, "ne", view, "h")
    fig.suptitle("1. Large transients in one signal with and without the other"
                 + (": shared fractions" if view == "shared" else "")
                 + f" ({res['n_sessions']} sessions, {res['n_animals']} animals)", x=0.01, ha="left")
    return fig


def fig_matched_pairs(res):
    """Section 3 figure: lag histogram and matched-pair size correlation."""
    fig = plt.figure(figsize=(12, 4.6))
    gs = GridSpec(1, 2, figure=fig, wspace=0.35, top=0.82)
    plot_lag(fig.add_subplot(gs[0]), res)
    plot_amplitude(fig.add_subplot(gs[1]), res)
    fig.suptitle(f"3. Matched DA–NE transient pairs ({res['n_animals']} animals)", x=0.01, ha="left")
    return fig


def fig_me(res):
    """Section 4 figure: ME traces around large DA and NE transients, and window means."""
    fig = plt.figure(figsize=(15, 4.6))
    gs = GridSpec(1, 3, figure=fig, wspace=0.35, top=0.8)
    plot_me_traces(fig.add_subplot(gs[0]), res, "da", "a")
    plot_me_traces(fig.add_subplot(gs[1]), res, "ne", "b")
    plot_me_strip(fig.add_subplot(gs[2]), res)
    fig.suptitle(f"4. Movement at large DA and NE transients ({res['n_me_sessions']} sessions, "
                 f"{res['n_me_animals']} animals)", x=0.01, ha="left")
    return fig


def fig_me_peak(res):
    """Section 4 peak figure: peak ME and its time."""
    fig = plt.figure(figsize=(10, 4.6))
    gs = GridSpec(1, 2, figure=fig, wspace=0.4, top=0.8)
    plot_me_peak(fig.add_subplot(gs[0]), res)
    plot_me_peak_time(fig.add_subplot(gs[1]), res)
    fig.suptitle(f"4. Peak movement at large DA and NE transients ({res['n_me_animals']} animals)",
                 x=0.01, ha="left")
    return fig


# --------------------------------------------------------------------------------------
# main
# --------------------------------------------------------------------------------------
def main(data_dir, me_root=ME_ROOT, out_dir="/scratch", subjects=None, window=Z_WINDOW,
         seed=SEED, cache_dir=None, fig_name="transients", verbose=True):
    """Compute sections 1-5 and save tables and figures to ``<out_dir>/<fig_name>/``.

    ``data_dir`` is the FIP asset root, or a list of roots. ``window`` defaults to the stored
    rows; pass ``window=NOTEBOOK_WINDOW`` to reproduce fip_11's grid. Returns the dict of
    :func:`run` plus ``log`` (N at each step).
    """
    matplotlib.use("Agg")  # here, not at import, so notebooks keep their own backend
    t_start = time.time()
    fig_dir = os.path.join(out_dir, fig_name)
    os.makedirs(fig_dir, exist_ok=True)
    log = []
    table = pd.concat([session_table_from_asset(r) for r in _roots(data_dir)], ignore_index=True)
    kept, _animals = select_pairs(table, subjects, log=log)
    if kept.empty:
        print_log(log)
        raise SystemExit("no sessions survive the pair rule")
    cache_path = None
    if cache_dir:
        tag = "stored" if isinstance(window, str) else "_".join(str(w) for w in window)
        cache_path = os.path.join(cache_dir, f"{fig_name}_{tag}.pkl")
    recs, roles = load(kept, data_dir, me_root, window, cache_path, log, verbose=False)
    res = run(recs, roles, seed)
    log += res["transient_log"]
    res["log"] = pd.DataFrame(log, columns=["step", "N", "animals"])
    if verbose:
        print_log(log)

    # tables
    res["numbers"].to_csv(os.path.join(fig_dir, "numbers.csv"))
    res["log"].to_csv(os.path.join(fig_dir, "counts.csv"), index=False)
    res["solo_sess"].to_csv(os.path.join(fig_dir, "sessions.csv"), index=False)
    res["solo_animal"].to_csv(os.path.join(fig_dir, "animals.csv"))
    res["per_animal"].to_csv(os.path.join(fig_dir, "per_animal_sessions.csv"), index=False)
    res["size_curve"].to_csv(os.path.join(fig_dir, "solo_by_size.csv"))
    res["context_animal"].to_csv(os.path.join(fig_dir, "solo_by_context_animal.csv"))
    res["context"].to_csv(os.path.join(fig_dir, "solo_by_context.csv"))
    res["sweep"].to_csv(os.path.join(fig_dir, "threshold_sweep.csv"))
    res["lag"].to_csv(os.path.join(fig_dir, "lag_by_animal.csv"))
    res["amp"].to_csv(os.path.join(fig_dir, "size_rho_by_animal.csv"))
    res["me_sess"].to_csv(os.path.join(fig_dir, "me_sessions.csv"), index=False)
    res["me_animal"].to_csv(os.path.join(fig_dir, "me_by_animal.csv"))
    res["me_peak"].to_csv(os.path.join(fig_dir, "me_peak_by_animal.csv"))
    res["me_peak_time"].to_csv(os.path.join(fig_dir, "me_peak_time_by_animal.csv"))
    res["me_peak_cmp"].to_csv(os.path.join(fig_dir, "me_peak_comparisons.csv"), index=False)
    res["paired"].to_parquet(os.path.join(fig_dir, "large_transients.parquet"))

    # figures
    ex = next((r for r in recs if r["ses_idx"] == EXAMPLE_SESSION), None)
    win = schematic_window(res, ex) if ex is not None else None
    res["schematic_window"] = win
    figs = [("transients_solo", fig_section1(res, ex, roles, win, "solo")),
            ("transients_shared", fig_section1(res, ex, roles, win, "shared")),
            ("matched_pairs", fig_matched_pairs(res)),
            ("me_at_transients", fig_me(res)),
            ("me_at_transients_peak", fig_me_peak(res))]
    for name, fig in figs:
        for ext in ("png", "pdf"):
            path = os.path.join(fig_dir, f"{name}.{ext}")
            fig.savefig(path, bbox_inches="tight", dpi=150)
        plt.close(fig)
        if verbose:
            print("saved", os.path.join(fig_dir, f"{name}.png"))
    if verbose:
        print("schematic window:", None if win is None else np.round(win, 1))
        print(res["numbers"].to_string(float_format=lambda v: f"{v:.4g}"))
        print(f"run time {time.time() - t_start:.0f} s")
    return res


# --------------------------------------------------------------------------------------
# script entry point
#
# Usage. Run from ``code/dane/`` (``code/`` upstream); as a module, because the file uses
# absolute imports of ``shared`` that break if it is run by path.
#
# From the command line:
#
#     python -m analysis.transients --data-dir /data/DANE_bilateral/
#     python -m analysis.transients --data-dir /data/DANE_bilateral/ --subjects 800886
#     python -m analysis.transients --data-dir /data/DANE_bilateral/ --subjects 800886 818586
#     python -m analysis.transients --data-dir /data/DANE_bilateral/ --notebook-window
#     python -m analysis.transients --data-dir ROOT_A ROOT_B --me-root PATH --out-dir OUT
#
# From Python or a notebook:
#
#     from analysis import transients as tr
#     tr.main("/data/DANE_bilateral/")                                  # all subjects
#     tr.main("/data/DANE_bilateral/", subjects=["800886"])             # a subset
#     tr.main("/data/DANE_bilateral/", window=tr.NOTEBOOK_WINDOW)       # fip_11's grid
#     res = tr.run(recs, roles)                                         # tables only
#
# ``subjects`` is a list of subject ids (default: all). The selection is the pair rule
# (same-side latNAcc DA + PL NE, one side per animal, >= 3 sessions); there is no regions
# argument, since the rule fixes the signals to latNAcc DA and PL NE. ``window`` is "stored"
# (default, z-score over the stored rows) or (pre_s, post_s) around the first / last go cue
# (padded, as fip_11). ``me_root`` is the ME table folder (default
# /data/fip_motion_energy_aligned). ``seed`` seeds the one generator of the shift nulls.
# Outputs go to ``<out_dir>/transients/`` (``out_dir`` defaults to /scratch):
# transients_solo, transients_shared, matched_pairs, me_at_transients, me_at_transients_peak
# (.png at 150 dpi and .pdf); numbers.csv, counts.csv, sessions.csv, animals.csv,
# per_animal_sessions.csv, solo_by_size.csv, solo_by_context[_animal].csv,
# threshold_sweep.csv, lag_by_animal.csv, size_rho_by_animal.csv, me_sessions.csv,
# me_by_animal.csv, me_peak_by_animal.csv, me_peak_time_by_animal.csv,
# me_peak_comparisons.csv, large_transients.parquet. ``--cache-dir`` caches the loaded
# sessions (keyed on sessions and settings).
#
# Importing this module (e.g. from a notebook) defines functions only; nothing below runs.
# --------------------------------------------------------------------------------------
if __name__ == "__main__":
    p = argparse.ArgumentParser(description=main.__doc__.split("\n")[0])
    p.add_argument("--data-dir", required=True, nargs="+", help="FIP asset root(s)")
    p.add_argument("--me-root", default=ME_ROOT)
    p.add_argument("--out-dir", default="/scratch")
    p.add_argument("--subjects", nargs="+", help="subject ids; default is all")
    p.add_argument("--notebook-window", action="store_true", help="fip_11's grid (for checks)")
    p.add_argument("--seed", type=int, default=SEED)
    p.add_argument("--cache-dir", default=None)
    a = p.parse_args()
    main(a.data_dir if len(a.data_dir) > 1 else a.data_dir[0], a.me_root, a.out_dir, a.subjects,
         NOTEBOOK_WINDOW if a.notebook_window else Z_WINDOW, a.seed, a.cache_dir)
