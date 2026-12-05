"""
How much of DA and NE does a task model explain, how much does movement (ME) add, and how
much do trial values (RPE) add, with and without ME?

Moved from ``fip_14_task_model_variants.ipynb`` (all of it) and ``fip_13_task_me_regression``
§1-3 (``movement-da-ne`` branch). fip_14 supersedes fip_13 §1: its *events + licks* model with
ME lags -1...2 s is fip_13's task model and task + ME fit, so the union is ported once:

=========================  ======================================================================
notebook                   here
=========================  ======================================================================
fip_13 §1 ``da_task``      ``events + licks``
fip_13 §1 ``da_me``        ``ME only short`` (ME lags -1...2 s, intercept)
fip_13 §1 ``da_task_me``   ``events + licks + ME short``
fip_13 §1 ``da_me_added``  ``ME added to events + licks short``; its null is fip_14's shifted-ME
                           null for that model and span (fip_13 drew its own 10 shifts from its
                           own generator, so only the null's draws differ)
fip_13 §2 (one session)    :func:`plot_example_design` (inputs, NE contributions, design matrix);
                           fip_13 §2 b/d are in :func:`plot_example` (fip_14 §5)
fip_13 §3 kernels          :func:`plot_kernels` (``events + licks``, task vs + ME short)
fip_14 §1-4, §6, §7        :func:`plot_variance`, :func:`plot_me_added`, :func:`plot_licks_added`,
                           :func:`plot_rpe`, :func:`plot_kernels_all`, ``numbers``
fip_14 §5                  :func:`plot_example`
=========================  ======================================================================

Not ported: fip_13 §4-6 (the DA-NE correlation of the residuals and by timescale): M-6
``residual_coupling``.

The models
----------
Each sample of a signal is predicted as an intercept, plus FIR kernels (-1 to +4 s, one weight
per 50-ms lag) for the task events, plus lagged ME::

    events          go cue, rewarded outcome, unrewarded outcome
    events + licks  the above and every lick                        (fip_13's task model)
    events + RPE    events, plus rewarded outcome x RPE and unrewarded outcome x RPE

The RPE events weight each outcome by ``RPE_earned``, centred within its outcome class
(:func:`shared.task_model.task_events`), so their kernels are the response per unit RPE on
top of the plain outcome kernel. ME lags run -1...+4 s (``ME_LAGS_S``) and -1...+2 s
(``ME_LAGS_SHORT_S``, fip_13's), a subset of the same columns.

All event blocks, the intercept and the ME lags go into one design matrix per session
(:func:`shared.task_model.event_design` + :func:`shared.task_model.lagged_columns`); the
normal equations are built once and each model is solved on its columns, with
``task_residuals``' ridge (``RIDGE``). R² is in sample. Two nulls, from one generator
(``SEED``) drawn session by session in the notebook's order (10 ME shifts, then 10 value
shuffles, per session):

* **ME shifted**: ME circularly shifted by >= 60 s, refit; the median null increment.
* **RPE shuffled**: the RPE values permuted within each outcome class, refit.

Signals and selection
---------------------
Signals are the asset's ``data`` column (dF/F) z-scored over the grid
(:mod:`shared.fip_sessions`). ME is the bottom camera on ``ME_NORM`` (SDs above the session's
1st percentile). Only sessions whose bottom camera passes the ME screen are used.

``"sites"`` (default, the plan's spec): the site rule. A site is one (animal, FIP channel)
with >= ``MIN_SESSIONS`` sessions, **counting only sessions with usable ME**. Each site's
signal is fit on its own: a session's task design and ME columns are shared by all its sites
(the normal equations ``X'X`` are built once per session, ``X'y`` per site). With one signal
per site, the session ``pair`` the task model reads is :func:`shared.task_model.as_pair` with
the same channel in both roles; only its length, clock and trials are used for the design.
Summaries: session -> site mean -> animal mean within region (an animal's L and R sites
averaged), and over sites.

``"pairs"``: the notebooks' selection (:func:`shared.pairs.pair_filter`: same-side latNAcc DA
+ PL NE, one side per animal, >= 3 sessions), sessions with ME. DA is the latNAcc site and NE
the PL site of each animal, so the same tables apply (site = animal there).

Sessions with no finite ``RPE_earned`` (no behavioural model fit) get NaN for every RPE
measure and no ``events + RPE`` kernels.
"""

import argparse
import os
import warnings

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.gridspec import GridSpec
from scipy.sparse import hstack

from shared import config as cfg
from shared import fip_sessions as fsn
from shared import stats as st
from shared import style as sty
from shared import task_model as tm
from shared.motion_energy import me_sessions
from shared.pairs import PAIR_MIN_SESSIONS, pair_filter
from shared.selection import build_site_inventory, session_table_from_asset

__all__ = [
    "FS", "CAMERA", "ME_NORM", "KERNEL_S", "ME_LAGS_S", "ME_LAGS_SHORT_S", "RIDGE",
    "N_SHIFT_R2", "MIN_SHIFT_S", "N_PERM_Q", "EVENTS_BASE", "VALUE_EVENTS", "MODELS",
    "ALL_EVENTS", "SEED", "Z_WINDOW", "NOTEBOOK_WINDOW", "ME_ROOT", "TRIAL_COLS", "SELECTIONS",
    "select_pairs", "select_sites", "load", "session_inputs", "draw_nulls", "normal_eqs",
    "solve", "all_r2", "fit_session", "session_tables", "kernel_tables", "numbers_table",
    "example_session", "run", "plot_variance", "plot_me_added", "plot_licks_added", "plot_rpe",
    "plot_example", "plot_example_design", "plot_kernels", "plot_kernels_all", "main",
]

# --------------------------------------------------------------------------------------
# Per-figure choices (fip_14's setup cell; fip_13's where they differ)
# --------------------------------------------------------------------------------------
#: grid rate, Hz
FS = 20.0
#: ME camera
CAMERA = "BottomCamera"
#: ME scale (``shared.motion_energy.normalise_me``)
ME_NORM = "floor_sd"
#: task-event kernels, s relative to each event (end exclusive)
KERNEL_S = (-1.0, 4.0)
#: ME regressors: the signal may follow ME by up to 4 s, or lead it by 1 s (fip_14)
ME_LAGS_S = (-1.0, 4.0)
#: fip_13's ME span, a subset of the columns above
ME_LAGS_SHORT_S = (-1.0, 2.0)
#: ridge on the normal equations, as ``task_model.task_residuals``
RIDGE = 1e-3
#: circular shifts of ME for the ME-increment null
N_SHIFT_R2 = 10
#: smallest circular shift, s
MIN_SHIFT_S = 60.0
#: shuffles of the trial values for the RPE-increment null
N_PERM_Q = 10
EVENTS_BASE = ["go cue", "rewarded outcome", "unrewarded outcome"]
#: Q_sum at the go cue is left out (fip_14): within an outcome class RPE = const - Q_chosen, so
#: a Q_sum-weighted go cue ~0.3 s before the RPE-weighted outcome is nearly collinear with it
VALUE_EVENTS = ["rewarded outcome × RPE", "unrewarded outcome × RPE"]
MODELS = {
    "events": EVENTS_BASE,
    "events + licks": EVENTS_BASE + ["lick"],
    "events + RPE": EVENTS_BASE + VALUE_EVENTS,
}
#: the superset design: every event any model uses, in ``task_model.TASK_EVENTS`` order
ALL_EVENTS = [e for e in tm.TASK_EVENTS if any(e in evs for evs in MODELS.values())]
#: seed of the one generator both nulls draw from
SEED = 0
#: z-score window and grid (``shared.fip_sessions``): the stored rows
Z_WINDOW = "stored"
#: the notebooks' grid, first go cue - 5 s to last go cue + 10 s (padded); for checks
NOTEBOOK_WINDOW = (5.0, 10.0)
#: ME table on Code Ocean
ME_ROOT = "/data/fip_motion_energy_aligned"
#: trial columns: the reader's, plus the model values the RPE events need
TRIAL_COLS = list(fsn.TRIAL_COLS) + ["Q_sum", "RPE_earned"]
SELECTIONS = ("sites", "pairs")
#: example window (fip_14 §5), and the design-matrix rows shown (fip_13 §2 e), s
WIN_S, X_WIN_S = 30.0, 6.0

N_K = int(round(KERNEL_S[1] * FS)) - int(round(KERNEL_S[0] * FS))
KERNEL_T = np.arange(int(round(KERNEL_S[0] * FS)), int(round(KERNEL_S[1] * FS))) / FS
ME_T = np.arange(int(round(ME_LAGS_S[0] * FS)), int(round(ME_LAGS_S[1] * FS)) + 1) / FS
I_INTERCEPT = len(ALL_EVENTS) * N_K
ME_COLS = I_INTERCEPT + 1 + np.arange(len(ME_T))
_SHORT = (ME_T >= ME_LAGS_SHORT_S[0] - 1e-9) & (ME_T <= ME_LAGS_SHORT_S[1] + 1e-9)
ME_SHORT_COLS = ME_COLS[_SHORT]
ME_T_SHORT = ME_T[_SHORT]
#: fits per model: task alone, + ME (-1...4 s), + ME short (-1...2 s)
FITS = ("task", "me", "me_short")

REGIONS = list(cfg.REGION_ORDER)
_OKABE_ITO = {"orange": "#E69F00", "sky_blue": "#56B4E9", "bluish_green": "#009E73",
              "blue": "#0072B2", "vermillion": "#D55E00", "reddish_purple": "#CC79A7"}
_NEUTRAL = "#666666"
NULL_COLOR = "#9b9b9b"
REGION_COLOR = dict(sty.region_color)
REGION_LABEL = {"latNAcc": "DA, lateral NAc (dLight)", "medNAcc": "DA, medial NAc (dLight)",
                "PL": "NE, PL LC axons (GCaMP)"}
MODEL_COLOR = {"events": "0.25", "events + licks": _OKABE_ITO["bluish_green"],
               "events + RPE": _OKABE_ITO["sky_blue"]}
ME_COLOR = _OKABE_ITO["reddish_purple"]
EVENT_COLOR = {"go cue": _OKABE_ITO["sky_blue"], "rewarded outcome": _OKABE_ITO["orange"],
               "unrewarded outcome": "0.55", "lick": _OKABE_ITO["bluish_green"], "ME": ME_COLOR}
ME_UNIT = {"zscore": "z", "sd": "SD", "floor_sd": "SD above p1"}
CUE = "goCue_start_time_in_session"


def _measure_names():
    """Session measure columns, in fip_14's order (names without its ``da|`` prefix)."""
    out = []
    for m in MODELS:
        out += [m, f"{m} + ME", f"{m} + ME short"]
        for span in ("", " short"):
            out += [f"ME added to {m}{span}", f"ME added to {m}{span} null",
                    f"ME added to {m}{span} vs null"]
    out += ["ME only", "ME only short", "licks added", "licks added with ME"]
    for lab in ("", " with ME"):
        out += [f"RPE added{lab}", f"RPE added{lab} null", f"RPE added{lab} vs null"]
    return out


MEASURES = _measure_names()
#: measures that need RPE values (NaN for sessions without a model fit)
RPE_MEASURES = [c for c in MEASURES if "RPE" in c]


# --------------------------------------------------------------------------------------
# selection and loading
# --------------------------------------------------------------------------------------
def _roots(data_dir):
    return [data_dir] if isinstance(data_dir, (str, os.PathLike)) else list(data_dir)


def print_log(log):
    print(pd.DataFrame(log, columns=["step", "N", "animals"]).to_string(index=False))


def _n(log, tab, step):
    log.append((step, tab["ses_idx"].nunique(), tab["subject_id"].nunique()))


def select_pairs(table, me_ok, subjects=None, min_sessions=PAIR_MIN_SESSIONS, log=None):
    """The notebooks' selection: pair rule, then sessions with usable ME.

    Returns ``(sites, load_rows, chans)``: the kept sites (``site, subject_id, channel,
    region, n_sessions``; one latNAcc and one PL site per animal), the session x channel rows
    to read, and ``{ses_idx: [channels to fit]}``.
    """
    log = [] if log is None else log
    _n(log, table, "session table: sessions")
    if subjects is not None:
        table = table[table["subject_id"].astype(str).isin([str(s) for s in subjects])]
        _n(log, table, "subjects requested: sessions")
    kept, animals = pair_filter(table, min_sessions)
    log.append(("same-side DA+NE pairs (session x side)", int(animals[["L", "R"]].sum().sum()),
                len(animals)))
    for subj, r in animals[~animals["kept"]].iterrows():
        log.append((f"  dropped animal {subj}: {r['n_used']} sessions on side {r['side_used']}",
                    int(r["n_used"]), 1))
    log.append((f"one side per animal, >= {min_sessions} sessions", len(kept),
                kept["subject_id"].nunique()))
    me_ok = set(me_ok)
    for s in sorted(set(kept["ses_idx"]) - me_ok):
        log.append((f"  no usable ME: {s}", 1, np.nan))
    kept = kept[kept["ses_idx"].isin(me_ok)]
    log.append(("with usable ME", len(kept), kept["subject_id"].nunique()))
    rows = pd.concat([kept[["ses_idx", "subject_id"]].assign(channel=kept[c]) for c in ("da", "ne")],
                     ignore_index=True)
    sites = (rows.assign(region=rows["channel"].map(cfg.region_of),
                         site=[cfg.site_id(s, c) for s, c in zip(rows["subject_id"], rows["channel"])])
             .groupby(["site", "subject_id", "channel", "region"])["ses_idx"].nunique()
             .reset_index(name="n_sessions"))
    chans = rows.groupby("ses_idx")["channel"].agg(list).to_dict()
    return sites, rows[["ses_idx", "subject_id", "channel"]], chans


def select_sites(table, me_ok, subjects=None, min_sessions=None, log=None):
    """Site rule on the session table, counting only sessions with usable ME.

    Returns ``(sites, load_rows, chans)`` as :func:`select_pairs`. ``load_rows`` holds every
    recorded channel of a used session (so the stored-rows grid does not depend on which sites
    are kept); ``chans`` the kept-site channels of each session, the ones fit.
    """
    log = [] if log is None else log
    min_sessions = cfg.MIN_SESSIONS if min_sessions is None else min_sessions
    _n(log, table, "session table: sessions")
    if subjects is not None:
        table = table[table["subject_id"].astype(str).isin([str(s) for s in subjects])]
        _n(log, table, "subjects requested: sessions")
    log.append(("  session x channel rows", len(table), table["subject_id"].nunique()))
    table = table[table["ses_idx"].isin(set(me_ok))]
    _n(log, table, "with usable ME (only these sessions count for a site)")
    counts = table.groupby(["subject_id", "channel"])["ses_idx"].nunique()
    log.append(("candidate sites (animal x channel)", len(counts),
                counts.index.get_level_values(0).nunique()))
    sites = build_site_inventory(table, None, min_sessions, group_col=None, verbose=False)
    kept = set(zip(sites["subject_id"], sites["channel"]))
    for (subj, ch), k in counts.items():
        if (subj, ch) not in kept:
            log.append((f"  dropped site {cfg.site_id(subj, ch)}: sessions < {min_sessions}",
                        int(k), np.nan))
    log.append((f"sites with >= {min_sessions} sessions", len(sites), sites["subject_id"].nunique()))
    for region in REGIONS:
        g = sites[sites["region"] == region]
        log.append((f"  {region} sites", len(g), g["subject_id"].nunique()))
    use = table.merge(sites[["subject_id", "channel"]], on=["subject_id", "channel"])
    chans = use.groupby("ses_idx")["channel"].agg(list).to_dict()
    load_rows = table[table["ses_idx"].isin(chans)]
    log.append(("sessions to read", load_rows["ses_idx"].nunique(), load_rows["subject_id"].nunique()))
    log.append(("  session x site fits", len(use), use["subject_id"].nunique()))
    return sites, load_rows[["ses_idx", "subject_id", "channel"]], chans


def load(load_rows, data_dir, me_root=ME_ROOT, window=Z_WINDOW, cache_path=None, log=None,
         verbose=True):
    """Read the selected sessions (with ``TRIAL_COLS``); drop (and log) any whose ME the
    reader cannot use. Records are sorted by subject, then session (the notebooks' order)."""
    log = [] if log is None else log
    recs = fsn.load_sessions(load_rows, _roots(data_dir), fs=FS, window=window, me_root=me_root,
                             camera=CAMERA, me_norm=ME_NORM, onset_fs=None, trial_cols=TRIAL_COLS,
                             cache_path=cache_path, verbose=False)
    log.append(("sessions read", len(recs), len({r["subject_id"] for r in recs})))
    for r in recs:
        if r["me_status"] != "ok":
            log.append((f"  dropped, no ME: {r['ses_idx']} ({r['me_status']})", 1, np.nan))
    recs = [r for r in recs if r["me_status"] == "ok"]
    recs.sort(key=lambda r: (str(r["subject_id"]), r["ses_idx"]))
    log.append(("used", len(recs), len({r["subject_id"] for r in recs})))
    if verbose:
        print_log(log)
    return recs


# --------------------------------------------------------------------------------------
# compute
# --------------------------------------------------------------------------------------
def session_inputs(rec, channels):
    """The task model's session ``pair`` and the signals to fit.

    The pair is :func:`shared.task_model.as_pair` with the first channel in both roles (only
    its length, clock, trials and licks are read for the design). Trials missing ``Q_sum`` or
    ``RPE_earned`` get an all-NaN column, so the value events are zero and the shuffle still
    draws in the flat order.

    Returns ``(pair, ys, has_rpe)``: ``ys = {channel: z-scored trace}`` and whether any
    trial has a finite ``RPE_earned``.
    """
    pair = tm.as_pair(rec, {"da": channels[0], "ne": channels[0]})
    tr = pair["trials"]
    missing = [c for c in ("Q_sum", "RPE_earned") if c not in tr]
    if missing:
        pair["trials"] = tr.assign(**{c: np.nan for c in missing})
    has_rpe = bool(np.isfinite(pd.to_numeric(pair["trials"]["RPE_earned"], errors="coerce")).any())
    ys = {ch: np.asarray(rec["z"][ch]).astype(float) for ch in channels}
    return pair, ys, has_rpe


def draw_nulls(pair, rng):
    """One session's null draws, in fip_14's order: the ME shifts, then the shuffled
    trial-value events (``N_PERM_Q`` draws of :func:`shared.task_model.task_events`)."""
    n = len(pair["da"])
    shifts = rng.integers(int(MIN_SHIFT_S * FS), n - int(MIN_SHIFT_S * FS), N_SHIFT_R2)
    shuffled = [tm.task_events(pair, ALL_EVENTS, rng=rng) for _ in range(N_PERM_Q)]
    return shifts, shuffled


def task_cols(events):
    """Superset columns of these event blocks, then the intercept."""
    return np.r_[np.concatenate([np.arange(ALL_EVENTS.index(e) * N_K, (ALL_EVENTS.index(e) + 1) * N_K)
                                 for e in events]), I_INTERCEPT]


def normal_eqs(S, M, ys):
    """``X'X`` and ``X'y`` for ``X = [S | M]`` (sparse task design, dense ME lags)."""
    StM = np.asarray(S.T @ M)
    G = np.block([[(S.T @ S).toarray(), StM], [StM.T, M.T @ M]])
    b = {s: np.r_[S.T @ y, M.T @ y] for s, y in ys.items()}
    return G, b


def solve(G, b, y, cols, ridge=RIDGE):
    """Ridge solution on a column subset; R² from the exact residual sum of squares."""
    Gs = G[np.ix_(cols, cols)]
    beta = np.linalg.solve(Gs + ridge * np.eye(len(cols)), b[cols])
    rss = y @ y - 2 * beta @ b[cols] + beta @ Gs @ beta
    tss = y @ y - len(y) * y.mean() ** 2
    return beta, 1.0 - rss / tss


def _model_cols(m, fit):
    tc = task_cols(MODELS[m])
    return {"task": tc, "me": np.r_[tc, ME_COLS], "me_short": np.r_[tc, ME_SHORT_COLS]}[fit]


def all_r2(G, b, ys, with_short=True):
    """R² of every model with and without ME, and ME alone, for every signal."""
    out = {}
    for s, y in ys.items():
        for m in MODELS:
            out[(s, m, "task")] = solve(G, b[s], y, _model_cols(m, "task"))[1]
            out[(s, m, "me")] = solve(G, b[s], y, _model_cols(m, "me"))[1]
            if with_short:
                out[(s, m, "me_short")] = solve(G, b[s], y, _model_cols(m, "me_short"))[1]
        out[(s, "ME only", "me")] = solve(G, b[s], y, np.r_[I_INTERCEPT, ME_COLS])[1]
        out[(s, "ME only", "me_short")] = solve(G, b[s], y, np.r_[I_INTERCEPT, ME_SHORT_COLS])[1]
    return out


def fit_session(pair, ys, shifts, shuffled):
    """fip_14's per-session loop on drawn nulls.

    Returns ``(rows, betas)``: ``rows[signal]`` is ``{measure: value}`` (:data:`MEASURES`);
    ``betas[signal][(model, fit)]`` the coefficients (event blocks of the model, intercept,
    then ME lags for the ``me`` / ``me_short`` fits).
    """
    me = pair["me"]
    S = tm.event_design(pair, KERNEL_S, tm.task_events(pair, ALL_EVENTS))
    M = tm.lagged_columns(me, FS, ME_LAGS_S)
    G, b = normal_eqs(S, M, ys)
    obs = all_r2(G, b, ys)
    me_null = [all_r2(*normal_eqs(S, tm.lagged_columns(np.roll(me, sh), FS, ME_LAGS_S), ys), ys)
               for sh in shifts]
    q_null = [all_r2(*normal_eqs(tm.event_design(pair, KERNEL_S, ev), M, ys), ys, with_short=False)
              for ev in shuffled]
    rows, betas = {}, {}
    for s in ys:
        r = {}
        for m in MODELS:
            r[m] = obs[(s, m, "task")]
            r[f"{m} + ME"] = obs[(s, m, "me")]
            r[f"{m} + ME short"] = obs[(s, m, "me_short")]
            for span, key in (("", "me"), (" short", "me_short")):
                add = obs[(s, m, key)] - obs[(s, m, "task")]
                null = np.median([d[(s, m, key)] - d[(s, m, "task")] for d in me_null])
                r[f"ME added to {m}{span}"] = add
                r[f"ME added to {m}{span} null"] = null
                r[f"ME added to {m}{span} vs null"] = add - null
        r["ME only"] = obs[(s, "ME only", "me")]
        r["ME only short"] = obs[(s, "ME only", "me_short")]
        r["licks added"] = obs[(s, "events + licks", "task")] - obs[(s, "events", "task")]
        r["licks added with ME"] = obs[(s, "events + licks", "me")] - obs[(s, "events", "me")]
        for key, lab in (("task", ""), ("me", " with ME")):
            add = obs[(s, "events + RPE", key)] - obs[(s, "events", key)]
            null = np.median([d[(s, "events + RPE", key)] - d[(s, "events", key)] for d in q_null])
            r[f"RPE added{lab}"] = add
            r[f"RPE added{lab} null"] = null
            r[f"RPE added{lab} vs null"] = add - null
        rows[s] = r
        betas[s] = {(m, f): solve(G, b[s], ys[s], _model_cols(m, f))[0]
                    for m in MODELS for f in FITS}
    return rows, betas


def _fit_job(pair, ys, shifts, shuffled):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return fit_session(pair, ys, shifts, shuffled)


def split_beta(beta, events):
    """``{event: kernel, 'intercept': b0, 'ME': filter}`` from one model's coefficients."""
    k = {e: beta[j * N_K:(j + 1) * N_K] for j, e in enumerate(events)}
    k["intercept"] = beta[len(events) * N_K]
    if len(beta) > len(events) * N_K + 1:
        k["ME"] = beta[len(events) * N_K + 1:]
    return k


def session_tables(meta, fits):
    """One row per session x site: ids, ``has_rpe`` and :data:`MEASURES`; RPE measures NaN
    without RPE values."""
    rows = []
    for mt, (r, _) in zip(meta, fits):
        for ch, vals in r.items():
            row = dict(subject=mt["subject"], session=mt["session"], site=cfg.site_id(mt["subject"], ch),
                       channel=ch, region=cfg.region_of(ch), has_rpe=mt["has_rpe"], **vals)
            if not mt["has_rpe"]:
                row.update({c: np.nan for c in RPE_MEASURES})
            rows.append(row)
    return pd.DataFrame(rows, columns=["subject", "session", "site", "channel", "region", "has_rpe",
                                       *MEASURES])


def site_animal_tables(sess):
    """Session rows -> ``(site, animal)``: site = mean over its sessions; animal = mean of the
    animal's sites within a region."""
    site = sess.groupby(["region", "subject", "site", "channel"])[MEASURES].mean()
    animal = site.groupby(level=["region", "subject"]).mean()
    return site, animal


def kernel_tables(meta, fits):
    """Kernels averaged within site, then within animal (region): long tables
    ``region, subject, [site,] model, fit, regressor, lag, weight``, and the per-session
    arrays ``{(region, model, fit, regressor): (sites, subjects, array)}``."""
    per = {}
    for mt, (_, betas) in zip(meta, fits):
        for ch, bb in betas.items():
            region, site = cfg.region_of(ch), cfg.site_id(mt["subject"], ch)
            for (m, f), beta in bb.items():
                if m == "events + RPE" and not mt["has_rpe"]:
                    continue
                for name, k in split_beta(beta, MODELS[m]).items():
                    if name == "intercept":
                        continue
                    per.setdefault((region, m, f, name), []).append((site, mt["subject"], k))
    site_rows, animal_rows, arrays = [], [], {}
    for (region, m, f, name), items in per.items():
        sites_, subj_, ks = zip(*items)
        lags = (ME_T if f == "me" else ME_T_SHORT) if name == "ME" else KERNEL_T
        s_lab, s_mean = st.group_means(ks, sites_)
        s_subj = [s.split("|")[0] for s in s_lab]
        a_lab, a_mean = st.group_means(list(s_mean), s_subj)
        arrays[(region, m, f, name)] = dict(sites=s_lab, site_mean=s_mean, subjects=a_lab,
                                            animal_mean=a_mean, lags=lags)
        for lab, arr, rows, key in ((s_lab, s_mean, site_rows, "site"),
                                    (a_lab, a_mean, animal_rows, "subject")):
            for L, k in zip(lab, arr):
                d = {"region": region, key: L}
                if key == "site":
                    d["subject"] = L.split("|")[0]
                rows.append(pd.DataFrame(dict(**d, model=m, fit=f, regressor=name, lag=lags,
                                              weight=k)))
    cat = lambda r: pd.concat(r, ignore_index=True) if r else pd.DataFrame()
    return cat(site_rows), cat(animal_rows), arrays


def numbers_table(site, animal):
    """One row per region x measure: mean, SEM, Wilcoxon p against 0 and number positive,
    over animals and over sites."""
    rows = []
    for region in REGIONS:
        if region not in animal.index.get_level_values("region"):
            continue
        for measure in MEASURES:
            r = dict(region=region, measure=measure)
            for unit, tab in (("animals", animal), ("sites", site)):
                v = tab.xs(region, level="region")[measure]
                m, p, n = st.wilcoxon_animals(v)
                r.update({f"mean ({unit})": m,
                          f"sem ({unit})": v.std(ddof=1) / np.sqrt(v.notna().sum()) if n > 1 else np.nan,
                          f"p ({unit})": p, f"positive ({unit})": f"{int((v > 0).sum())}/{n}",
                          f"n ({unit})": n})
            rows.append(r)
    return pd.DataFrame(rows).set_index(["region", "measure"])


def example_session(recs, chans, sess, fits, meta):
    """fip_14 §5's session: PL (NE) ΔR² from ME beyond *events + licks* closest to the median
    over sessions (the first region present if there is no PL site). Returns a dict with the
    30-s window's times, observed signals, ME, events, the predictions of every model and
    fit, the NE (or first-signal) contributions of *events + licks + ME short* (fip_13 §2 c)
    and the design-matrix rows of fip_13 §2 e."""
    region = "PL" if (sess["region"] == "PL").any() else sess["region"].iloc[0]
    g = sess[sess["region"] == region]
    d = g["ME added to events + licks"].to_numpy()
    row = g.iloc[int(np.argmin(np.abs(d - np.median(d))))]
    i = next(k for k, mt in enumerate(meta) if mt["session"] == row["session"])
    rec, (_, betas) = recs[i], fits[i]
    pair, ys, _ = session_inputs(rec, chans[rec["ses_idx"]])
    t = rec["t0"] + np.arange(rec["n"]) / rec["fs"]
    tr = pair["trials"]
    cues = tr[CUE].to_numpy()
    start = cues[cues >= np.nanmedian(cues)][0] - 2.0
    win = (t >= start) & (t < start + WIN_S)
    i0, i1 = np.flatnonzero(win)[[0, -1]]
    S = tm.event_design(pair, KERNEL_S, tm.task_events(pair, ALL_EVENTS))[i0:i1 + 1]
    M = tm.lagged_columns(pair["me"], FS, ME_LAGS_S)[i0:i1 + 1]
    X = hstack([S, M], format="csr")
    tw = t[i0:i1 + 1]
    pred = []
    for ch in ys:
        for m in MODELS:
            for f in FITS:
                pred.append(pd.DataFrame(dict(time=tw, channel=ch, region=cfg.region_of(ch), model=m,
                                              fit=f, value=X[:, _model_cols(m, f)] @ betas[ch][(m, f)])))
    focus = row["channel"]
    k = split_beta(betas[focus][("events + licks", "me_short")], MODELS["events + licks"])
    Xd = X.toarray()
    contrib = {e: Xd[:, ALL_EVENTS.index(e) * N_K:(ALL_EVENTS.index(e) + 1) * N_K] @ k[e]
               for e in MODELS["events + licks"]}
    contrib["ME"] = Xd[:, ME_SHORT_COLS] @ k["ME"]
    responded = (tr["animal_response"] < 2).to_numpy()
    rew = tr["earned_reward"].fillna(0).astype(bool).to_numpy() & responded
    outc = tr["reward_outcome_time_in_session"].to_numpy()
    rpe = pd.to_numeric(tr["RPE_earned"], errors="coerce").to_numpy()
    n_x = int(X_WIN_S * FS)
    return dict(session=rec["ses_idx"], subject=rec["subject_id"], focus=focus, t=tw,
                observed={ch: y[i0:i1 + 1] for ch, y in ys.items()}, me=pair["me"][i0:i1 + 1],
                events={"go cue": (cues, None), "rewarded outcome": (outc[rew], rpe[rew]),
                        "unrewarded outcome": (outc[responded & ~rew], rpe[responded & ~rew]),
                        "lick": (np.asarray(pair["licks"]), None)},
                predictions=pd.concat(pred, ignore_index=True), contributions=contrib,
                intercept=k["intercept"],
                design_task=Xd[:n_x, task_cols(MODELS["events + licks"])[:-1]],
                design_me=Xd[:n_x, ME_SHORT_COLS],
                r2=sess[sess["session"] == row["session"]].set_index("channel"))


def run(recs, chans, sites, seed=SEED, n_jobs=1, verbose=True):
    """Fit every session x site on loaded records.

    The null draws come from one generator in record order (serial), then the fits run in
    ``n_jobs`` processes; the result does not depend on ``n_jobs``.

    Returns a dict of tidy tables (``sessions``, ``site``, ``animal``, ``numbers``,
    ``kernels_site``, ``kernels_animal``, ``rpe_sessions``) and what the plots use
    (``kernels``, ``example``, ``fits``, ``meta``).
    """
    rng = np.random.default_rng(seed)
    jobs, meta = [], []
    for rec in recs:
        pair, ys, has_rpe = session_inputs(rec, chans[rec["ses_idx"]])
        shifts, shuffled = draw_nulls(pair, rng)
        jobs.append((pair, ys, shifts, shuffled))
        meta.append(dict(subject=str(rec["subject_id"]), session=rec["ses_idx"], has_rpe=has_rpe))
    if n_jobs == 1:
        fits = []
        for i, j in enumerate(jobs):
            fits.append(_fit_job(*j))
            if verbose and (i + 1) % 10 == 0:
                print(f"  fit {i + 1} / {len(jobs)}", flush=True)
    else:
        from joblib import Parallel, delayed
        fits = Parallel(n_jobs=n_jobs, verbose=5 if verbose else 0)(delayed(_fit_job)(*j) for j in jobs)
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="Mean of empty slice")
        warnings.filterwarnings("ignore", message="Sample size too small")
        warnings.filterwarnings("ignore", message="Exact p-value calculation")
        warnings.filterwarnings("ignore", message="Degrees of freedom")
        sess = session_tables(meta, fits)
        site, animal = site_animal_tables(sess)
        numbers = numbers_table(site, animal)
        k_site, k_animal, k_arrays = kernel_tables(meta, fits)
    example = example_session(recs, chans, sess, fits, meta)
    n = {unit: tab.groupby(level="region").size().to_dict() for unit, tab in
         (("sites", site), ("animals", animal))}
    return dict(sessions=sess, site=site, animal=animal, numbers=numbers, kernels_site=k_site,
                kernels_animal=k_animal, kernels=k_arrays, example=example, fits=fits, meta=meta,
                sites=sites, n=n, n_sessions=len(recs),
                n_no_rpe=sum(not m["has_rpe"] for m in meta))


# --------------------------------------------------------------------------------------
# plot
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


def strip_by_measure(ax, df, cols, labels, colors, ylabel, title=None, zero=True, seed=0,
                     connect=None):
    """Per-animal points per measure joined by grey lines, the mean as a bar, Wilcoxon stars
    against zero. ``connect`` lists the groups of column positions whose points are joined
    (default: all columns)."""
    rng = np.random.default_rng(seed)
    x = np.arange(len(cols))
    for grp in ([list(range(len(cols)))] if connect is None else connect):
        for _, row in df[[cols[i] for i in grp]].iterrows():
            ax.plot(x[grp], row.values, color="0.85", lw=0.8, zorder=1)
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
    ax.set_xticklabels(labels, rotation=30, ha="right", fontsize=8)
    ax.set_ylabel(ylabel)
    if title:
        ax.set_title(title, loc="left", pad=18)
    _style_ax(ax)


def _regions(res):
    return [r for r in REGIONS if r in res["animal"].index.get_level_values("region")]


def _animal(res, region):
    return res["animal"].xs(region, level="region")


def _n_text(res, region):
    return (f"{res['n']['animals'].get(region, 0)} animals, "
            f"{res['n']['sites'].get(region, 0)} sites")


def plot_variance(res):
    """fip_14 §1 (and fip_13 §1 a): R² under each model, with and without ME, and ME alone."""
    regions = _regions(res)
    cols = ["ME only"] + [c for m in MODELS for c in (m, f"{m} + ME")]
    colors = [ME_COLOR] + [MODEL_COLOR[m] for m in MODELS for _ in range(2)]
    fig, axes = plt.subplots(1, len(regions), figsize=(6.5 * len(regions), 4.8), sharey=True,
                             squeeze=False)
    for ax, region in zip(axes[0], regions):
        strip_by_measure(ax, _animal(res, region), cols, cols, colors, "R² (in sample)",
                         title=f"{REGION_LABEL[region]} ({_n_text(res, region)})", zero=False)
        ax.title.set_color(REGION_COLOR[region])
    fig.suptitle("Variance explained by each task model, with and without ME (−1…4 s); points = "
                 "animals", x=0.01, ha="left")
    fig.tight_layout()
    return fig


def plot_me_added(res):
    """fip_14 §2 (and fip_13 §1 b): ΔR² from ME beyond each task model, minus the shifted-ME
    null, ME lags −1…4 s and −1…2 s."""
    regions = _regions(res)
    fig, axes = plt.subplots(1, 2 * len(regions), figsize=(4.5 * 2 * len(regions), 4.8),
                             sharey=True, squeeze=False)
    k = 0
    for span, lab in (("", "−1…4 s"), (" short", "−1…2 s")):
        for region in regions:
            ax = axes[0, k]
            strip_by_measure(ax, _animal(res, region),
                             [f"ME added to {m}{span} vs null" for m in MODELS], list(MODELS),
                             [MODEL_COLOR[m] for m in MODELS],
                             "ΔR² from ME, minus shifted-ME null" if k == 0 else "",
                             title=f"{region}, ME lags {lab}")
            ax.title.set_color(REGION_COLOR[region])
            k += 1
    fig.suptitle("Variance ME adds beyond each task model (above the shifted-ME null); the "
                 "events + licks column at −1…2 s is fip_13 §1's", x=0.01, ha="left")
    fig.tight_layout()
    return fig


def plot_licks_added(res):
    """fip_14 §3: ΔR² of *events + licks* over *events*, without and with ME."""
    regions = _regions(res)
    df = pd.concat({r: _animal(res, r)[["licks added", "licks added with ME"]] for r in regions},
                   axis=1)
    df.columns = [f"{r}|{c}" for r, c in df.columns]
    cols = [f"{r}|{w}" for r in regions for w in ("licks added", "licks added with ME")]
    fig, ax = plt.subplots(figsize=(2 + 1.5 * len(cols), 4.8))
    strip_by_measure(ax, df, cols, [c.replace("|licks added", "") or c for c in cols],
                     [REGION_COLOR[c.split("|")[0]] for c in cols], "ΔR² from lick kernels",
                     title="Variance licks add beyond go cue + outcomes",
                     connect=[[2 * i, 2 * i + 1] for i in range(len(regions))])
    ax.set_xticklabels([f"{c.split('|')[0]}{' with ME' if 'with ME' in c else ''}" for c in cols],
                       rotation=30, ha="right", fontsize=8)
    fig.tight_layout()
    return fig


def plot_rpe(res):
    """fip_14 §4: RPE's ΔR² over *events* minus the shuffled null, without and with ME, and
    the RPE kernels."""
    regions = _regions(res)
    fig = plt.figure(figsize=(15, 3.8 * len(regions)))
    gs = GridSpec(len(regions), 3, figure=fig, hspace=0.6, wspace=0.35, width_ratios=[1.1, 1, 1])
    df = pd.concat({r: _animal(res, r)[["RPE added vs null", "RPE added with ME vs null"]]
                    for r in regions}, axis=1)
    df.columns = [f"{r}|{c}" for r, c in df.columns]
    ax = fig.add_subplot(gs[:, 0])
    cols = list(df.columns)
    strip_by_measure(ax, df, cols, [f"{c.split('|')[0]}{' with ME' if 'with ME' in c else ''}"
                                    for c in cols],
                     [REGION_COLOR[c.split("|")[0]] for c in cols],
                     "ΔR² from RPE, minus shuffled null", title="a   RPE beyond the events",
                     connect=[[2 * i, 2 * i + 1] for i in range(len(regions))])
    for r, region in enumerate(regions):
        for c, e in enumerate(VALUE_EVENTS):
            ax = fig.add_subplot(gs[r, c + 1])
            for fit, ls, lab in (("task", "-", "without ME"), ("me", "--", "with ME")):
                k = res["kernels"].get((region, "events + RPE", fit, e))
                if k is not None:
                    plot_mean_sem(ax, KERNEL_T, k["animal_mean"], REGION_COLOR[region], lab, ls=ls)
            ax.axvline(0, color="k", lw=0.5)
            ax.axhline(0, color=_NEUTRAL, lw=0.8, ls=":")
            ax.set_title(f"{region}: {e}", loc="left", color=REGION_COLOR[region], fontsize=9)
            ax.set_xlabel(f"time from {e.split(' × ')[0]} (s)")
            ax.set_ylabel("z per unit RPE")
            if c == 0:
                ax.legend(fontsize=7)
            _style_ax(ax)
    fig.suptitle("RPE in the regression (mean ± SEM over animals)", x=0.01, ha="left")
    return fig


def plot_example(res):
    """fip_14 §5 (and fip_13 §2 b, d): one session, every model's prediction, without and
    with ME (−1…4 s)."""
    ex = res["example"]
    chans = list(ex["observed"])
    tw = ex["t"]
    fig = plt.figure(figsize=(16, 3 + 2.2 * 2 * len(chans)))
    gs = GridSpec(2 + 2 * len(chans), 1, figure=fig,
                  height_ratios=[1, 0.7] + [1.1] * (2 * len(chans)), hspace=0.55, top=0.95)
    ax0 = fig.add_subplot(gs[0])
    _plot_events(ax0, ex)
    ax0.set_title(f"a   task events (tick height: |RPE|) and ME ({ex['session']})", loc="left")
    ax = fig.add_subplot(gs[1], sharex=ax0)
    ax.plot(tw, ex["me"], color=ME_COLOR, lw=0.9)
    ax.set_ylabel(f"ME ({ME_UNIT[ME_NORM]})")
    _style_ax(ax)
    pred = ex["predictions"]
    k = 2
    for ch in chans:
        region = cfg.region_of(ch)
        for fit in ("task", "me"):
            ax = fig.add_subplot(gs[k], sharex=ax0)
            ax.plot(tw, ex["observed"][ch], color=REGION_COLOR[region], lw=1.4, label="observed")
            for m in MODELS:
                lab = m if fit == "task" else f"{m} + ME"
                v = pred[(pred.channel == ch) & (pred.model == m) & (pred.fit == fit)]["value"]
                ax.plot(tw, v.to_numpy(), color=MODEL_COLOR[m], lw=1.0,
                        label=f"{lab} (R² {ex['r2'].loc[ch, lab]:.2f})")
            ax.set_ylabel(f"{region} (z)")
            ax.legend(fontsize=7, ncol=4, loc="upper right")
            ax.set_title(f"{'bcdefgh'[k - 2]}   {ch}: "
                         f"{'task models' if fit == 'task' else 'task models + ME'}", loc="left")
            _style_ax(ax)
            k += 1
    ax.set_xlabel("session time (s)")
    fig.suptitle("Each model, without and with ME, in one session", x=0.01, ha="left")
    return fig


def _plot_events(ax, ex):
    tw = ex["t"]
    rows = list(ex["events"].items())
    for y, (name, (times, vals)) in enumerate(rows):
        times = np.asarray(times, float)
        keep = (times >= tw[0]) & (times <= tw[-1])
        for j in np.flatnonzero(keep):
            v = None if vals is None else vals[j]
            h = 0.4 if v is None or not np.isfinite(v) else 0.15 + 0.3 * abs(v)
            ax.plot([times[j]] * 2, [-y - h, -y + h], color=EVENT_COLOR[name], lw=1.5)
    ax.set_yticks(-np.arange(len(rows)))
    ax.set_yticklabels([r[0] for r in rows])
    ax.set_ylim(-len(rows) + 0.4, 0.6)
    ax.set_xlim(tw[0], tw[-1])
    _style_ax(ax)


def plot_example_design(res):
    """fip_13 §2 a, c, e: inputs, the *events + licks + ME (−1…2 s)* prediction of the example
    signal split by regressor group, and the design matrix over the first 6 s."""
    ex = res["example"]
    tw = ex["t"]
    fig = plt.figure(figsize=(18, 8))
    gs = GridSpec(3, 2, figure=fig, width_ratios=[3, 1.1], height_ratios=[0.8, 0.8, 1.4],
                  hspace=0.45, wspace=0.18, top=0.9)
    ax0 = fig.add_subplot(gs[0, 0])
    _plot_events(ax0, ex)
    ax0.axvspan(tw[0], tw[0] + X_WIN_S, color="0.92", lw=0, zorder=0)
    ax0.set_title(f"a   inputs ({ex['session']}; shading = panel e)", loc="left")
    ax = fig.add_subplot(gs[1, 0], sharex=ax0)
    ax.plot(tw, ex["me"], color=ME_COLOR, lw=0.9)
    ax.set_ylabel(f"ME ({ME_UNIT[ME_NORM]})")
    _style_ax(ax)
    ax = fig.add_subplot(gs[2, 0], sharex=ax0)
    for name, y in ex["contributions"].items():
        ax.plot(tw, y, color=EVENT_COLOR[name], lw=1.2, label=name)
    ax.axhline(0, color=_NEUTRAL, lw=0.8, ls=":")
    ax.set_ylabel("contribution (z)")
    ax.set_xlabel("session time (s)")
    ax.legend(fontsize=7, ncol=5, loc="upper right")
    ax.set_title(f"c   events + licks + ME (−1…2 s) prediction of {ex['focus']}, by regressor "
                 "group (sum + intercept = the prediction)", loc="left")
    _style_ax(ax)
    events = MODELS["events + licks"]
    n_me = ex["design_me"].shape[1]
    sub = gs[:, 1].subgridspec(1, 2, width_ratios=[len(events) * N_K, 4 * n_me], wspace=0.08)
    ax = fig.add_subplot(sub[0])
    rr, cc = np.nonzero(ex["design_task"])
    ax.scatter(cc + 0.5, tw[0] + rr / FS, s=7, color="k", marker="s", lw=0)
    ax.set_xlim(0, len(events) * N_K)
    ax.set_ylim(tw[0] + X_WIN_S, tw[0])
    for i, e in enumerate(events):
        ax.axvline(i * N_K, color="0.6", lw=0.6)
        ax.text((i + 0.5) * N_K, tw[0] - 0.05, e.replace(" outcome", "\noutcome"), ha="center",
                va="bottom", fontsize=7, color=EVENT_COLOR[e])
    ax.set_xticks([(i + 0.5) * N_K for i in range(len(events))])
    ax.set_xticklabels(["lag −1…4 s"] * len(events), fontsize=6)
    ax.set_ylabel("sample time (s)")
    ax.set_title("e   design matrix X, first 6 s of a\n(dot = 1: that event happened that long "
                 "before the sample)", loc="left", pad=28)
    ax2 = fig.add_subplot(sub[1], sharey=ax)
    ax2.imshow(ex["design_me"], aspect="auto", cmap="RdPu", interpolation="nearest",
               extent=[0, n_me, tw[0] + X_WIN_S, tw[0]], vmin=-1, vmax=3)
    ax2.set_xticks([n_me / 2])
    ax2.set_xticklabels(["ME, lag −1…2 s"], fontsize=6)
    plt.setp(ax2.get_yticklabels(), visible=False)
    fig.suptitle("The events + licks model with ME in one session", x=0.01, ha="left")
    return fig


def plot_kernels(res):
    """fip_13 §3: *events + licks* kernels, task model (solid) and task + ME −1…2 s (dashed)."""
    regions = _regions(res)
    names = MODELS["events + licks"] + ["ME"]
    fig, axes = plt.subplots(len(regions), len(names), figsize=(20, 3.7 * len(regions)),
                             sharex="col", squeeze=False)
    for r, region in enumerate(regions):
        for c, name in enumerate(names):
            ax = axes[r, c]
            for fit, ls, lab in (("task", "-", "task model"), ("me_short", "--", "task + ME")):
                k = res["kernels"].get((region, "events + licks", fit, name))
                if k is not None:
                    plot_mean_sem(ax, k["lags"], k["animal_mean"], REGION_COLOR[region], lab, ls=ls)
            ax.axvline(0, color="k", lw=0.5)
            ax.axhline(0, color=_NEUTRAL, lw=0.8, ls=":")
            ax.set_title(f"{region}: {name if name != 'ME' else 'ME filter'}", loc="left",
                         color=REGION_COLOR[region])
            if r == len(regions) - 1:
                ax.set_xlabel("lag (s, + = signal after ME)" if name == "ME" else f"time from {name} (s)")
            if c == 0:
                ax.set_ylabel("weight (z per event)")
            if c == len(names) - 1:
                ax.set_ylabel(f"weight (z per {ME_UNIT[ME_NORM]})")
            if r == 0 and c in (0, len(names) - 1):
                ax.legend(fontsize=7)
            _style_ax(ax)
    fig.suptitle("Fitted kernels, events + licks (mean ± SEM over animals)", x=0.01, ha="left")
    fig.tight_layout()
    return fig


def plot_kernels_all(res, region):
    """fip_14 §6: every kernel of every model for one region; top task only, bottom with ME
    (−1…4 s)."""
    names = ALL_EVENTS + ["ME"]
    fig, axes = plt.subplots(2, len(names), figsize=(26, 7), sharex="col")
    for r, fit in enumerate(("task", "me")):
        for c, name in enumerate(names):
            ax = axes[r, c]
            for m in MODELS:
                k = res["kernels"].get((region, m, fit, name))
                if k is not None:
                    plot_mean_sem(ax, k["lags"], k["animal_mean"], MODEL_COLOR[m], m)
            ax.axvline(0, color="k", lw=0.5)
            ax.axhline(0, color=_NEUTRAL, lw=0.8, ls=":")
            ax.set_title(f"{'with ME' if fit == 'me' else 'task only'}: "
                         f"{name if name != 'ME' else 'ME filter'}", loc="left", fontsize=9)
            if r == 1:
                ax.set_xlabel("lag (s, + = signal after ME)" if name == "ME"
                              else f"time from {name.split(' × ')[0]} (s)")
            if c == 0:
                ax.set_ylabel("weight (z per event)")
                if r == 0:
                    ax.legend(fontsize=7)
            _style_ax(ax)
    axes[0, -1].set_visible(False)
    fig.suptitle(f"{REGION_LABEL[region]}: fitted kernels (mean ± SEM over "
                 f"{res['n']['animals'].get(region, 0)} animals)", x=0.01, ha="left",
                 color=REGION_COLOR[region])
    fig.tight_layout()
    return fig


def _figures(res):
    out = [("variance", plot_variance), ("me_added", plot_me_added),
           ("licks_added", plot_licks_added), ("rpe", plot_rpe), ("example", plot_example),
           ("example_design", plot_example_design), ("kernels", plot_kernels)]
    out += [(f"kernels_{r}", lambda res, r=r: plot_kernels_all(res, r)) for r in _regions(res)]
    return out


# --------------------------------------------------------------------------------------
# main
# --------------------------------------------------------------------------------------
def main(data_dir, me_root=ME_ROOT, out_dir="/scratch", subjects=None, selection="sites",
         window=Z_WINDOW, seed=SEED, n_jobs=1, cache_dir=None, fig_name="task_regression",
         verbose=True):
    """Fit the task models, write the tables to ``<out_dir>/<fig_name>/``, then plot.

    ``selection`` is ``"sites"`` (default, the site rule on sessions with ME) or ``"pairs"``
    (the notebooks' pair rule). ``window="stored"`` (default) or ``NOTEBOOK_WINDOW`` for the
    notebooks' grid. Returns the results dict of :func:`run` plus ``log`` (N at each step).
    """
    if selection not in SELECTIONS:
        raise ValueError(f"selection must be one of {SELECTIONS}")
    matplotlib.use("Agg")  # here, not at import, so notebooks keep their own backend
    fig_dir = os.path.join(out_dir, fig_name)
    os.makedirs(fig_dir, exist_ok=True)
    log = []
    table = pd.concat([session_table_from_asset(r) for r in _roots(data_dir)], ignore_index=True)
    me_ok = me_sessions(me_root, CAMERA)
    select = select_sites if selection == "sites" else select_pairs
    sites, load_rows, chans = select(table, me_ok, subjects, log=log)
    if load_rows.empty:
        print_log(log)
        raise SystemExit("no sessions survive the selection")
    cache_path = None
    if cache_dir:
        tag = "stored" if isinstance(window, str) else "_".join(str(w) for w in window)
        cache_path = os.path.join(cache_dir, f"{fig_name}_{selection}_{tag}.pkl")
    recs = load(load_rows, data_dir, me_root, window, cache_path, log, verbose=verbose)
    res = run(recs, chans, sites, seed, n_jobs, verbose)
    log.append(("sessions without RPE values (RPE measures NaN)", res["n_no_rpe"], np.nan))
    res["log"] = pd.DataFrame(log, columns=["step", "N", "animals"])

    tables = dict(numbers=res["numbers"], sessions=res["sessions"], sites=res["site"],
                  animals=res["animal"], kernels_sites=res["kernels_site"],
                  kernels_animals=res["kernels_animal"], counts=res["log"], site_list=sites,
                  example_predictions=res["example"]["predictions"])
    for name, tab in tables.items():
        tab.to_csv(os.path.join(fig_dir, f"{name}.csv"),
                   index=name in ("numbers", "sites", "animals"))
    for name, plot in _figures(res):
        fig = plot(res)
        for ext in ("png", "pdf"):
            fig.savefig(os.path.join(fig_dir, f"{name}.{ext}"), dpi=150, bbox_inches="tight")
        plt.close(fig)
        if verbose:
            print("saved", os.path.join(fig_dir, f"{name}.png"))
    if verbose:
        print_log(log)
        keep = ["mean (animals)", "p (animals)", "positive (animals)", "mean (sites)", "n (sites)"]
        print(res["numbers"][keep].to_string(float_format=lambda v: f"{v:.3g}"))
    return res


# --------------------------------------------------------------------------------------
# script entry point
#
# Usage. Run from ``code/dane/`` (``code/`` upstream); as a module, because the file uses
# absolute imports of ``shared`` that break if it is run by path.
#
# From the command line:
#
#     python -m analysis.task_regression --data-dir /data/DANE_bilateral/
#     python -m analysis.task_regression --data-dir /data/DANE_bilateral/ --subjects 800886 --n-jobs 6
#     python -m analysis.task_regression --data-dir ROOT --me-root PATH --out-dir OUT
#
# Reproducing fip_13 §1-3 / fip_14 on Code Ocean (the CSV-curated 3-channel asset; see
# docs/dane_ports/m3_task_regression.md):
#
#     python -m analysis.task_regression --data-dir /root/capsule/data/DANE_3channels_curated \
#         --me-root /root/capsule/data/fip_motion_energy_aligned \
#         --out-dir /root/capsule/scratch/dane --selection pairs --notebook-window
#
# From Python or a notebook:
#
#     from analysis import task_regression as trg
#     trg.main("/data/DANE_bilateral/")                                   # site rule
#     trg.main("/data/DANE_bilateral/", selection="pairs")                # the notebooks' rule
#     res = trg.run(recs, chans, sites)                                   # tables only, no files
#
# ``subjects`` is a list of subject ids (default: all). ``selection`` is "sites" (default:
# every (animal, channel) site with >= cfg.MIN_SESSIONS sessions with usable bottom-camera ME)
# or "pairs" (same-side latNAcc DA + PL NE, one side per animal, >= 3 sessions, then sessions
# with ME). ``window`` is "stored" (default) or (pre_s, post_s) around the first / last go
# cue (padded, as the notebooks). ``seed`` seeds the one generator both nulls draw from;
# ``n_jobs`` parallelizes the fits over sessions (same result). Outputs go to
# ``<out_dir>/<fig_name>/`` (default ``/scratch/task_regression/``): numbers.csv,
# sessions.csv, sites.csv, animals.csv, kernels_sites.csv, kernels_animals.csv, counts.csv,
# site_list.csv, example_predictions.csv, and variance, me_added, licks_added, rpe, example,
# example_design, kernels, kernels_<region> as .png (dpi 150) and .pdf. ``--cache-dir``
# caches the loaded sessions.
#
# Importing this module (e.g. from a notebook) defines functions only; nothing below runs.
# --------------------------------------------------------------------------------------
if __name__ == "__main__":
    p = argparse.ArgumentParser(description=main.__doc__.split("\n")[0])
    p.add_argument("--data-dir", required=True, nargs="+", help="FIP asset root(s)")
    p.add_argument("--me-root", default=ME_ROOT)
    p.add_argument("--out-dir", default="/scratch")
    p.add_argument("--subjects", nargs="+", help="subject ids; default is all")
    p.add_argument("--selection", choices=SELECTIONS, default="sites")
    p.add_argument("--notebook-window", action="store_true", help="the notebooks' grid (for checks)")
    p.add_argument("--seed", type=int, default=SEED)
    p.add_argument("--n-jobs", type=int, default=1)
    p.add_argument("--cache-dir", default=None)
    p.add_argument("--fig-name", default="task_regression")
    a = p.parse_args()
    main(a.data_dir if len(a.data_dir) > 1 else a.data_dir[0], a.me_root, a.out_dir, a.subjects,
         a.selection, NOTEBOOK_WINDOW if a.notebook_window else Z_WINDOW, a.seed, a.n_jobs,
         a.cache_dir, a.fig_name)
