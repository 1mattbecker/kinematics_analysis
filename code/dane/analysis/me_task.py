"""
Motion energy (ME) against the task: outcome, clock check, and pre-cue ME vs Q_chosen.

Moved from ``men_00_motion_energy_description.ipynb`` and ``men_02_value_from_video.ipynb``
(``kinematics_analysis``), only the parts the plan's M-1 spec lists:

1. Clock check (men_00 §0): ME averaged around every lick, per session and camera, and the
   lag of its peak. A peak far from 0 means a misplaced ME clock.
2. ME by outcome (men_00 §2, and §9 a, c, d, the bottom-camera summary for Fig 1): responded
   trials without auto water, rewarded vs unrewarded, aligned to the go cue and to the choice
   (first lick after the cue), both cut at the next go cue; mean ME ``OUTCOME_WIN`` after the
   choice per animal, rewarded - unrewarded.
3. Pre-cue ME vs Q_chosen (men_02 §2): per session, Pearson r of Q_chosen with ME in two
   windows before the go cue, ME before the first lick and log RT, over responded trials; the
   same r with the **session-permutation null** (Q_chosen of one session against the
   predictors of every other session of the same animal and camera, both cut to the shorter
   session's trials) and the excess over it.
3b. Cross-validated prediction of Q_chosen (men_02 §3): per session, a least-squares fit of
   Q_chosen on each predictor set (``SETS``: each ME window, the three together, log RT, ME
   windows + RT), trained on ``N_FOLDS - 1`` contiguous blocks of trials and tested on the
   held-out block, each block in turn; R² = 1 - SSE / SS around the session mean. Contiguous
   blocks because Q_chosen on neighbouring trials is nearly the same. The same
   session-permutation null and excess as 3. Raw R² is often negative (each block is predicted
   around the other blocks' mean Q_chosen); the null carries the same offset, so the excess is
   the number to read.
4. Numbers: mean over animals, Wilcoxon p, animals and sessions above 0.

Data and selection
------------------
No photometry. A session enters when it is in the ME table and its ``df_trials`` /
``df_events`` are under one of the asset roots (``<root>/<subject>/<ses_idx>/``); each camera
enters when it passes the ME screen (:func:`shared.motion_energy.load_me_index`: the table
build kept it and the video screen did not exclude it). Both cameras are analysed separately.

ME is read per exposure (:func:`shared.motion_energy.motion_energy_to_session`, cut to the
task +- 30 s), bin-averaged onto a ``FS``-Hz grid from ``GRID_PAD_S`` before the first go cue
to ``GRID_PAD_S`` after the last, and put on ``ME_NORM`` per session and camera (SDs above the
session's 1st percentile). Sessions are averaged within animal; tests are Wilcoxon
signed-rank on animal means; bands are SEM over animals.

The session-permutation null is exhaustive (every partner session), so nothing here is random.
"""

import argparse
import glob
import os
import pickle
import time
import warnings
from concurrent.futures import ProcessPoolExecutor

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.gridspec import GridSpec

from shared import motion_energy as mem
from shared import signal as su
from shared import stats as st

__all__ = [
    "FS", "CAMERAS", "ME_NORM", "GRID_PAD_S", "EXCLUDE_ACTIONS", "TRIAL_COLS", "LICK_EVENTS",
    "CLOCK_LAGS", "CLOCK_OFF_S", "CUE_LAGS", "CHOICE_LAGS", "OUTCOME_WIN", "MIN_TRIALS",
    "EARLY_WIN", "LATE_WIN", "PRELICK_WIN", "MIN_Q_TRIALS", "PREDICTORS", "SETS", "N_FOLDS",
    "ME_ROOT", "cv_r2", "q_cv",
    "inventory_sessions", "coverage", "load_session", "load_sessions", "prepare_sessions",
    "lick_clock_check", "outcome_conditions", "trial_records", "outcome_window",
    "q_trial_table", "q_tables", "permuted", "q_correlations", "per_animal",
    "numbers_table", "run", "plot_clock_traces", "plot_clock_hist", "plot_aligned",
    "plot_outcome_pairs", "plot_q_strip", "fig_clock", "fig_outcome", "fig_summary",
    "fig_q_corr", "fig_q_cv", "main",
]

# --------------------------------------------------------------------------------------
# Per-figure choices (men_00 / men_02 setup cells)
# --------------------------------------------------------------------------------------
#: grid rate, Hz; ME is bin-averaged from the camera rate (500 Hz) onto it
FS = 100.0
#: ME cameras, analysed separately
CAMERAS = ("BottomCamera", "SideCameraRight")
#: ME scale per session and camera (``shared.motion_energy.normalise_me``): SDs above p1
ME_NORM = "floor_sd"
#: the grid runs from this long before the first go cue to this long after the last, s
GRID_PAD_S = 30.0
#: timing actions of the ME table to leave out (none, as the notebooks)
EXCLUDE_ACTIONS = ()
#: ``df_trials`` columns read
TRIAL_COLS = [
    "trial", "goCue_start_time_in_session", "goCue_start_time_raw", "choice_time_in_session",
    "reward_outcome_time_in_session", "animal_response", "earned_reward", "extra_reward",
    "Q_chosen",
]
#: ``df_events['event']`` values that are licks
LICK_EVENTS = ("left_lick_time", "right_lick_time")

# section 1: clock check
#: lags of the lick-triggered ME, s
CLOCK_LAGS = np.arange(-1.0, 1.0 + 1e-9, 1 / FS)
#: a session-camera whose lick-triggered peak is further than this from 0 is flagged, s
CLOCK_OFF_S = 0.15

# section 2: outcome
#: lags around the go cue and around the choice, s (both cut at the next go cue)
CUE_LAGS = np.arange(-2.0, 5.0 + 1e-9, 1 / FS)
CHOICE_LAGS = np.arange(-1.0, 4.0 + 1e-9, 1 / FS)
#: window after the choice for the per-animal comparison, s
OUTCOME_WIN = (0.5, 2.0)
#: a session enters a condition's trace (and the §9 comparison) with at least this many trials
MIN_TRIALS = 3

# section 3: Q_chosen
#: ME windows, s from the go cue (early, late) and from the first lick (pre-lick)
EARLY_WIN = (-2.0, -1.0)
LATE_WIN = (-1.0, 0.0)
PRELICK_WIN = (-0.5, 0.0)
#: a session-camera enters with at least this many responded trials with every predictor finite
MIN_Q_TRIALS = 100
PREDICTORS = {"ME −2…−1 s": "me_early", "ME −1…0 s": "me_late", "ME −0.5…0 s lick": "me_lick",
              "log RT": "log_rt"}
# section 3b: cross-validated prediction (men_02 §3)
#: predictor sets for the cross-validated fit
SETS = {
    "ME −2…−1 s": ["me_early"],
    "ME −1…0 s": ["me_late"],
    "ME −0.5…0 s lick": ["me_lick"],
    "ME windows": ["me_early", "me_late", "me_lick"],
    "log RT": ["log_rt"],
    "ME windows + RT": ["me_early", "me_late", "me_lick", "log_rt"],
}
#: contiguous blocks of trials; each is held out once
N_FOLDS = 5

#: ME table on Code Ocean
ME_ROOT = "/data/fip_motion_energy_aligned"

# colors (Okabe-Ito, the notebooks' choices; ME has no entry in shared.style yet, plan S-8)
_OKABE_ITO = {"orange": "#E69F00", "sky_blue": "#56B4E9", "bluish_green": "#009E73",
              "blue": "#0072B2", "vermillion": "#D55E00", "reddish_purple": "#CC79A7"}
_NEUTRAL = "#666666"
C_ALL = "0.25"
COND_COLOR = {"rewarded": _OKABE_ITO["orange"], "unrewarded": "#9b9b9b"}
CAM_COLOR = {"BottomCamera": _OKABE_ITO["blue"], "SideCameraRight": _OKABE_ITO["vermillion"]}
CAM_LABEL = {"BottomCamera": "Bottom camera", "SideCameraRight": "Side camera"}
PRED_COLOR = {"ME −2…−1 s": _OKABE_ITO["reddish_purple"], "ME −1…0 s": _OKABE_ITO["reddish_purple"],
              "ME −0.5…0 s lick": _OKABE_ITO["reddish_purple"], "log RT": "0.45"}
SET_COLOR = {**{k: _OKABE_ITO["reddish_purple"] for k in list(SETS)[:4]}, "log RT": "0.45",
             "ME windows + RT": _OKABE_ITO["vermillion"]}
ME_UNIT = {"zscore": "z", "sd": "SD", "floor_sd": "SD above p1"}[ME_NORM]


# --------------------------------------------------------------------------------------
# selection and loading (men_utils.inventory_sessions / load_session, ME-only)
# --------------------------------------------------------------------------------------
def _roots(data_dir):
    return [data_dir] if isinstance(data_dir, (str, os.PathLike)) else list(data_dir)


def _log(log, step, camera="", sessions=np.nan, animals=np.nan, n=np.nan):
    log.append(dict(step=step, camera=camera, sessions=sessions, animals=animals, n=n))


def print_log(log):
    print(pd.DataFrame(log).to_string(index=False))


def inventory_sessions(roots, me_root=ME_ROOT, cameras=CAMERAS, sessions=None, subjects=None,
                       exclude_actions=EXCLUDE_ACTIONS, log=None):
    """One row per session of the ME table, with its folder under ``roots`` and camera status.

    Parameters
    ----------
    roots : str or list of str
        Asset roots laid out as ``<root>/<subject>/<ses_idx>/df_trials.parquet``. A session
        under more than one root is taken from the first (as ``men_utils``).
    me_root : str
        The ME table folder.
    sessions, subjects : list, optional
        Restrict to these ``ses_idx`` / subject ids (logged, with requested sessions not found).
    exclude_actions : sequence of str
        Timing actions of the ME table to treat as unusable.

    Returns
    -------
    pandas.DataFrame
        ``ses_idx, subject, root, path`` and per camera ``<camera>_status``,
        ``<camera>_action``, ``<camera>_error``, ``<camera>_used``; only sessions with a folder.
    """
    log = [] if log is None else log
    paths = {}
    for root in _roots(roots):
        for f in sorted(glob.glob(os.path.join(root, "*", "*", "df_trials.parquet"))):
            d = os.path.dirname(f)
            paths.setdefault(os.path.basename(d), (root, d))
    index = mem.load_me_index(me_root)
    wide = index.pivot_table(index=["ses_idx", "subject"], columns="camera",
                             values=["status", "action", "error"], aggfunc="first")
    wide.columns = ["%s_%s" % (cam, field) for field, cam in wide.columns]
    inv = wide.reset_index()
    inv["subject"] = inv["subject"].astype(str)
    for cam in cameras:
        for field in ("status", "action", "error"):
            if f"{cam}_{field}" not in inv:
                inv[f"{cam}_{field}"] = np.nan
    _log(log, "ME table", "", inv["ses_idx"].nunique(), inv["subject"].nunique())
    if subjects is not None:
        inv = inv[inv["subject"].isin([str(s) for s in subjects])]
        _log(log, "subjects requested", "", len(inv), inv["subject"].nunique())
    if sessions is not None:
        sessions = set(sessions)
        absent = sorted(sessions - set(inv["ses_idx"]))
        inv = inv[inv["ses_idx"].isin(sessions)]
        _log(log, f"sessions requested ({len(sessions)}): in the ME table", "", len(inv),
             inv["subject"].nunique())
        for s in absent:
            _log(log, f"  requested, not in the ME table: {s}", "", 1)
    in_asset = {s for s in paths
                if (subjects is None or s.split("_")[0] in {str(x) for x in subjects})
                and (sessions is None or s in sessions)}
    _log(log, "asset sessions (trial tables under the roots)", "", len(in_asset),
         len({s.split("_")[0] for s in in_asset}))
    for s in sorted(in_asset - set(index["ses_idx"])):
        _log(log, f"  asset session not in the ME table: {s}", "", 1)
    inv["root"] = inv["ses_idx"].map(lambda s: paths.get(s, (None, None))[0])
    inv["path"] = inv["ses_idx"].map(lambda s: paths.get(s, (None, None))[1])
    for s in inv.loc[inv["path"].isna(), "ses_idx"]:
        _log(log, f"  no df_trials under the asset roots: {s}", "", 1)
    inv = inv[inv["path"].notna()].reset_index(drop=True)
    _log(log, "with trial and event tables", "", len(inv), inv["subject"].nunique())
    for cam in cameras:
        used = (inv[f"{cam}_status"] == "ok") & ~inv[f"{cam}_action"].isin(list(exclude_actions))
        inv[f"{cam}_used"] = used
        why = inv.loc[~used, f"{cam}_status"].fillna("no row in the ME table")
        for w, k in why.value_counts().items():
            _log(log, f"  camera not usable: {w}", cam, int(k))
        _log(log, "usable ME", cam, int(used.sum()), inv.loc[used, "subject"].nunique())
    return inv


def coverage(inv, cameras=CAMERAS):
    """Sessions per mouse with trial tables, and with usable ME per camera (men_00 cell 5)."""
    return inv.groupby("subject").agg(
        sessions=("ses_idx", "size"), **{cam: (f"{cam}_used", "sum") for cam in cameras})


def load_session(row, me_root=ME_ROOT, fs=FS, pad_s=GRID_PAD_S, cameras=CAMERAS):
    """Trials, licks and raw per-camera ME on the session grid, for one inventory row.

    ``row`` needs ``ses_idx, subject, path`` and ``<camera>_used``. Returns a dict
    ``subject, session, t0, fs, trials, licks, lick_events, me``: ``me`` is
    ``{camera: float32 array or None}`` (raw ME bin-averaged onto the grid; None for a camera
    that is not used). Sample ``i`` is the mean over ``[t0 + (i - 0.5) / fs, t0 + (i + 0.5) / fs)``.
    """
    import pyarrow.parquet as pq

    tfile = os.path.join(row["path"], "df_trials.parquet")
    present = set(pq.ParquetFile(tfile).schema_arrow.names)
    trials = pd.read_parquet(tfile, columns=[c for c in TRIAL_COLS if c in present])
    events = pd.read_parquet(os.path.join(row["path"], "df_events.parquet"),
                             columns=["timestamps", "event"])
    trials = trials.sort_values("trial").reset_index(drop=True)
    cues = trials["goCue_start_time_in_session"].dropna().to_numpy()
    t0 = float(cues.min() - pad_s)
    n = int(np.ceil((cues.max() + pad_s - t0) * fs)) + 1
    lick_events = (events[events["event"].isin(LICK_EVENTS)]
                   .sort_values("timestamps").reset_index(drop=True))
    me = {}
    for cam in cameras:
        if not bool(row[f"{cam}_used"]):
            me[cam] = None
            continue
        t_me, y, _ = mem.motion_energy_to_session(row["ses_idx"], trials, me_root, camera=cam)
        me[cam] = su.bin_to_grid(t_me, y, t0, fs, n).astype(np.float32)
    return dict(subject=str(row["subject"]), session=row["ses_idx"], t0=t0, fs=fs,
                trials=trials, licks=lick_events["timestamps"].to_numpy(float),
                lick_events=lick_events, me=me)


def _load_one(args):
    return load_session(*args)


def load_sessions(inv, me_root=ME_ROOT, fs=FS, pad_s=GRID_PAD_S, cameras=CAMERAS,
                  cache_path=None, n_jobs=1, verbose=True):
    """:func:`load_session` for every inventory row (``n_jobs`` processes), cached to a pickle
    keyed on the sessions, their folders, camera use and the settings."""
    rows = inv.to_dict("records")
    key = (tuple((r["ses_idx"], r["path"], *(bool(r[f"{c}_used"]) for c in cameras)) for r in rows),
           me_root, fs, pad_s, tuple(cameras), tuple(TRIAL_COLS))
    if cache_path and os.path.exists(cache_path):
        with open(cache_path, "rb") as fh:
            cached = pickle.load(fh)
        if cached.get("key") == key:
            if verbose:
                print(f"loaded {len(cached['sessions'])} sessions from cache {cache_path}")
            return cached["sessions"]
    args = [(r, me_root, fs, pad_s, tuple(cameras)) for r in rows]
    if n_jobs > 1:
        with ProcessPoolExecutor(n_jobs) as ex:
            sessions = list(ex.map(_load_one, args, chunksize=2))
    else:
        sessions = [_load_one(a) for a in args]
    if cache_path:
        os.makedirs(os.path.dirname(os.path.abspath(cache_path)), exist_ok=True)
        with open(cache_path, "wb") as fh:
            pickle.dump(dict(key=key, sessions=sessions), fh, protocol=pickle.HIGHEST_PROTOCOL)
    return sessions


def prepare_sessions(sessions, how=ME_NORM):
    """Add ``me_n`` (ME on the scale ``how`` per camera) and the trial columns the sections
    use: ``responded`` (animal_response != 2), ``rewarded`` (earned_reward > 0),
    ``auto_water`` (extra_reward > 0), ``next_cue`` (the next trial's go cue, for censoring)."""
    for s in sessions:
        s["me_n"] = {cam: (None if x is None else mem.normalise_me(x, how))
                     for cam, x in s["me"].items()}
        tr = s["trials"]
        tr["responded"] = tr["animal_response"] != 2
        tr["rewarded"] = tr["earned_reward"].fillna(0) > 0
        tr["auto_water"] = tr["extra_reward"].fillna(0) > 0
        tr["next_cue"] = tr["goCue_start_time_in_session"].shift(-1)
    return sessions


# --------------------------------------------------------------------------------------
# 1. clock check (men_utils.lick_clock_check)
# --------------------------------------------------------------------------------------
def lick_clock_check(sessions, cameras=CAMERAS, fs=FS, lags_s=CLOCK_LAGS, key="me_n"):
    """Lick-triggered ME per session and camera and the lag of its peak.

    Returns ``(clock, records)``: ``clock`` one row per session x camera (``subject, session,
    camera, n_licks, peak_lag_s, peak``); ``records`` the lick-triggered means (``trace``).
    """
    rows, records = [], []
    for s in sessions:
        for cam in cameras:
            x = s[key][cam]
            if x is None:
                continue
            tr = np.nanmean(su.peri_event_grid(x, s["t0"], fs, s["licks"], lags_s), axis=0)
            rows.append(dict(subject=s["subject"], session=s["session"], camera=cam,
                             n_licks=len(s["licks"]), peak_lag_s=lags_s[np.nanargmax(tr)],
                             peak=np.nanmax(tr)))
            records.append(dict(subject=s["subject"], session=s["session"], camera=cam, trace=tr))
    return pd.DataFrame(rows), pd.DataFrame(records)


# --------------------------------------------------------------------------------------
# 2. outcome (men_00 §2, §9)
# --------------------------------------------------------------------------------------
def outcome_conditions():
    """Responded trials without auto water (``extra_reward``), split by ``earned_reward``."""
    return {
        "rewarded": lambda t: t["responded"] & t["rewarded"] & ~t["auto_water"],
        "unrewarded": lambda t: t["responded"] & ~t["rewarded"] & ~t["auto_water"],
    }


def trial_records(sessions, conds, align_col, lags, cameras=CAMERAS, censor=True,
                  min_trials=MIN_TRIALS, fs=FS):
    """One session-mean trace per session x camera x condition, aligned to ``align_col``.

    ``conds`` is ``{name: function(trials) -> boolean mask}``. With ``censor`` each trial's
    window is cut at the next go cue. A session enters a condition with ``min_trials`` trials.
    """
    out = []
    for s in sessions:
        tr = s["trials"]
        for cam in cameras:
            x = s["me_n"][cam]
            if x is None:
                continue
            for name, fn in conds.items():
                m = fn(tr).fillna(False).to_numpy(bool) & tr[align_col].notna().to_numpy()
                if m.sum() < min_trials:
                    continue
                seg = su.peri_event_grid(x, s["t0"], fs, tr.loc[m, align_col], lags,
                                         censor_after=tr.loc[m, "next_cue"] if censor else None)
                out.append(dict(subject=s["subject"], session=s["session"], camera=cam,
                                cond=name, n=int(m.sum()), trace=np.nanmean(seg, axis=0)))
    return pd.DataFrame(out)


def outcome_window(sessions, conds, cameras=CAMERAS, win=OUTCOME_WIN, min_trials=1, fs=FS):
    """Mean ME ``win`` after the choice, per session x camera x condition.

    ``min_trials=1`` is men_00 §2 / §8 (a session counts with any trial of the condition);
    ``min_trials=MIN_TRIALS`` is men_00 §9 d (the Fig 1 panel). Returns tidy rows
    ``subject, session, camera, cond, n, me``.
    """
    rows = []
    for s in sessions:
        tr = s["trials"]
        for cam in cameras:
            x = s["me_n"][cam]
            if x is None:
                continue
            for name, fn in conds.items():
                m = fn(tr).fillna(False).to_numpy(bool) & tr["choice_time_in_session"].notna().to_numpy()
                if m.sum() < min_trials:
                    continue
                v = su.window_mean_grid(x, s["t0"], fs, tr.loc[m, "choice_time_in_session"], *win)
                rows.append(dict(subject=s["subject"], session=s["session"], camera=cam, cond=name,
                                 n=int(m.sum()), me=np.nanmean(v)))
    return pd.DataFrame(rows)


def outcome_animals(sess, camera, conds=("rewarded", "unrewarded")):
    """Session rows of :func:`outcome_window` -> animals x condition (mean over sessions)."""
    d = sess[sess["camera"] == camera]
    return (d.groupby(["subject", "session", "cond"])["me"].mean()
            .groupby(["subject", "cond"]).mean().unstack("cond").reindex(columns=list(conds)))


# --------------------------------------------------------------------------------------
# 3. Q_chosen (men_02 §2)
# --------------------------------------------------------------------------------------
def q_trial_table(s, cam, min_trials=MIN_Q_TRIALS, fs=FS):
    """One row per responded trial with Q_chosen, log RT and the three ME window means, for
    one session and camera; None without ME or with fewer than ``min_trials`` complete rows.

    Returns ``(table, n_responded)``: ``n_responded`` counts responded trials before the
    finite-value filter (for the n log).
    """
    x = s["me_n"][cam]
    if x is None:
        return None, 0
    tr = s["trials"].reset_index(drop=True)
    cue = tr["goCue_start_time_in_session"].to_numpy()
    choice = tr["choice_time_in_session"].to_numpy()
    rt = choice - cue
    with np.errstate(invalid="ignore", divide="ignore"):
        log_rt = np.log(np.where(rt > 0, rt, np.nan))
    df = pd.DataFrame(dict(
        trial=tr["trial"], Q_chosen=tr["Q_chosen"], cue=cue, choice=choice, log_rt=log_rt,
        me_early=su.window_mean_grid(x, s["t0"], fs, cue, *EARLY_WIN),
        me_late=su.window_mean_grid(x, s["t0"], fs, cue, *LATE_WIN),
        me_lick=su.window_mean_grid(x, s["t0"], fs, choice, *PRELICK_WIN),
    ))
    responded = (tr["animal_response"] < 2).to_numpy()
    df = df[responded & np.isfinite(df[["Q_chosen", *PREDICTORS.values()]]).all(axis=1)]
    n_resp = int(responded.sum())
    if len(df) < min_trials:
        return None, n_resp
    df = df.reset_index(drop=True)
    df.insert(0, "subject", s["subject"])
    df.insert(1, "session", s["session"])
    return df, n_resp


def q_tables(sessions, cameras=CAMERAS, log=None):
    """``{(session, camera): trial table}`` for every session-camera that passes; logs n."""
    log = [] if log is None else log
    tables = {}
    stats = {cam: dict(ses=0, resp=0, kept_ses=0, kept_trials=0, short=0, resp_short=0)
             for cam in cameras}
    for s in sessions:
        for cam in cameras:
            t, n_resp = q_trial_table(s, cam)
            if s["me_n"][cam] is None:
                continue
            stats[cam]["ses"] += 1
            stats[cam]["resp"] += n_resp
            if t is None:
                stats[cam]["short"] += 1
                continue
            tables[(s["session"], cam)] = t
            stats[cam]["kept_ses"] += 1
            stats[cam]["kept_trials"] += len(t)
    for cam in cameras:
        sub = [t for (_, c), t in tables.items() if c == cam]
        k = stats[cam]
        _log(log, "Q: sessions with ME; responded trials", cam, k["ses"], np.nan, k["resp"])
        _log(log, f"  dropped: < {MIN_Q_TRIALS} complete responded trials", cam, k["short"])
        _log(log, "Q: kept; complete responded trials", cam, k["kept_ses"],
             len({t["subject"].iloc[0] for t in sub}), k["kept_trials"])
    return tables


def _pearson(x, y):
    return np.corrcoef(x, y)[0, 1]


def permuted(stat, key, tables):
    """``stat(predictor rows, Q_chosen)`` against the session itself and against each other
    session of the same animal and camera, both cut to the shorter session's trials from the
    start. Returns ``(null mean, mean of own - partner, n partners)``."""
    ses, cam = key
    df = tables[key]
    subj = df["subject"].iloc[0]
    partners = [t for (s2, c2), t in tables.items()
                if c2 == cam and s2 != ses and t["subject"].iloc[0] == subj]
    own, null = [], []
    for other in partners:
        n = min(len(df), len(other))
        y = df["Q_chosen"].to_numpy(float)[:n]
        own.append(stat(df.iloc[:n], y))
        null.append(stat(other.iloc[:n], y))
    own, null = np.array(own), np.array(null)
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="Mean of empty slice")
        warnings.filterwarnings("ignore", message="invalid value encountered")
        return null.mean(), (own - null).mean(), len(partners)


def q_correlations(tables):
    """Per session x camera x predictor: r with Q_chosen, the permutation null and the excess."""
    rows = []
    for key, df in tables.items():
        for lab, c in PREDICTORS.items():
            stat = lambda d, y, c=c: _pearson(d[c].to_numpy(float), y)  # noqa: E731
            r_null, r_excess, n_partners = permuted(stat, key, tables)
            rows.append(dict(subject=df["subject"].iloc[0], session=key[0], camera=key[1],
                             predictor=lab, n_trials=len(df), n_partners=n_partners,
                             r=stat(df, df["Q_chosen"].to_numpy(float)), r_null=r_null,
                             r_excess=r_excess))
    return pd.DataFrame(rows)


def cv_r2(X, y, n_folds=N_FOLDS):
    """R² of least-squares predictions of ``y`` (with intercept) over ``n_folds`` contiguous
    held-out blocks: 1 - SSE / sum of squares around the mean of ``y``."""
    pred = np.empty(len(y))
    X1 = np.c_[np.ones(len(y)), X]
    for test in np.array_split(np.arange(len(y)), n_folds):
        train = np.ones(len(y), bool)
        train[test] = False
        beta, *_ = np.linalg.lstsq(X1[train], y[train], rcond=None)
        pred[test] = X1[test] @ beta
    return 1 - np.sum((y - pred) ** 2) / np.sum((y - y.mean()) ** 2)


def q_cv(tables):
    """Per session x camera x predictor set: cross-validated R² of Q_chosen, the permutation
    null and the excess (section 3b)."""
    rows = []
    for key, df in tables.items():
        for name, cols in SETS.items():
            stat = lambda d, y, cols=cols: cv_r2(d[cols].to_numpy(float), y)  # noqa: E731
            r2_null, r2_excess, n_partners = permuted(stat, key, tables)
            rows.append(dict(subject=df["subject"].iloc[0], session=key[0], camera=key[1],
                             set=name, n_trials=len(df), n_partners=n_partners,
                             r2=stat(df, df["Q_chosen"].to_numpy(float)), r2_null=r2_null,
                             r2_excess=r2_excess))
    return pd.DataFrame(rows)


def per_animal(df, camera, cols, col_key, value):
    """Animals x ``cols``: ``value`` averaged over each animal's sessions (one camera)."""
    w = df[df["camera"] == camera].pivot_table(index=["subject", "session"], columns=col_key,
                                               values=value).reset_index()
    return st.animal_means(w, cols, by_session=False)[cols]


# --------------------------------------------------------------------------------------
# 4. numbers
# --------------------------------------------------------------------------------------
def _paired(a, b):
    d = (a - b).dropna()
    m, p, n = st.wilcoxon_animals(d.values)
    return dict(mean=m, sem=d.sem(), p=p, animals_above_0=f"{int((d > 0).sum())}/{n}")


def numbers_table(res, cameras=CAMERAS):
    """One row per number: section, camera, measure, mean, SEM, p, animals / sessions above 0."""
    rows = []
    clock = res["clock"]
    for cam in cameras:
        c = clock[clock["camera"] == cam]["peak_lag_s"]
        if c.empty:
            continue
        for stat, v in (("count", c.count()), ("mean", c.mean()), ("min", c.min()),
                        ("median", c.median()), ("max", c.max()),
                        (f"n |lag| > {CLOCK_OFF_S} s", int((c.abs() > CLOCK_OFF_S).sum()))):
            rows.append(dict(section="1 clock", camera=cam, measure=f"lick-triggered peak lag (s): {stat}",
                             mean=v))
    for tag, key in (("§8 (any trials)", "outcome_any"), ("§9 d (>= 3 trials)", "outcome_min")):
        for cam in cameras:
            a = outcome_animals(res[key], cam)
            if a.empty:
                continue
            rows.append(dict(section="2 outcome", camera=cam,
                             measure=f"rewarded − unrewarded, ME {OUTCOME_WIN[0]}–{OUTCOME_WIN[1]} s "
                                     f"after choice {tag}",
                             **_paired(a["rewarded"], a["unrewarded"])))
    q_sections = ((res["q_corr"], "predictor", list(PREDICTORS), ("r", "r_null", "r_excess")),
                  (res["q_cv"], "set", list(SETS), ("r2", "r2_null", "r2_excess")))
    for tab, key, cols, measures in q_sections:
        for measure in measures:
            for cam in cameras:
                if tab.empty or (tab["camera"] == cam).sum() == 0:
                    continue
                a = per_animal(tab, cam, cols, key, measure)
                sub = tab[tab["camera"] == cam]
                for c in cols:
                    m, p, n = st.wilcoxon_animals(a[c])
                    v = sub[sub[key] == c][measure]
                    rows.append(dict(section="3 Q_chosen", camera=cam, measure=f"{measure}: {c}",
                                     mean=m, sem=a[c].sem(), p=p,
                                     animals_above_0=f"{int((a[c] > 0).sum())}/{n}",
                                     sessions_above_0=f"{int((v > 0).sum())}/{len(v)}"))
    return pd.DataFrame(rows)


def run(sessions, cameras=CAMERAS, log=None):
    """Sections 1-4 on prepared sessions (:func:`prepare_sessions`). Returns a dict of tidy
    tables (and per-session traces); does no plotting."""
    log = [] if log is None else log
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="Mean of empty slice")
        warnings.filterwarnings("ignore", message="Degrees of freedom <= 0")
        warnings.filterwarnings("ignore", message="Sample size too small")
        warnings.filterwarnings("ignore", message="Exact p-value calculation")
        warnings.filterwarnings("ignore", message="invalid value encountered")
        clock, clock_rec = lick_clock_check(sessions, cameras)
        for cam in cameras:
            c = clock[clock["camera"] == cam]
            _log(log, "clock check: session-cameras; licks", cam, len(c), c["subject"].nunique(),
                 int(c["n_licks"].sum()))
        conds = outcome_conditions()
        for cam in cameras:
            ss = [s for s in sessions if s["me_n"][cam] is not None]
            tr = pd.concat([s["trials"] for s in ss]) if ss else pd.DataFrame(columns=["responded"])
            if ss:
                _log(log, "outcome: trials in sessions with ME", cam, len(ss), np.nan, len(tr))
                _log(log, "  responded", cam, np.nan, np.nan, int(tr["responded"].sum()))
                _log(log, "  dropped: auto water (extra_reward)", cam, np.nan, np.nan,
                     int((tr["responded"] & tr["auto_water"]).sum()))
                for name, fn in conds.items():
                    _log(log, f"  {name}", cam, np.nan, np.nan, int(fn(tr).fillna(False).sum()))
        cue = trial_records(sessions, conds, "goCue_start_time_in_session", CUE_LAGS, cameras)
        choice = trial_records(sessions, conds, "choice_time_in_session", CHOICE_LAGS, cameras)
        for name, rec in (("go cue", cue), ("choice", choice)):
            for (cam, cond), g in rec.groupby(["camera", "cond"]):
                _log(log, f"outcome traces at {name}, {cond} (>= {MIN_TRIALS} trials)", cam,
                     len(g), g["subject"].nunique(), int(g["n"].sum()))
        outcome_any = outcome_window(sessions, conds, cameras, min_trials=1)
        outcome_min = outcome_window(sessions, conds, cameras, min_trials=MIN_TRIALS)
        tables = q_tables(sessions, cameras, log)
        q_corr = q_correlations(tables)
        q_cv_tab = q_cv(tables)
        res = dict(clock=clock, clock_rec=clock_rec, cue=cue, choice=choice,
                   outcome_any=outcome_any, outcome_min=outcome_min, q_corr=q_corr, q_cv=q_cv_tab,
                   q_tables=tables, cameras=tuple(cameras))
        res["numbers"] = numbers_table(res, cameras)
    res["log"] = pd.DataFrame(log)
    return res


# --------------------------------------------------------------------------------------
# plot
# --------------------------------------------------------------------------------------
def _style_ax(ax):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    return ax


def plot_mean_sem(ax, x, arr, color, label=None, show_rows=False, lw=1.6, alpha=0.2,
                  label_n=False):
    """Mean +- SEM across the rows of ``arr`` (animals), NaN-aware."""
    a = np.atleast_2d(np.asarray(arr, float))
    if a.size == 0:
        return
    m, sem, _ = st.mean_sem(a)
    if show_rows:
        for r in a:
            ax.plot(x, r, color=color, lw=0.5, alpha=0.35)
    if label is not None and label_n:
        label = f"{label} (n={a.shape[0]})"
    ax.plot(x, m, color=color, lw=lw, label=label)
    if a.shape[0] > 1:
        ax.fill_between(x, m - sem, m + sem, color=color, alpha=alpha, lw=0)


def _animal_traces(rec):
    if rec.empty:
        return np.empty((0, 0))
    return st.group_means(list(rec["trace"]), list(rec["subject"]))[1]


def plot_clock_traces(ax, res, camera):
    """Lick-triggered ME, mean +- SEM over animals (thin lines: animals)."""
    rec = res["clock_rec"]
    plot_mean_sem(ax, CLOCK_LAGS, _animal_traces(rec[rec["camera"] == camera]), C_ALL, "animals",
                  show_rows=True, label_n=True)
    ax.axvline(0, color=_NEUTRAL, ls="--", lw=0.8)
    ax.set(title=f"{CAM_LABEL[camera]}: lick-triggered ME", xlabel="time from lick (s)",
           ylabel=f"ME ({ME_UNIT})")
    ax.legend(fontsize=7)
    _style_ax(ax)


def plot_clock_hist(ax, res):
    """Peak lag of the lick-triggered ME per session, by camera."""
    clock = res["clock"]
    for cam in res["cameras"]:
        ax.hist(clock.loc[clock["camera"] == cam, "peak_lag_s"], bins=np.arange(-0.3, 0.31, 0.02),
                color=CAM_COLOR[cam], alpha=0.6, label=CAM_LABEL[cam])
    ax.set(xlabel="peak lag per session (s)", ylabel="sessions", title="Lick-triggered peak lag")
    ax.legend(fontsize=7)
    _style_ax(ax)


def plot_aligned(ax, rec, lags, camera, xlabel, conds=("rewarded", "unrewarded"), label_n=True):
    """ME by outcome around an event, mean +- SEM over animals."""
    for name in conds:
        sel = rec[(rec["camera"] == camera) & (rec["cond"] == name)] if not rec.empty else rec
        if sel.empty:
            continue
        plot_mean_sem(ax, lags, _animal_traces(sel), COND_COLOR[name], name, label_n=label_n)
    ax.axvline(0, color=_NEUTRAL, ls="--", lw=0.8)
    ax.set(xlabel=xlabel, ylabel=f"ME ({ME_UNIT})")
    ax.legend(fontsize=7, loc="upper right")
    _style_ax(ax)


def plot_outcome_pairs(ax, res, camera, key="outcome_min", title=None):
    """Per-animal mean ME ``OUTCOME_WIN`` after the choice, rewarded vs unrewarded, joined;
    the title gives the number of mice and the Wilcoxon p of the difference."""
    a = outcome_animals(res[key], camera)
    for _, r in a.iterrows():
        ax.plot([0, 1], [r["rewarded"], r["unrewarded"]], color="0.75", lw=0.8)
    ax.scatter(np.zeros(len(a)), a["rewarded"], color=COND_COLOR["rewarded"], s=22, zorder=3)
    ax.scatter(np.ones(len(a)), a["unrewarded"], color=COND_COLOR["unrewarded"], s=22, zorder=3)
    for i, c in enumerate(("rewarded", "unrewarded")):
        ax.errorbar(i + 0.15, a[c].mean(), a[c].sem(), color="k", fmt="o", ms=4, capsize=2)
    p = _paired(a["rewarded"], a["unrewarded"])["p"]
    ax.set_xticks([0, 1])
    ax.set_xticklabels(["rewarded", "unrewarded"])
    ax.set_xlim(-0.4, 1.4)
    ax.set_ylabel(f"ME ({ME_UNIT}), {OUTCOME_WIN[0]}–{OUTCOME_WIN[1]} s after choice")
    ax.set_title((f"{title}\n" if title else "") + f"{len(a)} mice, Wilcoxon p = {p:.3g}",
                 loc="left", fontsize=9)
    _style_ax(ax)


def plot_q_strip(ax, res, camera, value="r", title=None, seed=0):
    """Per-animal ``value`` per predictor (r, r_null, r_excess) or per predictor set (r2,
    r2_null, r2_excess); bar = mean; stars = Wilcoxon against 0."""
    if value.startswith("r2"):
        tab, key, cols, colors = res["q_cv"], "set", list(SETS), SET_COLOR
    else:
        tab, key, cols, colors = res["q_corr"], "predictor", list(PREDICTORS), PRED_COLOR
    a = per_animal(tab, camera, cols, key, value)
    rng = np.random.default_rng(seed)
    x = np.arange(len(cols))
    for _, row in a.iterrows():
        ax.plot(x, row.values, color="0.8", lw=0.8, zorder=1)
    for k, c in enumerate(cols):
        v = a[c].to_numpy(float)
        ax.scatter(x[k] + (rng.random(len(v)) - 0.5) * 0.15, v, s=18, color=colors[c],
                   zorder=2, edgecolor="none")
        m, p, _ = st.wilcoxon_animals(v)
        ax.plot([x[k] - 0.25, x[k] + 0.25], [m, m], color="k", lw=2, zorder=3)
        ax.text(x[k], 1.02, st.stars(p), transform=ax.get_xaxis_transform(), ha="center", fontsize=8)
    ax.axhline(0, color=_NEUTRAL, lw=0.8, ls=":")
    ax.set_xticks(x)
    ax.set_xticklabels(cols, rotation=30, ha="right")
    ax.set_ylabel({"r": "r with Q_chosen", "r_null": "r, permuted sessions",
                   "r_excess": "r with Q_chosen − permuted",
                   "r2": "cross-validated R² of Q_chosen", "r2_null": "R², permuted sessions",
                   "r2_excess": "cross-validated R² − permuted"}[value])
    if title:
        ax.set_title(title, loc="left", pad=16)
    _style_ax(ax)


def fig_clock(res):
    """Section 1: lick-triggered ME per camera and the peak-lag histogram."""
    cams = res["cameras"]
    fig, axes = plt.subplots(1, len(cams) + 1, figsize=(3.7 * (len(cams) + 1), 3.2))
    for ax, cam in zip(axes[:-1], cams):
        plot_clock_traces(ax, res, cam)
    plot_clock_hist(axes[-1], res)
    fig.tight_layout()
    return fig


def fig_outcome(res):
    """Section 2, both cameras: ME by outcome at the go cue and at the choice, and per animal."""
    cams = res["cameras"]
    fig, axes = plt.subplots(len(cams), 3, figsize=(13, 3.3 * len(cams)), squeeze=False,
                             gridspec_kw=dict(width_ratios=[1, 1, 0.55]))
    for i, cam in enumerate(cams):
        plot_aligned(axes[i, 0], res["cue"], CUE_LAGS, cam, "time from go cue (s)")
        plot_aligned(axes[i, 1], res["choice"], CHOICE_LAGS, cam, "time from choice (s)")
        axes[i, 1].axvspan(*OUTCOME_WIN, color="0.92", lw=0, zorder=0)
        plot_outcome_pairs(axes[i, 2], res, cam, key="outcome_any", title=CAM_LABEL[cam])
        for ax in axes[i, :2]:
            ax.set_title(CAM_LABEL[cam], loc="left", fontsize=9)
    fig.suptitle("ME by outcome (responded trials, no auto water; cut at the next go cue)",
                 x=0.01, ha="left")
    fig.tight_layout()
    return fig


def fig_summary(res, camera="BottomCamera"):
    """The Fig 1 ME panel (men_00 §9 a, c, d): one camera, go cue and choice by outcome,
    and per-mouse ME after the choice."""
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.4), gridspec_kw=dict(width_ratios=[1.5, 1.4, 0.55]))
    plot_aligned(axes[0], res["cue"], CUE_LAGS, camera, "time from go cue (s)", label_n=False)
    axes[0].set_title("a   go cue", loc="left")
    plot_aligned(axes[1], res["choice"], CHOICE_LAGS, camera, "time from choice (s)", label_n=False)
    axes[1].axvspan(*OUTCOME_WIN, color="0.92", lw=0, zorder=0)
    axes[1].set_title("b   choice", loc="left")
    plot_outcome_pairs(axes[2], res, camera, key="outcome_min", title="c   per mouse")
    n = outcome_animals(res["outcome_min"], camera).shape[0]
    fig.suptitle(f"Motion energy against the task, {CAM_LABEL[camera].lower()} ({n} mice)",
                 x=0.01, ha="left")
    fig.tight_layout()
    return fig


def fig_q_corr(res):
    """Section 3: r with Q_chosen and r minus the permuted-session null, per camera."""
    cams = res["cameras"]
    fig, axes = plt.subplots(len(cams), 2, figsize=(10, 4.2 * len(cams)), squeeze=False)
    for i, cam in enumerate(cams):
        for j, value in enumerate(("r", "r_excess")):
            plot_q_strip(axes[i, j], res, cam, value, title=f"{'ab'[j]}   {CAM_LABEL[cam]}")
    fig.suptitle("Correlation with Q_chosen before the outcome (responded trials)", x=0.01, ha="left")
    fig.tight_layout()
    return fig


def fig_q_cv(res):
    """Section 3b: cross-validated R² of Q_chosen and R² minus the permuted-session null."""
    cams = res["cameras"]
    fig, axes = plt.subplots(len(cams), 2, figsize=(11, 4.4 * len(cams)), squeeze=False)
    for i, cam in enumerate(cams):
        for j, value in enumerate(("r2", "r2_excess")):
            plot_q_strip(axes[i, j], res, cam, value, title=f"{'ab'[j]}   {CAM_LABEL[cam]}")
    fig.suptitle(f"Cross-validated prediction of Q_chosen ({N_FOLDS} contiguous blocks; "
                 "responded trials)", x=0.01, ha="left")
    fig.tight_layout()
    return fig


# --------------------------------------------------------------------------------------
# main
# --------------------------------------------------------------------------------------
def _save(fig, fig_dir, name):
    path = os.path.join(fig_dir, f"{name}.pdf")
    fig.savefig(path, bbox_inches="tight")
    fig.savefig(os.path.join(fig_dir, f"{name}.png"), dpi=150, bbox_inches="tight")
    plt.close(fig)
    return path


def main(data_dir, me_root=ME_ROOT, out_dir="/scratch", subjects=None, sessions=None,
         cameras=CAMERAS, fig_name="me_task", cache_dir=None, n_jobs=1, verbose=True):
    """Compute sections 1-4 (with 3b) and write tables and figures to ``<out_dir>/<fig_name>/``.

    ``data_dir`` is an asset root or a list of roots (trial and event tables only);
    ``sessions`` / ``subjects`` restrict the ME table's sessions (e.g. a notebook's list).
    ``n_jobs`` processes read the sessions; ``cache_dir`` caches the loaded sessions.
    Returns the results dict of :func:`run`.
    """
    matplotlib.use("Agg")  # here, not at import, so notebooks keep their own backend
    t_start = time.time()
    fig_dir = os.path.join(out_dir, fig_name)
    os.makedirs(fig_dir, exist_ok=True)
    log = []
    inv = inventory_sessions(data_dir, me_root, cameras, sessions, subjects, log=log)
    if inv.empty:
        print_log(log)
        raise SystemExit("no sessions")
    cache_path = os.path.join(cache_dir, f"{fig_name}_sessions.pkl") if cache_dir else None
    recs = prepare_sessions(load_sessions(inv, me_root, cameras=cameras, cache_path=cache_path,
                                          n_jobs=n_jobs, verbose=verbose))
    t_load = time.time() - t_start
    res = run(recs, cameras, log)
    res["inventory"] = inv
    res["n_mice_by_camera"] = {cam: inv.loc[inv[f"{cam}_used"], "subject"].nunique() for cam in cameras}

    figs = [("clock_check", fig_clock), ("outcome", fig_outcome), ("q_chosen_corr", fig_q_corr),
            ("q_chosen_cv", fig_q_cv)]
    if "BottomCamera" in cameras:
        figs.insert(2, ("summary_bottom", lambda r: fig_summary(r, "BottomCamera")))
    for name, make in figs:
        path = _save(make(res), fig_dir, name)
        if verbose:
            print("saved", path)
    res["numbers"].to_csv(os.path.join(fig_dir, "numbers.csv"), index=False)
    res["log"].to_csv(os.path.join(fig_dir, "counts.csv"), index=False)
    res["clock"].to_csv(os.path.join(fig_dir, "clock_by_session.csv"), index=False)
    pd.concat([res["outcome_any"].assign(rule="any trials"),
               res["outcome_min"].assign(rule=f">= {MIN_TRIALS} trials")]).to_csv(
        os.path.join(fig_dir, "outcome_by_session.csv"), index=False)
    res["q_corr"].to_csv(os.path.join(fig_dir, "q_corr_by_session.csv"), index=False)
    res["q_cv"].to_csv(os.path.join(fig_dir, "q_cv_by_session.csv"), index=False)
    inv.drop(columns=["path"]).to_csv(os.path.join(fig_dir, "sessions.csv"), index=False)
    coverage(inv, cameras).to_csv(os.path.join(fig_dir, "coverage_by_mouse.csv"))
    res["times"] = dict(load_s=t_load, total_s=time.time() - t_start)
    if verbose:
        print_log(log)
        with pd.option_context("display.width", 200, "display.max_colwidth", 80):
            print(res["numbers"].to_string(float_format=lambda v: f"{v:.4g}"))
        print(f"load {t_load:.0f} s, total {res['times']['total_s']:.0f} s")
    return res


# --------------------------------------------------------------------------------------
# script entry point
#
# Usage. Run from ``code/`` (here ``code/dane/``); as a module, because the file uses
# absolute imports of ``shared`` that break if it is run by path.
#
# From the command line:
#
#     python -m analysis.me_task --data-dir /data/DANE_bilateral/
#     python -m analysis.me_task --data-dir /data/DANE_bilateral/ --subjects 800886 818586
#     python -m analysis.me_task --data-dir /data/DANE_bilateral/ --cameras BottomCamera
#     python -m analysis.me_task --data-dir ROOT_A ROOT_B --me-root PATH --out-dir OUT --n-jobs 6
#     python -m analysis.me_task --data-dir /data/DANE_3channels_curated \
#         --sessions-file men00_sessions.csv --fig-name me_task_men00_3ch   # the notebooks' sessions
#
# From Python or a notebook:
#
#     from analysis import me_task as mt
#     mt.main("/data/DANE_bilateral/")                               # all sessions with ME
#     mt.main("/data/DANE_bilateral/", subjects=["800886"])          # a subset
#     res = mt.run(mt.prepare_sessions(mt.load_sessions(mt.inventory_sessions(root))))
#
# ``data_dir`` is one or more asset roots holding ``<subject>/<ses_idx>/df_trials.parquet``
# and ``df_events.parquet`` (no photometry is read; the first root holding a session wins).
# ``subjects`` is a list of subject ids (default: every session in the ME table that has trial
# tables); ``sessions`` / ``--sessions-file`` (CSV with a ``ses_idx`` column) restricts to a
# session list. ``cameras`` is any of BottomCamera, SideCameraRight (default both; the Fig 1
# summary is the bottom camera). ``me_root`` is the ME table folder (default
# /data/fip_motion_energy_aligned). Outputs go to ``<out_dir>/<fig_name>/`` (default
# /scratch/me_task/): clock_check, outcome, summary_bottom, q_chosen_corr, q_chosen_cv (PDF +
# PNG at dpi 150); numbers.csv, counts.csv (n at every step), clock_by_session.csv,
# outcome_by_session.csv, q_corr_by_session.csv, q_cv_by_session.csv, sessions.csv. ``--cache-dir`` caches the
# loaded sessions; ``--n-jobs`` reads sessions in parallel.
#
# Importing this module (e.g. from a notebook) defines functions only; nothing below runs.
# --------------------------------------------------------------------------------------
if __name__ == "__main__":
    p = argparse.ArgumentParser(description=main.__doc__.split("\n")[0])
    p.add_argument("--data-dir", required=True, nargs="+", help="asset root(s) with trial tables")
    p.add_argument("--me-root", default=ME_ROOT)
    p.add_argument("--out-dir", default="/scratch")
    p.add_argument("--subjects", nargs="+", help="subject ids; default is all")
    p.add_argument("--sessions-file", default=None, help="CSV with a ses_idx column")
    p.add_argument("--cameras", nargs="+", default=list(CAMERAS), choices=list(CAMERAS))
    p.add_argument("--fig-name", default="me_task")
    p.add_argument("--cache-dir", default=None)
    p.add_argument("--n-jobs", type=int, default=1)
    a = p.parse_args()
    ses = None if a.sessions_file is None else pd.read_csv(a.sessions_file)["ses_idx"].tolist()
    main(a.data_dir if len(a.data_dir) > 1 else a.data_dir[0], a.me_root, a.out_dir, a.subjects,
         ses, tuple(a.cameras), a.fig_name, a.cache_dir, a.n_jobs)
