"""
Do DA and NE before the go cue track how fast the mouse responds on that trial, and does
reward history reach RT through them?

Moved from ``fip_19_readiness.ipynb`` (``kinematics_analysis``; the FIP version of analysis
A3 of ``docs/readiness_vigor_plan.md``), all sections, plus the plan's two controls (M-12):

=============================================  =================================================
notebook                                       here
=============================================  =================================================
§2 data and trial types (cell 7)               :func:`session_trials`, :func:`build_tables`
                                               (``counts``, ``trials``, ``site_trials``)
§3 lick RT and ME-onset latency (cell 9)       :func:`readiness_measures`, :func:`plot_rt_hist`,
                                               :func:`plot_me_latency_hist`,
                                               :func:`plot_rt_me_latency`
§4 pre-cue level vs RT, detrended (cell 11)    :func:`coupling`, :func:`summarize`
                                               (``pre_rt``, ``pre_rt_summary``,
                                               ``pre_rt_sign_counts``), :func:`plot_precue_vs_rt`
§4 strip plot (cell 12)                        :func:`plot_precue_vs_rt`; its jitter draws are
                                               taken from the generator in :func:`run` so §6's
                                               null equals the notebook's
§5 τ scan (cell 14)                            :func:`tau_scan` (``tau_profile``, ``best_tau``),
                                               :func:`plot_tau`
§5 mediation (cells 15-16)                     :func:`mediation`, :func:`mediation_summary`,
                                               :func:`plot_mediation`
§6 cue response by RT (cell 18)                :func:`cue_traces`, :func:`plot_cue_traces`
§6 cue response vs RT (cell 19)                ``cue_rt``, ``cue_rt_summary``
§6 RT ~ pre + cue response (cell 20)           :func:`tonic_phasic` (``tonic_phasic_summary``)
§7 numbers (cell 22)                           ``numbers`` (the summaries in one table)
=============================================  =================================================

Added (M-12 step 2; kept out of the notebook comparison, the port's numbers are unchanged):

* **Pre-cue ME** (bottom camera, ``floor_sd`` scale, mean over ``BASELINE_WIN`` before the go
  cue) as a covariate of the pre-cue level -> RT relation and of the mediation.
* **Time since the previous outcome** (go cue minus the last outcome before it, log s) as a
  covariate: the go cue comes >= 5 s after the previous outcome and DA's unrewarded offset
  lasts >= 4 s, so the pre-cue level may carry the previous outcome's tail.

  Both are detrended like the pre-cue level and RT, then partialled out by least squares
  (:func:`control_coupling`, :func:`control_mediation`); the coupling null uses its own
  generator (``CONTROL_SEED``). Every covariate set is fit on the same trials (those with all
  covariates of its subset), and the no-covariate fit on that subset is reported next to it,
  so a change from the port's numbers that comes from the subset is visible.

Definitions (fip_19)
--------------------
**Readiness** = first-lick RT (``response_time`` of ``df_trials``, choice time - go cue; the
lickometer registers spout contact). Second measure: latency of the first bottom-camera ME
onset after the go cue (within ``ME_LAT_MAX_S``; ME onsets on the 100 Hz z-scored trace,
:func:`shared.motion_energy.me_onsets`). **Pre-cue level** = mean of the z-scored dF/F from -1
to 0 s before the go cue (:func:`shared.task_model.trial_measures`).

**Trial types** (:func:`trial_outcomes`, ``readiness_vigor.trial_outcomes``): responded =
``animal_response`` in {0, 1}; rewarded = ``earned_reward``; ``reward_before_choice`` rebuilt
as reward time < choice time without an extra reward. Trials with an extra reward or a reward
before the choice, and the trial after them, are left out; so are trials after the engaged part
of the session (:func:`engaged_through`: the last full 20-trial window with >= 50% responses)
and RT < ``RT_FLOOR_S``. A session (or, under the site rule, a session x site) needs
``MIN_TRIALS`` included trials.

**Statistics.** Per session, both series minus their ``DETREND_WIN``-trial running median;
Spearman r against ``N_SHIFT`` circular shifts of the readiness series (>= ``MIN_SHIFT``
trials; :func:`shared.signal.rank_corr_shift_null`). Session -> site -> animal means
(an animal's sites averaged within region); Wilcoxon signed-rank on animal means.

Selection
---------
``"sites"`` (default, the plan's spec): the site rule per signal. A site is one (animal, FIP
channel) with >= ``cfg.MIN_SESSIONS`` sessions (every session with the channel counts; ME is
not required, sessions without a usable bottom camera have no ME-onset latency and no ME
covariate). Each site is analysed on its own: the signal step of the trial filter is that
site's pre-cue level. Regions: latNAcc and medNAcc (DA), PL (NE).

``"pairs"``: fip_19's selection (:func:`shared.pairs.pair_filter`: same-side latNAcc DA + PL
NE, one side per animal, >= 3 sessions; ME not required). The signal step requires both
pre-cue levels, as the notebook does. With ``window=NOTEBOOK_WINDOW`` this reproduces fip_19.

Sessions with a poor behavioural-model fit
------------------------------------------
Matt (2026-12-07): sessions flagged ``poor_model_fit`` in the asset's ``df_sess_<subject>.csv``
are dropped from analyses that use model latents (Q, RPE, value). No section of fip_19 uses a
model latent (the reward history is the exponentially weighted *earned reward*, the mediation's
other reward term the previous trial's outcome), so with the default scope ``"model"`` the
option changes nothing here; it is logged. ``poor_fit_scope="all"`` drops the flagged sessions
from every section (a sensitivity check); ``drop_poor_model_fit=False`` keeps them.

Averaging unit
--------------
fip_19's: trial-level relations are fit within a session; session values are averaged within
animal and tested across animals. Under the site rule an animal can have two sites of a
region (latNAcc L and R): sessions are averaged within site first, then the animal's sites,
so every animal weighs the same. Session counts ("coupled sessions") count session x site.

Random draws
------------
One generator (``SEED``) in the notebook's order: §4's shift nulls (set, region, readiness
measure, then sessions in (subject, session, site) order), §4's plot jitter (one uniform draw
per animal and panel group), §6's shift nulls. Step 2 draws from its own generator.
"""

import argparse
import os
import time
import warnings

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

from shared import config as cfg
from shared import fip_sessions as fsn
from shared import signal as su
from shared import stats as st
from shared import style as sty
from shared import task_model as tm
from shared.motion_energy import me_sessions
from shared.pairs import pair_filter
from shared.selection import session_table_from_asset
from shared.sites import select_sites_with_me

__all__ = [
    "FS", "CAMERA", "ME_NORM", "ONSET_FS", "MIN_SESSIONS_PER_ANIMAL", "RT_FLOOR_S",
    "ENGAGE_WINDOW", "ENGAGE_MIN_RATE", "ME_LAT_MAX_S", "MIN_TRIALS", "BASELINE_WIN",
    "LATENCY_WIN", "CUE_WIN", "SLOW_RT_S", "DETREND_WIN", "N_SHIFT", "MIN_SHIFT", "TAUS",
    "SEED", "CONTROL_SEED", "POOR_FIT_SCOPES", "Z_WINDOW", "NOTEBOOK_WINDOW", "ME_ROOT", "SELECTIONS", "REGIONS",
    "READY", "COVARIATES", "CONTROL_SUBSETS",
    "trial_outcomes", "engaged_through", "reward_history", "poor_model_fit_sessions",
    "drop_poor_fit", "select_pairs", "select_sites",
    "load", "session_trials", "build_tables", "readiness_measures", "coupling", "summarize",
    "tau_scan", "mediation", "mediation_summary", "cue_traces", "tonic_phasic",
    "control_coupling", "control_mediation", "covariate_relations", "numbers_table", "run",
    "plot_rt_hist", "plot_me_latency_hist", "plot_rt_me_latency", "plot_precue_vs_rt",
    "plot_tau", "plot_mediation", "plot_cue_traces", "plot_controls", "main",
]

# --------------------------------------------------------------------------------------
# Per-figure choices (fip_19's setup cell)
# --------------------------------------------------------------------------------------
#: grid rate, Hz
FS = 20.0
#: ME camera, scale (step 2's covariate) and the grid ME onsets are detected on, Hz
CAMERA = "BottomCamera"
ME_NORM = "floor_sd"
ONSET_FS = 100.0
#: pair rule: an animal needs this many same-side pair sessions
MIN_SESSIONS_PER_ANIMAL = 3
#: RT floor, s (kin_09's; contact RTs start at ~85 ms, so it removes almost nothing)
RT_FLOOR_S = 0.030
#: engaged part of a session: last full window of this many trials with >= this response rate
ENGAGE_WINDOW, ENGAGE_MIN_RATE = 20, 0.5
#: ME onset after the go cue counted within the 1 s response window, s
ME_LAT_MAX_S = 1.0
#: included trials a session (site x session under the site rule) needs
MIN_TRIALS = 50
#: windows, s from the go cue: pre-cue level; peak search; early cue response
BASELINE_WIN = (-1.0, 0.0)
LATENCY_WIN = (0.0, 1.5)
CUE_WIN = (0.0, 0.3)
#: slow trials: RT above this, s (the early window ends before spout contact)
SLOW_RT_S = 0.3
#: running-median detrend window, trials; shift null: shifts and smallest shift, trials
DETREND_WIN = 50
N_SHIFT, MIN_SHIFT = 500, 20
#: reward-history time constants scanned, trials
TAUS = [0.5, 0.75, 1, 1.5, 2, 3, 4, 6, 8, 12, 16, 24, 32]
#: seeds: the port's one generator, and step 2's
SEED = 0
CONTROL_SEED = 1
#: z-score window and grid (``shared.fip_sessions``); fip_19's grid for checks
Z_WINDOW = "stored"
NOTEBOOK_WINDOW = (5.0, 10.0)
#: ME table on Code Ocean
ME_ROOT = "/data/fip_motion_energy_aligned"
SELECTIONS = ("sites", "pairs")
#: which sections drop ``poor_model_fit`` sessions: those using model latents (none here), or all
POOR_FIT_SCOPES = ("model", "all")

#: regions analysed, DA first (the notebook's draw order: DA, then NE)
REGIONS = ("latNAcc", "medNAcc", "PL")
#: the notebook's signal name of each region
SIG_OF = {"latNAcc": "da", "medNAcc": "da", "PL": "ne"}
#: readiness measures (§4)
READY = {"log_rt": "log lick RT", "log_me_lat": "log ME-onset latency"}
#: §4 trial sets and §6 trial sets (labels as the notebook)
SET_ALL, SET_NO_ME = "all trials", "no ME onset −1–0 s"
SET_SLOW = f"RT > {SLOW_RT_S} s"
#: step 2: covariates (column -> label) and the covariate sets fit in each subset
COVARIATES = {"me_pre": "pre-cue ME", "log_since_outcome": "log time since last outcome"}
CONTROL_SUBSETS = {
    "all sessions": ("log_since_outcome",),
    "sessions with ME": ("me_pre", "log_since_outcome"),
}

_NEUTRAL = "#666666"
NULL_COLOR = "#9b9b9b"
ME_COLOR = "#CC79A7"     # Okabe-Ito reddish purple (ME is not in shared.style yet, S-8)
REGION_COLOR = {r: sty.region_color[r] for r in REGIONS}


def zs(x):
    """z-score with the population SD (the notebook's ``zs``)."""
    x = np.asarray(x, float)
    return (x - np.mean(x)) / np.std(x)


# --------------------------------------------------------------------------------------
# trial types (readiness_vigor's functions, copied unchanged; fip_19/kin_09's rules)
# --------------------------------------------------------------------------------------
def _flag(series):
    """Nullable boolean column -> plain bool, NA as False."""
    return series.astype("boolean").fillna(False).astype(bool)


def trial_outcomes(trials):
    """One row per trial of a session (``readiness_vigor.trial_outcomes``).

    Indexed by ``trial`` (sorted): ``go_cue_time``, ``responded``, ``rewarded`` (earned),
    ``extra_reward``, ``reward_before_choice``, ``choice``, ``switch``, ``outcome_unusable``
    (extra reward or reward before choice), ``after_unusable`` and ``outcome_block``.
    """
    t = trials if "trial" in trials.columns else trials.rename_axis("trial").reset_index()
    t = t.sort_values("trial")
    responded = t["animal_response"].isin([0, 1]).to_numpy()
    out = pd.DataFrame({
        "go_cue_time": t["goCue_start_time_in_session"].to_numpy(float),
        "responded": responded,
        "rewarded": _flag(t["earned_reward"]).to_numpy() & responded,
        "extra_reward": _flag(t["extra_reward"]).to_numpy(),
        "reward_before_choice": (_flag(t["reward_before_choice"]).to_numpy()
                                 if "reward_before_choice" in t else False),
    }, index=pd.Index(t["trial"].astype(int).to_numpy(), name="trial"))
    choice = t["animal_response"].where(t["animal_response"].isin([0, 1])).to_numpy()
    last_choice = pd.Series(choice).ffill().shift(1).to_numpy()
    out["choice"] = choice
    out["switch"] = pd.array(np.where(np.isfinite(choice) & np.isfinite(last_choice),
                                      choice != last_choice, pd.NA), dtype="boolean")
    out["outcome_unusable"] = out["extra_reward"] | out["reward_before_choice"]
    out["after_unusable"] = out["outcome_unusable"].shift(1, fill_value=False).astype(bool)
    out["outcome_block"] = out["outcome_unusable"].cumsum().to_numpy()
    return out


def engaged_through(responded, window=ENGAGE_WINDOW, min_rate=ENGAGE_MIN_RATE):
    """Position of the last trial of a session's engaged part: the end of the last full
    ``window``-trial window with response rate >= ``min_rate``; -1 when there is none."""
    r = pd.Series(np.asarray(responded, float)).rolling(window, min_periods=window).mean()
    ok = np.flatnonzero(r.to_numpy() >= min_rate)
    return int(ok[-1]) if len(ok) else -1


def reward_history(table, tau, ignore_weight=0.05):
    """Exponentially weighted earned reward over the trials before each trial.

    ``h[n] = sum_k (1 - a) a^(k-1) rewarded[n-k]``, ``a = exp(-1/tau)``. NaN where the history
    reaches an unusable outcome at a lag whose weight is >= ``ignore_weight`` of lag 1's.
    ``table`` holds ``session, trial, rewarded, outcome_unusable``; aligned to its index.
    """
    a = np.exp(-1.0 / tau)
    reach = max(1, int(np.ceil(np.log(ignore_weight) / np.log(a)))) if a > 0 else 1
    out = pd.Series(np.nan, index=table.index)
    for _, g in table.sort_values(["session", "trial"]).groupby("session"):
        rew = g["rewarded"].astype(float).to_numpy()
        bad = g["outcome_unusable"].to_numpy(bool)
        h = np.zeros(len(g))
        acc = 0.0
        for i in range(len(g)):
            h[i] = acc
            acc = a * acc + (1 - a) * (0.0 if bad[i] else rew[i])
        recent_bad = pd.Series(bad.astype(float)).rolling(reach, min_periods=1).max().shift(1, fill_value=0)
        h[recent_bad.to_numpy() > 0] = np.nan
        out.loc[g.index] = h
    return out


# --------------------------------------------------------------------------------------
# selection and loading
# --------------------------------------------------------------------------------------
def _roots(data_dir):
    return [data_dir] if isinstance(data_dir, (str, os.PathLike)) else list(data_dir)


def print_log(log):
    print(pd.DataFrame(log, columns=["step", "N", "animals"]).to_string(index=False))


def poor_model_fit_sessions(data_dir):
    """Sessions (``ses_idx``) flagged ``poor_model_fit`` in the asset's
    ``df_sess_<subject>.csv`` files (rows repeat; unique sessions returned)."""
    import glob
    flagged = set()
    for root in _roots(data_dir):
        for f in sorted(glob.glob(os.path.join(root, "df_sess_*.csv"))):
            d = pd.read_csv(f, usecols=lambda c: c in ("ses_idx", "poor_model_fit"))
            if "poor_model_fit" in d:
                flagged |= set(d.loc[d["poor_model_fit"].astype(str).str.lower() == "true", "ses_idx"])
    return sorted(flagged)


def drop_poor_fit(recs, flagged, scope="model", log=None):
    """Apply the ``poor_model_fit`` rule to the loaded records. ``scope="model"`` drops
    nothing here (no section uses model latents) and logs the flagged sessions; ``"all"``
    drops them from every section. Logs n sessions / animals before and after."""
    log = [] if log is None else log
    if scope not in POOR_FIT_SCOPES:
        raise ValueError(f"scope must be one of {POOR_FIT_SCOPES}")
    flagged = set(flagged)
    hit = [r for r in recs if r["ses_idx"] in flagged]
    log.append((f"poor_model_fit sessions among those read: {', '.join(r['ses_idx'] for r in hit) or 'none'}",
                len(hit), len({r["subject_id"] for r in hit})))
    if scope == "all":
        recs = [r for r in recs if r["ses_idx"] not in flagged]
        log.append(("after dropping poor_model_fit sessions (scope: all sections)", len(recs),
                    len({r["subject_id"] for r in recs})))
    else:
        log.append(("poor_model_fit: no section uses model latents, nothing dropped", len(recs),
                    len({r["subject_id"] for r in recs})))
    return recs


def select_pairs(table, subjects=None, min_sessions=MIN_SESSIONS_PER_ANIMAL, log=None):
    """fip_19's selection: the pair rule (ME not required).

    Returns ``(sites, load_rows, chans)``: kept sites (one latNAcc and one PL per animal), the
    session x channel rows to read, ``{ses_idx: [DA channel, NE channel]}``.
    """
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
    rows = pd.concat([kept[["ses_idx", "subject_id"]].assign(channel=kept[c]) for c in ("da", "ne")],
                     ignore_index=True)
    sites = (rows.assign(region=rows["channel"].map(cfg.region_of),
                         site=[cfg.site_id(s, c) for s, c in zip(rows["subject_id"], rows["channel"])])
             .groupby(["site", "subject_id", "channel", "region"])["ses_idx"].nunique()
             .reset_index(name="n_sessions"))
    chans = {s: [d, n] for s, d, n in zip(kept["ses_idx"], kept["da"], kept["ne"])}
    return sites, rows[["ses_idx", "subject_id", "channel"]], chans


def select_sites(table, me_ok, subjects=None, min_sessions=None, log=None):
    """The site rule per signal (:func:`shared.sites.select_sites_with_me` with
    ``need_me=False``: every session with the channel counts). Returns
    ``(sites, load_rows, chans)``."""
    return select_sites_with_me(table, me_ok, subjects, min_sessions, need_me=False,
                                regions=list(REGIONS), log=log)


def _load_chunk(args):
    rows, roots, window, me_root, cache = args
    return fsn.load_sessions(rows, roots, fs=FS, window=window, me_root=me_root, camera=CAMERA,
                             me_norm=ME_NORM, onset_fs=ONSET_FS, cache_path=cache, verbose=False)


def load(load_rows, data_dir, me_root=ME_ROOT, window=Z_WINDOW, n_jobs=1, log=None,
         verbose=True, cache_dir=None):
    """Read the selected sessions with bottom-camera ME and ME onsets where usable (not
    required). Records sorted by subject, then session. ``n_jobs`` reads in parallel;
    ``cache_dir`` caches each reader's sessions (:func:`shared.fip_sessions.load_sessions`)."""
    log = [] if log is None else log
    roots = _roots(data_dir)
    if n_jobs > 1:
        from concurrent.futures import ProcessPoolExecutor
        ses = sorted(load_rows["ses_idx"].unique())
        chunks = [load_rows[load_rows["ses_idx"].isin(ses[i::n_jobs])] for i in range(n_jobs)]
        with ProcessPoolExecutor(n_jobs) as ex:
            recs = [r for part in ex.map(_load_chunk, [
                (c, roots, window, me_root,
                 os.path.join(cache_dir, f"precue_state_{n_jobs}_{i}.pkl") if cache_dir else None)
                for i, c in enumerate(chunks) if len(c)]) for r in part]
    else:
        recs = _load_chunk((load_rows, roots, window, me_root,
                            os.path.join(cache_dir, "precue_state_1_0.pkl") if cache_dir else None))
    recs.sort(key=lambda r: (str(r["subject_id"]), r["ses_idx"]))
    log.append(("sessions read", len(recs), len({r["subject_id"] for r in recs})))
    me = [r for r in recs if r["me_status"] == "ok"]
    log.append(("  with usable bottom-camera ME (ME latency, step-2 ME covariate)", len(me),
                len({r["subject_id"] for r in me})))
    if verbose:
        print_log(log)
    return recs


# --------------------------------------------------------------------------------------
# per-trial tables (§2)
# --------------------------------------------------------------------------------------
def session_trials(rec, channels):
    """One session: ``(trials, signals)``.

    ``trials``: one row per trial, fip_19's ``session_trials`` columns that do not depend on a
    signal (outcomes, ``rt``, ``log_rt``, ``me_lat``, ``me_before``, ``lick_before``,
    ``engaged``, ``has_me``) plus step 2's ``me_pre`` (bottom-camera ME, ``ME_NORM``, mean
    over ``BASELINE_WIN``), ``since_outcome`` (go cue - the last outcome before it, s) and
    ``log_since_outcome``. ``signals``: one row per trial x channel with ``pre``, ``peak``,
    ``lat``, ``cue`` (fip_19's ``{sig}_pre`` ...).
    """
    raw = pd.read_parquet(os.path.join(rec["path"], "df_trials.parquet"))
    raw["reward_before_choice"] = ((raw["reward_time_in_session"] < raw["choice_time_in_session"])
                                   & ~raw["extra_reward"].astype(bool))
    assert raw["trial"].is_monotonic_increasing and \
        (raw["trial"].to_numpy() == rec["trials"]["trial"].to_numpy()).all()
    out = trial_outcomes(raw).reset_index()
    cue = out["go_cue_time"].to_numpy()
    t0 = rec["t0"]
    sig_rows = []
    for ch in channels:
        pair = tm.as_pair(rec, {"da": ch, "ne": ch})
        meas = tm.trial_measures(pair, {}, BASELINE_WIN, LATENCY_WIN)
        z = su.zscore(pair["da"])
        pre = meas["da_pre"].to_numpy()
        sig_rows.append(pd.DataFrame(dict(
            trial=out["trial"].to_numpy(), channel=ch, region=cfg.region_of(ch),
            site=cfg.site_id(rec["subject_id"], ch), pre=pre,
            peak=meas["da_peak"].to_numpy(), lat=meas["da_lat"].to_numpy(),
            cue=su.window_mean_grid(z, t0, FS, cue, *CUE_WIN) - pre)))
    out["rt"] = np.where(out["responded"], raw["response_time"].to_numpy(float), np.nan)
    out["log_rt"] = np.log(out["rt"].where(out["rt"] > 0))
    has_me = rec["me_status"] == "ok"
    if has_me:
        on = np.sort(np.asarray(rec["me_onsets"]))
        i = np.searchsorted(on, cue, side="right")
        nxt = np.where(i < len(on), on[np.minimum(i, len(on) - 1)] - cue, np.nan)
        out["me_lat"] = np.where(nxt <= ME_LAT_MAX_S, nxt, np.nan)
        out["me_before"] = (np.searchsorted(on, cue, side="left")
                            - np.searchsorted(on, cue + BASELINE_WIN[0], side="left")) > 0
    else:
        out["me_lat"], out["me_before"] = np.nan, False
    out["log_me_lat"] = np.log(out["me_lat"])
    lk = rec["licks"]
    out["lick_before"] = (np.searchsorted(lk, cue, side="left")
                          - np.searchsorted(lk, cue + BASELINE_WIN[0], side="left")) > 0
    last = engaged_through(out["responded"].to_numpy(), ENGAGE_WINDOW, ENGAGE_MIN_RATE)
    out["engaged"] = np.arange(len(out)) <= last
    out["subject"], out["session"] = str(rec["subject_id"]), rec["ses_idx"]
    out["has_me"] = has_me
    # step 2 covariates (not in fip_19)
    out["me_pre"] = (su.window_mean_grid(np.asarray(rec["me"], float), t0, FS, cue, *BASELINE_WIN)
                     if has_me else np.nan)
    outcome_t = np.where(out["responded"], raw["reward_outcome_time_in_session"].to_numpy(float),
                         np.nan)
    last_outcome = pd.Series(outcome_t).ffill().shift(1).to_numpy()
    out["since_outcome"] = cue - last_outcome
    out["log_since_outcome"] = np.log(np.where(out["since_outcome"] > 0, out["since_outcome"], np.nan))
    out["prev_responded"] = np.r_[False, out["responded"].to_numpy()[:-1]]
    sig = pd.concat(sig_rows, ignore_index=True)
    sig.insert(0, "session", rec["ses_idx"])
    sig.insert(0, "subject", str(rec["subject_id"]))
    return out, sig


def build_tables(recs, chans, joint=False):
    """All sessions' trial tables with fip_19's inclusion.

    ``joint`` (pair rule): the signal step requires every channel of the session (the
    notebook's "pre-cue DA and NE"); otherwise each site's own pre-cue level.

    Returns ``(trials, site_trials, counts)``. ``trials['include']`` is the session-level
    inclusion (behaviour; with ``joint`` also both signals), and the per-site
    ``site_trials['include']``; each needs ``MIN_TRIALS`` per session (session x site).
    ``site_trials`` carries the trial columns the analyses read.
    """
    parts = [session_trials(r, chans[r["ses_idx"]]) for r in recs]
    table = pd.concat([p[0] for p in parts], ignore_index=True)
    sig = pd.concat([p[1] for p in parts], ignore_index=True)
    pre_wide = sig.pivot_table(index=["session", "trial"], columns="channel", values="pre",
                               aggfunc="first", dropna=False)
    key = pd.MultiIndex.from_arrays([table["session"], table["trial"]])
    all_pre = pre_wide.reindex(key).notna()
    # a session's own channels only (other sessions' channels are absent, not NaN)
    joint_ok = np.array([all_pre.iloc[i][chans[s]].all()
                         for i, s in enumerate(table["session"])]) if joint else None

    steps = [("all trials", np.ones(len(table), bool)),
             ("responded", table["responded"].to_numpy()),
             ("outcome usable", ~table["outcome_unusable"].to_numpy()),
             ("previous outcome usable", ~table["after_unusable"].to_numpy()),
             ("engaged", table["engaged"].to_numpy()),
             (f"RT ≥ {RT_FLOOR_S * 1e3:.0f} ms", (table["rt"] >= RT_FLOOR_S).to_numpy())]
    if joint:
        steps.append(("pre-cue DA and NE", joint_ok))
    keep = np.ones(len(table), bool)
    rows = []
    for name, m in steps:
        keep &= m
        rows.append({"step": name, "trials": int(keep.sum()),
                     "sessions": table.loc[keep, "session"].nunique(),
                     "animals": table.loc[keep, "subject"].nunique()})
    beh = keep.copy()
    table["include"] = keep
    n_ok = table[table["include"]].groupby("session").size()
    table.loc[~table["session"].isin(n_ok.index[n_ok >= MIN_TRIALS]), "include"] = False
    rows.append({"step": f"session ≥ {MIN_TRIALS} trials", "trials": int(table["include"].sum()),
                 "sessions": table.loc[table["include"], "session"].nunique(),
                 "animals": table.loc[table["include"], "subject"].nunique()})

    cols = ["session", "trial", "go_cue_time", "responded", "rewarded", "rt", "log_rt", "me_lat",
            "log_me_lat", "me_before", "has_me", "me_pre", "since_outcome", "log_since_outcome",
            "prev_responded"]
    site = sig.merge(table[cols].assign(_beh=beh), on=["session", "trial"], how="left",
                     validate="many_to_one")
    ok = site["_beh"].to_numpy() & site["pre"].notna().to_numpy()
    site["include"] = ok
    n_site = site[site["include"]].groupby(["session", "site"]).size()
    good = set(n_site.index[n_site >= MIN_TRIALS])
    site["include"] = site["include"].to_numpy() & np.array(
        [(s, t) in good for s, t in zip(site["session"], site["site"])], bool)
    site = site.drop(columns="_beh")
    for region in REGIONS:
        g = site[(site["region"] == region)]
        if g.empty:
            continue
        gi = g[g["include"]]
        rows.append({"step": f"{region}: pre-cue level, session x site ≥ {MIN_TRIALS} trials",
                     "trials": len(gi), "sessions": gi["session"].nunique(),
                     "animals": gi["subject"].nunique(), "sites": gi["site"].nunique()})
    counts = pd.DataFrame(rows, columns=["step", "trials", "sessions", "animals", "sites"])
    return table, site, counts


# --------------------------------------------------------------------------------------
# §3 readiness measures
# --------------------------------------------------------------------------------------
def readiness_measures(inc):
    """§3 on the included trials: RT and ME-onset latency numbers, and per animal the Spearman
    r of log RT and log ME latency (sessions with >= ``MIN_TRIALS`` pairs) and the median lick
    RT - ME latency. Returns ``(numbers, animals)``."""
    me_inc = inc[inc["has_me"]]
    r_lat = []
    for (subject, session), g in me_inc.groupby(["subject", "session"]):
        d = g[["log_rt", "log_me_lat"]].dropna()
        if len(d) >= MIN_TRIALS:
            r_lat.append({"subject": subject, "r": stats.spearmanr(d["log_rt"], d["log_me_lat"])[0],
                          "lead": float(np.nanmedian(g["rt"] - g["me_lat"]))})
    r_lat = (pd.DataFrame(r_lat, columns=["subject", "r", "lead"]).groupby("subject").mean())
    nums = {
        "included trials": len(inc), "included sessions": inc["session"].nunique(),
        "included animals": inc["subject"].nunique(),
        "lick RT median (s)": inc["rt"].median(), "lick RT q25 (s)": inc["rt"].quantile(.25),
        "lick RT q75 (s)": inc["rt"].quantile(.75),
        f"fraction RT > {SLOW_RT_S} s": (inc["rt"] > SLOW_RT_S).mean(),
        "rewarded fraction": inc["rewarded"].mean(),
        "ME sessions (included)": me_inc["session"].nunique(),
        f"fraction with ME onset within {ME_LAT_MAX_S} s (ME sessions)": me_inc["me_lat"].notna().mean(),
        "fraction with ME onset −1–0 s (ME sessions)": me_inc["me_before"].astype(bool).mean(),
        "log RT × log ME latency r, animal mean": r_lat["r"].mean(),
        "log RT × log ME latency r, animal min": r_lat["r"].min(),
        "log RT × log ME latency r, animal max": r_lat["r"].max(),
        "ME onset after first lick, median over animals (s)": -r_lat["lead"].median(),
        "animals with ME latency r": len(r_lat),
    }
    return pd.Series(nums, name="value").to_frame(), r_lat


# --------------------------------------------------------------------------------------
# §4 / §6 coupling
# --------------------------------------------------------------------------------------
def coupling(df, x, y, label, rng):
    """Detrended Spearman r of ``x`` and ``y`` per session x site, with the circular-shift p
    (fip_19's ``coupling``). Sessions in (subject, session, site) order."""
    rows = []
    for (subject, session, site), g in df.sort_values("trial").groupby(["subject", "session", "site"]):
        d = g[[x, y]].dropna()
        if len(d) < MIN_TRIALS:
            continue
        a = su.running_median_detrend(d[x], DETREND_WIN)
        b = su.running_median_detrend(d[y], DETREND_WIN)
        ok = np.isfinite(a) & np.isfinite(b)
        r, p, _ = su.rank_corr_shift_null(a[ok], b[ok], N_SHIFT, MIN_SHIFT, rng)
        rows.append({"subject": subject, "session": session, "site": site,
                     "region": g["region"].iloc[0], "set": label, "x": x, "y": y,
                     "r": r, "p": p, "n": int(ok.sum())})
    return rows


def _animal_means(df, keys, cols):
    """Session rows -> site means -> animal means within region (keys + region + subject)."""
    site = df.groupby(list(keys) + ["region", "subject", "site"])[list(cols)].mean()
    return site.groupby(level=list(keys) + ["region", "subject"]).mean()


def summarize(res, keys):
    """fip_19's ``summarize``: per group, sessions coupled at p < 0.05 (by sign), binomial p
    against 5%, animal-mean r (session -> site -> animal), animals positive, Wilcoxon p."""
    out = []
    keys = list(keys)
    for key, g in res.groupby(keys + ["region"]):
        sig_ = g["p"] < 0.05
        animal = _animal_means(g, [], ["r"])["r"]
        m, p, n = st.wilcoxon_animals(animal)
        out.append(dict(zip(keys + ["region"], key), signal=SIG_OF[key[-1]],
                        sessions=len(g), sites=g["site"].nunique(), coupled=int(sig_.sum()),
                        coupled_pos=int((sig_ & (g["r"] > 0)).sum()),
                        coupled_neg=int((sig_ & (g["r"] < 0)).sum()),
                        p_binom=stats.binomtest(int(sig_.sum()), len(g), 0.05).pvalue,
                        animal_mean_r=m, animals_positive=int((animal > 0).sum()), animals=n,
                        p_animals=p))
    return pd.DataFrame(out)


def _sign_counts(pre_rt):
    """Sessions coupled at p < 0.05 by sign, per animal and region (lick RT, all trials)."""
    g = pre_rt[(pre_rt["y"] == "log_rt") & (pre_rt["set"] == SET_ALL)].assign(
        sign=lambda d: np.where(d["p"] >= 0.05, "n.s.", np.where(d["r"] > 0, "+", "−")))
    return g.groupby(["subject", "region", "sign"]).size().unstack(["region", "sign"], fill_value=0) \
        .sort_index(axis=1)


# --------------------------------------------------------------------------------------
# §5 reward history and mediation
# --------------------------------------------------------------------------------------
def _r2_with(y, X):
    X = np.column_stack([np.ones(len(y)), *X])
    resid = y - X @ np.linalg.lstsq(X, y, rcond=None)[0]
    return 1 - resid.var() / y.var()


def tau_scan(table, hist):
    """Per session, R² of log RT on reward history (each τ) and trial number (included trials,
    >= ``MIN_TRIALS`` with a defined history). Returns ``(sessions, tau_profile, best_tau,
    TAU)``: the profile is the session-mean R² per animal; ``TAU`` is the scanned τ nearest
    (log scale) to the median of the animals' best τ."""
    rows = []
    for (subject, session), g in table.groupby(["subject", "session"]):
        ok = g["include"]
        for tau in TAUS:
            h = hist[tau].loc[g.index]
            use = ok & h.notna()
            if use.sum() < MIN_TRIALS:
                continue
            rows.append({"subject": subject, "session": session, "tau": tau,
                         "r2": _r2_with(zs(g.loc[use, "log_rt"]), [zs(h[use]), zs(g.loc[use, "trial"])])})
    sess = pd.DataFrame(rows, columns=["subject", "session", "tau", "r2"])
    profile = sess.groupby(["subject", "tau"])["r2"].mean().reset_index()
    best = profile.loc[profile.groupby("subject")["r2"].idxmax()].set_index("subject")
    tau = min(TAUS, key=lambda t: abs(np.log(t) - np.log(best["tau"].median())))
    return sess, profile, best, tau


def _mediation_fit(rw, pre, rt, covs=()):
    """total, a, b, direct, indirect of standardized series; ``covs`` enter every model."""
    one = np.ones(len(rt))
    C = [c for c in covs]
    total = np.linalg.lstsq(np.column_stack([one, rw, *C]), rt, rcond=None)[0][1]
    a = np.linalg.lstsq(np.column_stack([one, rw, *C]), pre, rcond=None)[0][1]
    direct, b = np.linalg.lstsq(np.column_stack([one, rw, pre, *C]), rt, rcond=None)[0][1:3]
    return dict(total=total, a=a, b=b, direct=direct, indirect=a * b)


def mediation(inc):
    """fip_19 cell 15 per session x site: RT ~ reward (total), pre ~ reward (a), RT ~ reward +
    pre (direct, b), indirect = a·b; pre-cue level and log RT detrended, all z-scored. Reward
    is ``reward_history`` (at ``TAU``) or ``prev_rewarded``."""
    rows = []
    for (subject, session, site), g in inc.sort_values("trial").groupby(["subject", "session", "site"]):
        for reward in ("reward_history", "prev_rewarded"):
            d = g[[reward, "pre", "log_rt"]].dropna()
            if len(d) < MIN_TRIALS:
                continue
            pre = su.running_median_detrend(d["pre"], DETREND_WIN)
            rt = su.running_median_detrend(d["log_rt"], DETREND_WIN)
            rw = d[reward].to_numpy(float)
            ok = np.isfinite(pre) & np.isfinite(rt)
            rows.append({"subject": subject, "session": session, "site": site,
                         "region": g["region"].iloc[0], "reward": reward,
                         **_mediation_fit(zs(rw[ok]), zs(pre[ok]), zs(rt[ok]))})
    return pd.DataFrame(rows)


def mediation_summary(med, keys=("reward",)):
    """Animal means (session -> site -> animal) of each path, Wilcoxon p, animals < 0, and
    indirect / total of the animal means."""
    cols = ["total", "a", "b", "direct", "indirect"]
    animal = _animal_means(med, keys, cols)
    rows = []
    for key, g in animal.groupby(level=list(keys) + ["region"]):
        row = dict(zip(list(keys) + ["region"], key), signal=SIG_OF[key[-1]])
        for col in ("total", "a", "b", "indirect"):
            m, p, n = st.wilcoxon_animals(g[col])
            row[col], row[f"p {col}"] = m, p
            row[f"{col} < 0"] = int((g[col] < 0).sum())
        row["animals"] = n
        row["indirect / total"] = g["indirect"].mean() / g["total"].mean()
        rows.append(row)
    return animal, pd.DataFrame(rows)


# --------------------------------------------------------------------------------------
# §6 cue response
# --------------------------------------------------------------------------------------
RT_BINS = ((SLOW_RT_S, 0.45), (0.45, 1.0))
TRACE_LAGS = np.arange(-1.0, 1.5 + 1e-9, 1 / FS)


def cue_traces(recs, inc):
    """fip_19 cell 18: per site, z - pre-cue level around the go cue on included trials with
    RT in each of ``RT_BINS`` (session mean when >= 5 trials), averaged session -> site ->
    animal. Returns a long table ``region, rt_bin, subject, lag, value``."""
    rows = []
    by_ses = {s: g for s, g in inc.groupby("session")}
    for rec in recs:
        g_ses = by_ses.get(rec["ses_idx"])
        if g_ses is None:
            continue
        for site, g_site in g_ses.groupby("site"):
            ch = g_site["channel"].iloc[0]
            z = su.zscore(rec["z"][ch])
            for lo, hi in RT_BINS:
                g = g_site[g_site["rt"].between(lo, hi)]
                if len(g) < 5:
                    continue
                seg = su.peri_event_grid(z, rec["t0"], FS, g["go_cue_time"].to_numpy(), TRACE_LAGS)
                rows.append(dict(subject=str(rec["subject_id"]), site=site, region=g_site["region"].iloc[0],
                                 rt_bin=f"{lo:g}–{hi:g} s",
                                 trace=np.nanmean(seg - g["pre"].to_numpy()[:, None], 0)))
    df = pd.DataFrame(rows)
    out = []
    for (region, rt_bin), g in df.groupby(["region", "rt_bin"]):
        site = g.groupby(["subject", "site"])["trace"].apply(lambda t: np.mean(np.stack(t.to_numpy()), 0))
        animal = site.groupby(level="subject").apply(lambda t: np.mean(np.stack(t.to_numpy()), 0))
        for subj, tr in animal.items():
            out.append(pd.DataFrame(dict(region=region, rt_bin=rt_bin, subject=subj, lag=TRACE_LAGS,
                                         value=tr)))
    return pd.concat(out, ignore_index=True) if out else pd.DataFrame(
        columns=["region", "rt_bin", "subject", "lag", "value"])


def tonic_phasic(sets):
    """fip_19 cell 20: per session x site on detrended, z-scored series, log RT ~ pre + early
    cue response, and Spearman r of pre and cue response (negative by construction, not
    interpreted). Returns ``(sessions, animals, summary)``."""
    rows = []
    for label, df in sets.items():
        for (subject, session, site), g in df.sort_values("trial").groupby(["subject", "session", "site"]):
            d = g[["pre", "cue", "log_rt"]].dropna()
            if len(d) < MIN_TRIALS:
                continue
            pre, cue, rt = (su.running_median_detrend(d[c], DETREND_WIN) for c in d.columns)
            ok = np.isfinite(pre) & np.isfinite(cue) & np.isfinite(rt)
            pre, cue, rt = zs(pre[ok]), zs(cue[ok]), zs(rt[ok])
            b_pre, b_cue = np.linalg.lstsq(np.column_stack([np.ones(len(rt)), pre, cue]), rt,
                                           rcond=None)[0][1:]
            rows.append({"subject": subject, "session": session, "site": site,
                         "region": g["region"].iloc[0], "set": label,
                         "pre × cue response": stats.spearmanr(pre, cue)[0],
                         "RT ~ pre (b)": b_pre, "RT ~ cue response (b)": b_cue})
    sess = pd.DataFrame(rows)
    measures = ["pre × cue response", "RT ~ pre (b)", "RT ~ cue response (b)"]
    animal = _animal_means(sess, ["set"], measures)
    out = []
    for (label, region), g in animal.groupby(level=["set", "region"]):
        for col in measures:
            m, p, n = st.wilcoxon_animals(g[col])
            out.append({"set": label, "region": region, "signal": SIG_OF[region], "measure": col,
                        "animal mean": m, "positive": int((g[col] > 0).sum()), "animals": n, "p": p})
    return sess, animal, pd.DataFrame(out)


# --------------------------------------------------------------------------------------
# step 2: pre-cue ME and time since the last outcome as covariates (not in fip_19)
# --------------------------------------------------------------------------------------
def _resid_on(y, C):
    X = np.column_stack([np.ones(len(y)), *C])
    return y - X @ np.linalg.lstsq(X, y, rcond=None)[0]


def _cov_sets(covs):
    """No covariate, each alone, all together."""
    sets = [()] + [(c,) for c in covs]
    if len(covs) > 1:
        sets.append(tuple(covs))
    return sets


def _control_frame(g, cols):
    """Rows with every column finite; all detrended like fip_19 (running median); rows
    finite after detrending."""
    d = g[cols].dropna()
    if len(d) < MIN_TRIALS:
        return None
    det = {c: su.running_median_detrend(d[c].to_numpy(float), DETREND_WIN) for c in cols}
    ok = np.all([np.isfinite(v) for v in det.values()], axis=0)
    return {c: v[ok] for c, v in det.items()}, d.index[ok]


def control_coupling(inc, rng):
    """Pre-cue level x log RT per session x site, partialling out each covariate set
    (both series residualized on the detrended covariates), against the circular-shift null.
    Within a subset every covariate set uses the same trials."""
    rows = []
    for subset, covs in CONTROL_SUBSETS.items():
        df = inc[inc["has_me"]] if "me_pre" in covs else inc
        for (subject, session, site), g in df.sort_values("trial").groupby(["subject", "session", "site"]):
            fr = _control_frame(g, ["pre", "log_rt", *covs])
            if fr is None:
                continue
            det, _ = fr
            for cs in _cov_sets(covs):
                C = [det[c] for c in cs]
                a = _resid_on(det["pre"], C) if cs else det["pre"]
                b = _resid_on(det["log_rt"], C) if cs else det["log_rt"]
                r, p, _ = su.rank_corr_shift_null(a, b, N_SHIFT, MIN_SHIFT, rng)
                rows.append({"subject": subject, "session": session, "site": site,
                             "region": g["region"].iloc[0], "subset": subset,
                             "covariates": " + ".join(cs) if cs else "none", "r": r, "p": p,
                             "n": len(a)})
    return pd.DataFrame(rows)


def control_mediation(inc):
    """fip_19's mediation with each covariate set in every model (detrended, z-scored)."""
    rows = []
    for subset, covs in CONTROL_SUBSETS.items():
        df = inc[inc["has_me"]] if "me_pre" in covs else inc
        for (subject, session, site), g in df.sort_values("trial").groupby(["subject", "session", "site"]):
            for reward in ("reward_history", "prev_rewarded"):
                d = g[[reward, "pre", "log_rt", *covs]].dropna()
                if len(d) < MIN_TRIALS:
                    continue
                det = {c: su.running_median_detrend(d[c].to_numpy(float), DETREND_WIN)
                       for c in ("pre", "log_rt", *covs)}
                ok = np.all([np.isfinite(v) for v in det.values()], axis=0)
                rw = zs(d[reward].to_numpy(float)[ok])
                pre, rt = zs(det["pre"][ok]), zs(det["log_rt"][ok])
                for cs in _cov_sets(covs):
                    C = [zs(det[c][ok]) for c in cs]
                    rows.append({"subject": subject, "session": session, "site": site,
                                 "region": g["region"].iloc[0], "subset": subset, "reward": reward,
                                 "covariates": " + ".join(cs) if cs else "none",
                                 **_mediation_fit(rw, pre, rt, C)})
    return pd.DataFrame(rows)


def covariate_relations(inc):
    """How the covariates relate to the pre-cue level and to RT: detrended Spearman r per
    session x site (no null), animal means, Wilcoxon. Also the raw time since the last
    outcome (s) on included trials."""
    rows = []
    for (subject, session, site), g in inc.sort_values("trial").groupby(["subject", "session", "site"]):
        for cov in COVARIATES:
            for y in ("pre", "log_rt"):
                fr = _control_frame(g, [cov, y])
                if fr is None:
                    continue
                det, _ = fr
                rows.append({"subject": subject, "session": session, "site": site,
                             "region": g["region"].iloc[0], "covariate": cov, "with": y,
                             "r": stats.spearmanr(det[cov], det[y])[0]})
    sess = pd.DataFrame(rows)
    animal = _animal_means(sess, ["covariate", "with"], ["r"])
    out = []
    for (cov, y, region), g in animal.groupby(level=["covariate", "with", "region"]):
        m, p, n = st.wilcoxon_animals(g["r"])
        out.append(dict(covariate=cov, with_=y, region=region, sessions=int(
            ((sess["covariate"] == cov) & (sess["with"] == y) & (sess["region"] == region)).sum()),
            animal_mean_r=m, animals_positive=int((g["r"] > 0).sum()), animals=n, p_animals=p))
    return sess, pd.DataFrame(out).rename(columns={"with_": "with"})


def _control_summaries(ccoup, cmed):
    rows = []
    for (subset, covs), g in ccoup.groupby(["subset", "covariates"], sort=False):
        s = summarize(g.assign(set=subset, x="pre", y="log_rt"), ["set"])
        rows.append(s.drop(columns=["set"]).assign(subset=subset, covariates=covs))
    coup = pd.concat(rows, ignore_index=True)
    coup = coup[["subset", "covariates"] + [c for c in coup.columns if c not in ("subset", "covariates")]]
    _, med = mediation_summary(cmed, keys=("subset", "covariates", "reward"))
    return coup, med


# --------------------------------------------------------------------------------------
# numbers
# --------------------------------------------------------------------------------------
def numbers_table(res):
    """fip_19 §7 in one table: §4 and §6 coupling lines, §5 mediation lines, §6's RT ~ pre +
    cue response."""
    rows = []
    for name, tab in (("§4 pre-cue × readiness", res["pre_rt_summary"]),
                      ("§6 cue response × log RT", res["cue_rt_summary"])):
        for _, r in tab.iterrows():
            rows.append(dict(section=name, set=r["set"], region=r["region"],
                             measure=f"{r['x']} × {r['y']}", value=r["animal_mean_r"],
                             p=r["p_animals"],
                             detail=f"{r['coupled']}/{r['sessions']} coupled (+{r['coupled_pos']}/"
                                    f"−{r['coupled_neg']}; binomial p {r['p_binom']:.2g}); "
                                    f"{r['animals_positive']}/{r['animals']} animals positive"))
    for _, r in res["mediation_summary"].iterrows():
        for col in ("total", "a", "b", "indirect"):
            rows.append(dict(section="§5 mediation", set=r["reward"], region=r["region"],
                             measure=col, value=r[col], p=r[f"p {col}"],
                             detail=f"{r[f'{col} < 0']}/{r['animals']} animals < 0"))
        rows.append(dict(section="§5 mediation", set=r["reward"], region=r["region"],
                         measure="indirect / total", value=r["indirect / total"], p=np.nan,
                         detail=""))
    for _, r in res["tonic_phasic_summary"].iterrows():
        rows.append(dict(section="§6 RT ~ pre + cue response", set=r["set"], region=r["region"],
                         measure=r["measure"], value=r["animal mean"], p=r["p"],
                         detail=f"{r['positive']}/{r['animals']} animals positive"))
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------------------
# run
# --------------------------------------------------------------------------------------
def run(recs, chans, joint=False, seed=SEED, control_seed=CONTROL_SEED, controls=True,
        verbose=True):
    """Every section of fip_19, then step 2's controls. Returns a dict of tidy tables.

    ``chans``: ``{ses_idx: [channels]}``; ``joint`` (pair rule) requires both pre-cue levels
    in the signal step.
    """
    t_start = time.time()
    rng = np.random.default_rng(seed)
    table, site, counts = build_tables(recs, chans, joint)
    inc_t = table[table["include"]]
    inc = site[site["include"]]
    readiness, r_lat = readiness_measures(inc_t)
    if verbose:
        print(counts.to_string(index=False))
        print(f"tables built ({time.time() - t_start:.0f} s)", flush=True)

    # §4
    regions = [r for r in REGIONS if r in set(inc["region"])]
    sets = {SET_ALL: inc, SET_NO_ME: inc[inc["has_me"] & ~inc["me_before"].astype(bool)]}
    rows = []
    for label, df in sets.items():
        for region in regions:
            for y in READY:
                rows += coupling(df[df["region"] == region], "pre", y, label, rng)
    pre_rt = pd.DataFrame(rows)
    pre_rt_summary = summarize(pre_rt, ["x", "y", "set"])
    # §4's strip plot draws its jitter from the same generator (cell 12): take those draws here
    # so §6's null is the notebook's
    for label in sets:
        for region in regions:
            for y in READY:
                g = pre_rt[(pre_rt["set"] == label) & (pre_rt["region"] == region) & (pre_rt["y"] == y)]
                rng.uniform(-0.12, 0.12, len(_animal_means(g, [], ["r"])))
    if verbose:
        print(f"§4 done ({time.time() - t_start:.0f} s)", flush=True)

    # §5
    hist = {tau: reward_history(table, tau) for tau in TAUS}
    tau_sess, tau_profile, best_tau, TAU = tau_scan(table, hist)
    table["reward_history"] = hist[TAU]
    table["prev_rewarded"] = table.groupby("session")["rewarded"].shift(1).astype(float)
    add = table[["session", "trial", "reward_history", "prev_rewarded"]]
    site = site.drop(columns=[c for c in ("reward_history", "prev_rewarded") if c in site]) \
        .merge(add, on=["session", "trial"], how="left")
    inc = site[site["include"]]
    med = mediation(inc)
    med_animal, med_summary = mediation_summary(med)
    if verbose:
        print(f"§5 done, TAU = {TAU:g} ({time.time() - t_start:.0f} s)", flush=True)

    # §6
    traces = cue_traces(recs, inc)
    cue_sets = {SET_ALL: inc, SET_SLOW: inc[inc["rt"] > SLOW_RT_S]}
    rows = []
    for label, df in cue_sets.items():
        for region in regions:
            for x in ("cue", "peak", "lat"):
                rows += coupling(df[df["region"] == region], x, "log_rt", label, rng)
    cue_rt = pd.DataFrame(rows)
    cue_rt_summary = summarize(cue_rt, ["x", "set"]).assign(y="log_rt")
    tp_sess, tp_animal, tp_summary = tonic_phasic(cue_sets)
    if verbose:
        print(f"§6 done ({time.time() - t_start:.0f} s)", flush=True)

    res = dict(counts=counts, trials=table, site_trials=site, readiness=readiness,
               readiness_animals=r_lat, pre_rt=pre_rt, pre_rt_summary=pre_rt_summary,
               pre_rt_sign_counts=_sign_counts(pre_rt), tau_sessions=tau_sess,
               tau_profile=tau_profile, best_tau=best_tau, TAU=TAU, mediation=med,
               mediation_animals=med_animal, mediation_summary=med_summary, cue_traces=traces,
               cue_rt=cue_rt, cue_rt_summary=cue_rt_summary, tonic_phasic=tp_sess,
               tonic_phasic_animals=tp_animal, tonic_phasic_summary=tp_summary)
    res["numbers"] = numbers_table(res)

    if controls:
        crng = np.random.default_rng(control_seed)
        ccoup = control_coupling(inc, crng)
        cmed = control_mediation(inc)
        rel_sess, rel = covariate_relations(inc)
        coup_sum, med_sum = _control_summaries(ccoup, cmed)
        since = inc.drop_duplicates(["session", "trial"])["since_outcome"]
        res.update(control_coupling=ccoup, control_coupling_summary=coup_sum,
                   control_mediation=cmed, control_mediation_summary=med_sum,
                   covariate_relations=rel_sess, covariate_relations_summary=rel,
                   since_outcome_quantiles=since.quantile([0, .05, .25, .5, .75, .95, 1]).to_frame())
        if verbose:
            print(f"step 2 done ({time.time() - t_start:.0f} s)", flush=True)
    return res


# --------------------------------------------------------------------------------------
# plots (each takes an ax)
# --------------------------------------------------------------------------------------
def _style_ax(ax):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    return ax


def _region_label(region):
    return {"latNAcc": "DA latNAcc", "medNAcc": "DA medNAcc", "PL": "NE PL"}[region]


def plot_rt_hist(ax, res):
    """§3: first-lick RT on included trials."""
    inc = res["trials"][res["trials"]["include"]]
    bins = np.linspace(0, 1.0, 51)
    ax.hist(inc["rt"], bins, color="0.4")
    ax.axvline(inc["rt"].median(), color="k", ls="--", lw=1)
    ax.set(xlabel="first-lick RT (s)", ylabel="trials", title="lick RT")
    _style_ax(ax)


def plot_me_latency_hist(ax, res):
    """§3: first ME onset after the go cue (ME sessions)."""
    inc = res["trials"][res["trials"]["include"] & res["trials"]["has_me"]]
    ax.hist(inc["me_lat"].dropna(), np.linspace(0, 1.0, 51), color="0.25")
    ax.set(xlabel="first ME onset after the go cue (s)", title="ME-onset latency")
    _style_ax(ax)


def plot_rt_me_latency(ax, res):
    """§3: per animal, Spearman r of log RT and log ME latency against median RT - ME latency."""
    r = res["readiness_animals"]
    ax.scatter(r["lead"], r["r"], color="0.25")
    ax.set(xlabel="median lick RT − ME latency (s)", ylabel="Spearman r, log RT × log ME latency",
           title="per animal")
    _style_ax(ax)


def plot_precue_vs_rt(ax, res, label=SET_ALL, seed=0):
    """§4: animal-mean detrended r of the pre-cue level with each readiness measure."""
    rng = np.random.default_rng(seed)
    pre_rt = res["pre_rt"]
    regions = [r for r in REGIONS if r in set(pre_rt["region"])]
    k, ticks = 0, []
    for region in regions:
        for y in READY:
            g = pre_rt[(pre_rt["set"] == label) & (pre_rt["region"] == region) & (pre_rt["y"] == y)]
            animal = _animal_means(g, [], ["r"])["r"] if len(g) else pd.Series(dtype=float)
            ax.scatter(k + rng.uniform(-0.12, 0.12, len(animal)), animal, color=REGION_COLOR[region],
                       s=18, zorder=3)
            if len(animal):
                ax.hlines(animal.mean(), k - 0.25, k + 0.25, color="k", lw=1.5)
                m, p, _ = st.wilcoxon_animals(animal)
                ax.text(k, 1.01, st.stars(p), transform=ax.get_xaxis_transform(), ha="center",
                        fontsize=8)
            ticks.append(f"{_region_label(region)} pre\n× {READY[y].replace('log ', '')}")
            k += 1
    ax.axhline(0, color=NULL_COLOR, lw=0.8)
    ax.set_xticks(range(k), ticks, fontsize=7, rotation=35, ha="right")
    ax.set_title(label, pad=16)
    ax.set_ylabel("detrended Spearman r (animal mean)")
    _style_ax(ax)


def plot_tau(ax, res):
    """§5: R² of log RT on reward history against τ, per animal and mean."""
    curves = res["tau_profile"].pivot(index="subject", columns="tau", values="r2")
    for _, c in curves.iterrows():
        ax.plot(np.log2(c.index.to_numpy(float)), c.values, color="0.6", lw=0.8)
    ax.plot(np.log2(curves.columns.to_numpy(float)), curves.mean(), color="k", lw=2)
    ax.set_xticks(np.log2(TAUS[::2]), [f"{t:g}" for t in TAUS[::2]])
    ax.set(xlabel="τ (trials)", ylabel="R², log RT", title=f"reward history and RT (τ = {res['TAU']:g})")
    _style_ax(ax)


def plot_mediation(ax, res, reward="reward_history", animal=None, title=None):
    """§5: animal-mean mediation paths per region (bars) with animals (points)."""
    animal = res["mediation_animals"] if animal is None else animal
    a = animal.xs(reward, level="reward")
    regions = [r for r in REGIONS if r in set(a.index.get_level_values("region"))]
    w = 0.8 / max(len(regions), 1)
    for i, region in enumerate(regions):
        g = a.xs(region, level="region")
        for j, col in enumerate(("total", "a", "b", "indirect")):
            x = j + (i - (len(regions) - 1) / 2) * w
            ax.bar(x, g[col].mean(), w, color=REGION_COLOR[region], alpha=0.6,
                   label=_region_label(region) if j == 0 else None)
            ax.scatter(np.full(len(g), x), g[col], color=REGION_COLOR[region], s=8, zorder=3)
    ax.axhline(0, color=NULL_COLOR, lw=0.8)
    ax.set_xticks(range(4), ["reward → RT", "reward → pre (a)", "pre → RT | reward (b)", "a·b"],
                  fontsize=7, rotation=20, ha="right")
    ax.set(ylabel="standardized coefficient",
           title=title or f"mediation, {reward.replace('_', ' ')}")
    ax.legend(frameon=False, fontsize=7)
    _style_ax(ax)


def plot_cue_traces(ax, res, region):
    """§6: z - pre-cue level around the go cue on trials with RT 0.3–0.45 s and 0.45–1 s
    (animal mean ± SEM)."""
    tr = res["cue_traces"]
    base = matplotlib.colors.to_rgb(REGION_COLOR[region])
    for (lo, hi), shade in zip(RT_BINS, (0.75, 0.35)):
        g = tr[(tr["region"] == region) & (tr["rt_bin"] == f"{lo:g}–{hi:g} s")]
        if g.empty:
            continue
        arr = g.pivot(index="subject", columns="lag", values="value").to_numpy()
        m, s, _ = st.mean_sem(arr)
        col = tuple(shade * x + (1 - shade) for x in base) if shade < 0.5 else base
        ax.plot(TRACE_LAGS, m, color=col, label=f"RT {lo:g}–{hi:g} s")
        ax.fill_between(TRACE_LAGS, m - s, m + s, color=col, alpha=0.25, lw=0)
    ax.axvspan(*CUE_WIN, color="0.9", zorder=0)
    ax.axvline(0, color="k", lw=0.8)
    ax.set(xlabel="time from go cue (s)", ylabel="z − pre-cue level", title=_region_label(region))
    ax.legend(frameon=False, fontsize=7)
    _style_ax(ax)


def plot_controls(ax, res, subset="sessions with ME", seed=0):
    """Step 2: animal-mean detrended r of pre-cue level × log RT with each covariate set
    partialled out (same trials within the subset), per region."""
    rng = np.random.default_rng(seed)
    cc = res["control_coupling"]
    cc = cc[cc["subset"] == subset]
    sets = list(dict.fromkeys(cc["covariates"]))
    regions = [r for r in REGIONS if r in set(cc["region"])]
    w = 0.8 / max(len(regions), 1)
    for i, region in enumerate(regions):
        for j, cs in enumerate(sets):
            g = cc[(cc["region"] == region) & (cc["covariates"] == cs)]
            animal = _animal_means(g, [], ["r"])["r"]
            x = j + (i - (len(regions) - 1) / 2) * w
            ax.scatter(x + rng.uniform(-0.05, 0.05, len(animal)), animal, color=REGION_COLOR[region],
                       s=12, zorder=3, label=_region_label(region) if j == 0 else None)
            ax.hlines(animal.mean(), x - w / 2.5, x + w / 2.5, color="k", lw=1.5)
    ax.axhline(0, color=NULL_COLOR, lw=0.8)
    names = {"none": "none", "me_pre": "pre-cue ME", "log_since_outcome": "time since\noutcome",
             "me_pre + log_since_outcome": "both"}
    ax.set_xticks(range(len(sets)), [names.get(s, s) for s in sets], fontsize=7)
    ax.set(ylabel="detrended r, pre × log RT (animal mean)", title=f"covariates partialled out ({subset})")
    ax.legend(frameon=False, fontsize=7)
    _style_ax(ax)


def fig_readiness(res):
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.2))
    plot_rt_hist(axes[0], res)
    plot_me_latency_hist(axes[1], res)
    plot_rt_me_latency(axes[2], res)
    fig.tight_layout()
    return fig


def fig_precue_vs_rt(res):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True)
    plot_precue_vs_rt(axes[0], res, SET_ALL)
    plot_precue_vs_rt(axes[1], res, SET_NO_ME)
    fig.tight_layout()
    return fig


def fig_reward_mediation(res):
    fig, axes = plt.subplots(1, 3, figsize=(14, 3.4))
    plot_tau(axes[0], res)
    plot_mediation(axes[1], res, "reward_history", title=f"mediation, reward history τ = {res['TAU']:g}")
    plot_mediation(axes[2], res, "prev_rewarded", title="mediation, previous trial rewarded")
    fig.tight_layout()
    return fig


def fig_cue_response(res):
    regions = [r for r in REGIONS if r in set(res["cue_traces"]["region"])]
    fig, axes = plt.subplots(1, len(regions), figsize=(4.5 * len(regions), 3.2), sharey=True,
                             squeeze=False)
    for ax, region in zip(axes[0], regions):
        plot_cue_traces(ax, res, region)
    fig.tight_layout()
    return fig


def fig_controls(res):
    fig, axes = plt.subplots(1, 3, figsize=(15, 3.6))
    plot_controls(axes[0], res, "sessions with ME")
    cm = res["control_mediation"]
    cm = cm[(cm["subset"] == "sessions with ME")]
    for ax, cs, title in ((axes[1], "none", "mediation (reward history), ME sessions, no covariate"),
                          (axes[2], "me_pre + log_since_outcome",
                           "… with pre-cue ME + time since outcome")):
        g = cm[cm["covariates"] == cs]
        animal = _animal_means(g, ["reward"], ["total", "a", "b", "direct", "indirect"])
        plot_mediation(ax, res, "reward_history", animal=animal, title=title)
    fig.tight_layout()
    return fig


FIGURES = (("readiness_measures", fig_readiness), ("precue_vs_rt", fig_precue_vs_rt),
           ("reward_mediation", fig_reward_mediation), ("cue_response_slow_trials", fig_cue_response),
           ("controls", fig_controls))


# --------------------------------------------------------------------------------------
# main
# --------------------------------------------------------------------------------------
def main(data_dir, me_root=ME_ROOT, out_dir="/scratch", subjects=None, selection="sites",
         window=Z_WINDOW, seed=SEED, n_jobs=1, fig_name="precue_state", verbose=True,
         drop_poor_model_fit=True, poor_fit_scope="model", cache_dir=None):
    """Run fip_19's sections and step 2's controls, write the tables to
    ``<out_dir>/<fig_name>/``, then plot.

    ``selection`` is ``"sites"`` (default: the site rule per signal) or ``"pairs"`` (fip_19's
    pair rule). ``window="stored"`` (default) or ``NOTEBOOK_WINDOW`` for fip_19's grid.
    ``n_jobs`` reads sessions in parallel; ``cache_dir`` caches the read sessions.
    ``drop_poor_model_fit`` / ``poor_fit_scope``: the ``poor_model_fit`` rule (module docstring;
    default: drop from sections using model latents, none here). Returns the dict of
    :func:`run` plus ``log``.
    """
    if selection not in SELECTIONS:
        raise ValueError(f"selection must be one of {SELECTIONS}")
    matplotlib.use("Agg")  # here, not at import, so notebooks keep their own backend
    warnings.filterwarnings("ignore", message="Mean of empty slice")
    fig_dir = os.path.join(out_dir, fig_name)
    os.makedirs(fig_dir, exist_ok=True)
    log = []
    table = pd.concat([session_table_from_asset(r) for r in _roots(data_dir)], ignore_index=True)
    if selection == "sites":
        me_ok = me_sessions(me_root, CAMERA) if me_root else []
        sites, load_rows, chans = select_sites(table, me_ok, subjects, log=log)
    else:
        sites, load_rows, chans = select_pairs(table, subjects, log=log)
    if load_rows.empty:
        print_log(log)
        raise SystemExit("no sessions survive the selection")
    recs = load(load_rows, data_dir, me_root, window, n_jobs, log, verbose=False,
                cache_dir=cache_dir)
    if drop_poor_model_fit:
        recs = drop_poor_fit(recs, poor_model_fit_sessions(data_dir), poor_fit_scope, log)
    if verbose:
        print_log(log)
    res = run(recs, chans, joint=selection == "pairs", seed=seed, verbose=verbose)
    res["log"] = pd.DataFrame(log, columns=["step", "N", "animals"])
    res["site_list"] = sites

    res["trials"].to_parquet(os.path.join(fig_dir, "trials.parquet"))
    res["site_trials"].to_parquet(os.path.join(fig_dir, "site_trials.parquet"))
    tables = ["counts", "readiness", "readiness_animals", "pre_rt", "pre_rt_summary",
              "pre_rt_sign_counts", "tau_profile", "best_tau", "mediation", "mediation_summary",
              "cue_traces", "cue_rt", "cue_rt_summary", "tonic_phasic", "tonic_phasic_summary",
              "numbers", "control_coupling", "control_coupling_summary", "control_mediation",
              "control_mediation_summary", "covariate_relations_summary",
              "since_outcome_quantiles", "log", "site_list"]
    indexed = ("readiness", "readiness_animals", "pre_rt_sign_counts", "best_tau",
               "since_outcome_quantiles")
    for name in tables:
        if name in res:
            res[name].to_csv(os.path.join(fig_dir, f"{name}.csv"), index=name in indexed)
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
        print(res["control_coupling_summary"].to_string(float_format=fmt))
    return res


# --------------------------------------------------------------------------------------
# script entry point
#
# Usage. Run from ``code/dane/`` (``code/`` upstream); as a module, because the file uses
# absolute imports of ``shared`` that break if it is run by path.
#
#     python -m analysis.precue_state --data-dir /data/DANE_bilateral/ \
#         --me-root /data/fip_motion_energy_aligned --n-jobs 5
#
# Reproducing fip_19 (the CSV-curated 3-channel asset; docs/dane_ports/m12_precue_state.md):
#
#     python -m analysis.precue_state --data-dir /root/capsule/data/DANE_3channels_curated \
#         --me-root /root/capsule/data/fip_motion_energy_aligned \
#         --out-dir /root/capsule/scratch/dane --selection pairs --notebook-window
#
# From Python or a notebook:
#
#     from analysis import precue_state as pcs
#     pcs.main("/data/DANE_bilateral/")                         # site rule
#     pcs.main("/data/DANE_bilateral/", selection="pairs")      # fip_19's rule
#     res = pcs.run(recs, chans)                                # tables only, no files
#
# ``subjects`` is a list of subject ids (default: all). Outputs go to ``<out_dir>/<fig_name>/``
# (default ``/scratch/precue_state/``): trials.parquet and site_trials.parquet (per trial,
# with the inclusion flags), counts, readiness, pre_rt(_summary, _sign_counts), tau_profile,
# best_tau, mediation(_summary), cue_traces, cue_rt(_summary), tonic_phasic(_summary),
# numbers, control_*, covariate_relations_summary, log (N at each step, incl. the
# poor_model_fit rule) as .csv, and readiness_measures,
# precue_vs_rt, reward_mediation, cue_response_slow_trials, controls as .png (dpi 150) and
# .pdf.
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
    p.add_argument("--notebook-window", action="store_true", help="fip_19's grid (for checks)")
    p.add_argument("--seed", type=int, default=SEED)
    p.add_argument("--n-jobs", type=int, default=1)
    p.add_argument("--fig-name", default="precue_state")
    p.add_argument("--keep-poor-model-fit", action="store_true",
                   help="keep sessions flagged poor_model_fit")
    p.add_argument("--poor-fit-scope", choices=POOR_FIT_SCOPES, default="model")
    p.add_argument("--cache-dir", default=None)
    a = p.parse_args()
    main(a.data_dir if len(a.data_dir) > 1 else a.data_dir[0], a.me_root, a.out_dir, a.subjects,
         a.selection, NOTEBOOK_WINDOW if a.notebook_window else Z_WINDOW, a.seed, a.n_jobs,
         a.fig_name, drop_poor_model_fit=not a.keep_poor_model_fit,
         poor_fit_scope=a.poor_fit_scope, cache_dir=a.cache_dir)
