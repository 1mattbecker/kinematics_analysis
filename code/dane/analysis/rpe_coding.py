"""
How do DA and NE code reward and RPE at the outcome, how alike is their coding, how are
their outcome responses coupled beyond it, what do the pre-cue baselines carry, and does
movement (ME) after the outcome account for the RPE terms?

Moved from ``fip_16_rpe_coding.ipynb`` (``kinematics_analysis``), all sections, step 1 of
M-7 (an exact port; the S-4 trial table and the site rule are step 2):

0. Per-trial table (:func:`trial_table`, :func:`response_trials`): for every trial the pre-cue
   baseline (``BASELINE_WIN`` from the go cue) and the mean in each ``RESP_WINS`` window after
   the outcome minus that baseline (:func:`shared.task_model.trial_measures`). Responded trials
   without extra (unearned) water that have ``RPE_earned``, ``da_full`` and ``ne_full`` enter
   the RPE analyses; sessions whose RPE is nearly constant within an outcome (SD <
   ``MIN_RPE_SD`` in either class) are left out of them.
1. Outcome-aligned traces by outcome and by within-session RPE tercile (:func:`outcome_traces`);
   ``response ~ reward + RPE·rewarded + RPE·unrewarded + RT + trial position`` per session and
   window (:func:`rpe_terms`, :func:`shared.task_model.fit_rpe_terms`).
2. The same regression at every lag ``TR_LAGS`` after the outcome, the baseline subtracted or a
   covariate (:func:`coef_timecourse`), and the mean coefficient in ``TC_PARTS``.
3. DA's against NE's coefficients (:func:`tuning`): trial level (r of the two signals'
   outcome + RPE predictions within session), session level (Spearman, centred within animal),
   animal level (Spearman of animal means).
4. DA-NE r of outcome responses per session: all trials, within each outcome, and residual
   after outcome + RPE within outcome (:func:`trial_coupling`); 4b. with response time, trial
   position or both baselines added (:func:`coupling_controls`).
5. Pre-cue baselines against ``Q_sum`` (Spearman), and DA-NE baseline r trial by trial, after
   ``Q_sum`` and trial position, and as a ``BL_WINDOW``-trial running mean (:func:`baselines`).
6. On sessions with a usable bottom camera: ME after the outcome by outcome; the outcome and RPE
   terms of DA, NE and ME (window ``OUTCOME_WIN``); DA and NE again with the trial's ME response
   as a covariate (:func:`me_terms`).
7. Numbers (:func:`numbers_table`).

Signals and selection
---------------------
DA (``latNAcc(<side>)-DA``) and NE (``PL(<side>)-LCAxonCa``) are the asset's ``data`` column
(dF/F) z-scored over the grid (:mod:`shared.fip_sessions`). ME is the bottom camera on
``ME_NORM`` (SDs above the session's 1st percentile), empty bins set to the session mean.
Selection is fip_16's: the pair rule (:func:`shared.pairs.pair_filter`: same-side latNAcc DA + PL
NE, one side per animal, >= 3 sessions) for sections 0-5, and the pair sessions whose bottom
camera passes the ME screen for section 6. Sessions whose behavioural model fit is flagged
``poor_model_fit`` (``df_sess_<subject>.csv``) are left out of everything that uses RPE or
Q_sum (``DROP_POOR_FIT``, Matt 2026-12-07; fip_16 kept them, so :func:`run` keeps them unless
given ``poor_fit``, and the notebook check runs that way). Session values are averaged within animal; tests are
Wilcoxon signed-rank on animal means; bands are SEM over animals. Nothing is random.

Step 2 (``source="table"``, the default of :func:`main`; :func:`run_table`): per-trial values
from the S-4 table, every window set in ``WINDOW_SETS``, site rule per signal for the
single-signal sections and the pair rule for the DA-NE sections; see
``docs/dane_ports/m7_rpe_coding_step2.md``. ``source="notebook"`` is the step-1 path below.

How the table maps onto step 1: :func:`trial_table` is the one place
that computes per-trial values. ``{sig}_pre`` is the table's ``baseline_precue``, and
``{sig}_early`` / ``_late`` / ``_full`` are ``early_0_0.5_bs`` / ``late_0.5_2_bs`` /
``full_0_2_bs`` (section 6's ``_out`` and ``me_out`` = ``full_0_2_bs`` of the signal and of
``ME_bottom``); the table adds ``rachel_0.33_1``, ``rachel_0.33_1.5`` and ``data_A``. Sections
1-2 (traces, coefficients at every lag) still need the grid.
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
from scipy import stats

from shared import fip_sessions as fsn
from shared import signal as su
from shared import stats as st
from shared import style as sty
from shared import task_model as tm
from shared.pairs import PAIR_MIN_SESSIONS, pair_filter
from shared.selection import session_table_from_asset

__all__ = [
    "FS", "CAMERA", "ME_NORM", "MIN_RPE_SD", "BASELINE_WIN", "RESP_WINS", "LATENCY_WIN",
    "RPE_COL", "RPE_NUISANCE", "OUTCOME_WIN", "ETA_LAGS", "BL_WINDOW", "LAGS", "N_RPE_BINS",
    "TR_LAGS", "TC_MIN_TRIALS", "BASELINE_MODES", "TC_PARTS", "TERMS", "RPE_COVS", "CONTROLS",
    "N_Q_BINS", "EXAMPLE_SUBJECT", "TRIAL_COLS", "Z_WINDOW", "NOTEBOOK_WINDOW", "ME_ROOT",
    "DROP_POOR_FIT", "POOR_FIT_FALLBACK", "poor_fit_sessions", "select_pairs", "load", "make_pairs", "trial_table", "response_trials", "outcome_traces",
    "rpe_terms", "coef_timecourse", "tuning", "trial_coupling", "coupling_controls",
    "baselines", "me_terms", "numbers_table", "run", "plot_outcome", "plot_rpe_terciles",
    "plot_rpe_strip", "plot_coef_timecourse", "plot_tuning_trial", "plot_tuning_scatter",
    "plot_coupling_example", "plot_coupling", "plot_residual_by_window", "plot_controls",
    "plot_baseline_value", "plot_baseline_value_strip", "plot_baseline_coupling",
    "plot_me_outcome", "plot_me_terms", "plot_terms_with_me", "main",
    "LICK_MEASURES_3", "LICK_COVSETS", "LICK_NUISANCE", "lick_trials", "lick_rpe_terciles",
    "lick_rpe_stats", "site_lick_rpe_terms", "run_licks",
]

# --------------------------------------------------------------------------------------
# Per-figure choices (fip_16's setup cell)
# --------------------------------------------------------------------------------------
#: grid rate, Hz
FS = 20.0
#: ME camera and scale (``shared.motion_energy.normalise_me``)
CAMERA = "BottomCamera"
ME_NORM = "floor_sd"
ME_UNIT = "SD above p1"
#: within-outcome RPE SD a session needs for RPE slopes (sessions below: RPE ~constant)
MIN_RPE_SD = 0.05
#: pre-cue baseline, s from the go cue
BASELINE_WIN = (-1.0, 0.0)
#: response windows, s from the outcome, baseline-subtracted
RESP_WINS = {"early": (0.0, 0.5), "late": (0.5, 2.0), "full": (0.0, 2.0)}
#: peak search window after the go cue, s (trial_measures' ``{sig}_lat`` / ``_peak``)
LATENCY_WIN = (0.0, 1.5)
#: RPE column (Rachel's convention; ``RPE_all`` adds unearned water)
RPE_COL = "RPE_earned"
#: nuisance terms of the RPE regressions (low-value choices are slower)
RPE_NUISANCE = ["response_time", "trial_frac"]
#: section 6's window, s from the outcome
OUTCOME_WIN = RESP_WINS["full"]
#: section 6's ME trace lags, s from the outcome
ETA_LAGS = np.arange(-2.0, 3.0 + 1e-9, 1 / FS)
#: section 5's running mean, trials
BL_WINDOW = 20
#: section 1's trace lags, s from the outcome, and the RPE bins per outcome
LAGS = np.arange(-2.0, 4.0 + 1e-9, 1 / FS)
N_RPE_BINS = 3
#: section 2: lags, sessions need this many response trials, baseline modes, summary parts
TR_LAGS = np.arange(-0.5, 3.0 + 1e-9, 1 / FS)
TC_MIN_TRIALS = 30
BASELINE_MODES = ("subtracted", "covariate")
TC_PARTS = {"early": (0.0, 0.5), "late": (0.75, 2.0)}
#: the three terms compared throughout
TERMS = ["reward", "rpe_rew", "rpe_unrew"]
TERM_LABEL = {"reward": "reward", "rpe_rew": "RPE | rewarded", "rpe_unrew": "RPE | unrewarded"}
#: section 4: outcome + RPE within each outcome
RPE_COVS = ["rewarded", "rpe_x_rew", "rpe_x_unrew"]
#: section 4b: controls added to the outcome + RPE model
CONTROLS = {
    "outcome + RPE": [],
    "+ response time": ["response_time"],
    "+ trial position": ["trial_frac"],
    "+ both baselines": ["da_pre", "ne_pre"],
}
#: section 5's value bins (within session)
N_Q_BINS = 5
#: section 4's example: this animal's session with the most trials (any animal if absent)
EXAMPLE_SUBJECT = "818586"
#: df_trials columns read (fip_16's, through fip_utils.TRIAL_COLS)
TRIAL_COLS = list(fsn.TRIAL_COLS) + ["extra_reward", "RPE_earned", "Q_sum", "response_time"]
#: z-score window and grid (``shared.fip_sessions``): the stored rows
Z_WINDOW = "stored"
#: the notebook's grid, first go cue - 5 s to last go cue + 10 s (padded); for checks
NOTEBOOK_WINDOW = (5.0, 10.0)
#: ME table on Code Ocean
ME_ROOT = "/data/fip_motion_energy_aligned"
#: Matt, 2026-12-07: leave sessions whose Q-learning fit is flagged ``poor_model_fit``
#: (``df_sess_<subject>.csv``) out of every analysis that uses the model's RPE or Q_sum.
DROP_POOR_FIT = True
#: where the flag is read when the data root has none (the CSV-curated 3ch asset does not
#: carry it): DANE_bilateral, matched by ``ses_idx``
POOR_FIT_FALLBACK = "/data/DANE_bilateral"

SIG = ("da", "ne", "me")
# colors: DA and NE take their region color from shared.style (as the other ports)
_NEUTRAL = "#666666"
NULL_COLOR = "#9b9b9b"
ME_COLOR = "#CC79A7"     # Okabe-Ito reddish purple (ME is not in shared.style yet, S-8)
SIG_COLOR = {"da": sty.region_color["latNAcc"], "ne": sty.region_color["PL"], "me": ME_COLOR}
SIG_LABEL = {"da": "DA (NAc dLight)", "ne": "NE (PL LC-axon GCaMP)", "me": "ME (bottom camera)"}
OUT_COLOR = {"rewarded": "#E69F00", "unrewarded": "0.55"}
IGNORED_COLOR = "#009E73"
ACCENT = "#0072B2"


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
    """Read every kept pair (with ``TRIAL_COLS`` and the bottom-camera ME where usable).

    Returns ``(records, roles)``: records sorted by subject then session, and
    ``{ses_idx: {"da": channel, "ne": channel, "side": side}}``. All pairs enter sections 0-5;
    those with ``me_status == "ok"`` also section 6.
    """
    log = [] if log is None else log
    sel = pd.concat([kept[["ses_idx", "subject_id"]].assign(channel=kept[c]) for c in ("da", "ne")],
                    ignore_index=True)
    recs = fsn.load_sessions(sel, _roots(data_dir), fs=FS, window=window, me_root=me_root,
                             camera=CAMERA, me_norm=ME_NORM, onset_fs=None, trial_cols=TRIAL_COLS,
                             cache_path=cache_path, verbose=False)
    recs.sort(key=lambda r: (str(r["subject_id"]), r["ses_idx"]))
    log.append(("sessions read (sections 0-5)", len(recs), len({r["subject_id"] for r in recs})))
    for subj, k in pd.Series([r["subject_id"] for r in recs]).value_counts().sort_index().items():
        log.append((f"  {subj}", int(k), 1))
    no_me = pd.Series([r["me_status"].split(":")[0] for r in recs if r["me_status"] != "ok"],
                      dtype=object).value_counts()
    for why, k in no_me.items():
        log.append((f"  no usable bottom-camera ME: {why}", int(k), np.nan))
    me = [r for r in recs if r["me_status"] == "ok"]
    log.append(("with usable bottom-camera ME (section 6)", len(me),
                len({r["subject_id"] for r in me})))
    roles = {s: {"da": d, "ne": n, "side": side}
             for s, d, n, side in zip(kept["ses_idx"], kept["da"], kept["ne"], kept["side"])}
    if verbose:
        print_log(log)
    return recs, roles


def poor_fit_sessions(roots, fallback=POOR_FIT_FALLBACK, log=None):
    """Sessions (``ses_idx``) flagged ``poor_model_fit`` in the ``df_sess_<subject>.csv`` files
    of ``roots``; if none of them has the column, those of ``fallback`` (same ``ses_idx``).

    The files repeat sessions (one row per curation entry); a session counts as flagged if any
    of its rows is True.
    """
    log = [] if log is None else log
    for src in (_roots(roots), [fallback] if fallback else []):
        files = [os.path.join(r, f) for r in src if os.path.isdir(r)
                 for f in sorted(os.listdir(r)) if f.startswith("df_sess_") and f.endswith(".csv")]
        tabs = [pd.read_csv(f, usecols=lambda c: c in ("ses_idx", "poor_model_fit")) for f in files]
        tabs = [t for t in tabs if "poor_model_fit" in t]
        if tabs:
            d = pd.concat(tabs, ignore_index=True)
            flag = d.groupby("ses_idx")["poor_model_fit"].apply(
                lambda x: bool(x.fillna(False).astype(bool).any()))
            out = set(flag.index[flag])
            log.append((f"poor_model_fit flag read from {', '.join(map(str, src))}: sessions flagged",
                        len(out), np.nan))
            return out
    log.append(("poor_model_fit flag: not found, nothing dropped", 0, np.nan))
    return set()


def make_pairs(recs, roles):
    """The task model's session ``pair`` dicts (:func:`shared.task_model.as_pair`): ``da``,
    ``ne`` z-scored, ``me`` (None without usable ME), ``t0``, ``fs``, ``trials``."""
    return [tm.as_pair(r, roles[r["ses_idx"]]) for r in recs]


# --------------------------------------------------------------------------------------
# 0. per-trial table
# --------------------------------------------------------------------------------------
def trial_table(pairs):
    """Section 0: :func:`shared.task_model.trial_measures` of every session, concatenated
    (``{sig}_pre``, ``{sig}_<window>`` for ``RESP_WINS``, ``{sig}_lat``, ``{sig}_peak``,
    ``trial_frac``, ``rewarded``, ``responded``, ``subject``, ``session``)."""
    return pd.concat([tm.trial_measures(p, RESP_WINS, BASELINE_WIN, LATENCY_WIN) for p in pairs],
                     ignore_index=True)


def response_trials(trials, log=None, poor_fit=()):
    """Section 0's response trials: responded, no extra water, with ``RPE_COL``, ``da_full``
    and ``ne_full``; sessions with flat RPE removed; ``rpe_x_rew`` / ``rpe_x_unrew`` added.

    Returns ``(resp, rpe_sd)``: ``rpe_sd`` is each session's smaller within-outcome RPE SD
    (``flat`` marks those below ``MIN_RPE_SD``).
    """
    log = [] if log is None else log
    extra = trials["responded"] & trials["extra_reward"].astype(bool)
    log.append(("trials (all pair sessions)", len(trials), trials["subject"].nunique()))
    log.append(("  responded", int(trials["responded"].sum()), np.nan))
    log.append(("  responded with extra (unearned) water, excluded", int(extra.sum()), np.nan))
    cand = trials[trials["responded"] & ~extra]
    resp = cand.dropna(subset=[RPE_COL, "da_full", "ne_full"]).copy()
    log.append((f"  missing {RPE_COL}, da_full or ne_full, excluded", len(cand) - len(resp), np.nan))
    bad = resp["session"].isin(set(poor_fit))
    if bad.any():
        log.append((f"  poor_model_fit, excluded: {', '.join(sorted(resp.loc[bad, 'session'].unique()))}",
                    int(bad.sum()), resp.loc[bad, "subject"].nunique()))
    log.append(("  sessions before / after the poor_model_fit drop",
                f"{resp['session'].nunique()} / {resp.loc[~bad, 'session'].nunique()}",
                f"{resp['subject'].nunique()} / {resp.loc[~bad, 'subject'].nunique()}"))
    resp = resp[~bad]
    rpe_sd = resp.groupby(["session", "rewarded"])[RPE_COL].std().unstack().min(axis=1)
    flat = rpe_sd.index[rpe_sd < MIN_RPE_SD]
    for s in flat:
        log.append((f"  flat RPE (within-outcome SD {rpe_sd[s]:.3f} < {MIN_RPE_SD}): {s}",
                    int((resp["session"] == s).sum()), np.nan))
    resp = resp[~resp["session"].isin(flat)].copy()
    resp["rpe_x_rew"] = resp[RPE_COL] * resp["rewarded"]
    resp["rpe_x_unrew"] = resp[RPE_COL] * (~resp["rewarded"])
    log.append(("response trials with an RPE estimate (sections 1-4)", len(resp),
                resp["subject"].nunique()))
    log.append(("  sessions", resp["session"].nunique(), resp["subject"].nunique()))
    rpe_sd = rpe_sd.rename("min_within_outcome_rpe_sd").to_frame()
    rpe_sd["flat"] = rpe_sd.iloc[:, 0] < MIN_RPE_SD
    return resp, rpe_sd


# --------------------------------------------------------------------------------------
# 1. outcome responses and RPE terms
# --------------------------------------------------------------------------------------
def outcome_traces(pairs, subjects, poor_fit=()):
    """Section 1's traces: per animal, the mean z around the outcome (rewarded, unrewarded)
    or the go cue (``ignored (cue)``), and by within-session RPE tercile per outcome
    (``rew RPE0`` ...; each trial's pre-cue baseline subtracted). Sessions need >= 3 trials
    in a group, outcomes >= 3 trials per bin. Sessions in ``poor_fit`` enter the outcome
    traces, not the RPE terciles.

    Returns ``{(sig, group): (subjects, (n_animals, len(LAGS)))}``.
    """
    peth = {}
    for subj in subjects:
        acc = {}
        for p in (p for p in pairs if p["subject"] == subj):
            tr = p["trials"]
            responded = (tr["animal_response"] < 2).to_numpy()
            rewarded = tr["earned_reward"].astype(bool).to_numpy() & responded
            out = tr["reward_outcome_time_in_session"].to_numpy()
            cue = tr["goCue_start_time_in_session"].to_numpy()
            rpe = tr[RPE_COL].to_numpy(dtype=float, copy=True)
            rpe[tr["extra_reward"].astype(bool).to_numpy()] = np.nan  # extra water out of the split
            groups = {"rewarded": (out, rewarded), "unrewarded": (out, responded & ~rewarded),
                      "ignored (cue)": (cue, ~responded)}
            for cls, m_cls in (("rew", rewarded), ("unrew", responded & ~rewarded)):
                if p["session"] in poor_fit:  # outcome traces only, no RPE split
                    continue
                v = rpe[m_cls & np.isfinite(rpe)]
                if len(v) < 3 * N_RPE_BINS:
                    continue
                edges = np.quantile(v, np.linspace(0, 1, N_RPE_BINS + 1))
                b = np.digitize(rpe, edges[1:-1])
                for k in range(N_RPE_BINS):
                    groups[f"{cls} RPE{k}"] = (out, m_cls & np.isfinite(rpe) & (b == k))
            for sig in ("da", "ne"):
                z = su.zscore(p[sig])
                pre = su.window_mean_grid(z, p["t0"], FS, cue, *BASELINE_WIN)
                for key, (times, m) in groups.items():
                    if m.sum() >= 3:
                        seg = su.peri_event_grid(z, p["t0"], FS, times[m], LAGS)
                        if "RPE" in key:  # tercile traces: per-trial pre-cue baseline removed
                            seg = seg - pre[m][:, None]
                        acc.setdefault((sig, key), []).append(np.nanmean(seg, 0))
        for k, v in acc.items():
            peth.setdefault(k, ([], []))
            peth[k][0].append(subj)
            peth[k][1].append(np.mean(v, 0))
    return {k: (s, np.stack(v)) for k, (s, v) in peth.items()}


def rpe_terms(resp, windows=None, nuisance=None):
    """Section 1: :func:`shared.task_model.fit_rpe_terms` per session, signal and window.

    ``windows`` (names; default ``RESP_WINS``) and ``nuisance`` (default ``RPE_NUISANCE``) are
    for the table path (step 2); the defaults are fip_16's.

    Returns ``(sessions, animals, summary)``: ``sessions`` tidy (``subject, session, sig,
    window, intercept, reward, rpe_rew, rpe_unrew, response_time, trial_frac, n``);
    ``animals`` the animal means; ``summary`` mean over animals, Wilcoxon p, animals positive.
    """
    windows = list(RESP_WINS) if windows is None else list(windows)
    nuisance = RPE_NUISANCE if nuisance is None else list(nuisance)
    rows = []
    for (subj, sess), g in resp.groupby(["subject", "session"]):
        for sig in ("da", "ne"):
            for w in windows:
                s = tm.fit_rpe_terms(g, f"{sig}_{w}", RPE_COL, nuisance)
                rows.append(dict(subject=subj, session=sess, sig=sig, window=w, **s))
    sess = pd.DataFrame(rows)
    animal = sess.groupby(["subject", "sig", "window"])[["intercept"] + TERMS].mean()
    rows = []
    for (sig, w), g in animal.groupby(level=["sig", "window"]):
        for term in TERMS:
            m, p, n = st.wilcoxon_animals(g[term])
            rows.append(dict(signal=sig, window=w, term=term, mean=m, p=p, n_animals=n,
                             n_positive=int((g[term] > 0).sum())))
    return sess, animal, pd.DataFrame(rows).set_index(["signal", "window", "term"])


# --------------------------------------------------------------------------------------
# 2. coefficients over time
# --------------------------------------------------------------------------------------
def coef_timecourse(pairs, resp, subjects):
    """Section 2: the RPE regression at every lag of ``TR_LAGS`` after the outcome, per session
    (>= ``TC_MIN_TRIALS`` response trials), with the pre-cue baseline subtracted or as a
    covariate; session coefficients averaged within animal.

    Returns ``(coef, summary)``: ``coef`` = ``{(mode, sig, term): (n_animals, len(TR_LAGS))}``
    (animals in ``subjects`` order, those with a session), ``summary`` the mean coefficient in
    each ``TC_PARTS`` part per animal: mean, Wilcoxon p, animals positive.
    """
    coef = {}
    for subj in subjects:
        acc = {}
        for p in (p for p in pairs if p["subject"] == subj):
            g = resp[resp.session == p["session"]]
            if len(g) < TC_MIN_TRIALS:
                continue
            g = g.dropna(subset=RPE_NUISANCE + ["da_pre", "ne_pre"])
            r = g["rewarded"].to_numpy(float)
            rpe = g[RPE_COL].to_numpy(float)
            X0 = np.c_[np.ones(len(g)), r, rpe * r, rpe * (1 - r), g[RPE_NUISANCE].to_numpy(float)]
            for sig in ("da", "ne"):
                z = su.zscore(p[sig])
                Y = su.peri_event_grid(z, p["t0"], FS, g["reward_outcome_time_in_session"], TR_LAGS)
                pre = g[f"{sig}_pre"].to_numpy()
                ok = np.isfinite(Y).all(1)
                for mode in BASELINE_MODES:
                    X, YY = (X0, Y - pre[:, None]) if mode == "subtracted" else (np.c_[X0, pre], Y)
                    beta, *_ = np.linalg.lstsq(X[ok], YY[ok], rcond=None)
                    for k, term in enumerate(("intercept", "reward", "rpe_rew", "rpe_unrew")):
                        acc.setdefault((mode, sig, term), []).append(beta[k])
        for key, v in acc.items():
            coef.setdefault(key, []).append(np.mean(v, 0))
    coef = {k: np.stack(v) for k, v in coef.items()}
    rows = []
    for mode in BASELINE_MODES:
        for sig in ("da", "ne"):
            for term in ("rpe_rew", "rpe_unrew"):
                for name, (a, b) in TC_PARTS.items():
                    v = coef[(mode, sig, term)][:, (TR_LAGS >= a) & (TR_LAGS < b)].mean(1)
                    m, pv, n = st.wilcoxon_animals(v)
                    rows.append(dict(baseline=mode, signal=sig, term=term, part=f"{name} {a}-{b} s",
                                     mean=m, p=pv, n_positive=int((v > 0).sum()), n_animals=n))
    summary = pd.DataFrame(rows).set_index(["signal", "term", "part", "baseline"]).sort_index()
    return coef, summary


# --------------------------------------------------------------------------------------
# 3. DA vs NE coefficients
# --------------------------------------------------------------------------------------
def _corr(df, a, b, min_n=11):
    """Pearson r of two columns over complete rows (NaN below ``min_n`` rows); as the flat
    ``stats_utils.corr``."""
    d = df[[a, b]].dropna()
    if len(d) < min_n:
        return np.nan, np.nan
    res = stats.pearsonr(d[a], d[b])
    return float(res[0]), float(res[1])


def tuning(rpe_sess, resp, windows=None, nuisance=None):
    """Section 3: DA's vs NE's outcome and RPE coefficients.

    Returns ``(trial_sessions, trial_animals, coef, coef_centred, coef_animal, summary)``:
    trial level per session and animal (one column per window); the coefficients wide
    (index ``subject, session, window``; columns ``(term, sig)``), centred within animal, and
    animal means; ``summary`` per window and level.
    """
    windows = list(RESP_WINS) if windows is None else list(windows)
    nuisance = RPE_NUISANCE if nuisance is None else list(nuisance)
    coef = rpe_sess.pivot_table(index=["subject", "session", "window"], columns="sig", values=TERMS)
    rows = []
    for (subj, sess), g in resp.groupby(["subject", "session"]):
        g = g.dropna(subset=nuisance)
        r = g["rewarded"].to_numpy(float)
        rpe = g[RPE_COL].to_numpy(float)
        X = np.c_[r, rpe * r, rpe * (1 - r)]
        d = dict(subject=subj, session=sess)
        for w in windows:
            pred = {sig: X @ coef.loc[(subj, sess, w), [(t, sig) for t in TERMS]].to_numpy(float)
                    for sig in ("da", "ne")}
            d[w] = _corr(pd.DataFrame(pred), "da", "ne")[0]
        rows.append(d)
    trial_sess = pd.DataFrame(rows)
    trial_animal = st.animal_means(trial_sess, windows, by_session=False)
    coef_centred = coef - coef.groupby(level=["subject", "window"]).transform("mean")
    coef_animal = coef.groupby(level=["subject", "window"]).mean()
    rows = []
    for w in windows:
        m, p, n = st.wilcoxon_animals(trial_animal[w])
        rows.append(dict(window=w, level="trial", term="outcome + RPE fit", r=m, p=p, n=n))
        for level, tbl in (("session (within animal)", coef_centred), ("animal", coef_animal)):
            t = tbl.xs(w, level="window")
            for term in TERMS:
                rr, pp = stats.spearmanr(t[(term, "da")], t[(term, "ne")])
                rows.append(dict(window=w, level=level, term=term, r=rr, p=pp, n=len(t)))
    summary = pd.DataFrame(rows).set_index(["window", "level", "term"])
    return trial_sess, trial_animal, coef, coef_centred, coef_animal, summary


# --------------------------------------------------------------------------------------
# 4. trial coupling beyond outcome and RPE
# --------------------------------------------------------------------------------------
def trial_coupling(resp, windows=None):
    """Section 4: DA-NE r of the outcome responses per session (``total``, within
    ``rewarded`` / ``unrewarded``, ``residual`` after ``RPE_COVS`` per session).

    Returns ``(resp, sessions, animals, summary)``; ``resp`` is a copy with the
    ``{sig}_{w}_resid`` columns.
    """
    windows = list(RESP_WINS) if windows is None else list(windows)
    resp = resp.copy()
    for w in windows:
        for sig in ("da", "ne"):
            resp[f"{sig}_{w}_resid"] = tm.residualize(resp, f"{sig}_{w}", RPE_COVS)
    rows = []
    for (subj, sess), g in resp.groupby(["subject", "session"]):
        d = dict(subject=subj, session=sess)
        for w in windows:
            d[f"total_{w}"] = _corr(g, f"da_{w}", f"ne_{w}")[0]
            d[f"rewarded_{w}"] = _corr(g[g.rewarded], f"da_{w}", f"ne_{w}")[0]
            d[f"unrewarded_{w}"] = _corr(g[~g.rewarded], f"da_{w}", f"ne_{w}")[0]
            d[f"residual_{w}"] = _corr(g, f"da_{w}_resid", f"ne_{w}_resid")[0]
        rows.append(d)
    sess = pd.DataFrame(rows)
    cols = [c for c in sess if c not in ("subject", "session")]
    animal = st.animal_means(sess, cols, by_session=False)
    rows = []
    for c in animal:
        m, p, n = st.wilcoxon_animals(animal[c])
        kind, w = c.split("_", 1)  # kinds have no "_"; table window names do
        rows.append(dict(window=w, correlation=kind, mean_r=m, p=p,
                         n_positive=int((animal[c] > 0).sum()), n=n))
    return resp, sess, animal, pd.DataFrame(rows).set_index(["window", "correlation"])


def coupling_controls(resp, log=None, windows=None, controls=None):
    """Section 4b: residual DA-NE r with each of ``CONTROLS`` added to the outcome + RPE model,
    on the trials that have every control.

    Returns ``(sessions, animals, summary)``; ``summary`` has the change against outcome + RPE.
    """
    log = [] if log is None else log
    windows = list(RESP_WINS) if windows is None else list(windows)
    CONTROLS = globals()["CONTROLS"] if controls is None else controls  # noqa: N806
    ctrl = resp.dropna(subset=sorted({c for v in CONTROLS.values() for c in v})).copy()
    log.append(("4b: response trials with every control", len(ctrl), ctrl["subject"].nunique()))
    for name, extra_covs in CONTROLS.items():
        for w in windows:
            for sig in ("da", "ne"):
                ctrl[f"{sig}_{w}_{name}"] = tm.residualize(ctrl, f"{sig}_{w}", RPE_COVS + extra_covs)
    rows = []
    for (subj, sess), g in ctrl.groupby(["subject", "session"]):
        d = dict(subject=subj, session=sess)
        for name in CONTROLS:
            for w in windows:
                d[f"{name}|{w}"] = _corr(g, f"da_{w}_{name}", f"ne_{w}_{name}")[0]
        rows.append(d)
    sess = pd.DataFrame(rows)
    animal = st.animal_means(sess, [c for c in sess if "|" in c], by_session=False)
    rows = []
    for w in windows:
        base = animal[f"outcome + RPE|{w}"]
        for name in CONTROLS:
            v = animal[f"{name}|{w}"]
            m, p, n = st.wilcoxon_animals(v)
            dm, dp = ((0.0, np.nan) if name == "outcome + RPE"
                      else st.wilcoxon_animals(v - base)[:2])
            rows.append(dict(window=w, model=name, mean_r=m, p=p, n_positive=int((v > 0).sum()),
                             n=n, change_vs_outcome_rpe=dm, p_change=dp))
    return sess, animal, pd.DataFrame(rows).set_index(["window", "model"])


# --------------------------------------------------------------------------------------
# 5. pre-cue baselines
# --------------------------------------------------------------------------------------
BL_COLS = ["da_value", "ne_value", "r_raw", "r_resid", "r_slow"]


def baselines(trials, log=None, poor_fit=()):
    """Section 5: pre-cue baselines against ``Q_sum`` and DA-NE baseline r (raw, after
    ``Q_sum`` + trial position, ``BL_WINDOW``-trial running mean), on every trial with both
    baselines and ``Q_sum``.

    Returns ``(sessions, animals, summary, by_value)``; ``by_value`` is the mean baseline per
    animal and within-session ``Q_sum`` quintile (``q_bin`` 0-4).
    """
    log = [] if log is None else log
    bl = trials.dropna(subset=["da_pre", "ne_pre", "Q_sum"]).copy()
    bad = bl["session"].isin(set(poor_fit))
    log.append(("5: sessions before / after the poor_model_fit drop",
                f"{bl['session'].nunique()} / {bl.loc[~bad, 'session'].nunique()}",
                f"{bl['subject'].nunique()} / {bl.loc[~bad, 'subject'].nunique()}"))
    bl = bl[~bad].copy()
    log.append(("5: trials with both baselines and Q_sum", len(bl), bl["subject"].nunique()))
    log.append(("  sessions", bl["session"].nunique(), bl["subject"].nunique()))
    for sig in ("da", "ne"):
        bl[f"{sig}_pre_resid"] = tm.residualize(bl, f"{sig}_pre", ["Q_sum", "trial_frac"])
        bl[f"{sig}_pre_c"] = bl.groupby("session")[f"{sig}_pre"].transform(lambda x: x - x.mean())
        bl[f"{sig}_pre_slow"] = bl.groupby("session")[f"{sig}_pre_c"].transform(
            lambda x: x.rolling(BL_WINDOW, center=True, min_periods=BL_WINDOW // 2).mean())
    rows = []
    for (subj, sess), g in bl.groupby(["subject", "session"]):
        rows.append(dict(subject=subj, session=sess,
                         da_value=stats.spearmanr(g.da_pre, g.Q_sum)[0],
                         ne_value=stats.spearmanr(g.ne_pre, g.Q_sum)[0],
                         r_raw=_corr(g, "da_pre", "ne_pre")[0],
                         r_resid=_corr(g, "da_pre_resid", "ne_pre_resid")[0],
                         r_slow=_corr(g, "da_pre_slow", "ne_pre_slow")[0]))
    sess = pd.DataFrame(rows)
    animal = st.animal_means(sess, BL_COLS, by_session=False)
    rows = []
    for c in animal:
        m, p, n = st.wilcoxon_animals(animal[c])
        rows.append(dict(measure=c, mean=m, p=p, n_positive=int((animal[c] > 0).sum()), n=n))
    bl["q_bin"] = bl.groupby("session")["Q_sum"].transform(
        lambda x: pd.qcut(x.rank(method="first"), N_Q_BINS, labels=False))
    by_value = bl.groupby(["subject", "session", "q_bin"])[["da_pre", "ne_pre"]].mean() \
                 .groupby(level=["subject", "q_bin"]).mean()
    return sess, animal, pd.DataFrame(rows).set_index("measure"), by_value


# --------------------------------------------------------------------------------------
# 6. RPE terms with ME as a covariate
# --------------------------------------------------------------------------------------
def _report(df, cols):
    """Mean +- SEM over animals and Wilcoxon p, one row per column of an animal table."""
    rows = []
    for c in cols:
        m, p, n = st.wilcoxon_animals(df[c])
        rows.append(dict(measure=c, mean=m, sem=df[c].std(ddof=1) / np.sqrt(df[c].notna().sum()),
                         p=p, n=n, n_positive=int((df[c] > 0).sum())))
    return rows


def me_terms(me_pairs, log=None, poor_fit=()):
    """Section 6 on the sessions with ME: per trial, the mean of DA, NE and ME over
    ``OUTCOME_WIN`` after the outcome minus the pre-cue baseline; their outcome and RPE terms;
    DA and NE again with ``me_out`` as a covariate.

    Returns ``(sessions, animals, summary, traces)``: ``traces`` =
    ``{outcome: (subjects, (n_animals, len(ETA_LAGS)))}``, ME around the outcome.
    """
    log = [] if log is None else log
    rows, out_traces = [], {o: [] for o in OUT_COLOR}
    for p in me_pairs:
        tr = tm.trial_measures(p, {"out": OUTCOME_WIN}, baseline=BASELINE_WIN)
        cue = tr["goCue_start_time_in_session"].to_numpy()
        out = tr["reward_outcome_time_in_session"].to_numpy()
        me = p["me"]
        tr["me_pre"] = su.window_mean_grid(me, p["t0"], FS, cue, *BASELINE_WIN)
        tr["me_out"] = su.window_mean_grid(me, p["t0"], FS, out, *OUTCOME_WIN) - tr["me_pre"]
        tr = tr[tr["responded"] & ~(tr["extra_reward"].fillna(0) > 0)]
        for o, m in (("rewarded", tr["rewarded"]), ("unrewarded", ~tr["rewarded"])):
            out_traces[o].append((p["subject"], np.nanmean(
                su.peri_event_grid(me, p["t0"], FS, tr.loc[m, "reward_outcome_time_in_session"],
                                   ETA_LAGS), 0)))
        # Added guard (not in fip_16): a session with no finite RPE would otherwise be fit on
        # zero rows (coefficients 0); fip_16's sessions all have RPE, so its numbers are unchanged.
        if p["session"] in poor_fit:
            log.append((f"  6: poor_model_fit, left out: {p['session']}", 1, np.nan))
            continue
        if not np.isfinite(pd.to_numeric(tr[RPE_COL], errors="coerce")).any():
            log.append((f"  6: no {RPE_COL}, left out: {p['session']}", 1, np.nan))
            continue
        if tr.groupby("rewarded")[RPE_COL].std().min() < MIN_RPE_SD:
            log.append((f"  6: flat RPE, left out: {p['session']}", 1, np.nan))
            continue
        r = dict(subject=p["subject"], session=p["session"], n_trials=len(tr))
        for s in SIG:
            b = tm.fit_rpe_terms(tr, f"{s}_out", covariates=RPE_NUISANCE)
            r.update({f"{s}_{t}": b[t] for t in TERMS})
        for s in ("da", "ne"):
            b = tm.fit_rpe_terms(tr, f"{s}_out", covariates=RPE_NUISANCE + ["me_out"])
            r.update({f"{s}_{t}_withME": b[t] for t in TERMS})
            r[f"{s}_me_beta"] = b["me_out"]
        rows.append(r)
    sess = pd.DataFrame(rows)
    log.append(("6: sessions in the ME RPE fits", len(sess), sess["subject"].nunique()))
    animal = st.animal_means(sess, [c for c in sess if c not in ("subject", "session", "n_trials")],
                             by_session=False)
    for s in ("da", "ne"):
        for t in TERMS:
            animal[f"{s}_{t}_change"] = animal[f"{s}_{t}_withME"] - animal[f"{s}_{t}"]
    S = [dict(block="RPE terms of DA, NE and ME", **r)
         for r in _report(animal, [f"{s}_{t}" for s in SIG for t in TERMS])]
    S += [dict(block="DA and NE terms with ME as a covariate, and the ME coefficient", **r)
          for r in _report(animal, [f"{s}_{t}_withME" for s in ("da", "ne") for t in TERMS]
                           + ["da_me_beta", "ne_me_beta"])]
    S += [dict(block="change in DA and NE terms when ME is added", **r)
          for r in _report(animal, [f"{s}_{t}_change" for s in ("da", "ne") for t in TERMS])]
    traces = {}
    for o, v in out_traces.items():
        if v:
            subj, tr_ = zip(*v)
            traces[o] = st.group_means(tr_, subj)
        else:
            traces[o] = ([], np.empty((0, len(ETA_LAGS))))
    return sess, animal, pd.DataFrame(S).set_index(["block", "measure"]), traces


# --------------------------------------------------------------------------------------
# 7. numbers
# --------------------------------------------------------------------------------------
def _row(section, measure, values):
    v = pd.Series(values).to_numpy(float)
    m, p, n = st.wilcoxon_animals(v)
    sem = np.nanstd(v, ddof=1) / np.sqrt(n) if n > 1 else np.nan
    return dict(section=section, measure=measure, mean=m, sem=sem, p=p,
                animals_positive=f"{int((v > 0).sum())}/{n}", n_animals=n)


def numbers_table(res):
    """Section 7: one row per measure: mean over animals, SEM, Wilcoxon p, animals positive
    (fip_16 rounds mean to 3 and p to 4 digits for display; not rounded here)."""
    ra = res["rpe_animals"]
    S = [_row("1", f"{s.upper()} {TERM_LABEL[t]}, 0–2 s", ra.xs((s, "full"), level=["sig", "window"])[t])
         for s in ("da", "ne") for t in TERMS]
    S += [_row("3", f"trial-level r of outcome + RPE predictions, {w}", res["tuning_trial_animals"][w])
          for w in RESP_WINS]
    S += [_row("4", f"{k} r, outcome response 0–2 s", res["coupling_animals"][f"{k}_full"])
          for k in ("total", "rewarded", "unrewarded", "residual")]
    S += [_row("4b", f"residual r, {n}", res["controls_animals"][f"{n}|full"])
          for n in CONTROLS if n != "outcome + RPE"]
    ba = res["baseline_animals"]
    S += [_row("5", "DA baseline vs value ρ", ba["da_value"]),
          _row("5", "NE baseline vs value ρ", ba["ne_value"]),
          _row("5", "baseline r, trial-by-trial", ba["r_raw"]),
          _row("5", "baseline r | value, trial position", ba["r_resid"]),
          _row("5", f"baseline r, {BL_WINDOW}-trial mean", ba["r_slow"])]
    ma = res["me_animals"]
    if len(ma):
        S += [_row("6", f"{s.upper()} {TERM_LABEL[t]}", ma[f"{s}_{t}"]) for s in SIG for t in TERMS]
        S += [_row("6", f"{s.upper()} {TERM_LABEL[t]}: change with ME", ma[f"{s}_{t}_change"])
              for s in ("da", "ne") for t in TERMS]
    return pd.DataFrame(S).set_index(["section", "measure"])


# --------------------------------------------------------------------------------------
# run
# --------------------------------------------------------------------------------------
def _tidy_traces(d, lags, keys):
    """``{key: (subjects, (n_animals, n_lags))}`` -> long table (key columns, subject, lag_s,
    value)."""
    rows = []
    for k, (subj, arr) in d.items():
        kk = k if isinstance(k, tuple) else (k,)
        for s, y in zip(subj, arr):
            rows.append(pd.DataFrame({**dict(zip(keys, kk)), "subject": s, "lag_s": lags,
                                      "value": y}))
    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()


def run(recs, roles, log=None, verbose=False, poor_fit=()):
    """Sections 0-7 on loaded records (all pair sessions; section 6 uses those with ME).

    ``poor_fit``: sessions left out of everything that uses the model's RPE or Q_sum
    (section 1's terciles and terms, 2, 3, 4, 4b, 5, and section 6's fits; the outcome
    traces of sections 1 and 6 keep them). Empty by default (fip_16's behaviour);
    :func:`main` passes :func:`poor_fit_sessions` when ``DROP_POOR_FIT``.

    Returns a dict of tidy tables and the arrays the plots use; ``log`` gets N at each
    filter.
    """
    poor_fit = set(poor_fit)
    log = [] if log is None else log
    t_start = time.time()
    pairs = make_pairs(recs, roles)
    me_pairs = [p for p, r in zip(pairs, recs) if r["me_status"] == "ok"]
    subjects = sorted({p["subject"] for p in pairs})
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="Mean of empty slice")
        warnings.filterwarnings("ignore", message="Sample size too small")
        warnings.filterwarnings("ignore", message="Exact p-value calculation")
        warnings.filterwarnings("ignore", message="An input array is constant")
        warnings.filterwarnings("ignore", category=RuntimeWarning)
        trials = trial_table(pairs)
        resp, rpe_sd = response_trials(trials, log, poor_fit)
        peth = outcome_traces(pairs, subjects, poor_fit)
        rpe_sess, rpe_animal, rpe_summary = rpe_terms(resp)
        tc, tc_summary = coef_timecourse(pairs, resp, subjects)
        n_tc = sum(int((resp["session"] == p["session"]).sum() >= TC_MIN_TRIALS) for p in pairs)
        log.append((f"2: sessions with >= {TC_MIN_TRIALS} response trials", n_tc,
                    len({p["subject"] for p in pairs
                         if (resp["session"] == p["session"]).sum() >= TC_MIN_TRIALS})))
        tuning_sess, tuning_animal, coef, coef_c, coef_a, tuning_summary = tuning(rpe_sess, resp)
        resp, coup_sess, coup_animal, coup_summary = trial_coupling(resp)
        ctrl_sess, ctrl_animal, ctrl_summary = coupling_controls(resp, log)
        bl_sess, bl_animal, bl_summary, bl_by_value = baselines(trials, log, poor_fit)
        me_sess, me_animal, me_summary, me_traces = me_terms(me_pairs, log, poor_fit)
    cand = [p for p in pairs if p["subject"] == EXAMPLE_SUBJECT] or pairs
    ex = max(cand, key=lambda p: len(p["trials"]))
    res = dict(
        trials=trials, resp=resp, rpe_sd=rpe_sd, subjects=subjects, n_animals=len(subjects),
        n_sessions=len(pairs), n_me_sessions=len(me_pairs),
        n_me_animals=len({p["subject"] for p in me_pairs}),
        outcome_traces=peth, rpe_sessions=rpe_sess, rpe_animals=rpe_animal,
        rpe_summary=rpe_summary, tc_coef=tc, tc_summary=tc_summary,
        tuning_trial_sessions=tuning_sess, tuning_trial_animals=tuning_animal, coef=coef,
        coef_centred=coef_c, coef_animal=coef_a, tuning_summary=tuning_summary,
        coupling_sessions=coup_sess, coupling_animals=coup_animal, coupling_summary=coup_summary,
        controls_sessions=ctrl_sess, controls_animals=ctrl_animal, controls_summary=ctrl_summary,
        baseline_sessions=bl_sess, baseline_animals=bl_animal, baseline_summary=bl_summary,
        baseline_by_value=bl_by_value, me_sessions=me_sess, me_animals=me_animal,
        me_summary=me_summary, me_traces=me_traces, example=ex["session"],
        poor_fit=sorted(poor_fit & {p["session"] for p in pairs}))
    res["numbers"] = numbers_table(res)
    res["outcome_traces_tidy"] = _tidy_traces(peth, LAGS, ["sig", "group"])
    res["tc_coef_tidy"] = _tidy_traces(
        {k: (subjects_with_tc(pairs, resp, subjects), v) for k, v in tc.items()}, TR_LAGS,
        ["baseline", "sig", "term"])
    res["me_traces_tidy"] = _tidy_traces(me_traces, ETA_LAGS, ["outcome"])
    if verbose:
        print(f"  run done ({time.time() - t_start:.0f} s)", flush=True)
    return res


def subjects_with_tc(pairs, resp, subjects):
    """Animals that enter section 2 (a session with >= ``TC_MIN_TRIALS`` response trials), in
    the order of :func:`coef_timecourse`'s rows."""
    return [s for s in subjects
            if any((resp["session"] == p["session"]).sum() >= TC_MIN_TRIALS
                   for p in pairs if p["subject"] == s)]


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


def _mean_sem(ax, x, arr, color, label, ls="-"):
    arr = np.atleast_2d(np.asarray(arr, float))
    if arr.size == 0:
        return
    m, sem, _ = st.mean_sem(arr)
    ax.plot(x, m, color=color, lw=1.6, ls=ls, label=label)
    if len(arr) > 1:
        ax.fill_between(x, m - sem, m + sem, color=color, alpha=0.2, lw=0)


def plot_outcome(ax, res, sig):
    """Section 1 a/e: raw z around the outcome by outcome, and around the go cue on trials
    without a response."""
    d = res["outcome_traces"]
    for key, col, lab, ls in (("rewarded", OUT_COLOR["rewarded"], "rewarded", "-"),
                              ("unrewarded", "0.35", "unrewarded", "-"),
                              ("ignored (cue)", IGNORED_COLOR, "ignored (cue-aligned)", "--")):
        if (sig, key) in d:
            _mean_sem(ax, LAGS, d[(sig, key)][1], col, lab, ls)
    ax.axvline(0, color="k", lw=0.5)
    ax.set_xlabel("time from outcome (s)")
    ax.set_ylabel("z")
    ax.set_title(SIG_LABEL[sig], loc="left")
    ax.legend(fontsize=7)
    _style_ax(ax)


def plot_rpe_terciles(ax, res, sig, cls):
    """Section 1 b/c/f/g: z minus the pre-cue baseline by within-session RPE tercile
    (``cls`` ``rew`` or ``unrew``)."""
    cmap = plt.cm.Reds if cls == "rew" else plt.cm.Greys
    cols = cmap(np.linspace(0.4, 0.9, N_RPE_BINS) if cls == "rew" else np.linspace(0.35, 0.85, N_RPE_BINS))
    for k in range(N_RPE_BINS):
        key = (sig, f"{cls} RPE{k}")
        if key in res["outcome_traces"]:
            _mean_sem(ax, LAGS, res["outcome_traces"][key][1], cols[k],
                      ["low", "mid", "high"][k] + " RPE")
    ax.axvline(0, color="k", lw=0.5)
    ax.set_xlabel("time from outcome (s)")
    ax.set_ylabel("z − pre-cue baseline")
    ax.set_title(f"{sig.upper()}, {'rewarded' if cls == 'rew' else 'unrewarded'}, by RPE tercile",
                 loc="left")
    ax.legend(fontsize=7)
    _style_ax(ax)


def plot_rpe_strip(ax, res, sig, window="full"):
    """Section 1 d/h: per-animal outcome and RPE coefficients in one window."""
    g = res["rpe_animals"].xs((sig, window), level=["sig", "window"])
    a, b = RESP_WINS[window]
    _strip(ax, g, TERMS, [TERM_LABEL[t] for t in TERMS],
           [OUT_COLOR["rewarded"], OUT_COLOR["rewarded"], "0.35"], "coefficient (z)",
           title=f"{sig.upper()} response {a:g}–{b:g} s")


def plot_coef_timecourse(ax, res, mode, sig):
    """Section 2: RPE coefficients at every lag after the outcome, mean +- SEM over animals;
    dots where Wilcoxon p < 0.05."""
    for term, col, lab in (("rpe_rew", OUT_COLOR["rewarded"], "RPE | rewarded"),
                           ("rpe_unrew", "0.35", "RPE | unrewarded")):
        A = res["tc_coef"][(mode, sig, term)]
        _mean_sem(ax, TR_LAGS, A, col, lab)
        p_t = np.array([st.wilcoxon_animals(A[:, k])[1] for k in range(A.shape[1])])
        y_dot = -0.9 if term == "rpe_rew" else -1.0
        ax.scatter(TR_LAGS[p_t < 0.05], np.full((p_t < 0.05).sum(), y_dot), s=4, color=col)
    ax.axhline(0, color=_NEUTRAL, lw=0.8, ls=":")
    ax.axvline(0, color="k", lw=0.5)
    for (a, b), shade in zip(TC_PARTS.values(), (0.06, 0.03)):
        ax.axvspan(a, b, color="k", alpha=shade, lw=0)
    ax.set_xlabel("time from outcome (s)")
    ax.set_ylabel("coefficient (z per unit RPE)")
    ax.set_title(f"{SIG_LABEL[sig]}, baseline {mode}", loc="left")
    ax.legend(fontsize=7, loc="upper right")
    _style_ax(ax)


def plot_tuning_trial(ax, res):
    """Section 3a: trial-level DA-NE r of the outcome + RPE predictions per window."""
    _strip(ax, res["tuning_trial_animals"], list(RESP_WINS),
           [f"{w}\n{a:g}–{b:g} s" for w, (a, b) in RESP_WINS.items()], [ACCENT] * 3,
           "DA–NE r of outcome + RPE predictions", title="trial level")
    ax.set_ylim(top=1.05)


def plot_tuning_scatter(ax, res, level, term, window="full"):
    """Section 3 b-g: DA vs NE coefficient (``level`` ``session (within animal)`` or
    ``animal``)."""
    tbl = res["coef_centred"] if level.startswith("session") else res["coef_animal"]
    t = tbl.xs(window, level="window")
    ses = level.startswith("session")
    ax.scatter(t[(term, "da")], t[(term, "ne")], s=14 if ses else 28, color="0.3",
               edgecolor="none", alpha=0.6 if ses else 1)
    ax.axhline(0, color=_NEUTRAL, lw=0.8, ls=":")
    ax.axvline(0, color=_NEUTRAL, lw=0.8, ls=":")
    rr, pp = res["tuning_summary"].loc[(window, level, term), ["r", "p"]]
    xlab = "centred" if ses else "animal mean"
    ax.set_xlabel(f"DA {TERM_LABEL[term]} ({xlab})")
    ax.set_ylabel(f"NE {TERM_LABEL[term]} ({xlab})")
    ax.set_title(f"{level.split()[0]}: ρ = {rr:.2f}, p = {pp:.3g}", loc="left")
    _style_ax(ax)


def plot_coupling_example(ax, res):
    """Section 4a: one session's DA vs NE responses 0-2 s, by outcome."""
    g = res["resp"][res["resp"]["session"] == res["example"]]
    for rew, col, lab in ((True, OUT_COLOR["rewarded"], "rewarded"), (False, "0.45", "unrewarded")):
        h = g[g.rewarded == rew]
        ax.scatter(h["ne_full"], h["da_full"], s=6, color=col, alpha=0.5, label=lab,
                   edgecolor="none")
    ax.set_xlabel("NE response 0–2 s (z)")
    ax.set_ylabel("DA response 0–2 s (z)")
    ax.set_title(f"one session ({res['example']})", loc="left")
    ax.legend(fontsize=7, markerscale=2)
    _style_ax(ax)


def plot_coupling(ax, res, window="full"):
    """Section 4b: total, within-outcome and residual DA-NE r per animal."""
    kinds = ["total", "rewarded", "unrewarded", "residual"]
    _strip(ax, res["coupling_animals"], [f"{k}_{window}" for k in kinds],
           ["total", "within\nrewarded", "within\nunrewarded", "residual\n(after outcome\n+ RPE)"],
           ["k", OUT_COLOR["rewarded"], "0.45", ACCENT], "DA–NE r across trials",
           title=f"response {RESP_WINS[window][0]:g}–{RESP_WINS[window][1]:g} s after outcome")


def plot_residual_by_window(ax, res):
    """Section 4c: residual r in the early and late windows."""
    _strip(ax, res["coupling_animals"], ["residual_early", "residual_late"],
           ["early\n0–0.5 s", "late\n0.5–2 s"], [ACCENT] * 2, "residual r",
           title="residual correlation by window")


def plot_controls(ax, res, window):
    """Section 4b: residual r with each control added, one window."""
    a, b = RESP_WINS[window]
    _strip(ax, res["controls_animals"], [f"{n}|{window}" for n in CONTROLS],
           ["outcome\n+ RPE", "+ response\ntime", "+ trial\nposition", "+ both\nbaselines"],
           [ACCENT] + ["0.35"] * 3, "residual r", title=f"{window} {a:g}–{b:g} s")


def plot_baseline_value(ax, res):
    """Section 5a: pre-cue baseline by within-session Q_sum quintile, mean +- SEM over
    animals."""
    for sig in ("da", "ne"):
        c = res["baseline_by_value"][f"{sig}_pre"].unstack("q_bin")
        m_, se, _ = st.mean_sem(c)
        ax.errorbar(np.arange(N_Q_BINS) + 1, m_, se, color=SIG_COLOR[sig], marker="o", ms=4,
                    capsize=2, label=sig.upper())
    ax.set_xlabel("total value Q_sum (within-session quintile)")
    ax.set_ylabel("pre-cue baseline (z)")
    ax.set_title("baseline vs value", loc="left")
    ax.legend()
    _style_ax(ax)


def plot_baseline_value_strip(ax, res):
    """Section 5b: Spearman rho of baseline vs Q_sum per animal."""
    _strip(ax, res["baseline_animals"], ["da_value", "ne_value"], ["DA", "NE"],
           [SIG_COLOR["da"], SIG_COLOR["ne"]], "Spearman ρ, baseline vs Q_sum",
           title="value in the baseline, per animal")


def plot_baseline_coupling(ax, res):
    """Section 5c: DA-NE r of the baselines."""
    _strip(ax, res["baseline_animals"], ["r_raw", "r_resid", "r_slow"],
           ["trial-by-trial", "| value, trial pos.", f"{BL_WINDOW}-trial mean"], ["k"] * 3,
           "DA–NE r of baselines", title="baseline coupling")


def plot_me_outcome(ax, res):
    """Section 6a: ME around the outcome by outcome."""
    for o in OUT_COLOR:
        _mean_sem(ax, ETA_LAGS, res["me_traces"][o][1], OUT_COLOR[o], o)
    ax.axvline(0, color="k", lw=0.5)
    ax.axvspan(*OUTCOME_WIN, color="0.9", lw=0, zorder=0)
    ax.set_xlabel("time from outcome (s)")
    ax.set_ylabel(f"ME ({ME_UNIT})")
    ax.set_title("ME after the outcome", loc="left")
    ax.legend(fontsize=7)
    _style_ax(ax)


def plot_me_terms(ax, res):
    """Section 6b: ME's outcome and RPE terms per animal."""
    _strip(ax, res["me_animals"], [f"me_{t}" for t in TERMS], [TERM_LABEL[t] for t in TERMS],
           [ME_COLOR] * 3, f"coefficient ({ME_UNIT})", title="ME outcome and RPE terms")


def plot_terms_with_me(ax, res, sig):
    """Section 6c/d: DA or NE terms without and with ME as a covariate."""
    cols = [c for t in TERMS for c in (f"{sig}_{t}", f"{sig}_{t}_withME")]
    labels = [lab for t in TERMS for lab in (TERM_LABEL[t], f"{TERM_LABEL[t]}, + ME")]
    _strip(ax, res["me_animals"], cols, labels, [SIG_COLOR[sig], NULL_COLOR] * 3,
           "coefficient (z)", title=f"{sig.upper()} terms without / with ME")


def fig_outcome_rpe(res):
    fig = plt.figure(figsize=(15, 8.5))
    gs = GridSpec(2, 4, figure=fig, hspace=0.5, wspace=0.35)
    for i, sig in enumerate(("da", "ne")):
        plot_outcome(fig.add_subplot(gs[i, 0]), res, sig)
        plot_rpe_terciles(fig.add_subplot(gs[i, 1]), res, sig, "rew")
        plot_rpe_terciles(fig.add_subplot(gs[i, 2]), res, sig, "unrew")
        plot_rpe_strip(fig.add_subplot(gs[i, 3]), res, sig)
    fig.suptitle("1. Outcome responses and RPE coding in DA and NE "
                 f"(mean ± SEM over {res['n_animals']} animals)", x=0.01, ha="left")
    return fig


def fig_rpe_timecourse(res):
    fig, axes = plt.subplots(2, 2, figsize=(13, 8), sharey=True, sharex=True)
    for row, mode in enumerate(BASELINE_MODES):
        for col, sig in enumerate(("da", "ne")):
            plot_coef_timecourse(axes[row, col], res, mode, sig)
    fig.suptitle("2. Time-resolved RPE coefficients within each outcome "
                 "(+ = RPE-like, − = scales with choice value)", x=0.01, ha="left")
    return fig


def fig_tuning(res):
    fig = plt.figure(figsize=(15, 7.5))
    gs = GridSpec(2, 4, figure=fig, hspace=0.55, wspace=0.4)
    plot_tuning_trial(fig.add_subplot(gs[:, 0]), res)
    for i, level in enumerate(("session (within animal)", "animal")):
        for j, term in enumerate(TERMS):
            plot_tuning_scatter(fig.add_subplot(gs[i, 1 + j]), res, level, term)
    fig.suptitle("3. DA vs NE outcome and RPE coefficients, response 0–2 s "
                 "(top: one point per session, bottom: one per animal)", x=0.01, ha="left")
    return fig


def fig_trial_coupling(res):
    fig = plt.figure(figsize=(15, 4.6))
    gs = GridSpec(1, 3, figure=fig, width_ratios=[1, 1.2, 1], wspace=0.35)
    plot_coupling_example(fig.add_subplot(gs[0]), res)
    plot_coupling(fig.add_subplot(gs[1]), res)
    plot_residual_by_window(fig.add_subplot(gs[2]), res)
    fig.suptitle("4. Trial-by-trial coupling of DA and NE outcome responses", x=0.01, ha="left")
    return fig


def fig_controls(res):
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.6), sharey=True)
    for ax, w in zip(axes, RESP_WINS):
        plot_controls(ax, res, w)
    fig.suptitle("4b. DA–NE residual correlation with each control added to the outcome + RPE "
                 "model", x=0.01, ha="left")
    return fig


def fig_baselines(res):
    fig = plt.figure(figsize=(16, 4.6))
    gs = GridSpec(1, 3, figure=fig, wspace=0.35, top=0.82)
    plot_baseline_value(fig.add_subplot(gs[0]), res)
    plot_baseline_value_strip(fig.add_subplot(gs[1]), res)
    plot_baseline_coupling(fig.add_subplot(gs[2]), res)
    fig.suptitle("5. Pre-cue baselines: value and DA–NE coupling", x=0.01, ha="left")
    return fig


def fig_rpe_movement(res):
    fig = plt.figure(figsize=(17, 4.8))
    gs = GridSpec(1, 4, figure=fig, wspace=0.45, top=0.8, width_ratios=[1, 1, 1.2, 1.2])
    plot_me_outcome(fig.add_subplot(gs[0]), res)
    plot_me_terms(fig.add_subplot(gs[1]), res)
    plot_terms_with_me(fig.add_subplot(gs[2]), res, "da")
    plot_terms_with_me(fig.add_subplot(gs[3]), res, "ne")
    fig.suptitle(f"6. RPE coding and movement ({res['n_me_animals']} animals, "
                 f"{len(res['me_sessions'])} sessions)", x=0.01, ha="left")
    return fig


# ======================================================================================
# Step 2: the S-4 trial table path (``source="table"``, the default of :func:`main`)
# ======================================================================================
# Per-trial values come from the S-4 table (:mod:`shared.trial_table`): window means after the
# outcome minus the trial's pre-cue baseline (``<window>_bs``, the standard; ``raw`` as an
# option), ``baseline_precue``, ``rt`` (go cue -> first lick) and the trial flags. Trials:
# ``kept`` (responded, no auto water, not the trial after auto water). Selection: the site rule
# per signal for the single-signal sections (1, 2, baseline vs value, 6), the pair rule for the
# DA-NE sections (3, 4, 4b, baseline coupling). The traces and the coefficients at every lag
# (sections 1, 2) are read from the session grid, on the same trials.

#: where ``python -m shared.trial_table`` wrote the table
TABLE_DIR = "/root/capsule/scratch/dane/s4/trial_table"
#: S-4 window sets (s from the outcome); ``data_A`` is method A, chosen per region on all the
#: data (circular until S-4b)
WINDOW_SETS = ["early_0_0.5", "late_0.5_2", "full_0_2", "rachel_0.33_1", "rachel_0.33_1.5", "data_A"]
WINDOW_LABEL = {"early_0_0.5": "early\n0–0.5", "late_0.5_2": "late\n0.5–2", "full_0_2": "full\n0–2",
                "rachel_0.33_1": "Rachel\n0.33–1", "rachel_0.33_1.5": "Rachel\n0.33–1.5",
                "data_A": "data A"}
#: window values: ``bs`` = minus the trial's pre-cue baseline (standard), ``raw`` = not
VALUE_KINDS = ("bs", "raw")
#: ME trace of section 6 (``shared.trial_table.ME_TRACES``); ``ME_side``, ``ME_whiskerpad``
ME_TRACE = "ME_bottom"
ME_TRACE_CAMERA = {"ME_bottom": "BottomCamera", "ME_side": "SideCameraRight",
                   "ME_whiskerpad": "SideCameraRight"}
#: RPE nuisance terms on the table: lick RT (go cue -> choice lick; equals df_trials'
#: ``response_time``, checked in m7_rpe_coding_step2_check.py) and trial position
TABLE_NUISANCE = ["rt", "trial_frac"]
TABLE_CONTROLS = {
    "outcome + RPE": [],
    "+ response time": ["rt"],
    "+ trial position": ["trial_frac"],
    "+ both baselines": ["da_pre", "ne_pre"],
}
#: regions of the single-signal sections (DA: latNAcc, medNAcc; NE: PL), in display order
SITE_REGIONS = ["latNAcc", "PL", "medNAcc"]
REGION_LABEL = {"latNAcc": "DA latNAcc", "PL": "NE PL", "medNAcc": "DA medNAcc", "ME": "ME"}
REGION_COLOR = {"latNAcc": SIG_COLOR["da"], "PL": SIG_COLOR["ne"], "medNAcc": "#56B4E9",
                "ME": ME_COLOR}
#: default source of :func:`main`: ``"table"`` (step 2) or ``"notebook"`` (step 1, fip_16)
SOURCE = "table"
#: worker processes for reading the session grid
N_JOBS = 5

_TRIAL_KEEP = ["ses_idx", "trial", "go_cue", "outcome", "next_cue", "responded", "auto_water",
               "after_auto_water", "RPE_earned", "Q_sum", "rt", "trial_frac"]


def load_table(table_dir=TABLE_DIR):
    """``(trials, signals, windows)`` of the S-4 table; ``trials`` gains ``trial_frac``
    (position in the session over every trial, 0-1, as :func:`shared.task_model.trial_measures`)."""
    from shared import trial_table as s4
    trials, signals = s4.load(table_dir)
    trials = trials.sort_values(["ses_idx", "trial"]).reset_index(drop=True)
    k = trials.groupby("ses_idx").cumcount()
    n = trials.groupby("ses_idx")["trial"].transform("size")
    trials["trial_frac"] = k / np.maximum(n - 1, 1)
    return trials, signals, s4.load_windows(table_dir)


def _count(df, step, log, unit="site"):
    """Append ``(step, rows, animals)`` plus sites and sessions to ``log``."""
    n_units = df[unit].nunique() if unit in df else np.nan
    log.append((f"{step}  [{len(df)} rows; {n_units} {unit}s; {df['ses_idx'].nunique()} sessions]",
                len(df), df["subject"].nunique()))


def site_trials(trials, signals, keep, log=None, poor_fit=(), label="", windows=WINDOW_SETS):
    """Per-trial rows (one per site x session x trial) for the (``ses_idx``, ``signal``) pairs
    in ``keep``, filtered as step 1 filters, with N at every step.

    Filters: kept trials (responded, minus auto water, minus the trial after auto water);
    ``RPE_earned`` present; ``poor_fit`` sessions out; sessions with flat RPE (within-outcome
    SD < ``MIN_RPE_SD``) out; the baseline and every window value finite (so all windows use
    the same trials).

    Returns ``(resp, kept)``: ``resp`` after every filter, ``kept`` after the trial flags and
    the ``poor_fit`` drop only (section 5's input). Columns: ``subject, session, ses_idx, site,
    region, signal, trial, rewarded, RPE_earned, Q_sum, rt, trial_frac, go_cue, outcome,
    pre`` (= ``baseline_precue``), ``<window>`` (baseline-subtracted) and ``<window>_raw``,
    ``rpe_x_rew``, ``rpe_x_unrew`` (``resp`` only).
    """
    log = [] if log is None else log
    poor_fit = set(poor_fit)
    cols = ["ses_idx", "trial", "subject", "site", "region", "signal", "kept", "rewarded",
            "baseline_precue"] + [f"{w}_bs" for w in windows] + list(windows)
    sg = signals.merge(keep[["ses_idx", "signal"]].drop_duplicates(), on=["ses_idx", "signal"])[cols]
    d = sg.merge(trials[_TRIAL_KEEP], on=["ses_idx", "trial"], how="left")
    d = d.rename(columns={"baseline_precue": "pre", **{w: f"{w}_raw" for w in windows}})
    d = d.rename(columns={f"{w}_bs": w for w in windows})
    d["session"] = d["ses_idx"]
    me = d["region"] == "ME"  # the table names an ME site by its trace; make it one per animal
    d.loc[me, "site"] = d.loc[me, "subject"].astype(str) + "|" + d.loc[me, "signal"]
    p = f"{label}: " if label else ""
    _count(d, f"{p}trials (site x session x trial)", log)
    _count(d[d["responded"]], f"{p}  responded", log)
    log.append((f"{p}  - auto water / - trial after auto water",
                f"{int(d['auto_water'].sum())} / {int(d['after_auto_water'].sum())}", np.nan))
    d = d[d["kept"]].copy()
    _count(d, f"{p}  kept", log)
    bad = d["session"].isin(poor_fit)
    if bad.any():
        log.append((f"{p}  - poor_model_fit sessions: {', '.join(sorted(d.loc[bad, 'session'].unique()))}",
                    int(bad.sum()), d.loc[bad, "subject"].nunique()))
    kept = d[~bad].copy()
    _count(kept, f"{p}  kept, poor_model_fit out (section 5 input)", log)
    r = kept.dropna(subset=[RPE_COL])
    _count(r, f"{p}  with {RPE_COL}", log)
    sd = r.drop_duplicates(["session", "trial"]).groupby(["session", "rewarded"])[RPE_COL].std() \
          .unstack().min(axis=1)
    flat = sd.index[sd < MIN_RPE_SD]
    for s in flat:
        log.append((f"{p}  - flat RPE (within-outcome SD {sd[s]:.3f}): {s}",
                    int((r["session"] == s).sum()), np.nan))
    r = r[~r["session"].isin(flat)]
    _count(r, f"{p}  RPE not flat", log)
    r = r.dropna(subset=["pre"] + list(windows)).copy()
    _count(r, f"{p}  baseline and every window value finite = response trials", log)
    r["rpe_x_rew"] = r[RPE_COL] * r["rewarded"]
    r["rpe_x_unrew"] = r[RPE_COL] * (~r["rewarded"])
    return r, kept


def _site_animal(sess, keys, cols):
    """session rows -> site means -> animal means (each site counts once within its animal)."""
    site = sess.groupby(keys + ["subject", "site"])[cols].mean()
    animal = site.groupby(level=keys + ["subject"]).mean()
    return site, animal


def _summarise(animal, keys, cols, sites=None):
    """Mean over animals, SEM, Wilcoxon p, animals positive, per group of ``keys``."""
    rows = []
    for k, g in animal.groupby(level=keys if len(keys) > 1 else keys[0]):
        k = k if isinstance(k, tuple) else (k,)
        for c in cols:
            v = g[c].to_numpy(float)
            m, p, n = st.wilcoxon_animals(v)
            sem = np.nanstd(v, ddof=1) / np.sqrt(n) if n > 1 else np.nan
            d = dict(zip(keys, k), term=c, mean=m, sem=sem, p=p, n_animals=n,
                     n_positive=int((v > 0).sum()))
            if sites is not None:
                d["n_sites"] = int(sites.xs(k, level=keys)[c].notna().sum()) if len(keys) else np.nan
            rows.append(d)
    return pd.DataFrame(rows)


def site_rpe_terms(resp, windows=WINDOW_SETS, kinds=VALUE_KINDS, nuisance=TABLE_NUISANCE):
    """Section 1 on the table: :func:`shared.task_model.fit_rpe_terms` per site x session,
    window and value kind; site means, animal means, summary (by region)."""
    rows = []
    for (subj, site, reg, sess), g in resp.groupby(["subject", "site", "region", "session"]):
        for kind in kinds:
            for w in windows:
                y = w if kind == "bs" else f"{w}_raw"
                b = tm.fit_rpe_terms(g, y, RPE_COL, nuisance)
                rows.append(dict(subject=subj, site=site, region=reg, session=sess, kind=kind,
                                 window=w, **b))
    sess = pd.DataFrame(rows)
    keys = ["region", "kind", "window"]
    site, animal = _site_animal(sess, keys, ["intercept"] + TERMS)
    summary = _summarise(animal, keys, TERMS, site)
    return sess, site, animal, summary


# ---- the grid (sections 1 traces, 2) ---------------------------------------------------
def _load_chunk(args):
    sel, roots = args
    recs = fsn.load_sessions(sel, roots, fs=FS, window=Z_WINDOW, me_root=None,
                             trial_cols=fsn.TRIAL_COLS, verbose=False)
    for r in recs:  # only the z-scored traces are used
        r.pop("dff", None)
        r.pop("lick_events", None)
    return recs


def load_grid(load_rows, data_dir, n_jobs=N_JOBS):
    """Every recorded FIP channel of the sessions in ``load_rows`` on the stored-rows grid
    (as the S-4 table read them, so z is the table's), in ``n_jobs`` processes.
    Returns ``{ses_idx: record}``."""
    from concurrent.futures import ProcessPoolExecutor
    ses = sorted(load_rows["ses_idx"].unique())
    chunks = [load_rows[load_rows["ses_idx"].isin(ses[i::n_jobs])] for i in range(n_jobs)]
    chunks = [(c, _roots(data_dir)) for c in chunks if len(c)]
    with ProcessPoolExecutor(min(n_jobs, len(chunks))) as ex:
        recs = [r for part in ex.map(_load_chunk, chunks) for r in part]
    return {r["ses_idx"]: r for r in recs}


def grid_traces(grid, kept, resp, trials):
    """Section 1's traces on the table's trials, per region: raw z around the outcome
    (rewarded, unrewarded kept trials), around the go cue (trials without a response), and
    z minus the table's pre-cue baseline by within-session RPE tercile (response trials).
    session -> site -> animal means. Returns ``{(region, group): (subjects, array)}``."""
    acc = {}
    ign = trials[~trials["responded"]]
    for (subj, site, reg, ses), g in kept.groupby(["subject", "site", "region", "session"]):
        rec = grid.get(ses)
        if rec is None:
            continue
        z = rec["z"][g["signal"].iloc[0]]
        groups = {"rewarded": (g["outcome"], g["rewarded"].to_numpy(), None),
                  "unrewarded": (g["outcome"], ~g["rewarded"].to_numpy(), None)}
        cue = ign.loc[ign["ses_idx"] == ses, "go_cue"]
        groups["ignored (cue)"] = (cue, np.ones(len(cue), bool), None)
        r = resp[(resp["site"] == site) & (resp["session"] == ses)]
        rpe = r[RPE_COL].to_numpy(float)
        for cls, m_cls in (("rew", r["rewarded"].to_numpy()), ("unrew", ~r["rewarded"].to_numpy())):
            v = rpe[m_cls]
            if len(v) < 3 * N_RPE_BINS:
                continue
            edges = np.quantile(v, np.linspace(0, 1, N_RPE_BINS + 1))
            b = np.digitize(rpe, edges[1:-1])
            for k in range(N_RPE_BINS):
                groups[f"{cls} RPE{k}"] = (r["outcome"], m_cls & (b == k), r["pre"].to_numpy())
        for key, (times, m, pre) in groups.items():
            if m.sum() >= 3:
                seg = su.peri_event_grid(z, rec["t0"], FS, np.asarray(times, float)[m], LAGS)
                if pre is not None:
                    seg = seg - pre[m][:, None]
                acc.setdefault((reg, key), []).append((subj, site, np.nanmean(seg, 0)))
    out = {}
    for key, v in acc.items():
        subj, site, arr = zip(*v)
        sites, s_mean = st.group_means(arr, site)
        s_subj = [s.split("|")[0] for s in sites]
        out[key] = st.group_means(s_mean, s_subj)
    return out


def grid_timecourse(grid, resp, nuisance=TABLE_NUISANCE):
    """Section 2 on the table's response trials: the RPE regression at every lag of
    ``TR_LAGS`` per site x session (>= ``TC_MIN_TRIALS`` trials), baseline (the table's)
    subtracted or a covariate; session -> site -> animal means.

    Returns ``(coef, summary)``: ``coef = {(mode, region, term): (subjects, array)}``."""
    acc = {}
    for (subj, site, reg, ses), g in resp.groupby(["subject", "site", "region", "session"]):
        rec = grid.get(ses)
        if rec is None or len(g) < TC_MIN_TRIALS:
            continue
        g = g.dropna(subset=nuisance)
        r = g["rewarded"].to_numpy(float)
        rpe = g[RPE_COL].to_numpy(float)
        X0 = np.c_[np.ones(len(g)), r, rpe * r, rpe * (1 - r), g[nuisance].to_numpy(float)]
        z = rec["z"][g["signal"].iloc[0]]
        Y = su.peri_event_grid(z, rec["t0"], FS, g["outcome"].to_numpy(float), TR_LAGS)
        pre = g["pre"].to_numpy(float)
        ok = np.isfinite(Y).all(1)
        for mode in BASELINE_MODES:
            X, YY = (X0, Y - pre[:, None]) if mode == "subtracted" else (np.c_[X0, pre], Y)
            beta, *_ = np.linalg.lstsq(X[ok], YY[ok], rcond=None)
            for k, term in enumerate(("intercept", "reward", "rpe_rew", "rpe_unrew")):
                acc.setdefault((mode, reg, term), []).append((site, beta[k]))
    coef = {}
    for key, v in acc.items():
        site, arr = zip(*v)
        sites, s_mean = st.group_means(arr, site)
        coef[key] = st.group_means(s_mean, [s.split("|")[0] for s in sites])
    rows = []
    for (mode, reg, term), (subj, A) in coef.items():
        if term not in ("reward", "rpe_rew", "rpe_unrew"):
            continue
        for name, (a, b) in TC_PARTS.items():
            v = A[:, (TR_LAGS >= a) & (TR_LAGS < b)].mean(1)
            m, pv, n = st.wilcoxon_animals(v)
            rows.append(dict(region=reg, term=term, part=f"{name} {a}-{b} s", baseline=mode,
                             mean=m, p=pv, n_positive=int((v > 0).sum()), n_animals=n))
    return coef, pd.DataFrame(rows).set_index(["region", "term", "part", "baseline"]).sort_index()


# ---- pair sections (3, 4, 4b, 5 coupling) ------------------------------------------
def pair_wide(long, roles):
    """Site rows of the pair sessions -> one row per trial with ``da_<w>``, ``ne_<w>``,
    ``da_pre``, ``ne_pre`` (trials that both signals have)."""
    per = []
    for ses, rl in roles.items():
        g = long[long["ses_idx"] == ses]
        if g.empty:
            continue
        da, ne = g[g["signal"] == rl["da"]], g[g["signal"] == rl["ne"]]
        vals = [c for c in g if c in WINDOW_SETS or c == "pre"]
        a = da.set_index("trial")
        b = ne.set_index("trial")[vals]
        w = a.drop(columns=vals + ["site", "region", "signal"]).join(
            a[vals].add_prefix("da_").join(b.add_prefix("ne_"), how="inner"), how="inner")
        per.append(w.reset_index())
    return pd.concat(per, ignore_index=True)


def site_baselines(kept):
    """Section 5, single signal: Spearman of the pre-cue baseline against ``Q_sum`` per site x
    session, site -> animal means by region; the mean baseline per ``Q_sum`` quintile."""
    bl = kept.dropna(subset=["pre", "Q_sum"]).copy()
    rows = []
    for (subj, site, reg, ses), g in bl.groupby(["subject", "site", "region", "session"]):
        rows.append(dict(subject=subj, site=site, region=reg, session=ses, n=len(g),
                         value_rho=stats.spearmanr(g["pre"], g["Q_sum"])[0]))
    sess = pd.DataFrame(rows)
    site, animal = _site_animal(sess, ["region"], ["value_rho"])
    summary = _summarise(animal, ["region"], ["value_rho"], site)
    bl["q_bin"] = bl.groupby(["site", "session"])["Q_sum"].transform(
        lambda x: pd.qcut(x.rank(method="first"), N_Q_BINS, labels=False))
    by_value = bl.groupby(["region", "subject", "site", "session", "q_bin"])["pre"].mean() \
                 .groupby(level=["region", "subject", "site", "q_bin"]).mean() \
                 .groupby(level=["region", "subject", "q_bin"]).mean()
    return sess, animal, summary, by_value


# ---- section 6 on the table --------------------------------------------------------
def table_me_terms(resp, me_resp, me_trace=ME_TRACE, windows=WINDOW_SETS, nuisance=TABLE_NUISANCE):
    """Section 6 on the table, per window: each FIP site x session's terms without and with
    the trial's ME (same window; ``data_A``: ME's own method-A window) as a covariate, and
    ME's own terms per ME session. ``resp`` = FIP sites with ME (site rule, need_me);
    ``me_resp`` = the ME rows (``signal == me_trace``).

    Returns ``(fip_sess, fip_animal, me_sess, me_animal, summary)``.
    """
    me_cols = me_resp[["session", "trial"] + list(windows)].rename(
        columns={w: f"me_{w}" for w in windows})
    d = resp.merge(me_cols, on=["session", "trial"], how="inner")
    rows = []
    for (subj, site, reg, ses), g in d.groupby(["subject", "site", "region", "session"]):
        for w in windows:
            b0 = tm.fit_rpe_terms(g, w, RPE_COL, nuisance)
            b1 = tm.fit_rpe_terms(g, w, RPE_COL, nuisance + [f"me_{w}"])
            r = dict(subject=subj, site=site, region=reg, session=ses, window=w, n=b1["n"],
                     me_beta=b1[f"me_{w}"])
            for t in TERMS:
                r[t] = b0[t]
                r[f"{t}_withME"] = b1[t]
                r[f"{t}_change"] = b1[t] - b0[t]
            rows.append(r)
    fip_sess = pd.DataFrame(rows)
    cols = TERMS + [f"{t}_withME" for t in TERMS] + [f"{t}_change" for t in TERMS] + ["me_beta"]
    fip_site, fip_animal = _site_animal(fip_sess, ["region", "window"], cols)
    rows = []
    for (subj, ses), g in me_resp.groupby(["subject", "session"]):
        for w in windows:
            b = tm.fit_rpe_terms(g, w, RPE_COL, nuisance)
            rows.append(dict(subject=subj, site=g["site"].iloc[0], region="ME", session=ses,
                             window=w, **{t: b[t] for t in TERMS}, n=b["n"]))
    me_sess = pd.DataFrame(rows)
    me_site, me_animal = _site_animal(me_sess, ["region", "window"], TERMS)
    summary = pd.concat([_summarise(fip_animal, ["region", "window"], cols, fip_site),
                         _summarise(me_animal, ["region", "window"], TERMS, me_site)],
                        ignore_index=True)
    return fip_sess, fip_animal, me_sess, me_animal, summary


def table_me_traces(table_dir, me_trace, sessions):
    """ME around the outcome by outcome (kept trials) from the table's ``traces.pkl``:
    session -> animal means. Returns ``{outcome: (subjects, array)}`` on
    ``shared.trial_table.LAGS``."""
    tp = pd.read_pickle(os.path.join(table_dir, "traces.pkl"))
    tp = tp[(tp["signal"] == me_trace) & tp["ses_idx"].isin(set(sessions))]
    return {o: st.group_means(list(g["trace"]), list(g["subject"])) for o, g in tp.groupby("cond")}


# ---- headline -------------------------------------------------------------------------
def _hrow(section, rule, measure, window, v, ss=None):
    """One headline row; ``ss`` = the session (x site) rows behind it, for the n columns."""
    v = pd.Series(v).to_numpy(float)
    m, p, n = st.wilcoxon_animals(v)
    sem = np.nanstd(v, ddof=1) / np.sqrt(n) if n > 1 else np.nan
    has = ss is not None and len(ss)
    return dict(section=section, rule=rule, measure=measure, window=window, mean=m, sem=sem, p=p,
                animals_positive=f"{int((v > 0).sum())}/{n}", n_animals=n,
                n_sites=ss["site"].nunique() if has and "site" in ss else np.nan,
                n_sessions=ss["session"].nunique() if has else np.nan,
                n_site_sessions=len(ss) if has and "site" in ss else np.nan)


def headline_table(res):
    """One row per measure and window: mean over animals, SEM, Wilcoxon p, animals positive."""
    S = []
    ra, rs = res["rpe_animals"], res["rpe_sessions"]
    for w in WINDOW_SETS:
        for reg in SITE_REGIONS:
            for t in TERMS:
                key = (reg, "bs", w)
                if key not in ra.index.droplevel("subject"):
                    continue
                g = ra.xs(key, level=["region", "kind", "window"])[t]
                ss = rs[(rs.region == reg) & (rs.kind == "bs") & (rs.window == w)]
                S.append(_hrow("1", "site", f"{REGION_LABEL[reg]} {TERM_LABEL[t]}", w, g, ss))
        S.append(_hrow("3", "pair", "trial-level r of outcome + RPE predictions", w,
                       res["tuning_trial_animals"][w], res["tuning_trial_sessions"]))
        for k in ("total", "rewarded", "unrewarded", "residual"):
            S.append(_hrow("4", "pair", f"DA–NE r, {k}", w, res["coupling_animals"][f"{k}_{w}"],
                           res["coupling_sessions"]))
        S.append(_hrow("4b", "pair", "DA–NE residual r, + both baselines", w,
                       res["controls_animals"][f"+ both baselines|{w}"], res["controls_sessions"]))
        fa, ms = res["me_fip_animals"], res["me_fip_sessions"]
        for reg in ("latNAcc", "PL"):
            if (reg, w) not in fa.index.droplevel("subject"):
                continue
            g = fa.xs((reg, w), level=["region", "window"])
            ss = ms[(ms.region == reg) & (ms.window == w)]
            for t in TERMS:
                S.append(_hrow("6", "site, ME", f"{REGION_LABEL[reg]} {TERM_LABEL[t]}", w, g[t], ss))
                S.append(_hrow("6", "site, ME", f"{REGION_LABEL[reg]} {TERM_LABEL[t]}: change with ME",
                               w, g[f"{t}_change"], ss))
        ma, mss = res["me_own_animals"], res["me_own_sessions"]
        g = ma.xs(("ME", w), level=["region", "window"])
        ss = mss[mss.window == w]
        for t in TERMS:
            S.append(_hrow("6", "ME site", f"ME {TERM_LABEL[t]}", w, g[t], ss))
    ba = res["site_baseline_animals"]
    for reg in SITE_REGIONS:
        if reg in ba.index.get_level_values("region"):
            bs = res["site_baseline_sessions"]
            S.append(_hrow("5", "site", f"{REGION_LABEL[reg]} baseline vs Q_sum ρ", "pre-cue",
                           ba.xs(reg, level="region")["value_rho"], bs[bs.region == reg]))
    pa = res["baseline_animals"]
    for c, lab in (("r_raw", "baseline r, trial-by-trial"), ("r_resid", "baseline r | value, trial position"),
                   ("r_slow", f"baseline r, {BL_WINDOW}-trial mean")):
        S.append(_hrow("5", "pair", f"DA–NE {lab}", "pre-cue", pa[c], res["baseline_sessions"]))
    return pd.DataFrame(S)


# ---- run ------------------------------------------------------------------------------
def run_table(table, data_dir, table_dir=TABLE_DIR, me_root=ME_ROOT, me_trace=ME_TRACE,
              subjects=None, poor_fit=(), log=None, n_jobs=N_JOBS, grid=True, verbose=True):
    """Step 2: every section on the S-4 table, site rule per signal for single-signal
    sections and the pair rule for the DA-NE sections.

    ``table`` is the session table of ``data_dir``. ``grid=False`` skips the sections read
    from the session grid (traces, coefficients at every lag). Returns a dict of tables.
    """
    from shared.motion_energy import me_sessions
    from shared.sites import select_sites_with_me
    from shared import config as cfg
    log = [] if log is None else log
    t_start = time.time()
    poor_fit = set(poor_fit)
    trials, signals, windows = load_table(table_dir)
    if subjects is not None:
        keep_s = {str(s) for s in subjects}
        trials = trials[trials["subject"].astype(str).isin(keep_s)]
        signals = signals[signals["subject"].astype(str).isin(keep_s)]
    camera = ME_TRACE_CAMERA[me_trace]
    me_ok = set(me_sessions(me_root, camera))

    def keep_of(chans):
        k = pd.DataFrame([(s, c) for s, cs in chans.items() for c in cs], columns=["ses_idx", "signal"])
        k["signal"] = k["signal"].map(cfg.fip_key)
        return k

    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", category=RuntimeWarning)
        warnings.filterwarnings("ignore", message="An input array is constant")
        # site rule, FIP only (sections 1, 2, 5 value)
        log.append(("== site rule (every session with the channel counts; FIP-only sections)", np.nan, np.nan))
        sites, load_rows, chans = select_sites_with_me(table, me_ok, subjects, need_me=False, log=log)
        resp, kept = site_trials(trials, signals, keep_of(chans), log, poor_fit, "site rule")
        rpe_sess, rpe_site, rpe_animal, rpe_summary = site_rpe_terms(resp)
        bl_s_sess, bl_s_animal, bl_s_summary, bl_s_value = site_baselines(kept)
        # site rule with ME (section 6)
        log.append((f"== site rule with ME ({camera}; only sessions with usable ME count)", np.nan, np.nan))
        sites_me, _, chans_me = select_sites_with_me(table, me_ok, subjects, need_me=True, log=log)
        resp_me, _ = site_trials(trials, signals, keep_of(chans_me), log, poor_fit, "site rule, ME")
        log.append((f"== ME as a site ({me_trace}; >= {cfg.MIN_SESSIONS} sessions with usable ME)", np.nan, np.nan))
        rmap = dict(cfg.REGION_MAP)
        rmap[me_trace] = "ME"
        msites, _, mchans = select_sites_with_me(
            table, me_ok, subjects, need_me=True, me_channel=me_trace, region_map=rmap,
            channel_order=list(cfg.CHANNEL_ORDER) + [cfg.fip_key(me_trace)],
            regions=["ME"], log=log)
        me_keep = pd.DataFrame([(s, me_trace) for s, cs in mchans.items() if me_trace in
                                [cfg.fip_key(c) for c in cs]], columns=["ses_idx", "signal"])
        me_resp, _ = site_trials(trials, signals, me_keep, log, poor_fit, f"{me_trace}")
        fip_me_sess, fip_me_animal, me_own_sess, me_own_animal, me_summary = table_me_terms(
            resp_me, me_resp, me_trace)
        me_traces = table_me_traces(table_dir, me_trace, me_keep["ses_idx"])
        # pair rule (sections 3, 4, 4b, 5 coupling)
        log.append(("== pair rule (DA-NE sections)", np.nan, np.nan))
        kept_pairs, animals = select_pairs(table, subjects, log=log)
        roles = {s: {"da": cfg.fip_key(d), "ne": cfg.fip_key(n), "side": side}
                 for s, d, n, side in zip(kept_pairs["ses_idx"], kept_pairs["da"], kept_pairs["ne"],
                                          kept_pairs["side"])}
        pkeep = pd.DataFrame([(s, r[k]) for s, r in roles.items() for k in ("da", "ne")],
                             columns=["ses_idx", "signal"])
        presp_long, pkept_long = site_trials(trials, signals, pkeep, log, poor_fit, "pair rule")
        presp, pkept = pair_wide(presp_long, roles), pair_wide(pkept_long, roles)
        log.append(("pair rule: response trials with DA and NE", len(presp), presp["subject"].nunique()))
        log.append(("  sessions", presp["session"].nunique(), presp["subject"].nunique()))
        p_rpe_sess, p_rpe_animal, p_rpe_summary = rpe_terms(presp, WINDOW_SETS, TABLE_NUISANCE)
        tuning_sess, tuning_animal, coef, coef_c, coef_a, tuning_summary = tuning(
            p_rpe_sess, presp, WINDOW_SETS, TABLE_NUISANCE)
        presp, coup_sess, coup_animal, coup_summary = trial_coupling(presp, WINDOW_SETS)
        ctrl_sess, ctrl_animal, ctrl_summary = coupling_controls(presp, log, WINDOW_SETS, TABLE_CONTROLS)
        bl_sess, bl_animal, bl_summary, bl_by_value = baselines(pkept, log)
        # the grid: traces and coefficients at every lag, on the same trials
        tr_out, tc, tc_summary = {}, {}, pd.DataFrame()
        if grid:
            t_g = time.time()
            g = load_grid(load_rows, data_dir, n_jobs)
            log.append((f"grid read: sessions ({time.time() - t_g:.0f} s)", len(g), np.nan))
            tr_out = grid_traces(g, kept, resp, trials)
            tc, tc_summary = grid_timecourse(g, resp)
            del g
    res = dict(
        windows=windows, sites=sites, sites_me=sites_me, me_sites=msites, pair_rule=animals,
        resp=resp, rpe_sessions=rpe_sess, rpe_sites=rpe_site, rpe_animals=rpe_animal,
        rpe_summary=rpe_summary, outcome_traces=tr_out, tc_coef=tc, tc_summary=tc_summary,
        site_baseline_sessions=bl_s_sess, site_baseline_animals=bl_s_animal,
        site_baseline_summary=bl_s_summary, site_baseline_by_value=bl_s_value,
        me_fip_sessions=fip_me_sess, me_fip_animals=fip_me_animal, me_own_sessions=me_own_sess,
        me_own_animals=me_own_animal, me_summary=me_summary, me_traces=me_traces,
        me_trace=me_trace, pair_resp=presp, pair_rpe_sessions=p_rpe_sess,
        pair_rpe_animals=p_rpe_animal, pair_rpe_summary=p_rpe_summary,
        tuning_trial_sessions=tuning_sess, tuning_trial_animals=tuning_animal, coef=coef,
        coef_centred=coef_c, coef_animal=coef_a, tuning_summary=tuning_summary,
        coupling_sessions=coup_sess, coupling_animals=coup_animal, coupling_summary=coup_summary,
        controls_sessions=ctrl_sess, controls_animals=ctrl_animal, controls_summary=ctrl_summary,
        baseline_sessions=bl_sess, baseline_animals=bl_animal, baseline_summary=bl_summary,
        baseline_by_value=bl_by_value, poor_fit=sorted(poor_fit))
    res["headline"] = headline_table(res)
    if verbose:
        print(f"  run_table done ({time.time() - t_start:.0f} s)", flush=True)
    return res


# ---- plots (step 2) -------------------------------------------------------------------
def _n_text(res, region, window="full_0_2", source="rpe_sessions"):
    s = res[source]
    s = s[(s["region"] == region) & (s["window"] == window)]
    if "kind" in s:
        s = s[s["kind"] == "bs"]
    return f"{s['subject'].nunique()} mice, {s['site'].nunique()} sites, {s['session'].nunique()} sessions"


def plot_terms_by_window(ax, animal, region, term, color, title=None, extra_level=None):
    """Per-animal coefficient in every window set (points, joined per animal), mean bar,
    Wilcoxon stars."""
    lv = {"region": region, **(extra_level or {})}
    g = animal.xs(tuple(lv.values()), level=list(lv.keys()))
    wide = g[term].unstack("window").reindex(columns=WINDOW_SETS)
    _strip(ax, wide, WINDOW_SETS, [WINDOW_LABEL[w] for w in WINDOW_SETS], [color] * len(WINDOW_SETS),
           "coefficient", title=title)
    ax.tick_params(axis="x", labelsize=7, rotation=0)
    for lab in ax.get_xticklabels():
        lab.set_ha("center")


def fig_terms_by_window(res):
    """w1: outcome and RPE terms of DA (latNAcc), NE (PL) and ME in every window set."""
    rows = [("latNAcc", res["rpe_animals"], {"kind": "bs"}),
            ("PL", res["rpe_animals"], {"kind": "bs"}),
            ("ME", res["me_own_animals"], {})]
    fig, axes = plt.subplots(3, 3, figsize=(15, 11))
    for i, (reg, animal, extra) in enumerate(rows):
        src = "me_own_sessions" if reg == "ME" else "rpe_sessions"
        for j, t in enumerate(TERMS):
            plot_terms_by_window(axes[i, j], animal, reg, t, REGION_COLOR[reg],
                                 f"{REGION_LABEL[reg]}: {TERM_LABEL[t]}", extra)
        axes[i, 0].text(-0.3, 0.5, f"{REGION_LABEL[reg]}\n{'ME site' if reg == 'ME' else 'site'} rule\n"
                        f"{_n_text(res, reg, source=src)}", transform=axes[i, 0].transAxes,
                        ha="right", va="center", fontsize=8)
    fig.suptitle("Step 2. Outcome and RPE terms by window set (S-4 table, baseline-subtracted; "
                 "session -> site -> animal mean; Wilcoxon over animals; data A per region, circular)",
                 x=0.01, ha="left")
    fig.tight_layout(rect=(0.06, 0, 1, 0.96))
    return fig


def _shade_windows(ax, res, region):
    win = res["windows"]
    a = win[(win.group == region) & (win.window == "data_A")]
    if len(a):
        ax.axvspan(a.start_s.iloc[0], a.end_s.iloc[0], color=REGION_COLOR.get(region, "k"),
                   alpha=0.08, lw=0)
    for w, y in (("early_0_0.5", 0.97), ("rachel_0.33_1", 0.93), ("full_0_2", 0.89)):
        r = win[win.window == w].iloc[0]
        ax.plot([r.start_s, r.end_s], [y, y], transform=ax.get_xaxis_transform(), color="0.4", lw=2)
        ax.text(r.end_s, y, f" {w.split('_')[0]}", transform=ax.get_xaxis_transform(), fontsize=6,
                va="center")


def fig_traces_timecourse(res):
    """w2: traces by outcome and by RPE tercile, and coefficients at every lag, for DA latNAcc
    and NE PL (site rule), with the windows marked."""
    fig, axes = plt.subplots(2, 4, figsize=(19, 8.5))
    d, tc = res["outcome_traces"], res["tc_coef"]
    for i, reg in enumerate(("latNAcc", "PL")):
        ax = axes[i, 0]
        for key, col, ls in (("rewarded", OUT_COLOR["rewarded"], "-"), ("unrewarded", "0.35", "-"),
                             ("ignored (cue)", IGNORED_COLOR, "--")):
            if (reg, key) in d:
                _mean_sem(ax, LAGS, d[(reg, key)][1], col, key, ls)
        n = len(d.get((reg, "rewarded"), ([], []))[0])
        ax.set_title(f"{REGION_LABEL[reg]} (site rule, {n} mice)", loc="left")
        ax.set_ylabel("z")
        for j, cls in enumerate(("rew", "unrew")):
            ax = axes[i, 1 + j]
            cmap = plt.cm.Reds if cls == "rew" else plt.cm.Greys
            cols = cmap(np.linspace(0.4, 0.9, N_RPE_BINS))
            for k in range(N_RPE_BINS):
                if (reg, f"{cls} RPE{k}") in d:
                    _mean_sem(ax, LAGS, d[(reg, f"{cls} RPE{k}")][1], cols[k],
                              ["low", "mid", "high"][k] + " RPE")
            ax.set_title(f"{REGION_LABEL[reg]}, {'rewarded' if cls == 'rew' else 'unrewarded'} by RPE tercile",
                         loc="left")
            ax.set_ylabel("z − pre-cue baseline")
        ax = axes[i, 3]
        for term, col in (("rpe_rew", OUT_COLOR["rewarded"]), ("rpe_unrew", "0.35")):
            key = ("subtracted", reg, term)
            if key in tc:
                A = tc[key][1]
                _mean_sem(ax, TR_LAGS, A, col, TERM_LABEL[term])
                p_t = np.array([st.wilcoxon_animals(A[:, k])[1] for k in range(A.shape[1])])
                y = 0.04 if term == "rpe_rew" else 0.01
                ax.scatter(TR_LAGS[p_t < 0.05], np.full((p_t < 0.05).sum(), y), s=4, color=col,
                           transform=ax.get_xaxis_transform())
        ax.axhline(0, color=_NEUTRAL, lw=0.8, ls=":")
        n = len(tc.get(("subtracted", reg, "rpe_rew"), ([], []))[0])
        ax.set_title(f"{REGION_LABEL[reg]} RPE coefficient by lag ({n} mice)", loc="left")
        ax.set_ylabel("coefficient (z per unit RPE)")
        for ax in axes[i]:
            ax.axvline(0, color="k", lw=0.5)
            ax.set_xlabel("time from outcome (s)")
            _shade_windows(ax, res, reg)
            ax.legend(fontsize=7, loc="upper right")
            _style_ax(ax)
    fig.suptitle("Step 2. Traces and time-resolved RPE coefficients on the table's trials "
                 "(shade: data A window of the region; bars: early, Rachel 0.33–1, full; "
                 "dots: p < 0.05 over mice)", x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    return fig


def fig_pair_by_window(res):
    """w3: DA-NE sections (pair rule) by window set."""
    fig, axes = plt.subplots(1, 4, figsize=(19, 4.8))
    n = f"pair rule, {res['tuning_trial_animals'].shape[0]} mice, {len(res['coupling_sessions'])} sessions"
    _strip(axes[0], res["tuning_trial_animals"], WINDOW_SETS, [WINDOW_LABEL[w] for w in WINDOW_SETS],
           [ACCENT] * len(WINDOW_SETS), "r", title="3. DA–NE r of outcome + RPE predictions")
    for ax, k, title in ((axes[1], "total", "4. DA–NE r, total"),
                         (axes[2], "residual", "4. DA–NE r, residual (after outcome + RPE)")):
        _strip(ax, res["coupling_animals"], [f"{k}_{w}" for w in WINDOW_SETS],
               [WINDOW_LABEL[w] for w in WINDOW_SETS], [ACCENT] * len(WINDOW_SETS), "r", title=title)
    _strip(axes[3], res["controls_animals"], [f"+ both baselines|{w}" for w in WINDOW_SETS],
           [WINDOW_LABEL[w] for w in WINDOW_SETS], ["0.35"] * len(WINDOW_SETS), "r",
           title="4b. residual r, + both baselines")
    for ax in axes:
        ax.tick_params(axis="x", labelsize=7, rotation=0)
    fig.suptitle(f"Step 2. DA–NE sections by window set ({n}; data A: DA's and NE's own windows)",
                 x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    return fig


def fig_me_by_window(res):
    """w4: section 6 by window set: ME around the outcome, and the change in DA and NE terms
    when the trial's ME is a covariate."""
    fig, axes = plt.subplots(2, 4, figsize=(19, 8.5))
    ax = axes[0, 0]
    from shared import trial_table as s4
    for o in ("rewarded", "unrewarded"):
        if o in res["me_traces"]:
            _mean_sem(ax, s4.LAGS, res["me_traces"][o][1], OUT_COLOR[o], o)
    ax.axvline(0, color="k", lw=0.5)
    _shade_windows(ax, res, res["me_trace"])
    ax.set_xlabel("time from outcome (s)")
    ax.set_ylabel(f"ME ({ME_UNIT})")
    ax.set_title(f"{res['me_trace']} after the outcome ({len(res['me_traces'].get('rewarded', ([],))[0])} mice)",
                 loc="left")
    ax.legend(fontsize=7)
    _style_ax(ax)
    fa = res["me_fip_animals"]
    for i, reg in enumerate(("latNAcc", "PL")):
        for j, t in enumerate(TERMS):
            a = axes[i, 1 + j]
            plot_terms_by_window(a, fa, reg, f"{t}_change", REGION_COLOR[reg],
                                 f"{REGION_LABEL[reg]} {TERM_LABEL[t]}: change with ME")
    ax = axes[1, 0]
    plot_terms_by_window(ax, fa, "PL", "me_beta", REGION_COLOR["PL"], "NE PL: ME coefficient")
    fig.suptitle(f"Step 2. Section 6 by window set (site rule with ME: "
                 f"{_n_text(res, 'latNAcc', source='me_fip_sessions')} (DA), "
                 f"{_n_text(res, 'PL', source='me_fip_sessions')} (NE)); covariate = the trial's "
                 f"{res['me_trace']} in the same window (data A: ME's own)", x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    return fig


def fig_baselines_table(res):
    """w5: baseline vs value per region (site rule) and DA-NE baseline coupling (pair rule)."""
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.6))
    ax = axes[0]
    bv = res["site_baseline_by_value"]
    for reg in SITE_REGIONS:
        if reg not in bv.index.get_level_values("region"):
            continue
        c = bv.xs(reg, level="region").unstack("q_bin")
        m_, se, _ = st.mean_sem(c)
        ax.errorbar(np.arange(N_Q_BINS) + 1, m_, se, color=REGION_COLOR[reg], marker="o", ms=4,
                    capsize=2, label=f"{REGION_LABEL[reg]} ({len(c)} mice)")
    ax.set_xlabel("Q_sum (within-session quintile)")
    ax.set_ylabel("pre-cue baseline (z)")
    ax.set_title("baseline vs value (site rule)", loc="left")
    ax.legend(fontsize=7)
    _style_ax(ax)
    ba = res["site_baseline_animals"]["value_rho"].unstack("region")
    regs = [r for r in SITE_REGIONS if r in ba]
    _strip(axes[1], ba[regs], regs, [REGION_LABEL[r] for r in regs], [REGION_COLOR[r] for r in regs],
           "Spearman ρ, baseline vs Q_sum", title="value in the baseline (site rule)", connect=False)
    plot_baseline_coupling(axes[2], res)
    axes[2].set_title(f"DA–NE baseline coupling (pair rule, {len(res['baseline_animals'])} mice)",
                      loc="left", pad=16)
    fig.suptitle("Step 2. Pre-cue baselines (kept trials)", x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    return fig


FIGURES_TABLE = (("w1_terms_by_window", fig_terms_by_window),
                 ("w2_traces_timecourse", fig_traces_timecourse),
                 ("w3_pair_by_window", fig_pair_by_window),
                 ("w4_me_by_window", fig_me_by_window),
                 ("w5_baselines", fig_baselines_table))


def write_table_outputs(res, fig_dir, verbose=True):
    """Tables (CSV) and the w1-w5 figures of :func:`run_table`."""
    coef_wide = res["coef"].copy()
    coef_wide.columns = [f"{t}_{s}" for t, s in coef_wide.columns]
    tables = dict(
        headline=res["headline"], counts=res["log"], sites=res["sites"], sites_me=res["sites_me"],
        me_sites=res["me_sites"], pair_rule=res["pair_rule"].reset_index(), windows=res["windows"],
        rpe_sessions=res["rpe_sessions"], rpe_sites=res["rpe_sites"].reset_index(),
        rpe_animals=res["rpe_animals"].reset_index(), rpe_summary=res["rpe_summary"],
        outcome_traces=_tidy_traces(res["outcome_traces"], LAGS, ["region", "group"]),
        tc_coef=_tidy_traces(res["tc_coef"], TR_LAGS, ["baseline", "region", "term"]),
        tc_summary=res["tc_summary"].reset_index(),
        site_baseline_sessions=res["site_baseline_sessions"],
        site_baseline_animals=res["site_baseline_animals"].reset_index(),
        site_baseline_summary=res["site_baseline_summary"],
        me_fip_sessions=res["me_fip_sessions"], me_fip_animals=res["me_fip_animals"].reset_index(),
        me_own_sessions=res["me_own_sessions"], me_own_animals=res["me_own_animals"].reset_index(),
        me_summary=res["me_summary"], pair_rpe_sessions=res["pair_rpe_sessions"],
        pair_rpe_summary=res["pair_rpe_summary"].reset_index(),
        tuning_trial_sessions=res["tuning_trial_sessions"],
        tuning_trial_animals=res["tuning_trial_animals"].reset_index(),
        tuning_summary=res["tuning_summary"].reset_index(), coef_sessions=coef_wide.reset_index(),
        coupling_sessions=res["coupling_sessions"],
        coupling_animals=res["coupling_animals"].reset_index(),
        coupling_summary=res["coupling_summary"].reset_index(),
        controls_sessions=res["controls_sessions"],
        controls_animals=res["controls_animals"].reset_index(),
        controls_summary=res["controls_summary"].reset_index(),
        baseline_sessions=res["baseline_sessions"],
        baseline_animals=res["baseline_animals"].reset_index(),
        baseline_summary=res["baseline_summary"].reset_index())
    for name, tab in tables.items():
        tab.to_csv(os.path.join(fig_dir, f"{name}.csv"), index=False)
    me_tidy = _tidy_traces(res["me_traces"], __import__("shared.trial_table", fromlist=["LAGS"]).LAGS,
                           ["outcome"])
    me_tidy.to_csv(os.path.join(fig_dir, "me_traces.csv"), index=False)
    for name, make in FIGURES_TABLE:
        if name == "w2_traces_timecourse" and not res["outcome_traces"]:
            continue
        fig = make(res)
        for ext in ("png", "pdf"):
            fig.savefig(os.path.join(fig_dir, f"{name}.{ext}"), dpi=150, bbox_inches="tight")
        plt.close(fig)
        if verbose:
            print("saved", os.path.join(fig_dir, f"{name}.png"))


# --------------------------------------------------------------------------------------
# Step 3a: licks vs RPE within outcome (Matt, 2026-12-06), the raw look
# --------------------------------------------------------------------------------------
# Is the RPE term, NE's in particular, tied to licking? Everything is within one outcome
# (rewarded, unrewarded), so drinking itself cannot drive it. (i) Do the lick measures follow
# RPE (:func:`lick_trials`, :func:`lick_rpe_terciles`, :func:`lick_rpe_stats`); (ii) the RPE
# slope of each site's window values within outcome, without and with lick covariates
# (:func:`site_lick_rpe_terms`). Driven by ``docs/dane_ports/m7_step3_licks_raw.py``
# (:func:`run_licks`); report ``docs/dane_ports/m7_step3_licks_raw.md``.

#: lick measures of the S-4 table looked at in (i)
LICK_MEASURES_3 = ["licks_0_2s", "licks_to_next_cue", "bout_licks", "bout_duration", "bout_rate",
                   "bout_median_ili", "licks_other_spout", "last_lick_after_choice"]
#: lick covariate sets of (ii); every measure here is defined on every kept trial (bout_rate and
#: bout_median_ili are NaN on 1-lick bouts, so they stay out and all sets use the same trials)
LICK_COVSETS = {
    "none": [],
    "count": ["licks_0_2s"],
    "bout": ["bout_licks", "bout_duration"],
    "count+bout": ["licks_0_2s", "bout_duration"],
    "all": ["licks_0_2s", "licks_to_next_cue", "bout_licks", "bout_duration",
            "licks_other_spout", "last_lick_after_choice"],
}
#: nuisance terms of every within-outcome fit (as step 2: lick RT, trial position)
LICK_NUISANCE = ["rt", "trial_frac"]
#: a session x outcome cell needs this many trials
LICK_MIN_TRIALS = 20
OUTCOMES = ("rewarded", "unrewarded")


def lick_trials(resp, trials):
    """One row per session x trial of ``resp`` (sites deduplicated), with the S-4 lick measures,
    ``Q_chosen``, ``outcome`` ('rewarded' / 'unrewarded') and the within-session, within-outcome
    RPE tercile ``rpe_bin`` (0 = lowest RPE)."""
    keep = ["subject", "session", "ses_idx", "trial", "rewarded", RPE_COL, "rt", "trial_frac"]
    d = resp[keep].drop_duplicates(["session", "trial"])
    d = d.merge(trials[["ses_idx", "trial", "Q_chosen"] + LICK_MEASURES_3], on=["ses_idx", "trial"],
                how="left")
    d["outcome"] = np.where(d["rewarded"], "rewarded", "unrewarded")
    d["rpe_bin"] = d.groupby(["session", "outcome"])[RPE_COL].transform(
        lambda v: pd.qcut(v.rank(method="first"), 3, labels=False) if len(v) >= 3 else np.nan)
    return d.reset_index(drop=True)


def lick_rpe_terciles(lt, measures=LICK_MEASURES_3):
    """Mean of each lick measure per RPE tercile: session x outcome x tercile -> mouse.
    Returns ``(sessions, animals)``, tidy."""
    s = lt.replace([np.inf, -np.inf], np.nan)
    s = s.groupby(["subject", "session", "outcome", "rpe_bin"])[measures].mean()
    s = s.reset_index().melt(["subject", "session", "outcome", "rpe_bin"], var_name="measure")
    a = s.groupby(["outcome", "measure", "rpe_bin", "subject"])["value"].mean().reset_index()
    return s, a


def _ols_first(y, X):
    """Coefficient of the first column of ``X`` (OLS with intercept)."""
    A = np.column_stack([np.ones(len(y)), X])
    return np.linalg.lstsq(A, y, rcond=None)[0][1]


def lick_rpe_stats(lt, measures=LICK_MEASURES_3, nuisance=LICK_NUISANCE, min_trials=LICK_MIN_TRIALS,
                   log=None):
    """(i): per session x outcome, Spearman rho(RPE, measure) and the OLS slope of the measure
    on RPE (measure per unit RPE), alone and with ``nuisance``. Session -> mouse mean; summary
    = mean over mice, Wilcoxon p, mice positive.

    Returns ``(sessions, animals, summary)``.
    """
    log = [] if log is None else log
    rows, skipped = [], 0
    for (subj, ses, o), g in lt.groupby(["subject", "session", "outcome"]):
        if len(g) < min_trials:
            skipped += 1
            continue
        for m in measures:
            d = g[[RPE_COL, m] + nuisance].replace([np.inf, -np.inf], np.nan).dropna()
            if len(d) < min_trials or d[m].nunique() < 2:
                continue
            x, y = d[RPE_COL].to_numpy(float), d[m].to_numpy(float)
            rows.append(dict(subject=subj, session=ses, outcome=o, measure=m, n=len(d),
                             rho=stats.spearmanr(x, y).correlation, slope=_ols_first(y, x[:, None]),
                             slope_nuis=_ols_first(y, np.column_stack([x, d[nuisance].to_numpy(float)]))))
    log.append((f"(i) session x outcome cells skipped (< {min_trials} trials)", skipped, np.nan))
    sess = pd.DataFrame(rows)
    cols = ["rho", "slope", "slope_nuis"]
    animal = sess.groupby(["outcome", "measure", "subject"])[cols].mean()
    return sess, animal, _summarise(animal, ["outcome", "measure"], cols)


def window_count_col(window, region, signal):
    """The S-4 version-2 column with the licks inside ``window`` (step 3b): ``licks_<window>``;
    for ``data_A`` the region's window (``licks_data_A_<region>``; ME: per trace)."""
    if window == "data_A":
        return f"licks_data_A_{signal if region == 'ME' else region}"
    return f"licks_{window}"


def site_lick_rpe_terms(resp, trials, windows=WINDOW_SETS, covsets=None, nuisance=LICK_NUISANCE,
                        min_trials=LICK_MIN_TRIALS, log=None, window_counts=False):
    """(ii): within each outcome, per site x session, ``y ~ 1 + RPE + nuisance + licks`` for
    every window (baseline-subtracted) and lick covariate set; all sets fit on the same trials.

    Returns ``(sessions, sites, animals, summary)``; ``summary`` has, per region x outcome x
    window, the RPE slope of each set (``rpe_<set>``), the change from ``none``
    (``chg_<set>``) and the signal's slope on ``licks_0_2s`` without RPE (``lick_beta``, per
    lick), each over mice.

    ``window_counts`` (step 3b; needs the version-2 table): adds the set ``win_count``, the
    licks inside the window being fit (:func:`window_count_col`), and ``lick_beta_win``, the
    signal's slope on that count alone (+ nuisance). Trials lacking a window count are dropped
    for every set, so all sets stay on the same trials.
    """
    log = [] if log is None else log
    covsets = dict(LICK_COVSETS if covsets is None else covsets)
    lick_cols = sorted({c for v in covsets.values() for c in v})
    win_cols = []
    if window_counts:
        covsets["win_count"] = []  # filled per window below
        win_cols = sorted({window_count_col(w, r, s) for w in windows
                           for r, s in resp[["region", "signal"]].drop_duplicates().itertuples(index=False)})
    d = resp.merge(trials[["ses_idx", "trial"] + [c for c in lick_cols + win_cols if c not in resp]],
                   on=["ses_idx", "trial"], how="left")
    d["outcome"] = np.where(d["rewarded"], "rewarded", "unrewarded")
    n0 = len(d)
    # every row needs the 0-2 s set's measures; the window counts are checked per region below
    d = d.dropna(subset=lick_cols + nuisance)
    if window_counts:
        need = np.ones(len(d), bool)
        for (r, s), idx in d.groupby(["region", "signal"]).groups.items():
            cols = [window_count_col(w, r, s) for w in windows]
            need[d.index.get_indexer(idx)] = d.loc[idx, cols].notna().all(axis=1).to_numpy()
        d = d[need]
    log.append(("(ii) rows without a lick measure or nuisance value, dropped", n0 - len(d), np.nan))
    rows, skipped = [], 0
    for (subj, site, reg, ses, o), g in d.groupby(["subject", "site", "region", "session", "outcome"]):
        if len(g) < min_trials:
            skipped += 1
            continue
        x = g[RPE_COL].to_numpy(float)
        nuis = g[nuisance].to_numpy(float)
        cov = {k: g[v].to_numpy(float) for k, v in covsets.items()}
        signal = g["signal"].iloc[0]
        for w in windows:
            y = g[w].to_numpy(float)
            r = dict(subject=subj, site=site, region=reg, session=ses, outcome=o, window=w, n=len(g))
            if window_counts:
                wc = g[window_count_col(w, reg, signal)].to_numpy(float)
                cov["win_count"] = wc[:, None]
            for k in covsets:
                r[f"rpe_{k}"] = _ols_first(y, np.column_stack([x, nuis, cov[k]]))
            # the signal's own lick term: licks_0_2s alone (+ nuisance), no RPE (units per lick)
            if "licks_0_2s" in g:
                r["lick_beta"] = _ols_first(y, np.column_stack([g["licks_0_2s"].to_numpy(float), nuis]))
            if window_counts:  # the same, on the licks inside the window
                r["lick_beta_win"] = _ols_first(y, np.column_stack([wc, nuis]))
            rows.append(r)
    log.append((f"(ii) site x session x outcome cells skipped (< {min_trials} trials)", skipped, np.nan))
    sess = pd.DataFrame(rows)
    for k in covsets:
        if k != "none":
            sess[f"chg_{k}"] = sess[f"rpe_{k}"] - sess["rpe_none"]
    cols = [f"rpe_{k}" for k in covsets] + [f"chg_{k}" for k in covsets if k != "none"]
    cols += [c for c in ("lick_beta", "lick_beta_win") if c in sess]
    keys = ["region", "outcome", "window"]
    site, animal = _site_animal(sess, keys, cols)
    return sess, site, animal, _summarise(animal, keys, cols, site)


def run_licks(table, table_dir=TABLE_DIR, me_root=ME_ROOT, me_trace=ME_TRACE, subjects=None,
              poor_fit=(), log=None, window_counts=False):
    """Step 3a: selection as :func:`run_table` (site rule per FIP signal, ``need_me=False``;
    ME as a site), then (i) on the FIP sessions' trials and (ii) on every site. Returns a dict
    of tables. Step 3b: ``table_dir`` = the version-2 table (``trial_table.TABLE_DIR_V2``,
    refractory-filtered licks) and ``window_counts=True`` (the per-window lick count set,
    :func:`site_lick_rpe_terms`)."""
    from shared.motion_energy import me_sessions
    from shared.sites import select_sites_with_me
    from shared import config as cfg
    log = [] if log is None else log
    trials, signals, windows = load_table(table_dir)
    if subjects is not None:
        keep_s = {str(s) for s in subjects}
        trials = trials[trials["subject"].astype(str).isin(keep_s)]
        signals = signals[signals["subject"].astype(str).isin(keep_s)]
    me_ok = set(me_sessions(me_root, ME_TRACE_CAMERA[me_trace]))
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", category=RuntimeWarning)
        warnings.filterwarnings("ignore", message="An input array is constant")
        log.append(("== site rule (FIP, every session with the channel counts)", np.nan, np.nan))
        sites, _, chans = select_sites_with_me(table, me_ok, subjects, need_me=False, log=log)
        keep = pd.DataFrame([(s, cfg.fip_key(c)) for s, cs in chans.items() for c in cs],
                            columns=["ses_idx", "signal"])
        resp, _ = site_trials(trials, signals, keep, log, poor_fit, "site rule")
        log.append((f"== ME as a site ({me_trace})", np.nan, np.nan))
        rmap = dict(cfg.REGION_MAP)
        rmap[me_trace] = "ME"
        msites, _, mchans = select_sites_with_me(
            table, me_ok, subjects, need_me=True, me_channel=me_trace, region_map=rmap,
            channel_order=list(cfg.CHANNEL_ORDER) + [cfg.fip_key(me_trace)], regions=["ME"], log=log)
        me_keep = pd.DataFrame([(s, me_trace) for s, cs in mchans.items() if me_trace in
                                [cfg.fip_key(c) for c in cs]], columns=["ses_idx", "signal"])
        me_resp, _ = site_trials(trials, signals, me_keep, log, poor_fit, me_trace)
        lt = lick_trials(resp, trials)
        log.append(("(i) trials (unique session x trial of the FIP site-rule response trials)",
                    len(lt), lt["subject"].nunique()))
        for o, g in lt.groupby("outcome"):
            log.append((f"(i)   {o}  [{g['session'].nunique()} sessions]", len(g), g["subject"].nunique()))
        terc_sess, terc_animal = lick_rpe_terciles(lt)
        l_sess, l_animal, l_summary = lick_rpe_stats(lt, log=log)
        both = pd.concat([resp, me_resp], ignore_index=True)
        t_sess, t_site, t_animal, t_summary = site_lick_rpe_terms(both, trials, log=log,
                                                                  window_counts=window_counts)
    return dict(windows=windows, sites=sites, me_sites=msites, resp=resp, me_resp=me_resp,
                lick_trials=lt, terc_sessions=terc_sess, terc_animals=terc_animal,
                lick_sessions=l_sess, lick_animals=l_animal, lick_summary=l_summary,
                terms_sessions=t_sess, terms_sites=t_site, terms_animals=t_animal,
                terms_summary=t_summary, log=log)


# --------------------------------------------------------------------------------------
# main
# --------------------------------------------------------------------------------------
FIGURES = (("1_rpe_coding", fig_outcome_rpe), ("2_rpe_timecourse", fig_rpe_timecourse),
           ("3_tuning_similarity", fig_tuning), ("4_trial_coupling", fig_trial_coupling),
           ("4b_residual_controls", fig_controls), ("5_baselines", fig_baselines),
           ("6_rpe_movement", fig_rpe_movement))

#: per-trial columns written to trials.csv
TRIAL_OUT_COLS = ["subject", "session", "trial", "responded", "rewarded", "extra_reward",
                  RPE_COL, "Q_sum", "response_time", "trial_frac", "da_pre", "ne_pre",
                  *[f"{s}_{w}" for s in ("da", "ne") for w in RESP_WINS]]


def main(data_dir, me_root=ME_ROOT, out_dir="/scratch", subjects=None, window=Z_WINDOW,
         cache_dir=None, fig_name="rpe_coding", drop_poor_fit=DROP_POOR_FIT,
         poor_fit_fallback=POOR_FIT_FALLBACK, verbose=True, source=SOURCE, table_dir=TABLE_DIR,
         me_trace=ME_TRACE, n_jobs=N_JOBS, grid=True):
    """Compute sections 0-7, write the tables to ``<out_dir>/<fig_name>/``, then plot.

    ``source="table"`` (default, step 2): per-trial values from the S-4 table in ``table_dir``,
    every window set, site rule per signal and pair rule for DA-NE (:func:`run_table`; figures
    w1-w5, ``headline.csv``); ``window`` and ``cache_dir`` are not used. ``source="notebook"``:
    step 1, the exact fip_16 port (pair rule, fip_16's windows, figures 1-6, ``numbers.csv``).

    ``data_dir`` is the FIP asset root, or a list of roots. ``window`` defaults to the stored
    rows; ``window=NOTEBOOK_WINDOW`` reproduces fip_16's grid. ``drop_poor_fit`` leaves the
    ``poor_model_fit`` sessions out of the model-based analyses (:func:`run`; False = fip_16;
    the flag comes from ``poor_fit_fallback`` when the data root has none). Returns the dict
    of :func:`run` plus ``log`` (N at each step).
    """
    matplotlib.use("Agg")  # here, not at import, so notebooks keep their own backend
    t_start = time.time()
    fig_dir = os.path.join(out_dir, fig_name)
    os.makedirs(fig_dir, exist_ok=True)
    log = []
    table = pd.concat([session_table_from_asset(r) for r in _roots(data_dir)], ignore_index=True)
    if source == "table":
        poor_fit = poor_fit_sessions(data_dir, poor_fit_fallback, log) if drop_poor_fit else set()
        res = run_table(table, data_dir, table_dir, me_root, me_trace, subjects, poor_fit, log,
                        n_jobs, grid, verbose)
        res["log"] = pd.DataFrame(log, columns=["step", "N", "animals"])
        if verbose:
            with pd.option_context("display.width", 250, "display.max_colwidth", 120):
                print_log(log)
        write_table_outputs(res, fig_dir, verbose)
        if verbose:
            with pd.option_context("display.width", 250):
                print(res["headline"].to_string(float_format=lambda v: f"{v:.3g}"))
            print(f"run time {time.time() - t_start:.0f} s")
        return res
    if source != "notebook":
        raise ValueError(f"source must be 'table' or 'notebook', not {source!r}")
    kept, animals = select_pairs(table, subjects, log=log)
    if kept.empty:
        print_log(log)
        raise SystemExit("no sessions survive the pair rule")
    cache_path = None
    if cache_dir:
        tag = "stored" if isinstance(window, str) else "_".join(str(w) for w in window)
        cache_path = os.path.join(cache_dir, f"{fig_name}_{tag}.pkl")
    recs, roles = load(kept, data_dir, me_root, window, cache_path, log, verbose=False)
    poor_fit = poor_fit_sessions(data_dir, poor_fit_fallback, log) if drop_poor_fit else set()
    res = run(recs, roles, log=log, verbose=verbose, poor_fit=poor_fit)
    res["log"] = pd.DataFrame(log, columns=["step", "N", "animals"])
    res["pair_rule"] = animals
    if verbose:
        print_log(log)

    coef_wide = res["coef"].copy()
    coef_wide.columns = [f"{t}_{s}" for t, s in coef_wide.columns]
    tables = dict(
        numbers=res["numbers"], trials=res["resp"][[c for c in TRIAL_OUT_COLS if c in res["resp"]]],
        rpe_sd=res["rpe_sd"], rpe_sessions=res["rpe_sessions"], rpe_animals=res["rpe_animals"],
        rpe_summary=res["rpe_summary"], outcome_traces=res["outcome_traces_tidy"],
        tc_coef=res["tc_coef_tidy"], tc_summary=res["tc_summary"],
        tuning_trial_sessions=res["tuning_trial_sessions"],
        tuning_trial_animals=res["tuning_trial_animals"], tuning_summary=res["tuning_summary"],
        coef_sessions=coef_wide, coupling_sessions=res["coupling_sessions"],
        coupling_animals=res["coupling_animals"], coupling_summary=res["coupling_summary"],
        controls_sessions=res["controls_sessions"], controls_animals=res["controls_animals"],
        controls_summary=res["controls_summary"], baseline_sessions=res["baseline_sessions"],
        baseline_animals=res["baseline_animals"], baseline_summary=res["baseline_summary"],
        baseline_by_value=res["baseline_by_value"], me_sessions=res["me_sessions"],
        me_animals=res["me_animals"], me_summary=res["me_summary"],
        me_traces=res["me_traces_tidy"], counts=res["log"], pair_rule=animals)
    indexed = ("numbers", "rpe_sd", "rpe_animals", "rpe_summary", "tc_summary",
               "tuning_trial_animals", "tuning_summary", "coef_sessions", "coupling_animals",
               "coupling_summary", "controls_animals", "controls_summary", "baseline_animals",
               "baseline_summary", "baseline_by_value", "me_animals", "me_summary", "pair_rule")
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
        print(f"example session {res['example']}; run time {time.time() - t_start:.0f} s")
    return res


# --------------------------------------------------------------------------------------
# script entry point
#
# Usage. Run from ``code/dane/`` (``code/`` upstream); as a module, because the file uses
# absolute imports of ``shared`` that break if it is run by path.
#
# From the command line:
#
#     python -m analysis.rpe_coding --data-dir /data/DANE_bilateral/ \
#         --me-root /data/fip_motion_energy_aligned
#     python -m analysis.rpe_coding --data-dir /data/DANE_bilateral/ --subjects 800886
#
# Reproducing fip_16 on Code Ocean (the CSV-curated 3-channel asset; see
# docs/dane_ports/m7_rpe_coding.md):
#
#     python -m analysis.rpe_coding --data-dir /root/capsule/data/DANE_3channels_curated \
#         --me-root /root/capsule/data/fip_motion_energy_aligned \
#         --out-dir /root/capsule/scratch/dane --notebook-window
#
# From Python or a notebook:
#
#     from analysis import rpe_coding as rpc
#     rpc.main("/data/DANE_bilateral/")                                   # all subjects
#     rpc.main(root, window=rpc.NOTEBOOK_WINDOW)                          # fip_16's grid
#     res = rpc.run(recs, roles)                                          # tables only, no files
#
# ``subjects`` is a list of subject ids (default: all). Selection is the pair rule (same-side
# latNAcc DA + PL NE, one side per animal, >= 3 sessions); section 6 uses the pair sessions
# with a usable bottom camera. ``poor_model_fit`` sessions (df_sess_*.csv; DANE_bilateral's
# flag when the root has none) are left out of the model-based analyses unless
# ``--keep-poor-fit`` (fip_16 kept them). ``window`` is "stored" (default, z-score over the stored rows)
# or (pre_s, post_s) around the first / last go cue (padded, as fip_16). ``me_root`` is the ME
# table folder. Outputs go to ``<out_dir>/<fig_name>/`` (default ``/scratch/rpe_coding/``):
# numbers.csv, trials.csv, rpe_*.csv, outcome_traces.csv, tc_*.csv, tuning_*.csv,
# coef_sessions.csv, coupling_*.csv, controls_*.csv, baseline_*.csv, me_*.csv, counts.csv,
# pair_rule.csv, and seven figures (1_rpe_coding ... 6_rpe_movement) as .png (dpi 150) and
# .pdf. ``--cache-dir`` caches the loaded sessions.
#
# Importing this module (e.g. from a notebook) defines functions only; nothing below runs.
# --------------------------------------------------------------------------------------
if __name__ == "__main__":
    p = argparse.ArgumentParser(description=main.__doc__.split("\n")[0])
    p.add_argument("--data-dir", required=True, nargs="+", help="FIP asset root(s)")
    p.add_argument("--me-root", default=ME_ROOT)
    p.add_argument("--out-dir", default="/scratch")
    p.add_argument("--subjects", nargs="+", help="subject ids; default is all")
    p.add_argument("--notebook-window", action="store_true", help="fip_16's grid (for checks)")
    p.add_argument("--cache-dir", default=None)
    p.add_argument("--fig-name", default="rpe_coding")
    p.add_argument("--keep-poor-fit", action="store_true",
                   help="keep poor_model_fit sessions (fip_16's behaviour)")
    p.add_argument("--poor-fit-fallback", default=POOR_FIT_FALLBACK,
                   help="asset whose df_sess_*.csv carry poor_model_fit if the data root's do not")
    p.add_argument("--source", default=SOURCE, choices=("table", "notebook"),
                   help="table: S-4 table, window sets, site rule (step 2); notebook: fip_16 (step 1)")
    p.add_argument("--table-dir", default=TABLE_DIR, help="the built S-4 trial table")
    p.add_argument("--me-trace", default=ME_TRACE, choices=tuple(ME_TRACE_CAMERA))
    p.add_argument("--n-jobs", type=int, default=N_JOBS)
    p.add_argument("--no-grid", action="store_true", help="table path: skip traces / lags")
    a = p.parse_args()
    main(a.data_dir if len(a.data_dir) > 1 else a.data_dir[0], a.me_root, a.out_dir, a.subjects,
         NOTEBOOK_WINDOW if a.notebook_window else Z_WINDOW, a.cache_dir, a.fig_name,
         not a.keep_poor_fit, a.poor_fit_fallback, source=a.source, table_dir=a.table_dir,
         me_trace=a.me_trace, n_jobs=a.n_jobs, grid=not a.no_grid)
