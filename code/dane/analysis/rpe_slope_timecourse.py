"""
M-10 step 2 (d): time-resolved within-outcome RPE slope of DA, NE and ME, with only the
standard pre-cue baseline, aligned to the go cue and to the choice lick (outcome).

Question: when does the within-outcome RPE difference appear, and does it jump or grow after
the outcome, or is it already there before the outcome and carried through? Within an outcome
``RPE_earned = outcome - Q_chosen``, so a within-outcome RPE slope is a -Q_chosen slope.

Trials and sites are step 2's (:mod:`analysis.lick_matched_outcome_step2`: sessions with usable
bottom-camera ME, site rule with ``need_me=True``, kept trials, ``poor_model_fit`` sessions out,
trials with RPE, lick measures and ME window values, cells >= 20 trials). No matching.

Per trial and kept signal (DA latNAcc, NE PL, ME bottom floor_sd), on the 20 Hz session grid
(read as S-4 / step 1 read it), minus that trial's pre-cue baseline (S-4's
``baseline_precue``, -1-0 s before the go cue):

- go-cue alignment, :data:`LAGS_CUE` (-1...+3 s), cut at the next go cue;
- choice alignment (``outcome``, the choice lick), :data:`LAGS_CHOICE` (-2...+3 s), cut at the
  next go cue, and NaN before this trial's go cue (so the cue response's onset and the pre-cue
  period are not mixed into the pre-choice samples).

At every lag, per site x session, ``shared.task_model.fit_rpe_terms``'s design (M-7):
``y ~ 1 + rewarded + RPE*rewarded + RPE*(1-rewarded) + trial_frac`` on the trials with a
value at that lag; ``rpe_rew`` / ``rpe_unrew`` are the within-outcome slopes. Default nuisance
(Matt, 2026-12-10): ``trial_frac`` only, no ``rt`` (:data:`DEFAULT_NUIS`); also fitted without
nuisance terms (the two within-outcome OLS slopes) and with M-7's ``rt + trial_frac`` (the
first run), for comparison (:data:`NUIS_SETS`). :func:`trial_frac_terms` gives the evidence on
``trial_frac`` (its relation to RPE within outcome and to the signal). A cell (site x session x lag) needs
:data:`MIN_PER_OUTCOME` trials of each outcome with RPE SD >= :data:`MIN_RPE_SD`; lags with
data on < :data:`MIN_COVERAGE` of a curve's trials are left out. session -> site -> mouse means; Wilcoxon over
mice per lag, Benjamini-Hochberg over the lags of each curve, and a cluster sign-flip test
(:func:`cluster_signflip`). Windows (:data:`KEY_WINDOWS`): the same fit on the per-trial window
mean; post - pre per mouse (paired Wilcoxon). Choice alignment also on RT subsets
(:data:`RT_SUBSETS`). RT itself: within-outcome RPE slope per session (with and without
``trial_frac``), and RT by RPE tercile.

Run from ``code/dane``::

    python -m analysis.rpe_slope_timecourse [--table-dir DIR] [--out-dir DIR] [--reuse]
"""

import argparse
import os
import pickle
import warnings
from concurrent.futures import ProcessPoolExecutor
from itertools import product

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.stats.multitest import multipletests

from analysis import lick_matched_outcome as lmo
from analysis import lick_matched_outcome_step2 as s2
from shared import config as cfg
from shared import fip_sessions as fsn
from shared import stats as st
from shared import task_model as tm
from shared import trial_table as s4
from shared.selection import session_table_from_asset

__all__ = ["trial_set", "read_grid", "lag_terms", "window_terms", "summarise_lags",
           "summarise_windows", "cluster_signflip", "rt_terms", "trial_frac_terms", "run", "main"]

# --------------------------------------------------------------------------------------
# choices
# --------------------------------------------------------------------------------------
DATA_DIR = lmo.DATA_DIR
ME_ROOT = lmo.ME_ROOT
TABLE_DIR = lmo.TABLE_DIR
OUT_DIR = "/root/capsule/scratch/dane/m10/step2/time_resolved"
ME_TRACE = lmo.ME_TRACE
RPE_COL = lmo.RPE_COL
FS = 20.0
LAGS_CUE = np.round(np.arange(-1.0, 3.0 + 1e-9, 1 / FS), 3)
LAGS_CHOICE = np.round(np.arange(-2.0, 3.0 + 1e-9, 1 / FS), 3)
ALIGNS = {"cue": LAGS_CUE, "choice": LAGS_CHOICE}
ALIGN_LABEL = {"cue": "s from go cue", "choice": "s from choice lick (outcome)"}
#: nuisance sets fitted at every lag. Default (Matt, 2026-12-10): no ``rt`` in the time course
#: ("we were just looking at the time course"); ``trial_frac`` (position in the session) kept.
#: ``rt_trial_frac`` is M-7's ``TABLE_NUISANCE`` (the first run of (d)), kept for comparison.
NUIS_SETS = {"trial_frac": ["trial_frac"], "none": [], "rt_trial_frac": ["rt", "trial_frac"]}
DEFAULT_NUIS = "trial_frac"
NUISANCE = NUIS_SETS[DEFAULT_NUIS]
NUIS_LABEL = {"trial_frac": "+ trial_frac", "none": "no nuisance", "rt_trial_frac": "+ rt, trial_frac"}
#: trials of each outcome a site x session x lag cell needs, and their within-outcome RPE SD
#: (step 1's MIN_RPE_SD); cells below either give NaN
MIN_PER_OUTCOME = 10
MIN_RPE_SD = lmo.MIN_RPE_SD
#: lags where fewer than this fraction of the trials (pooled over the cells of a curve) have
#: a value are left out of the curves and the tests (choice alignment, long before the choice)
MIN_COVERAGE = 0.10
#: choice-alignment trial subsets by RT (s, go cue -> choice lick)
RT_SUBSETS = {"all": 0.0, "rt>0.3": 0.3, "rt>0.5": 0.5}
#: windows (s from the choice lick) for the key numbers; [a, b) on the lag grid
KEY_WINDOWS = {"pre_-0.5_-0.2": (-0.5, -0.2), "pre_-0.2_0": (-0.2, 0.0),
               "post_0_0.5": (0.0, 0.5), "post_0.5_2": (0.5, 2.0)}
POST_PRE = [("post_0_0.5", "pre_-0.2_0"), ("post_0.5_2", "pre_-0.2_0"),
            ("post_0_0.5", "pre_-0.5_-0.2"), ("post_0.5_2", "pre_-0.5_-0.2")]
#: windows (s from the go cue) in the go-cue alignment: cue -> about the median choice lick, and
#: two later spans; on RT > 0.3 s trials the first is wholly before the choice lick
CUE_WINDOWS = {"cue_0_0.2": (0.0, 0.2), "cue_0.5_1": (0.5, 1.0), "cue_1_2": (1.0, 2.0)}
ALL_WINDOWS = {**{w: ("choice", ab) for w, ab in KEY_WINDOWS.items()},
               **{w: ("cue", ab) for w, ab in CUE_WINDOWS.items()}}
POST_PRE += [("cue_0.5_1", "cue_0_0.2"), ("cue_1_2", "cue_0_0.2")]
REGIONS = ["PL", "latNAcc", "ME"]
REGION_LABEL = lmo.REGION_LABEL
REGION_COLOR = lmo.REGION_COLOR
OUTCOMES = lmo.OUTCOMES
TERM_OF = {True: "rpe_rew", False: "rpe_unrew"}
BIN_COLOR = lmo.BIN_COLOR
BIN_LABELS = lmo.BIN_LABELS
N_BINS = lmo.N_BINS
#: cluster test: forming threshold (two-sided p of the one-sample t over mice), sign flips
CLUSTER_P = 0.05
N_FLIPS = 5000
SEED = 0
N_JOBS = 8


# --------------------------------------------------------------------------------------
# 0. trials
# --------------------------------------------------------------------------------------
def trial_set(table_dir=TABLE_DIR, data_dir=DATA_DIR, me_root=ME_ROOT, log=None):
    """Step 2's trial set and kept (session, signal) pairs, with ``trial_frac`` (position in
    the session over every trial, as M-7's ``load_table``). Returns ``(t, keep, sg, table)``;
    ``sg`` = per trial x kept signal: region, site, ``baseline_precue`` and the raw
    ``early_0_0.5`` value (for the grid check)."""
    log = [] if log is None else log
    table = session_table_from_asset(data_dir)
    keep, _ = s2.select_me(table, me_root, log=log)
    poor = lmo.poor_fit_sessions(data_dir, log)
    trials, signals = s4.load(table_dir)
    trials = trials.sort_values(["ses_idx", "trial"]).reset_index(drop=True)
    k = trials.groupby("ses_idx").cumcount()
    n = trials.groupby("ses_idx")["trial"].transform("size")
    trials["trial_frac"] = k / np.maximum(n - 1, 1)
    log.append(("== trial set (step 2's)", np.nan, np.nan))
    t = s2.trial_set_me(trials, signals, keep, poor, log)
    sg = signals.merge(keep, on=["ses_idx", "signal"])
    sg = sg[["ses_idx", "trial", "region", "site", "signal", "baseline_precue", "early_0_0.5"]]
    sg = sg.merge(t[["ses_idx", "trial", "subject"]], on=["ses_idx", "trial"])
    sg = sg[sg["region"].isin(REGIONS)]
    me = sg["region"] == "ME"
    sg.loc[me, "site"] = sg.loc[me, "subject"].astype(str) + "|" + sg.loc[me, "signal"]
    for reg in REGIONS:
        g = sg[sg["region"] == reg]
        log.append((f"  {REGION_LABEL[reg]}: trial x site rows [{g['site'].nunique()} sites; "
                    f"{g['ses_idx'].nunique()} sessions]", len(g), g["subject"].nunique()))
    miss = sg["baseline_precue"].isna()
    log.append(("  - trial x site rows without a pre-cue baseline", int(miss.sum()),
                sg.loc[miss, "subject"].nunique()))
    sg = sg[~miss]
    return t, keep, sg, table


# --------------------------------------------------------------------------------------
# 1. grid
# --------------------------------------------------------------------------------------
def _session(args):
    sel, data_dir, me_root, tr, signals = args
    me_wanted = ME_TRACE in signals
    rec = fsn.load_sessions(sel, [data_dir], fs=FS, window="stored",
                            me_root=me_root if me_wanted else None, camera="BottomCamera",
                            me_norm=s4.ME_NORM, onset_fs=None, trial_cols=fsn.TRIAL_COLS,
                            verbose=False)[0]
    sigs = {cfg.fip_key(ch): rec["z"][ch] for ch in rec["channels"]}
    if me_wanted and rec.get("me_status") == "ok":
        sigs[ME_TRACE] = rec["me"]
    cue, out, stop = (tr[c].to_numpy(float) for c in ("go_cue", "outcome", "next_cue"))
    res = {}
    for name in signals:
        if name not in sigs:
            continue
        x = np.asarray(sigs[name], float)
        mc = s4.peri(x, rec["t0"], rec["fs"], cue, stop, LAGS_CUE)
        mo = s4.peri(x, rec["t0"], rec["fs"], out, stop, LAGS_CHOICE)
        mo[(out[:, None] + LAGS_CHOICE[None, :]) < cue[:, None] - 1e-9] = np.nan
        # the S-4 table's own window: raw early 0-0.5 s from the outcome, cut at the next cue only
        chk = s4.peri(x, rec["t0"], rec["fs"], out, stop, s4.LAGS)
        sel_e = (s4.LAGS >= -1e-9) & (s4.LAGS < 0.5 - 1e-9)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            early = np.nanmean(chk[:, sel_e], 1)
            pre = np.nanmean(s4.peri(x, rec["t0"], rec["fs"], cue, np.full(len(cue), np.inf),
                                     np.arange(-1.0, -1e-9, 1 / FS)), 1)
        res[name] = dict(cue=mc.astype(np.float32), choice=mo.astype(np.float32),
                         early_chk=early, pre_chk=pre)
    return dict(ses_idx=rec["ses_idx"], trial=tr["trial"].to_numpy(), sig=res)


def read_grid(t, sg, table, data_dir=DATA_DIR, me_root=ME_ROOT, n_jobs=N_JOBS):
    """Per session: trials x lags for every kept signal in both alignments (not baselined)."""
    jobs = []
    sig_of = sg.groupby("ses_idx")["signal"].agg(lambda s: sorted(set(s))).to_dict()
    for ses, g in t.groupby("ses_idx"):
        if ses not in sig_of:
            continue
        sel = table[table["ses_idx"] == ses][["ses_idx", "subject_id", "channel"]]
        jobs.append((sel, data_dir, me_root, g.sort_values("trial")[["trial", "go_cue", "outcome",
                                                                     "next_cue"]], sig_of[ses]))
    with ProcessPoolExecutor(n_jobs) as ex:
        res = list(ex.map(_session, jobs))
    return {r["ses_idx"]: r for r in res}


def grid_check(grid, sg):
    """Grid values against the S-4 table: raw early window and pre-cue baseline."""
    rows = []
    for ses, r in grid.items():
        g = sg[sg["ses_idx"] == ses]
        for name, d in r["sig"].items():
            h = g[g["signal"] == name].set_index("trial")
            idx = np.searchsorted(r["trial"], h.index.to_numpy())
            rows.append(pd.DataFrame(dict(
                region=h["region"].to_numpy(),
                d_early=d["early_chk"][idx] - h["early_0_0.5"].to_numpy(),
                d_pre=d["pre_chk"][idx] - h["baseline_precue"].to_numpy())))
    d = pd.concat(rows)
    return d.groupby("region")[["d_early", "d_pre"]].agg(lambda x: np.nanmax(np.abs(x)))


# --------------------------------------------------------------------------------------
# 2. per-cell regressions
# --------------------------------------------------------------------------------------
def _cells(t, sg, grid):
    """Yield one dict per site x session: trial covariates and baselined matrices."""
    tt = t.set_index(["ses_idx", "trial"])
    for (reg, site, subj, ses), g in sg.groupby(["region", "site", "subject", "ses_idx"]):
        r = grid.get(ses)
        if r is None or g["signal"].iloc[0] not in r["sig"]:
            continue
        d = r["sig"][g["signal"].iloc[0]]
        idx = np.searchsorted(r["trial"], g["trial"].to_numpy())
        cov = tt.loc[[(ses, k) for k in g["trial"]], ["rewarded", RPE_COL, "rt", "trial_frac", "rpe_bin"]]
        bl = g["baseline_precue"].to_numpy(float)[:, None]
        yield dict(region=reg, site=site, subject=subj, ses_idx=ses, cov=cov.reset_index(drop=True),
                   cue=d["cue"][idx].astype(float) - bl, choice=d["choice"][idx].astype(float) - bl,
                   precue=bl[:, 0])


def _fit_columns(X, Y, rew, rpe, min_n=MIN_PER_OUTCOME, min_sd=MIN_RPE_SD, all_coef=False):
    """Per column of Y: OLS on the rows finite in that column; returns rpe_rew, rpe_unrew
    (columns 2, 3 of X), and with ``all_coef`` every coefficient (rows = columns of X).
    Columns sharing a finite-row pattern are fit together. A pattern needs ``min_n`` rows of
    each outcome with RPE SD >= ``min_sd`` in each."""
    F = np.isfinite(Y)
    out = np.full((X.shape[1], Y.shape[1]), np.nan)
    pats, inv = np.unique(F.T, axis=0, return_inverse=True)
    for k, pat in enumerate(pats):
        if (pat & rew).sum() < min_n or (pat & ~rew).sum() < min_n:
            continue
        if np.std(rpe[pat & rew], ddof=1) < min_sd or np.std(rpe[pat & ~rew], ddof=1) < min_sd:
            continue
        cols = np.flatnonzero(inv.ravel() == k)
        Xp = X[pat]
        if np.linalg.matrix_rank(Xp) < X.shape[1]:
            continue
        b, *_ = np.linalg.lstsq(Xp, Y[pat][:, cols], rcond=None)
        out[:, cols] = b
    return out if all_coef else out[2:4]


def _design(cov, nuis):
    r = cov["rewarded"].to_numpy(float)
    rpe = cov[RPE_COL].to_numpy(float)
    return np.c_[np.ones(len(cov)), r, rpe * r, rpe * (1 - r), cov[nuis].to_numpy(float)]


def lag_terms(cells):
    """Per site x session x alignment x RT subset x nuisance set: within-outcome RPE slopes at
    every lag. Returns a list of dicts with ``rpe_rew``, ``rpe_unrew`` arrays."""
    rows = []
    for c in cells:
        rew_all = c["cov"]["rewarded"].to_numpy(bool)
        rt = c["cov"]["rt"].to_numpy(float)
        for align, sub, (nk, nuis) in product(ALIGNS, RT_SUBSETS, NUIS_SETS.items()):
            if align == "cue" and sub != "all":
                continue
            m = rt > RT_SUBSETS[sub] if sub != "all" else np.ones(len(rt), bool)
            X = _design(c["cov"], nuis)[m]
            Y = c[align][m]
            b = _fit_columns(X, Y, rew_all[m], c["cov"][RPE_COL].to_numpy(float)[m])
            F = np.isfinite(Y)
            rows.append(dict(region=c["region"], site=c["site"], subject=c["subject"],
                             ses_idx=c["ses_idx"], align=align, subset=sub, nuis=nk,
                             n_rew=int((m & rew_all).sum()), n_unrew=int((m & ~rew_all).sum()),
                             fin_rew=F[rew_all[m]].sum(0), fin_unrew=F[~rew_all[m]].sum(0),
                             rpe_rew=b[0], rpe_unrew=b[1]))
    return rows


def window_terms(cells):
    """The same fit on per-trial window means (:data:`KEY_WINDOWS`, choice alignment, and
    :data:`CUE_WINDOWS`, go-cue alignment), and on the pre-cue level itself (``precue_level``,
    the subtracted baseline, raw)."""
    rows = []
    for c in cells:
        rew = c["cov"]["rewarded"].to_numpy(bool)
        rt = c["cov"]["rt"].to_numpy(float)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            W = np.column_stack([np.nanmean(c[al][:, (ALIGNS[al] >= a - 1e-9) & (ALIGNS[al] < b - 1e-9)], 1)
                                 for al, (a, b) in ALL_WINDOWS.values()] + [c["precue"]])
        for sub, (nk, nuis) in product(RT_SUBSETS, NUIS_SETS.items()):
            m = rt > RT_SUBSETS[sub] if sub != "all" else np.ones(len(rt), bool)
            b = _fit_columns(_design(c["cov"], nuis)[m], W[m], rew[m], c["cov"][RPE_COL].to_numpy(float)[m],
                             all_coef=True)
            tf = b[4 + nuis.index("trial_frac")] if "trial_frac" in nuis else np.full(W.shape[1], np.nan)
            for j, w in enumerate(list(ALL_WINDOWS) + ["precue_level"]):
                f = np.isfinite(W[m][:, j])
                rows.append(dict(region=c["region"], site=c["site"], subject=c["subject"],
                                 ses_idx=c["ses_idx"], subset=sub, nuis=nk, window=w,
                                 n_rew=int((f & rew[m]).sum()), n_unrew=int((f & ~rew[m]).sum()),
                                 rpe_rew=b[2, j], rpe_unrew=b[3, j], coef_trial_frac=tf[j]))
    return pd.DataFrame(rows)


def tercile_traces(cells):
    """Per site x session x outcome x RPE bin: mean baselined trace in each alignment."""
    rows = []
    for c in cells:
        rew = c["cov"]["rewarded"].to_numpy(bool)
        b = c["cov"]["rpe_bin"].to_numpy(int)
        for align in ALIGNS:
            for o in (True, False):
                for k in range(N_BINS):
                    s = (rew == o) & (b == k)
                    if not s.any():
                        continue
                    with warnings.catch_warnings():
                        warnings.simplefilter("ignore", RuntimeWarning)
                        rows.append(dict(region=c["region"], site=c["site"], subject=c["subject"],
                                         ses_idx=c["ses_idx"], align=align, rewarded=o, rpe_bin=k,
                                         trace=np.nanmean(c[align][s], 0),
                                         frac=np.isfinite(c[align][s]).mean(0)))
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------------------
# 3. pooling and tests
# --------------------------------------------------------------------------------------
def _mouse_stack(df, col, keys):
    """session -> site -> mouse mean of an array column; returns {keys: (subjects, mice x lags)}."""
    out = {}
    for k, g in df.groupby(keys):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            site = g.groupby(["subject", "site"])[col].apply(lambda s: np.nanmean(np.stack(s), 0))
            mouse = site.groupby(level=0).apply(lambda s: np.nanmean(np.stack(s), 0))
        out[k] = (list(mouse.index), np.stack(mouse.to_numpy()))
    return out


def cluster_signflip(A, p_form=CLUSTER_P, n_flips=N_FLIPS, seed=SEED):
    """Cluster-mass test over lags on mice x lags (one-sample, two-sided), sign flips per mouse
    (every flip pattern when 2**n <= n_flips). Mice with NaN at a lag are left out at that lag.
    Returns a list of ``(start, stop, mass, p)`` (indices into the lags, stop exclusive)."""
    A = np.asarray(A, float)
    n = np.isfinite(A).sum(0)

    def tstat(M):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            m = np.nanmean(M, -2)
            s = np.nanstd(M, -2, ddof=1)
            return m / (s / np.sqrt(n))

    crit = stats.t.ppf(1 - p_form / 2, np.maximum(n - 1, 1))

    def clusters(tv):
        out, i = [], 0
        sig = np.where(np.isfinite(tv) & (np.abs(tv) > crit), np.sign(tv), 0)
        while i < len(tv):
            if sig[i] == 0:
                i += 1
                continue
            j = i
            while j < len(tv) and sig[j] == sig[i]:
                j += 1
            out.append((i, j, float(np.nansum(tv[i:j]))))
            i = j
        return out

    obs = clusters(tstat(A))
    if not obs:
        return []
    k = A.shape[0]
    if 2 ** k <= n_flips:
        S = ((np.arange(2 ** k)[:, None] >> np.arange(k)) & 1) * 2 - 1
    else:
        S = np.random.default_rng(seed).choice([-1, 1], size=(n_flips, k))
    T = tstat(S[:, :, None] * A[None])
    null = np.array([max([abs(c[2]) for c in clusters(tv)], default=0.0) for tv in T])
    return [(a, b, m, float((null >= abs(m)).mean())) for a, b, m in obs]


def summarise_lags(lt):
    """Mouse-level time courses and per-lag tests for every (region, align, subset, nuis,
    outcome). Returns ``(curves, lagtab, clus)``."""
    d = pd.DataFrame(lt)
    curves, lag_rows, cl_rows = {}, [], []
    keys = ["region", "align", "subset", "nuis"]
    for o in (False, True):
        term = TERM_OF[o]
        nn, fin = ("n_rew", "fin_rew") if o else ("n_unrew", "fin_unrew")
        cover = {k: np.sum(np.stack(g[fin].to_numpy()), 0) / g[nn].sum() for k, g in d.groupby(keys)}
        stacks = _mouse_stack(d, term, keys)
        for (reg, align, sub, nk), (subj, A) in stacks.items():
            lags = ALIGNS[align]
            cov = cover[(reg, align, sub, nk)]
            A = np.where(cov[None, :] >= MIN_COVERAGE, A, np.nan)
            curves[(reg, align, sub, nk, o)] = (subj, A)
            p = np.full(len(lags), np.nan)
            mean = np.full(len(lags), np.nan)
            npos = np.zeros(len(lags), int)
            nm = np.zeros(len(lags), int)
            for j in range(len(lags)):
                mean[j], p[j], nm[j] = st.wilcoxon_animals(A[:, j])
                npos[j] = int((A[:, j] > 0).sum())
            q = np.full(len(lags), np.nan)
            f = np.isfinite(p)
            if f.any():
                q[f] = multipletests(p[f], method="fdr_bh")[1]
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                sem = np.nanstd(A, 0, ddof=1) / np.sqrt(np.isfinite(A).sum(0))
            lag_rows.append(pd.DataFrame(dict(region=reg, align=align, subset=sub, nuis=nk,
                                              outcome=OUTCOMES[o], lag=lags, coverage=cov, mean=mean, sem=sem, p=p,
                                              q_fdr=q, n_mice=nm, n_positive=npos)))
            for a, b, m, pc in cluster_signflip(A):
                cl_rows.append(dict(region=reg, align=align, subset=sub, nuis=nk, outcome=OUTCOMES[o],
                                    start=lags[a], end=lags[b - 1], mass=m, p=pc, n_mice=len(subj)))
    return curves, pd.concat(lag_rows, ignore_index=True), pd.DataFrame(cl_rows)


def summarise_windows(wt):
    """session -> site -> mouse slopes per window; Wilcoxon over mice; post - pre paired."""
    rows, diff_rows, mice = [], [], []
    for o in (False, True):
        term = TERM_OF[o]
        site = wt.groupby(["region", "subset", "nuis", "window", "subject", "site"])[term].mean()
        mouse = site.groupby(level=["region", "subset", "nuis", "window", "subject"]).mean()
        mice.append(mouse.rename("slope").reset_index().assign(outcome=OUTCOMES[o]))
        nses = wt.dropna(subset=[term]).groupby(["region", "subset", "nuis", "window"])["ses_idx"].nunique()
        ntr = wt.dropna(subset=[term]).groupby(["region", "subset", "nuis", "window"])[
            "n_rew" if o else "n_unrew"].sum()
        for k, g in mouse.groupby(level=["region", "subset", "nuis", "window"]):
            v = g.to_numpy(float)
            m, p, n = st.wilcoxon_animals(v)
            v = v[np.isfinite(v)]
            rows.append(dict(region=k[0], subset=k[1], nuis=k[2], window=k[3], outcome=OUTCOMES[o],
                             mean=m, sem=st.mean_sem(v)[1] if len(v) > 1 else np.nan, p=p, n_mice=n,
                             n_positive=int((v > 0).sum()), n_sessions=int(nses.get(k, 0)),
                             n_trials_site=int(ntr.get(k, 0))))
        wide = mouse.unstack("window")
        for k, g in wide.groupby(level=["region", "subset", "nuis"]):
            for post, pre in POST_PRE:
                dv = (g[post] - g[pre]).to_numpy(float)
                m, p, n = st.wilcoxon_animals(dv)
                diff_rows.append(dict(region=k[0], subset=k[1], nuis=k[2], outcome=OUTCOMES[o],
                                      contrast=f"{post} - {pre}", mean=m, p=p, n_mice=n,
                                      n_positive=int((dv[np.isfinite(dv)] > 0).sum())))
    return pd.DataFrame(rows), pd.DataFrame(diff_rows), pd.concat(mice, ignore_index=True)


def rt_terms(t):
    """RT against RPE within outcome per session (no nuisance; + trial_frac), session -> mouse;
    RT by RPE tercile (mouse means); the RT distribution."""
    rows = []
    for (subj, ses), g in t.groupby(["subject", "ses_idx"]):
        for nk, cov in (("none", []), ("trial_frac", ["trial_frac"])):
            b = tm.fit_rpe_terms(g, "rt", RPE_COL, cov)
            rows.append(dict(subject=subj, ses_idx=ses, nuis=nk, rpe_rew=b["rpe_rew"], rpe_unrew=b["rpe_unrew"]))
    d = pd.DataFrame(rows)
    mouse = d.groupby(["nuis", "subject"])[["rpe_rew", "rpe_unrew"]].mean()
    summ = []
    for nk, g in mouse.groupby(level="nuis"):
        for term, o in (("rpe_unrew", False), ("rpe_rew", True)):
            m, p, n = st.wilcoxon_animals(g[term])
            summ.append(dict(nuis=nk, outcome=OUTCOMES[o], mean_s_per_rpe=m, p=p, n_mice=n,
                             n_positive=int((g[term] > 0).sum()), n_sessions=d["ses_idx"].nunique()))
    by_bin = (t.groupby(["rewarded", "subject", "ses_idx", "rpe_bin"])["rt"].mean()
              .groupby(level=["rewarded", "subject", "rpe_bin"]).mean().reset_index())
    frac = (t.assign(gt03=t["rt"] > 0.3, gt05=t["rt"] > 0.5)
            .groupby(["rewarded", "rpe_bin"])[["gt03", "gt05"]].mean().reset_index())
    return pd.DataFrame(summ), mouse.reset_index(), by_bin, frac


def trial_frac_terms(t, wt, sg):
    """Is ``trial_frac`` a nuisance for the within-outcome RPE slope? A confounder must relate
    to both: (i) RPE vs trial_frac within outcome (per site x session Spearman over the cell's
    trials, session -> site -> mouse; per region, since the cells differ); (ii) the signal vs
    trial_frac given outcome and RPE (the ``trial_frac`` coefficient of the default window fit,
    all trials, session -> site -> mouse). Returns ``(rho, coef)`` summaries."""
    rows = []
    tt = t.set_index(["ses_idx", "trial"])
    for (reg, site, subj, ses), g in sg.groupby(["region", "site", "subject", "ses_idx"]):
        cov = tt.loc[list(zip(g["ses_idx"], g["trial"])), ["rewarded", RPE_COL, "trial_frac"]]
        for o in (False, True):
            h = cov[cov["rewarded"] == o]
            if len(h) >= MIN_PER_OUTCOME:
                rows.append(dict(region=reg, site=site, subject=subj, ses_idx=ses, outcome=OUTCOMES[o],
                                 rho=stats.spearmanr(h[RPE_COL], h["trial_frac"])[0]))
    d = pd.DataFrame(rows)
    mouse = d.groupby(["region", "outcome", "subject", "site"])["rho"].mean().groupby(
        level=["region", "outcome", "subject"]).mean()
    rho = []
    for k, g in mouse.groupby(level=["region", "outcome"]):
        m, p, n = st.wilcoxon_animals(g.to_numpy(float))
        rho.append(dict(region=k[0], outcome=k[1], mean_rho=m, p=p, n_mice=n,
                        n_positive=int((g > 0).sum()), sd_rho_sessions=float(
                            d[(d.region == k[0]) & (d.outcome == k[1])]["rho"].std())))
    w = wt[(wt.subset == "all") & (wt.nuis == DEFAULT_NUIS)]
    cm = (w.groupby(["region", "window", "subject", "site"])["coef_trial_frac"].mean()
          .groupby(level=["region", "window", "subject"]).mean())
    coef = []
    for k, g in cm.groupby(level=["region", "window"]):
        m, p, n = st.wilcoxon_animals(g.to_numpy(float))
        coef.append(dict(region=k[0], window=k[1], mean_coef=m, p=p, n_mice=n,
                         n_positive=int((g > 0).sum())))
    return pd.DataFrame(rho), pd.DataFrame(coef)


# --------------------------------------------------------------------------------------
# plots
# --------------------------------------------------------------------------------------
def _style(ax):
    ax.spines[["top", "right"]].set_visible(False)


def _marks(ax, align, med_rt=None):
    ax.axhline(0, color="k", lw=0.5)
    if align == "choice":
        for x in (0, 0.5, 2.0):
            ax.axvline(x, color="0.5", lw=0.7, ls="--" if x else "-")
    else:
        ax.axvline(0, color="0.5", lw=0.7)
        if med_rt is not None:
            ax.axvline(med_rt, color="0.5", lw=0.7, ls=":")


def fig_traces(tt, med_rt, out):
    """Raw-first: baselined traces by RPE tercile within outcome (mouse mean +- SEM)."""
    stacks = _mouse_stack(tt, "trace", ["region", "align", "rewarded", "rpe_bin"])
    fig, axes = plt.subplots(len(REGIONS), 4, figsize=(16, 3.2 * len(REGIONS)))
    for i, reg in enumerate(REGIONS):
        for j, (align, o) in enumerate(product(ALIGNS, (False, True))):
            ax = axes[i, j]
            lags = ALIGNS[align]
            for k in range(N_BINS):
                subj, A = stacks[(reg, align, o, k)]
                g = tt[(tt.region == reg) & (tt["align"] == align) & (tt.rewarded == o) & (tt.rpe_bin == k)]
                cov = np.mean(np.stack(g["frac"].to_numpy()), 0)
                A = np.where(cov[None, :] >= MIN_COVERAGE, A, np.nan)
                m, s = np.nanmean(A, 0), np.nanstd(A, 0, ddof=1) / np.sqrt(np.isfinite(A).sum(0))
                c = BIN_COLOR[BIN_LABELS[k]]
                ax.plot(lags, m, color=c, lw=1.4, label=f"RPE {BIN_LABELS[k]}")
                ax.fill_between(lags, m - s, m + s, color=c, alpha=0.25, lw=0)
            _marks(ax, align, med_rt)
            ax.set_title(f"{REGION_LABEL[reg]}, {OUTCOMES[o]}, {align} (n={len(subj)} mice)", fontsize=9)
            ax.set_xlabel(ALIGN_LABEL[align], fontsize=8)
            _style(ax)
        axes[i, 0].set_ylabel("minus pre-cue baseline\n(z; ME floor_sd)")
    axes[0, 0].legend(frameon=False, fontsize=7)
    fig.suptitle("Traces by RPE tercile within outcome, pre-cue baseline (−1–0 s before go cue) "
                 "subtracted; session → site → mouse, mean ± SEM over mice. Choice alignment: "
                 f"NaN before the go cue and after the next cue; lags with data on < {MIN_COVERAGE:.0%} of trials "
                 "omitted. Dotted: median RT", fontsize=9)
    fig.tight_layout()
    fig.savefig(out, dpi=130)
    plt.close(fig)


def _sig_bars(ax, lagtab, clus, key, lags, y):
    g = lagtab[(lagtab.region == key[0]) & (lagtab["align"] == key[1]) & (lagtab.subset == key[2])
               & (lagtab.nuis == key[3]) & (lagtab.outcome == key[4])]
    q = g["q_fdr"].to_numpy()
    lo, hi = ax.get_ylim()
    ax.scatter(lags[q < 0.05], np.full((q < 0.05).sum(), y + 0.04 * (hi - lo)), marker="|", color="k", s=20)
    if len(clus):
        c = clus[(clus.region == key[0]) & (clus["align"] == key[1]) & (clus.subset == key[2])
                 & (clus.nuis == key[3]) & (clus.outcome == key[4]) & (clus.p < 0.05)]
        for r in c.itertuples():
            ax.plot([r.start, r.end], [y] * 2, color="#D55E00", lw=3, solid_capstyle="butt")


def fig_slopes(curves, lagtab, clus, med_rt, out, subset="all"):
    """Within-outcome RPE slope vs time: rows = signals, columns = alignment x outcome."""
    fig, axes = plt.subplots(len(REGIONS), 4, figsize=(16, 3.2 * len(REGIONS)))
    for i, reg in enumerate(REGIONS):
        for j, (align, o) in enumerate(product(ALIGNS, (False, True))):
            ax = axes[i, j]
            lags = ALIGNS[align]
            sub = subset if align == "choice" else "all"
            for nk, ls in ((DEFAULT_NUIS, "-"), ("none", "--"), ("rt_trial_frac", ":")):
                g = lagtab[(lagtab.region == reg) & (lagtab["align"] == align) & (lagtab.subset == sub)
                           & (lagtab.nuis == nk) & (lagtab.outcome == OUTCOMES[o])]
                m, s = g["mean"].to_numpy(), g["sem"].to_numpy()
                ax.plot(lags, m, ls, color=REGION_COLOR[reg] if nk != "rt_trial_frac" else "0.35",
                        lw=1.5 if nk == DEFAULT_NUIS else 1,
                        label=NUIS_LABEL[nk] + (" (default)" if nk == DEFAULT_NUIS else ""))
                if nk == DEFAULT_NUIS:
                    ax.fill_between(lags, m - s, m + s, color=REGION_COLOR[reg], alpha=0.25, lw=0)
                    nm = int(g["n_mice"].max())
            _marks(ax, align, med_rt)
            if align == "choice":
                ax.set_xlim(-1.0, 3.05)
            lo, hi = ax.get_ylim()
            top = hi + 0.08 * (hi - lo)
            _sig_bars(ax, lagtab, clus, (reg, align, sub, DEFAULT_NUIS, OUTCOMES[o]), lags, top)
            ax.set_ylim(lo, hi + 0.15 * (hi - lo))
            ax.set_title(f"{REGION_LABEL[reg]}, {OUTCOMES[o]}, {align} (n={nm} mice)", fontsize=9)
            ax.set_xlabel(ALIGN_LABEL[align], fontsize=8)
            _style(ax)
        axes[i, 0].set_ylabel("RPE slope within outcome\n(units per RPE)")
    axes[0, 0].legend(frameon=False, fontsize=7, loc="lower right")
    lab = "" if subset == "all" else f" — choice alignment on trials with {subset.replace('rt', 'RT ')} s"
    fig.suptitle("Within-outcome RPE slope per lag (pre-cue baseline), session → site → mouse, mean ± SEM; "
                 f"black ticks: Wilcoxon over mice, BH q < 0.05; orange: cluster sign-flip p < 0.05 (both {NUIS_LABEL[DEFAULT_NUIS]}); "
                 f"lags with data on < {MIN_COVERAGE:.0%} of trials omitted" + lab, fontsize=9)
    fig.tight_layout()
    fig.savefig(out, dpi=130)
    plt.close(fig)


def fig_rt_subsets(curves, frac_lag, out):
    """Choice alignment: slope on all trials vs RT subsets (+ nuisance), and data per lag."""
    cols = {"all": "k", "rt>0.3": "#0072B2", "rt>0.5": "#E69F00"}
    fig, axes = plt.subplots(len(REGIONS) + 1, 2, figsize=(10, 2.9 * (len(REGIONS) + 1)))
    for i, reg in enumerate(REGIONS):
        for j, o in enumerate((False, True)):
            ax = axes[i, j]
            for sub in RT_SUBSETS:
                subj, A = curves[(reg, "choice", sub, DEFAULT_NUIS, o)]
                m = np.nanmean(A, 0)
                s = np.nanstd(A, 0, ddof=1) / np.sqrt(np.isfinite(A).sum(0))
                nm = int(np.nanmax(np.isfinite(A).sum(0)))
                ax.plot(LAGS_CHOICE, m, color=cols[sub], lw=1.3, label=f"{sub} (≤{nm} mice)")
                ax.fill_between(LAGS_CHOICE, m - s, m + s, color=cols[sub], alpha=0.15, lw=0)
            _marks(ax, "choice")
            ax.set_xlim(-1.0, 3.0)
            ax.set_title(f"{REGION_LABEL[reg]}, {OUTCOMES[o]}", fontsize=9)
            ax.legend(frameon=False, fontsize=6)
            _style(ax)
        axes[i, 0].set_ylabel(f"RPE slope ({NUIS_LABEL[DEFAULT_NUIS]})")
    for j, o in enumerate((False, True)):
        ax = axes[-1, j]
        for sub in RT_SUBSETS:
            ax.plot(LAGS_CHOICE, frac_lag[(sub, o)], color=cols[sub], label=sub)
        _marks(ax, "choice")
        ax.set_xlim(-1.0, 3.0)
        ax.set_ylabel("fraction of all selected trials\nwith data at the lag (NE PL)")
        ax.set_xlabel(ALIGN_LABEL["choice"])
        ax.set_title(f"{OUTCOMES[o]}: coverage (NaN before go cue / after next cue)", fontsize=9)
        _style(ax)
    fig.suptitle("Choice alignment by RT subset (trials with RT above the threshold); mouse mean ± SEM",
                 fontsize=9)
    fig.tight_layout()
    fig.savefig(out, dpi=130)
    plt.close(fig)


def fig_rt(t, rt_mouse, by_bin, out):
    """RT distribution by outcome and RT by RPE tercile per mouse."""
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.6))
    ax = axes[0]
    for o in (False, True):
        ax.hist(t.loc[t.rewarded == o, "rt"], np.arange(0, 1.0, 0.02), histtype="step", density=True,
                color="#E69F00" if o else "0.45", label=OUTCOMES[o])
    for x in (0.3, 0.5):
        ax.axvline(x, color="0.5", ls=":", lw=0.8)
    ax.set_xlabel("RT (s, go cue → choice lick)")
    ax.set_ylabel("density (trials pooled)")
    ax.legend(frameon=False, fontsize=7)
    _style(ax)
    for j, o in enumerate((False, True)):
        ax = axes[1 + j]
        p = by_bin[by_bin.rewarded == o].pivot(index="subject", columns="rpe_bin", values="rt")
        for _, r in p.iterrows():
            ax.plot(range(N_BINS), r.to_numpy(), "-o", color="0.7", ms=2.5, lw=0.7)
        ax.plot(range(N_BINS), p.mean().to_numpy(), "-o", color="k", lw=2)
        ax.set_xticks(range(N_BINS), [f"RPE {b}" for b in BIN_LABELS])
        ax.set_ylabel("RT (s), session → mouse mean")
        ax.set_title(f"{OUTCOMES[o]} (n={len(p)} mice)", fontsize=9)
        _style(ax)
    fig.suptitle("RT and RPE within outcome (RPE terciles within session × outcome)", fontsize=9)
    fig.tight_layout()
    fig.savefig(out, dpi=130)
    plt.close(fig)


def fig_windows(wmice, wsumm, out, subset="all"):
    """Key windows (go-cue and choice alignment): per-mouse slopes (default nuisance set)."""
    groups = [list(CUE_WINDOWS), list(KEY_WINDOWS)]
    lab = {"cue_0_0.2": "cue\n0–0.2", "cue_0.5_1": "cue\n0.5–1", "cue_1_2": "cue\n1–2",
           "pre_-0.5_-0.2": "ch\n−0.5–−0.2", "pre_-0.2_0": "ch\n−0.2–0", "post_0_0.5": "ch\n0–0.5",
           "post_0.5_2": "ch\n0.5–2"}
    fig, axes = plt.subplots(2, len(REGIONS), figsize=(4.6 * len(REGIONS), 7))
    for i, o in enumerate(("unrewarded", "rewarded")):
        for j, reg in enumerate(REGIONS):
            ax = axes[i, j]
            sel = (wmice.region == reg) & (wmice.subset == subset) & (wmice.nuis == DEFAULT_NUIS) & (wmice.outcome == o)
            g = wmice[sel].pivot(index="subject", columns="window", values="slope")
            sm = wsumm[(wsumm.region == reg) & (wsumm.subset == subset) & (wsumm.nuis == DEFAULT_NUIS)
                       & (wsumm.outcome == o)].set_index("window")
            x0 = 0
            ticks, labels = [], []
            for grp in groups:
                x = np.arange(len(grp)) + x0
                v = g[grp]
                for _, r in v.iterrows():
                    ax.plot(x, r.to_numpy(), color="0.8", lw=0.6)
                ax.errorbar(x, v.mean(), v.std(ddof=1) / np.sqrt(v.notna().sum()), fmt="o",
                            color=REGION_COLOR[reg], ms=5)
                for xx, w in zip(x, grp):
                    ax.text(xx, v[w].mean(), f"  {st.stars(sm.loc[w, 'p'])}", fontsize=7, va="bottom")
                ticks += list(x)
                labels += [lab[w] for w in grp]
                x0 += len(grp) + 1
            ax.axhline(0, color="k", lw=0.5)
            ax.set_xticks(ticks, labels, fontsize=7)
            ax.set_title(f"{REGION_LABEL[reg]}, {o} (n={len(g)} mice)", fontsize=9)
            _style(ax)
        axes[i, 0].set_ylabel(f"RPE slope ({NUIS_LABEL[DEFAULT_NUIS]})")
    fig.suptitle(f"Within-outcome RPE slope of window means (pre-cue baseline), {subset} trials; left: s from go "
                 "cue, right: s from choice lick (NaN before the go cue); grey: mice; mean ± SEM; Wilcoxon over mice",
                 fontsize=9)
    fig.tight_layout()
    fig.savefig(out, dpi=130)
    plt.close(fig)


# --------------------------------------------------------------------------------------
# run / main
# --------------------------------------------------------------------------------------
def run(table_dir=TABLE_DIR, data_dir=DATA_DIR, me_root=ME_ROOT, out_dir=OUT_DIR, reuse=False):
    log = []
    t, keep, sg, table = trial_set(table_dir, data_dir, me_root, log)
    cache = f"{out_dir}/grid_cache.pkl"
    if reuse and os.path.exists(cache):
        with open(cache, "rb") as fh:
            grid = pickle.load(fh)
    else:
        grid = read_grid(t, sg, table, data_dir, me_root)
        with open(cache, "wb") as fh:
            pickle.dump(grid, fh)
    chk = grid_check(grid, sg)
    cells = list(_cells(t, sg, grid))
    lt = lag_terms(cells)
    curves, lagtab, clus = summarise_lags(lt)
    wt = window_terms(cells)
    wsumm, wdiff, wmice = summarise_windows(wt)
    tt = tercile_traces(cells)
    rt_summ, rt_mouse, rt_bin, rt_frac = rt_terms(t)
    tf_rho, tf_coef = trial_frac_terms(t, wt, sg)
    # coverage per lag, NE PL cells (choice alignment)
    frac_lag = {}
    for sub, thr in RT_SUBSETS.items():
        for o in (False, True):
            num = np.zeros(len(LAGS_CHOICE))
            den = 0
            for c in cells:
                if c["region"] != "PL":
                    continue
                m = (c["cov"]["rewarded"].to_numpy(bool) == o) & (c["cov"]["rt"].to_numpy(float) > thr)
                num += np.isfinite(c["choice"][m]).sum(0)
                den += int(((c["cov"]["rewarded"].to_numpy(bool) == o)).sum())
            frac_lag[(sub, o)] = num / max(den, 1)
    return dict(t=t, sg=sg, log=log, chk=chk, lag_terms=pd.DataFrame(lt), curves=curves, lagtab=lagtab,
                clus=clus, wt=wt, wsumm=wsumm, wdiff=wdiff, wmice=wmice, tt=tt, rt_summ=rt_summ,
                rt_mouse=rt_mouse, rt_bin=rt_bin, rt_frac=rt_frac, frac_lag=frac_lag,
                tf_rho=tf_rho, tf_coef=tf_coef)


def counts_table(res):
    """n per region x outcome x subset: mice, sites, sessions, trials (cells with a fit at the
    key windows)."""
    wt = res["wt"]
    rows = []
    for (reg, sub), g in wt[wt.nuis == DEFAULT_NUIS].groupby(["region", "subset"]):
        for o in (False, True):
            term = TERM_OF[o]
            for w in ALL_WINDOWS:
                h = g[(g.window == w) & g[term].notna()]
                rows.append(dict(region=reg, subset=sub, outcome=OUTCOMES[o], window=w,
                                 mice=h["subject"].nunique(), sites=h["site"].nunique(),
                                 sessions=h["ses_idx"].nunique(),
                                 trial_site_rows=int(h["n_rew" if o else "n_unrew"].sum())))
    return pd.DataFrame(rows)


def main(table_dir=TABLE_DIR, data_dir=DATA_DIR, me_root=ME_ROOT, out_dir=OUT_DIR, reuse=False):
    os.makedirs(out_dir, exist_ok=True)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        res = run(table_dir, data_dir, me_root, out_dir, reuse)
    lmo.print_log(res["log"])
    pd.DataFrame(res["log"], columns=["step", "N", "animals"]).to_csv(f"{out_dir}/log.csv", index=False)
    print("grid vs S-4 table, max |difference|:\n", res["chk"].to_string())
    res["chk"].to_csv(f"{out_dir}/grid_check.csv")
    res["lagtab"].to_csv(f"{out_dir}/lag_slopes.csv", index=False)
    res["clus"].to_csv(f"{out_dir}/clusters.csv", index=False)
    res["wsumm"].to_csv(f"{out_dir}/window_slopes.csv", index=False)
    res["wdiff"].to_csv(f"{out_dir}/window_post_minus_pre.csv", index=False)
    res["wmice"].to_csv(f"{out_dir}/window_slopes_mouse.csv", index=False)
    res["rt_summ"].to_csv(f"{out_dir}/rt_rpe_slope.csv", index=False)
    res["rt_bin"].to_csv(f"{out_dir}/rt_by_rpe_bin.csv", index=False)
    res["rt_frac"].to_csv(f"{out_dir}/rt_fraction_slow.csv", index=False)
    res["tf_rho"].to_csv(f"{out_dir}/trial_frac_vs_rpe.csv", index=False)
    res["tf_coef"].to_csv(f"{out_dir}/trial_frac_coef.csv", index=False)
    counts = counts_table(res)
    counts.to_csv(f"{out_dir}/counts.csv", index=False)
    with open(f"{out_dir}/settings.txt", "w") as f:
        f.write(f"table_dir={table_dir}\ndefault_nuisance={DEFAULT_NUIS}: {NUISANCE}\nnuisance_sets={NUIS_SETS}\nMIN_PER_OUTCOME={MIN_PER_OUTCOME}\n"
                f"RT_SUBSETS={RT_SUBSETS}\nKEY_WINDOWS={KEY_WINDOWS}\nCUE_WINDOWS={CUE_WINDOWS}\nMIN_RPE_SD={MIN_RPE_SD}\nMIN_COVERAGE={MIN_COVERAGE}\nCLUSTER_P={CLUSTER_P}\nN_FLIPS={N_FLIPS}\n")
    med_rt = float(res["t"]["rt"].median())
    fig_traces(res["tt"], med_rt, f"{out_dir}/m10s2d_a_traces_by_rpe.png")
    fig_slopes(res["curves"], res["lagtab"], res["clus"], med_rt, f"{out_dir}/m10s2d_b_rpe_slope_time.png")
    fig_rt_subsets(res["curves"], res["frac_lag"], f"{out_dir}/m10s2d_c_rpe_slope_rt_subsets.png")
    fig_rt(res["t"], res["rt_mouse"], res["rt_bin"], f"{out_dir}/m10s2d_d_rt_vs_rpe.png")
    fig_windows(res["wmice"], res["wsumm"], f"{out_dir}/m10s2d_e_windows_all.png", "all")
    fig_windows(res["wmice"], res["wsumm"], f"{out_dir}/m10s2d_e_windows_rt03.png", "rt>0.3")
    return res


# --------------------------------------------------------------------------------------
# script entry point
#
# Usage. Run from ``code/dane`` as a module (absolute imports of ``shared`` / ``analysis``).
#
# From the command line:
#
#     python -m analysis.rpe_slope_timecourse                       # default S-4 table (v2)
#     python -m analysis.rpe_slope_timecourse --table-dir /root/capsule/scratch/dane/s4/trial_table_v1
#     python -m analysis.rpe_slope_timecourse --reuse                # reuse the grid cache
#
# From Python or a notebook:
#
#     from analysis import rpe_slope_timecourse as rst
#     res = rst.main()                                               # everything
#     res = rst.main(out_dir="/root/capsule/scratch/dane/m10/step2/time_resolved", reuse=True)
#
# Selection is step 2's (all mice and sites of the ME sessions; no subject or region subset).
# Outputs (CSV + PNG + grid_cache.pkl) go to ``out_dir``, default
# /root/capsule/scratch/dane/m10/step2/time_resolved. Importing defines functions only.
# --------------------------------------------------------------------------------------
if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--table-dir", default=TABLE_DIR)
    ap.add_argument("--data-dir", default=DATA_DIR)
    ap.add_argument("--me-root", default=ME_ROOT)
    ap.add_argument("--out-dir", default=OUT_DIR)
    ap.add_argument("--reuse", action="store_true", help="reuse grid_cache.pkl in out_dir")
    a = ap.parse_args()
    main(a.table_dir, a.data_dir, a.me_root, a.out_dir, a.reuse)
