"""
Stage 6, supporting: do DA and NE before the go cue track how fast the mouse responds on that
trial, and does reward history reach RT through them? (fip_19's sections and M-12 step 2's
controls, moved from ``precue_state_m12`` without change.)

Reads the per-trial tables :mod:`analysis.precue_state` writes (``<out>/precue_state/trials.parquet``,
``site_trials.parquet``, ``cue_traces.csv``); it imports no other analysis file. Run that module
first. ME rows (region ``ME``, added there for stage 6) are left out here, so the regions are the
old ones (latNAcc, medNAcc, PL).

=============================================  =================================================
fip_19                                         here
=============================================  =================================================
§3 lick RT and ME-onset latency (cell 9)       :func:`readiness_measures`, :func:`fig_readiness`
§4 pre-cue level vs RT, detrended (cell 11)    :func:`coupling`, :func:`summarize`
                                               (``pre_rt``, ``pre_rt_summary``, ``pre_rt_sign_counts``)
§4 strip plot (cell 12)                        :func:`plot_precue_vs_rt`; its jitter draws are
                                               taken from the generator in :func:`run`
§5 τ scan (cell 14)                            :func:`tau_scan` (``tau_profile``, ``best_tau``)
§5 mediation (cells 15-16)                     :func:`mediation`, :func:`mediation_summary`
§6 cue response by RT (cell 18)                ``cue_traces`` (computed in ``precue_state``)
§6 cue response vs RT (cell 19)                ``cue_rt``, ``cue_rt_summary``
§6 RT ~ pre + cue response (cell 20)           :func:`tonic_phasic` (``tonic_phasic_summary``)
§7 numbers (cell 22)                           ``numbers``
step 2 controls (pre-cue ME, time since the    :func:`control_coupling`, :func:`control_mediation`,
last outcome as covariates)                    :func:`covariate_relations`
=============================================  =================================================

Definitions, statistics and random draws are precue_state_m12's: per session x site, both series
minus their ``DETREND_WIN``-trial running median; Spearman r against ``N_SHIFT`` circular shifts
(>= ``MIN_SHIFT`` trials); session -> site -> mouse means; Wilcoxon over mice. One generator
(``SEED``) in the notebook's order (§4 nulls, §4 plot jitter, §6 nulls); step 2 its own
(``CONTROL_SEED``).
"""

import argparse
import dataclasses
import os
import time
import warnings
import zlib
from typing import Dict, Optional, Sequence, Tuple

import matplotlib
import matplotlib.axes
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

from shared import paths as _paths
from shared import behavior as bh
from shared import config as cfg
from shared import fip_sessions as fsn
from shared import impulse_basis as ib
from shared import signal as su
from shared import stats as st
from shared import style as sty
from shared import tail_movement as tmv
from shared import trial_table as s4

NAME = "precue_state"
OUT_DIR = _paths.REORG

#: grid rate, Hz (cue-trace lags)
FS = 20.0
#: ME onset after the go cue counted within the 1 s response window, s
ME_LAT_MAX_S = 1.0
#: included trials a session x site needs
MIN_TRIALS = 50
#: early cue-response window, s from the go cue
CUE_WIN = (0.0, 0.3)
#: slow trials: RT above this, s
SLOW_RT_S = 0.3
#: running-median detrend window, trials; shift null: shifts and smallest shift, trials
DETREND_WIN = 50
N_SHIFT, MIN_SHIFT = 500, 20
#: reward-history time constants scanned, trials
TAUS = [0.5, 0.75, 1, 1.5, 2, 3, 4, 6, 8, 12, 16, 24, 32]
#: seeds: the port's one generator, and step 2's
SEED = 0
CONTROL_SEED = 1
#: regions analysed, DA first (the notebook's draw order)
REGIONS = ("latNAcc", "medNAcc", "PL")
SIG_OF = {"latNAcc": "da", "medNAcc": "da", "PL": "ne"}
READY = {"log_rt": "log lick RT", "log_me_lat": "log ME-onset latency"}
SET_ALL, SET_NO_ME = "all trials", "no ME onset −1–0 s"
SET_SLOW = f"RT > {SLOW_RT_S} s"
COVARIATES = {"me_pre": "pre-cue ME", "log_since_outcome": "log time since last outcome"}
CONTROL_SUBSETS = {
    "all sessions": ("log_since_outcome",),
    "sessions with ME": ("me_pre", "log_since_outcome"),
}

_NEUTRAL = "#666666"
NULL_COLOR = "#9b9b9b"
REGION_COLOR = {r: sty.region_color[r] for r in REGIONS}
RT_BINS = ((SLOW_RT_S, 0.45), (0.45, 1.0))
TRACE_LAGS = np.arange(-1.0, 1.5 + 1e-9, 1 / FS)


def zs(x):
    """z-score with the population SD (the notebook's ``zs``)."""
    x = np.asarray(x, float)
    return (x - np.mean(x)) / np.std(x)


def reward_history(table, tau, ignore_weight=0.05):
    """Exponentially weighted earned reward over the trials before each trial.

    ``h[n] = sum_k (1 - a) a^(k-1) rewarded[n-k]``, ``a = exp(-1/tau)``. NaN where the history
    reaches an unusable outcome at a lag whose weight is >= ``ignore_weight`` of lag 1's.
    ``table`` holds ``session, trial, rewarded, outcome_unusable``; aligned to its index. Auto-water trials are
    ``outcome_unusable`` (extra reward), so they add 0 and make the history NaN within reach: the value is the earned
    reward's history also with ``rewarded`` = water delivered (review H-1; on the 296 sessions 0 of 143,839 trials
    differ between the two readings at any tau, checker 3).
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
# plots: ``plot_*(tables, ax=None, ...)`` (the entry-point contract; ``tables`` = :func:`run`'s dict).
# Each returns its figure. The old order ``plot_*(ax, res, ...)`` still works (the arguments are swapped).
# --------------------------------------------------------------------------------------
def _setup(tables, ax, size=(4.5, 3.4)):
    """``(tables, ax, fig)``; swaps the old ``(ax, res)`` order; a new figure when ``ax`` is None."""
    if isinstance(tables, matplotlib.axes.Axes):
        tables, ax = ax, tables
    if ax is None:
        fig, ax = plt.subplots(figsize=size)
    else:
        fig = ax.figure
    return tables, ax, fig


def _n_lab(df, mice_col="subject"):
    """"{trials:,} trials, {sessions} sessions, {mice} mice" of a trial table."""
    return (f"{len(df):,} trials, {df['session'].nunique()} sessions, "
            f"{df[mice_col].nunique()} mice")


def _style_ax(ax):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    return ax


def _region_label(region):
    return {"latNAcc": "DA latNAcc", "medNAcc": "DA medNAcc", "PL": "NE PL"}[region]


def plot_rt_hist(tables, ax=None):
    """§3: first-lick RT on included trials."""
    res, ax, fig = _setup(tables, ax)
    inc = res["trials"][res["trials"]["include"]]
    bins = np.linspace(0, 1.0, 51)
    ax.hist(inc["rt"], bins, color="0.4")
    ax.axvline(inc["rt"].median(), color="k", ls="--", lw=1)
    ax.set(xlabel="first-lick RT (s)", ylabel="trials")
    ax.set_title(f"lick RT\n{_n_lab(inc)}", fontsize=8)
    _style_ax(ax)
    return fig


def plot_me_latency_hist(tables, ax=None):
    """§3: first ME onset after the go cue (ME sessions)."""
    res, ax, fig = _setup(tables, ax)
    inc = res["trials"][res["trials"]["include"] & res["trials"]["has_me"]]
    ax.hist(inc["me_lat"].dropna(), np.linspace(0, 1.0, 51), color="0.25")
    ax.set(xlabel="first ME onset after the go cue (s)")
    ax.set_title(f"ME-onset latency\n{_n_lab(inc[inc['me_lat'].notna()])}", fontsize=8)
    _style_ax(ax)
    return fig


def plot_rt_me_latency(tables, ax=None):
    """§3: per animal, Spearman r of log RT and log ME latency against median RT - ME latency."""
    res, ax, fig = _setup(tables, ax)
    r = res["readiness_animals"]
    ax.scatter(r["lead"], r["r"], color="0.25")
    ax.set(xlabel="median lick RT − ME latency (s)", ylabel="Spearman r, log RT × log ME latency",
           title=f"per animal ({len(r)} mice)")
    _style_ax(ax)
    return fig


def plot_precue_vs_rt(tables, ax=None, label=SET_ALL, seed=0):
    """§4: animal-mean detrended r of the pre-cue level with each readiness measure."""
    res, ax, fig = _setup(tables, ax, (5.5, 4.2))
    rng = np.random.default_rng(seed)
    pre_rt = res["pre_rt"]
    regions = [r for r in REGIONS if r in set(pre_rt["region"])]
    k, ticks, n_by = 0, [], {}
    for region in regions:
        for y in READY:
            g = pre_rt[(pre_rt["set"] == label) & (pre_rt["region"] == region) & (pre_rt["y"] == y)]
            animal = _animal_means(g, [], ["r"])["r"] if len(g) else pd.Series(dtype=float)
            n_by[region] = max(n_by.get(region, 0), len(animal))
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
    ax.set_title(label + "\n" + ", ".join(f"{_region_label(r)} {n} mice" for r, n in n_by.items()),
                 pad=16, fontsize=9)
    ax.set_ylabel("detrended Spearman r (animal mean)")
    _style_ax(ax)
    return fig


def plot_tau(tables, ax=None):
    """§5: R² of log RT on reward history against τ, per animal and mean."""
    res, ax, fig = _setup(tables, ax)
    curves = res["tau_profile"].pivot(index="subject", columns="tau", values="r2")
    for _, c in curves.iterrows():
        ax.plot(np.log2(c.index.to_numpy(float)), c.values, color="0.6", lw=0.8)
    ax.plot(np.log2(curves.columns.to_numpy(float)), curves.mean(), color="k", lw=2)
    ax.set_xticks(np.log2(TAUS[::2]), [f"{t:g}" for t in TAUS[::2]])
    ax.set(xlabel="τ (trials)", ylabel="R², log RT",
           title=f"reward history and RT (τ = {res['TAU']:g}), {len(curves)} mice")
    _style_ax(ax)
    return fig


def plot_mediation(tables, ax=None, reward="reward_history", animal=None, title=None):
    """§5: animal-mean mediation paths per region (bars) with animals (points)."""
    res, ax, fig = _setup(tables, ax)
    animal = res["mediation_animals"] if animal is None else animal
    a = animal.xs(reward, level="reward")
    regions = [r for r in REGIONS if r in set(a.index.get_level_values("region"))]
    w = 0.8 / max(len(regions), 1)
    for i, region in enumerate(regions):
        g = a.xs(region, level="region")
        for j, col in enumerate(("total", "a", "b", "indirect")):
            x = j + (i - (len(regions) - 1) / 2) * w
            ax.bar(x, g[col].mean(), w, color=REGION_COLOR[region], alpha=0.6,
                   label=f"{_region_label(region)} ({len(g)} mice)" if j == 0 else None)
            ax.scatter(np.full(len(g), x), g[col], color=REGION_COLOR[region], s=8, zorder=3)
    ax.axhline(0, color=NULL_COLOR, lw=0.8)
    ax.set_xticks(range(4), ["reward → RT", "reward → pre (a)", "pre → RT | reward (b)", "a·b"],
                  fontsize=7, rotation=20, ha="right")
    ax.set(ylabel="standardized coefficient",
           title=title or f"mediation, {reward.replace('_', ' ')}")
    ax.legend(frameon=False, fontsize=7)
    _style_ax(ax)
    return fig


def plot_cue_traces(tables, ax=None, region="latNAcc"):
    """§6: z - pre-cue level around the go cue on trials with RT 0.3–0.45 s and 0.45–1 s
    (animal mean ± SEM)."""
    res, ax, fig = _setup(tables, ax)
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
    n_mice = tr.loc[tr["region"] == region, "subject"].nunique()
    ax.set(xlabel="time from go cue (s)", ylabel="z − pre-cue level", title=f"{_region_label(region)}, {n_mice} mice")
    ax.legend(frameon=False, fontsize=7)
    _style_ax(ax)
    return fig


def plot_controls(tables, ax=None, subset="sessions with ME", seed=0):
    """Step 2: animal-mean detrended r of pre-cue level × log RT with each covariate set
    partialled out (same trials within the subset), per region."""
    res, ax, fig = _setup(tables, ax)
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
                       s=12, zorder=3, label=f"{_region_label(region)} ({len(animal)} mice)" if j == 0 else None)
            ax.hlines(animal.mean(), x - w / 2.5, x + w / 2.5, color="k", lw=1.5)
    ax.axhline(0, color=NULL_COLOR, lw=0.8)
    names = {"none": "none", "me_pre": "pre-cue ME", "log_since_outcome": "time since\noutcome",
             "me_pre + log_since_outcome": "both"}
    ax.set_xticks(range(len(sets)), [names.get(s, s) for s in sets], fontsize=7)
    ax.set(ylabel="detrended r, pre × log RT (animal mean)", title=f"covariates partialled out ({subset})")
    ax.legend(frameon=False, fontsize=7)
    _style_ax(ax)
    return fig


def fig_readiness(res):
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.2))
    plot_rt_hist(res, axes[0])
    plot_me_latency_hist(res, axes[1])
    plot_rt_me_latency(res, axes[2])
    fig.tight_layout()
    return fig


def fig_precue_vs_rt(res):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True)
    plot_precue_vs_rt(res, axes[0], SET_ALL)
    plot_precue_vs_rt(res, axes[1], SET_NO_ME)
    fig.tight_layout()
    return fig


def fig_reward_mediation(res):
    fig, axes = plt.subplots(1, 3, figsize=(14, 3.4))
    plot_tau(res, axes[0])
    plot_mediation(res, axes[1], "reward_history", title=f"mediation, reward history τ = {res['TAU']:g}")
    plot_mediation(res, axes[2], "prev_rewarded", title="mediation, previous trial rewarded")
    fig.tight_layout()
    return fig


def fig_cue_response(res):
    regions = [r for r in REGIONS if r in set(res["cue_traces"]["region"])]
    fig, axes = plt.subplots(1, len(regions), figsize=(4.5 * len(regions), 3.2), sharey=True,
                             squeeze=False)
    for ax, region in zip(axes[0], regions):
        plot_cue_traces(res, ax, region)
    fig.tight_layout()
    return fig


def fig_controls(res):
    fig, axes = plt.subplots(1, 3, figsize=(15, 3.6))
    plot_controls(res, axes[0], "sessions with ME")
    cm = res["control_mediation"]
    cm = cm[(cm["subset"] == "sessions with ME")]
    for ax, cs, title in ((axes[1], "none", "mediation (reward history), ME sessions, no covariate"),
                          (axes[2], "me_pre + log_since_outcome",
                           "… with pre-cue ME + time since outcome")):
        g = cm[cm["covariates"] == cs]
        animal = _animal_means(g, ["reward"], ["total", "a", "b", "direct", "indirect"])
        plot_mediation(res, ax, "reward_history", animal=animal, title=title)
    fig.tight_layout()
    return fig


FIGURES = (("readiness_measures", fig_readiness), ("precue_vs_rt", fig_precue_vs_rt),
           ("reward_mediation", fig_reward_mediation), ("cue_response_slow_trials", fig_cue_response),
           ("controls", fig_controls))




# --------------------------------------------------------------------------------------
# run (precue_state_m12.run from the tables onward; the tables come from precue_state)
# --------------------------------------------------------------------------------------
def run(table, site, traces, seed=SEED, control_seed=CONTROL_SEED, controls=True, verbose=True):
    """fip_19's sections and step 2's controls on ``precue_state``'s ``trials`` and
    ``site_trials`` (ME rows dropped) and its ``cue_traces``. Returns a dict of tidy tables."""
    t_start = time.time()
    rng = np.random.default_rng(seed)
    table = table.copy()
    site = site[site["region"].isin(REGIONS)].copy()
    inc_t = table[table["include"]]
    inc = site[site["include"]]
    readiness, r_lat = readiness_measures(inc_t)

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

    res = dict(trials=table, site_trials=site, readiness=readiness,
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


TABLES = ["readiness", "readiness_animals", "pre_rt", "pre_rt_summary", "pre_rt_sign_counts", "tau_profile",
          "best_tau", "mediation", "mediation_summary", "cue_rt", "cue_rt_summary", "tonic_phasic",
          "tonic_phasic_summary", "numbers", "control_coupling", "control_coupling_summary",
          "control_mediation", "control_mediation_summary", "covariate_relations_summary",
          "since_outcome_quantiles"]
INDEXED = ("readiness", "readiness_animals", "pre_rt_sign_counts", "best_tau", "since_outcome_quantiles")


#: stored stage outputs: an existing folder under here is not overwritten unless asked (``overwrite=True``)
PROTECTED_ROOT = _paths.STORED_ROOT


def _refuse_overwrite(folder: str, overwrite: bool) -> None:
    """Stop before writing into an existing stage folder under :data:`PROTECTED_ROOT` (the stored outputs
    other stages and checks read), unless ``overwrite``."""
    root = os.path.realpath(PROTECTED_ROOT)
    f = os.path.realpath(folder)
    if not overwrite and (f == root or f.startswith(root + os.sep)) and os.path.isdir(f) and os.listdir(f):
        raise SystemExit(f"{folder} exists under {PROTECTED_ROOT}: refusing to overwrite the stored outputs. "
                         "Write elsewhere with --out-dir, or pass --overwrite (overwrite=True).")


def main(out_dir: str = OUT_DIR, seed: int = SEED, verbose: bool = True, overwrite: bool = False) -> dict:
    """Read ``<out_dir>/precue_state/`` (written by ``precue_state.main``), run, and write the
    tables and figures to ``<out_dir>/precue_state/supp/`` (an existing folder under
    ``scratch/dane/reorg`` only with ``overwrite``)."""
    matplotlib.use("Agg")
    warnings.filterwarnings("ignore", message="Mean of empty slice")
    t0 = time.time()
    src = os.path.join(out_dir, NAME)
    out = os.path.join(src, "supp")
    _refuse_overwrite(out, overwrite)
    os.makedirs(out, exist_ok=True)
    table = pd.read_parquet(os.path.join(src, "trials.parquet"))
    site = pd.read_parquet(os.path.join(src, "site_trials.parquet"))
    traces = pd.read_csv(os.path.join(src, "cue_traces.csv"))
    res = run(table, site, traces, seed=seed, verbose=verbose)
    for name in TABLES:
        if name in res:
            res[name].to_csv(os.path.join(out, f"{name}.csv"), index=name in INDEXED)
    for name, make in FIGURES:
        fig = make(res)
        fig.savefig(os.path.join(out, f"supp_{name}.png"), dpi=150, bbox_inches="tight")
        plt.close(fig)
    if verbose:
        print(res["numbers"].to_string(float_format=lambda v: f"{v:.3g}"))
        print(f"wrote {out} in {time.time() - t0:.0f} s", flush=True)
    return res


# ======================================================================================
# Tail sections (I-2, 2026-12-16): the exploratory reward-tail analyses of fig/wip_2026_12_14, promoted
# ======================================================================================
# These read the stage 6 tables (``<out>/precue_state/``: s5_rows, impulse_preds, site_trials,
# impulse_kernels, impulse_taus, ev_kernels_per_mouse), the session record cache (M-9's, with z, ME, licks,
# ME onsets and the trial table per session) and the asset's ``df_trials.parquet`` (outcome event times).
# Sections (``run_tail(..., sections=...)``):
#
#   T1 ``movement_control``  supporting (primary for the movement conclusion of the pre-cue section)
#        value slope (Q_chosen) of pre-cue DA and NE under: none; movement covariates; the reward tail;
#        a movement tail of equal flexibility (licks and ME onsets as events, same knots and folds); both;
#        held-out R2 of each tail, and how much the two tails overlap (overall and from lags > 15 s)
#   T2 ``psth_by_q``         supporting  go-cue DA and NE by within-session Q_chosen tercile, no baseline
#   T3 ``variance``          supporting  R2 of Q, tail, both, Q after the tail: in sample (free gains per
#                                        site x session, as the WIP) and cross-validated (5 folds by session)
#   T4 ``tail_summary``      supporting  what the DA tail is: two exponentials on the mean kernel next to the
#                                        per-mouse fits, rewards in a row, spread of the tail vs phasic peaks
#   T5 ``post_outcome``      supporting  lick rate, ME, DA and NE after rewarded and unrewarded outcomes to
#                                        20 s, each trial cut at the next go cue; differences by lag bin
#        panel 4b's view of the same trials (to 20 s, window means; ``t5_p4b_*``, read by
#                                        fig/paper_2026_12/panel_4b.py)
#   example                  (plots)     the example session's continuous trace with the tail, trial by
#                                        trial, and "how the model works" (h1-h4)
#   T7 ``tail_gain``         supporting  the tail's gain in the post-outcome level; the tail's reliability
#   T8 ``switch_precue``     supporting  a control (I-9): the pre-cue level on expected reward with a switch term,
#                                        the past-reward prediction and the previous outcome (switch rows of stage 4's
#                                        ``switch`` section); read by fig/paper_2026_12/panel_switch.py
#   T9 ``laterality``        supporting  a control (I-9): left against right DA site, contra against ipsi choice
#                                        (section 5 rows); read by fig/paper_2026_12/panel_laterality.py
#   T10 ``tail_movement``    supporting  is the reward tail movement? (I-10) Three tests where reward and movement
#                                        come apart: A the tail on still trials (no late lick, low pre-cue ME);
#                                        B dose (post-outcome licking, ME) within rewarded trials; C (primary) the
#                                        DA that movement predicts when fitted without reward, applied to all movement
TAIL_SECTIONS = {"movement_control": ("T1", "supporting"), "psth_by_q": ("T2", "supporting"),
                 "variance": ("T3", "supporting"), "tail_summary": ("T4", "supporting"),
                 "post_outcome": ("T5", "supporting"), "example": ("T6", "supporting"),
                 "tail_gain": ("T7", "supporting"), "switch_precue": ("T8", "supporting"),
                 "laterality": ("T9", "supporting"), "tail_movement": ("T10", "supporting")}
RECORDS_PATH = _paths.RECORDS_PATH
DATA_DIR = "/root/capsule/data/DANE_bilateral"
#: the impulse model's knots (stage 6's ``KNOTS``), s
KNOTS = (5, 6, 7, 8.5, 10, 12.5, 15, 20, 27, 36, 50, 70, 100, 140, 200, 300)
TCOLOR = {"R": "#E69F00", "U": "#999999", "N": "#56B4E9"}
TLABEL = {"R": "reward", "U": "no reward", "N": "no response"}
SIGCOL = {"latNAcc": sty.region_color["latNAcc"], "PL": sty.region_color["PL"], "ME": "#444444"}
SIGNAME = {"latNAcc": "DA", "PL": "NE", "ME": "ME"}


@dataclasses.dataclass(frozen=True)
class Settings:
    """Every analytic choice of the tail sections (T1-T6). Defaults reproduce the WIP scripts of
    ``fig/wip_2026_12_14`` where they had a number; the additions are marked."""
    # ---- T1 value slope ----
    slope_regions: Tuple[str, ...] = ("latNAcc", "PL")
    min_rows: int = 50                       # site x session rows an OLS needs
    move_covs: Tuple[str, ...] = ("me_pre", "log_since_lick", "prev_licks")
    since_lick_floor_s: float = 0.05         # log(max(s since the last lick, floor))
    need_prev_trial: bool = True             # the previous trial must be in the table (lick history)
    nuisance: Tuple[str, ...] = ("trial_frac",)
    # ---- T1 impulse tails (stage 6's model; the movement tail is new) ----
    knots: Tuple[float, ...] = KNOTS
    lmax: float = 300.0
    ref_before_cue_s: float = 0.5            # lags to the pre-cue window's centre
    cutoff_before_cue_s: float = 1.0         # events before the pre-cue window only
    nfold: int = 5
    event_rule: str = "reward_time"          # stage 6's rule for unresponded rewarded trials
    lick_refractory_s: float = 0.040         # S-4 v2 licks, choice lick kept
    tail_regions: Tuple[str, ...] = ("latNAcc", "PL")
    #: which reward tail the comparison uses: "refit" = refitted on the sessions with ME onsets, the same rows
    #: and folds as the movement tail (new default); "stored" = stage 6's ``tail_cue`` (all sessions; the WIP's)
    reward_tail: str = "refit"
    late_lag_s: float = 15.0                 # "late" part of a tail: events more than this many s back
    # ---- T1 movement-tail variants (added after the check of I-2, 2026-12-16): which events carry the
    # movement tail. Each is fitted like the reward tail (same rows, folds, guard), alone and next to it ----
    move_variants: Tuple[str, ...] = ("bouts", "me", "licks", "after_no_reward", "far_from_reward")
    bout_gap_s: float = 0.7                  # lick-bout onsets: first lick after a gap > this (bu.lick_bouts' gap)
    far_from_reward_s: float = 15.0          # "far from reward": no reward event within this many s before
    #: random control: keep each lick / ME onset with this probability (the share "after_no_reward" keeps,
    #: 269,026 / 1,108,611 events in the check); one draw per seed, seeded by (seed, session)
    random_frac: float = 0.2427
    random_seeds: Tuple[int, ...] = (0, 1)
    #: shuffle control: all licks and ME onsets of a session shifted together, circularly within the session's
    #: span, by one uniform draw in ``shuffle_range_s``; draws from ``default_rng(seed)`` over the sorted sessions
    shuffle_seeds: Tuple[int, ...] = (100, 101, 102, 103, 104)
    shuffle_range_s: Tuple[float, float] = (60.0, 600.0)
    # ---- T2 go-cue traces by Q tercile ----
    psth_lags: Tuple[float, float, float] = (-3.0, 2.0, 0.05)
    psth_guard_s: float = 3.0                # samples before the previous outcome + guard are dropped
    n_q_bins: int = 3                        # within site x session, ranks (first) cut in equal counts
    min_bin_trials: int = 5
    # ---- T3 variance ----
    var_regions: Tuple[str, ...] = ("latNAcc", "PL", "ME")
    var_time_blocks: Tuple[int, ...] = (5, 10)   # held-out contiguous blocks within a session (check of I-2)
    # ---- T4 tail summary ----
    exp2_p0: Tuple[float, ...] = (0.8, 6.0, 0.1, 30.0)
    exp2_lower: Tuple[float, ...] = (0.0, 0.5, 0.0, 10.0)
    exp2_upper: Tuple[float, ...] = (10.0, 15.0, 2.0, 300.0)
    #: one exponential on the mouse-mean kernel: start (None = twice the kernel's first knot, 8 s), bounds
    exp1_p0: Optional[Tuple[float, float]] = None
    exp1_tau_p0: float = 8.0
    exp1_lower: Tuple[float, float] = (-20.0, 0.5)
    exp1_upper: Tuple[float, float] = (20.0, 1000.0)
    stack_iti_s: float = 7.75                # outcome spacing in the "rewards in a row" read-out
    stack_cue_to_outcome_s: float = 0.15
    stack_n_rewards: Tuple[int, ...] = (1, 3, 5)
    stack_trials: int = 14
    tail_pct: Tuple[float, ...] = (5, 25, 50, 75, 95)
    cue_peak_win: Tuple[float, float] = (0.0, 1.0)      # s after the go cue (mid-Q tercile, T2)
    reward_peak_win: Tuple[float, float] = (0.0, 2.0)   # s after the outcome (rewarded, T5)
    # ---- T5 post-outcome ----
    #: traces are computed to the long-ITI horizon and drawn to ``post_draw_s``; beyond 10 s only long
    #: inter-trial intervals remain (28 % of rewarded trials uncut at 10 s, 8.5 % at 15 s, 3.2 % at 20 s)
    post_lags: Tuple[float, float, float] = (-2.0, 15.0, 0.05)
    post_draw_s: float = 10.0                # main panels end here
    post_long_iti_s: float = 15.0            # the labelled long-ITI panel ends here (never 20 s)
    #: running mean of the lick rate, samples; 0 (default since 2026-12-17, I-9) = licks per 50 ms bin, not smoothed;
    #: ``LEGACY_LICK_SMOOTH``: 10 (0.5 s centred), which shows licks up to 0.25 s before the first one around an event
    lick_smooth_samples: int = 0
    #: paper panel 4b's view of T5 (was fig/paper_2026_12/panel_4b.py): lags and window means
    p4b_lags: Tuple[float, float, float] = (-2.0, 20.0, 0.05)
    p4b_windows: Tuple[Tuple[float, float], ...] = ((-2.0, 0.0), (0.0, 2.0), (2.0, 5.0), (5.0, 10.0), (10.0, 20.0))
    post_bins: Tuple[float, ...] = (0.0, 2.0, 5.0, 10.0, 15.0)
    post_cover_at: Tuple[float, ...] = (5.0, 10.0, 15.0, 20.0)   # coverage by trial and session mean
    #: survivor bias: the first windows after the outcome in trials whose next cue comes after
    #: ``survivor_long_gap_s`` against all trials with those windows uncut (gap > ``survivor_base_gap_s``)
    survivor_windows: Tuple[Tuple[float, float], ...] = ((0.0, 2.0), (2.0, 5.0))
    survivor_base_gap_s: float = 5.0
    survivor_long_gap_s: float = 15.0
    # ---- T6 example session ----
    example_min_trials: int = 250
    example_min_q_sd: float = 0.25
    example_quantile: float = 0.75
    example_span_s: float = 240.0
    howto_window: Tuple[float, float] = (1019.0, 1265.0)  # s in the example session (the trial picked)
    # ---- T7 the tail's gain in the post-outcome level (section 5 rows; stage 4's omission-floor model) ----
    gain_regions: Tuple[str, ...] = ("latNAcc", "PL", "ME")
    gain_expectation: str = "RPE_earned"
    gain_ks: Tuple[float, ...] = (0.0, 0.25, 0.5, 0.56, 0.79, 1.0)   # fixed gains of the subtracted start
    gain_min_fit_trials: int = 20            # rows per site x session x outcome for a fit
    gain_response: str = "full_0_2"          # post-outcome level (mean 0-2 s)
    #: split-half reliability of the held-out tail at the outcome + ``outcome_centre_s`` (DA): each fold's
    #: training sessions split at random into two halves ``reliability_splits`` times (``default_rng(seed)``)
    reliability_regions: Tuple[str, ...] = ("latNAcc",)
    reliability_splits: int = 3
    reliability_seed: int = 1
    outcome_centre_s: float = 1.0
    # ---- T8 switch against stay before the go cue (I-9; the pre-cue part of panel_switch.py) ----
    switch_regions: Tuple[str, ...] = ("latNAcc", "PL")
    switch_min_trials: int = 50              # rows of a site x session for its OLS
    switch_min: int = 5                      # switch trials of a site x session (stage 4's switch section's cells)
    switch_min_outcome: int = 2              # ... in each outcome
    # ---- T9 laterality (I-9; was panel_laterality.py) ----
    lat_regions: Tuple[str, ...] = ("latNAcc", "PL")
    lat_lags: Tuple[float, float, float] = (-2.0, 4.0, 0.05)
    lat_min_session_trials: int = 50         # trials of a site and session for a fit on all its trials
    lat_min_side_trials: int = 30            # trials of one choice side for a fit on that side
    lat_min_pair_trials: int = 30            # trials with both sides for a trial-by-trial correlation
    lat_min_cell: int = 10                   # trials of a choice side (and outcome) for a session mean
    # ---- T10 is the reward tail movement? (``tail_movement``, I-10, 2026-12-17). The tail: pre-cue level of trial t
    # after a rewarded minus after an unrewarded (responded) trial t-1, by the time from t-1's outcome to t's go cue;
    # stage 6's tail rows (included, previous trial responded), mouse means of trials (stage 6's fig1_raw) ----
    tm_regions: Tuple[str, ...] = ("latNAcc", "PL")
    tm_bins: Tuple[float, ...] = (5.0, 8.0, 13.0, 20.0, 60.0)
    tm_fine_bins: Tuple[float, ...] = (5.0, 6.0, 7.0, 8.0, 10.0, 13.0, 20.0, 60.0)   # stage 6's ``tail_bins``
    tm_overall: Tuple[float, float] = (5.0, 20.0)   # "overall": per mouse mean of the tm_bins inside this span
    tm_min_cell: int = 20                    # trials of a mouse x previous outcome x bin cell (stage 6's ``min_bin``)
    tm_post_s: float = 5.0                   # the previous trial's post-outcome window (lick count, ME), s
    tm_choice_guard_s: float = 0.02          # post-outcome licks: after the choice lick + this (choice lick not counted)
    tm_still_me_s: float = 3.0               # A: mean ME over this many s before the go cue ...
    tm_still_frac: float = 1 / 3             # ... in the lowest this fraction of the session's trials
    tm_still_me_alt_s: Tuple[float, ...] = (2.0, 5.0)   # A sensitivity: other ME windows
    tm_share_min_obs: float = 0.05           # a per-mouse share needs |denominator| >= this (z)
    tm_r1_lags: Tuple[float, float, float] = (-2.0, 12.0, 0.05)
    #: R1: unrewarded trials by licks in the post-outcome window (choice lick not counted), inclusive ranges
    tm_r1_lick_groups: Tuple[Tuple[int, int], ...] = ((0, 0), (1, 2), (3, 5), (6, 1000))
    tm_r1_windows: Tuple[Tuple[float, float], ...] = ((0.0, 2.0), (2.0, 5.0), (5.0, 10.0))
    tm_dose_n: int = 3                       # B: dose bins within session (equal counts)
    #: C: lag bins of the movement design, s before the go cue (bin [a, b) covers [cue - b, cue - a); 0-1 s is
    #: stage 6's pre-cue window itself)
    tm_lag_edges: Tuple[float, ...] = (0.0, 1.0, 2.0, 3.0, 5.0, 8.0, 13.0, 20.0, 30.0)
    tm_free_after_reward_s: float = 15.0     # C1: movement less than this after a reward is left out of the fit
    tm_c2_no_reward_s: Tuple[float, ...] = (30.0, 20.0)   # C2: fit only on cues with no reward this far back
    tm_c2_min_rows: int = 100                # C2: a mouse needs this many fit rows
    tm_shift_seeds: Tuple[int, ...] = tuple(range(200, 210))
    tm_shift_range_s: Tuple[float, float] = (60.0, 600.0)
    # ---- T10 fix round (after the check, docs/dane_reorg/check_tail_movement.md); new tables / rows only ----
    #: A matched: after-no-reward rows weighted to the after-reward distribution of pre-cue ME in this many quantile
    #: bins (of the after-reward rows) within mouse x time bin; the cells need tm_min_cell unique trials
    tm_match_bins: int = 5
    tm_match_me_s: Tuple[float, ...] = (3.0, 5.0)
    #: R1 adjusted: DA mean over this window after the outcome (cut at the next go cue, >= tm_r1_adj_min_s of it),
    #: per mouse OLS on the lick groups within site x session with covariates; the reward-tail load at outcome +
    #: tm_r1_probe_s from the held-out reward-only kernel of C; lick rate and ME compared over tm_r1_match_window
    tm_r1_adj_window: Tuple[float, float] = (5.0, 10.0)
    tm_r1_adj_min_s: float = 1.0
    tm_r1_probe_s: float = 7.5
    tm_r1_match_window: Tuple[float, float] = (2.0, 10.0)

    def lags(self, name: str) -> np.ndarray:
        a, b, step = getattr(self, name)
        return np.round(np.arange(a, b + 1e-9, step), 3)


#: the WIP scripts' choices: the default except the reward tail of the comparison and T5 drawn to 20 s
LEGACY_WIP = Settings(reward_tail="stored", post_lags=(-2.0, 20.0, 0.05), post_bins=(0.0, 2.0, 5.0, 10.0, 15.0, 20.0),
                      post_draw_s=20.0, post_long_iti_s=20.0, lick_smooth_samples=10)
#: the lick rate before 2026-12-17 (I-9): 0.5 s centred running mean in T5 and panel 4b's view
LEGACY_LICK_SMOOTH = Settings(lick_smooth_samples=10)


def _counts_row(rows, section, step, df, trial_cols=("session", "trial")):
    rows.append(dict(section=section, step=step, rows=len(df),
                     trials=df[list(trial_cols)].drop_duplicates().shape[0] if len(df) else 0,
                     sessions=df["session"].nunique() if len(df) else 0,
                     sites=df["site"].nunique() if "site" in df and len(df) else np.nan,
                     mice=df["subject"].nunique() if len(df) else 0))


def _wilc(v):
    v = np.asarray(v, float)
    v = v[np.isfinite(v)]
    return stats.wilcoxon(v).pvalue if len(v) > 5 and np.any(v != 0) else np.nan


def load_stage_tables(stage_dir: str) -> dict:
    """Stage 6 tables the tail sections read."""
    T = dict(s5_rows=pd.read_parquet(os.path.join(stage_dir, "s5_rows.parquet")),
             impulse_preds=pd.read_parquet(os.path.join(stage_dir, "impulse_preds.parquet"),
                                           columns=["subject", "session", "site", "trial", "region", "obs",
                                                    "pred_fir"]),
             site_trials=pd.read_parquet(os.path.join(stage_dir, "site_trials.parquet"),
                                         columns=["subject", "session", "trial", "region", "site", "pre"]))
    for name in ("impulse_kernels", "impulse_taus", "ev_kernels_per_mouse"):
        T[name] = pd.read_csv(os.path.join(stage_dir, f"{name}.csv"))
    T["s5_rows"]["subject"] = T["s5_rows"]["subject"].astype(str)
    for k in ("impulse_preds", "site_trials", "impulse_kernels", "impulse_taus", "ev_kernels_per_mouse"):
        T[k]["subject"] = T[k]["subject"].astype(str)
    return T


def load_record_cache(path: str = RECORDS_PATH) -> Dict[str, dict]:
    """{session: record} from M-9's record cache (z, ME, licks, ME onsets, trial table per session), after the
    cache key check (review F-3)."""
    from shared.stage4_trials import read_m9_records
    return {r["ses_idx"]: r for r in read_m9_records(path)}


# --------------------------------------------------------------------------------------
# T1 events and the impulse tails
# --------------------------------------------------------------------------------------
def outcome_events(raw: pd.DataFrame, rule: str = "reward_time"):
    """Stage 6's outcome events of one session (``precue_state.session_inputs``): 0 = earned or extra
    reward, 1 = responded unrewarded (both at the outcome time), 2 = no response (at the go cue, or at the
    reward time when rewarded and ``rule == "reward_time"``). Returns ``(trial, go_cue, ev_t, ev_c)``."""
    raw = raw.sort_values("trial").reset_index(drop=True)
    t = s4.trial_flags(raw)
    cue = t.go_cue.to_numpy(float)
    resp = (raw.animal_response < 2).to_numpy()
    rew = bh.reward_delivered(raw)            # water delivered (review H-1)
    out_t = raw.reward_outcome_time_in_session.to_numpy(float)
    if rule == "reward_time":
        rt = raw.reward_time_in_session.to_numpy(float) if "reward_time_in_session" in raw else np.full(len(raw), np.nan)
        ev_t = np.where(resp, out_t, np.where(rew & np.isfinite(rt), rt, cue))
    elif rule == "go_cue":
        ev_t = np.where(resp, out_t, cue)
    else:
        raise ValueError(f"event_rule {rule!r}")
    return t.trial.to_numpy(), cue, ev_t, np.where(rew, 0, np.where(resp, 1, 2))


def movement_events(rec: dict, s: Settings):
    """Licks (type 0; S-4 v2: ``lick_refractory_s`` refractory, each trial's choice lick kept) and ME onsets
    (type 1; z > 2.5 on the 100 Hz z-scored bottom-camera ME, >= 30 ms, 0.5 s refractory). Returns
    ``(ev_t, ev_c, n_licks_kept, n_onsets)``."""
    lk = s4.kept_licks(rec["licks"], rec["trials"], s.lick_refractory_s)   # the one lick rule (review L-1)
    on = np.sort(np.asarray(rec["me_onsets"] if rec.get("me_onsets") is not None else [], float))
    return np.r_[lk, on], np.r_[np.zeros(len(lk), int), np.ones(len(on), int)], len(lk), len(on)


#: T1 movement-tail variants: design key -> label (``Settings.move_variants`` picks; random and shuffled
#: controls are added per seed)
VARIANT_LABEL = {"bouts": "lick-bout onsets + ME onsets", "me": "ME onsets only", "licks": "licks only",
                 "after_no_reward": "licks + ME onsets after an unrewarded / no-response outcome",
                 "far_from_reward": "licks + ME onsets more than {far:g} s after the last reward"}


def variant_events(kind: str, mt, mc, ev_t, ev_c, s: Settings, seed: Optional[int] = None,
                   shift: Optional[float] = None, span: Optional[Tuple[float, float]] = None):
    """Events of one movement-tail variant from a session's licks (``mc == 0``) and ME onsets (``mc == 1``)
    and its outcome events (``ev_c == 0`` reward). Returns ``(t, c, n_types)``.

    bouts: first lick after a gap > ``bout_gap_s`` (type 0) + ME onsets (type 1); me / licks: one kind
    alone; after_no_reward: licks + ME onsets whose most recent outcome event is not a reward (events
    before the first outcome dropped); far_from_reward: no reward event in the ``far_from_reward_s``
    before; random: each event kept with probability ``random_frac`` (``default_rng(seed)``); shuffled: all
    events moved by ``shift`` s, wrapped circularly within ``span = (start, length)``."""
    lk, on = mt[mc == 0], mt[mc == 1]
    if kind == "bouts":
        lk = np.sort(lk)
        b = lk[np.r_[True, np.diff(lk) > s.bout_gap_s]] if len(lk) else lk
        return np.r_[b, on], np.r_[np.zeros(len(b), int), np.ones(len(on), int)], 2
    if kind == "me":
        return on, np.zeros(len(on), int), 1
    if kind == "licks":
        return lk, np.zeros(len(lk), int), 1
    if kind in ("after_no_reward", "far_from_reward"):
        o = np.argsort(ev_t, kind="stable")
        ot, oc = ev_t[o], ev_c[o]
        if kind == "after_no_reward":
            j = np.searchsorted(ot, mt, "right") - 1
            keep = (j >= 0) & (oc[np.clip(j, 0, None)] != 0)
        else:
            rt = np.sort(ot[oc == 0])
            j = np.searchsorted(rt, mt, "right") - 1
            last = np.where(j >= 0, rt[np.clip(j, 0, None)], -np.inf)
            keep = (mt - last) > s.far_from_reward_s
        return mt[keep], mc[keep], 2
    if kind == "random":
        keep = np.random.default_rng(seed).random(len(mt)) < s.random_frac
        return mt[keep], mc[keep], 2
    if kind == "shuffled":
        t0, length = span
        return t0 + np.mod(mt - t0 + shift, length), mc, 2
    raise ValueError(f"movement-tail variant {kind!r}")


def _design_job(args):
    ses, raw_path, rec, s, shifts = args
    raw = pd.read_parquet(raw_path)
    trial, cue, ev_t, ev_c = outcome_events(raw, s.event_rule)
    ref, cut = cue - s.ref_before_cue_s, cue - s.cutoff_before_cue_s
    out = dict(session=ses, trial=trial, go_cue=cue,
               R=ib.event_tent_sums(ref, cut, ev_t, ev_c, s.knots, s.lmax, 3),
               R_late=ib.event_tent_sums(ref, cut, ev_t, ev_c, s.knots, s.lmax, 3, min_lag=s.late_lag_s))
    if rec is not None and rec.get("me_status") == "ok" and rec.get("me_onsets") is not None:
        mt, mc, nl, no = movement_events(rec, s)
        out.update(M=ib.event_tent_sums(ref, cut, mt, mc, s.knots, s.lmax, 2),
                   M_late=ib.event_tent_sums(ref, cut, mt, mc, s.knots, s.lmax, 2, min_lag=s.late_lag_s),
                   n_licks=nl, n_onsets=no, n_events={"M": len(mt)})
        allt = np.r_[mt, cue]
        span = (float(np.nanmin(allt)), float(np.nanmax(allt) - np.nanmin(allt) + 1.0))
        jobs = [(f"V:{k}", k, None, None) for k in s.move_variants]
        jobs += [(f"V:random{sd}", "random", [sd, zlib.crc32(ses.encode())], None) for sd in s.random_seeds]
        jobs += [(f"V:shuffled{sd}", "shuffled", None, shifts.get(sd)) for sd in s.shuffle_seeds]
        for key, kind, seed, shift in jobs:
            t, c, nt = variant_events(kind, mt, mc, ev_t, ev_c, s, seed, shift, span)
            out[key] = ib.event_tent_sums(ref, cut, t, c, s.knots, s.lmax, nt)
            out["n_events"][key] = len(t)
    return out


def session_designs(sessions, records: Dict[str, dict], data_dir: str, s: Settings, n_jobs: int = 4,
                    shuffle_sessions=None):
    """Per session: tent sums of past outcomes (``R``, 3 types x knots) and, where the session has ME
    onsets in the record cache, of past licks and ME onsets (``M``, 2 types x knots); ``*_late``: events
    more than ``late_lag_s`` back only; ``V:<variant>``: the movement-tail variants (:func:`variant_events`),
    ``n_events``: events per block."""
    jobs = []
    # shuffle shifts: one uniform draw per session (sorted ``shuffle_sessions``, default the ones given) and seed
    order = sorted(shuffle_sessions if shuffle_sessions is not None else sessions)
    shifts = {sd: dict(zip(order, np.random.default_rng(sd).uniform(*s.shuffle_range_s, len(order))))
              for sd in s.shuffle_seeds}
    for ses in sorted(sessions):
        rec = records.get(ses)
        slim = None if rec is None else {k: rec.get(k) for k in ("licks", "trials", "me_onsets", "me_status")}
        jobs.append((ses, os.path.join(data_dir, ses.split("_")[0], ses, "df_trials.parquet"), slim, s,
                     {sd: shifts[sd].get(ses) for sd in s.shuffle_seeds}))
    if n_jobs > 1:
        from concurrent.futures import ProcessPoolExecutor
        with ProcessPoolExecutor(n_jobs) as ex:
            res = list(ex.map(_design_job, jobs, chunksize=4))
    else:
        res = [_design_job(j) for j in jobs]
    return {r["session"]: r for r in res}


def _block(designs, sessions, trials, key):
    """Rows of ``designs[session][key]`` for the given (session, trial) pairs; NaN where missing."""
    first = next(v[key] for v in designs.values() if key in v)
    out = np.full((len(sessions), first.shape[1]), np.nan)
    df = pd.DataFrame(dict(session=sessions, trial=trials))
    for ses, ix in df.groupby("session", sort=False).indices.items():
        v = designs.get(ses)
        if v is None or key not in v:
            continue
        pos = pd.Series(np.arange(len(v["trial"])), index=v["trial"]).reindex(df.trial.to_numpy()[ix]).to_numpy()
        ok = np.isfinite(pos)
        out[ix[ok]] = v[key][pos[ok].astype(int)]
    return out


def _fold_map(impulse_preds: pd.DataFrame, nfold: int) -> Dict[tuple, dict]:
    """Stage 6's folds: per region x mouse, sessions of its impulse rows sorted, ``default_rng(0)``
    permutation mod ``nfold`` (``precue_state.impulse_mouse``)."""
    out = {}
    for (reg, subj), g in impulse_preds.groupby(["region", "subject"]):
        ses = np.sort(g["session"].unique())
        out[(reg, subj)] = dict(zip(ses, np.random.default_rng(0).permutation(len(ses)) % nfold))
    return out


TAIL_MODELS = {"trend only": (), "reward tail": ("R",), "movement tail": ("M",), "both tails": ("R", "M")}


def tail_fits(rows: pd.DataFrame, designs: dict, fold_map: dict, s: Settings, models=TAIL_MODELS,
              label: str = "") -> dict:
    """Per region x mouse, the impulse model of the pre-cue level (stage 6's: demeaned within site x session,
    demeaned trial as a trend, ridge-stabilised least squares) with the blocks of each model; held-out R2
    over 5 folds by session (stage 6's fold of every session) and the fold kernels (without the trend).
    ``rows``: ``region, subject, session, site, trial, pre``."""
    cv, ker = [], {}
    for (reg, subj), d in rows.groupby(["region", "subject"]):
        d = d.sort_values(["session", "site", "trial"]).reset_index(drop=True)
        fold_of = fold_map[(reg, subj)]
        fold = d.session.map(fold_of).to_numpy()
        codes, uniq = pd.factorize(d.site + "|" + d.session)
        ng = len(uniq)
        y = ib.demean(d.pre.to_numpy(float), codes, ng)[:, 0]
        trend = ib.demean(d.trial.to_numpy(float), codes, ng)[:, 0]
        B = {k: ib.demean(_block(designs, d.session.to_numpy(), d.trial.to_numpy(), k), codes, ng)
             for k in {b for m in models.values() for b in m}}
        ss = (y ** 2).sum()
        for m, blocks in models.items():
            A = np.column_stack([B[b] for b in blocks] + [trend])
            p = np.full(len(y), np.nan)
            fk = {}
            for f in range(s.nfold):
                tr, te = fold != f, fold == f
                if te.sum() == 0:
                    continue
                b = ib.lsq(A[tr], y[tr])
                p[te] = A[te] @ b
                fk[f] = b[:-1]
            cv.append(dict(fit=label, region=reg, subject=subj, model=m, cv_r2=1 - ((y - p) ** 2).sum() / ss,
                           rows=len(y), sessions=d.session.nunique(), site_sessions=ng))
            ker[(m, reg, subj)] = dict(fold_ker=fk, fold_of=fold_of, blocks=blocks, pred=p, y=y,
                                       keys=d[["session", "site", "trial"]])
    return dict(cv=pd.DataFrame(cv), kernels=ker)


def heldout_tail(d: pd.DataFrame, designs: dict, fits: dict, model: str, blocks=None, s: Settings = None,
                 part: Optional[slice] = None) -> np.ndarray:
    """Held-out tail of each row of ``d`` (``region, subject, session, trial``): the raw blocks (not
    demeaned) times the kernel fitted without that row's session (``precue_state.fold_tails``).
    ``blocks`` replaces the model's blocks (e.g. the ``*_late`` versions, same kernel); ``part`` takes that
    slice of the kernel (one block of a joint fit, used alone)."""
    out = np.full(len(d), np.nan)
    for (reg, subj), ix in d.groupby(["region", "subject"]).indices.items():
        f = fits["kernels"].get((model, reg, subj))
        if f is None:
            continue
        bl = blocks or f["blocks"]
        X = np.column_stack([_block(designs, d.session.to_numpy()[ix], d.trial.to_numpy()[ix], b) for b in bl])
        fo = d.session.iloc[ix].map(f["fold_of"]).to_numpy()
        v = np.full(len(ix), np.nan)
        for k, ker in f["fold_ker"].items():
            m = fo == k
            v[m] = X[m] @ (ker if part is None else ker[part])
        out[ix] = v
    return out


# --------------------------------------------------------------------------------------
# T1 value slope
# --------------------------------------------------------------------------------------
def value_rows(s5: pd.DataFrame, s: Settings, counts: list) -> pd.DataFrame:
    """Stage 6 section 5's rows (``s5_ok``) with the previous trial's lick history: log s from its last lick
    to this go cue (``log_since_lick``), its licks from the choice to this go cue (``prev_licks``)."""
    d = s5.sort_values(["site", "session", "trial"]).copy()
    _counts_row(counts, "T1", "stage 6 section 5 rows (stage 4's trial set, every signal)", d)
    g = d.groupby(["site", "session"])
    for c in ("time_to_next_cue", "last_lick_after_choice", "licks_to_next_cue", "trial"):
        d["prev_" + c] = g[c].shift(1)
    # previous trial's choice -> this go cue, minus its choice -> its last lick before this cue
    d["log_since_lick"] = np.log(np.maximum(d["prev_time_to_next_cue"] - d["prev_last_lick_after_choice"],
                                            s.since_lick_floor_s))
    d["prev_licks"] = d["prev_licks_to_next_cue"]
    d = d[d["s5_ok"]]
    _counts_row(counts, "T1", "  with every section 5 covariate (s5_ok)", d)
    if s.need_prev_trial:
        d = d[d["prev_trial"] == d["trial"] - 1]
        _counts_row(counts, "T1", "  previous trial in the table", d)
    d = d.dropna(subset=list(s.move_covs) + ["pre", "Q_chosen", "tail_cue"])
    _counts_row(counts, "T1", "  movement covariates, pre, Q_chosen, tail finite (= the WIP rows)", d)
    return d.reset_index(drop=True)


def slope_fits(d: pd.DataFrame, sets: Dict[str, Sequence[str]], s: Settings, x: str = "Q_chosen") -> pd.DataFrame:
    """Per region x site x session (>= ``min_rows``), OLS of ``pre`` on 1 + ``x`` + nuisance + each covariate
    set; the ``x`` coefficient, every covariate's coefficient and R2 (in sample)."""
    rows = []
    for (reg, site, ses, subj), g in d[d["region"].isin(s.slope_regions)].groupby(
            ["region", "site", "session", "subject"]):
        if len(g) < s.min_rows:
            continue
        y = g["pre"].to_numpy(float)
        for name, cov in sets.items():
            X = np.column_stack([np.ones(len(g)), g[x]] + [g[c] for c in s.nuisance] + [g[c] for c in cov])
            b, *_ = np.linalg.lstsq(X, y, rcond=None)
            e = y - X @ b
            r = dict(region=reg, site=site, session=ses, subject=subj, set=name, q=b[1], r2=1 - e.var() / y.var(),
                     n=len(g))
            for j, c in enumerate(cov):
                r["b_" + c] = b[2 + len(s.nuisance) + j]
            rows.append(r)
    return pd.DataFrame(rows)


def slope_mouse(f: pd.DataFrame) -> pd.DataFrame:
    """Session -> site -> mouse means of every numeric column."""
    cols = [c for c in f.columns if c == "q" or c == "r2" or c.startswith("b_")]
    return (f.groupby(["region", "subject", "site", "set"])[cols].mean()
            .groupby(["region", "subject", "set"]).mean().reset_index())


def slope_summary(m: pd.DataFrame, ref: str = "none") -> pd.DataFrame:
    """Mean, SEM, mice positive, Wilcoxon over mice of each mouse column; for ``q`` also the change from
    the ``ref`` set (mice lower, Wilcoxon) and the fraction of the ``ref`` slope removed."""
    out = []
    for (reg, name), g in m.groupby(["region", "set"], sort=False):
        base = m[(m.region == reg) & (m.set == ref)].set_index("subject")["q"]
        for col in [c for c in g.columns if c not in ("region", "subject", "set")]:
            v = g[col].dropna().to_numpy(float)
            if not len(v):
                continue
            r = dict(region=reg, set=name, what=col, mean=v.mean(),
                     sem=v.std(ddof=1) / np.sqrt(len(v)) if len(v) > 1 else np.nan,
                     mice=len(v), mice_pos=int((v > 0).sum()), p=_wilc(v) if col != "r2" else np.nan)
            if col == "q" and name != ref:
                dq = (g.set_index("subject")["q"] - base).dropna()
                r.update(change=dq.mean(), mice_lower=int((dq < 0).sum()), p_change=_wilc(dq),
                         frac_removed=-dq.mean() / base.mean())
            out.append(r)
    return pd.DataFrame(out)


#: covariate sets of T1 (the first four are the WIP's; then the comparison of equal flexibility)
def slope_sets(s: Settings) -> Dict[str, list]:
    mv = list(s.move_covs)
    return {"none": [], "movement": mv, "tail": ["tail_cue"], "tail + movement": ["tail_cue"] + mv,
            "reward tail": ["rtail"], "movement tail": ["mtail"], "both tails": ["rtail", "mtail"],
            "movement tail + movement": ["mtail"] + mv, "both tails + movement": ["rtail", "mtail"] + mv,
            f"reward tail > {s.late_lag_s:g} s": ["rtail_late"], f"movement tail > {s.late_lag_s:g} s": ["mtail_late"]}


def _within_r(d, a, b, keys=("region", "subject", "site", "session"), min_rows=50):
    """Pearson r of columns ``a`` and ``b`` within each site x session, then site -> mouse means."""
    rows = []
    for k, g in d.groupby(list(keys)):
        g = g[[a, b]].dropna()
        if len(g) >= min_rows and g[a].std() > 0 and g[b].std() > 0:
            rows.append(dict(zip(keys, k), r=np.corrcoef(g[a], g[b])[0, 1]))
    r = pd.DataFrame(rows)
    return r.groupby(["region", "subject", "site"]).r.mean().groupby(["region", "subject"]).mean().reset_index()


def movement_control(T: dict, records: dict, data_dir: str, s: Settings, n_jobs: int = 4) -> dict:
    """T1. Value slope with movement covariates (the WIP's four sets) and with held-out impulse tails of
    equal flexibility from outcomes (reward tail) and from licks + ME onsets (movement tail)."""
    counts = []
    d = value_rows(T["s5_rows"], s, counts)
    # impulse rows (stage 6's: every site-trial with a pre-cue level) of the tail regions
    ip = T["impulse_preds"]
    ip = ip[ip.region.isin(s.tail_regions)]
    rows = ip[["subject", "session", "site", "trial", "region"]].merge(
        T["site_trials"][["session", "site", "trial", "pre"]], on=["session", "site", "trial"], how="left")
    _counts_row(counts, "T1 tails", "impulse rows of the tail regions (stage 6, all sessions)", rows)
    fold_map = _fold_map(T["impulse_preds"], s.nfold)
    designs = session_designs(rows.session.unique(), records, data_dir, s, n_jobs,
                              shuffle_sessions=T["impulse_preds"].session.unique())
    me_ses = {k for k, v in designs.items() if "M" in v}
    rows_me = rows[rows.session.isin(me_ses)]
    _counts_row(counts, "T1 tails", "  sessions with ME onsets in the record cache (fit rows of every tail)", rows_me)
    for reg in s.tail_regions:
        _counts_row(counts, "T1 tails", f"    {SIGNAME[reg]}", rows_me[rows_me.region == reg])
    # stage 6's reward tail rebuilt on all sessions (equivalence with the stored tail_cue / pred_fir)
    fit_all = tail_fits(rows, designs, fold_map, s, {"reward tail": ("R",)}, label="all sessions")
    vkeys = [k for k in next(v for v in designs.values() if "M" in v) if k.startswith("V:")]
    fit_me = tail_fits(rows_me, designs, fold_map, s, {**TAIL_MODELS, **{k: (k,) for k in vkeys}},
                       label="ME sessions")
    d["tail_cue_rebuilt"] = heldout_tail(d, designs, fit_all, "reward tail")
    d["rtail"] = heldout_tail(d, designs, fit_me, "reward tail")
    d["mtail"] = heldout_tail(d, designs, fit_me, "movement tail")
    d["rtail_late"] = heldout_tail(d, designs, fit_me, "reward tail", blocks=("R_late",))
    d["mtail_late"] = heldout_tail(d, designs, fit_me, "movement tail", blocks=("M_late",))
    nR = 3 * len(s.knots)
    d["mtail_joint"] = heldout_tail(d, designs, fit_me, "both tails", blocks=("M",), part=slice(nR, None))
    d["rtail_joint"] = heldout_tail(d, designs, fit_me, "both tails", blocks=("R",), part=slice(0, nR))
    for k in vkeys:
        d[k] = heldout_tail(d, designs, fit_me, k)
    if s.reward_tail == "stored":
        d["rtail"] = d["tail_cue"]
    need = ["rtail", "mtail", "rtail_late", "mtail_late"]
    sub = d[d.region.isin(s.slope_regions)]
    _counts_row(counts, "T1", f"  {'/'.join(SIGNAME[r] for r in s.slope_regions)} rows", sub)
    d2 = d.dropna(subset=need)
    _counts_row(counts, "T1", "  ... with both held-out tails (comparison rows)", d2[d2.region.isin(s.slope_regions)])
    for reg in s.slope_regions:
        _counts_row(counts, "T1", f"    {SIGNAME[reg]}", d2[d2.region == reg])
    fits = slope_fits(d2, slope_sets(s), s)
    _counts_row(counts, "T1", f"  site x sessions with >= {s.min_rows} rows (fitted)",
                d2[d2.set_index(["site", "session"]).index.isin(fits.set_index(["site", "session"]).index.unique())
                   & d2.region.isin(s.slope_regions)])
    m = slope_mouse(fits)
    # held-out R2 of each tail (same rows and folds), per mouse
    cvw = fit_me["cv"].pivot_table(index=["region", "subject"], columns="model", values="cv_r2").reset_index()
    r2rows = []
    for reg, g in cvw.groupby("region"):
        for mod in TAIL_MODELS:
            r = dict(region=reg, model=mod, cv_r2_mean=g[mod].mean(), cv_r2_median=g[mod].median(), mice=len(g))
            if mod != "trend only":
                inc = g[mod] - g["trend only"]
                r.update(gain_over_trend=inc.mean(), gain_mice_pos=int((inc > 0).sum()), p_gain=_wilc(inc))
            r2rows.append(r)
        dd = g["reward tail"] - g["movement tail"]
        r2rows.append(dict(region=reg, model="reward - movement tail", cv_r2_mean=dd.mean(),
                           cv_r2_median=dd.median(), mice=len(g), gain_mice_pos=int((dd > 0).sum()), p_gain=_wilc(dd)))
        for one in ("reward tail", "movement tail"):
            other = "movement tail" if one == "reward tail" else "reward tail"
            dd = g["both tails"] - g[one]
            r2rows.append(dict(region=reg, model=f"{other} added to {one}", cv_r2_mean=dd.mean(),
                               cv_r2_median=dd.median(), mice=len(g), gain_mice_pos=int((dd > 0).sum()),
                               p_gain=_wilc(dd)))
    # overlap of the two tails (within site x session r on the comparison rows, mouse means)
    ov = []
    for a, b, what in (("rtail", "mtail", "full tails"), ("rtail_late", "mtail_late", f"events > {s.late_lag_s:g} s back"),
                       ("rtail", "Q_chosen", "reward tail vs Q_chosen"), ("mtail", "Q_chosen", "movement tail vs Q_chosen")):
        r = _within_r(d2[d2.region.isin(s.slope_regions)], a, b, min_rows=s.min_rows)
        r["what"] = what
        ov.append(r)
    ov = pd.concat(ov, ignore_index=True)
    ovs = ov.groupby(["region", "what"]).r.agg(mean="mean", median="median", mice="size").reset_index()
    # share of each tail's within-session variance from events > late_lag_s back
    sh = []
    for col in ("rtail", "mtail"):
        x = d2[d2.region.isin(s.slope_regions)].copy()
        for c in (col, col + "_late"):
            x[c + "_dm"] = x[c] - x.groupby(["site", "session"])[c].transform("mean")
        v = x.groupby(["region", "subject"]).apply(
            lambda g: (g[col + "_late_dm"] ** 2).sum() / (g[col + "_dm"] ** 2).sum(), include_groups=False)
        sh.append(v.rename("late_ss_share").reset_index().assign(tail=col))
    sh = pd.concat(sh, ignore_index=True)
    # equivalence of the rebuilt reward tail with stage 6's stored one
    eq = pd.DataFrame([dict(what="tail_cue rebuilt vs stored (T1 rows)",
                            max_abs_diff=float(np.nanmax(np.abs(d["tail_cue_rebuilt"] - d["tail_cue"]))),
                            rows=int(np.isfinite(d["tail_cue_rebuilt"]).sum()))])
    k = fit_all["kernels"]
    pr = []
    for (mod, reg, subj), f in k.items():
        kk = f["keys"].assign(region=reg, subject=subj, pred_rebuilt=f["pred"])
        pr.append(kk)
    pr = pd.concat(pr).merge(T["impulse_preds"], on=["region", "subject", "session", "site", "trial"])
    eq.loc[1] = dict(what="pred_fir rebuilt vs stored (impulse rows, DA and NE)",
                     max_abs_diff=float(np.nanmax(np.abs(pr["pred_rebuilt"] - pr["pred_fir"]))), rows=len(pr))
    ev = pd.DataFrame([dict(session=k_, licks=v["n_licks"], me_onsets=v["n_onsets"]) for k_, v in designs.items()
                       if "M" in v])
    counts.append(dict(section="T1 tails", step="licks (S-4 v2) in the fit sessions (events, in rows)",
                       rows=int(ev.licks.sum()), sessions=len(ev)))
    counts.append(dict(section="T1 tails", step="ME onsets in the fit sessions (events, in rows)",
                       rows=int(ev.me_onsets.sum()), sessions=len(ev)))
    # paired: Q slope with one covariate set minus another, per mouse
    pw = m.pivot_table(index=["region", "subject"], columns="set", values="q")
    cmp_ = []
    for a, b in (("movement tail", "reward tail"), ("both tails", "reward tail"), ("both tails", "movement tail"),
                 ("movement tail", "movement"), ("tail", "reward tail")):
        for reg, g in pw.groupby(level="region"):
            v = (g[a] - g[b]).dropna()
            cmp_.append(dict(region=reg, a=a, b=b, a_minus_b=v.mean(), mice=len(v), mice_pos=int((v > 0).sum()),
                             p=_wilc(v), max_abs=float(v.abs().max())))
    var = movement_variants(d2, designs, fit_me, vkeys, s)
    return dict(**var, t1_counts=pd.DataFrame(counts), t1_rows=d2, t1_fits=fits, t1_mouse=m,
                t1_summary=slope_summary(m),
                t1_compare=pd.DataFrame(cmp_),
                t1_tail_cv_per_mouse=fit_me["cv"], t1_tail_cv_summary=pd.DataFrame(r2rows),
                t1_overlap_per_mouse=ov, t1_overlap_summary=ovs, t1_late_share=sh, t1_equivalence=eq,
                t1_kernels=_kernel_table(fit_me, s), t1_event_counts=ev)


def _variant_label(key: str, s: Settings) -> str:
    k = key[2:] if key.startswith("V:") else key
    if k.startswith("random"):
        return f"control: random {s.random_frac:.0%} of licks + ME onsets (seed {k[6:]})"
    if k.startswith("shuffled"):
        return (f"control: licks + ME onsets shifted together by {s.shuffle_range_s[0]:g}-{s.shuffle_range_s[1]:g} s "
                f"(seed {k[8:]})")
    return VARIANT_LABEL[k].format(far=s.far_from_reward_s)


def movement_variants(d2: pd.DataFrame, designs: dict, fit_me: dict, vkeys: Sequence[str], s: Settings) -> dict:
    """T1 variants of the movement tail: which events carry its removal of the value slope. Each variant's
    held-out tail (same rows, folds and guard as the reward tail) as the covariate of the value slope, alone
    and next to the reward tail; the parts of the joint (reward + movement) fit used alone; held-out R2
    of the pre-cue level; within-session r with the reward tail; events. One row per region x variant."""
    tails = {"reward tail (refit on these rows)": "rtail", "every lick + ME onset (the movement tail)": "mtail",
             "movement part of the joint fit with the reward tail, used alone": "mtail_joint",
             "reward part of the joint fit, used alone": "rtail_joint"}
    tails.update({_variant_label(k, s): k for k in vkeys})
    sets = {"none": []}
    for lab, col in tails.items():
        sets[lab] = [col]
        if col != "rtail":
            sets["reward tail + " + lab] = ["rtail", col]
    f = slope_fits(d2, sets, s)
    m = slope_mouse(f)
    sm = slope_summary(m)
    sm = sm[sm.what == "q"].set_index(["region", "set"])
    pw = m.pivot_table(index=["region", "subject"], columns="set", values="q")
    cv = fit_me["cv"].pivot_table(index=["region", "subject"], columns="model", values="cv_r2")
    model_of = {"rtail": "reward tail", "mtail": "movement tail", "mtail_joint": "both tails"}
    ev = {}
    for v in designs.values():
        for k, n in v.get("n_events", {}).items():
            ev[k] = ev.get(k, 0) + n
    rows = []
    for reg in s.slope_regions:
        sub = d2[d2.region == reg]
        for lab, col in tails.items():
            r = dict(region=reg, variant=lab, column=col, events=ev.get(col if col.startswith("V:") else
                                                                         ("M" if col in ("mtail", "mtail_joint") else ""), np.nan))
            r["events_share"] = r["events"] / ev["M"] if np.isfinite(r["events"]) else np.nan
            a = sm.loc[(reg, lab)]
            r.update(slope=a["mean"], removed=a["frac_removed"], mice=int(a["mice"]), mice_lower=int(a["mice_lower"]),
                     p_change=a["p_change"])
            if col != "rtail":
                dd = (pw.loc[reg, lab] - pw.loc[reg, "reward tail (refit on these rows)"]).dropna()
                r.update(minus_reward_tail=dd.mean(), mice_above_reward_tail=int((dd > 0).sum()),
                         p_vs_reward_tail=_wilc(dd))
                b = sm.loc[(reg, "reward tail + " + lab)]
                r.update(slope_with_reward_tail=b["mean"], removed_with_reward_tail=b["frac_removed"])
            mod = model_of.get(col, col)
            if mod in cv.columns and col != "rtail_joint":
                g = cv.loc[reg]
                inc = (g[mod] - g["trend only"]).dropna()
                r.update(cv_r2=g[mod].mean(), cv_r2_trend=g["trend only"].mean(), cv_r2_gain=inc.mean(),
                         cv_r2_gain_mice_pos=int((inc > 0).sum()), p_cv_r2_gain=_wilc(inc),
                         cv_r2_is_joint=col == "mtail_joint")
            if col != "rtail":
                w = _within_r(sub, "rtail", col, min_rows=s.min_rows)
                r["r_with_reward_tail"] = w.r.mean()
            rows.append(r)
    return dict(t1_variants=pd.DataFrame(rows), t1_variant_mouse=m)


def _kernel_table(fit: dict, s: Settings) -> pd.DataFrame:
    """Mean over folds of each fold kernel, per model x region x mouse x type x knot."""
    names = {"R": ["reward", "no reward", "no response"], "M": ["lick", "ME onset"]}
    rows = []
    nk = len(s.knots)
    for (mod, reg, subj), f in fit["kernels"].items():
        if not f["blocks"] or any(b not in names for b in f["blocks"]):   # variants: no kernel table
            continue
        kern = np.mean(np.vstack(list(f["fold_ker"].values())), 0)
        types = [t for b in f["blocks"] for t in names[b]]
        for j, ty in enumerate(types):
            for k in range(nk):
                rows.append(dict(model=mod, region=reg, subject=subj, type=ty, lag=s.knots[k], h=kern[j * nk + k]))
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------------------
# T2 go-cue traces by Q tercile
# --------------------------------------------------------------------------------------
def q_rows(s5: pd.DataFrame, s: Settings) -> pd.DataFrame:
    """``s5_ok`` rows with session-demeaned pre, tail and Q, the within-site x session Q bin (``q3``), and
    the previous trial's outcome time (from every section 5 row)."""
    full = s5.sort_values(["site", "session", "trial"])
    full = full.assign(prev_outcome=full.groupby(["site", "session"])["outcome"].shift(1),
                       prev_trial_ok=full.groupby(["site", "session"])["trial"].shift(1) == full["trial"] - 1)
    d = full[full["s5_ok"]].copy()
    for c in ("pre", "tail_cue", "Q_chosen"):
        d[c + "_dm"] = d[c] - d.groupby(["site", "session"])[c].transform("mean")
    d["q3"] = d.groupby(["site", "session"])["Q_chosen"].transform(
        lambda x: pd.qcut(x.rank(method="first"), s.n_q_bins, labels=False))
    return d


def psth_by_q(d: pd.DataFrame, records: dict, s: Settings) -> dict:
    """T2. Go-cue-aligned DA and NE (z, not baseline-subtracted) by Q bin. Samples earlier than the
    previous outcome + ``psth_guard_s`` are dropped. Site x session mean per bin (>= ``min_bin_trials``)
    -> site -> mouse."""
    lags = s.lags("psth_lags")
    out, counts = [], []
    x0 = d[d["region"].isin(s.slope_regions)]
    _counts_row(counts, "T2", "s5_ok rows of DA and NE", x0)
    miss = set()
    for (reg, sig, site, ses, subj), g in x0.groupby(["region", "signal", "site", "session", "subject"]):
        rec = records.get(ses)
        if rec is None or sig not in rec["z"]:
            miss.add((ses, sig))
            continue
        x = np.asarray(rec["z"][sig], float)
        cue = g["go_cue"].to_numpy(float)
        M = s4.peri(x, rec["t0"], rec["fs"], cue, np.full(len(cue), np.inf), lags)
        start = np.where(g["prev_trial_ok"], g["prev_outcome"].to_numpy(float) + s.psth_guard_s, -np.inf)
        M[(cue[:, None] + lags[None, :]) < start[:, None]] = np.nan
        for q in range(s.n_q_bins):
            gq = g["q3"].to_numpy() == q
            if gq.sum() < s.min_bin_trials:
                continue
            out.append(dict(region=reg, site=site, session=ses, subject=subj, q3=q, n=int(gq.sum()),
                            trace=np.nanmean(M[gq], 0), cover=np.mean(np.isfinite(M[gq]), 0)))
    r = pd.DataFrame(out)
    counts.append(dict(section="T2", step=f"site x sessions without a trace in the record cache: {len(miss)}",
                       rows=len(miss)))
    long, summ = [], []
    for (reg, q), g in r.groupby(["region", "q3"]):
        site = g.groupby(["subject", "site"])["trace"].apply(lambda v: np.nanmean(np.vstack(v), 0))
        mouse = site.groupby("subject").apply(lambda v: np.nanmean(np.vstack(v), 0))
        M = np.vstack(mouse.to_numpy())
        m, se, n = st.mean_sem(M)
        for subj, tr in mouse.items():
            long += [dict(region=reg, q3=q, subject=subj, lag=l_, value=v) for l_, v in zip(lags, tr)]
        pre = (lags >= -1) & (lags < 0)
        cw = (lags >= s.cue_peak_win[0]) & (lags <= s.cue_peak_win[1])
        summ.append(dict(region=reg, q3=q, pre_mean=float(np.nanmean(m[pre])), cue_peak=float(np.nanmax(m[cw])),
                         mice=int(np.nanmax(n)), sites=g.site.nunique(), sessions=g.session.nunique(),
                         trials=int(g.n.sum())))
        counts.append(dict(section="T2", step=f"{SIGNAME[reg]} Q bin {q}: traces kept (>= {s.min_bin_trials} trials)",
                           rows=len(g), trials=int(g.n.sum()), sessions=g.session.nunique(), sites=g.site.nunique(),
                           mice=g.subject.nunique()))
    summ = pd.DataFrame(summ)
    # pre-cue difference high - low per mouse
    pm = pd.DataFrame(long)
    pm = pm[(pm.lag >= -1) & (pm.lag < 0)].groupby(["region", "q3", "subject"]).value.mean().unstack("q3")
    hl = []
    for reg, g in pm.groupby(level="region"):
        v = (g[s.n_q_bins - 1] - g[0]).dropna()
        hl.append(dict(region=reg, high_minus_low=v.mean(), mice=len(v), mice_pos=int((v > 0).sum()), p=_wilc(v)))
    return dict(t2_traces=pd.DataFrame(long), t2_summary=summ, t2_high_minus_low=pd.DataFrame(hl),
                t2_counts=pd.DataFrame(counts))


# --------------------------------------------------------------------------------------
# T3 variance: Q against the tail
# --------------------------------------------------------------------------------------
def _r2(y, X):
    X = np.column_stack([np.ones(len(y))] + list(X))
    b, *_ = np.linalg.lstsq(X, y, rcond=None)
    e = y - X @ b
    return 1 - e.var() / y.var()


VAR_COLS = ["Q", "tail", "both", "Q_after_tail", "tail_after_Q"]


def variance_insample(d: pd.DataFrame, s: Settings) -> pd.DataFrame:
    """WIP ``variance_table``: per site x session (in-sample OLS, intercept + trial_frac in every model),
    the R2 gain over trial_frac of Q_chosen, the tail, both; session -> site -> mouse."""
    rows_ = []
    for (reg, site, ses, subj), g in d[d["region"].isin(s.var_regions)].groupby(["region", "site", "session", "subject"]):
        if len(g) < s.min_rows:
            continue
        y = g["pre"].to_numpy(float); tf = g["trial_frac"].to_numpy(float)
        q = g["Q_chosen"].to_numpy(float); tl = g["tail_cue"].to_numpy(float)
        r0 = _r2(y, [tf])
        rq, rt, rb = _r2(y, [tf, q]) - r0, _r2(y, [tf, tl]) - r0, _r2(y, [tf, q, tl]) - r0
        rows_.append(dict(region=reg, site=site, session=ses, subject=subj, Q=rq, tail=rt, both=rb,
                          Q_after_tail=rb - rt, tail_after_Q=rb - rq, r_q_tail=np.corrcoef(q, tl)[0, 1] ** 2))
    v = pd.DataFrame(rows_)
    cols = VAR_COLS + ["r_q_tail"]
    return v.groupby(["region", "subject", "site"])[cols].mean().groupby(["region", "subject"]).mean().reset_index()


def variance_pooled(d: pd.DataFrame, s: Settings) -> pd.DataFrame:
    """Per region x mouse, one gain per term for all its site x sessions (rows demeaned within site x
    session; ``trial_frac`` in every model): R2 in sample and held out (5 folds by session,
    ``impulse_basis.folds``); gains over ``trial_frac`` alone."""
    out = []
    for (reg, subj), g in d[d["region"].isin(s.var_regions)].groupby(["region", "subject"]):
        n_ss = g.groupby(["site", "session"]).size()
        g = g[g.set_index(["site", "session"]).index.isin(n_ss.index[n_ss >= s.min_rows])]
        if not len(g):
            continue
        codes, uniq = pd.factorize(g.site + "|" + g.session)
        ng = len(uniq)
        y = ib.demean(g["pre"].to_numpy(float), codes, ng)[:, 0]
        Z = {c: ib.demean(g[c].to_numpy(float), codes, ng)[:, 0] for c in ("trial_frac", "Q_chosen", "tail_cue")}
        fold = ib.folds(g["session"].to_numpy(), s.nfold)
        ses = g["session"].to_numpy()
        ss = (y ** 2).sum()
        res = {}
        for name, cols in (("base", ["trial_frac"]), ("Q", ["trial_frac", "Q_chosen"]),
                           ("tail", ["trial_frac", "tail_cue"]), ("both", ["trial_frac", "Q_chosen", "tail_cue"])):
            A = np.column_stack([Z[c] for c in cols])
            b = np.linalg.lstsq(A, y, rcond=None)[0]
            r_in = 1 - ((y - A @ b) ** 2).sum() / ss
            p = np.full(len(y), np.nan)
            for f in range(s.nfold):
                tr, te = fold != f, fold == f
                if te.sum() and tr.sum():
                    p[te] = A[te] @ np.linalg.lstsq(A[tr], y[tr], rcond=None)[0]
            p1 = np.full(len(y), np.nan)          # leave one session out
            for u in np.unique(ses):
                te = ses == u
                if (~te).sum():
                    p1[te] = A[te] @ np.linalg.lstsq(A[~te], y[~te], rcond=None)[0]
            res[name] = (r_in, 1 - ((y - p) ** 2).sum() / ss, 1 - ((y - p1) ** 2).sum() / ss)
        for k, kind in enumerate(("in sample, one gain per mouse", "cross-validated, one gain per mouse",
                                  "leave one session out, one gain per mouse")):
            b0 = res["base"][k]
            q, t, bo = res["Q"][k] - b0, res["tail"][k] - b0, res["both"][k] - b0
            out.append(dict(kind=kind, region=reg, subject=subj, Q=q, tail=t, both=bo, Q_after_tail=bo - t,
                            tail_after_Q=bo - q, rows=len(y), sessions=g.session.nunique()))
    return pd.DataFrame(out)


def variance_time_blocks(d: pd.DataFrame, s: Settings, n_blocks: int) -> pd.DataFrame:
    """Per site x session, ``n_blocks`` contiguous blocks of trials held out in turn, free gains (and
    intercept) per session fitted on the other blocks; R2 against the session's variance; gains over
    ``trial_frac`` alone; session -> site -> mouse. Tests whether Q adds to the tail within a session."""
    rows_ = []
    for (reg, site, ses, subj), g in d[d["region"].isin(s.var_regions)].groupby(["region", "site", "session", "subject"]):
        if len(g) < s.min_rows:
            continue
        g = g.sort_values("trial")
        y = g["pre"].to_numpy(float)
        n = len(g)
        blk = np.minimum((np.arange(n) * n_blocks) // n, n_blocks - 1)
        sst = ((y - y.mean()) ** 2).sum()
        r = {}
        for name, cols in (("base", ["trial_frac"]), ("Q", ["trial_frac", "Q_chosen"]),
                           ("tail", ["trial_frac", "tail_cue"]), ("both", ["trial_frac", "Q_chosen", "tail_cue"])):
            X = np.column_stack([np.ones(n)] + [g[c].to_numpy(float) for c in cols])
            p = np.full(n, np.nan)
            for f in range(n_blocks):
                tr, te = blk != f, blk == f
                p[te] = X[te] @ np.linalg.lstsq(X[tr], y[tr], rcond=None)[0]
            r[name] = 1 - ((y - p) ** 2).sum() / sst
        q, t, bo = r["Q"] - r["base"], r["tail"] - r["base"], r["both"] - r["base"]
        rows_.append(dict(region=reg, site=site, session=ses, subject=subj, Q=q, tail=t, both=bo,
                          Q_after_tail=bo - t, tail_after_Q=bo - q))
    v = pd.DataFrame(rows_)
    m = v.groupby(["region", "subject", "site"])[VAR_COLS].mean().groupby(["region", "subject"]).mean().reset_index()
    return m.assign(kind=f"held out in {n_blocks} contiguous time blocks within session, free gains per session")


def variance(d: pd.DataFrame, s: Settings) -> dict:
    """T3: the WIP's in-sample table (free gains per site x session) and the pooled-gain versions in sample
    and cross-validated, per mouse and summarised (mean over mice, mice positive, Wilcoxon)."""
    a = variance_insample(d, s).assign(kind="in sample, free gains per site x session (WIP)")
    b = variance_pooled(d, s)
    c = [variance_time_blocks(d, s, nb) for nb in s.var_time_blocks]
    m = pd.concat([a, b] + c, ignore_index=True)
    rows = []
    for (kind, reg), g in m.groupby(["kind", "region"], sort=False):
        for c in VAR_COLS:
            v = g[c].to_numpy(float)
            rows.append(dict(kind=kind, region=reg, what=c, mean=v.mean(), median=np.median(v), mice=len(v),
                             mice_pos=int((v > 0).sum()), p=_wilc(v)))
    counts = []
    _counts_row(counts, "T3", "s5_ok rows of DA, NE, ME", d[d.region.isin(s.var_regions)])
    ss = d[d.region.isin(s.var_regions)].groupby(["region", "site", "session"]).size()
    keep = ss.index[ss >= s.min_rows]
    x = d[d.region.isin(s.var_regions)]
    x = x[x.set_index(["region", "site", "session"]).index.isin(keep)]
    _counts_row(counts, "T3", f"  site x sessions with >= {s.min_rows} rows", x)
    for reg in s.var_regions:
        _counts_row(counts, "T3", f"    {SIGNAME[reg]}", x[x.region == reg])
    return dict(t3_variance_per_mouse=m, t3_variance_summary=pd.DataFrame(rows), t3_counts=pd.DataFrame(counts))


# --------------------------------------------------------------------------------------
# T5 post-outcome licking, ME, DA and NE
# --------------------------------------------------------------------------------------
def post_outcome(records: dict, s: Settings) -> dict:
    """T5. Lick rate (S-4 v2 licks per 50 ms bin, :func:`_lick_series`), bottom-camera ME, DA and NE z
    after the outcome, rewarded vs unrewarded responded trials (``kept``: no auto water, not after it), each
    trial cut at the next go cue. Session means -> (site ->) mouse means; the coverage (share of trials not
    yet cut) per lag; rewarded - unrewarded per mouse in lag bins."""
    from shared import movement_kernel as mk
    lags = s.lags("post_lags")
    rows_, counts, gaps, wins = [], [], [], []
    for ses, rec in records.items():
        f = s4.trial_flags(rec["trials"])
        f = f[f["kept"] & f["responded"]]
        gap = (f["next_cue"] - f["outcome"]).to_numpy(float)       # inf for a session's last trial (not cut)
        gaps.append(pd.DataFrame(dict(subject=str(rec["subject"]), session=ses, rewarded=f["rewarded"].to_numpy(bool),
                                      gap=gap)))
        sigs = [("lick", f"{rec['subject']}|lick", _lick_series(rec, s))]
        if rec.get("me") is not None and rec.get("me_status", "ok") == "ok":
            sigs.append(("me", f"{rec['subject']}|ME", np.asarray(rec["me"], float)))
        for key, z in rec["z"].items():
            reg = cfg.region_of(key)
            if reg in ("latNAcc", "PL"):
                sigs.append((reg, cfg.site_id(rec["subject"], key), np.asarray(z, float)))
        for var, site, x in sigs:
            for rw, gg in f.groupby("rewarded"):
                M = s4.peri(x, rec["t0"], rec["fs"], gg["outcome"].to_numpy(float), gg["next_cue"].to_numpy(float), lags)
                rows_.append(dict(subject=str(rec["subject"]), session=ses, site=site, var=var, rewarded=bool(rw),
                                  n=len(gg), mean=np.nanmean(M, 0), cover=np.mean(np.isfinite(M), 0)))
                # survivor bias: early-window means of each trial with its gap to the next go cue
                gg_gap = (gg["next_cue"] - gg["outcome"]).to_numpy(float)
                for a, b in s.survivor_windows:
                    sel = (lags >= a) & (lags < b)
                    with warnings.catch_warnings():
                        warnings.simplefilter("ignore", RuntimeWarning)
                        wm = np.nanmean(M[:, sel], 1)
                    wins.append(pd.DataFrame(dict(subject=str(rec["subject"]), site=site, var=var, rewarded=bool(rw),
                                                  win=f"{a:g}-{b:g} s", gap=gg_gap, value=wm)))
    r = pd.DataFrame(rows_)
    long, summ = [], []
    for (var, rw), g in r.groupby(["var", "rewarded"]):
        site = g.groupby(["subject", "site"])["mean"].apply(lambda v: np.nanmean(np.vstack(v), 0))
        mouse = site.groupby("subject").apply(lambda v: np.nanmean(np.vstack(v), 0))
        cov = np.nanmean(np.vstack(g["cover"].to_numpy()), 0)
        for subj, tr in mouse.items():
            long += [dict(var=var, rewarded=rw, subject=subj, lag=l_, value=v) for l_, v in zip(lags, tr)]
        long += [dict(var=var, rewarded=rw, subject="coverage", lag=l_, value=v) for l_, v in zip(lags, cov)]
        nk = g.drop_duplicates("session")
        counts.append(dict(section="T5", step=f"{var}, {'rewarded' if rw else 'unrewarded'} (kept, responded)",
                           rows=len(g), trials=int(nk.n.sum()), sessions=g.session.nunique(), sites=g.site.nunique(),
                           mice=g.subject.nunique()))
    L = pd.DataFrame(long)
    ms = L[L.subject != "coverage"]
    w = ms.pivot_table(index=["var", "subject", "lag"], columns="rewarded", values="value").reset_index()
    w["diff"] = w[True] - w[False]
    edges = list(s.post_bins)
    edges[-1] += 1e-6                        # the last bin includes its end
    w["bin"] = pd.cut(w["lag"], edges, right=False).astype(str).str.replace(
        f"{edges[-1]:.6f}".rstrip("0"), f"{s.post_bins[-1]:.1f}", regex=False)
    w = w[w["lag"] >= edges[0]]
    bm = w.groupby(["var", "subject", "bin"])[["diff", True, False]].mean().reset_index()
    for (var, b), g in bm.groupby(["var", "bin"]):
        v = g["diff"].dropna()
        lo = float(b.strip("[)").split(",")[0])
        summ.append(dict(var=var, bin=b, rewarded=g[True].mean(), unrewarded=g[False].mean(),
                         rew_minus_unrew=v.mean(), mice=len(v), mice_pos=int((v > 0).sum()), p=_wilc(v),
                         long_iti_only=lo >= s.post_draw_s))
    cov = L[L.subject == "coverage"]
    cvs = cov[cov.lag.isin([5.0, 10.0, 15.0, 20.0])].pivot_table(index=["var", "rewarded"], columns="lag",
                                                                  values="value").reset_index()
    # coverage by trial (gap from the outcome to the next go cue) and as the mean of session shares; per mouse
    G = pd.concat(gaps, ignore_index=True)
    ct = []
    for rw, g in G.groupby("rewarded"):
        for h in s.post_cover_at:
            ses_share = g.groupby("session").gap.apply(lambda v: np.mean(v > h)).mean()
            pm = g.assign(u=g.gap > h).groupby("subject").u.sum()
            ct.append(dict(rewarded=bool(rw), horizon_s=h, trials=len(g), uncut=int((g.gap > h).sum()),
                           share_of_trials=float(np.mean(g.gap > h)), session_mean_share=float(ses_share),
                           mice=len(pm), uncut_per_mouse_min=int(pm.min()), uncut_per_mouse_median=float(pm.median()),
                           uncut_per_mouse_max=int(pm.max()),
                           drawn="main panel" if h <= s.post_draw_s else
                           ("long-ITI panel" if h <= s.post_long_iti_s else "not drawn")))
    W = pd.concat(wins, ignore_index=True)
    sv = []
    for (var, rw, win), g in W.groupby(["var", "rewarded", "win"]):
        base = g[g.gap > s.survivor_base_gap_s].groupby("subject").value.mean()
        surv = g[g.gap > s.survivor_long_gap_s].groupby("subject").value.mean()
        j = pd.concat([base, surv], axis=1, keys=["all", "long"]).dropna()
        dd = j["long"] - j["all"]
        sv.append(dict(var=var, rewarded=bool(rw), window=win,
                       all_trials=j["all"].mean(), long_iti_trials=j["long"].mean(), long_minus_all=dd.mean(),
                       mice=len(dd), mice_higher=int((dd > 0).sum()), p=_wilc(dd),
                       trials_all=int((g.gap > s.survivor_base_gap_s).sum()),
                       trials_long=int((g.gap > s.survivor_long_gap_s).sum())))
    return dict(t5_traces=L, t5_bins=pd.DataFrame(summ), t5_coverage=cvs, t5_coverage_trials=pd.DataFrame(ct),
                t5_survivor=pd.DataFrame(sv), t5_counts=pd.DataFrame(counts))


def _lick_series(rec: dict, s: Settings) -> np.ndarray:
    """Licks/s per 50 ms bin of the session grid (S-4 v2 licks: ``lick_refractory_s`` refractory, choice lick kept);
    a causal running mean of ``lick_smooth_samples`` samples when that is above 1 (``LEGACY_LICK_SMOOTH``: 10, 0.5 s;
    review L-1: causal since 2026-12-19, centred before). Since 2026-12-17 (I-9) not smoothed by default: averaged
    around an event, the centred mean showed licks up to 0.25 s before the first one (figure plan section 14)."""
    from shared import movement_kernel as mk
    return mk.lick_rate(rec, s.lick_refractory_s, keep_choice=True, smooth_samples=s.lick_smooth_samples)[0]


# --------------------------------------------------------------------------------------
# T5, paper panel 4b's view (was ``fig/paper_2026_12/panel_4b.py``, moved 2026-12-17, I-9): DA, NE, lick rate and ME
# to 20 s after the outcome, rewarded against unrewarded, mouse means of windows; the panel only reads these tables
# --------------------------------------------------------------------------------------
P4B_REGIONS = {"PL": "NE", "latNAcc": "DA"}


def _p4b_trace_rows(ses_rows: list, keys: Sequence[str], lg: np.ndarray) -> pd.DataFrame:
    """Session traces -> site mean -> mouse mean (``fig/paper_2026_12/common.trace_rows``)."""
    x = pd.DataFrame(ses_rows)
    keys = list(keys)
    out = []
    for k, g in x.groupby(keys + ["mouse"], sort=True):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            site = g.groupby("site")["trace"].apply(lambda v: np.nanmean(np.vstack(v.to_numpy()), 0))
            val = np.nanmean(np.vstack(site.to_numpy()), 0)
        n_at = np.sum(np.vstack(g["n_at"].to_numpy()), 0)
        out.append(pd.DataFrame(dict(zip(keys + ["mouse"], k), time_s=lg, value=val, trials_at_time=n_at,
                                     trials=int(g["trials"].sum()), sessions=g["session"].nunique(),
                                     sites=g["site"].nunique())))
    return pd.concat(out, ignore_index=True)


def panel_4b_tables(records: dict, s: Settings) -> dict:
    """Panel 4b's view of T5's trials (``kept`` responded trials with an outcome time), every channel of the records
    in latNAcc (DA) and PL (NE), lick rate (:func:`_lick_series`) and bottom-camera ME once per session; outcome-
    aligned to ``p4b_lags``, cut at the next go cue; trials -> session -> site -> mouse. Window means per mouse and
    rewarded - unrewarded per window (Wilcoxon over mice)."""
    lg = s.lags("p4b_lags")
    rows, counts = [], []
    for rec in records.values():
        fl = s4.trial_flags(rec["trials"])
        f = fl[fl["kept"] & fl["responded"] & np.isfinite(fl["outcome"])]
        subj, ses = str(rec["subject"]), rec["ses_idx"]
        series = [("lick rate", f"{subj}|lick", _lick_series(rec, s)),
                  ("ME", f"{subj}|ME_bottom", np.asarray(rec["me"], float))]
        series += [(P4B_REGIONS[cfg.region_of(c)], f"{subj}|{c}", rec["z"][c]) for c in rec["z"]
                   if cfg.region_of(c) in P4B_REGIONS]
        for sig, site, x in series:
            counts.append(dict(signal=sig, mouse=subj, site=site, session=ses, trials_all=len(fl), trials_kept=len(f),
                               rewarded=int(f["rewarded"].sum()), unrewarded=int((~f["rewarded"]).sum())))
            for rw, g in f.groupby("rewarded"):
                M = s4.peri(np.asarray(x, float), rec["t0"], rec["fs"], np.asarray(g["outcome"], float),
                            np.asarray(g["next_cue"], float), lg)
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore", RuntimeWarning)
                    tr_ = np.nanmean(M, 0)
                rows.append(dict(signal=sig, outcome="rewarded" if rw else "unrewarded", mouse=subj, site=site,
                                 session=ses, trials=len(g), trace=tr_, n_at=np.isfinite(M).sum(0)))
    tr = _p4b_trace_rows(rows, ["signal", "outcome"], lg)
    w = []
    for a, b in s.p4b_windows:
        sel = (tr["time_s"] >= a - 1e-9) & (tr["time_s"] < b - 1e-9)
        w.append(tr[sel].groupby(["signal", "outcome", "mouse"])["value"].mean().reset_index()
                 .assign(window=f"{a:g}-{b:g} s"))
    w = pd.concat(w)
    tests = []
    for (sig, win), g in w.groupby(["signal", "window"]):
        p = g.pivot_table(index="mouse", columns="outcome", values="value")
        if "rewarded" not in p or "unrewarded" not in p:
            continue
        dlt = (p["rewarded"] - p["unrewarded"]).dropna()
        m, pv, n = st.wilcoxon_animals(dlt.to_numpy())
        tests.append(dict(signal=sig, window=win, contrast="rewarded minus unrewarded", measure="window mean", mean=m,
                          mice_positive=int((dlt > 0).sum()), mice=n, p_wilcoxon=pv))
    c = pd.DataFrame(counts)
    ct = []
    for sig, g in c.groupby("signal"):
        u = g.drop_duplicates("session")
        ct.append(dict(signal=sig, mice=g.mouse.nunique(), sites=g.site.nunique(), sessions=g.session.nunique(),
                       site_sessions=len(g), trials_all=int(u.trials_all.sum()), trials_kept=int(u.trials_kept.sum()),
                       rewarded=int(u.rewarded.sum()), unrewarded=int(u.unrewarded.sum()),
                       site_trials_kept=int(g.trials_kept.sum()),
                       excluded="no response, auto water and the trial after it; medNAcc; samples at or after the "
                                "next go cue"))
    tat = tr.groupby(["signal", "outcome", "time_s"])["trials_at_time"].sum().reset_index()
    return dict(t5_p4b_traces=tr, t5_p4b_trials_at_time=tat, t5_p4b_summary=w.rename(columns={"value": "mean"}),
                t5_p4b_tests=pd.DataFrame(tests), t5_p4b_counts=pd.DataFrame(ct))


# --------------------------------------------------------------------------------------
# T8 switch against stay before the go cue (I-9; was the pre-cue part of ``fig/paper_2026_12/panel_switch.py``):
# the level before the go cue on expected reward with a switch term and the past-reward prediction (Fig 5d's
# regression) on the switch rows of stage 4's ``switch`` section (``shared.switch``)
# --------------------------------------------------------------------------------------
SWITCH_PRECUE_SETS = {"none": [], "switch": ["switch"], "past rewards": ["tail_cue"],
                      "past rewards + switch": ["tail_cue", "switch"]}
#: control sets (new): is the pre-cue switch term the previous outcome?
SWITCH_PRECUE_CONTROL_SETS = {"switch": ["switch"], "switch + previous outcome": ["switch", "prev_rewarded"],
                              "past rewards + switch": ["tail_cue", "switch"],
                              "past rewards + switch + previous outcome": ["tail_cue", "switch", "prev_rewarded"]}
#: pre-cue ME (I-9 fix round, 2026-12-17, after ``docs/dane_reorg/check_figplan_analyses.md``): is the pre-cue switch
#: term movement before the go cue? ``me_pre`` as stored (floor-SD scale, window before the cue) and four other forms
#: (``switch_precue_me_forms``); fitted on the rows with ``me_pre`` finite, every set on the same rows
SWITCH_PRECUE_ME_SETS = {"switch": ["switch"], "past rewards + switch": ["tail_cue", "switch"],
                         "pre-cue ME": ["me_pre"], "switch + pre-cue ME": ["switch", "me_pre"],
                         "past rewards + switch + pre-cue ME": ["tail_cue", "switch", "me_pre"],
                         "past rewards + switch + previous outcome + pre-cue ME":
                             ["tail_cue", "switch", "prev_rewarded", "me_pre"],
                         "past rewards + switch + pre-cue ME clipped at p99": ["tail_cue", "switch", "me_pre_clip"],
                         "past rewards + switch + log pre-cue ME": ["tail_cue", "switch", "me_pre_log"],
                         "past rewards + switch + pre-cue ME rank": ["tail_cue", "switch", "me_pre_rank"],
                         "past rewards + switch + pre-cue ME > 0.5": ["tail_cue", "switch", "me_pre_bin"]}
SWITCH_PRECUE_ME_TERMS = ["expected_reward", "switch", "prev_rewarded", "tail_cue", "me_pre", "me_pre_clip",
                          "me_pre_log", "me_pre_rank", "me_pre_bin"]


def switch_precue_fits(d: pd.DataFrame, sets: Dict[str, list], s: Settings,
                       terms: Sequence[str] = ("switch", "prev_rewarded")) -> pd.DataFrame:
    """Per site x session (``s5_ok`` rows, >= ``switch_min_trials``): OLS of the pre-cue level on Q_chosen +
    ``trial_frac`` + each set; the Q_chosen coefficient (``expected_reward``) and the switch and previous-outcome
    coefficients (``panel_switch.precue_summary``)."""
    x = d[d["s5_ok"]].dropna(subset=["pre", "Q_chosen", "trial_frac", "tail_cue"])
    rows_ = []
    for (reg, subj, site, ses), g in x.groupby(["region", "subject", "site", "ses_idx"]):
        if len(g) < s.switch_min_trials:
            continue
        y = g["pre"].to_numpy(float)
        for name, covs in sets.items():
            X = np.column_stack([np.ones(len(g)), g["Q_chosen"], g["trial_frac"]] + [g[c] for c in covs])
            b = np.linalg.lstsq(X, y, rcond=None)[0]
            r = dict(region=reg, subject=subj, site=site, ses_idx=ses, covset=name, expected_reward=b[1])
            for c in terms:
                if c in covs:
                    r[c] = b[3 + covs.index(c)]
            rows_.append(r)
    return pd.DataFrame(rows_)


def switch_precue(T: dict, records: dict, s: Settings) -> dict:
    """T8 tables: ``t8_counts``, ``t8_switch_precue_fits`` / ``t8_switch_precue_summary`` (the panel's sets) and
    ``t8_switch_precue_control_fits`` / ``t8_switch_precue_control_summary`` (with the previous outcome)."""
    from shared import switch as swr
    from shared import trial_model as trm
    d, counts = swr.switch_rows(T["s5_rows"], records.values(), s.switch_regions)
    cells = swr.switch_cells(d, s.switch_min, s.switch_min_outcome)
    d_sw = d[[k in cells for k in zip(d["site"], d["ses_idx"])]].copy()
    counts = pd.concat([counts, swr.count_rows(f"site x session cells with >= {s.switch_min} switches "
                                               f"(>= {s.switch_min_outcome} per outcome), part 1", d_sw),
                        swr.count_rows("  of which s5_ok with the pre-cue level, Q_chosen and the held-out tail",
                                       d_sw[d_sw["s5_ok"]].dropna(subset=["pre", "Q_chosen", "trial_frac",
                                                                          "tail_cue"]))], ignore_index=True)
    out = dict(t8_counts=counts)
    for key, sets, cols in (("t8_switch_precue", SWITCH_PRECUE_SETS, ["expected_reward", "switch"]),
                            ("t8_switch_precue_control", SWITCH_PRECUE_CONTROL_SETS,
                             ["expected_reward", "switch", "prev_rewarded"])):
        f = switch_precue_fits(d_sw, sets, s)
        out[key + "_fits"] = f
        out[key + "_summary"] = trm.summarise(f, ["region", "covset"], cols)["summary"]
    out.update(switch_precue_me(d_sw, s))
    return out


def switch_precue_me(d_sw: pd.DataFrame, s: Settings) -> dict:
    """T8 with pre-cue ME (I-9 fix round, 2026-12-17): ``t8_me_counts``, ``t8_switch_precue_me_fits`` /
    ``_summary`` (``SWITCH_PRECUE_ME_SETS``) and ``t8_me_checks`` (pre-cue ME on switch and stay trials, the
    trial-level correlation of the pre-cue level with pre-cue ME, the share of trials with ME > 0.5). The forms of
    ME: clipped at the region's 99th percentile, log(1 + max(0, ME)), rank within site x session, ME > 0.5."""
    from shared import switch as swr
    from shared import trial_model as trm
    x = d_sw[d_sw["s5_ok"]].dropna(subset=["pre", "Q_chosen", "trial_frac", "tail_cue"])
    y = x.dropna(subset=["me_pre", "prev_rewarded"]).copy()
    counts = pd.concat([swr.count_rows("T8 rows (s5_ok, pre-cue level, Q_chosen, held-out tail)", x),
                        swr.count_rows("  of which with pre-cue ME and the previous outcome (every ME set on these)",
                                       y)], ignore_index=True)
    y["me_pre_clip"] = y["me_pre"].clip(upper=y.groupby("region")["me_pre"].transform(lambda v: v.quantile(0.99)))
    y["me_pre_log"] = np.log1p(y["me_pre"].clip(lower=0))
    y["me_pre_rank"] = y.groupby(["site", "ses_idx"])["me_pre"].rank(pct=True)
    y["me_pre_bin"] = (y["me_pre"] > 0.5).astype(float)
    f = switch_precue_fits(y, SWITCH_PRECUE_ME_SETS, s, terms=SWITCH_PRECUE_ME_TERMS[1:])
    chk = []
    for reg, g in y.groupby("region"):
        per = pd.Series({k: np.corrcoef(v["pre"], v["me_pre"])[0, 1] for k, v in g.groupby("subject")})
        chk.append(dict(region=reg, measure="r(pre-cue level, pre-cue ME), site-trials pooled",
                        value=float(np.corrcoef(g["pre"], g["me_pre"])[0, 1]), mice=g["subject"].nunique()))
        chk.append(dict(region=reg, measure="r(pre-cue level, pre-cue ME), mean of per-mouse r",
                        value=float(per.mean()), mice=int(per.notna().sum())))
        for k, flag in (("switch", 1), ("stay", 0)):
            gg = g[g["switch"] == flag]
            chk.append(dict(region=reg, measure=f"pre-cue ME, {k} trials (site-trials pooled)",
                            value=float(gg["me_pre"].mean()), mice=gg["subject"].nunique()))
            chk.append(dict(region=reg, measure=f"share with pre-cue ME > 0.5, {k} trials",
                            value=float(gg["me_pre_bin"].mean()), mice=gg["subject"].nunique()))
    sm_ = trm.summarise(f, ["region", "covset"], [c for c in SWITCH_PRECUE_ME_TERMS if c in f])["summary"]
    return dict(t8_me_counts=counts, t8_switch_precue_me_fits=f, t8_switch_precue_me_summary=sm_[sm_["n_mice"] > 0],
                t8_me_checks=pd.DataFrame(chk))


# --------------------------------------------------------------------------------------
# T9 laterality (I-9; was ``fig/paper_2026_12/panel_laterality.py``): do the left and right DA sites of a mouse
# agree, are the main slopes the same on each side, and does a site depend on the side of the choice?
# --------------------------------------------------------------------------------------
LAT_AGREEMENT = {"pre": "level before the go cue", "full_0_2": "response 0 to 2 s",
                 "change": "response minus level before"}
LAT_WINDOWS = {"pre": "before the go cue", "early_0_0.5": "0 to 0.5 s", "late_0.5_2": "0.5 to 2 s"}
LAT_FIT_MEASURES = ["q_slope", "past_slope", "q_given_past", "rpe_rew", "rpe_unrew"]
LAT_VALUE_BY_SIDE = ["q_contra", "q_ipsi"]
LAT_COLS = ["ses_idx", "trial", "region", "site", "signal", "subject", "outcome", "next_cue", "rewarded", "choice",
            "Q_chosen", "Q_unchosen", "RPE_earned", "trial_frac", "pre", "early_0_0.5", "late_0.5_2", "full_0_2",
            "change", "tail_cue", "s5_ok"]


def _lat_count(step: str, d: pd.DataFrame) -> pd.DataFrame:
    from shared import switch as swr
    return swr.count_rows(step, d)


def laterality_rows(s5: pd.DataFrame, s: Settings) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Section 5's comparison rows (``s5_ok``) with a left or right choice, DA latNAcc and NE PL; the site's side from
    its name, contra / ipsi choice (``choice == 1`` is the right spout), the expected reward of the contra and the
    ipsi spout, and whether the mouse has both sides of the region."""
    d = s5[LAT_COLS]
    d = d[d["region"].isin(list(s.lat_regions))]
    counts = [_lat_count("stage 6 section 5 rows, DA lateral NAc and NE PL", d)]
    d = d[d["s5_ok"]]
    counts.append(_lat_count("with every section 5 covariate (s5_ok)", d))
    d = d[d["choice"].isin([0.0, 1.0])].copy()
    counts.append(_lat_count("with a left or right choice", d))
    d["subject"] = d["subject"].astype(str)
    d["side"] = d["site"].str.extract(r"\((L|R)\)")[0]
    if d["side"].isna().any():
        raise ValueError("a site name without (L) or (R)")
    right = d["choice"] == 1.0
    d["contra"] = np.where(d["side"] == "L", right, ~right)
    d["rel"] = np.where(d["contra"], "contra", "ipsi")
    q_right = np.where(right, d["Q_chosen"], d["Q_unchosen"])
    q_left = np.where(right, d["Q_unchosen"], d["Q_chosen"])
    d["Q_contra"] = np.where(d["side"] == "L", q_right, q_left)
    d["Q_ipsi"] = np.where(d["side"] == "L", q_left, q_right)
    d["rewarded"] = d["rewarded"].astype(bool)
    d["both_sides"] = d.groupby(["region", "subject"])["side"].transform("nunique") == 2
    x = d[d["region"] == "latNAcc"]
    two = x.groupby("ses_idx")["side"].nunique()
    extra = pd.DataFrame([dict(step="DA mice with both sides", mice=int(x[x.both_sides].subject.nunique()),
                               sites=int(x[x.both_sides].site.nunique()), sessions=int((two == 2).sum()))])
    return d, pd.concat(counts + [extra], ignore_index=True)


def laterality_agreement(d: pd.DataFrame, records: dict, s: Settings) -> pd.DataFrame:
    """A: per DA session with both sides, the left-right correlation of the whole-session trace and, across trials
    (>= ``lat_min_pair_trials``), of the pre-cue level, the response 0-2 s and the change; session -> mouse."""
    x = d[(d["region"] == "latNAcc") & d["both_sides"]]
    out = []
    for ses, g in x.groupby("ses_idx"):
        if g["side"].nunique() < 2:
            continue
        mouse = g["subject"].iloc[0]
        z = records[ses]["z"]
        left, right = (np.asarray(z[g[g["side"] == sd_]["signal"].iloc[0]], float) for sd_ in ("L", "R"))
        ok = np.isfinite(left) & np.isfinite(right)
        out.append(dict(mouse=mouse, session=ses, measure="whole-session trace",
                        r=np.corrcoef(left[ok], right[ok])[0, 1], n=int(ok.sum())))
        for col, name in LAT_AGREEMENT.items():
            w = g.pivot(index="trial", columns="side", values=col).dropna()
            if len(w) >= s.lat_min_pair_trials:
                out.append(dict(mouse=mouse, session=ses, measure=name, r=np.corrcoef(w["L"], w["R"])[0, 1], n=len(w)))
    ses = pd.DataFrame(out)
    return ses.groupby(["measure", "mouse"]).agg(r=("r", "mean"), sessions=("session", "nunique")).reset_index()


def _lat_ols(y, cols):
    X = np.column_stack([np.ones(len(y))] + cols)
    return np.linalg.lstsq(X, y, rcond=None)[0]


def _lat_fits(g: pd.DataFrame, s: Settings) -> dict:
    """The five measures of B on the trials ``g`` of one site and session."""
    pre, q, pos, past = (g[c].to_numpy(float) for c in ("pre", "Q_chosen", "trial_frac", "tail_cue"))
    rew, rpe = g["rewarded"].to_numpy(bool), g["RPE_earned"].to_numpy(float)
    out = dict(q_slope=_lat_ols(pre, [q, pos])[1], past_slope=_lat_ols(pre, [past, pos])[1],
               q_given_past=_lat_ols(pre, [q, past, pos])[1], rpe_rew=np.nan, rpe_unrew=np.nan)
    if min(rew.sum(), (~rew).sum()) >= s.lat_min_cell:
        b = _lat_ols(g["full_0_2"].to_numpy(float), [rew.astype(float), rpe * rew, rpe * ~rew, pos])
        out["rpe_rew"], out["rpe_unrew"] = b[2], b[3]
    return out


def laterality_site(d: pd.DataFrame, s: Settings) -> pd.DataFrame:
    """B and C per site, trial subset (all / contra / ipsi choices) and measure: session values averaged; contra and
    ipsi only from sessions that have both."""
    out = []
    keys = ["region", "subject", "site", "side", "both_sides", "ses_idx"]
    for k, g in d.groupby(keys):
        base = dict(zip(keys, k))
        if len(g) >= s.lat_min_session_trials:
            vals = _lat_fits(g, s)
            b = _lat_ols(g["pre"].to_numpy(float), [g["Q_contra"].to_numpy(float), g["Q_ipsi"].to_numpy(float),
                                                    g["trial_frac"].to_numpy(float)])
            vals.update(q_contra=b[1], q_ipsi=b[2])
            out += [dict(base, subset="all", measure=m, value=v) for m, v in vals.items()]
        for rel, h in g.groupby("rel"):
            if len(h) >= s.lat_min_side_trials:
                out += [dict(base, subset=rel, measure=m, value=v) for m, v in _lat_fits(h, s).items()]
            if len(h) >= s.lat_min_cell:
                out.append(dict(base, subset=rel, measure="before the go cue", value=h["pre"].mean()))
            for name, flag in (("rewarded", True), ("unrewarded", False)):
                hh = h[h["rewarded"] == flag]
                if len(hh) >= s.lat_min_cell:
                    out += [dict(base, subset=rel, measure=f"{LAT_WINDOWS[c]}, {name}", value=hh[c].mean())
                            for c in ("early_0_0.5", "late_0.5_2")]
    ses = pd.DataFrame(out).dropna(subset=["value"])
    rel = ses[ses["subset"] != "all"]
    n_rel = rel.groupby(["site", "ses_idx", "measure"])["subset"].transform("nunique")
    ses = pd.concat([ses[ses["subset"] == "all"], rel[n_rel == 2]], ignore_index=True)
    site = (ses.groupby(["region", "subject", "site", "side", "both_sides", "subset", "measure"])
               .agg(value=("value", "mean"), sessions=("ses_idx", "nunique")).reset_index())
    return site.rename(columns={"subject": "mouse"})


def laterality_traces(d: pd.DataFrame, records: dict, s: Settings) -> pd.DataFrame:
    """C: outcome-aligned traces (cut at the next go cue) by choice side and outcome, cells with >= ``lat_min_cell``
    trials and both choice sides; session -> site -> mouse."""
    lg = s.lags("lat_lags")
    cells = []
    for (reg, ses, sig), g in d.groupby(["region", "ses_idx", "signal"]):
        rec = records[ses]
        M = s4.peri(np.asarray(rec["z"][sig], float), rec["t0"], rec["fs"], np.asarray(g["outcome"], float),
                    np.asarray(g["next_cue"], float), lg)
        rel, rew = g["rel"].to_numpy(), g["rewarded"].to_numpy(bool)
        for r in ("contra", "ipsi"):
            for name, flag in (("rewarded", True), ("unrewarded", False)):
                ix = np.flatnonzero((rel == r) & (rew == flag))
                if len(ix) >= s.lat_min_cell:
                    with warnings.catch_warnings():
                        warnings.simplefilter("ignore", RuntimeWarning)
                        tr_ = np.nanmean(M[ix], 0)
                    cells.append(dict(region=reg, outcome=name, rel=r, mouse=g["subject"].iloc[0],
                                      site=g["site"].iloc[0], session=ses, both_sides=bool(g["both_sides"].iloc[0]),
                                      trials=len(ix), trace=tr_, n_at=np.isfinite(M[ix]).sum(0)))
    x = pd.DataFrame(cells)
    n_rel = x.groupby(["site", "session", "outcome"])["rel"].transform("nunique")
    x = x[n_rel == 2]
    tr = _p4b_trace_rows(x.to_dict("records"), ["region", "outcome", "rel"], lg)
    both = x.groupby(["region", "mouse"])["both_sides"].first().rename("both_sides").reset_index()
    return tr.merge(both, on=["region", "mouse"], how="left")


def _lat_row(part, region, mice, measure, stat, v, **extra):
    m, p, n = st.wilcoxon_animals(np.asarray(v, float))
    return dict(part=part, region=region, mice_set=mice, measure=measure, statistic=stat, mean=m,
                mice_positive=int((np.asarray(v, float) > 0).sum()), mice=n, p_wilcoxon=p, **extra)


def laterality_tests(agree: pd.DataFrame, site: pd.DataFrame, s: Settings) -> pd.DataFrame:
    """A: left-right correlations over mice; B: left, right and left minus right over the mice with both sides; C:
    contra minus ipsi per site, then mouse, for all mice, the mice with both sides and the mice with one side."""
    out = []
    for name, g in agree.groupby("measure"):
        out.append(_lat_row("A", "latNAcc", "both sides", name, "left-right correlation", g["r"]))
    b = site[(site["subset"] == "all") & site["both_sides"] & (site["region"] == "latNAcc") &
             site["measure"].isin(LAT_FIT_MEASURES)]
    for name, g in b.groupby("measure"):
        w = g.pivot(index="mouse", columns="side", values="value").dropna()
        out.append(_lat_row("B", "latNAcc", "both sides", name, "left", w["L"]))
        out.append(_lat_row("B", "latNAcc", "both sides", name, "right", w["R"]))
        out.append(_lat_row("B", "latNAcc", "both sides", name, "left minus right", w["L"] - w["R"],
                            r_across_mice=float(np.corrcoef(w["L"], w["R"])[0, 1])))
    rel = site[site["subset"].isin(["contra", "ipsi"])]
    w = rel.pivot_table(index=["region", "mouse", "site", "both_sides", "measure"], columns="subset",
                        values="value").dropna().reset_index()
    w["diff"] = w["contra"] - w["ipsi"]
    val = site[(site["subset"] == "all") & site["measure"].isin(LAT_VALUE_BY_SIDE)].pivot_table(
        index=["region", "mouse", "site", "both_sides"], columns="measure", values="value").dropna().reset_index()
    for reg in s.lat_regions:
        for label, keep in (("all", lambda x: x["both_sides"] | True), ("both sides", lambda x: x["both_sides"]),
                            ("one side", lambda x: ~x["both_sides"])):
            ww = w[(w["region"] == reg) & keep(w)]
            for name, g in ww.groupby("measure"):
                m = g.groupby("mouse")[["contra", "ipsi", "diff"]].mean()
                if len(m) < 2:
                    continue
                out.append(_lat_row("C", reg, label, name, "contra minus ipsi", m["diff"],
                                    contra=float(m["contra"].mean()), ipsi=float(m["ipsi"].mean())))
            vv = val[(val["region"] == reg) & keep(val)].groupby("mouse")[LAT_VALUE_BY_SIDE].mean()
            if len(vv) >= 2:
                out.append(_lat_row("C", reg, label, "expected reward of the contra and ipsi spout",
                                    "contra minus ipsi", vv["q_contra"] - vv["q_ipsi"],
                                    contra=float(vv["q_contra"].mean()), ipsi=float(vv["q_ipsi"].mean())))
    return pd.DataFrame(out)


def laterality(T: dict, records: dict, s: Settings) -> dict:
    """T9 tables: ``t9_counts``, ``t9_agreement`` (A, per mouse), ``t9_site`` (B and C per site), ``t9_traces`` (C,
    per mouse), ``t9_tests``."""
    d, counts = laterality_rows(T["s5_rows"], s)
    agree, site, tr = laterality_agreement(d, records, s), laterality_site(d, s), laterality_traces(d, records, s)
    sp_mouse, sp_summary = laterality_spout(site)
    return dict(t9_counts=counts, t9_agreement=agree, t9_site=site, t9_traces=tr,
                t9_tests=laterality_tests(agree, site, s), t9_spout_mouse=sp_mouse, t9_spout_summary=sp_summary)


def laterality_spout(site: pd.DataFrame, region: str = "latNAcc") -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Spout against contra (I-9 fix round, 2026-12-17, after the check): in the DA mice with both sides, each site's
    right-spout minus left-spout difference (= contra - ipsi at a left site, ipsi - contra at a right site), from
    T9's site means. A spout preference has the same sign at both sites, a contra effect opposite signs: per mouse
    the spout term (mean of the two sites) and the contra term (half their difference); over mice the correlation
    of the two sites' differences, sites of the same sign, the spread (SD) of each term, and the SE of the mean of
    the one-site mice's contra - ipsi under a pure spout preference of that spread (SD / sqrt(one-site mice)).
    Returns ``(per mouse, summary)``."""
    rel = site[(site["region"] == region) & site["subset"].isin(["contra", "ipsi"])]
    w = rel.pivot_table(index=["mouse", "site", "side", "both_sides", "measure"], columns="subset",
                        values="value").dropna().reset_index()
    w["right_minus_left"] = np.where(w["side"] == "L", 1.0, -1.0) * (w["contra"] - w["ipsi"])
    n_one = w.loc[~w["both_sides"].astype(bool)].groupby("measure")["mouse"].nunique()
    two = w[w["both_sides"].astype(bool)]
    m = two.pivot_table(index=["measure", "mouse"], columns="side", values="right_minus_left").dropna()
    m = m.rename(columns={"L": "right_minus_left_at_left_site", "R": "right_minus_left_at_right_site"})
    m["spout_term"] = (m.iloc[:, 0] + m.iloc[:, 1]) / 2
    m["contra_term"] = (m.iloc[:, 0] - m.iloc[:, 1]) / 2
    m = m.reset_index()
    out = []
    for name, g in m.groupby("measure"):
        a, b = g["right_minus_left_at_left_site"], g["right_minus_left_at_right_site"]
        n1 = int(n_one.get(name, 0))
        sd_s = float(g["spout_term"].std(ddof=1))
        out.append(dict(region=region, measure=name, mice=len(g), r_sites_across_mice=float(np.corrcoef(a, b)[0, 1]),
                        mice_same_sign=int((np.sign(a) == np.sign(b)).sum()),
                        spout_mean=float(g["spout_term"].mean()), spout_sd=sd_s,
                        spout_min=float(g["spout_term"].min()), spout_max=float(g["spout_term"].max()),
                        contra_mean=float(g["contra_term"].mean()), contra_sd=float(g["contra_term"].std(ddof=1)),
                        contra_mice_positive=int((g["contra_term"] > 0).sum()), one_site_mice=n1,
                        se_one_site_under_spout=sd_s / np.sqrt(n1) if n1 else np.nan))
    return m, pd.DataFrame(out)


# --------------------------------------------------------------------------------------
# T4 what the tail is
# --------------------------------------------------------------------------------------
def _exp2(t, a1, t1, a2, t2):
    return a1 * np.exp(-t / t1) + a2 * np.exp(-t / t2)


def _exp1(t, a, ta):
    return a * np.exp(-t / ta)


def tail_summary(T: dict, d: pd.DataFrame, s: Settings, cue_peak: float = np.nan, reward_peak: float = np.nan,
                 region: str = "latNAcc") -> dict:
    """T4. (1) Exponentials on the mouse-mean reward kernel (two: the WIP's; one beside) next to stage 6's
    per-mouse fits (median, IQR); the part licks as events take over (stage 6 section 7). (2) The tail
    read out at each trial's pre-cue window for 1, 3, 5 rewards ``stack_iti_s`` apart, then omissions.
    (3) The spread of the held-out tail at the go cue (``s5_ok`` rows) against the phasic peaks (T2's
    mid-Q cue peak and T5's rewarded outcome peak)."""
    from scipy.optimize import curve_fit
    k = T["impulse_kernels"]
    k = k[(k["model"] == "fir") & (k["region"] == region)]
    H = {t: k[k["type"] == t].pivot_table(index="subject", columns="lag", values="h") for t in "RUN"}
    lagk = H["R"].columns.to_numpy(float)
    mR, seR, nR = st.mean_sem(H["R"].to_numpy(float))
    mU = np.nanmean(H["U"].to_numpy(float), 0)
    p, _ = curve_fit(_exp2, lagk, mR, p0=s.exp2_p0, bounds=(list(s.exp2_lower), list(s.exp2_upper)))
    p0_1 = list(s.exp1_p0) if s.exp1_p0 is not None else [mR[0] * 2, s.exp1_tau_p0]
    p1, _ = curve_fit(_exp1, lagk, mR, p0=p0_1, bounds=(list(s.exp1_lower), list(s.exp1_upper)))
    ta = T["impulse_taus"]
    ta = ta[ta.region == region]
    fit_rows = [dict(fit="two exponentials, mouse-mean kernel (WIP)", a_fast=p[0], tau_fast=p[1], a_slow=p[2],
                     tau_slow=p[3], mice=int(np.nanmax(nR))),
                dict(fit="one exponential, mouse-mean kernel", a_fast=p1[0], tau_fast=p1[1], mice=int(np.nanmax(nR)))]
    for c, lab in (("kernel_R_exp1_tau", "one exponential on each mouse's kernel (stage 6), median [IQR]"),
                   ("kernel_R_exp2_tau1", "two exponentials on each mouse's kernel, fast tau, median [IQR]"),
                   ("kernel_R_exp2_tau2", "two exponentials on each mouse's kernel, slow tau, median [IQR]"),
                   ("exp1_tau", "one-exponential impulse model fitted to the data (stage 6 exp1), median [IQR]"),
                   ("exp2_tau1", "two-exponential impulse model fitted to the data (stage 6 exp2), fast tau"),
                   ("exp2_tau2", "two-exponential impulse model fitted to the data (stage 6 exp2), slow tau")):
        v = ta[c].dropna()
        fit_rows.append(dict(fit=lab, tau_fast=v.median(), q25=v.quantile(.25), q75=v.quantile(.75), mice=len(v)))
    ev = T["ev_kernels_per_mouse"]
    ev = ev[(ev["subset"] == "all sessions") & (ev["type"] == "R")]
    base = ev[ev["model"] == "base"].pivot_table(index="subject", columns="lag", values="h").mean().reindex(lagk)
    lick = ev[ev["model"] == "+lick"].pivot_table(index="subject", columns="lag", values="h").mean().reindex(lagk)
    kern = pd.DataFrame(dict(lag=lagk, R_mean=mR, R_sem=seR, U_mean=mU, base_ev=base.to_numpy(),
                             lick_ev=lick.to_numpy(), exp2=_exp2(lagk, *p), exp1=_exp1(lagk, *p1)))
    hR0 = lambda L: np.interp(np.maximum(L, s.knots[0]), lagk, mR, right=0)
    hU0 = lambda L: np.interp(np.maximum(L, s.knots[0]), lagk, mU, right=0)
    stack = []
    iti = s.stack_iti_s
    for nrew in s.stack_n_rewards:
        for j in range(1, s.stack_trials + 1):
            Tj = j * iti - s.stack_cue_to_outcome_s - s.ref_before_cue_s
            y = sum((hR0 if i < nrew else hU0)(Tj - i * iti) for i in range(j)
                    if (j * iti - s.stack_cue_to_outcome_s) - i * iti > s.cutoff_before_cue_s)
            stack.append(dict(n_rewards=nrew, trial=j, tail=float(y)))
    v = d[(d.region == region)]["tail_cue"].to_numpy(float)
    pct = np.percentile(v, list(s.tail_pct))
    spread = pd.DataFrame([dict(what=f"held-out tail at the go cue, p{q:g}", value=x) for q, x in zip(s.tail_pct, pct)]
                          + [dict(what="held-out tail, trials", value=len(v)),
                             dict(what="DA go-cue peak, mid-Q tercile (T2)", value=cue_peak),
                             dict(what="DA outcome peak, rewarded (T5)", value=reward_peak),
                             dict(what="tail p5-p95 range / cue peak", value=(pct[-1] - pct[0]) / cue_peak)])
    return dict(t4_fits=pd.DataFrame(fit_rows), t4_kernel=kern, t4_stack=pd.DataFrame(stack), t4_spread=spread)


# --------------------------------------------------------------------------------------
# T6 the example session
# --------------------------------------------------------------------------------------
def example_session(d: pd.DataFrame, s: Settings, region: str = "latNAcc") -> pd.DataFrame:
    """Candidates and the pick: DA site x sessions with >= ``example_min_trials`` rows and Q_chosen SD >=
    ``example_min_q_sd``, ranked by within-session r(pre, held-out tail); the pick is at
    ``example_quantile`` of that ranking."""
    g = d[d["region"] == region]
    r = g.groupby(["session", "signal", "subject"]).apply(lambda x: pd.Series(dict(
        r=np.corrcoef(x["pre"], x["tail_cue"])[0, 1], n=len(x), qsd=x["Q_chosen"].std())),
        include_groups=False).reset_index()
    r = r[(r["n"] >= s.example_min_trials) & (r["qsd"] >= s.example_min_q_sd)].sort_values("r").reset_index(drop=True)
    r["pick"] = False
    r.loc[int(s.example_quantile * (len(r) - 1)), "pick"] = True
    return r


# --------------------------------------------------------------------------------------
# T7 the tail's gain in the post-outcome level, and the tail's reliability
# --------------------------------------------------------------------------------------
GAIN_SIGNAL = {"latNAcc": "DA", "PL": "NE", "ME": "ME"}


def gain_rows(s5: pd.DataFrame, s: Settings, counts: list) -> pd.DataFrame:
    """Section 5's rows with every covariate (``s5_ok``) and the post level, the level before the outcome, the
    held-out tail at the outcome + 1 s (``tail_win``) and the pre-cue level finite (stage 4's omission-floor rows)."""
    x = s5[s5["region"].isin(s.gain_regions)]
    _counts_row(counts, "T7", "section 5 rows of DA, NE, ME (stage 4's rows)", x)
    x = x[x["s5_ok"].fillna(False).astype(bool)]
    _counts_row(counts, "T7", "  s5_ok (every section 5 covariate)", x)
    x = x.dropna(subset=["preout", "tail_win", "pre", s.gain_response]).copy()
    _counts_row(counts, "T7", "  post level, level before the outcome, tail and pre-cue level finite", x)
    for reg in s.gain_regions:
        for rw in (True, False):
            _counts_row(counts, "T7", f"    {GAIN_SIGNAL[reg]} {'rewarded' if rw else 'unrewarded'}",
                        x[(x.region == reg) & (x.rewarded == rw)])
    x["subject"] = x["subject"].astype(str)
    return x


def tail_gain(T: dict, s: Settings) -> dict:
    """T7. RPE slope of the post-outcome level (mean 0-2 s) with the starting level subtracted at fixed gains k
    (post - k x start ~ 1 + RPE + trial_frac) and with the start as a covariate (its coefficient = the fitted
    gain), per site x session x outcome (>= ``gain_min_fit_trials`` rows), session -> site -> mouse, Wilcoxon over
    mice (the fitted gain against 1). Starts: the held-out tail at the outcome + 1 s and the measured pre-cue level.
    k = 0 is the raw slope, k = 1 section 5(c)'s subtraction. Also the gain at which each mouse's tail-subtracted
    slope crosses 0. The same model as stage 4's omission floor (``floor_gain``), on the same rows."""
    counts = []
    x = gain_rows(T["s5_rows"], s, counts)
    per, tests, k0 = [], [], []
    for (reg, rw), g0 in x.groupby(["region", "rewarded"]):
        sig, oc = GAIN_SIGNAL[reg], "rewarded" if rw else "unrewarded"
        fits = []
        for (m, site, ses), g in g0.groupby(["subject", "site", "ses_idx"]):
            if len(g) < s.gain_min_fit_trials:
                continue
            y = g[s.gain_response].to_numpy(float)
            base = np.column_stack([np.ones(len(g)), g[s.gain_expectation].to_numpy(float),
                                    g["trial_frac"].to_numpy(float)])
            r = dict(subject=m, site=site, ses_idx=ses)
            for start, col in (("tail", "tail_win"), ("precue", "pre")):
                v = g[col].to_numpy(float)
                for k in s.gain_ks:
                    r[f"{start}|k={k:g}"] = np.linalg.lstsq(base, y - k * v, rcond=None)[0][1]
                b = np.linalg.lstsq(np.column_stack([base, v]), y, rcond=None)[0]
                r[f"{start}|covariate"], r[f"{start}|fitted gain"] = b[1], b[3]
            fits.append(r)
        S = pd.DataFrame(fits)
        vc = [c for c in S.columns if c not in ("subject", "site", "ses_idx")]
        M = S.groupby(["subject", "site"])[vc].mean().groupby("subject").mean()
        for c in vc:
            start, term = c.split("|")
            ref = 1.0 if term == "fitted gain" else 0.0
            v = M[c].dropna()
            per += [dict(signal=sig, outcome=oc, start=start, term=term, subject=m, value=val) for m, val in v.items()]
            _, p, n = st.wilcoxon_animals(v.to_numpy() - ref)
            tests.append(dict(signal=sig, outcome=oc, start=start, term=term, fits=len(S), mean=float(v.mean()),
                              mice=n, mice_above=int((v > ref).sum()), against=ref, p=p))
        a, b = M["tail|k=0"], M["tail|k=1"]
        kk = -a / (b - a)
        k0.append(dict(signal=sig, outcome=oc, k_zero_median=float(kk.median()), k_zero_min=float(kk.min()),
                       k_zero_max=float(kk.max()), mice_below_1=int((kk < 1).sum()), mice=len(kk)))
    return dict(t7_gain=pd.DataFrame(tests), t7_gain_mouse=pd.DataFrame(per), t7_gain_k0=pd.DataFrame(k0),
                t7_counts=pd.DataFrame(counts))


def _reliability_mouse(d, g5, data_dir, s, rng_split, reg, m):
    """One mouse: impulse kernels on the full training folds and on random halves of them; held-out tails of
    its section 5 rows at the outcome + ``outcome_centre_s``."""
    d = d.sort_values(["session", "site", "trial"]).reset_index(drop=True)
    sessions = d.session.unique()
    ev, X = {}, np.zeros((len(d), 3 * len(s.knots)))
    for ses in sessions:
        raw = pd.read_parquet(os.path.join(data_dir, ses.split("_")[0], ses, "df_trials.parquet"))
        trial, cue, ev_t, ev_c = outcome_events(raw, s.event_rule)
        rs = raw.sort_values("trial").reset_index(drop=True)
        outc = np.where((rs.animal_response < 2).to_numpy(), rs.reward_outcome_time_in_session.to_numpy(float), np.nan)
        ev[ses] = (trial, cue, ev_t, ev_c, outc)
        Xs = ib.event_tent_sums(cue - s.ref_before_cue_s, cue - s.cutoff_before_cue_s, ev_t, ev_c, s.knots, s.lmax, 3)
        ix = np.where(d.session.to_numpy() == ses)[0]
        pos = pd.Series(np.arange(len(trial)), index=trial).reindex(d.trial.to_numpy()[ix]).to_numpy().astype(int)
        X[ix] = Xs[pos]
    codes, uniq = pd.factorize(d.site + "|" + d.session)
    ng = len(uniq)
    A = np.column_stack([ib.demean(X, codes, ng), ib.demean(d.trial.to_numpy(float), codes, ng)[:, 0]])
    y = ib.demean(d.obs.to_numpy(float), codes, ng)[:, 0]
    fold_of = dict(zip(sessions, np.random.default_rng(0).permutation(len(sessions)) % s.nfold))
    in5 = set(g5.ses_idx)
    dses = d.session.to_numpy()
    out = []
    for f in range(s.nfold):
        tr_s = [x for x in sessions if fold_of[x] != f]
        te_s = [x for x in sessions if fold_of[x] == f and x in in5]
        if not te_s:
            continue
        tr = np.isin(dses, tr_s)
        kfull = ib.lsq(A[tr], y[tr])[:-1]
        halves = []
        for _ in range(s.reliability_splits):
            perm = rng_split.permutation(len(tr_s))
            ia = np.isin(dses, list(np.array(tr_s)[perm[: len(tr_s) // 2]]))
            ibb = tr & ~ia
            halves.append((ib.lsq(A[ia], y[ia])[:-1], ib.lsq(A[ibb], y[ibb])[:-1]))
        for ses in te_s:
            trial, cue, ev_t, ev_c, outc = ev[ses]
            gg = g5[g5.ses_idx == ses]
            Xo = ib.event_tent_sums(outc + s.outcome_centre_s, cue - s.cutoff_before_cue_s, ev_t, ev_c, s.knots,
                                    s.lmax, 3)
            pos = pd.Series(np.arange(len(trial)), index=trial).reindex(gg.trial.to_numpy()).to_numpy().astype(int)
            Xg = Xo[pos]
            t = pd.DataFrame(dict(region=reg, subject=str(m), ses_idx=ses, site=gg.site.to_numpy(),
                                  trial=gg.trial.to_numpy(), tail_stored=gg.tail_win.to_numpy(), tail_rebuilt=Xg @ kfull))
            for r, (ka, kb) in enumerate(halves):
                t[f"A{r}"], t[f"B{r}"] = Xg @ ka, Xg @ kb
            out.append(t)
    return out


def tail_reliability(T: dict, data_dir: str, s: Settings) -> dict:
    """T7. Split-half reliability of the held-out tail at the outcome + ``outcome_centre_s`` and the RPE slope
    corrected for its noise (DA by default). Stage 6's impulse model (tent kernels of the lags to the go cue - 0.5 s,
    events before the go cue - 1 s, per mouse, demeaned within site x session with a trial trend, ridge least
    squares) on every impulse row; for each of stage 6's 5 folds by session the training sessions are split at
    random into two halves ``reliability_splits`` times, a kernel is fitted on each half (and on the full training
    set: the stored tail, as a check), and each predicts the held-out sessions' section 5 rows at the outcome + 1 s.
    Reliability per mouse: r of the two half-tails within site x session (mean over splits), Spearman-Brown to full
    length. Then per mouse x outcome a pooled fit with site x session fixed effects, post ~ RPE + trial_frac + tail,
    with the tail's within-session variance reduced by (1 - Spearman-Brown reliability) (errors in variables);
    uncorrected beside it."""
    ip = T["impulse_preds"]
    s5 = T["s5_rows"]
    s5 = s5[s5["s5_ok"].fillna(False).astype(bool)].copy()
    s5["subject"] = s5["subject"].astype(str)
    rng_split = np.random.default_rng(s.reliability_seed)
    tails = []
    for reg in s.reliability_regions:
        g5_all = s5[s5.region == reg]
        for m, d in ip[ip.region == reg].groupby("subject"):
            tails += _reliability_mouse(d, g5_all[g5_all.subject == str(m)], data_dir, s, rng_split, reg, m)
    TT = pd.concat(tails, ignore_index=True)
    ok = TT.tail_stored.notna() & TT.tail_rebuilt.notna()
    check = pd.DataFrame([dict(what="tail_win rebuilt (full training folds) vs stored", rows=int(ok.sum()),
                               max_abs_diff=float(np.abs(TT.tail_stored[ok] - TT.tail_rebuilt[ok]).max()))])
    TT["ss"] = TT.site + "|" + TT.ses_idx
    rel = []
    for (reg, m), g in TT.groupby(["region", "subject"]):
        for r in range(s.reliability_splits):
            a, b = g[f"A{r}"].to_numpy(), g[f"B{r}"].to_numpy()
            aw = a - g.groupby("ss")[f"A{r}"].transform("mean").to_numpy()
            bw = b - g.groupby("ss")[f"B{r}"].transform("mean").to_numpy()
            rr, rw = np.corrcoef(a, b)[0, 1], np.corrcoef(aw, bw)[0, 1]
            rel.append(dict(region=reg, subject=m, split=r, r_raw=rr, r_within=rw, sb_raw=2 * rr / (1 + rr),
                            sb_within=2 * rw / (1 + rw)))
    REL = pd.DataFrame(rel).groupby(["region", "subject"])[["r_raw", "r_within", "sb_raw", "sb_within"]].mean()
    REL = REL.reset_index()
    dis = []
    for reg in s.reliability_regions:
        x = s5[s5.region == reg].dropna(subset=["rewarded", s.gain_expectation, "trial_frac", s.gain_response, "tail_win"])
        lam_of = REL[REL.region == reg].set_index("subject")["sb_within"]
        for (rw, m), g in x.groupby(["rewarded", "subject"]):
            Xv = g[[s.gain_expectation, "trial_frac", "tail_win"]].to_numpy(float)
            yv = g[s.gain_response].to_numpy(float)
            codes, _ = pd.factorize(g.site + "|" + g.ses_idx)
            ng = codes.max() + 1
            Xd, yd = ib.demean(Xv, codes, ng), ib.demean(yv, codes, ng)[:, 0]
            Sxx, sxy = Xd.T @ Xd / len(yd), Xd.T @ yd / len(yd)
            r = dict(region=reg, signal=GAIN_SIGNAL[reg], outcome="rewarded" if rw else "unrewarded", subject=m,
                     rows=len(g), reliability=float(lam_of.get(m, np.nan)))
            for lab, lam in (("uncorrected", 1.0), ("corrected", r["reliability"])):
                S2 = Sxx.copy()
                S2[2, 2] -= (1 - lam) * Sxx[2, 2]
                b = np.linalg.solve(S2, sxy)
                r[f"{lab}_rpe"], r[f"{lab}_tail_gain"] = b[0], b[2]
            dis.append(r)
    DIS = pd.DataFrame(dis)
    summ = []
    for (reg, oc), g in DIS.groupby(["region", "outcome"]):
        for c, ref in (("uncorrected_rpe", 0.0), ("corrected_rpe", 0.0), ("uncorrected_tail_gain", 1.0),
                       ("corrected_tail_gain", 1.0)):
            v = g[c].dropna()
            _, p, n = st.wilcoxon_animals(v.to_numpy() - ref)
            summ.append(dict(signal=GAIN_SIGNAL[reg], outcome=oc, what=c, mean=float(v.mean()), mice=n,
                             mice_above=int((v > ref).sum()), against=ref, p=p, rows=int(g.rows.sum())))
    for reg, g in REL.groupby("region"):
        for c in ("r_raw", "r_within", "sb_raw", "sb_within"):
            summ.append(dict(signal=GAIN_SIGNAL[reg], outcome="all", what=f"reliability {c}", mean=g[c].mean(),
                             mice=len(g)))
    return dict(t7_reliability_mouse=REL, t7_disattenuated_mouse=DIS, t7_reliability_summary=pd.DataFrame(summ),
                t7_reliability_check=check)


# --------------------------------------------------------------------------------------
# T10 is the reward tail movement? (I-10, 2026-12-17). Three tests that use the places where reward and movement come
# apart: A the tail on still trials, B dose within rewarded trials, C (primary) the DA that movement predicts when its
# weights are fitted without reward, applied to all movement. Raw first: R0 distributions, R1 traces.
# --------------------------------------------------------------------------------------
def _t10_group_label(a: int, b: int) -> str:
    if a == b:
        return f"no reward, {a} licks"
    return f"no reward, {a}+ licks" if b >= 1000 else f"no reward, {a}-{b} licks"


def _t10_session_job(args):
    """One session: the previous-trial movement measures of every trial (keyed by the next trial), the C designs at
    every go cue (outcome tent sums ``R``; lag bins of licks and mean ME, all (``MA``) and reward-free (``MF``), and
    their circular shifts), the no-reward flags, and R1's outcome-aligned session means."""
    from shared import movement_kernel as mk
    ses, raw_path, rec, s, shifts = args
    raw = pd.read_parquet(raw_path)
    trial, cue, ev_t, ev_c = outcome_events(raw, s.event_rule)
    ref, cut = cue - s.ref_before_cue_s, cue - s.cutoff_before_cue_s
    rew_t = ev_t[(ev_c == 0) & np.isfinite(ev_t)]
    t0, fs, n = rec["t0"], rec["fs"], rec["n"]
    me = np.asarray(rec["me"], float)
    f = s4.trial_flags(rec["trials"])
    lk = s4.kept_licks(rec["licks"], rec["trials"], s.lick_refractory_s)   # the one lick rule (review L-1)
    edges = list(s.tm_lag_edges)
    grid = t0 + np.arange(n) / fs
    # ---- C designs ----
    LA, MA = tmv.lag_design(cue, lk, me, t0, fs, edges)
    free_l, free_m = (tmv.reward_free(lk, rew_t, s.tm_free_after_reward_s),
                      tmv.reward_free(grid, rew_t, s.tm_free_after_reward_s))
    LF, MF = tmv.lag_design(cue, lk, me, t0, fs, edges, free_l, free_m)
    nrw = np.column_stack([tmv.window_counts(rew_t, cue - w, cue) == 0 for w in s.tm_c2_no_reward_s]).astype(float)
    out = dict(session=ses, trial=trial, go_cue=cue,
               R=ib.event_tent_sums(ref, cut, ev_t, ev_c, s.knots, s.lmax, 3),
               MA=np.hstack([LA, MA]), MF=np.hstack([LF, MF]), MA_L=LA, MA_M=MA, NR=nrw,
               n_licks=len(lk), n_free_licks=int(free_l.sum()),
               me_free_share=float(np.mean(free_m[fsn.n_lead(rec):])))     # over the stored span (2026-12-21)
    # fix round: "no reward" counted on earned rewards only (responded, rewarded outcome times; extra / auto-water
    # rewards not counted), the checker's rule for its far-from-reward fits. ``earned``, not ``rewarded``: since H-1
    # ``rewarded`` is water delivered and would count a responded auto-water trial (H-1 follow-up, rerun 2)
    earned_t = f.loc[f["responded"] & f["earned"], "outcome"].to_numpy(float)
    out["NRE"] = np.column_stack([tmv.window_counts(earned_t, cue - w, cue) == 0
                                  for w in s.tm_c2_no_reward_s]).astype(float)
    # R1 probe: outcome tent sums at outcome + tm_r1_probe_s from events before the trial's own outcome
    fo = f.set_index("trial")["outcome"].reindex(trial).to_numpy(float)
    out["R_probe"] = ib.event_tent_sums(fo + s.tm_r1_probe_s, fo, ev_t, ev_c, s.knots, s.lmax, 3)
    # the shift control wraps within the stored span (2026-12-21: the grid's lead before the stored photometry is not
    # data; it keeps its measured ME, so the first trials' lag bins read the same ME as the unshifted design)
    k_lead = fsn.n_lead(rec)
    length = (n - k_lead) / fs
    for sd in s.tm_shift_seeds:
        sh = shifts[sd]
        lk_s = np.sort(tmv.shift_times(lk, sh, t0 + k_lead / fs, length))
        me_s = fsn.roll_stored(me, int(round(sh * fs)), rec)
        la, ma = tmv.lag_design(cue, lk_s, me_s, t0, fs, edges)
        lf, mf = tmv.lag_design(cue, lk_s, me_s, t0, fs, edges, tmv.reward_free(lk_s, rew_t, s.tm_free_after_reward_s),
                                free_m)
        out[f"MA{sd}"] = np.hstack([la, ma])
        out[f"MF{sd}"] = np.hstack([lf, mf])
    # ---- the previous trial's movement, keyed by the next trial ----
    r = f[f["responded"]]
    o, ch, nc = r["outcome"].to_numpy(float), r["choice_time"].to_numpy(float), r["next_cue"].to_numpy(float)
    post_end = np.minimum(o + s.tm_post_s, nc)
    pm = dict(session=ses, trial=r["trial"].to_numpy() + 1, prev_outcome=o, next_cue=nc,
              lick_post=tmv.window_counts(lk, ch + s.tm_choice_guard_s, post_end),
              last_lick=tmv.window_last(lk, ch - 2e-3, nc) - o,
              late_licks=tmv.window_counts(lk, o + s.tm_post_s, nc),
              licks_pre1=tmv.window_counts(lk, nc - 1.0, nc),
              me_post=tmv.window_means(me, t0, fs, o, post_end),
              me_pre1=tmv.window_means(me, t0, fs, nc - 1.0, nc))
    for w in (s.tm_still_me_s,) + tuple(s.tm_still_me_alt_s):
        pm[f"me_pre{w:g}"] = tmv.window_means(me, t0, fs, nc - w, nc)
    out["prev"] = pd.DataFrame(pm)
    # ---- R1: outcome-aligned session means, kept responded trials, unrewarded by post-outcome licks ----
    lags = s.lags("tm_r1_lags")
    k = f[f["kept"] & f["responded"]]
    o_k, nc_k = k["outcome"].to_numpy(float), k["next_cue"].to_numpy(float)
    nl = tmv.window_counts(lk, k["choice_time"].to_numpy(float) + s.tm_choice_guard_s,
                           np.minimum(o_k + s.tm_post_s, nc_k))
    grp = np.full(len(k), "", object)
    rw = k["rewarded"].to_numpy(bool)
    grp[rw] = "rewarded"
    for a, b in s.tm_r1_lick_groups:
        grp[~rw & (nl >= a) & (nl <= b)] = _t10_group_label(a, b)
    sigs = [("lick", f"{rec['subject']}|lick", mk.lick_rate(rec, s.lick_refractory_s, keep_choice=True)[0]),
            ("ME", f"{rec['subject']}|ME", me)]
    for key, z in rec["z"].items():
        reg = cfg.region_of(key)
        if reg in s.tm_regions:
            sigs.append((reg, cfg.site_id(rec["subject"], key), np.asarray(z, float)))
    tr = []
    for var, site, x in sigs:
        for g in np.unique(grp[grp != ""]):
            sel = grp == g
            M = s4.peri(x, t0, fs, o_k[sel], nc_k[sel], lags)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                tr.append(dict(subject=str(rec["subject"]), session=ses, site=site, var=var, group=g, n=int(sel.sum()),
                               mean=np.nanmean(M, 0), n_at=np.isfinite(M).sum(0)))
    out["r1"] = tr
    # fix round: R1 per trial (window means cut at the next go cue), previous outcome, value and position
    fa = f.reset_index(drop=True)
    prev_cat = np.where(fa["responded"].shift(1, fill_value=False) & fa["rewarded"].shift(1, fill_value=False), "rewarded",
                        np.where(fa["responded"].shift(1, fill_value=False), "unrewarded",
                                 np.where(fa["auto_water_no_response"].shift(1, fill_value=False),
                                          "auto water, no response", "no response")))   # review CHK2-2
    prev_cat[0] = "none"
    pc = pd.Series(prev_cat, index=fa["trial"]).reindex(k["trial"]).to_numpy()
    a, b = s.tm_r1_adj_window
    end = np.minimum(o_k + b, nc_k)
    ok = (end - (o_k + a)) >= s.tm_r1_adj_min_s
    la_, lb_ = s.tm_r1_match_window
    mend = np.minimum(o_k + lb_, nc_k)
    base = dict(session=ses, subject=str(rec["subject"]), trial=k["trial"].to_numpy(), group=grp, prev=pc,
                Q_chosen=k["Q_chosen"].to_numpy(float), position=k["trial"].to_numpy(float) / max(len(f), 1),
                lick_rate_match=tmv.window_counts(lk, o_k + la_, mend) / np.maximum(mend - (o_k + la_), 1e-9),
                me_match=tmv.window_means(me, t0, fs, o_k + la_, mend), window_ok=ok)
    rows1 = []
    for var, site, x in sigs:
        if var in ("lick", "ME"):
            continue
        rows1.append(pd.DataFrame(dict(base, region=var, site=site, value=tmv.window_means(x, t0, fs, o_k + a, end))))
    out["r1_trials"] = pd.concat(rows1, ignore_index=True) if rows1 else pd.DataFrame()
    return out


def _t10_designs(sessions, records, data_dir, s: Settings, n_jobs: int):
    """:func:`_t10_session_job` over sessions; shifts: one uniform draw per session (sorted) and seed."""
    order = sorted(sessions)
    shifts = {sd: dict(zip(order, np.random.default_rng(sd).uniform(*s.tm_shift_range_s, len(order))))
              for sd in s.tm_shift_seeds}
    jobs = []
    for ses in order:
        rec = records[ses]
        slim = {k: rec.get(k) for k in ("licks", "trials", "me", "z", "t0", "fs", "n", "subject")}
        jobs.append((ses, os.path.join(data_dir, ses.split("_")[0], ses, "df_trials.parquet"), slim, s,
                     {sd: shifts[sd][ses] for sd in s.tm_shift_seeds}))
    if n_jobs > 1:
        from concurrent.futures import ProcessPoolExecutor
        with ProcessPoolExecutor(n_jobs) as ex:
            res = list(ex.map(_t10_session_job, jobs, chunksize=2))
    else:
        res = [_t10_session_job(j) for j in jobs]
    return {r["session"]: r for r in res}


def t10_tail_rows(site_trials: pd.DataFrame, trials4: pd.DataFrame, s: Settings, counts: list) -> pd.DataFrame:
    """Stage 6's last-outcome tail rows (``precue_state.tail_rows`` without the response size): included site-trials of
    ``tm_regions`` whose previous trial was responded; ``dt1`` = go cue - previous outcome, ``R`` = previous trial
    rewarded."""
    d = site_trials
    _counts_row(counts, "T10", "site-trials in stage 6's site_trials", d)
    d = d[d["include"] & d["region"].isin(s.tm_regions)].copy()
    _counts_row(counts, "T10", f"  included (fip_19 rule), {', '.join(SIGNAME[r] for r in s.tm_regions)}", d)
    t = trials4[["ses_idx", "trial", "go_cue", "outcome", "responded", "rewarded"]].sort_values(["ses_idx", "trial"])
    g = t.groupby("ses_idx")
    t["out1"] = g["outcome"].shift(1)
    t["resp1"] = g["responded"].shift(1).astype(float)
    t["rew1"] = g["rewarded"].shift(1).astype(float)
    d = d.merge(t[["ses_idx", "trial", "go_cue", "out1", "resp1", "rew1"]], left_on=["session", "trial"],
                right_on=["ses_idx", "trial"])
    d["dt1"] = d["go_cue"] - d["out1"]
    d = d[(d["resp1"] == 1) & np.isfinite(d["dt1"]) & np.isfinite(d["pre"])].copy()
    _counts_row(counts, "T10", "  previous trial responded, finite pre-cue level and dt1 (stage 6's tail rows)", d)
    d["R"] = (d["rew1"] == 1).astype(float)
    return d.reset_index(drop=True)


def _t10_bin(dt, bins):
    lab = [f"{a:g}-{b:g} s" for a, b in zip(bins[:-1], bins[1:])]
    return pd.cut(dt, list(bins), labels=lab).astype(object)


def t10_tail_mouse(d: pd.DataFrame, col: str, bins, s: Settings, by: Sequence[str] = (),
                   ref: Optional[pd.DataFrame] = None) -> pd.DataFrame:
    """Per region x bin x mouse (x ``by``): mean of ``col`` after a reward (``R == 1``) minus after no reward
    (``R == 0``), trials pooled per mouse (stage 6's ``fig1_raw``), each cell >= ``tm_min_cell`` trials. ``ref``:
    the after-no-reward cells come from these rows (B's thirds) instead of ``d``'s."""
    by = list(by)

    def cells(x, keys):
        x = x.assign(tbin=_t10_bin(x["dt1"], bins)).dropna(subset=["tbin", col])
        c = x.groupby(["region", "tbin", "subject"] + keys, observed=True)[col].agg(["mean", "size"]).reset_index()
        return c[c["size"] >= s.tm_min_cell]
    a = cells(d[d["R"] == 1], by)
    r = ref if ref is not None else d
    b = cells(r[r["R"] == 0], [])
    m = a.merge(b, on=["region", "tbin", "subject"], suffixes=("_rew", "_unrew"))
    m["diff"] = m["mean_rew"] - m["mean_unrew"]
    return m.rename(columns={"size_rew": "n_rew", "size_unrew": "n_unrew"})


def _t10_add_overall(m: pd.DataFrame, s: Settings, keys: Sequence[str] = ()) -> pd.DataFrame:
    """Append the overall bin: per mouse the mean of the ``tm_bins`` values inside ``tm_overall`` (all needed)."""
    lo, hi = s.tm_overall
    inside = [f"{a:g}-{b:g} s" for a, b in zip(s.tm_bins[:-1], s.tm_bins[1:]) if a >= lo and b <= hi]
    x = m[m["tbin"].isin(inside)]
    keys = ["region", "subject"] + list(keys)
    cols = [c for c in m.columns if c not in keys + ["tbin"] and pd.api.types.is_numeric_dtype(m[c])]
    g = x.groupby(keys)
    o = g[cols].mean()
    o = o[g.size() == len(inside)].reset_index()
    o["tbin"] = f"{lo:g}-{hi:g} s"
    return pd.concat([m, o], ignore_index=True)


def _t10_summary(m: pd.DataFrame, col: str = "diff", keys: Sequence[str] = ()) -> pd.DataFrame:
    rows = []
    for k, g in m.groupby(["region", "tbin"] + list(keys), sort=False):
        r = dict(zip(["region", "tbin"] + list(keys), k))
        r["signal"] = SIGNAME[r["region"]]
        v = g[col].dropna()
        r.update(mean=v.mean(), sem=v.sem(), mice=len(v), mice_pos=int((v > 0).sum()), p=_wilc(v),
                 n_rew=int(g["n_rew"].sum()), n_unrew=int(g["n_unrew"].sum()))
        rows.append(r)
    return pd.DataFrame(rows)


def _t10_share(num: pd.Series, den: pd.Series, s: Settings) -> dict:
    """Share num / den: per mouse where |den| >= ``tm_share_min_obs`` (median, mean, mice), and the ratio of means
    over the mice with both."""
    j = pd.concat([num, den], axis=1, keys=["num", "den"]).dropna()
    ok = j[j["den"].abs() >= s.tm_share_min_obs]
    sh = ok["num"] / ok["den"]
    return dict(share_ratio_of_means=j["num"].mean() / j["den"].mean() if len(j) else np.nan,
                share_mouse_median=sh.median(), share_mouse_mean=sh.mean(), share_mice=len(sh), share_of_mice=len(j))


def t10_raw(tri: pd.DataFrame, s: Settings) -> dict:
    """R0: the previous trial's movement by its outcome, over the unique trials of the analysis rows."""
    meas = {"lick_post": f"licks 0-{s.tm_post_s:g} s after the outcome (choice lick not counted)",
            "last_lick": "s from the outcome to the last lick before the next go cue",
            "no_late_lick": f"share without a lick from {s.tm_post_s:g} s after the outcome to the go cue",
            "me_post": f"mean ME 0-{s.tm_post_s:g} s after the outcome (SD above floor)",
            f"me_pre{s.tm_still_me_s:g}": f"mean ME in the {s.tm_still_me_s:g} s before the next go cue (SD above floor)",
            "licks_pre1": "licks in the pre-cue window (1 s before the go cue)"}
    rows, hist = [], []
    x = tri.assign(no_late_lick=(tri["late_licks"] == 0).astype(float), tbin=_t10_bin(tri["dt1"], s.tm_bins))
    for c, lab in meas.items():
        for R, g in x.groupby("R"):
            pv = "reward" if R == 1 else "no reward"
            v = g[c].dropna()
            mm = g.groupby("subject")[c].mean()
            rows.append(dict(measure=c, label=lab, prev=pv, tbin="all", trials=len(v), mice=len(mm),
                             mouse_mean=mm.mean(), mouse_sem=mm.sem(),
                             **{f"p{q}": np.percentile(v, q) if len(v) else np.nan for q in (5, 25, 50, 75, 95)}))
            for tb, gb in g.groupby("tbin"):
                mb = gb.groupby("subject")[c].mean()
                rows.append(dict(measure=c, label=lab, prev=pv, tbin=tb, trials=int(gb[c].notna().sum()), mice=len(mb),
                                 mouse_mean=mb.mean(), mouse_sem=mb.sem()))
            if c != "no_late_lick":
                hi = {"lick_post": 30.5, "last_lick": 60.0, "licks_pre1": 8.5}.get(c, 8.0)
                ed = np.arange(-0.5, hi + 1e-9, 1.0) if c in ("lick_post", "licks_pre1") else np.linspace(0, hi, 61)
                h, _ = np.histogram(v.clip(upper=hi - 1e-9), ed)
                hist += [dict(measure=c, prev=pv, lo=a, hi=b, share=k / max(len(v), 1))
                         for a, b, k in zip(ed[:-1], ed[1:], h)]
    return dict(t10_r0_dist=pd.DataFrame(rows), t10_r0_hist=pd.DataFrame(hist))


def t10_r1(designs: dict, s: Settings) -> dict:
    """R1: outcome-aligned DA, NE, lick rate and ME; unrewarded trials by post-outcome licks, rewarded as reference.
    Session means -> site -> mouse; window means per mouse; differences against the 1-2-lick group."""
    lags = s.lags("tm_r1_lags")
    x = pd.DataFrame([r for v in designs.values() for r in v["r1"]])
    long, cnt = [], []
    for (var, grp), g in x.groupby(["var", "group"]):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            site = g.groupby(["subject", "site"])["mean"].apply(lambda v: np.nanmean(np.vstack(v.to_numpy()), 0))
            mouse = site.groupby("subject").apply(lambda v: np.nanmean(np.vstack(v.to_numpy()), 0))
        nat = g.drop_duplicates("session").groupby("subject")["n_at"].apply(lambda v: np.sum(np.vstack(v.to_numpy()), 0))
        for subj, tr in mouse.items():
            long.append(pd.DataFrame(dict(var=var, group=grp, subject=subj, lag=lags, value=tr, trials_at=nat[subj])))
        nk = g.drop_duplicates("session")
        cnt.append(dict(section="T10 R1", step=f"{var}, {grp} (kept, responded)", rows=len(g),
                        trials=int(nk["n"].sum()), sessions=g["session"].nunique(), sites=g["site"].nunique(),
                        mice=g["subject"].nunique()))
    L = pd.concat(long, ignore_index=True)
    win = []
    for (var, grp, subj), g in L.groupby(["var", "group", "subject"]):
        for a, b in s.tm_r1_windows:
            sel = (g["lag"] >= a) & (g["lag"] < b)
            win.append(dict(var=var, group=grp, subject=subj, window=f"{a:g}-{b:g} s", value=g.loc[sel, "value"].mean()))
    W = pd.DataFrame(win)
    ref = _t10_group_label(*s.tm_r1_lick_groups[1])
    summ = []
    for (var, w), g in W.groupby(["var", "window"]):
        p = g.pivot_table(index="subject", columns="group", values="value")
        for grp in p.columns:
            v = p[grp].dropna()
            r = dict(var=var, window=w, group=grp, mean=v.mean(), sem=v.sem(), mice=len(v))
            if grp != ref and ref in p:
                dd = (p[grp] - p[ref]).dropna()
                r.update(ref=ref, minus_ref=dd.mean(), minus_ref_sem=dd.sem(), ref_mice=len(dd),
                         ref_mice_pos=int((dd > 0).sum()), ref_p=_wilc(dd))
            summ.append(r)
    return dict(t10_r1_traces=L, t10_r1_windows=pd.DataFrame(summ), _t10_r1_counts=pd.DataFrame(cnt))


def t10_still(d: pd.DataFrame, s: Settings, counts: list) -> dict:
    """A: the tail on trials without a lick from ``tm_post_s`` after the previous outcome to the go cue and with the
    mean ME of the ``tm_still_me_s`` before the cue in the session's lowest ``tm_still_frac``; unrestricted beside it;
    each condition alone and other ME windows as sensitivity; balance of pre-cue licks and ME on the restricted rows."""
    no_late = (d["late_licks"] == 0).to_numpy()
    w0 = f"{s.tm_still_me_s:g}"
    variants = {f"both (ME {w0} s)": no_late & d[f"low_me{w0}"].to_numpy()}
    for w in s.tm_still_me_alt_s:
        variants[f"both (ME {w:g} s)"] = no_late & d[f"low_me{w:g}"].to_numpy()
    variants["no late lick only"] = no_late
    variants[f"low ME only ({w0} s)"] = d[f"low_me{w0}"].to_numpy()
    base = {"bins": _t10_add_overall(t10_tail_mouse(d, "pre", s.tm_bins, s), s),
            "fine": t10_tail_mouse(d, "pre", s.tm_fine_bins, s)}
    mouse, nrows, bal = [], [], []
    bal_cols = ["licks_pre1", "me_pre1", f"me_pre{w0}", "lick_post", "me_post"]
    for vn, mask in [("unrestricted", np.ones(len(d), bool))] + list(variants.items()):
        x = d[mask]
        if vn != "unrestricted":
            _counts_row(counts, "T10 A", f"  {vn}", x)
        for nm, b in (("bins", s.tm_bins), ("fine", s.tm_fine_bins)):
            m = t10_tail_mouse(x, "pre", b, s)
            if nm == "bins":
                m = _t10_add_overall(m, s)
            m = m.merge(base[nm][["region", "tbin", "subject", "diff"]].rename(columns={"diff": "diff_unrestricted"}),
                        on=["region", "tbin", "subject"], how="left")
            mouse.append(m.assign(variant=vn, binning=nm))
        xb = x.assign(tbin=_t10_bin(x["dt1"], s.tm_bins)).dropna(subset=["tbin"])
        for (reg, tb, R), g in xb.groupby(["region", "tbin", "R"]):
            nrows.append(dict(variant=vn, region=reg, tbin=tb, prev="reward" if R == 1 else "no reward",
                              site_trials=len(g), sessions=g["session"].nunique(), mice=g["subject"].nunique()))
        for c in bal_cols:
            bm = _t10_add_overall(t10_tail_mouse(x.assign(**{c: x[c].astype(float)}), c, s.tm_bins, s), s)
            bal.append(bm.assign(variant=vn, measure=c))
    M = pd.concat(mouse, ignore_index=True)
    summ = []
    for (vn, nm), g in M.groupby(["variant", "binning"], sort=False):
        sm = _t10_summary(g)
        for i, r in sm.iterrows():
            gg = g[(g["region"] == r["region"]) & (g["tbin"] == r["tbin"])].set_index("subject")
            sm.loc[i, "unrestricted_same_mice"] = gg["diff_unrestricted"].mean()
            for k, v in _t10_share(gg["diff"], gg["diff_unrestricted"], s).items():
                sm.loc[i, k] = v
        summ.append(sm.assign(variant=vn, binning=nm))
    B = pd.concat(bal, ignore_index=True)
    bs = []
    for (vn, c), g in B.groupby(["variant", "measure"], sort=False):
        sm = _t10_summary(g)
        mr = g.groupby(["region", "tbin"])[["mean_rew", "mean_unrew"]].mean()
        sm = sm.join(mr, on=["region", "tbin"])
        bs.append(sm.assign(variant=vn, measure=c))
    return dict(t10_a_mouse=M, t10_a_summary=pd.concat(summ, ignore_index=True), t10_a_n=pd.DataFrame(nrows),
                t10_a_balance=pd.concat(bs, ignore_index=True))


T10_DOSES = {"lick_post": "licks 0-5 s after the outcome", "last_lick": "time of the last lick before the go cue",
             "me_post": "mean ME 0-5 s after the outcome",
             "me_pre3": "mean ME in the 3 s before the go cue (concurrent; fix round)"}


def t10_dose(d: pd.DataFrame, s: Settings, counts: list) -> dict:
    """B: within previous-rewarded rows, (1) per mouse the slope of the pre-cue level on each dose (z within session),
    with time-bin and site x session fixed effects and a trial trend; (2) the tail by within-session thirds of each
    dose, against the after-no-reward cells of the same bins."""
    rew = d[d["R"] == 1].copy()
    rew = rew.assign(tbin=_t10_bin(rew["dt1"], s.tm_bins)).dropna(subset=["tbin"])
    _counts_row(counts, "T10 B", f"previous trial rewarded, {s.tm_bins[0]:g}-{s.tm_bins[-1]:g} s", rew)
    tri = rew.drop_duplicates(["session", "trial"])[["session", "trial"] + list(T10_DOSES)].copy()
    for c in T10_DOSES:
        g = tri.groupby("session")[c]
        tri[f"z_{c}"] = (tri[c] - g.transform("mean")) / g.transform("std")
        tri[f"third_{c}"] = tmv.within_thirds(tri[c].to_numpy(), tri["session"].to_numpy(), s.tm_dose_n)
    rew = rew.merge(tri.drop(columns=list(T10_DOSES)), on=["session", "trial"], how="left")
    slopes = []
    for c in T10_DOSES:
        x = rew.dropna(subset=[f"z_{c}", "pre"])
        for (reg, subj), g in x.groupby(["region", "subject"]):
            codes, uniq = pd.factorize(g["site"] + "|" + g["session"])
            dummies = pd.get_dummies(g["tbin"]).to_numpy(float)[:, 1:]
            A = ib.demean(np.column_stack([g[f"z_{c}"].to_numpy(float), g["trial"].to_numpy(float), dummies]),
                          codes, len(uniq))
            y = ib.demean(g["pre"].to_numpy(float), codes, len(uniq))[:, 0]
            b = ib.lsq(A, y)
            b0 = ib.lsq(A[:, :2], y)
            slopes.append(dict(dose=c, label=T10_DOSES[c], region=reg, subject=subj, slope=b[0], slope_no_bins=b0[0],
                               rows=len(g), sessions=g["session"].nunique(), dose_mean=g[c].mean(),
                               dose_sd_within=g.groupby("session")[c].std().mean()))
    S = pd.DataFrame(slopes)
    ss = []
    for (c, reg), g in S.groupby(["dose", "region"]):
        for col in ("slope", "slope_no_bins"):
            v = g[col]
            ss.append(dict(dose=c, label=T10_DOSES[c], region=reg, signal=SIGNAME[reg], measure=col, mean=v.mean(),
                           sem=v.sem(), mice=len(v), mice_pos=int((v > 0).sum()), p=_wilc(v), rows=int(g["rows"].sum()),
                           dose_mean=g["dose_mean"].mean(), dose_sd_within=g["dose_sd_within"].mean()))
    thirds = []
    for c in T10_DOSES:
        x = rew.dropna(subset=[f"third_{c}"]).rename(columns={f"third_{c}": "third"})
        m = t10_tail_mouse(x, "pre", s.tm_bins, s, by=["third"], ref=d)
        dv = (x.assign(tbin=_t10_bin(x["dt1"], s.tm_bins)).groupby(["region", "tbin", "subject", "third"])[c]
              .mean().rename("dose_value").reset_index())
        m = _t10_add_overall(m.merge(dv, on=["region", "tbin", "subject", "third"], how="left"), s, keys=["third"])
        thirds.append(m.assign(dose=c))
    TH = pd.concat(thirds, ignore_index=True)
    ts = []
    for (c, third), g in TH.groupby(["dose", "third"]):
        sm = _t10_summary(g)
        sm = sm.join(g.groupby(["region", "tbin"])["dose_value"].mean(), on=["region", "tbin"])
        ts.append(sm.assign(dose=c, third=third))
    hl = []
    for (c, reg, tb), g in TH.groupby(["dose", "region", "tbin"]):
        p = g.pivot_table(index="subject", columns="third", values="diff")
        if 1 in p and s.tm_dose_n in p:
            v = (p[s.tm_dose_n] - p[1]).dropna()
            hl.append(dict(dose=c, region=reg, signal=SIGNAME[reg], tbin=tb, high_minus_low=v.mean(), sem=v.sem(),
                           mice=len(v), mice_pos=int((v > 0).sum()), p=_wilc(v)))
    return dict(t10_b_slopes_mouse=S, t10_b_slopes=pd.DataFrame(ss), t10_b_thirds_mouse=TH,
                t10_b_thirds=pd.concat(ts, ignore_index=True), t10_b_high_minus_low=pd.DataFrame(hl))


def _t10_kernels(fit: dict, model: str, start: int, s: Settings, label: str) -> pd.DataFrame:
    """Movement weights of a fit (mean over its folds per mouse): lick counts and mean ME per lag bin."""
    edges = list(s.tm_lag_edges)
    nb = len(edges) - 1
    rows = []
    for (m, reg, subj), f in fit["kernels"].items():
        if m != model or not f["fold_ker"]:
            continue
        w = np.mean([k[start:start + 2 * nb] for k in f["fold_ker"].values()], 0)
        for j in range(nb):
            lag = dict(lag=f"{edges[j]:g}-{edges[j + 1]:g} s", lag_lo=edges[j], lag_hi=edges[j + 1])
            rows.append(dict(fit=label, region=reg, subject=subj, kind="lick", unit="z per lick", weight=w[j], **lag))
            rows.append(dict(fit=label, region=reg, subject=subj, kind="ME", unit="z per SD of ME (bin mean)",
                             weight=w[nb + j], **lag))
    return pd.DataFrame(rows)


def t10_transfer(T: dict, site: pd.DataFrame, d: pd.DataFrame, designs: dict, s: Settings, counts: list) -> dict:
    """C: (C1) per mouse, held-out (stage 6's 5 folds by session) pre-cue level ~ outcome tent sums (stage 6's reward
    tail terms) + lag bins of reward-free licks and ME + trend, within site x session; the movement weights applied to
    all movement give the DA movement predicts; its tail (after reward - after no reward) against the observed tail.
    (C2) movement weights fitted only on cues with no reward in the preceding ``tm_c2_no_reward_s``, no reward terms.
    Control: C1 with movement shifted circularly within session (``tm_shift_seeds``)."""
    ip = T["impulse_preds"]
    rows = ip[ip["region"].isin(s.tm_regions)][["subject", "session", "site", "trial", "region"]].merge(
        site[["session", "site", "trial", "pre"]], on=["session", "site", "trial"], how="left")
    _counts_row(counts, "T10 C", "impulse rows of DA and NE (stage 6: every site-trial with a pre-cue level)", rows)
    rows = rows[rows["session"].isin(designs) & rows["pre"].notna()].reset_index(drop=True)
    _counts_row(counts, "T10 C", "  in sessions with ME and licks in the record cache", rows)
    # review IMP-2 / M-1: rows whose movement lag bins (observed or circularly shifted) hold no ME sample are
    # removed from every C fit and prediction (until 2026-12-19 those bins were 0)
    mv_ok = np.ones(len(rows), bool)
    for key in ["MA", "MF"] + [f"{b}{sd}" for sd in s.tm_shift_seeds for b in ("MA", "MF")]:
        mv_ok &= np.isfinite(_block(designs, rows["session"].to_numpy(), rows["trial"].to_numpy(), key)).all(1)
    _counts_row(counts, "T10 C", "  movement lag bins without ME samples (removed)", rows[~mv_ok])
    rows = rows[mv_ok].reset_index(drop=True)
    _counts_row(counts, "T10 C", "  C1 fit rows", rows)
    fold_map = _fold_map(ip, s.nfold)
    nR = 3 * len(s.knots)
    nb = len(s.tm_lag_edges) - 1
    models = {"reward only": ("R",), "C1": ("R", "MF")}
    models.update({f"shift{sd}": ("R", f"MF{sd}") for sd in s.tm_shift_seeds})
    fit1 = tail_fits(rows, designs, fold_map, s, models, label="C1")
    pred = {"C1": heldout_tail(rows, designs, fit1, "C1", blocks=("MA",), part=slice(nR, None)),
            "C1, reward-free movement only": heldout_tail(rows, designs, fit1, "C1", blocks=("MF",),
                                                          part=slice(nR, None)),
            "C1, licks only": heldout_tail(rows, designs, fit1, "C1", blocks=("MA_L",), part=slice(nR, nR + nb)),
            "C1, ME only": heldout_tail(rows, designs, fit1, "C1", blocks=("MA_M",), part=slice(nR + nb, nR + 2 * nb)),
            "C1, reward terms": heldout_tail(rows, designs, fit1, "C1", blocks=("R",), part=slice(0, nR)),
            "reward-only model": heldout_tail(rows, designs, fit1, "reward only")}
    for sd in s.tm_shift_seeds:
        pred[f"shift{sd}"] = heldout_tail(rows, designs, fit1, f"shift{sd}", blocks=(f"MA{sd}",), part=slice(nR, None))
    kern = [_t10_kernels(fit1, "C1", nR, s, "C1")]
    cv = [fit1["cv"]]
    nr = _block(designs, rows["session"].to_numpy(), rows["trial"].to_numpy(), "NR")
    c2n = []
    all_n = rows.groupby(["region", "subject"]).size()
    nre = _block(designs, rows["session"].to_numpy(), rows["trial"].to_numpy(), "NRE")
    c2_specs = [(nr, j, w, f"C2 (no reward {w:g} s)", "no reward") for j, w in enumerate(s.tm_c2_no_reward_s)]
    c2_specs += [(nre, j, w, f"C2 (no earned reward {w:g} s)", "no earned reward (extra / auto-water rewards not counted)")
                 for j, w in enumerate(s.tm_c2_no_reward_s)]
    for flag, j, w, nm, what in c2_specs:
        sub = rows[flag[:, j] == 1]
        _counts_row(counts, "T10 C", f"  C2 fit rows: {what} in the {w:g} s before the go cue", sub)
        per = sub.groupby(["region", "subject"]).size().reindex(all_n.index, fill_value=0)
        c2n.append(pd.DataFrame(dict(rows=per, all_rows=all_n)).reset_index().assign(fit=nm))
        keep = per[per >= s.tm_c2_min_rows].index
        sub = sub[sub.set_index(["region", "subject"]).index.isin(keep)]
        _counts_row(counts, "T10 C", f"    mice with >= {s.tm_c2_min_rows} such rows", sub)
        f2 = tail_fits(sub, designs, fold_map, s, {nm: ("MA",)}, label=nm)
        pred[nm] = heldout_tail(rows, designs, f2, nm)
        kern.append(_t10_kernels(f2, nm, 0, s, nm))
        cv.append(f2["cv"])
    P = rows[["region", "subject", "session", "site", "trial"]].copy()
    codes, uniq = pd.factorize(P["site"] + "|" + P["session"])
    for k, v in pred.items():
        ok = np.isfinite(v)
        dm = np.full(len(v), np.nan)
        if ok.any():
            c2, u2 = pd.factorize(codes[ok])
            dm[ok] = ib.demean(v[ok], c2, len(u2))[:, 0]
        P[k] = dm
    P["pre_demeaned"] = ib.demean(rows["pre"].to_numpy(float), codes, len(uniq))[:, 0]
    # fix round: the stage's held-out reward prediction as the reward part (covariate or offset)
    hr = t10_transfer_heldout_reward(T, rows, d, designs, fold_map, s)
    extra = [c for c in hr["P"].columns if c.startswith("C1, held-out")]
    P = P.merge(hr["P"], on=["region", "subject", "session", "site", "trial"], how="left")
    kern.append(hr["kernels"])
    x = d.merge(P, on=["region", "subject", "session", "site", "trial"], how="inner").dropna(subset=["C1"])
    _counts_row(counts, "T10 C", "analysis rows with a held-out C1 prediction", x)
    mm = []
    for c in ["pre", "pre_demeaned"] + list(pred) + extra:
        m = t10_tail_mouse(x.dropna(subset=[c]), c, s.tm_bins, s)
        mm.append(_t10_add_overall(m, s).assign(quantity=c))
    M = pd.concat(mm, ignore_index=True)
    obs = M[M["quantity"] == "pre"].set_index(["region", "tbin", "subject"])["diff"]
    summ = []
    for (q, reg, tb), g in M.groupby(["quantity", "region", "tbin"], sort=False):
        v = g.set_index("subject")["diff"]
        r = dict(quantity=q, region=reg, signal=SIGNAME[reg], tbin=tb, tail_mean=v.mean(), tail_sem=v.sem(),
                 mice=len(v), mice_pos=int((v > 0).sum()), p=_wilc(v), n_rew=int(g["n_rew"].sum()),
                 n_unrew=int(g["n_unrew"].sum()))
        if q != "pre":
            o = obs.xs((reg, tb), level=["region", "tbin"]).reindex(v.index)
            r.update(_t10_share(v, o, s))
            dd = (v - o).dropna()
            r.update(pred_minus_obs=dd.mean(), pred_minus_obs_mice_pos=int((dd > 0).sum()), pred_minus_obs_p=_wilc(dd))
        summ.append(r)
    S = pd.DataFrame(summ)
    sh = S[S["quantity"].str.startswith("shift")]
    shs = (sh.groupby(["region", "tbin"], sort=False)
           .agg(tail_mean=("tail_mean", "mean"), tail_min=("tail_mean", "min"), tail_max=("tail_mean", "max"),
                share_ratio_of_means=("share_ratio_of_means", "mean"), share_min=("share_ratio_of_means", "min"),
                share_max=("share_ratio_of_means", "max"), seeds=("quantity", "size")).reset_index())
    K = pd.concat(kern, ignore_index=True)
    ks = (K.groupby(["fit", "region", "kind", "lag", "lag_lo", "unit"], sort=False)["weight"]
          .agg(mean="mean", sem="sem", mice="size", mice_pos=lambda v: int((v > 0).sum()), p=_wilc).reset_index())
    ks["signal"] = ks["region"].map(SIGNAME)
    CV = pd.concat(cv, ignore_index=True)
    cvw = CV.pivot_table(index=["region", "subject"], columns="model", values="cv_r2").reset_index()
    cvs = []
    for reg, g in cvw.groupby("region"):
        for mod in [c for c in cvw.columns if c not in ("region", "subject")]:
            v = g[mod].dropna()
            r = dict(region=reg, signal=SIGNAME[reg], model=mod, cv_r2_mean=v.mean(), cv_r2_median=v.median(),
                     mice=len(v))
            if mod != "reward only" and not mod.startswith("C2"):
                inc = (g[mod] - g["reward only"]).dropna()
                r.update(gain_over_reward_only=inc.mean(), gain_mice_pos=int((inc > 0).sum()), gain_p=_wilc(inc))
            cvs.append(r)
    # the movement inputs after a reward and after no reward (what the weights multiply), DA rows
    lagnames = [f"{a:g}-{b:g} s" for a, b in zip(s.tm_lag_edges[:-1], s.tm_lag_edges[1:])]
    xi = x[x["region"] == s.tm_regions[0]]
    MAx = _block(designs, xi["session"].to_numpy(), xi["trial"].to_numpy(), "MA")
    xi = xi.assign(**{f"L{j}": MAx[:, j] for j in range(nb)}, **{f"M{j}": MAx[:, nb + j] for j in range(nb)})
    inp = []
    for j in range(nb):
        for kind, col in (("lick", f"L{j}"), ("ME", f"M{j}")):
            m = _t10_add_overall(t10_tail_mouse(xi, col, s.tm_bins, s), s)
            for tb, g in m.groupby("tbin", sort=False):
                inp.append(dict(kind=kind, lag=lagnames[j], tbin=tb, after_reward=g["mean_rew"].mean(),
                                after_no_reward=g["mean_unrew"].mean(), diff=g["diff"].mean(), mice=len(g)))
    return dict(t10_c_mouse=M, t10_c_summary=S, t10_c_shift_summary=shs, t10_c_weights_mouse=K, t10_c_weights=ks,
                t10_c_cv_mouse=CV, t10_c_cv=pd.DataFrame(cvs), t10_c2_rows=pd.concat(c2n, ignore_index=True),
                t10_c_inputs=pd.DataFrame(inp), t10_c_reward_coef=hr["coefs"], _fit1=fit1)


def _t10_cells_w(x: pd.DataFrame, col: str, bins, s: Settings, w: Optional[str] = None) -> pd.DataFrame:
    """Per region x bin x mouse: mean of ``col`` after a reward minus the (``w``-weighted) mean after no reward; cells
    need ``tm_min_cell`` unique trials (not site-trial rows)."""
    x = x.assign(tbin=_t10_bin(x["dt1"], bins)).dropna(subset=["tbin", col])
    x = x.assign(_w=x[w].to_numpy(float) if w else 1.0, _wy=lambda z: z["_w"] * z[col])
    x = x[x["_w"] > 0].assign(_uid=lambda z: z["session"] + "|" + z["trial"].astype(str))
    g = x.groupby(["region", "tbin", "subject", "R"], observed=True)
    c = pd.DataFrame(dict(sw=g["_w"].sum(), swy=g["_wy"].sum(), rows=g.size(), trials=g["_uid"].nunique())).reset_index()
    c["mean"] = c["swy"] / c["sw"]
    c = c[(c["trials"] >= s.tm_min_cell) & (c["sw"] > 0)]
    a, b = c[c["R"] == 1], c[c["R"] == 0]
    m = a.merge(b, on=["region", "tbin", "subject"], suffixes=("_rew", "_unrew"))
    m["diff"] = m["mean_rew"] - m["mean_unrew"]
    return m.rename(columns={"trials_rew": "n_rew", "trials_unrew": "n_unrew"})[
        ["region", "tbin", "subject", "mean_rew", "mean_unrew", "n_rew", "n_unrew", "diff"]]


def _t10_match_weights(x: pd.DataFrame, me_col: str, bins, s: Settings) -> np.ndarray:
    """Weights that give the after-no-reward rows of each region x mouse x time bin the after-reward rows'
    distribution of ``me_col`` (``tm_match_bins`` quantile bins of the after-reward rows); after-reward rows 1."""
    x = x.assign(tbin=_t10_bin(x["dt1"], bins))
    w = np.zeros(len(x))
    pos = np.arange(len(x))
    for _, ix in x.groupby(["region", "subject", "tbin"]).indices.items():
        g = x.iloc[ix]
        v = g[me_col].to_numpy(float)
        r = g["R"].to_numpy() == 1
        fin = np.isfinite(v)
        if (r & fin).sum() < 2 or (~r & fin).sum() < 2:
            continue
        edges = np.quantile(v[r & fin], np.linspace(0, 1, s.tm_match_bins + 1)[1:-1])
        k = np.searchsorted(edges, v, "right")
        pr = np.bincount(k[r & fin], minlength=s.tm_match_bins) / (r & fin).sum()
        pu = np.bincount(k[~r & fin], minlength=s.tm_match_bins) / (~r & fin).sum()
        wu = np.where(pu > 0, pr / np.where(pu > 0, pu, 1), 0.0)
        ww = np.where(r, 1.0, wu[np.clip(k, 0, s.tm_match_bins - 1)])
        w[pos[ix]] = np.where(fin, ww, 0.0)
    return w


def t10_matched(d: pd.DataFrame, s: Settings, counts: list) -> dict:
    """A, matched (fix round, K3): the tail with the after-no-reward rows weighted to the after-reward distribution of
    pre-cue ME, with and without the no-late-lick rule on both sides; the thresholded A and the unrestricted tail beside
    it, every cell counted in unique trials. Balance: weighted pre-cue ME after reward minus after no reward."""
    no_late = d["late_licks"] == 0
    w0 = f"{s.tm_still_me_s:g}"
    var = {"unrestricted": (d, None)}
    for me_s in s.tm_match_me_s:
        c = f"me_pre{me_s:g}"
        var[f"ME-matched ({me_s:g} s) + no late lick"] = (d[no_late].assign(_w=_t10_match_weights(d[no_late], c,
                                                                                                  s.tm_bins, s)), "_w")
        var[f"ME-matched ({me_s:g} s)"] = (d.assign(_w=_t10_match_weights(d, c, s.tm_bins, s)), "_w")
    var[f"thresholded: no late lick + lowest ME third ({w0} s)"] = (d[no_late & d[f"low_me{w0}"]], None)
    base = _t10_add_overall(_t10_cells_w(d, "pre", s.tm_bins, s), s)
    mouse, bal = [], []
    for vn, (x, w) in var.items():
        if vn != "unrestricted":
            _counts_row(counts, "T10 A matched", f"  {vn} (rows with weight > 0)", x if w is None else x[x[w] > 0])
        m = _t10_add_overall(_t10_cells_w(x, "pre", s.tm_bins, s, w), s)
        m = m.merge(base[["region", "tbin", "subject", "diff"]].rename(columns={"diff": "diff_unrestricted"}),
                    on=["region", "tbin", "subject"], how="left")
        mouse.append(m.assign(variant=vn))
        for mc in (f"me_pre{w0}", "me_pre1", "licks_pre1", "lick_post"):
            bm = _t10_add_overall(_t10_cells_w(x.assign(**{mc: x[mc].astype(float)}), mc, s.tm_bins, s, w), s)
            bal.append(bm.assign(variant=vn, measure=mc))
    M = pd.concat(mouse, ignore_index=True)
    summ = []
    for vn, g in M.groupby("variant", sort=False):
        sm = _t10_summary(g)
        for i, r in sm.iterrows():
            gg = g[(g["region"] == r["region"]) & (g["tbin"] == r["tbin"])].set_index("subject")
            sm.loc[i, "unrestricted_same_mice"] = gg["diff_unrestricted"].mean()
            for k, v in _t10_share(gg["diff"], gg["diff_unrestricted"], s).items():
                sm.loc[i, k] = v
        summ.append(sm.assign(variant=vn))
    B = pd.concat(bal, ignore_index=True)
    bs = []
    for (vn, mc), g in B.groupby(["variant", "measure"], sort=False):
        sm = _t10_summary(g).join(g.groupby(["region", "tbin"])[["mean_rew", "mean_unrew"]].mean(), on=["region", "tbin"])
        bs.append(sm.assign(variant=vn, measure=mc))
    return dict(t10_a_matched_mouse=M, t10_a_matched=pd.concat(summ, ignore_index=True),
                t10_a_matched_balance=pd.concat(bs, ignore_index=True))


def t10_r1_adjusted(designs: dict, fit_reward, s: Settings, counts: list) -> dict:
    """R1 adjusted (fix round, K2): per mouse OLS of DA (and NE) mean over ``tm_r1_adj_window`` after the outcome on the
    lick groups (reference: no reward, 1-2 licks) within site x session, with covariates: previous outcome; previous
    outcome + reward-tail load at outcome + ``tm_r1_probe_s`` (held-out reward-only kernel of C, events before the
    trial's own outcome) + Q_chosen + trial position; and split by previous outcome. Composition by previous outcome;
    lick rate and ME over ``tm_r1_match_window``, 6+ licks minus rewarded, within previous outcome."""
    X = pd.concat([v["r1_trials"] for v in designs.values()], ignore_index=True)
    X = X[X["group"] != ""].reset_index(drop=True)
    _counts_row(counts, "T10 R1 adjusted", "kept responded trials in a lick group, DA and NE site rows", X)
    X["load"] = heldout_tail(X, designs, fit_reward, "reward only", blocks=("R_probe",))
    X = X[X["window_ok"] & np.isfinite(X["value"])].reset_index(drop=True)
    _counts_row(counts, "T10 R1 adjusted", f"  >= {s.tm_r1_adj_min_s:g} s of the {s.tm_r1_adj_window[0]:g}-"
                f"{s.tm_r1_adj_window[1]:g} s window before the next go cue", X)
    ref = _t10_group_label(*s.tm_r1_lick_groups[1])
    groups = [g for g in [_t10_group_label(a, b) for a, b in s.tm_r1_lick_groups] + ["rewarded"] if g != ref]
    tri = X.drop_duplicates(["session", "trial"])
    comp = (tri.groupby(["group", "prev"]).size().rename("trials").reset_index()
            .assign(share=lambda z: z["trials"] / z.groupby("group")["trials"].transform("sum")))
    for g in [ref] + groups:
        for reg in s.tm_regions:
            _counts_row(counts, "T10 R1 adjusted", f"    {SIGNAME[reg]}, {g}", X[(X["group"] == g) & (X["region"] == reg)])
    sets = {"site x session only": [], "+ previous outcome": ["prev"],
            "+ previous outcome + reward-tail load + Q_chosen + trial position": ["prev", "load", "Q_chosen", "position"]}
    splits = {"all": None, "previous trial rewarded only": "rewarded", "previous trial unrewarded only": "unrewarded"}
    fits = []
    for (reg, subj), g0 in X.groupby(["region", "subject"]):
        for sp_name, sp in splits.items():
            for set_name, covs in sets.items():
                if sp is not None and covs:
                    continue
                g = g0 if sp is None else g0[g0["prev"] == sp]
                g = g.dropna(subset=[c for c in covs if c != "prev"])
                if not len(g) or (g["group"] == ref).sum() < s.tm_min_cell:
                    continue
                cols = [(g["group"] == k).to_numpy(float) for k in groups]
                names = list(groups)
                if "prev" in covs:
                    for p in ("rewarded", "no response", "none"):
                        cols.append((g["prev"] == p).to_numpy(float))
                        names.append(f"prev {p}")
                for c in covs:
                    if c != "prev":
                        cols.append(g[c].to_numpy(float))
                        names.append(c)
                codes, uniq = pd.factorize(g["site"] + "|" + g["session"])
                A = ib.demean(np.column_stack(cols), codes, len(uniq))
                keep = A.std(0) > 0
                y = ib.demean(g["value"].to_numpy(float), codes, len(uniq))[:, 0]
                b = np.full(len(names), np.nan)
                b[keep] = ib.lsq(A[:, keep], y)
                for k in groups:
                    n_k = int(g[g["group"] == k][["session", "trial"]].drop_duplicates().shape[0])
                    if n_k < s.tm_min_cell:
                        continue
                    fits.append(dict(region=reg, subject=subj, split=sp_name, covariates=set_name, group=k,
                                     coef=b[names.index(k)], trials=n_k,
                                     ref_trials=int(g[g["group"] == ref][["session", "trial"]].drop_duplicates().shape[0])))
    F = pd.DataFrame(fits)
    S = (F.groupby(["region", "split", "covariates", "group"], sort=False)["coef"]
         .agg(mean="mean", sem="sem", mice="size", mice_pos=lambda v: int((v > 0).sum()), p=_wilc).reset_index())
    tr = F.groupby(["region", "split", "covariates", "group"], sort=False)[["trials", "ref_trials"]].sum().reset_index()
    S = S.merge(tr, on=["region", "split", "covariates", "group"])
    S["signal"] = S["region"].map(SIGNAME)
    # lick rate and ME, 6+ licks minus rewarded, by previous outcome (one row per trial: DA region's trials)
    hi = _t10_group_label(*s.tm_r1_lick_groups[-1])
    mt = []
    for sp_name, sp in splits.items():
        t = tri if sp is None else tri[tri["prev"] == sp]
        for c in ("lick_rate_match", "me_match"):
            p = t[t["group"].isin([hi, "rewarded"])].pivot_table(index="subject", columns="group", values=c)
            if hi in p and "rewarded" in p:
                v = (p[hi] - p["rewarded"]).dropna()
                mt.append(dict(split=sp_name, measure=c, window=f"{s.tm_r1_match_window[0]:g}-{s.tm_r1_match_window[1]:g} s",
                               six_plus=p[hi].mean(), rewarded=p["rewarded"].mean(), diff=v.mean(), sem=v.sem(),
                               mice=len(v), mice_pos=int((v > 0).sum()), p=_wilc(v),
                               trials_six_plus=int((t["group"] == hi).sum()), trials_rewarded=int((t["group"] == "rewarded").sum())))
    return dict(t10_r1_adjusted=S, t10_r1_adjusted_mouse=F, t10_r1_composition=comp, t10_r1_match=pd.DataFrame(mt))


def t10_transfer_heldout_reward(T: dict, rows: pd.DataFrame, d: pd.DataFrame, designs: dict, fold_map: dict,
                                s: Settings) -> dict:
    """C with the stage's held-out reward prediction (``impulse_preds.pred_fir``) as the reward part (fix round, K4):
    per region x mouse, pre-cue level ~ reward-free movement lag bins + trend + ``pred_fir`` as a covariate, or with
    ``pred_fir`` subtracted (offset); same folds; held-out movement weights applied to all movement and to the
    reward-free movement alone; tails and shares on the analysis rows."""
    nb = len(s.tm_lag_edges) - 1
    ip = T["impulse_preds"][["session", "site", "trial", "pred_fir"]]
    r = rows.merge(ip, on=["session", "site", "trial"], how="left")
    r = r[np.isfinite(r["pred_fir"])].reset_index(drop=True)
    out = {k: np.full(len(r), np.nan) for k in ("covariate", "covariate, reward-free movement only", "offset",
                                                 "offset, reward-free movement only")}
    coefs, kern = [], []
    for (reg, subj), ix in r.groupby(["region", "subject"]).indices.items():
        g = r.iloc[ix]
        codes, uniq = pd.factorize(g["site"] + "|" + g["session"])
        ng = len(uniq)
        fold = g["session"].map(fold_map[(reg, subj)]).to_numpy()
        MF = _block(designs, g["session"].to_numpy(), g["trial"].to_numpy(), "MF")
        MA = _block(designs, g["session"].to_numpy(), g["trial"].to_numpy(), "MA")
        y = ib.demean(g["pre"].to_numpy(float), codes, ng)[:, 0]
        pf = ib.demean(g["pred_fir"].to_numpy(float), codes, ng)[:, 0]
        tr = ib.demean(g["trial"].to_numpy(float), codes, ng)[:, 0]
        MFd = ib.demean(MF, codes, ng)
        for kind in ("covariate", "offset"):
            A = np.column_stack([MFd, tr] + ([pf] if kind == "covariate" else []))
            yy = y - pf if kind == "offset" else y
            ws = []
            for f in range(s.nfold):
                trn, te = fold != f, fold == f
                if te.sum() == 0:
                    continue
                b = ib.lsq(A[trn], yy[trn])
                out[kind][ix[te]] = MA[te] @ b[:2 * nb]
                out[f"{kind}, reward-free movement only"][ix[te]] = MF[te] @ b[:2 * nb]
                ws.append(b[:2 * nb])
                if kind == "covariate":
                    coefs.append(dict(region=reg, subject=subj, fold=f, reward_coef=b[-1]))
            w = np.mean(ws, 0)
            for j in range(nb):
                lag = f"{s.tm_lag_edges[j]:g}-{s.tm_lag_edges[j + 1]:g} s"
                kern.append(dict(fit=f"C1, held-out reward prediction as {kind}", region=reg, subject=subj, kind="lick",
                                 unit="z per lick", lag=lag, lag_lo=s.tm_lag_edges[j], weight=w[j]))
                kern.append(dict(fit=f"C1, held-out reward prediction as {kind}", region=reg, subject=subj, kind="ME",
                                 unit="z per SD of ME (bin mean)", lag=lag, lag_lo=s.tm_lag_edges[j], weight=w[nb + j]))
    P = r[["region", "subject", "session", "site", "trial"]].copy()
    codes, uniq = pd.factorize(P["site"] + "|" + P["session"])
    for k, v in out.items():
        ok = np.isfinite(v)
        dm = np.full(len(v), np.nan)
        c2, u2 = pd.factorize(codes[ok])
        dm[ok] = ib.demean(v[ok], c2, len(u2))[:, 0]
        P[f"C1, held-out reward prediction as {k}"] = dm
    return dict(P=P, coefs=pd.DataFrame(coefs), kernels=pd.DataFrame(kern), rows=len(r))


def t10_dose_joint(d: pd.DataFrame, s: Settings) -> pd.DataFrame:
    """B joint (fix round, K5): within previous-rewarded rows, per mouse OLS of the pre-cue level on post-reward lick
    count, post-reward ME and pre-cue ME (each z within session) together, bin and site x session effects, trial trend."""
    rew = d[d["R"] == 1].copy()
    rew = rew.assign(tbin=_t10_bin(rew["dt1"], s.tm_bins)).dropna(subset=["tbin"])
    cols = ["lick_post", "me_post", f"me_pre{s.tm_still_me_s:g}"]
    tri = rew.drop_duplicates(["session", "trial"])[["session", "trial"] + cols].copy()
    for c in cols:
        g = tri.groupby("session")[c]
        tri[f"z_{c}"] = (tri[c] - g.transform("mean")) / g.transform("std")
    rew = rew.merge(tri[["session", "trial"] + [f"z_{c}" for c in cols]], on=["session", "trial"], how="left")
    rows = []
    x = rew.dropna(subset=[f"z_{c}" for c in cols] + ["pre"])
    for (reg, subj), g in x.groupby(["region", "subject"]):
        codes, uniq = pd.factorize(g["site"] + "|" + g["session"])
        dummies = pd.get_dummies(g["tbin"]).to_numpy(float)[:, 1:]
        A = ib.demean(np.column_stack([g[[f"z_{c}" for c in cols]].to_numpy(float), g["trial"].to_numpy(float),
                                       dummies]), codes, len(uniq))
        y = ib.demean(g["pre"].to_numpy(float), codes, len(uniq))[:, 0]
        b = ib.lsq(A, y)
        for j, c in enumerate(cols):
            rows.append(dict(region=reg, subject=subj, dose=c, slope=b[j], rows=len(g)))
    R = pd.DataFrame(rows)
    return (R.groupby(["region", "dose"], sort=False)["slope"]
            .agg(mean="mean", sem="sem", mice="size", mice_pos=lambda v: int((v > 0).sum()), p=_wilc).reset_index()
            .assign(signal=lambda z: z["region"].map(SIGNAME), model="lick_post + me_post + me_pre3 together"))


def tail_movement(T: dict, records: dict, data_dir: str, stage_dir: str, s: Settings, n_jobs: int = 4,
                  table_dir: str = s4.TABLE_DIR, say=print) -> dict:
    """T10. Is the reward tail movement? R0 raw distributions, R1 traces, A matched stillness, B dose, C transfer."""
    counts = []
    site = pd.read_parquet(os.path.join(stage_dir, "site_trials.parquet"),
                           columns=["subject", "session", "trial", "region", "site", "pre", "include"])
    site["subject"] = site["subject"].astype(str)
    trials4, _ = s4.load(table_dir)
    d = t10_tail_rows(site, trials4, s, counts)
    # stage 6's stored raw tail (all sessions, its bins) rebuilt from these rows
    eqs = _t10_summary(t10_tail_mouse(d, "pre", s.tm_fine_bins, s))
    stored = os.path.join(stage_dir, "tail_raw_rew_minus_unrew.csv")
    if os.path.exists(stored):
        st_ = pd.read_csv(stored)
        st_["tbin"] = st_["tbin"].str.strip("(]").str.replace(", ", "-") + " s"
        eqs = eqs.merge(st_[["region", "tbin", "mean", "mice"]].rename(columns={"mean": "stored_mean",
                                                                                "mice": "stored_mice"}),
                        on=["region", "tbin"], how="left")
        eqs["abs_diff"] = (eqs["mean"] - eqs["stored_mean"]).abs()
    sessions = sorted(set(d["session"]) & {k for k, v in records.items()
                                           if v.get("me_status", "ok") == "ok" and v.get("me") is not None})
    say(f"T10: {len(sessions)} sessions with ME and licks; per-session designs on {n_jobs} workers")
    designs = _t10_designs(sessions, records, data_dir, s, n_jobs)
    say("T10: designs built")
    prev = pd.concat([v["prev"] for v in designs.values()], ignore_index=True)
    d = d[d["session"].isin(designs)]
    _counts_row(counts, "T10", "  sessions with ME and licks in the record cache", d)
    d = d.merge(prev, on=["session", "trial"], how="left")
    d = d[d["lick_post"].notna() & ((d["next_cue"] - d["go_cue"]).abs() <= 1e-3)].copy()
    _counts_row(counts, "T10", "  previous-trial movement found (its next go cue is this go cue)", d)
    d = d[(d["dt1"] > s.tm_bins[0]) & (d["dt1"] <= s.tm_bins[-1])].copy()
    _counts_row(counts, "T10", f"  {s.tm_bins[0]:g}-{s.tm_bins[-1]:g} s after the previous outcome (analysis rows)", d)
    for reg in s.tm_regions:
        for R in (1.0, 0.0):
            _counts_row(counts, "T10", f"    {SIGNAME[reg]}, previous trial {'rewarded' if R else 'unrewarded'}",
                        d[(d["region"] == reg) & (d["R"] == R)])
    # stillness: the lowest fraction of the session's pre-cue ME, over its unique trials
    tri = d.drop_duplicates(["session", "trial"]).copy()
    for w in (s.tm_still_me_s,) + tuple(s.tm_still_me_alt_s):
        tri[f"low_me{w:g}"] = tmv.lowest_fraction(tri[f"me_pre{w:g}"].to_numpy(), tri["session"].to_numpy(),
                                                  s.tm_still_frac)
    d = d.merge(tri[["session", "trial"] + [c for c in tri if c.startswith("low_me")]], on=["session", "trial"],
                how="left")
    out = dict(t10_tail_equivalence=eqs)
    out.update(t10_raw(tri, s))
    r1 = t10_r1(designs, s)
    out.update({k: v for k, v in r1.items() if not k.startswith("_")})
    say("T10: R0 and R1 done")
    out.update(t10_still(d, s, counts))
    out.update(t10_matched(d, s, counts))
    say("T10: A (stillness, matched) done")
    out.update(t10_dose(d, s, counts))
    say("T10: B (dose) done")
    out["t10_b_joint"] = t10_dose_joint(d, s)
    out.update(t10_transfer(T, site, d, designs, s, counts))
    say("T10: C (transfer) done")
    out.update(t10_r1_adjusted(designs, out.pop("_fit1"), s, counts))
    say("T10: R1 adjusted done")
    out["t10_counts"] = pd.concat([pd.DataFrame(counts), r1["_t10_r1_counts"]], ignore_index=True)
    out["t10_design_counts"] = pd.DataFrame([dict(session=k, licks=v["n_licks"], reward_free_licks=v["n_free_licks"],
                                                  me_reward_free_share=v["me_free_share"])
                                             for k, v in designs.items()])
    return out


# --------------------------------------------------------------------------------------
# run / main
# --------------------------------------------------------------------------------------
def run_tail(settings: Settings = Settings(), stage_dir: str = os.path.join(OUT_DIR, NAME),
             records_path: str = RECORDS_PATH, data_dir: str = DATA_DIR, sections: Optional[Sequence[str]] = None,
             n_jobs: int = 4, verbose: bool = True) -> dict:
    """The tail sections T1-T6 on stage 6's stored tables; returns a dict of tidy tables (``tail_counts``
    holds n before and after every filter). No plotting."""
    s = settings
    sections = list(TAIL_SECTIONS) if sections is None else list(sections)
    t0 = time.time()

    def say(msg):
        if verbose:
            print(f"[{time.time() - t0:5.0f} s] {msg}", flush=True)
    T = load_stage_tables(stage_dir)
    recs = load_record_cache(records_path)
    say(f"stage 6 tables and {len(recs)} records read")
    d = q_rows(T["s5_rows"], s)
    out = {}
    if "movement_control" in sections:
        out.update(movement_control(T, recs, data_dir, s, n_jobs))
        say("T1 movement control done")
    if "psth_by_q" in sections or "tail_summary" in sections:
        out.update(psth_by_q(d, recs, s))
        say("T2 go-cue traces by Q done")
    if "variance" in sections:
        out.update(variance(d, s))
        say("T3 variance done")
    if "post_outcome" in sections or "tail_summary" in sections:
        out.update(post_outcome(recs, s))
        if "post_outcome" in sections:
            out.update(panel_4b_tables(recs, s))
        say("T5 post-outcome done")
    if "tail_summary" in sections:
        cue_peak = out["t2_summary"].query("region == 'latNAcc' and q3 == 1")["cue_peak"].iloc[0]
        tr = out["t5_traces"]
        tr = tr[(tr["var"] == "latNAcc") & tr["rewarded"] & (tr.subject != "coverage")]
        mm = tr.groupby("lag").value.mean()
        reward_peak = float(mm[(mm.index >= s.reward_peak_win[0]) & (mm.index <= s.reward_peak_win[1])].max())
        out.update(tail_summary(T, d[d.s5_ok], s, cue_peak, reward_peak))
        say("T4 tail summary done")
    if "example" in sections:
        out["t6_example_candidates"] = example_session(d, s)
    if "tail_gain" in sections:
        out.update(tail_gain(T, s))
        say("T7 tail gain done")
        out.update(tail_reliability(T, data_dir, s))
        say("T7 tail reliability done")
    if "switch_precue" in sections:
        out.update(switch_precue(T, recs, s))
        say("T8 switch before the go cue done")
    if "laterality" in sections:
        out.update(laterality(T, recs, s))
        say("T9 laterality done")
    if "tail_movement" in sections:
        out.update(tail_movement(T, recs, data_dir, stage_dir, s, n_jobs, say=say))
        say("T10 is the reward tail movement? done")
    counts = [out[k] for k in ("t1_counts", "t2_counts", "t3_counts", "t5_counts", "t7_counts") if k in out]
    _counts_row(c0 := [], "all", "stage 6 section 5 rows read", T["s5_rows"])
    _counts_row(c0, "all", "  s5_ok (every section 5 covariate)", d)
    out["tail_counts"] = pd.concat([pd.DataFrame(c0)] + counts, ignore_index=True)
    out["_stage"] = T
    out["_rows"] = d
    return out


def main_tail(out_dir: str = OUT_DIR, settings: Settings = Settings(), stage_dir: Optional[str] = None,
              records_path: str = RECORDS_PATH, data_dir: str = DATA_DIR, sections=None, n_jobs: int = 4,
              overwrite: bool = False) -> dict:
    """Run the tail sections and write ``<out_dir>/precue_state/supp_tail/`` (CSV tables, PNGs,
    settings.json; an existing folder under ``scratch/dane/reorg`` only with ``overwrite``).
    ``stage_dir`` defaults to ``<out_dir>/precue_state``."""
    import json
    matplotlib.use("Agg")
    warnings.filterwarnings("ignore", message="Mean of empty slice")
    stage_dir = stage_dir or os.path.join(out_dir, NAME)
    out = os.path.join(out_dir, NAME, "supp_tail")
    _refuse_overwrite(out, overwrite)
    os.makedirs(out, exist_ok=True)
    R = run_tail(settings, stage_dir, records_path, data_dir, sections, n_jobs)
    counts_path = os.path.join(out, "tail_counts.csv")
    if sections is not None and os.path.exists(counts_path):
        # a run of some sections keeps the stored count rows of the sections it did not run
        stored = pd.read_csv(counts_path)
        kept = stored[~stored["section"].isin(R["tail_counts"]["section"].unique())]
        R["tail_counts"] = pd.concat([R["tail_counts"], kept], ignore_index=True)
    for k, v in R.items():
        if k.startswith("_") or not isinstance(v, pd.DataFrame):
            continue
        if k in ("t1_rows", "t5_p4b_traces", "t9_traces", "t8_switch_precue_fits",
                 "t8_switch_precue_control_fits", "t8_switch_precue_me_fits"):
            v.to_parquet(os.path.join(out, f"{k}.parquet"))
        else:
            v.to_csv(os.path.join(out, f"{k}.csv"), index=False)
    for name, fn in TAIL_FIGURES:
        try:
            fig = fn(R, settings=settings, records_path=records_path)
        except KeyError:                      # a section not run
            continue
        except Exception:                     # report and go on with the other figures
            import traceback
            print(f"figure {name} failed:", flush=True)
            traceback.print_exc()
            continue
        fig.savefig(os.path.join(out, f"{name}.png"), dpi=200, bbox_inches="tight")
        plt.close(fig)
    with open(os.path.join(out, "settings.json"), "w") as f:
        json.dump(dataclasses.asdict(settings), f, indent=1)
    print(f"wrote {out}", flush=True)
    return R


# --------------------------------------------------------------------------------------
# tail plots: ``plot_*(tables, ax=None, ...)`` on :func:`run_tail`'s dict; ``fig_*`` assemble them
# --------------------------------------------------------------------------------------
_REC_CACHE: Dict[str, dict] = {}


def _records(path):
    if path not in _REC_CACHE:
        _REC_CACHE.clear()
        _REC_CACHE[path] = load_record_cache(path)
    return _REC_CACHE[path]


def _ax(ax, size=(4.6, 3.6)):
    if ax is None:
        fig, ax = plt.subplots(figsize=size)
    return ax, ax.figure


def _logk(a, lo=5, hi=300):
    a.set_xscale("log")
    a.set_xlim(lo, hi)
    ticks = [t for t in (5, 10, 20, 50, 100, 300) if lo <= t <= hi]
    a.set_xticks(ticks)
    a.set_xticklabels([f"{t:g}" for t in ticks])


SLOPE_SHOW = [("none", "none"), ("movement", "movement\ncovariates"), ("reward tail", "reward\ntail"),
              ("movement tail", "movement\ntail"), ("both tails", "both\ntails"),
              ("both tails + movement", "both tails\n+ movement")]


def plot_movement_control(tables, ax=None, region="latNAcc", show=SLOPE_SHOW):
    """T1: Q_chosen slope of the pre-cue level per mouse under each covariate set (bars: mean ± SEM)."""
    ax, fig = _ax(ax, (6.5, 3.8))
    m = tables["t1_mouse"]
    m = m[m["region"] == region]
    piv = m.pivot_table(index="subject", columns="set", values="q")
    sets = [(k, lab) for k, lab in show if k in piv]
    for i, (k, lab) in enumerate(sets):
        v = piv[k].to_numpy(float)
        ax.bar(i, v.mean(), color=SIGCOL[region], alpha=0.65 if "tail" not in k else 0.3, width=0.7)
        ax.errorbar(i, v.mean(), yerr=v.std(ddof=1) / np.sqrt(len(v)), color="k", capsize=3)
    for _, r in piv.iterrows():
        ax.plot(range(len(sets)), [r[k] for k, _ in sets], color="0.6", lw=0.6, marker="o", ms=2.5)
    sm = tables["t1_summary"]
    for i, (k, _) in enumerate(sets):
        x = sm[(sm.region == region) & (sm.set == k) & (sm.what == "q")]
        if len(x):
            ax.text(i, 1.0, f"{x['mice_pos'].iloc[0]}/{x['mice'].iloc[0]}", transform=ax.get_xaxis_transform(),
                    ha="center", va="bottom", fontsize=7)
    ax.axhline(0, color="k", lw=0.5)
    ax.set_xticks(range(len(sets)), [lab for _, lab in sets], fontsize=7)
    ax.set_ylabel(f"pre-cue {SIGNAME[region]} per unit Q_chosen (z)")
    rows = tables["t1_rows"]
    rr = rows[rows.region == region]
    ax.set_title(f"{SIGNAME[region]}: value slope ({len(piv)} mice; {len(rr):,} site-trials, "
                 f"{rr.session.nunique()} sessions); mice positive above", loc="left", fontsize=8, pad=14)
    _style_ax(ax)
    return fig


def plot_tail_r2(tables, ax=None, region="latNAcc"):
    """T1: held-out R2 of the pre-cue level per mouse: trend only, reward tail, movement tail, both."""
    ax, fig = _ax(ax, (4.2, 3.6))
    cv = tables["t1_tail_cv_per_mouse"]
    w = cv[cv.region == region].pivot_table(index="subject", columns="model", values="cv_r2")
    mods = list(TAIL_MODELS)
    for i, mo in enumerate(mods):
        v = w[mo].to_numpy(float)
        ax.bar(i, v.mean(), color="0.5" if mo != "reward tail" else TCOLOR["R"], alpha=0.5, width=0.7)
    for _, r in w.iterrows():
        ax.plot(range(len(mods)), [r[mo] for mo in mods], color="0.5", lw=0.6, marker="o", ms=2.5)
    ax.set_xticks(range(len(mods)), [m.replace(" ", "\n", 1) for m in mods], fontsize=7)
    ax.axhline(0, color="k", lw=0.5)
    ax.set_ylabel("held-out R² of the pre-cue level")
    n = cv[cv.region == region]
    ax.set_title(f"{SIGNAME[region]}: {len(w)} mice, {int(n.drop_duplicates('subject').rows.sum()):,} rows, "
                 "5 folds by session", loc="left", fontsize=8)
    _style_ax(ax)
    return fig


def plot_tail_kernels(tables, ax=None, region="latNAcc"):
    """T1: fold-mean kernels of the 'both tails' model, mouse mean: reward / no reward / lick / ME onset."""
    ax, fig = _ax(ax, (4.6, 3.6))
    k = tables["t1_kernels"]
    k = k[(k.model == "both tails") & (k.region == region)]
    cols = {"reward": TCOLOR["R"], "no reward": TCOLOR["U"], "no response": TCOLOR["N"], "lick": "#7b3294",
            "ME onset": "#444444"}
    for ty, c in cols.items():
        w = k[k.type == ty].pivot_table(index="subject", columns="lag", values="h")
        if w.empty:
            continue
        m, se, n = st.mean_sem(w.to_numpy(float))
        x = w.columns.to_numpy(float)
        ax.plot(x, m, color=c, lw=1.8, label=f"{ty} (per event)")
        ax.fill_between(x, m - se, m + se, color=c, alpha=0.18, lw=0)
    _logk(ax)
    ax.axhline(0, color="0.6", lw=0.6, ls=":")
    ax.set_xlabel("seconds since the event (log)")
    ax.set_ylabel("added to the pre-cue level")
    ax.set_title(f"{SIGNAME[region]}: kernels of the joint model (mouse mean ± SEM)", loc="left", fontsize=8)
    ax.legend(frameon=False, fontsize=7)
    _style_ax(ax)
    return fig


def plot_movement_variants(tables, ax=None, region="latNAcc"):
    """T1 variants: share of the value slope each held-out tail removes (bars: mean over mice; dots: mice),
    with the tail's held-out R2 of the pre-cue level and its events beside each bar."""
    ax, fig = _ax(ax, (6.5, 5.2))
    v = tables["t1_variants"]
    v = v[v.region == region].reset_index(drop=True)
    pm = tables["t1_variant_mouse"]
    pw = pm[pm.region == region].pivot_table(index="subject", columns="set", values="q")
    base = pw["none"]
    y = np.arange(len(v))[::-1]
    for yi, (_, r) in zip(y, v.iterrows()):
        col = (TCOLOR["R"] if r.column in ("rtail", "rtail_joint") else
               "0.75" if str(r.variant).startswith("control") else SIGCOL[region])
        ax.barh(yi, r.removed * 100, color=col, alpha=0.7, height=0.7)
        rm = (1 - pw[r.variant] / base.mean()) * 100        # per mouse, against the mean slope without a tail
        ax.scatter(np.clip(rm, -10, 100), np.full(len(rm), yi), s=4, color="k", zorder=3)   # clipped to the axis
        lab = f"R² {r.cv_r2:.3f}" if np.isfinite(r.get("cv_r2", np.nan)) else ""
        if np.isfinite(r.events):
            lab += f"  {r.events / 1e6:.2f} M ev"
        ax.text(104, yi, lab, va="center", fontsize=5.5, color="0.3")
    ax.set_yticks(y, [str(x).replace("licks + ME onsets", "licks+ME") for x in v.variant], fontsize=5.5)
    ax.axvline(0, color="k", lw=0.5)
    ax.set_xlim(-11, 140)
    ax.set_xlabel(f"% of the {SIGNAME[region]} value slope removed ({base.mean():.3f} without a tail; "
                  "mice clipped to -10..100)")
    ax.set_title(f"{SIGNAME[region]}: which events carry the movement tail ({len(pw)} mice)", loc="left",
                 fontsize=8, color=SIGCOL[region])
    _style_ax(ax)
    return fig


def fig_movement_control(tables, settings=None, records_path=None):
    fig, axs = plt.subplots(2, 3, figsize=(16, 7.6), gridspec_kw=dict(width_ratios=[1.7, 1, 1]))
    for j, reg in enumerate(("latNAcc", "PL")):
        plot_movement_control(tables, axs[j, 0], reg)
        plot_tail_r2(tables, axs[j, 1], reg)
        plot_tail_kernels(tables, axs[j, 2], reg)
    fig.tight_layout()
    return fig


def fig_movement_variants(tables, settings=None, records_path=None):
    fig, axs = plt.subplots(1, 2, figsize=(15, 6.0))
    for a, reg in zip(axs, ("latNAcc", "PL")):
        plot_movement_variants(tables, a, reg)
    fig.tight_layout()
    return fig


def plot_psth_by_q(tables, ax=None, region="latNAcc"):
    """T2: go-cue-aligned level by Q tercile (mouse mean ± SEM), no baseline subtraction."""
    ax, fig = _ax(ax, (5.4, 4.0))
    tr = tables["t2_traces"]
    sm = tables["t2_summary"]
    shades = {0: "#c6dbef", 1: "#6baed6", 2: "#08306b"}
    names = {0: "low Q", 1: "mid Q", 2: "high Q"}
    for q in sorted(tr.q3.unique()):
        w = tr[(tr.region == region) & (tr.q3 == q)].pivot_table(index="subject", columns="lag", values="value")
        m, se, n = st.mean_sem(w.to_numpy(float))
        x = w.columns.to_numpy(float)
        ax.plot(x, m, color=shades.get(q, "k"), lw=2, label=names.get(q, q))
        ax.fill_between(x, m - se, m + se, color=shades.get(q, "k"), alpha=0.2, lw=0)
    ax.axvspan(-1, 0, color="#ffd54f", alpha=0.35, lw=0)
    ax.axvline(0, color="k", lw=0.7)
    ax.axhline(0, color="0.6", lw=0.6, ls=":")
    x = sm[sm.region == region].iloc[0]
    ax.set_title(f"{SIGNAME[region]}: {x.mice} mice, {x.sites} sites, {x.sessions} sessions", loc="left",
                 color=SIGCOL[region], fontsize=9)
    ax.set_xlabel("time from the go cue (s)")
    ax.set_ylabel("z (no baseline subtraction)")
    ax.legend(frameon=False, loc="upper left", title="Q tercile (within session)", fontsize=7, title_fontsize=7)
    _style_ax(ax)
    return fig


def fig_psth_by_q(tables, settings=None, records_path=None):
    fig, axs = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True)
    for a, reg in zip(axs, ("latNAcc", "PL")):
        plot_psth_by_q(tables, a, reg)
    fig.tight_layout()
    return fig


def plot_variance(tables, ax=None, region="latNAcc"):
    """T3: % of within-session variance of the pre-cue level: Q, tail, both, Q after the tail; in sample
    (free gains per site x session), in sample and held out with one gain per mouse."""
    ax, fig = _ax(ax, (5.4, 3.8))
    m = tables["t3_variance_per_mouse"]
    kinds = list(dict.fromkeys(m["kind"]))
    cols = ["Q", "tail", "both", "Q_after_tail"]
    w = 0.8 / len(kinds)
    shade = ["0.2", "0.45", "0.7", SIGCOL[region], "#009E73", "#CC79A7"]
    for i, kind in enumerate(kinds):
        g = m[(m.kind == kind) & (m.region == region)]
        for j, c in enumerate(cols):
            v = g[c].to_numpy(float) * 100
            x = j + (i - (len(kinds) - 1) / 2) * w
            ax.bar(x, v.mean(), w * 0.9, color=shade[i % 6], alpha=0.55, label=kind if j == 0 else None)
            ax.scatter(np.full(len(v), x), v, s=5, color=shade[i % 6], zorder=3)
    ax.set_xticks(range(len(cols)), ["Q alone", "tail alone", "Q + tail", "Q added\nto tail"], fontsize=7)
    ax.axhline(0, color="k", lw=0.5)
    ax.set_ylabel("% of within-session variance")
    n = m[m.region == region].subject.nunique()
    ax.set_title(f"{SIGNAME[region]} ({n} mice)", loc="left", color=SIGCOL[region], fontsize=9)
    ax.legend(frameon=False, fontsize=6)
    _style_ax(ax)
    return fig


def fig_variance(tables, settings=None, records_path=None):
    fig, axs = plt.subplots(1, 3, figsize=(16, 4.0), sharey=True)
    for a, reg in zip(axs, ("latNAcc", "PL", "ME")):
        plot_variance(tables, a, reg)
    fig.tight_layout()
    return fig


def plot_tail_kernel_fit(tables, ax=None):
    """T4 (1): mouse-mean DA reward kernel, the two-exponential fit to it, and the licks-as-events part."""
    ax, fig = _ax(ax, (5.2, 4.0))
    k = tables["t4_kernel"]
    f = tables["t4_fits"].set_index("fit")
    p = f.iloc[0]
    sel = k.lag <= 60
    x = np.linspace(5, 60, 300)
    ax.fill_between(k.lag[sel], k.lick_ev[sel], k.base_ev[sel], color=TCOLOR["R"], alpha=0.18, lw=0,
                    label="taken by licks as events")
    ax.errorbar(k.lag[sel], k.R_mean[sel], yerr=k.R_sem[sel], fmt="o", color=SIGCOL["latNAcc"], ms=4, capsize=0,
                label="reward kernel (mean ± SEM)")
    ax.plot(x, _exp2(x, p.a_fast, p.tau_fast, p.a_slow, p.tau_slow), color="k", lw=2, label="two exponentials")
    ax.plot(x, p.a_fast * np.exp(-x / p.tau_fast), color="k", lw=1, ls="--", label=f"fast, τ {p.tau_fast:.1f} s")
    ax.plot(x, p.a_slow * np.exp(-x / p.tau_slow), color="k", lw=1, ls=":", label=f"slow, τ {p.tau_slow:.0f} s")
    one = f.iloc[2]
    ax.axvspan(0, 5, color="0.92", lw=0)
    ax.text(2.5, 0.22, "not modelled", ha="center", va="center", rotation=90, fontsize=6, color="0.4")
    ax.axhline(0, color="0.6", lw=0.6, ls=":")
    ax.set_xlim(0, 60)
    ax.set_xlabel("seconds after one reward")
    ax.set_ylabel("added to DA (z)")
    ax.set_title(f"one reward ({int(p.mice)} mice); per mouse one exponential τ {one.tau_fast:.1f} s "
                 f"[{one.q25:.1f}–{one.q75:.1f}]", loc="left", fontsize=8)
    ax.legend(frameon=False, fontsize=6, loc="upper right")
    _style_ax(ax)
    return fig


def plot_tail_stack(tables, ax=None, settings: Settings = Settings()):
    """T4 (2): the mean kernels summed for 1, 3, 5 rewards in a row, then omissions."""
    ax, fig = _ax(ax, (5.2, 4.0))
    st_ = tables["t4_stack"]
    cols = {1: "#9ecae1", 3: "#4292c6", 5: "#08306b"}
    for n, g in st_.groupby("n_rewards"):
        ax.plot(g["trial"], g["tail"], color=cols.get(n, "k"), lw=2, marker="o", ms=4,
                label=f"{n} reward{'s' if n > 1 else ''}, then omissions")
        ax.axvline(n + 0.5, color=cols.get(n, "k"), lw=0.8, ls=":")
    ax.axhline(0, color="0.6", lw=0.6, ls=":")
    ax.set_xlabel(f"trial after the first reward (outcomes every {settings.stack_iti_s:.2f} s)")
    ax.set_ylabel("predicted pre-cue tail (z)")
    ax.set_title("rewards in a row, then omissions", loc="left", fontsize=8)
    ax.legend(frameon=False, fontsize=7)
    _style_ax(ax)
    return fig


def plot_tail_scale(tables, ax=None):
    """T4 (3): spread of the held-out DA tail at the go cue against the cue and reward peaks."""
    ax, fig = _ax(ax, (3.2, 4.0))
    sp = tables["t4_spread"].set_index("what")["value"]
    p = [sp[i] for i in sp.index if i.startswith("held-out tail at the go cue")]
    lo, q25, med, q75, hi = p
    ax.bar(0, hi - lo, bottom=lo, width=0.5, color=SIGCOL["latNAcc"], alpha=0.25)
    ax.bar(0, q75 - q25, bottom=q25, width=0.5, color=SIGCOL["latNAcc"], alpha=0.6)
    ax.plot([-0.25, 0.25], [med, med], color="k", lw=1.5)
    ax.bar(1, sp["DA go-cue peak, mid-Q tercile (T2)"], width=0.5, color="0.6")
    ax.bar(2, sp["DA outcome peak, rewarded (T5)"], width=0.5, color=TCOLOR["R"])
    ax.set_xticks([0, 1, 2], ["tail at\nthe cue\n(5–95 %)", "cue\nresponse", "reward\nresponse"], fontsize=7)
    ax.axhline(0, color="k", lw=0.5)
    ax.set_ylabel("z")
    ax.set_title(f"scale ({int(sp['held-out tail, trials']):,} DA site-trials)", loc="left", fontsize=8)
    _style_ax(ax)
    return fig


def fig_tail_summary(tables, settings: Settings = Settings(), records_path=None):
    fig, axs = plt.subplots(1, 3, figsize=(14, 4.2), gridspec_kw=dict(width_ratios=[1.25, 1.25, 0.8]))
    plot_tail_kernel_fit(tables, axs[0])
    plot_tail_stack(tables, axs[1], settings)
    plot_tail_scale(tables, axs[2])
    fig.tight_layout()
    return fig


def plot_post_outcome(tables, ax=None, var="lick", cover_ax=None, xmax: float = 10.0, long_from: Optional[float] = None):
    """T5: one variable after rewarded and unrewarded outcomes (mouse mean ± SEM), trials cut at the next go
    cue, drawn to ``xmax`` s; ``cover_ax``: the share of trials not yet cut and the trials per mouse at
    ``xmax``. ``long_from``: shade lags beyond it as long-ITI trials only (with their share of trials)."""
    ax, fig = _ax(ax, (5.4, 3.6))
    L = tables["t5_traces"]
    L = L[L.lag <= xmax + 1e-9]
    lab = {"lick": "lick rate (licks/s)", "me": "ME (SD above floor)", "latNAcc": "DA (z)", "PL": "NE (z)"}
    n_m = 0
    for rw, col, nm in ((True, TCOLOR["R"], "rewarded"), (False, TCOLOR["U"], "unrewarded")):
        g = L[(L["var"] == var) & (L["rewarded"] == rw)]
        w = g[g.subject != "coverage"].pivot_table(index="subject", columns="lag", values="value")
        m, se, n = st.mean_sem(w.to_numpy(float))
        x = w.columns.to_numpy(float)
        n_m = max(n_m, int(np.nanmax(n)))
        ax.plot(x, m, color=col, lw=2, label=nm)
        ax.fill_between(x, m - se, m + se, color=col, alpha=0.2, lw=0)
        if cover_ax is not None:
            c = g[g.subject == "coverage"]
            cover_ax.plot(c.lag, c.value * 100, color=col, lw=1.5)
    ax.axvline(0, color="k", lw=0.7)
    for k in (5, 10, 15):
        if k < xmax:
            ax.axvline(k, color="0.7", lw=0.5, ls=":")
    ct = tables.get("t5_coverage_trials")
    if long_from is not None and long_from < xmax:
        ax.axvspan(long_from, xmax, color="0.9", zorder=0, lw=0)
        txt = "long-ITI trials only"
        if ct is not None:
            r = ct[ct.rewarded & np.isclose(ct.horizon_s, xmax)]
            if len(r):
                txt += f"\n({r.share_of_trials.iloc[0]:.1%} of rewarded\ntrials reach {xmax:g} s)"
        ax.text(long_from + 0.2, 0.97, txt, transform=ax.get_xaxis_transform(), va="top", fontsize=6, color="0.3")
    ax.set_ylabel(lab.get(var, var))
    cn = tables["t5_counts"]
    c = cn[cn.step.str.startswith(f"{var},")]
    ax.set_title(f"{SIGNAME.get(var, var)}: {n_m} mice, {c.sessions.max()} sessions, "
                 f"{c.trials.iloc[0]:,} / {c.trials.iloc[-1]:,} trials", loc="left", fontsize=8)
    ax.set_xlim(-2, xmax)
    if cover_ax is not None:
        cover_ax.set_ylim(0, 105)
        cover_ax.set_xlim(-2, xmax)
        cover_ax.set_ylabel("% trials\nbefore next cue", fontsize=7)
        cover_ax.set_xlabel("time from the outcome (s)")
        if ct is not None:
            at = max(h for h in ct.horizon_s.unique() if h <= xmax)
            r = ct[np.isclose(ct.horizon_s, at)].set_index("rewarded")
            cover_ax.text(0.02, 0.05, "\n".join(
                f"{'rewarded' if rw else 'unrewarded'} uncut at {at:g} s: {r.loc[rw, 'share_of_trials']:.1%} of trials; "
                f"per mouse {r.loc[rw, 'uncut_per_mouse_min']}-{r.loc[rw, 'uncut_per_mouse_max']} "
                f"(median {r.loc[rw, 'uncut_per_mouse_median']:.0f})" for rw in (True, False) if rw in r.index),
                transform=cover_ax.transAxes, ha="left", va="bottom", fontsize=5.5, color="0.25")
        _style_ax(cover_ax)
    _style_ax(ax)
    return fig


def fig_post_outcome(tables, settings: Settings = Settings(), records_path=None, long_iti: bool = False):
    """T5 to ``post_draw_s`` (default 10 s); ``long_iti``: to ``post_long_iti_s`` (15 s) with the part beyond
    ``post_draw_s`` shaded and labelled as long-ITI trials only."""
    s = settings or Settings()
    xmax = s.post_long_iti_s if long_iti else s.post_draw_s
    vs = [v for v in ("lick", "me", "latNAcc", "PL") if v in set(tables["t5_traces"]["var"])]
    fig, axs = plt.subplots(2, len(vs), figsize=(4.4 * len(vs), 4.8), sharex=True,
                            gridspec_kw=dict(height_ratios=[3, 1]))
    for j, v in enumerate(vs):
        plot_post_outcome(tables, axs[0, j], v, axs[1, j], xmax=xmax, long_from=s.post_draw_s if long_iti else None)
    axs[0, 0].legend(frameon=False)
    if long_iti:
        fig.suptitle(f"Long-ITI panel: beyond {s.post_draw_s:g} s only trials whose next go cue came later "
                     "(a selected subset: larger DA outcome response, more licking at 2-5 s; t5_survivor)",
                     fontsize=8, x=0.01, ha="left")
    fig.tight_layout()
    return fig


def fig_post_outcome_long_iti(tables, settings: Settings = Settings(), records_path=None):
    return fig_post_outcome(tables, settings, records_path, long_iti=True)


# ---- the example session (record cache) ----
def _example(tables, settings: Settings, records_path: str):
    """The example session's record, rows, the mouse's all-session DA kernels and its outcome events."""
    c = tables["t6_example_candidates"]
    pick = c[c.pick].iloc[0]
    rec = _records(records_path)[pick.session]
    k = tables["_stage"]["impulse_kernels"]
    k = k[(k["model"] == "fir") & (k["region"] == "latNAcc") & (k["subject"] == str(rec["subject"]))]
    W = {t: k[k["type"] == t].sort_values("lag")["h"].to_numpy(float) for t in "RUN"}
    tr = rec["trials"]
    resp = (tr["animal_response"] < 2).to_numpy()
    rew = bh.reward_delivered(tr)            # water delivered (review H-1)
    # stage 6's event rule as in the WIP display: R and U at the outcome, N at the go cue (the record cache has no
    # reward time; it differs from the model's rule only for unresponded rewarded trials)
    ev_t = np.where(resp, tr["reward_outcome_time_in_session"].to_numpy(float),
                    tr["goCue_start_time_in_session"].to_numpy(float))
    ev_c = np.where(rew, "R", np.where(resp, "U", "N"))
    d = tables["_rows"]
    g = d[(d["session"] == pick.session) & (d["signal"] == pick.signal)].sort_values("trial").reset_index(drop=True)
    z = np.asarray(rec["z"][pick.signal], float)
    t = rec["t0"] + np.arange(len(z)) / rec["fs"]
    zs = pd.Series(z).rolling(int(rec["fs"]), center=True, min_periods=1).mean().to_numpy()
    return dict(pick=pick, rec=rec, W=W, ev_t=ev_t, ev_c=ev_c, g=g, z=z, t=t, zs=zs, subj=str(rec["subject"]),
                kn=np.asarray(settings.knots, float))


def _history(S, cue, s: Settings):
    T = cue - s.ref_before_cue_s
    ok = np.isfinite(S["ev_t"]) & (S["ev_t"] < cue - s.cutoff_before_cue_s) & (T - S["ev_t"] <= S["kn"][-1])
    return T - S["ev_t"][ok], S["ev_c"][ok]


def _contrib(S, cue, s):
    lag, c = _history(S, cue, s)
    Wt = ib.tent(lag, S["kn"])
    return lag, c, np.array([Wt[i] @ S["W"][c[i]] for i in range(len(lag))])


def _pick_trial(S, s):
    g = S["g"]
    tails = np.array([_contrib(S, cue, s)[2].sum() for cue in g["go_cue"]])
    i = int(np.nanargmax(np.where(g["go_cue"].between(*s.howto_window), tails, -np.inf)))
    return i, tails, float(np.nanmean(g["pre"].to_numpy(float) - tails))


def plot_example_session(tables, ax=None, settings: Settings = Settings(), records_path: str = RECORDS_PATH):
    """T6 (t4): the example session's continuous DA (1 s mean), outcomes, the summed-kernel tail (the mouse's
    all-session kernels plus a display offset = session mean of pre - tail), the pre-cue levels; the
    ``example_span_s`` window with the widest range of the tail at the go cues."""
    ax, fig = _ax(ax, (11, 3.8))
    s = settings
    S = _example(tables, s, records_path)
    t, z, zs, g, kn = S["t"], S["z"], S["zs"], S["g"], S["kn"]
    tail = np.zeros_like(t)
    since = np.full_like(t, np.inf)
    for et, ec in zip(S["ev_t"], S["ev_c"]):
        if not np.isfinite(et):
            continue
        m = t > et
        lag = t[m] - et
        tail[m] += np.where(lag > kn[-1], 0.0, np.interp(np.maximum(lag, kn[0]), kn, S["W"][ec]))
        since[m] = np.minimum(since[m], lag)
    cue = g["go_cue"].to_numpy(float)
    tail_at = np.interp(cue - s.ref_before_cue_s, t, tail)
    off = np.nanmean(g["pre"].to_numpy(float) - tail_at)
    rng = [np.ptp(tail_at[(cue >= c0) & (cue <= c0 + s.example_span_s)]) for c0 in cue]
    c0 = cue[int(np.argmax(rng))]
    window = (c0 - 5.0, c0 + s.example_span_s)
    sel = (t >= window[0]) & (t <= window[1])
    ax.plot(t[sel], z[sel], color=SIGCOL["latNAcc"], lw=0.5, alpha=0.25)
    ax.plot(t[sel], zs[sel], color=SIGCOL["latNAcc"], lw=1.2, label="DA (1 s mean)")
    y = tail + off
    early = since < kn[0]
    ax.plot(t[sel], np.where(early, np.nan, y)[sel], color="k", lw=2.2, label="tail model (sum of kernels)")
    ax.plot(t[sel], np.where(early, y, np.nan)[sel], color="k", lw=1.0, ls=":", alpha=0.6)
    w = (cue >= window[0]) & (cue <= window[1])
    ax.scatter(cue[w] - s.ref_before_cue_s, g["pre"].to_numpy(float)[w], s=28, color="white",
               edgecolor=SIGCOL["latNAcc"], zorder=5, lw=1.5, label="pre-cue level")
    ymin = np.nanmin(z[sel])
    for et, ec in zip(S["ev_t"], S["ev_c"]):
        if window[0] <= et <= window[1]:
            ax.plot([et, et], [ymin - 0.6, ymin - 0.1], color=TCOLOR[ec], lw=2.5 if ec == "R" else 1.5)
    ax.set_xlim(*window)
    ax.set_ylim(ymin - 0.7, min(np.nanmax(z[sel]), 6))
    ax.set_xlabel("time in session (s)")
    ax.set_ylabel("DA (z)")
    p = S["pick"]
    ax.set_title(f"{p.session}, {p.signal}: r(pre, held-out tail) {p.r:.2f}, {int(p.n)} trials "
                 f"({s.example_quantile:.0%} quantile of {len(tables['t6_example_candidates'])} candidates); "
                 f"display offset {off:+.2f}", loc="left", fontsize=8)
    hh = [plt.Line2D([], [], color=TCOLOR[c], lw=2.5) for c in "RU"]
    h0, l0 = ax.get_legend_handles_labels()
    ax.legend(h0 + hh, l0 + ["reward", "no reward"], frameon=False, loc="upper right", ncol=5, fontsize=7)
    _style_ax(ax)
    return fig


def plot_example_trials(tables, ax=None, settings: Settings = Settings(), records_path: str = RECORDS_PATH):
    """T6 (t4b): the example session trial by trial: pre-cue DA, the held-out tail (stage 6, gain fitted
    here) and the best line on Q_chosen (in sample), 10-trial running means."""
    ax, fig = _ax(ax, (11, 3.8))
    c = tables["t6_example_candidates"]
    p = c[c.pick].iloc[0]
    d = tables["_rows"]
    g = d[(d["session"] == p.session) & (d["signal"] == p.signal)].sort_values("trial")
    y = g["pre"].to_numpy(float); q = g["Q_chosen"].to_numpy(float); tl = g["tail_cue"].to_numpy(float)
    X = np.column_stack([np.ones_like(q), q]); qfit = X @ np.linalg.lstsq(X, y, rcond=None)[0]
    X = np.column_stack([np.ones_like(tl), tl]); tfit = X @ np.linalg.lstsq(X, y, rcond=None)[0]
    tr = g["trial"].to_numpy(int)
    sm = lambda v: pd.Series(v).rolling(10, center=True, min_periods=3).mean().to_numpy()
    ax.scatter(tr, y, s=5, color=SIGCOL["latNAcc"], alpha=0.25, lw=0)
    ax.plot(tr, sm(y), color=SIGCOL["latNAcc"], lw=1.8, label="pre-cue DA (10-trial mean)")
    ax.plot(tr, sm(tfit), color="k", lw=1.8, label=f"tail model (held out), r = {np.corrcoef(y, tl)[0, 1]:.2f}")
    ax.plot(tr, sm(qfit), color="#9e9ac8", lw=1.8, ls="--",
            label=f"best line on Q (fitted here), r = {np.corrcoef(y, q)[0, 1]:.2f}")
    ax.set_xlim(tr.min(), tr.max())
    lo, hi = np.nanpercentile(y, [1, 99])
    ax.set_ylim(lo, hi)
    ax.axhline(0, color="0.6", lw=0.6, ls=":")
    ax.set_xlabel("trial")
    ax.set_ylabel("pre-cue DA (z)")
    ax.set_title(f"{p.session}, {p.signal}: {len(g)} section 5 trials", loc="left", fontsize=8)
    ax.legend(frameon=False, loc="lower left", ncol=3, fontsize=7)
    _style_ax(ax)
    return fig


def plot_howto_history(tables, ax=None, settings: Settings = Settings(), records_path: str = RECORDS_PATH):
    """T6 (h1): the example trial: the 90 s before its go cue, past outcomes, the pre-cue window."""
    ax, fig = _ax(ax, (11, 4.0))
    s = settings
    S = _example(tables, s, records_path)
    i, _, _ = _pick_trial(S, s)
    g = S["g"]; cue = g.loc[i, "go_cue"]
    m = (S["t"] >= cue - 90) & (S["t"] <= cue + 1.5)
    x = S["t"][m] - cue
    ax.plot(x, S["z"][m], color=SIGCOL["latNAcc"], lw=0.5, alpha=0.25)
    ax.plot(x, S["zs"][m], color=SIGCOL["latNAcc"], lw=1.3)
    ax.axvspan(-1, 0, color="#ffd54f", alpha=0.6, lw=0)
    ax.axvline(0, color="k", lw=0.8)
    lag, c = _history(S, cue, s)
    ymin = -2.2
    for L, ty in zip(lag, c):
        xe = -s.ref_before_cue_s - L
        if xe >= -90:
            ax.plot([xe, xe], [ymin, ymin + 0.5], color=TCOLOR[ty], lw=3 if ty == "R" else 2)
    for k_, (L, ty) in enumerate(sorted([(L, ty) for L, ty in zip(lag, c) if L <= 40])[:3]):
        yy = ymin - 0.35 - 0.45 * k_
        ax.annotate("", xy=(-0.5 - L, yy), xytext=(-0.5, yy), arrowprops=dict(arrowstyle="<->", color="0.35", lw=0.8))
        ax.text(-0.5 - L / 2, yy + 0.07, f"{L:.0f} s", ha="center", fontsize=6, color="0.25")
    ax.set_xlim(-90, 1.5); ax.set_ylim(ymin - 1.6, 5.8)
    ax.set_xlabel("time from this trial's go cue (s)")
    ax.set_ylabel("DA (z)")
    ax.set_title(f"{S['pick'].session}, trial {int(g.loc[i, 'trial'])}: past outcomes and the pre-cue window "
                 "(yellow) being predicted", loc="left", fontsize=8)
    ax.legend([plt.Line2D([], [], color=TCOLOR[t], lw=3) for t in "RU"], ["reward", "no reward"], frameon=False,
              loc="upper left", ncol=2, fontsize=7)
    _style_ax(ax)
    return fig


def plot_howto_basis(tables, axs=None, settings: Settings = Settings(), records_path: str = RECORDS_PATH):
    """T6 (h2): the tent basis and the mouse's kernels as weights on it."""
    if axs is None:
        fig, axs = plt.subplots(1, 2, figsize=(11, 3.9))
    fig = axs[0].figure
    S = _example(tables, settings, records_path)
    kn = S["kn"]
    xs = np.exp(np.linspace(np.log(kn[0]), np.log(kn[-1]), 600))
    B = ib.tent(xs, kn)
    for k in range(len(kn)):
        axs[0].plot(xs, B[:, k], color="0.45", lw=1)
    axs[0].plot(kn, np.ones_like(kn), "o", color="k", ms=3)
    axs[0].set_title(f"{len(kn)} tents, one per node", loc="left", fontsize=8)
    axs[0].set_ylabel("weight of a lag on each node")
    for ty in "RUN":
        axs[1].plot(xs, B @ S["W"][ty], color=TCOLOR[ty], lw=2.2, label=TLABEL[ty])
        axs[1].plot(kn, S["W"][ty], "o", color=TCOLOR[ty], ms=4)
    axs[1].axhline(0, color="0.6", lw=0.6, ls=":")
    axs[1].set_title(f"kernel = fitted value at each node, joined (mouse {S['subj']}, all sessions)", loc="left",
                     fontsize=8)
    axs[1].set_ylabel("added to pre-cue DA (z)")
    axs[1].legend(frameon=False, fontsize=7)
    for a in axs:
        _logk(a, kn[0], kn[-1])
        a.set_xlabel("seconds since the outcome (log)")
        _style_ax(a)
    return fig


def plot_howto_sum(tables, axs=None, settings: Settings = Settings(), records_path: str = RECORDS_PATH):
    """T6 (h3): the example trial's prediction: each past outcome's kernel value at its lag, summed."""
    if axs is None:
        fig, axs = plt.subplots(1, 2, figsize=(11, 4.0), gridspec_kw=dict(width_ratios=[1.35, 1]))
    fig = axs[0].figure
    s = settings
    S = _example(tables, s, records_path)
    i, _, off = _pick_trial(S, s)
    g = S["g"]; cue = g.loc[i, "go_cue"]
    lag, c, v = _contrib(S, cue, s)
    kn = S["kn"]
    xs = np.exp(np.linspace(np.log(kn[0]), np.log(kn[-1]), 600))
    B = ib.tent(xs, kn)
    a = axs[0]
    for ty in "RU":
        a.plot(xs, B @ S["W"][ty], color=TCOLOR[ty], lw=1.8, alpha=0.8, label=TLABEL[ty] + " kernel")
    for L, ty, val in zip(lag, c, v):
        a.plot(max(L, kn[0]), val, "o", color=TCOLOR[ty], ms=7, mec="k", mew=0.6)
    a.axhline(0, color="0.6", lw=0.6, ls=":")
    _logk(a, kn[0] - 0.5, kn[-1])
    a.set_xlabel("seconds from each past outcome to this window (log)")
    a.set_ylabel("contribution (z)")
    a.legend(frameon=False, fontsize=7)
    b = axs[1]
    order = np.argsort(lag)
    top = order[:8]
    labels = [f"{TLABEL[c[j]]}, {lag[j]:.0f} s ago" for j in top]
    vals = list(v[top])
    labels += [f"{len(order) - 8} older outcomes", "session offset", "prediction (sum)", "observed"]
    vals += [v[order[8:]].sum(), off, v.sum() + off, g.loc[i, "pre"]]
    cols = [TCOLOR[c[j]] for j in top] + ["0.6", "0.8", "k", SIGCOL["latNAcc"]]
    y = np.arange(len(vals))[::-1]
    b.barh(y, vals, color=cols, height=0.7)
    for yy, val in zip(y, vals):
        b.text(val + (0.02 if val >= 0 else -0.02), yy, f"{val:+.2f}", va="center",
               ha="left" if val >= 0 else "right", fontsize=6)
    b.set_yticks(y, labels, fontsize=6)
    b.axvline(0, color="k", lw=0.6)
    b.set_xlabel("z")
    for a_ in axs:
        _style_ax(a_)
    return fig


def plot_howto_design(tables, axs=None, settings: Settings = Settings(), records_path: str = RECORDS_PATH):
    """T6 (h4): the design matrix for 40 consecutive trials (type x node columns) and the pre-cue level."""
    if axs is None:
        fig, axs = plt.subplots(1, 2, figsize=(11, 4.6), gridspec_kw=dict(width_ratios=[12, 1]))
    fig = axs[0].figure
    s = settings
    S = _example(tables, s, records_path)
    i, _, _ = _pick_trial(S, s)
    g = S["g"]
    kn = S["kn"]
    nk = len(kn)
    lo = max(0, i - 30)
    idx = list(range(lo, min(lo + 40, len(g))))

    def row(cue):
        lag, c = _history(S, cue, s)
        Wt = ib.tent(lag, kn)
        return np.concatenate([Wt[c == ty].sum(0) for ty in "RUN"])
    X = np.array([row(g.loc[j, "go_cue"]) for j in idx])
    y = g.loc[idx, "pre"].to_numpy(float)
    a = axs[0]
    im = a.imshow(X, aspect="auto", cmap="Greys", vmin=0, vmax=2.0, interpolation="nearest")   # clipped at 2
    for k, ty in enumerate("RUN"):
        a.axvline(nk * k - 0.5, color="w" if k else "k", lw=2)
        a.text(nk * k + nk / 2 - 0.5, -1.6, f"{TLABEL[ty]} nodes", ha="center", color=TCOLOR[ty], fontsize=7)
    a.set_yticks([0, len(idx) - 1], [f"trial {g.loc[idx[0], 'trial']}", f"trial {g.loc[idx[-1], 'trial']}"])
    a.set_xlabel("columns: summed tent weights of the past outcomes of each type (5 → 300 s per type)")
    a.set_ylim(len(idx) - 0.5, -2.5)
    fig.colorbar(im, ax=a, fraction=0.025, pad=0.01).set_label("summed weight (clipped at 2)")
    axs[1].imshow(y[:, None], aspect="auto", cmap="RdBu_r", vmin=-1.5, vmax=1.5, interpolation="nearest")
    axs[1].set_xticks([0], ["pre-cue\nDA"]); axs[1].set_yticks([])
    axs[1].set_ylim(len(idx) - 0.5, -2.5)
    return fig


def fig_example(tables, settings: Settings = Settings(), records_path: str = RECORDS_PATH):
    fig, axs = plt.subplots(2, 1, figsize=(11, 7.6))
    plot_example_session(tables, axs[0], settings, records_path)
    plot_example_trials(tables, axs[1], settings, records_path)
    fig.tight_layout()
    return fig


def fig_howto(tables, settings: Settings = Settings(), records_path: str = RECORDS_PATH):
    fig = plt.figure(figsize=(12, 16))
    gs = fig.add_gridspec(4, 2, height_ratios=[1, 1, 1, 1.1], width_ratios=[1.35, 1])
    plot_howto_history(tables, fig.add_subplot(gs[0, :]), settings, records_path)
    plot_howto_basis(tables, [fig.add_subplot(gs[1, 0]), fig.add_subplot(gs[1, 1])], settings, records_path)
    plot_howto_sum(tables, [fig.add_subplot(gs[2, 0]), fig.add_subplot(gs[2, 1])], settings, records_path)
    sub = gs[3, :].subgridspec(1, 2, width_ratios=[12, 1])
    plot_howto_design(tables, [fig.add_subplot(sub[0]), fig.add_subplot(sub[1])], settings, records_path)
    fig.tight_layout()
    return fig


def plot_switch_precue(tables, ax=None):
    """T8: Q_chosen slope and switch term of the pre-cue level per covariate set (DA, NE); mean +- SEM over mice,
    mice positive."""
    x = pd.concat([tables["t8_switch_precue_summary"], tables["t8_switch_precue_control_summary"]
                   .assign(covset=lambda v: v["covset"] + " (control rows)")]
                  + ([tables["t8_switch_precue_me_summary"].assign(covset=lambda v: v["covset"] + " (ME rows)")]
                     if "t8_switch_precue_me_summary" in tables else []), ignore_index=True)
    x = x[x["n_mice"] > 0]
    regs = [r for r in ("latNAcc", "PL") if r in set(x["region"])]
    terms = ["expected_reward", "switch", "prev_rewarded"] + (["me_pre"] if "me_pre" in set(x["term"]) else [])
    if ax is None:
        fig, axs = plt.subplots(len(regs), len(terms), figsize=(3.6 * len(terms), 4.6 * len(regs)), squeeze=False)
    else:
        axs = np.asarray(ax, dtype=object).reshape(len(regs), len(terms))
        fig = axs.flat[0].figure
    for i, reg in enumerate(regs):
        for j, term in enumerate(terms):
            a = axs[i, j]
            g = x[(x["region"] == reg) & (x["term"] == term)].reset_index(drop=True)
            a.bar(range(len(g)), g["mean"], yerr=g["sem"], color=SIGCOL[reg], capsize=2)
            for k, r in g.iterrows():
                a.text(k, 0, f"{int(r['n_pos'])}/{int(r['n_mice'])}", ha="center", va="bottom", fontsize=5, rotation=90)
            a.set_xticks(range(len(g)))
            a.set_xticklabels(g["covset"], rotation=60, ha="right", fontsize=5.5)
            a.axhline(0, color="0.6", lw=0.6)
            a.set_title(f"{SIGNAME[reg]}: {term}", fontsize=7, loc="left")
            _style_ax(a)
    fig.suptitle("T8. Pre-cue level ~ Q_chosen + position (+ set), switch rows (>= 5 switches per site x session); "
                 "mean ± SEM over mice", fontsize=8)
    fig.tight_layout()
    return fig


def fig_switch_precue(tables, settings=None, records_path=None):
    return plot_switch_precue(tables)


def plot_laterality(tables, ax=None):
    """T9: A, left-right correlations per mouse; B, left against right per measure (mice with both sides); C,
    contra minus ipsi per measure (DA all / both sides / one side, NE)."""
    agree, t = tables["t9_agreement"], tables["t9_tests"]
    site = tables["t9_site"]
    if ax is None:
        fig, axs = plt.subplots(1, 3, figsize=(15, 4.2), gridspec_kw=dict(width_ratios=[1, 1.2, 2.2]))
    else:
        axs = np.asarray(ax, dtype=object).ravel()
        fig = axs[0].figure
    a = axs[0]
    ms = sorted(agree["measure"].unique())
    for k, m in enumerate(ms):
        v = agree[agree["measure"] == m]["r"].to_numpy(float)
        a.scatter(np.full(len(v), k), v, s=10, color=SIGCOL["latNAcc"])
        a.plot([k - 0.25, k + 0.25], [v.mean()] * 2, color="k")
    a.set_xticks(range(len(ms)))
    a.set_xticklabels(ms, rotation=40, ha="right", fontsize=6)
    a.set_ylim(0.5, 1.0)
    a.set_title(f"A. DA left-right r ({agree['mouse'].nunique()} mice)", fontsize=7, loc="left")
    _style_ax(a)
    a = axs[1]
    b = site[(site["subset"] == "all") & site["both_sides"] & (site["region"] == "latNAcc") &
             site["measure"].isin(LAT_FIT_MEASURES)]
    for k, m in enumerate(LAT_FIT_MEASURES):
        w = b[b["measure"] == m].pivot(index="mouse", columns="side", values="value").dropna()
        a.scatter(w["L"], w["R"], s=10, label=m)
    lim = a.get_xlim()
    a.plot(lim, lim, color="0.6", lw=0.6)
    a.set_xlabel("left site", fontsize=7)
    a.set_ylabel("right site", fontsize=7)
    a.legend(frameon=False, fontsize=6)
    a.set_title("B. main slopes, left against right (DA, 9 mice)", fontsize=7, loc="left")
    _style_ax(a)
    a = axs[2]
    c = t[t["part"] == "C"].reset_index(drop=True)
    sets = [("latNAcc", "all"), ("latNAcc", "both sides"), ("latNAcc", "one side"), ("PL", "all")]
    meas = list(dict.fromkeys(c["measure"]))
    for k, (reg, ms_) in enumerate(sets):
        g = c[(c["region"] == reg) & (c["mice_set"] == ms_)].set_index("measure").reindex(meas)
        xx = np.arange(len(meas)) + (k - 1.5) * 0.2
        a.bar(xx, g["mean"], width=0.2, label=f"{SIGNAME[reg]}, {ms_}",
              color=[SIGCOL[reg]] if reg == "PL" else [plt.cm.Blues(0.4 + 0.2 * k)])
    a.set_xticks(range(len(meas)))
    a.set_xticklabels(meas, rotation=50, ha="right", fontsize=5.5)
    a.axhline(0, color="0.6", lw=0.6)
    a.legend(frameon=False, fontsize=6)
    a.set_title("C. contra minus ipsi choice (site → mouse)", fontsize=7, loc="left")
    _style_ax(a)
    fig.tight_layout()
    return fig


def fig_laterality(tables, settings=None, records_path=None):
    return plot_laterality(tables)


# ---- T10 is the reward tail movement? ----
T10_BINS_SHOW = ["5-8 s", "8-13 s", "13-20 s", "20-60 s", "5-20 s"]
T10_GROUP_COLOR = {"no reward, 0 licks": "#d9d9d9", "no reward, 1-2 licks": "#a6a6a6", "no reward, 3-5 licks": "#6e6e6e",
                   "no reward, 6+ licks": "#2b2b2b", "rewarded": TCOLOR["R"]}
T10_R1_YLABEL = {"latNAcc": "DA (z)", "PL": "NE (z)", "lick": "lick rate (licks/s)", "ME": "ME (SD above floor)"}


def _t10_xticks(a, bins):
    a.set_xticks(range(len(bins)))
    a.set_xticklabels([b.replace(" s", "") for b in bins], fontsize=7)
    a.set_xlabel("s from the previous outcome to the go cue", fontsize=8)
    a.axhline(0, color="k", lw=0.5)


def plot_t10_r1(tables, ax=None, var="latNAcc", xmax=12.0):
    """R1: outcome-aligned trace of ``var``, unrewarded trials by post-outcome licks, rewarded for reference."""
    ax, fig = _ax(ax)
    L = tables["t10_r1_traces"]
    L = L[(L["var"] == var) & (L["lag"] <= xmax)]
    for grp, col in T10_GROUP_COLOR.items():
        g = L[L["group"] == grp]
        if not len(g):
            continue
        m = g.groupby("lag")["value"].agg(["mean", "sem"])
        ax.plot(m.index, m["mean"], color=col, lw=1.6 if grp == "rewarded" else 1.2,
                label=f"{grp} ({g.subject.nunique()} mice)")
        ax.fill_between(m.index, m["mean"] - m["sem"], m["mean"] + m["sem"], color=col, alpha=0.2, lw=0)
    ax.axvline(0, color="k", lw=0.5, ls=":")
    ax.set_xlabel("s from the outcome (each trial cut at the next go cue)", fontsize=8)
    ax.set_ylabel(T10_R1_YLABEL.get(var, var), fontsize=8)
    ax.set_title(f"R1 {SIGNAME.get(var, var)}: no reward, by licks 0-5 s", fontsize=9)
    if var == "latNAcc":
        ax.legend(fontsize=6, frameon=False)
    return fig


def plot_t10_still(tables, ax=None, region="latNAcc"):
    """A: the tail by time bin, unrestricted and on still trials (and each condition alone)."""
    ax, fig = _ax(ax)
    S = tables["t10_a_summary"]
    S = S[(S["region"] == region) & (S["binning"] == "bins")]
    vs = [v for v in S["variant"].unique() if v == "unrestricted" or v.startswith("both (ME 3") or "only" in v]
    cols = {"unrestricted": "k", "no late lick only": "#56B4E9", "low ME only (3 s)": "#999999"}
    for i, vn in enumerate(vs):
        g = S[S["variant"] == vn].set_index("tbin").reindex(T10_BINS_SHOW)
        x = np.arange(len(T10_BINS_SHOW)) + (i - (len(vs) - 1) / 2) * 0.17
        c = cols.get(vn, SIGCOL[region])
        ax.errorbar(x, g["mean"], g["sem"], fmt="o", ms=4, color=c, lw=1,
                    label=f"{vn} ({int(np.nanmax(g['mice']))} mice)")
    _t10_xticks(ax, T10_BINS_SHOW)
    ax.set_ylabel(f"{SIGNAME[region]} pre-cue level, after reward - after no reward (z)", fontsize=7)
    ax.set_title("A: tail on still trials", fontsize=9)
    ax.legend(fontsize=6, frameon=False)
    return fig


def plot_t10_dose(tables, ax=None, region="latNAcc", dose="lick_post"):
    """B: the tail by within-session third of a post-outcome dose (previous trial rewarded)."""
    ax, fig = _ax(ax)
    S = tables["t10_b_thirds"]
    S = S[(S["region"] == region) & (S["dose"] == dose)]
    shades = {1.0: "#f3d28f", 2.0: "#E69F00", 3.0: "#8a5f00"}
    for i, th in enumerate(sorted(S["third"].unique())):
        g = S[S["third"] == th].set_index("tbin").reindex(T10_BINS_SHOW)
        x = np.arange(len(T10_BINS_SHOW)) + (i - 1) * 0.2
        dv = g.loc["5-20 s", "dose_value"]
        ax.errorbar(x, g["mean"], g["sem"], fmt="o", ms=4, color=shades.get(th, "k"), lw=1,
                    label=f"third {int(th)} (mean {dv:.2f})")
    _t10_xticks(ax, T10_BINS_SHOW)
    sl = tables["t10_b_slopes"]
    sl = sl[(sl["region"] == region) & (sl["dose"] == dose) & (sl["measure"] == "slope")].iloc[0]
    ax.set_ylabel(f"{SIGNAME[region]} tail (z)", fontsize=8)
    ax.set_title(f"B: {T10_DOSES[dose]}\nslope {sl['mean']:+.3f} z/SD, {sl['mice_pos']}/{sl['mice']} mice, "
                 f"p {sl['p']:.2g}", fontsize=8)
    ax.legend(fontsize=6, frameon=False)
    return fig


T10_C_MAIN = [("pre", "observed", "k"),
              ("C1", "transfer, joint fit with reward terms", SIGCOL["latNAcc"]),
              ("C1, held-out reward prediction as covariate", "transfer, stage's held-out reward prediction as covariate",
               "#56B4E9"),
              ("C1, held-out reward prediction as offset", "transfer, held-out reward prediction as offset", "#9ecae1")]
T10_C_ALL = T10_C_MAIN + [("C1, reward-free movement only", "joint-fit weights on reward-free movement only", "#CC79A7"),
                          ("C2 (no reward 30 s)", "C2 (unstable): no reward in 30 s", "#009E73"),
                          ("C2 (no earned reward 30 s)", "C2 (unstable): no earned reward in 30 s", "#7fcfb5")]


def plot_t10_transfer(tables, ax=None, region="latNAcc", show=None, title="C: tail predicted by movement"):
    """C: observed tail against the tail of the DA that movement predicts (variants in ``show``) and the shifted
    control (range over 10 shifts)."""
    ax, fig = _ax(ax)
    show = T10_C_MAIN if show is None else show
    S = tables["t10_c_summary"]
    S = S[S["region"] == region]
    items = show + [("shift", "joint fit, movement shifted 60-600 s (10 shifts, range)", "#999999")]
    n = len(items)
    for i, (q, lab, c) in enumerate(items):
        x = np.arange(len(T10_BINS_SHOW)) + (i - (n - 1) / 2) * 0.8 / n
        if q == "shift":
            g = S[S["quantity"].str.startswith("shift")].groupby("tbin")["tail_mean"].agg(["mean", "min", "max"])
            g = g.reindex(T10_BINS_SHOW)
            ax.errorbar(x, g["mean"], [g["mean"] - g["min"], g["max"] - g["mean"]], fmt="s", ms=3, color=c, lw=1,
                        label=lab)
            continue
        g = S[S["quantity"] == q].set_index("tbin").reindex(T10_BINS_SHOW)
        sh = g.loc["5-20 s", "share_ratio_of_means"] if q != "pre" else np.nan
        ax.errorbar(x, g["tail_mean"], g["tail_sem"], fmt="o", ms=4, color=c, lw=1,
                    label=f"{lab}" + (f": {100 * sh:.0f} % at 5-20 s" if np.isfinite(sh) else "")
                    + f" ({int(np.nanmax(g['mice']))} mice)")
    _t10_xticks(ax, T10_BINS_SHOW)
    ax.set_ylabel(f"{SIGNAME[region]} tail (z)", fontsize=8)
    ax.set_title(title, fontsize=9)
    ax.legend(fontsize=6, frameon=False)
    return fig


def plot_t10_still_matched(tables, ax=None, region="latNAcc"):
    """A: the tail unrestricted, with pre-cue ME matched (with and without the no-late-lick rule on both sides) and
    thresholded (no late lick + lowest ME third); cells in unique trials."""
    ax, fig = _ax(ax)
    S = tables["t10_a_matched"]
    S = S[S["region"] == region]
    items = [("unrestricted", "unrestricted", "k"),
             ("ME-matched (3 s)", "pre-cue ME matched", "#56B4E9"),
             ("ME-matched (3 s) + no late lick", "ME matched + no late lick", SIGCOL[region]),
             ("thresholded: no late lick + lowest ME third (3 s)", "thresholded: no late lick + lowest ME third", "#999999")]
    for i, (vn, lab, c) in enumerate(items):
        g = S[S["variant"] == vn].set_index("tbin").reindex(T10_BINS_SHOW)
        x = np.arange(len(T10_BINS_SHOW)) + (i - 1.5) * 0.17
        sh = g.loc["5-20 s", "share_ratio_of_means"]
        ax.errorbar(x, g["mean"], g["sem"], fmt="o", ms=4, color=c, lw=1,
                    label=f"{lab}: {100 * sh:.0f} % at 5-20 s ({int(g.loc['5-20 s', 'mice'])} mice)")
    _t10_xticks(ax, T10_BINS_SHOW)
    ax.set_ylabel(f"{SIGNAME[region]} tail (z)", fontsize=8)
    ax.set_title("A: tail with pre-cue movement matched or thresholded", fontsize=9)
    ax.legend(fontsize=6, frameon=False)
    return fig


def plot_t10_r1_adjusted(tables, ax=None, region="latNAcc"):
    """R1 adjusted: DA 5-10 s after the outcome, each lick group and rewarded trials minus unrewarded 1-2-lick trials,
    under each covariate set (mean +- SEM over mice)."""
    ax, fig = _ax(ax)
    S = tables["t10_r1_adjusted"]
    S = S[(S["region"] == region) & (S["split"] == "all")]
    groups = ["no reward, 0 licks", "no reward, 3-5 licks", "no reward, 6+ licks", "rewarded"]
    sets = [("site x session only", "#bbbbbb"), ("+ previous outcome", "#56B4E9"),
            ("+ previous outcome + reward-tail load + Q_chosen + trial position", SIGCOL[region])]
    for i, (cs, c) in enumerate(sets):
        g = S[S["covariates"] == cs].set_index("group").reindex(groups)
        x = np.arange(len(groups)) + (i - 1) * 0.22
        ax.errorbar(x, g["mean"], g["sem"], fmt="o", ms=4, color=c, lw=1, label=cs)
    ax.set_xticks(range(len(groups)))
    ax.set_xticklabels([g.replace("no reward, ", "no reward\n") for g in groups], fontsize=7)
    ax.axhline(0, color="k", lw=0.5)
    ax.set_ylabel(f"{SIGNAME[region]} 5-10 s after the outcome,\nminus no reward with 1-2 licks (z)", fontsize=8)
    ax.set_title("R1: licking without reward, adjusted", fontsize=9)
    ax.legend(fontsize=6, frameon=False)
    return fig


def plot_t10_weights(tables, ax=None, region="latNAcc", kind="lick"):
    """C: movement weights by lag (z per lick, or per SD of ME): joint fit and held-out reward prediction as covariate,
    mean +- SEM over mice."""
    ax, fig = _ax(ax)
    K = tables["t10_c_weights"]
    K = K[(K["region"] == region) & (K["kind"] == kind)]
    cols = {"C1": SIGCOL[region], "C1, held-out reward prediction as covariate": "#56B4E9"}
    for i, (fit, c) in enumerate(cols.items()):
        g = K[K["fit"] == fit]
        lags = list(g["lag"])
        x = np.arange(len(lags)) + (i - 1) * 0.2
        ax.errorbar(x, g["mean"], g["sem"], fmt="o-", ms=3, color=c, lw=1, label=f"{fit} ({int(g['mice'].max())} mice)")
    ax.set_xticks(range(len(lags)))
    ax.set_xticklabels([l.replace(" s", "") for l in lags], fontsize=7, rotation=45)
    ax.set_xlabel("lag bin, s before the go cue (0-1 = pre-cue window)", fontsize=8)
    ax.set_ylabel(f"{SIGNAME[region]} z per lick" if kind == "lick" else f"{SIGNAME[region]} z per SD of ME", fontsize=8)
    ax.axhline(0, color="k", lw=0.5)
    ax.set_title(f"C: {kind} weights", fontsize=9)
    ax.legend(fontsize=6, frameon=False)
    return fig


def plot_t10_raw_hist(tables, ax=None, measure="lick_post"):
    """R0: distribution of a previous-trial movement measure after a reward and after no reward (share of trials)."""
    ax, fig = _ax(ax)
    H = tables["t10_r0_hist"]
    D = tables["t10_r0_dist"]
    H = H[H["measure"] == measure]
    for pv, c in (("no reward", TCOLOR["U"]), ("reward", TCOLOR["R"])):
        g = H[H["prev"] == pv]
        d = D[(D["measure"] == measure) & (D["prev"] == pv) & (D["tbin"] == "all")].iloc[0]
        ax.step(g["lo"], g["share"], where="post", color=c, lw=1.4,
                label=f"after {pv}: mouse mean {d['mouse_mean']:.2f} ({int(d['trials'])} trials, {int(d['mice'])} mice)")
    lab = D[D["measure"] == measure]["label"].iloc[0]
    ax.set_xlabel(lab, fontsize=7)
    ax.set_ylabel("share of trials", fontsize=8)
    ax.legend(fontsize=6, frameon=False)
    return fig


def plot_t10_no_late_lick(tables, ax=None):
    """R0: share of trials without a lick from 5 s after the outcome to the go cue, by time bin."""
    ax, fig = _ax(ax)
    D = tables["t10_r0_dist"]
    D = D[(D["measure"] == "no_late_lick") & (D["tbin"] != "all")]
    bins = T10_BINS_SHOW[:4]
    for i, (pv, c) in enumerate((("no reward", TCOLOR["U"]), ("reward", TCOLOR["R"]))):
        g = D[D["prev"] == pv].set_index("tbin").reindex(bins)
        ax.errorbar(np.arange(len(bins)) + (i - 0.5) * 0.2, g["mouse_mean"], g["mouse_sem"], fmt="o", color=c, ms=4,
                    label=f"after {pv}")
    _t10_xticks(ax, bins)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("share without a late lick (mouse mean)", fontsize=8)
    ax.legend(fontsize=6, frameon=False)
    return fig


def fig_t10_raw(tables, settings=None, records_path=None):
    fig, axs = plt.subplots(2, 3, figsize=(14, 7.5))
    for a, m in zip(axs.flat, ["lick_post", "last_lick", "me_post", "me_pre3", "licks_pre1"]):
        plot_t10_raw_hist(tables, a, m)
    plot_t10_no_late_lick(tables, axs.flat[5])
    fig.suptitle("T10 R0: movement after the previous outcome (unique trials of the analysis rows, 258 sessions)",
                 fontsize=10)
    fig.tight_layout()
    return fig


def fig_t10_tail_movement(tables, settings=None, records_path=None):
    """T10 main: R1 traces and the adjusted comparison; A matched against thresholded; C transfer; the weights."""
    fig, axs = plt.subplots(2, 4, figsize=(21, 9.5))
    for a, v in zip(axs[0, :3], ["latNAcc", "lick", "ME"]):
        plot_t10_r1(tables, a, v)
    plot_t10_r1_adjusted(tables, axs[0, 3])
    plot_t10_still_matched(tables, axs[1, 0])
    plot_t10_transfer(tables, axs[1, 1])
    plot_t10_weights(tables, axs[1, 2], kind="lick")
    plot_t10_weights(tables, axs[1, 3], kind="ME")
    fig.suptitle("T10: is the DA reward tail movement? (DA latNAcc, 15 mice)", fontsize=11)
    fig.tight_layout()
    return fig


def fig_t10_supp(tables, settings=None, records_path=None):
    """T10 supporting: B dose panels, the thresholded A variants, every C variant (C2 labelled unstable)."""
    fig, axs = plt.subplots(2, 3, figsize=(17, 9.5))
    plot_t10_dose(tables, axs[0, 0], dose="lick_post")
    plot_t10_dose(tables, axs[0, 1], dose="me_post")
    plot_t10_dose(tables, axs[0, 2], dose="me_pre3")
    plot_t10_dose(tables, axs[1, 0], dose="last_lick")
    plot_t10_still(tables, axs[1, 1])
    plot_t10_transfer(tables, axs[1, 2], show=T10_C_ALL, title="C: every variant (C2 unstable)")
    fig.suptitle("T10 supporting: dose within rewarded trials (B), thresholded stillness (A), C variants", fontsize=11)
    fig.tight_layout()
    return fig


TAIL_FIGURES = (("t1_movement_control", fig_movement_control), ("t1_movement_variants", fig_movement_variants),
                ("t2_psth_by_q", fig_psth_by_q),
                ("t3_variance", fig_variance), ("t4_tail_summary", fig_tail_summary),
                ("t5_post_outcome", fig_post_outcome), ("t5_post_outcome_long_iti", fig_post_outcome_long_iti),
                ("t6_example", fig_example), ("t6_howto", fig_howto),
                ("t8_switch_precue", fig_switch_precue), ("t9_laterality", fig_laterality),
                ("t10_tail_movement", fig_t10_tail_movement), ("t10_supp", fig_t10_supp), ("t10_raw", fig_t10_raw))


# --------------------------------------------------------------------------------------
# Usage (from code/dane, after ``python -m analysis.precue_state``):
#       python -m analysis.precue_state_supp [--out-dir /root/capsule/scratch/dane/reorg]  (--out: alias)
#           --part fip19   the fip_19 port and step 2 controls only (writes <out>/precue_state/supp/)
#           --part tail    the tail sections T1-T6 only (writes <out>/precue_state/supp_tail/)
#           --part all     both (default)
#           --stage-dir    where precue_state's tables are (default <out>/precue_state)
#           --sections     tail sections to run (movement_control psth_by_q variance tail_summary post_outcome example
#                          tail_gain switch_precue laterality tail_movement)
#           --legacy-lick-smooth   the lick rate before 2026-12-17 (0.5 s running mean) in T5 and panel 4b's view
#           --legacy-wip   the WIP's reward tail (stage 6's stored tail_cue) in the T1 comparison
#   Notebook:
#       sp = importlib.import_module("analysis.precue_state_supp")
#       res = sp.run(pd.read_parquet(".../trials.parquet"), pd.read_parquet(".../site_trials.parquet"),
#                    pd.read_csv(".../cue_traces.csv"))
#       R = sp.run_tail(sp.Settings(), stage_dir=".../precue_state", sections=["movement_control"])
#       fig = sp.plot_movement_control(R, region="latNAcc")
#   Outputs: <out>/precue_state/supp/<table>.csv and supp_<figure>.png;
#            <out>/precue_state/supp_tail/<table>.csv, t1_rows.parquet, t*.png, settings.json.
#   Inputs of the tail part: precue_state's tables, the record cache RECORDS_PATH (M-9's), DATA_DIR's df_trials.
# --------------------------------------------------------------------------------------
if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Stage 6 supporting: pre-cue level, readiness, reward history, tail")
    ap.add_argument("--out-dir", "--out", dest="out_dir", default=OUT_DIR)   # --out kept as an alias
    ap.add_argument("--part", default="all", choices=["fip19", "tail", "all"])
    ap.add_argument("--stage-dir", default=None)
    ap.add_argument("--records", default=RECORDS_PATH)
    ap.add_argument("--data-dir", default=DATA_DIR)
    ap.add_argument("--sections", nargs="*", default=None, choices=list(TAIL_SECTIONS))
    ap.add_argument("--legacy-wip", action="store_true")
    ap.add_argument("--legacy-lick-smooth", action="store_true")
    ap.add_argument("--n-jobs", type=int, default=4)
    ap.add_argument("--overwrite", action="store_true",
                    help="allow writing into an existing stage folder under scratch/dane/reorg")
    a = ap.parse_args()
    if a.part in ("fip19", "all"):
        main(a.out_dir, overwrite=a.overwrite)
    if a.part in ("tail", "all"):
        st_ = LEGACY_WIP if a.legacy_wip else (LEGACY_LICK_SMOOTH if a.legacy_lick_smooth else Settings())
        main_tail(a.out_dir, st_, a.stage_dir, a.records, a.data_dir,
                  a.sections, a.n_jobs, overwrite=a.overwrite)
