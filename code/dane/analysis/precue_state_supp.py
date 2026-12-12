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
import os
import time
import warnings

import matplotlib
import matplotlib.axes
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

from shared import signal as su
from shared import stats as st
from shared import style as sty

NAME = "precue_state"
OUT_DIR = "/root/capsule/scratch/dane/reorg"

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


def main(out_dir: str = OUT_DIR, seed: int = SEED, verbose: bool = True) -> dict:
    """Read ``<out_dir>/precue_state/`` (written by ``precue_state.main``), run, and write the
    tables and figures to ``<out_dir>/precue_state/supp/``."""
    matplotlib.use("Agg")
    warnings.filterwarnings("ignore", message="Mean of empty slice")
    t0 = time.time()
    src = os.path.join(out_dir, NAME)
    out = os.path.join(src, "supp")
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


# --------------------------------------------------------------------------------------
# Usage (from code/dane, after ``python -m analysis.precue_state``):
#       python -m analysis.precue_state_supp [--out-dir /root/capsule/scratch/dane/reorg]  (--out: alias)
#   Notebook:
#       sp = importlib.import_module("analysis.precue_state_supp")
#       res = sp.run(pd.read_parquet(".../trials.parquet"), pd.read_parquet(".../site_trials.parquet"),
#                    pd.read_csv(".../cue_traces.csv"))
#   Outputs: <out>/precue_state/supp/<table>.csv and supp_<figure>.png.
# --------------------------------------------------------------------------------------
if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Stage 6 supporting: pre-cue level, readiness and reward history")
    ap.add_argument("--out-dir", "--out", dest="out_dir", default=OUT_DIR)   # --out kept as an alias
    a = ap.parse_args()
    main(a.out_dir)
