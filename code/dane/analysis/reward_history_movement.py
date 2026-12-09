"""M-8 ``reward_history_movement``: reward-history kernels and within-outcome RPE slopes of DA, NE
and ME, with and without movement (ME) and lick covariates.

Question (plan D.4 first item, D.2): do the DA / NE outcome responses' reward-history weights
(Bayer & Glimcher style: response on trial t regressed on rewards at t, t-1, ..., t-6) survive
covariates for the movement and licking in the same window, and does ME itself have a
reward-history kernel?

Two definitions of the response (plan open decision 3; Matt 2026-12-09: run and report both):

``a`` (co-authors')
    the asset's ``data_z`` in a window from the choice lick minus its mean over -1 to 0 s before
    the go cue (the asset's ``data_z_<channel>_baseline`` columns; checked equal). Windows
    0-2 s (``a_full_0_2``, ``bayer_glimcher``) and 0.33-1.5 s (``a_auc_0.33_1.5``, close to the
    0.3-1.5 s AUC of Rachel's slides and the asset's ``avg_data_z_norm_*_0.33_1.5_choice``).
    Computed here from ``df_fip`` (:func:`build_defa`), cached.
``b`` (ours)
    the S-4 table (:mod:`shared.trial_table`): z-scored dF/F, window minus the trial's pre-cue
    baseline, windows early / late / full / Rachel 0.33-1 / 0.33-1.5 / method-A ``data_A``.

ME has no ``data_z``; its ``a`` columns are S-4's ``full_0_2_bs`` and ``rachel_0.33_1.5_bs``.

Kernel model (per site x session, OLS): ``y ~ 1 + R_t + R_{t-1} + ... + R_{t-6} [+ covariates]``,
``R`` = earned reward over the session's full trial sequence (ignored and auto-water trials
count as 0). Rachel's ``regression_choice_time_vs_reward`` (``rachel_analysis_utils``) fits
the same lags without an intercept; that variant is run for definition ``a`` as ``model =
"no_intercept"``. Covariate sets: :data:`KERNEL_COVSETS`.

RPE model (per site x session): :func:`shared.task_model.fit_rpe_terms` with ``rt`` and
``trial_frac`` as nuisance (as M-7), plus :data:`RPE_COVSETS`.

Averaging: session -> site -> mouse; Wilcoxon over mice.
"""
from __future__ import annotations

import argparse
import json
import os
import time
import warnings
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from shared import config as cfg
from shared import stats as st
from shared import style as sty
from shared import task_model as tm

DATA_DIR = "/root/capsule/data/DANE_bilateral"
ME_ROOT = "/root/capsule/data/fip_motion_energy_aligned"
TABLE_DIR = "/root/capsule/scratch/dane/s4/trial_table"
ME_TRACE = "ME_bottom"
N_LAGS = 6                                   # rewards t .. t-6 (Rachel's max_lag=6)
LAG_COLS = [f"R{k}" for k in range(N_LAGS + 1)]
HIST_COLS = LAG_COLS[1:]
MIN_TRIALS = 50                              # per site x session fit
MIN_RPE_SD = 0.05                            # M-7's flat-RPE rule
RPE_COL = "RPE_earned"
RPE_NUISANCE = ["rt", "trial_frac"]

#: definition a: data_z windows, s from the choice lick; baseline -1..0 s before the go cue
DEFA_BASELINE = (-1.0, 0.0)
DEFA_WINDOWS = {"a_full_0_2": (0.0, 2.0), "a_auc_0.33_1.5": (0.33, 1.5)}
#: S-4 column that stands in for each definition-a window (ME covariate, lick count, ME's own y)
DEFA_TO_S4 = {"a_full_0_2": "full_0_2", "a_auc_0.33_1.5": "rachel_0.33_1.5"}
B_WINDOWS = ["early_0_0.5", "late_0.5_2", "full_0_2", "rachel_0.33_1", "rachel_0.33_1.5", "data_A"]
YCOLS = list(DEFA_WINDOWS) + B_WINDOWS
DEFINITION = {**{w: "a" for w in DEFA_WINDOWS}, **{w: "b" for w in B_WINDOWS}}

KERNEL_COVSETS = {
    "none": [],
    "+ME": ["cov_me"],
    "+licks": ["cov_licks"],
    "+ME+licks": ["cov_me", "cov_licks"],
    "+RT": ["rt"],
    "+ME+licks+RT": ["cov_me", "cov_licks", "rt"],
}
#: ME as the dependent variable: ME cannot be its own covariate
ME_KERNEL_COVSETS = {k: v for k, v in KERNEL_COVSETS.items() if "cov_me" not in v}
RPE_COVSETS = {"none": [], "+ME": ["cov_me"], "+licks": ["cov_licks"],
               "+ME+licks": ["cov_me", "cov_licks"]}
RPE_TERMS = ["reward", "rpe_rew", "rpe_unrew"]

REGIONS = ["latNAcc", "PL", "medNAcc", "ME"]
REGION_LABEL = {"latNAcc": "DA latNAcc", "PL": "NE PL", "medNAcc": "DA medNAcc", "ME": "ME bottom"}
ME_COLOR = "#CC79A7"
REGION_COLOR = {"latNAcc": sty.region_color["latNAcc"], "PL": sty.region_color["PL"],
                "medNAcc": "#56B4E9", "ME": ME_COLOR}
COVSET_COLOR = {"none": "0.15", "+ME": ME_COLOR, "+licks": "#E69F00", "+ME+licks": "#D55E00",
                "+RT": "#0072B2", "+ME+licks+RT": "#009E73"}


# --------------------------------------------------------------------------------------
# definition a: data_z windows from df_fip
# --------------------------------------------------------------------------------------
def _interval_means(ts, z, starts, ends):
    """Mean of ``z`` over samples with ``start <= t < end`` for each interval (NaN if none)."""
    order = np.argsort(ts, kind="stable")
    ts, z = ts[order], z[order]
    ok = np.isfinite(z)
    cs = np.r_[0.0, np.cumsum(np.where(ok, z, 0.0))]
    cn = np.r_[0, np.cumsum(ok)]
    i0 = np.searchsorted(ts, starts, "left")
    i1 = np.searchsorted(ts, ends, "left")
    n = cn[i1] - cn[i0]
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(n > 0, (cs[i1] - cs[i0]) / n, np.nan)


def defa_session(path):
    """Definition-a values of one session folder: one row per trial x channel with ``pre``
    (mean ``data_z`` -1..0 s before the go cue), ``<w>_raw`` (mean ``data_z`` in each
    :data:`DEFA_WINDOWS` window from the choice lick) and ``<w>`` (= raw - pre), plus the
    asset's own baseline column where present (``asset_pre``, for the check)."""
    tr = pd.read_parquet(os.path.join(path, "df_trials.parquet"))
    fip = pd.read_parquet(os.path.join(path, "df_fip.parquet"),
                          columns=["timestamps", "data_z", "event"])
    gc = tr["goCue_start_time_in_session"].to_numpy(float)
    ch_t = tr["choice_time_in_session"].to_numpy(float) if "choice_time_in_session" in tr \
        else np.full(len(tr), np.nan)
    out = []
    for ch, g in fip.groupby("event"):
        ts, z = g["timestamps"].to_numpy(float), g["data_z"].to_numpy(float)
        d = pd.DataFrame({"ses_idx": tr["ses_idx"].to_numpy(), "trial": tr["trial"].to_numpy(),
                          "signal": ch})
        d["pre"] = _interval_means(ts, z, gc + DEFA_BASELINE[0], gc + DEFA_BASELINE[1])
        for w, (a, b) in DEFA_WINDOWS.items():
            raw = _interval_means(ts, z, ch_t + a, ch_t + b)
            d[f"{w}_raw"] = raw
            d[w] = raw - d["pre"]
        col = f"data_z_{ch}_baseline"
        d["asset_pre"] = tr[col].to_numpy(float) if col in tr else np.nan
        out.append(d)
    return pd.concat(out, ignore_index=True) if out else None


def _session_dirs(data_dir):
    rows = []
    for subj in sorted(os.listdir(data_dir)):
        p = os.path.join(data_dir, subj)
        if os.path.isdir(p) and subj.isdigit():
            for s in sorted(os.listdir(p)):
                q = os.path.join(p, s)
                if os.path.isfile(os.path.join(q, "df_fip.parquet")):
                    rows.append(q)
    return rows


def build_defa(data_dir=DATA_DIR, cache=None, n_jobs=6):
    """Definition-a table for every session of ``data_dir`` (cached at ``cache``)."""
    if cache and os.path.exists(cache):
        return pd.read_parquet(cache)
    dirs = _session_dirs(data_dir)
    with ProcessPoolExecutor(n_jobs) as ex:
        parts = [p for p in ex.map(defa_session, dirs) if p is not None]
    d = pd.concat(parts, ignore_index=True)
    if cache:
        os.makedirs(os.path.dirname(cache), exist_ok=True)
        d.to_parquet(cache)
    return d


# --------------------------------------------------------------------------------------
# selection and the per-trial frame
# --------------------------------------------------------------------------------------
def poor_fit_sessions(data_dir=DATA_DIR):
    """Sessions flagged ``poor_model_fit`` in any ``df_sess_*.csv`` row of ``data_dir``."""
    files = [os.path.join(data_dir, f) for f in sorted(os.listdir(data_dir))
             if f.startswith("df_sess_") and f.endswith(".csv") and "agg" not in f]
    d = pd.concat([pd.read_csv(f, usecols=lambda c: c in ("ses_idx", "poor_model_fit"))
                   for f in files], ignore_index=True)
    flag = d.groupby("ses_idx")["poor_model_fit"].apply(lambda x: bool(x.fillna(False).astype(bool).any()))
    return set(flag.index[flag])


def load_s4(table_dir=TABLE_DIR):
    from shared import trial_table as s4
    trials, signals = s4.load(table_dir)
    trials = trials.sort_values(["ses_idx", "trial"]).reset_index(drop=True)
    k = trials.groupby("ses_idx").cumcount()
    n = trials.groupby("ses_idx")["trial"].transform("size")
    trials["trial_frac"] = k / np.maximum(n - 1, 1)
    r = trials["rewarded"].astype(float)
    for j in range(N_LAGS + 1):
        trials[f"R{j}"] = r.groupby(trials["ses_idx"]).shift(j)
    return trials, signals, s4.load_windows(table_dir)


def select(table, me_ok, need_me, me_site=False, log=None):
    """Site rule (shared.sites); returns ``keep`` = (ses_idx, signal) rows and the sites."""
    from shared.sites import select_sites_with_me
    if not me_site:
        sites, _, chans = select_sites_with_me(table, me_ok, need_me=need_me, log=log)
        keep = pd.DataFrame([(s, cfg.fip_key(c)) for s, cs in chans.items() for c in cs],
                            columns=["ses_idx", "signal"])
        return keep, sites
    rmap = dict(cfg.REGION_MAP)
    rmap[ME_TRACE] = "ME"
    sites, _, chans = select_sites_with_me(
        table, me_ok, need_me=True, me_channel=ME_TRACE, region_map=rmap,
        channel_order=list(cfg.CHANNEL_ORDER) + [cfg.fip_key(ME_TRACE)], regions=["ME"], log=log)
    keep = pd.DataFrame([(s, ME_TRACE) for s, cs in chans.items()
                         if ME_TRACE in [cfg.fip_key(c) for c in cs]], columns=["ses_idx", "signal"])
    return keep, sites


def _count(log, step, d):
    log.append(dict(step=step, rows=len(d), sites=d["site"].nunique() if "site" in d else np.nan,
                    sessions=d["ses_idx"].nunique(), mice=d["subject"].nunique(),
                    trials=d[["ses_idx", "trial"]].drop_duplicates().shape[0]))


def frame(trials, signals, defa, keep, log, label):
    """One row per site x session x trial for the (ses_idx, signal) in ``keep``: kept trials
    with all reward lags; every response column of :data:`YCOLS` and, per column, the
    covariates ``me__<y>`` (ME_bottom in the matching window) and ``lk__<y>`` (licks in it)."""
    bcols = [f"{w}_bs" for w in B_WINDOWS]
    sg = signals.merge(keep.drop_duplicates(), on=["ses_idx", "signal"])
    sg = sg[["ses_idx", "trial", "subject", "site", "region", "signal", "baseline_precue"] + bcols]
    sg = sg.rename(columns={f"{w}_bs": w for w in B_WINDOWS})
    tcols = ["ses_idx", "trial", "kept", "responded", "auto_water", "after_auto_water", "rewarded",
             RPE_COL, "Q_chosen", "rt", "trial_frac"] + LAG_COLS + \
        [c for c in trials.columns if c.startswith("licks_")]
    d = sg.merge(trials[tcols], on=["ses_idx", "trial"], how="left")
    is_me = d["region"] == "ME"
    d.loc[is_me, "site"] = d.loc[is_me, "subject"].astype(str) + "|" + d.loc[is_me, "signal"]
    # definition a
    da = defa[["ses_idx", "trial", "signal", "pre"] + list(DEFA_WINDOWS)].rename(columns={"pre": "pre_a"})
    d = d.merge(da, on=["ses_idx", "trial", "signal"], how="left")
    for w, s4w in DEFA_TO_S4.items():  # ME has no data_z: its a-columns are S-4's
        d.loc[is_me, w] = d.loc[is_me, s4w]
    # ME_bottom covariate per response column
    me = signals.loc[signals["signal"] == ME_TRACE, ["ses_idx", "trial"] + bcols]
    me = me.rename(columns={f"{w}_bs": f"me__{w}" for w in B_WINDOWS})
    for w, s4w in DEFA_TO_S4.items():
        me[f"me__{w}"] = me[f"me__{s4w}"]
    d = d.merge(me, on=["ses_idx", "trial"], how="left")
    for w in YCOLS:
        s4w = DEFA_TO_S4.get(w, w)
        if s4w == "data_A":
            reg = d["region"].map(lambda r: ME_TRACE if r == "ME" else r)
            d[f"lk__{w}"] = np.nan
            for r in reg.unique():
                m = reg == r
                d.loc[m, f"lk__{w}"] = d.loc[m, f"licks_data_A_{r}"]
        else:
            d[f"lk__{w}"] = d[f"licks_{s4w}"]
    p = f"{label}: "
    _count(log, p + "site x session x trial rows", d)
    _count(log, p + "  responded", d[d["responded"]])
    d = d[d["kept"]]
    _count(log, p + "  kept (responded, no auto water, not after auto water)", d)
    d = d.dropna(subset=LAG_COLS)
    _count(log, p + f"  with rewards t..t-{N_LAGS} (first {N_LAGS} trials of a session out)", d)
    return d.reset_index(drop=True)


# --------------------------------------------------------------------------------------
# raw: response by current outcome x previous outcomes
# --------------------------------------------------------------------------------------
def history_raw(d, y, nback_max=3, min_trials=3):
    """Mouse means of ``y`` per (region, nback, current outcome, history pattern).

    Pattern string: outcomes t-n ... t-1 left to right (R = earned reward, U = none, which
    includes ignored trials). Session cell means (>= ``min_trials``) -> site -> mouse."""
    rows = []
    d = d.dropna(subset=[y])
    for n in range(1, nback_max + 1):
        pat = d[[f"R{k}" for k in range(n, 0, -1)]].astype(int).astype(str) \
            .agg("".join, axis=1).str.replace("1", "R").str.replace("0", "U")
        g = d.assign(pattern=pat, cur=np.where(d["R0"] > 0, "R", "U")) \
            .groupby(["region", "subject", "site", "ses_idx", "cur", "pattern"])[y].agg(["mean", "size"])
        g = g[g["size"] >= min_trials]["mean"]
        site = g.groupby(level=["region", "subject", "site", "cur", "pattern"]).mean()
        mouse = site.groupby(level=["region", "subject", "cur", "pattern"]).mean()
        rows.append(mouse.rename("value").reset_index().assign(nback=n))
    return pd.concat(rows, ignore_index=True)


# --------------------------------------------------------------------------------------
# kernels and RPE slopes
# --------------------------------------------------------------------------------------
def _ols(X, y):
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    return beta


def fit_kernels(d, ycols, covsets, intercept=True, same_trials=True, model="intercept"):
    """Per site x session x y x covset kernel. ``same_trials``: every covset of a y uses the
    trials where all of that y's covariates are finite."""
    rows = []
    for (reg, subj, site, ses), g in d.groupby(["region", "subject", "site", "ses_idx"]):
        for y in ycols:
            allc = sorted({c for cs in covsets.values() for c in cs})
            need = [y] + LAG_COLS + ([_col(c, y) for c in allc] if same_trials else [])
            gg = g.dropna(subset=need)
            if len(gg) < MIN_TRIALS:
                continue
            for name, covs in covsets.items():
                cc = [_col(c, y) for c in covs]
                h = gg.dropna(subset=cc)
                if len(h) < MIN_TRIALS:
                    continue
                X = h[LAG_COLS + cc].to_numpy(float)
                if intercept:
                    X = np.c_[np.ones(len(h)), X]
                b = _ols(X, h[y].to_numpy(float))
                b = b[1:] if intercept else b
                r = dict(region=reg, subject=subj, site=site, ses_idx=ses, y=y,
                         definition=DEFINITION[y], covset=name, model=model, n=len(h))
                r.update(dict(zip(LAG_COLS, b[:len(LAG_COLS)])))
                r.update({c: v for c, v in zip(covs, b[len(LAG_COLS):])})
                rows.append(r)
    s = pd.DataFrame(rows)
    s["hist_sum"] = s[HIST_COLS].sum(1)
    return s


def _col(c, y):
    return f"me__{y}" if c == "cov_me" else f"lk__{y}" if c == "cov_licks" else c


def mouse_means(sess, keys, cols):
    site = sess.groupby(keys + ["subject", "site"])[cols].mean()
    mouse = site.groupby(level=keys + ["subject"]).mean()
    return site, mouse


def summarise(mouse, keys, cols):
    rows = []
    for k, g in mouse.groupby(level=keys):
        k = k if isinstance(k, tuple) else (k,)
        for c in cols:
            v = g[c].to_numpy(float)
            m, p, n = st.wilcoxon_animals(v)
            v = v[np.isfinite(v)]
            rows.append(dict(zip(keys, k), term=c, mean=m,
                             sem=np.std(v, ddof=1) / np.sqrt(n) if n > 1 else np.nan,
                             p=p, n_mice=n, n_positive=int((v > 0).sum())))
    return pd.DataFrame(rows)


def change_vs_none(mouse, keys, cols, ref="none"):
    """Per-mouse (covset - ref) difference, Wilcoxon over mice, and the ratio of means."""
    rows = []
    m = mouse.reset_index()
    base = m[m["covset"] == ref].set_index([k for k in keys if k != "covset"] + ["subject"])
    for cs, g in m[m["covset"] != ref].groupby("covset"):
        g = g.set_index([k for k in keys if k != "covset"] + ["subject"])
        j = g[cols].join(base[cols], rsuffix="_ref", how="inner")
        for grp, h in j.groupby(level=[k for k in keys if k != "covset"]):
            grp = grp if isinstance(grp, tuple) else (grp,)
            for c in cols:
                diff = (h[c] - h[f"{c}_ref"]).to_numpy(float)
                mm, p, n = st.wilcoxon_animals(diff)
                rows.append(dict(zip([k for k in keys if k != "covset"], grp), covset=cs, term=c,
                                 ref=h[f"{c}_ref"].mean(), with_cov=h[c].mean(), change=mm, p_change=p,
                                 n_mice=n, ratio=h[c].mean() / h[f"{c}_ref"].mean()))
    return pd.DataFrame(rows)


def rpe_frame(d, poor_fit, log, label):
    p = f"{label}: "
    bad = d["ses_idx"].isin(poor_fit)
    log.append(dict(step=p + f"  - poor_model_fit sessions ({d.loc[bad, 'ses_idx'].nunique()})",
                    rows=int(bad.sum()), sites=np.nan, sessions=d.loc[bad, "ses_idx"].nunique(),
                    mice=d.loc[bad, "subject"].nunique(), trials=np.nan))
    r = d[~bad].dropna(subset=[RPE_COL])
    _count(log, p + f"  poor_model_fit out, {RPE_COL} present", r)
    sd = r.drop_duplicates(["ses_idx", "trial"]).groupby(["ses_idx", "rewarded"])[RPE_COL].std() \
        .unstack().min(axis=1)
    flat = set(sd.index[sd < MIN_RPE_SD])
    r = r[~r["ses_idx"].isin(flat)]
    _count(log, p + f"  flat-RPE sessions out ({len(flat)})", r)
    return r


def fit_rpe(d, ycols, covsets, same_trials=True):
    rows = []
    for (reg, subj, site, ses), g in d.groupby(["region", "subject", "site", "ses_idx"]):
        for y in ycols:
            allc = sorted({c for cs in covsets.values() for c in cs})
            need = [y, RPE_COL] + RPE_NUISANCE + ([_col(c, y) for c in allc] if same_trials else [])
            gg = g.dropna(subset=need)
            if len(gg) < MIN_TRIALS or gg["rewarded"].nunique() < 2:
                continue
            for name, covs in covsets.items():
                cc = [_col(c, y) for c in covs]
                b = tm.fit_rpe_terms(gg, y, RPE_COL, RPE_NUISANCE + cc)
                r = dict(region=reg, subject=subj, site=site, ses_idx=ses, y=y,
                         definition=DEFINITION[y], covset=name, n=int(b["n"]))
                r.update({t: b[t] for t in RPE_TERMS})
                r.update({c: b[_col(c, y)] for c in covs})
                rows.append(r)
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------------------
# plots
# --------------------------------------------------------------------------------------
Y_LABEL = {"a_full_0_2": "a: 0-2", "a_auc_0.33_1.5": "a: 0.33-1.5", "early_0_0.5": "b: early",
           "late_0.5_2": "b: late", "full_0_2": "b: full", "rachel_0.33_1": "b: 0.33-1",
           "rachel_0.33_1.5": "b: 0.33-1.5", "data_A": "b: data A"}


def _ax_style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.axhline(0, color="0.7", lw=0.6, zorder=0)


def plot_history_raw(raw, y, path):
    import matplotlib.pyplot as plt
    regs = [r for r in ["latNAcc", "PL", "ME"] if r in raw["region"].unique()]
    fig, axes = plt.subplots(3, len(regs), figsize=(4.2 * len(regs), 9.5), squeeze=False)
    for j, reg in enumerate(regs):
        for i, n in enumerate((1, 2, 3)):
            ax = axes[i, j]
            g = raw[(raw["region"] == reg) & (raw["nback"] == n)]
            pats = sorted(g["pattern"].unique(), key=lambda s: (s.count("R"), s))
            x = np.arange(len(pats))
            for cur, col in (("R", "#E69F00"), ("U", "0.45")):
                h = g[g["cur"] == cur].pivot(index="subject", columns="pattern", values="value") \
                    .reindex(columns=pats)
                for _, row in h.iterrows():
                    ax.plot(x, row.to_numpy(float), color=col, lw=0.4, alpha=0.35)
                m = h.mean()
                se = h.std(ddof=1) / np.sqrt(h.notna().sum())
                ax.errorbar(x, m, se, color=col, lw=2, marker="o", ms=4, capsize=2,
                            label=f"current {'rewarded' if cur == 'R' else 'unrewarded'} "
                                  f"({h.shape[0]} mice)")
            ax.set_xticks(x)
            ax.set_xticklabels(pats, rotation=90 if n == 3 else 0, fontsize=8)
            _ax_style(ax)
            if i == 0:
                ax.set_title(REGION_LABEL[reg], color=REGION_COLOR[reg])
            if j == 0:
                ax.set_ylabel(f"{y} (z / ME SD)\nprevious {n} trial(s): t-{n} ... t-1")
            if i == 0 and j == 0:
                ax.legend(fontsize=7, frameon=False)
    fig.suptitle(f"Outcome response by current and previous outcomes ({y}); thin lines: mice; "
                 "x sorted by number of previous rewards", fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def plot_kernels(mouse, ys, covsets, path, title, regions=("latNAcc", "PL", "ME")):
    import matplotlib.pyplot as plt
    m = mouse.reset_index()
    regs = [r for r in regions if r in m["region"].unique()]
    fig, axes = plt.subplots(len(ys), len(regs), figsize=(4.2 * len(regs), 3.0 * len(ys)), squeeze=False)
    lags = np.arange(N_LAGS + 1)
    for i, y in enumerate(ys):
        for j, reg in enumerate(regs):
            ax = axes[i, j]
            for k, cs in enumerate(covsets):
                g = m[(m["region"] == reg) & (m["y"] == y) & (m["covset"] == cs)]
                if g.empty:
                    continue
                A = g[LAG_COLS].to_numpy(float)
                mu, se = np.nanmean(A, 0), np.nanstd(A, 0, ddof=1) / np.sqrt(len(A))
                ax.errorbar(lags + (k - len(covsets) / 2) * 0.06, mu, se, marker="o", ms=3, lw=1.3,
                            capsize=2, color=COVSET_COLOR.get(cs, "k"), label=f"{cs} ({len(A)})")
            _ax_style(ax)
            ax.set_xticks(lags)
            ax.set_xticklabels(["t"] + [f"t-{k}" for k in lags[1:]])
            if i == 0:
                ax.set_title(REGION_LABEL[reg], color=REGION_COLOR[reg])
            if j == 0:
                ax.set_ylabel(f"{y}\ncoefficient (per reward)")
            if i == 0:
                ax.legend(fontsize=7, frameon=False, title="covariates (mice)", title_fontsize=7)
    fig.suptitle(title, fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def plot_rpe(summary, ys, path, title, regions=("latNAcc", "PL", "ME")):
    import matplotlib.pyplot as plt
    regs = [r for r in regions if r in summary["region"].unique()]
    covsets = list(RPE_COVSETS)
    fig, axes = plt.subplots(len(RPE_TERMS), len(regs), figsize=(4.6 * len(regs), 8.5), squeeze=False)
    x = np.arange(len(ys))
    for i, t in enumerate(RPE_TERMS):
        for j, reg in enumerate(regs):
            ax = axes[i, j]
            for k, cs in enumerate(covsets):
                g = summary[(summary["region"] == reg) & (summary["term"] == t) &
                            (summary["covset"] == cs)].set_index("y").reindex(ys)
                ax.errorbar(x + (k - 1.5) * 0.15, g["mean"], g["sem"], fmt="o", ms=3.5, capsize=2,
                            color=COVSET_COLOR[cs], label=cs)
            _ax_style(ax)
            ax.set_xticks(x)
            ax.set_xticklabels([Y_LABEL.get(y, y) for y in ys], fontsize=7, rotation=60)
            if i == 0:
                ax.set_title(REGION_LABEL[reg], color=REGION_COLOR[reg])
            if j == 0:
                ax.set_ylabel({"reward": "reward term", "rpe_rew": "RPE slope | rewarded",
                               "rpe_unrew": "RPE slope | unrewarded"}[t])
            if i == 0 and j == 0:
                ax.legend(fontsize=7, frameon=False)
    fig.suptitle(title, fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


# --------------------------------------------------------------------------------------
# run / main
# --------------------------------------------------------------------------------------
def run(data_dir=DATA_DIR, me_root=ME_ROOT, table_dir=TABLE_DIR, out_dir="/scratch", n_jobs=6,
        verbose=True):
    """Every step; returns a dict of tables (no plotting)."""
    from shared.motion_energy import me_sessions
    from shared.selection import session_table_from_asset
    t0 = time.time()
    out = os.path.join(out_dir, "m8")
    log = []
    trials, signals, windows = load_s4(table_dir)
    defa = build_defa(data_dir, os.path.join(out, "defa_windows.parquet"), n_jobs)
    table = session_table_from_asset(data_dir)
    me_ok = set(me_sessions(me_root, "BottomCamera"))
    poor = poor_fit_sessions(data_dir)
    slog = []
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", category=RuntimeWarning)
        slog.append(("== site rule, all sessions", np.nan, np.nan))
        keep_all, sites_all = select(table, me_ok, need_me=False, log=slog)
        slog.append(("== site rule, only sessions with usable bottom-camera ME", np.nan, np.nan))
        keep_me, sites_me = select(table, me_ok, need_me=True, log=slog)
        slog.append(("== ME_bottom as a site", np.nan, np.nan))
        keep_mes, sites_mes = select(table, me_ok, need_me=True, me_site=True, log=slog)
        d_all = frame(trials, signals, defa, keep_all, log, "FIP, site rule (all sessions)")
        d_me = frame(trials, signals, defa, keep_me, log, "FIP, site rule (ME sessions)")
        d_mes = frame(trials, signals, defa, keep_mes, log, "ME_bottom as a site")
        d_me = d_me.dropna(subset=["me__full_0_2"])
        _count(log, "FIP, site rule (ME sessions):   trial has ME_bottom values", d_me)
        raw_frame = pd.concat([d_all, d_mes], ignore_index=True)
        # step 1 raw
        raw = {y: history_raw(raw_frame, y) for y in ("full_0_2", "a_full_0_2", "data_A")}
        # step 2/3 kernels
        k_all = pd.concat([
            fit_kernels(d_all, YCOLS, {"none": []}),
            fit_kernels(d_all, list(DEFA_WINDOWS), {"none": []}, intercept=False, model="no_intercept")],
            ignore_index=True)
        k_cov = fit_kernels(d_me, YCOLS, KERNEL_COVSETS)
        k_mes = fit_kernels(d_mes, YCOLS, ME_KERNEL_COVSETS)
        kcols = LAG_COLS + ["hist_sum"]
        keys = ["region", "y", "definition", "covset", "model"]
        _, m_all = mouse_means(k_all, keys, kcols)
        _, m_cov = mouse_means(k_cov, keys, kcols + ["cov_me", "cov_licks", "rt"])
        _, m_mes = mouse_means(k_mes, keys, kcols + ["cov_licks", "rt"])
        s_all = summarise(m_all, keys, kcols)
        s_cov = summarise(m_cov, keys, kcols + ["cov_me", "cov_licks", "rt"])
        s_mes = summarise(m_mes, keys, kcols + ["cov_licks", "rt"])
        c_cov = change_vs_none(m_cov, keys, kcols)
        c_mes = change_vs_none(m_mes, keys, kcols)
        # step 4 RPE
        r_me = rpe_frame(d_me, poor, log, "FIP, site rule (ME sessions)")
        r_mes = rpe_frame(d_mes, poor, log, "ME_bottom as a site")
        rp = fit_rpe(r_me, YCOLS, RPE_COVSETS)
        rp_me = fit_rpe(r_mes, YCOLS, {k: v for k, v in RPE_COVSETS.items() if "cov_me" not in v})
        rk = ["region", "y", "definition", "covset"]
        _, rm = mouse_means(pd.concat([rp, rp_me], ignore_index=True), rk, RPE_TERMS)
        r_sum = summarise(rm, rk, RPE_TERMS)
        r_chg = change_vs_none(rm, rk, RPE_TERMS)
    counts = pd.DataFrame(log)
    sel = pd.DataFrame(slog, columns=["step", "N", "mice"])
    fits = pd.concat([
        k.groupby(["region", "definition", "covset", "model"]).agg(
            fits=("n", "size"), sessions=("ses_idx", "nunique"), sites=("site", "nunique"),
            mice=("subject", "nunique"), trials_median=("n", "median")).reset_index().assign(table=name)
        for name, k in (("kernel_all", k_all), ("kernel_cov", k_cov), ("kernel_me", k_mes))
    ] + [rpf.groupby(["region", "definition", "covset"]).agg(
            fits=("n", "size"), sessions=("ses_idx", "nunique"), sites=("site", "nunique"),
            mice=("subject", "nunique"), trials_median=("n", "median")).reset_index().assign(table=name)
         for name, rpf in (("rpe", rp), ("rpe_me", rp_me))], ignore_index=True)
    if verbose:
        print(f"run: {time.time() - t0:.0f} s")
    return dict(counts=counts, selection=sel, fits=fits, raw=raw, defa=defa,
                k_all=k_all, k_cov=k_cov, k_mes=k_mes, m_all=m_all, m_cov=m_cov, m_mes=m_mes,
                s_all=s_all, s_cov=s_cov, s_mes=s_mes, c_cov=c_cov, c_mes=c_mes,
                rpe=pd.concat([rp, rp_me], ignore_index=True), rpe_mouse=rm, rpe_summary=r_sum,
                rpe_change=r_chg, windows=windows, poor_fit=sorted(poor))


def write_figures(res, out):
    """f1-f5 from the result tables (``res`` from :func:`run`, or :func:`read_tables`)."""
    for y, r in res["raw"].items():
        plot_history_raw(r, y, os.path.join(out, f"f1_raw_history_{y}.png"))
    m_all = res["m_all"].reset_index()
    plot_kernels(m_all[m_all["model"] == "intercept"], list(DEFA_WINDOWS), ["none"],
                 os.path.join(out, "f2_kernels_defa_all.png"),
                 "Definition a (data_z, -1-0 s pre-cue baseline), all sessions, no covariates",
                 regions=("latNAcc", "PL", "medNAcc"))
    plot_kernels(res["m_cov"], ["a_full_0_2", "full_0_2", "data_A"], list(KERNEL_COVSETS),
                 os.path.join(out, "f3_kernels_covariates_fip.png"),
                 "Reward-history kernels with covariates (sessions with bottom-camera ME)",
                 regions=("latNAcc", "PL"))
    plot_kernels(res["m_mes"], ["full_0_2", "early_0_0.5", "late_0.5_2", "data_A"],
                 list(ME_KERNEL_COVSETS), os.path.join(out, "f4_kernels_me.png"),
                 "ME (bottom camera) as the dependent variable", regions=("ME",))
    plot_rpe(res["rpe_summary"], YCOLS, os.path.join(out, "f5_rpe_slopes_covariates.png"),
             "Within-outcome RPE terms (+ rt, trial position) with ME and lick covariates; "
             "mean ± SEM over mice")


def read_tables(out):
    """The tables :func:`main` wrote to ``out`` (enough for :func:`write_figures`)."""
    rd = lambda k: pd.read_csv(os.path.join(out, f"{k}.csv"))
    return dict(raw={y: rd(f"raw_history_{y}") for y in ("full_0_2", "a_full_0_2", "data_A")},
                m_all=rd("m_all"), m_cov=rd("m_cov"), m_mes=rd("m_mes"), rpe_summary=rd("rpe_summary"))


def main(data_dir=DATA_DIR, me_root=ME_ROOT, table_dir=TABLE_DIR, out_dir="/scratch", n_jobs=6):
    res = run(data_dir, me_root, table_dir, out_dir, n_jobs)
    out = os.path.join(out_dir, "m8")
    os.makedirs(out, exist_ok=True)
    for k in ("counts", "selection", "fits", "k_all", "k_cov", "k_mes", "s_all", "s_cov", "s_mes",
              "c_cov", "c_mes", "rpe", "rpe_summary", "rpe_change"):
        res[k].to_csv(os.path.join(out, f"{k}.csv"), index=False)
    for k in ("m_all", "m_cov", "m_mes", "rpe_mouse"):
        res[k].reset_index().to_csv(os.path.join(out, f"{k}.csv"), index=False)
    for y, r in res["raw"].items():
        r.to_csv(os.path.join(out, f"raw_history_{y}.csv"), index=False)
    write_figures(res, out)
    with open(os.path.join(out, "settings.json"), "w") as f:
        json.dump(dict(data_dir=data_dir, me_root=me_root, table_dir=table_dir, n_lags=N_LAGS,
                       min_trials=MIN_TRIALS, defa_baseline=DEFA_BASELINE, defa_windows=DEFA_WINDOWS,
                       kernel_covsets=KERNEL_COVSETS, rpe_covsets=RPE_COVSETS,
                       rpe_nuisance=RPE_NUISANCE, poor_fit=res["poor_fit"]), f, indent=1)
    return res


# Usage
# -----
# CLI (from code/dane):
#   python -m analysis.reward_history_movement \
#       --data-dir /root/capsule/data/DANE_bilateral/ \
#       --me-root /root/capsule/data/fip_motion_energy_aligned \
#       --table-dir /root/capsule/scratch/dane/s4/trial_table --out-dir /root/capsule/scratch/dane
# Notebook:
#   from analysis import reward_history_movement as m8
#   res = m8.run(out_dir="/root/capsule/scratch/dane")        # tables only
#   res = m8.main(out_dir="/root/capsule/scratch/dane")       # tables + figures
# Outputs go to <out-dir>/m8/ (CSVs, f1-f5 PNGs, defa_windows.parquet cache, settings.json).
# All subjects of the asset are used; the site rule selects sites.
if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default=DATA_DIR)
    ap.add_argument("--me-root", default=ME_ROOT)
    ap.add_argument("--table-dir", default=TABLE_DIR)
    ap.add_argument("--out-dir", default="/scratch")
    ap.add_argument("--n-jobs", type=int, default=6)
    a = ap.parse_args()
    main(a.data_dir.rstrip("/"), a.me_root, a.table_dir, a.out_dir, a.n_jobs)
