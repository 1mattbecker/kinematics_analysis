"""M-11 ``rpe_decoding``, step 1: how much RPE information post-outcome ME carries next to DA and NE.

Question: does movement (motion energy, ME) carry as much information about the reward
prediction error as DA or NE? If it does, the signals' RPE coding could be movement.

Input: the S-4 per-trial table (:mod:`shared.trial_table`), window values baseline-subtracted
(``*_bs``, the standard): ``early_0_0.5_bs`` and ``late_0.5_2_bs`` (s from the outcome) for DA,
NE and ME.

Selection (pair rule with ME, as M-6): :func:`shared.pairs.pair_filter` (same-side latNAcc DA +
PL NE, one side per animal, >= 3 pair sessions), then sessions with a usable bottom camera
(``me_bottom_ok``), then sessions whose Q-learning fit is not flagged ``poor_model_fit``
(``df_sess_<subject>.csv``), then kept trials (responded, no auto water, not after auto water)
with finite RPE and all six features.

Raw first (:func:`raw_tables`): per mouse, RPE_earned within outcome; per session, RPE quintiles
within outcome and the mean window value per quintile; within-session Spearman rho of each
window value with RPE within outcome.

Decoders (:func:`decode_session`), per session, folds = 5 contiguous blocks of the session's
trials in trial order (so slow drift cannot leak from neighbouring trials):

* ``rpe_rew`` / ``rpe_unrew``: ridge regression of RPE_earned within rewarded / unrewarded trials
* ``rpe_pooled``: ridge regression of RPE_earned on all kept trials
* ``outcome``: logistic regression of rewarded vs not (score: AUC - 0.5)

Features are z-scored on the training fold. Scores are out-of-fold (predictions of the five test
blocks pooled; R^2 = 1 - SSE / SS around the session mean). Feature sets: ME, DA, NE, DA+NE,
DA+ME, NE+ME, all three. Averaging: session -> mouse (mean); fraction of the full model =
mouse-mean score of a set / mouse-mean score of DA+NE+ME; Wilcoxon signed-rank over mice.

ME is the bottom camera by default; the side camera whole frame and whisker pad are run on the
sessions that have them, with the bottom camera rerun on the same sessions.

Usage (from ``code/dane``)::

    python -m analysis.rpe_decoding --table /root/capsule/scratch/dane/s4/trial_table \
        --data-dir /root/capsule/data/DANE_bilateral --out-dir /root/capsule/scratch/dane \
        --fig-name m11
"""
from __future__ import annotations

import argparse
import os
import time

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats as sps
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import roc_auc_score

from shared import style
from shared import trial_table as tt
from shared.pairs import PAIR_MIN_SESSIONS, pair_filter
from shared.selection import session_table_from_asset
from shared.stats import wilcoxon_animals

TABLE_DIR = "/root/capsule/scratch/dane/s4/trial_table"
DATA_DIR = "/root/capsule/data/DANE_bilateral"
WINDOWS = {"early": "early_0_0.5_bs", "late": "late_0.5_2_bs"}
ME_DEFAULT = "ME_bottom"
ME_SECONDARY = ("ME_side", "ME_whiskerpad")
SIGNALS = ("DA", "NE", "ME")
FEATURE_SETS = {
    "ME": ("ME",), "DA": ("DA",), "NE": ("NE",),
    "DA+NE": ("DA", "NE"), "DA+ME": ("DA", "ME"), "NE+ME": ("NE", "ME"),
    "DA+NE+ME": ("DA", "NE", "ME"),
}
FULL = "DA+NE+ME"
TARGETS = ("rpe_rew", "rpe_unrew", "rpe_pooled", "outcome")
TARGET_LABEL = {"rpe_rew": "RPE, rewarded trials", "rpe_unrew": "RPE, unrewarded trials",
                "rpe_pooled": "RPE, all trials", "outcome": "outcome (AUC - 0.5)"}
N_FOLDS = 5
RIDGE_ALPHA = 1.0          # on z-scored features; with <= 6 features and > 100 trials, ~OLS
LOGIT_C = 1.0
MIN_TRIALS = 30            # per decoded subset (within-outcome RPE, pooled)
MIN_CLASS = 10             # per class, outcome decoding
N_BINS = 5                 # RPE quantile bins within outcome, per session (raw look)
COLORS = {"DA": style.region_color["latNAcc"], "NE": style.region_color["PL"], "ME": "0.35",
          "DA+NE": "#7b3294", "DA+ME": "#5aa2d8", "NE+ME": "#e6a05a", "DA+NE+ME": "k"}


# --------------------------------------------------------------------------------------
# selection and table
# --------------------------------------------------------------------------------------
def _log(log, step, sub, sessions="ses_idx", animals="subject"):
    log.append((step, sub[sessions].nunique(), sub[animals].nunique(),
                len(sub) if "trial" in sub else np.nan))


def poor_fit_sessions(data_dir, log):
    """Sessions flagged ``poor_model_fit`` (any row True) in ``df_sess_<subject>.csv``."""
    files = [os.path.join(data_dir, f) for f in sorted(os.listdir(data_dir))
             if f.startswith("df_sess_") and f.endswith(".csv") and f != "df_sess_agg.csv"]
    tabs = [pd.read_csv(f, usecols=lambda c: c in ("ses_idx", "poor_model_fit")) for f in files]
    tabs = [t for t in tabs if "poor_model_fit" in t]
    if not tabs:
        log.append(("poor_model_fit flag not found, nothing dropped", 0, np.nan, np.nan))
        return set()
    d = pd.concat(tabs, ignore_index=True)
    flag = d.groupby("ses_idx")["poor_model_fit"].apply(lambda x: bool(x.fillna(False).astype(bool).any()))
    return set(flag.index[flag])


def select(trials, signals, data_dir=DATA_DIR, min_sessions=PAIR_MIN_SESSIONS):
    """Pair rule with ME, poor fits out, kept trials; returns ``(wide, roles, log)``.

    ``wide``: one row per analysed trial, ``subject, ses_idx, trial, rewarded, RPE_earned,
    Q_chosen`` and ``<signal>_<early|late>`` for DA, NE and every ME trace (ME_side /
    ME_whiskerpad may be NaN).
    """
    log = []
    table = session_table_from_asset(data_dir)
    log.append(("session table", table["ses_idx"].nunique(), table["subject_id"].nunique(), np.nan))
    kept, animals = pair_filter(table, min_sessions)
    for subj, r in animals[~animals["kept"]].iterrows():
        log.append((f"  dropped animal {subj}: {r['n_used']} pair sessions < {min_sessions}",
                    int(r["n_used"]), 1, np.nan))
    log.append((f"pair rule (same-side DA+NE, one side, >= {min_sessions} sessions)",
                kept["ses_idx"].nunique(), kept["subject_id"].nunique(), np.nan))
    roles = kept.set_index("ses_idx")[["subject_id", "side", "da", "ne"]]

    tr = trials[trials["ses_idx"].isin(roles.index)].copy()
    _log(log, "  of which in the S-4 table (all trials)", tr)
    me_ses = tr.groupby("ses_idx")["me_bottom_ok"].all()
    tr = tr[tr["ses_idx"].map(me_ses)]
    _log(log, "with usable bottom-camera ME", tr)
    poor = poor_fit_sessions(data_dir, log)
    dropped = sorted(set(tr["ses_idx"]) & poor)
    tr = tr[~tr["ses_idx"].isin(poor)]
    _log(log, f"poor_model_fit sessions out ({len(dropped)} dropped)", tr)
    for s in dropped:
        log.append((f"  dropped poor fit {s}", 1, np.nan, np.nan))
    tr = tr[tr["kept"]]
    _log(log, "kept trials (responded, no auto water, not after it)", tr)

    sg = signals[signals["ses_idx"].isin(tr["ses_idx"].unique())]
    ses_role = sg["ses_idx"].map(roles["da"]), sg["ses_idx"].map(roles["ne"])
    name = np.select([sg["signal"].eq(ses_role[0]), sg["signal"].eq(ses_role[1]),
                      sg["signal"].isin([ME_DEFAULT, *ME_SECONDARY])],
                     ["DA", "NE", sg["signal"]], default="")
    sg = sg.assign(name=name)
    sg = sg[sg["name"] != ""]
    sg = sg.assign(name=sg["name"].replace({ME_DEFAULT: "ME"}))
    w = sg.pivot_table(index=["ses_idx", "trial"], columns="name",
                       values=list(WINDOWS.values()), aggfunc="first")
    w.columns = [f"{n}_{k}" for col, n in w.columns for k, v in WINDOWS.items() if v == col]
    wide = tr[["subject", "ses_idx", "trial", "rewarded", "RPE_earned", "Q_chosen"]].merge(
        w.reset_index(), on=["ses_idx", "trial"], how="left")
    need = ["RPE_earned"] + [f"{s}_{k}" for s in SIGNALS for k in WINDOWS]
    ok = wide[need].notna().all(axis=1)
    wide = wide[ok].reset_index(drop=True)
    _log(log, "finite RPE and DA, NE, bottom ME in both windows", wide)
    for t in ME_SECONDARY:
        sub = wide[wide[[f"{t}_{k}" for k in WINDOWS]].notna().all(axis=1)]
        _log(log, f"  of which with {t}", sub)
    for subj, g in wide.groupby("subject"):
        log.append((f"  {subj}: sessions / trials (rewarded)", g["ses_idx"].nunique(), 1,
                    f"{len(g)} ({int(g['rewarded'].sum())})"))
    return wide, roles, pd.DataFrame(log, columns=["step", "sessions", "mice", "trials"])


# --------------------------------------------------------------------------------------
# raw
# --------------------------------------------------------------------------------------
def raw_tables(wide, traces=("DA", "NE", "ME", *ME_SECONDARY)):
    """Binned means (RPE quintiles within outcome, per session) and within-session Spearman rho.

    Returns ``bins`` (session x trace x window x outcome x bin: mean RPE, mean value) and
    ``rho`` (session x trace x window x outcome).
    """
    bins, rho = [], []
    for (subj, ses), g in wide.groupby(["subject", "ses_idx"]):
        for rew, h in g.groupby("rewarded"):
            if len(h) < 2 * N_BINS:
                continue
            q = pd.qcut(h["RPE_earned"].rank(method="first"), N_BINS, labels=False)
            for tr_ in traces:
                for k in WINDOWS:
                    col = f"{tr_}_{k}"
                    v = h[col]
                    if v.notna().sum() < 2 * N_BINS:
                        continue
                    m = h.assign(_b=q).groupby("_b").agg(rpe=("RPE_earned", "mean"), val=(col, "mean"))
                    for b, r in m.iterrows():
                        bins.append(dict(subject=subj, ses_idx=ses, trace=tr_, window=k,
                                         rewarded=rew, bin=b, rpe=r["rpe"], value=r["val"]))
                    ok = v.notna()
                    rho.append(dict(subject=subj, ses_idx=ses, trace=tr_, window=k, rewarded=rew,
                                    n=int(ok.sum()),
                                    rho=sps.spearmanr(h.loc[ok, "RPE_earned"], v[ok]).statistic))
    return pd.DataFrame(bins), pd.DataFrame(rho)


def rho_summary(rho):
    """Mouse means of within-session rho; Wilcoxon over mice; mice with rho > 0."""
    rows = []
    for (tr_, k, rew), g in rho.groupby(["trace", "window", "rewarded"]):
        m = g.groupby("subject")["rho"].mean()
        mean, p, n = wilcoxon_animals(m.to_numpy())
        rows.append(dict(trace=tr_, window=k, outcome="rewarded" if rew else "unrewarded",
                         sessions=g["ses_idx"].nunique(), mice=n, mean_rho=mean,
                         mice_pos=int((m > 0).sum()), p=p))
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------------------
# decoding
# --------------------------------------------------------------------------------------
def _folds(n, k=N_FOLDS):
    return np.array_split(np.arange(n), k)


def _cv_predict(X, y, kind):
    """Out-of-fold predictions over contiguous folds (rows already in trial order)."""
    pred = np.full(len(y), np.nan)
    for test in _folds(len(y)):
        train = np.setdiff1d(np.arange(len(y)), test)
        mu, sd = X[train].mean(0), X[train].std(0)
        sd[sd == 0] = 1.0
        Xtr, Xte = (X[train] - mu) / sd, (X[test] - mu) / sd
        if kind == "reg":
            pred[test] = Ridge(alpha=RIDGE_ALPHA).fit(Xtr, y[train]).predict(Xte)
        else:
            if len(np.unique(y[train])) < 2:
                return None
            pred[test] = LogisticRegression(C=LOGIT_C).fit(Xtr, y[train]).decision_function(Xte)
    return pred


def _score(y, pred, kind):
    if pred is None:
        return np.nan
    if kind == "reg":
        return 1.0 - np.sum((y - pred) ** 2) / np.sum((y - y.mean()) ** 2)
    return roc_auc_score(y, pred) - 0.5


def _score_within_fold(y, pred, kind):
    """Mean over test blocks of the within-block score: Pearson r (regression) or AUC - 0.5.

    Ignores offsets between blocks (a block whose mean RPE drifted away from the training
    blocks' is not penalised), which the pooled out-of-fold R^2 does penalise.
    """
    if pred is None:
        return np.nan
    vals = []
    for test in _folds(len(y)):
        yt, pt = y[test], pred[test]
        if kind == "reg":
            if np.std(yt) > 0 and np.std(pt) > 0:
                vals.append(np.corrcoef(yt, pt)[0, 1])
        elif len(np.unique(yt)) == 2:
            vals.append(roc_auc_score(yt, pt) - 0.5)
    return float(np.mean(vals)) if vals else np.nan


def decode_session(g, me="ME"):
    """Scores of every target x feature set for one session (``g`` in trial order).

    ``me``: the column stem used as ME (``"ME"`` = bottom camera, or a secondary trace).
    """
    g = g.sort_values("trial")
    rows = []
    subsets = {"rpe_rew": g[g["rewarded"]], "rpe_unrew": g[~g["rewarded"]],
               "rpe_pooled": g, "outcome": g}
    for target, h in subsets.items():
        kind = "clf" if target == "outcome" else "reg"
        y = h["rewarded"].to_numpy(float) if kind == "clf" else h["RPE_earned"].to_numpy(float)
        if len(h) < MIN_TRIALS or (kind == "clf" and min(y.sum(), len(y) - y.sum()) < MIN_CLASS):
            continue
        for fs, sigs in FEATURE_SETS.items():
            cols = [f"{me if s == 'ME' else s}_{k}" for s in sigs for k in WINDOWS]
            pred = _cv_predict(h[cols].to_numpy(float), y, kind)
            rows.append(dict(target=target, feature_set=fs, n_trials=len(h),
                             score=_score(y, pred, kind),
                             score_fold=_score_within_fold(y, pred, kind)))
    out = pd.DataFrame(rows)
    out.insert(0, "ses_idx", g["ses_idx"].iat[0])
    out.insert(0, "subject", g["subject"].iat[0])
    return out


def decode_all(wide, me="ME", sessions=None):
    if sessions is not None:
        wide = wide[wide["ses_idx"].isin(sessions)]
    return pd.concat([decode_session(g, me) for _, g in wide.groupby("ses_idx")], ignore_index=True)


def summarise(scores, col="score"):
    """Mouse means per target x set, fraction of the full model, tests over mice.

    Returns ``(animals, summary, tests)``: ``animals`` = per mouse x target x set (mean score,
    sessions); ``summary`` = per target x set (mean over mice, SEM, fraction of full = mean over
    mice of mouse-mean set / mouse-mean full, median fraction, sessions, mice, Wilcoxon of the
    score against 0); ``tests`` = paired contrasts over mice.
    """
    an = scores.groupby(["subject", "target", "feature_set"]).agg(
        score=(col, "mean"), sessions=("ses_idx", "nunique")).reset_index()
    full = an[an["feature_set"] == FULL].set_index(["subject", "target"])["score"]
    an["frac_full"] = an["score"] / an.set_index(["subject", "target"]).index.map(full).to_numpy()
    rows = []
    for (t, fs), g in an.groupby(["target", "feature_set"]):
        mean, p, n = wilcoxon_animals(g["score"].to_numpy())
        rows.append(dict(target=t, feature_set=fs, mice=n,
                         sessions=int(scores[(scores.target == t) & (scores.feature_set == fs)]["ses_idx"].nunique()),
                         mean_score=mean, sem=g["score"].std(ddof=1) / np.sqrt(n),
                         mice_pos=int((g["score"] > 0).sum()), p_vs_0=p,
                         frac_full_of_means=mean / an[(an.target == t) & (an.feature_set == FULL)]["score"].mean(),
                         frac_full_median=g["frac_full"].median()))
    summary = pd.DataFrame(rows)
    piv = an.pivot_table(index=["target", "subject"], columns="feature_set", values="score")
    contrasts = {
        "ME - DA": ("ME", "DA"), "ME - NE": ("ME", "NE"), "NE - DA": ("NE", "DA"),
        "ME unique (full - DA+NE)": (FULL, "DA+NE"),
        "DA unique (full - NE+ME)": (FULL, "NE+ME"),
        "NE unique (full - DA+ME)": (FULL, "DA+ME"),
    }
    trows = []
    for t, g in piv.groupby(level="target"):
        for name, (a, b) in contrasts.items():
            d = (g[a] - g[b]).dropna()
            mean, p, n = wilcoxon_animals(d.to_numpy())
            trows.append(dict(target=t, contrast=name, mice=n, mean_diff=mean,
                              mice_pos=int((d > 0).sum()), p=p,
                              per_mouse=" ".join(f"{s}:{v:+.3f}" for (_, s), v in d.items())))
    return an, summary, pd.DataFrame(trows)


# --------------------------------------------------------------------------------------
# plots
# --------------------------------------------------------------------------------------
def fig_rpe_distributions(wide):
    mice = sorted(wide["subject"].unique())
    nc = 5
    nr = int(np.ceil(len(mice) / nc))
    fig, axs = plt.subplots(nr, nc, figsize=(2.6 * nc, 2.1 * nr), sharex=True, squeeze=False)
    edges = np.linspace(-1, 1, 41)
    for ax, m in zip(axs.flat, mice):
        g = wide[wide["subject"] == m]
        for rew, c in ((True, "#E69F00"), (False, "0.5")):
            ax.hist(g.loc[g["rewarded"] == rew, "RPE_earned"], edges, color=c, alpha=0.7,
                    label="rewarded" if rew else "unrewarded")
        ax.set_title(f"{m}: {g['ses_idx'].nunique()} ses, {len(g)} tr", fontsize=8)
        ax.tick_params(labelsize=7)
    for ax in axs.flat[len(mice):]:
        ax.axis("off")
    axs.flat[0].legend(fontsize=7, frameon=False)
    for ax in axs[-1]:
        ax.set_xlabel("RPE_earned", fontsize=8)
    fig.suptitle("RPE_earned within outcome, per mouse (kept trials, analysed sessions)", fontsize=9)
    fig.tight_layout()
    return fig


def fig_binned(bins, traces=("DA", "NE", "ME", *ME_SECONDARY)):
    cols = [(k, rew) for k in WINDOWS for rew in (True, False)]
    fig, axs = plt.subplots(len(traces), len(cols), figsize=(2.6 * len(cols), 2.0 * len(traces)),
                            squeeze=False, sharex="col")
    for i, tr_ in enumerate(traces):
        for j, (k, rew) in enumerate(cols):
            ax = axs[i, j]
            g = bins[(bins.trace == tr_) & (bins.window == k) & (bins.rewarded == rew)]
            if g.empty:
                ax.axis("off")
                continue
            m = g.groupby(["subject", "bin"])[["rpe", "value"]].mean().reset_index()
            for _, h in m.groupby("subject"):
                ax.plot(h["rpe"], h["value"], color="0.7", lw=0.7)
            gm = m.groupby("bin")[["rpe", "value"]].agg(["mean", "sem"])
            ax.errorbar(gm[("rpe", "mean")], gm[("value", "mean")], gm[("value", "sem")],
                        color=COLORS.get(tr_, "0.35"), lw=1.5, marker="o", ms=3)
            ax.tick_params(labelsize=7)
            if i == 0:
                ax.set_title(f"{k} window, {'rewarded' if rew else 'unrewarded'}", fontsize=8)
            if j == 0:
                lab = "DA (latNAc)" if tr_ == "DA" else "NE (PL)" if tr_ == "NE" else \
                    "ME bottom" if tr_ == "ME" else tr_
                ax.set_ylabel(f"{lab}\n(z / floor_sd, bs)", fontsize=8)
            if i == len(traces) - 1:
                ax.set_xlabel("RPE_earned (bin mean)", fontsize=8)
    fig.suptitle("Window value by RPE quintile within outcome (per session, then mouse; grey = mice, "
                 "colour = mean +- SEM over mice)", fontsize=9)
    fig.tight_layout()
    return fig


def fig_decoding(an, summary, title):
    fs_order = list(FEATURE_SETS)
    fig, axs = plt.subplots(2, len(TARGETS), figsize=(3.2 * len(TARGETS), 6.0), squeeze=False)
    rng = np.random.default_rng(0)
    for j, t in enumerate(TARGETS):
        for i, val in enumerate(("score", "frac_full")):
            ax = axs[i, j]
            g = an[an.target == t]
            if g.empty:
                ax.axis("off")
                continue
            for x, fs in enumerate(fs_order):
                v = g.loc[g.feature_set == fs, val].to_numpy()
                ax.scatter(x + rng.uniform(-0.15, 0.15, len(v)), v, s=9, color=COLORS[fs], alpha=0.6)
                ax.hlines(np.nanmean(v), x - 0.3, x + 0.3, color=COLORS[fs], lw=2)
            piv = g.pivot_table(index="subject", columns="feature_set", values=val)[fs_order]
            for _, r in piv.iterrows():
                ax.plot(range(len(fs_order)), r.to_numpy(), color="0.85", lw=0.5, zorder=0)
            ax.axhline(0, color="k", lw=0.5)
            if val == "frac_full":
                ax.axhline(1, color="k", lw=0.5, ls=":")
                ax.set_ylim(-0.5, 1.5)
            ax.set_xticks(range(len(fs_order)))
            ax.set_xticklabels(fs_order, rotation=45, ha="right", fontsize=7)
            ax.tick_params(labelsize=7)
            if i == 0:
                n = summary[(summary.target == t) & (summary.feature_set == FULL)]
                ax.set_title(f"{TARGET_LABEL[t]}\n{int(n['sessions'].iat[0])} ses, {int(n['mice'].iat[0])} mice",
                             fontsize=8)
            if j == 0:
                ax.set_ylabel("held-out score" if val == "score"
                              else "fraction of full model\n(per mouse; clipped)", fontsize=8)
    fig.suptitle(title, fontsize=9)
    fig.tight_layout()
    return fig


def fig_me_traces(an_by_trace):
    """ME alone as a fraction of the full model, bottom vs secondary traces on shared sessions."""
    fig, axs = plt.subplots(1, len(TARGETS), figsize=(3.0 * len(TARGETS), 3.0), squeeze=False)
    for j, t in enumerate(TARGETS):
        ax = axs[0, j]
        labels = []
        for x, (lab, an) in enumerate(an_by_trace.items()):
            g = an[(an.target == t) & (an.feature_set == "ME")]
            ax.scatter(np.full(len(g), x), g["score"], s=9, color="0.4")
            ax.hlines(g["score"].mean(), x - 0.3, x + 0.3, color="k", lw=2)
            labels.append(lab)
        ax.axhline(0, color="k", lw=0.5)
        ax.set_xticks(range(len(labels)))
        ax.set_xticklabels(labels, rotation=45, ha="right", fontsize=7)
        ax.set_title(TARGET_LABEL[t], fontsize=8)
        ax.tick_params(labelsize=7)
        if j == 0:
            ax.set_ylabel("ME alone, held-out score\n(mouse means)", fontsize=8)
    fig.tight_layout()
    return fig


# --------------------------------------------------------------------------------------
# main
# --------------------------------------------------------------------------------------
def run(wide):
    """Raw tables, decoding with the bottom camera, and with each secondary ME trace."""
    res = {}
    res["bins"], res["rho"] = raw_tables(wide)
    res["rho_summary"] = rho_summary(res["rho"])
    res["scores"] = decode_all(wide)
    res["animals"], res["summary"], res["tests"] = summarise(res["scores"])
    res["animals_fold"], res["summary_fold"], res["tests_fold"] = summarise(res["scores"], "score_fold")
    sec = {}
    for t in ME_SECONDARY:
        ses = wide.loc[wide[[f"{t}_{k}" for k in WINDOWS]].notna().all(axis=1), "ses_idx"].unique()
        # sessions where the trace is present on every analysed trial
        full_ses = [s for s in ses if wide.loc[wide.ses_idx == s, [f"{t}_{k}" for k in WINDOWS]].notna().all().all()]
        sub = wide[wide["ses_idx"].isin(full_ses)]
        sc_t = decode_all(sub, me=t).assign(me_trace=t)
        sc_b = decode_all(sub, me="ME").assign(me_trace=f"ME_bottom (on {t} sessions)")
        sec[t] = (sc_t, sc_b)
    res["secondary"] = sec
    return res


def main(table_dir=TABLE_DIR, data_dir=DATA_DIR, out_dir="/scratch", fig_name="rpe_decoding",
         verbose=True):
    matplotlib.use("Agg")
    t0 = time.time()
    fig_dir = os.path.join(out_dir, fig_name)
    os.makedirs(fig_dir, exist_ok=True)
    trials, signals = tt.load(table_dir)
    wide, roles, log = select(trials, signals, data_dir)
    res = run(wide)
    res["log"] = log
    log.to_csv(os.path.join(fig_dir, "counts.csv"), index=False)
    for name in ("rho", "rho_summary", "scores", "animals", "summary", "tests",
                 "animals_fold", "summary_fold", "tests_fold"):
        res[name].to_csv(os.path.join(fig_dir, f"{name}.csv"), index=False)
    sec_rows, an_by_trace = [], {"ME_bottom (all)": res["animals"]}
    for t, (sc_t, sc_b) in res["secondary"].items():
        for sc in (sc_b, sc_t):
            lab = sc["me_trace"].iat[0]
            for col in ("score", "score_fold"):
                an, summ, tests = summarise(sc, col)
                if col == "score":
                    an_by_trace[lab] = an
                sec_rows.append(summ.assign(me_trace=lab, score_type=col))
                sec_rows.append(tests.assign(me_trace=lab, score_type=col)
                                .rename(columns={"contrast": "feature_set"}))
    sec = pd.concat(sec_rows, ignore_index=True)
    sec.to_csv(os.path.join(fig_dir, "secondary_me.csv"), index=False)
    res["secondary_table"] = sec
    figs = {
        "raw_rpe_distributions": fig_rpe_distributions(wide),
        "raw_binned_by_rpe": fig_binned(res["bins"]),
        "decoding_bottom": fig_decoding(res["animals"], res["summary"],
                                        "Held-out decoding per feature set (bottom-camera ME); "
                                        "dots = mice, bar = mean over mice"),
        "decoding_bottom_within_fold": fig_decoding(
            res["animals_fold"], res["summary_fold"],
            "Within-block score (mean over the 5 test blocks of r, or AUC - 0.5), bottom-camera ME"),
        "decoding_me_traces": fig_me_traces(an_by_trace),
    }
    for name, fig in figs.items():
        fig.savefig(os.path.join(fig_dir, f"{name}.png"), dpi=150, bbox_inches="tight")
        plt.close(fig)
        if verbose:
            print("saved", os.path.join(fig_dir, f"{name}.png"))
    if verbose:
        print(log.to_string(index=False))
        print(f"{time.time() - t0:.0f} s")
    return res


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--table", default=TABLE_DIR)
    ap.add_argument("--data-dir", default=DATA_DIR)
    ap.add_argument("--out-dir", default="/scratch")
    ap.add_argument("--fig-name", default="rpe_decoding")
    a = ap.parse_args()
    main(a.table, a.data_dir, a.out_dir, a.fig_name)
