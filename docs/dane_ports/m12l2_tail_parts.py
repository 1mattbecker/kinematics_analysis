"""M-12 leftovers 2, item 2: which part of the pre-cue DA tail relates to RT?

Two impulse models of lateral NAc pre-cue DA (rows and fits as ``m12_impulse_events``: per mouse, within
site-session with a linear trial trend, 5 folds by session, the impulse model's rule):

- ``base``: free-shape R / U / N outcome kernels (``KNOTS_S``);
- ``lick``: the same plus the lick kernel (S-4 v2 licks before go cue - 1 s, ``KNOTS_L``) and the count of licks in
  the pre-cue window.

For every held-out site-trial the prediction is split into parts, each with the fold's coefficients:

- base: ``R_fast`` (reward kernel knots 5-10 s), ``R_slow`` (knots 12.5-300 s), ``U``, ``N``; ``tail`` = their sum;
- lick: ``L_lick`` (the lick kernel, licks before go cue - 1 s), ``L_win`` (licks inside the pre-cue window),
  ``L_R`` (reward kernel), split into ``L_R_fast`` / ``L_R_slow`` as above, ``L_U``, ``L_N``.

Then, as ``m12_tail_vs_q``: M-12's included trials with a lick RT, parts averaged over a mouse's lateral NAc sites,
session mean and linear trial trend removed within session; per mouse OLS of log RT on standardized parts, held-out
R2 (5-fold by session, ``m12_tail_vs_q``'s fold rule), Wilcoxon over mice.

Outputs ``scratch/dane/m12/leftovers2/tail_parts/``. Run: python docs/dane_ports/m12l2_tail_parts.py [N_JOBS]
"""
from __future__ import annotations

import os
import sys

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

from concurrent.futures import ProcessPoolExecutor  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.stats import wilcoxon, spearmanr  # noqa: E402
import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import m12_leftovers_common as cm  # noqa: E402
from m12_impulse_events import session_extra, KNOTS_L  # noqa: E402

OUT = "/root/capsule/scratch/dane/m12/leftovers2/tail_parts"
NFOLD = 5
FAST = cm.KNOTS_S <= 10.0
PARTS = ["R_fast", "R_slow", "U", "N", "tail", "L_lick", "L_win", "L_R", "L_R_fast", "L_R_slow", "L_U", "L_N",
         "L_tail"]
MODELS = {
    "tail": ["tail"],
    "R_fast": ["R_fast"],
    "R_slow": ["R_slow"],
    "R_fast + R_slow": ["R_fast", "R_slow"],
    "base parts": ["R_fast", "R_slow", "U", "N"],
    "L_lick": ["L_lick"],
    "L_R": ["L_R"],
    "L_R_fast": ["L_R_fast"],
    "L_R_slow": ["L_R_slow"],
    "L_lick + L_R": ["L_lick", "L_R"],
    "L_lick + L_R_fast + L_R_slow": ["L_lick", "L_R_fast", "L_R_slow"],
    "L_tail": ["L_tail"],
    "lick parts": ["L_lick", "L_R_fast", "L_R_slow", "L_U", "L_N", "L_win"],
}
plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False, "savefig.dpi": 150})


def fit_mouse(args):
    """Held-out parts of the base and lick models for one mouse's site-trials."""
    subj, d, M, lick = args
    codes, uniq = pd.factorize(d.group)
    ng = len(uniq)
    y = cm.demean(d.pre.to_numpy(float), codes, ng)[:, 0]
    trend = cm.demean(d.trial.to_numpy(float), codes, ng)[:, 0]
    fold = cm.folds(d.session.to_numpy())
    Xo = cm.demean(cm.fir_block(M["Ls"], M["C"], cm.KNOTS_S, cm.LMAX_S), codes, ng)
    Xl = cm.demean(lick, codes, ng)
    nk, nl = len(cm.KNOTS_S), len(KNOTS_L)
    parts = {k: np.full(len(y), np.nan) for k in PARTS}
    r2 = {}
    for name, X in (("base", Xo), ("lick", np.column_stack([Xo, Xl]))):
        A = np.column_stack([X, trend])
        p = np.full(len(y), np.nan)
        for f in range(NFOLD):
            tr, te = fold != f, fold == f
            if te.sum() == 0:
                continue
            b = cm.lsq(A[tr], y[tr])
            p[te] = A[te] @ b
            pre = "" if name == "base" else "L_"
            bR, bU, bN = b[:nk], b[nk:2 * nk], b[2 * nk:3 * nk]
            XR, XU, XN = Xo[te, :nk], Xo[te, nk:2 * nk], Xo[te, 2 * nk:3 * nk]
            parts[pre + "R_fast" if name == "base" else "L_R_fast"][te] = XR[:, FAST] @ bR[FAST]
            parts[pre + "R_slow" if name == "base" else "L_R_slow"][te] = XR[:, ~FAST] @ bR[~FAST]
            parts[pre + "U"][te] = XU @ bU
            parts[pre + "N"][te] = XN @ bN
            if name == "lick":
                parts["L_R"][te] = XR @ bR
                bl = b[3 * nk:3 * nk + nl + 1]
                parts["L_lick"][te] = Xl[te, :nl] @ bl[:nl]
                parts["L_win"][te] = Xl[te, nl] * bl[nl]
        r2[name] = 1 - ((y - p) ** 2).sum() / (y ** 2).sum()
    parts["tail"] = parts["R_fast"] + parts["R_slow"] + parts["U"] + parts["N"]
    parts["L_tail"] = parts["L_lick"] + parts["L_R"] + parts["L_U"] + parts["L_N"]
    out = d[["subject", "session", "trial", "site"]].copy()
    for k, v in parts.items():
        out[k] = v
    return out, dict(subject=subj, r2_base=r2["base"], r2_lick=r2["lick"])


def detrend(d, cols):
    out = d.copy()
    for ses, g in d.groupby("session"):
        x = g.trial.to_numpy(float)
        X = np.c_[np.ones(len(x)), x - x.mean()]
        P = X @ np.linalg.pinv(X)
        for c in cols:
            out.loc[g.index, c] = g[c].to_numpy(float) - P @ g[c].to_numpy(float)
    return out


def fit_rt(g):
    """``m12_tail_vs_q.fit_mouse`` for these models: standardized OLS, 5-fold by session (sorted, i % 5)."""
    rows = []
    ses = np.array(sorted(g.session.unique()))
    fold = {s: i % NFOLD for i, s in enumerate(ses)}
    f = g.session.map(fold).to_numpy()
    y = g.log_rt.to_numpy(float)
    for name, cols in MODELS.items():
        X = g[cols].to_numpy(float)
        sd0 = X.std(0)
        sd0[sd0 == 0] = 1
        Xs = (X - X.mean(0)) / sd0
        b = np.linalg.lstsq(np.c_[np.ones(len(y)), Xs], y, rcond=None)[0]
        sse = sst = 0.0
        for k in range(NFOLD):
            tr, te = f != k, f == k
            if te.sum() == 0 or tr.sum() < 50:
                continue
            m, sd = X[tr].mean(0), X[tr].std(0)
            sd[sd == 0] = 1
            bb = np.linalg.lstsq(np.c_[np.ones(tr.sum()), (X[tr] - m) / sd], y[tr], rcond=None)[0]
            p = np.c_[np.ones(te.sum()), (X[te] - m) / sd] @ bb
            sse += ((y[te] - p) ** 2).sum()
            sst += ((y[te] - y[tr].mean()) ** 2).sum()
        rows.append(dict(model=name, cv_r2=1 - sse / sst, **{f"b_{c}": b[i + 1] for i, c in enumerate(cols)}))
    return rows


def main(n_jobs=6):
    os.makedirs(OUT, exist_ok=True)
    counts = []
    s = pd.read_parquet(cm.SITE_TRIALS, columns=["subject", "session", "trial", "region", "site", "pre", "include",
                                                 "log_rt"])
    s = s[(s.region == "latNAcc") & np.isfinite(s.pre)].copy()
    s["group"] = s.site + "|" + s.session
    counts.append(("DA lateral NAc site-trials with a pre-cue level (impulse rows)", len(s), s.session.nunique(),
                   s.subject.nunique()))
    sessions = sorted(s.session.unique())
    mats = cm.session_events_all(sessions, n_jobs=n_jobs)
    with ProcessPoolExecutor(n_jobs) as ex:
        extra = dict(ex.map(session_extra, sessions, chunksize=4))
    jobs = []
    for subj, g in s.groupby("subject"):
        g = g.sort_values(["session", "site", "trial"]).reset_index(drop=True)
        M = cm.stack_rows(g, mats)
        parts = []
        for ses, ix in g.groupby("session", sort=False).indices.items():
            v = extra[ses]
            pos = pd.Series(np.arange(len(v["trial"])), index=v["trial"]).reindex(g.trial.to_numpy()[ix])
            parts.append(v["lick"][pos.to_numpy()])
        jobs.append((subj, g, M, np.concatenate(parts)))
    with ProcessPoolExecutor(n_jobs) as ex:
        out = list(ex.map(fit_mouse, jobs))
    P = pd.concat([o[0] for o in out], ignore_index=True)
    R2 = pd.DataFrame([o[1] for o in out])
    R2.to_csv(f"{OUT}/da_model_r2_per_mouse.csv", index=False)
    print("DA held-out R2 (mean over mice): base %.4f, +lick %.4f" % (R2.r2_base.mean(), R2.r2_lick.mean()))
    s = s.merge(P, on=["subject", "session", "trial", "site"], how="left")
    s = s[s.include.astype(bool) & np.isfinite(s.log_rt)]
    counts.append(("  M-12 included, with a lick RT", len(s), s.session.nunique(), s.subject.nunique()))
    d = s.groupby(["subject", "session", "trial"], as_index=False).agg(
        log_rt=("log_rt", "first"), pre=("pre", "mean"), **{k: (k, "mean") for k in PARTS})
    counts.append(("  one row per trial (sites averaged)", len(d), d.session.nunique(), d.subject.nunique()))
    counts = pd.DataFrame(counts, columns=["step", "rows", "sessions", "mice"])
    counts.to_csv(f"{OUT}/counts.csv", index=False)
    pd.set_option("display.width", 250)
    print(counts.to_string(index=False))
    cols = ["log_rt", "pre"] + PARTS
    dd = detrend(d, cols)
    dd.to_parquet(f"{OUT}/trials_detrended.parquet")

    # raw: SD of each part and its Spearman with log RT, per session, mouse means
    sdm = dd.groupby(["subject", "session"])[PARTS].std().groupby("subject").mean()
    cr = []
    for (subj, ses), g in dd.groupby(["subject", "session"]):
        if len(g) < 30:
            continue
        for c in [c for c in PARTS if c != "L_win"] + ["pre"]:
            cr.append(dict(subject=subj, session=ses, part=c, rho=spearmanr(g[c], g.log_rt)[0]))
        for a, b in (("L_lick", "L_R_slow"), ("L_lick", "L_R"), ("R_fast", "R_slow"), ("L_lick", "R_fast")):
            cr.append(dict(subject=subj, session=ses, part=f"{a} x {b}", rho=spearmanr(g[a], g[b])[0]))
    cr = pd.DataFrame(cr)
    cmn = cr.groupby(["part", "subject"]).rho.mean().reset_index()
    rs = cmn.groupby("part").rho.agg(rho="mean", mice_neg=lambda v: f"{(v < 0).sum()}/{len(v)}",
                                     p=lambda v: wilcoxon(v).pvalue)
    rs["sd_within_session"] = sdm.mean().reindex(rs.index)
    rs.to_csv(f"{OUT}/raw_correlations.csv")
    print("\n== raw: Spearman with log RT (or between parts), per session, mean over mice; within-session SD ==")
    print(rs.round(4).to_string())

    res = []
    for subj, g in dd.groupby("subject"):
        for r in fit_rt(g):
            res.append(dict(subject=subj, n=len(g), **r))
    res = pd.DataFrame(res)
    res.to_csv(f"{OUT}/fits_per_mouse.csv", index=False)
    summ = []
    for name, g in res.groupby("model", sort=False):
        row = dict(model=name, cv_r2_mean=g.cv_r2.mean(), cv_r2_median=g.cv_r2.median())
        for c in [c for c in g.columns if c.startswith("b_") and g[c].notna().any()]:
            v = g[c].dropna()
            row[c] = f"{v.mean():+.4f} ({(v < 0).sum()}/{len(v)} neg, p {wilcoxon(v).pvalue:.2g})"
        summ.append(row)
    summ = pd.DataFrame(summ)
    summ.to_csv(f"{OUT}/fits_summary.csv", index=False)
    print("\n== log RT models ==")
    for _, r in summ.iterrows():
        bs = "; ".join(f"{k[2:]} {v}" for k, v in r.items() if k.startswith("b_") and isinstance(v, str))
        print(f"{r.model:32s} R2 {r.cv_r2_mean:.4f} (median {r.cv_r2_median:.4f})  {bs}")
    w = res.pivot(index="subject", columns="model", values="cv_r2")
    inc = []
    for a, b in [("R_fast + R_slow", "R_fast"), ("R_fast + R_slow", "R_slow"), ("R_slow", "R_fast"),
                 ("L_lick + L_R", "L_lick"), ("L_lick + L_R", "L_R"), ("L_R", "L_lick"),
                 ("L_lick + L_R_fast + L_R_slow", "L_lick + L_R"),
                 ("L_lick + L_R_fast + L_R_slow", "R_fast + R_slow"),
                 ("lick parts", "base parts"), ("lick parts", "L_lick + L_R_fast + L_R_slow"),
                 ("L_tail", "tail"), ("tail", "L_lick + L_R")]:
        v = w[a] - w[b]
        inc.append(dict(comparison=f"{a} - {b}", mean=v.mean(), median=v.median(),
                        mice_pos=f"{(v > 0).sum()}/{len(v)}", p=wilcoxon(v).pvalue))
    inc = pd.DataFrame(inc)
    inc.to_csv(f"{OUT}/cv_increments.csv", index=False)
    print("\n== gains in held-out R2 ==")
    print(inc.round(5).to_string(index=False))
    figures(dd, res, cmn)


def figures(dd, res, cmn):
    fig, ax = plt.subplots(1, 3, figsize=(14, 3.8))
    g = dd.copy()
    for c, nm in (("L_lick", "lick_t"), ("L_R_slow", "slow_t")):
        g[nm] = g.groupby("session")[c].transform(lambda v: pd.qcut(v.rank(method="first"), 3, labels=False))
    m = g.groupby(["subject", "slow_t", "lick_t"]).log_rt.mean().reset_index()
    cols = ["#999999", "#56B4E9", "#E69F00"]
    for k in range(3):
        s = m[m.slow_t == k].groupby("lick_t").log_rt.agg(["mean", "sem"])
        ax[0].errorbar(s.index + (k - 1) * 0.05, s["mean"], s["sem"], color=cols[k], marker="o",
                       label=["slow reward part low", "mid", "high"][k])
        s = m[m.lick_t == k].groupby("slow_t").log_rt.agg(["mean", "sem"])
        ax[1].errorbar(s.index + (k - 1) * 0.05, s["mean"], s["sem"], color=cols[k], marker="o",
                       label=["lick part low", "mid", "high"][k])
    ax[0].set_xticks([0, 1, 2], ["lick part low", "mid", "high"])
    ax[0].set_ylabel("log RT, detrended within session")
    ax[0].set_title("RT by lick-part tercile, within slow-reward-part terciles", fontsize=8)
    ax[1].set_xticks([0, 1, 2], ["slow reward part low", "mid", "high"])
    ax[1].set_title("RT by slow-reward-part tercile, within lick-part terciles", fontsize=8)
    for a in ax[:2]:
        a.legend(frameon=False, fontsize=6)
    order = ["tail", "R_fast", "R_slow", "U", "N", "L_lick", "L_R", "L_R_fast", "L_R_slow", "L_U", "L_N", "pre"]
    for i, p in enumerate(order):
        v = cmn[cmn.part == p].rho
        ax[2].scatter(np.full(len(v), i) + np.random.default_rng(i).uniform(-.15, .15, len(v)), v, s=8, color="grey")
        ax[2].plot([i - .3, i + .3], [v.mean()] * 2, color="k", lw=2)
    ax[2].axhline(0, color="k", lw=0.5)
    ax[2].set_xticks(range(len(order)), order, rotation=60, ha="right")
    ax[2].set_ylabel("Spearman ρ with log RT, per session, mouse mean")
    ax[2].set_title("each part of the held-out tail vs log RT", fontsize=8)
    fig.suptitle("2. Raw: which part of the DA tail goes with RT (lateral NAc; mean ± SEM over mice)", fontsize=9)
    fig.tight_layout()
    fig.savefig(f"{OUT}/fig1_raw.png")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 3.8))
    order = list(MODELS)
    w = res.pivot(index="subject", columns="model", values="cv_r2")[order]
    for _, r in w.iterrows():
        ax.plot(range(len(order)), r.values, color="lightgrey", lw=0.6)
    ax.plot(range(len(order)), w.mean().values, color="#D55E00", marker="o", lw=2)
    ax.set_xticks(range(len(order)), order, rotation=50, ha="right")
    ax.set_ylabel("held-out R² of log RT (5-fold by session)")
    ax.set_title("2. log RT on parts of the held-out DA tail (mice grey, mean); L_ = from the model with licks",
                 fontsize=8)
    fig.tight_layout()
    fig.savefig(f"{OUT}/fig2_models.png")
    plt.close(fig)


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 6)
