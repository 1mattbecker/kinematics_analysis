"""M-12: does the pre-cue DA tail predict RT beyond the behaviour model's value (Q)?

Matt 2026-12-09: "agree on m12 da tail vs Q". The impulse-response model (``m12_impulse.py``) gives each trial a
held-out prediction of the pre-cue DA level from the summed tails of past outcomes (``pred_fir``, fitted on other
sessions). The Q-learning model gives each trial a value (``Q_sum``, ``max(Q_left, Q_right)``, ``Q_chosen``).
Both are built from reward history; one in seconds (the tail), one in trials (Q). Question: which predicts the next
lick RT, and does either add to the other?

Rows: responded trials with a lick RT in M-12's included set (``include``), DA lateral NAc; the pre-cue level and
tail averaged over a mouse's lateral NAc sites in that session, so each trial counts once.
Per mouse: within-session demeaning and a linear trial trend removed from every variable; OLS of log RT on
standardized predictors; 5-fold CV by session (held-out R2); Wilcoxon over mice.

Outputs ``scratch/dane/m12/tail_vs_q/``. Run: python docs/dane_ports/m12_tail_vs_q.py
"""
from __future__ import annotations

import os

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon, spearmanr
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

DATA = "/root/capsule/data/DANE_bilateral"
SITE_TRIALS = "/root/capsule/scratch/dane/m12/precue_state/site_trials.parquet"
HELDOUT = "/root/capsule/scratch/dane/m12/impulse/heldout_predictions.parquet"
OUT = "/root/capsule/scratch/dane/m12/tail_vs_q"
REGION = "latNAcc"
NFOLD = 5
plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False, "savefig.dpi": 150})


def load():
    """One row per trial (lateral NAc DA averaged over sites) with log RT, pre, tail and Q."""
    counts = []
    s = pd.read_parquet(SITE_TRIALS)
    s = s[s.region == REGION]
    counts.append(("lateral NAc site-trials", len(s), s.session.nunique(), s.subject.nunique()))
    h = pd.read_parquet(HELDOUT)
    h = h[h.region == REGION][["site", "session", "trial", "pred_fir", "pred_exp2", "pred_last_only"]]
    s = s.merge(h, on=["site", "session", "trial"], how="left")
    s = s[s.include.astype(bool) & np.isfinite(s.log_rt)]
    counts.append(("included (M-12 rule), with a lick RT", len(s), s.session.nunique(), s.subject.nunique()))
    s = s[np.isfinite(s.pred_fir)]
    counts.append(("with a held-out tail prediction", len(s), s.session.nunique(), s.subject.nunique()))
    d = (s.groupby(["subject", "session", "trial"], as_index=False)
         .agg(pre=("pre", "mean"), tail=("pred_fir", "mean"), tail_exp2=("pred_exp2", "mean"),
              tail_last=("pred_last_only", "mean"), log_rt=("log_rt", "first"), n_sites=("site", "nunique")))
    counts.append(("trials (sites averaged)", len(d), d.session.nunique(), d.subject.nunique()))
    q = []
    for ses in d.session.unique():
        subj = ses.split("_")[0]
        t = pd.read_parquet(f"{DATA}/{subj}/{ses}/df_trials.parquet",
                            columns=["trial", "Q_left", "Q_right", "Q_sum", "Q_chosen", "Q_Delta"])
        t["session"] = ses
        q.append(t)
    q = pd.concat(q)
    q["Q_max"] = q[["Q_left", "Q_right"]].max(axis=1)
    q["Q_absdiff"] = (q.Q_left - q.Q_right).abs()
    d = d.merge(q[["session", "trial", "Q_sum", "Q_max", "Q_chosen", "Q_absdiff"]], on=["session", "trial"], how="left")
    d = d[np.isfinite(d[["Q_sum", "Q_max", "Q_chosen"]]).all(axis=1)]
    counts.append(("with Q (finite)", len(d), d.session.nunique(), d.subject.nunique()))
    d["resid"] = d["pre"] - d["tail"]                  # pre-cue DA not explained by the tail
    return d, pd.DataFrame(counts, columns=["step", "trials", "sessions", "mice"])


def detrend(d, cols):
    """Remove the session mean and a linear trial trend from each column, within session."""
    out = d.copy()
    for ses, g in d.groupby("session"):
        x = g.trial.to_numpy(float)
        X = np.c_[np.ones(len(x)), x - x.mean()]
        P = X @ np.linalg.pinv(X)
        for c in cols:
            out.loc[g.index, c] = g[c].to_numpy(float) - P @ g[c].to_numpy(float)
    return out


MODELS = {
    "tail": ["tail"],
    "Q_sum": ["Q_sum"],
    "Q_max": ["Q_max"],
    "Q_chosen": ["Q_chosen"],
    "pre": ["pre"],
    "tail + Q_sum": ["tail", "Q_sum"],
    "tail + Q_max": ["tail", "Q_max"],
    "tail + Q_chosen": ["tail", "Q_chosen"],
    "tail + Q_sum + resid": ["tail", "Q_sum", "resid"],
    "pre + Q_sum": ["pre", "Q_sum"],
}


def fit_mouse(g):
    """Coefficients (standardized) and held-out R2 per model for one mouse."""
    rows = []
    ses = np.array(sorted(g.session.unique()))
    fold = {s: i % NFOLD for i, s in enumerate(ses)}
    f = g.session.map(fold).to_numpy()
    y = g.log_rt.to_numpy(float)
    for name, cols in MODELS.items():
        X = g[cols].to_numpy(float)
        Xs = (X - X.mean(0)) / X.std(0)
        b = np.linalg.lstsq(np.c_[np.ones(len(y)), Xs], y, rcond=None)[0]
        sse = sst = 0.0
        for k in range(NFOLD):
            tr, te = f != k, f == k
            if te.sum() == 0 or tr.sum() < 50:
                continue
            m, sd = X[tr].mean(0), X[tr].std(0)
            bb = np.linalg.lstsq(np.c_[np.ones(tr.sum()), (X[tr] - m) / sd], y[tr], rcond=None)[0]
            p = np.c_[np.ones(te.sum()), (X[te] - m) / sd] @ bb
            sse += ((y[te] - p) ** 2).sum()
            sst += ((y[te] - y[tr].mean()) ** 2).sum()
        rows.append(dict(model=name, cv_r2=1 - sse / sst,
                         **{f"b_{c}": b[i + 1] for i, c in enumerate(cols)}))
    return rows


def main():
    os.makedirs(OUT, exist_ok=True)
    d, counts = load()
    counts.to_csv(f"{OUT}/counts.csv", index=False)
    print(counts.to_string(index=False))
    cols = ["pre", "tail", "tail_exp2", "tail_last", "resid", "log_rt", "Q_sum", "Q_max", "Q_chosen", "Q_absdiff"]
    dd = detrend(d, cols)
    dd.to_parquet(f"{OUT}/trials_detrended.parquet")

    # raw: correlations between predictors, per session, mouse means
    pairs = [("tail", "Q_sum"), ("tail", "Q_max"), ("tail", "Q_chosen"), ("pre", "Q_sum"), ("resid", "Q_sum"),
             ("tail", "log_rt"), ("Q_sum", "log_rt"), ("Q_max", "log_rt"), ("pre", "log_rt"), ("resid", "log_rt")]
    cr = []
    for (subj, ses), g in dd.groupby(["subject", "session"]):
        if len(g) < 30:
            continue
        for a, b in pairs:
            cr.append(dict(subject=subj, session=ses, pair=f"{a} x {b}", rho=spearmanr(g[a], g[b])[0]))
    cr = pd.DataFrame(cr)
    cm = cr.groupby(["pair", "subject"]).rho.mean().reset_index()
    csum = cm.groupby("pair").rho.agg(["mean", "count", lambda v: (v > 0).sum(),
                                       lambda v: wilcoxon(v).pvalue]).round(4)
    csum.columns = ["rho_mouse_mean", "mice", "mice_pos", "p"]
    csum.to_csv(f"{OUT}/correlations.csv")
    print(csum.to_string())

    res = []
    for subj, g in dd.groupby("subject"):
        for r in fit_mouse(g):
            res.append(dict(subject=subj, n=len(g), **r))
    res = pd.DataFrame(res)
    res.to_csv(f"{OUT}/fits_per_mouse.csv", index=False)
    summ = []
    for name, g in res.groupby("model", sort=False):
        row = dict(model=name, cv_r2_mean=g.cv_r2.mean(), cv_r2_median=g.cv_r2.median())
        for c in [c for c in g.columns if c.startswith("b_") and g[c].notna().any()]:
            v = g[c].dropna()
            row[c] = v.mean()
            row[c + "_neg"] = f"{(v < 0).sum()}/{len(v)}"
            row[c + "_p"] = wilcoxon(v).pvalue
        summ.append(row)
    summ = pd.DataFrame(summ)
    summ.to_csv(f"{OUT}/fits_summary.csv", index=False)
    pd.set_option("display.width", 250)
    print(summ.round(4).to_string(index=False))
    # added held-out R2
    w = res.pivot(index="subject", columns="model", values="cv_r2")
    inc = []
    for a, b in [("tail + Q_sum", "Q_sum"), ("tail + Q_sum", "tail"), ("tail + Q_max", "Q_max"),
                 ("tail + Q_max", "tail"), ("tail + Q_chosen", "Q_chosen"), ("tail + Q_chosen", "tail"), ("tail + Q_sum + resid", "tail + Q_sum"), ("pre + Q_sum", "Q_sum"),
                 ("pre + Q_sum", "pre"), ("Q_sum", "tail"), ("pre", "tail")]:
        v = w[a] - w[b]
        inc.append(dict(comparison=f"{a} - {b}", mean=v.mean(), mice_pos=f"{(v > 0).sum()}/{len(v)}",
                        p=wilcoxon(v).pvalue))
    inc = pd.DataFrame(inc)
    inc.to_csv(f"{OUT}/cv_increments.csv", index=False)
    print(inc.round(5).to_string(index=False))
    figures(d, dd, res, cm)


def figures(d, dd, res, cm):
    # fig1: raw RT by tail tercile x Q_sum tercile (within session), mouse means
    g = dd.copy()
    g["tail_t"] = g.groupby("session")["tail"].transform(lambda v: pd.qcut(v.rank(method="first"), 3, labels=False))
    g["q_t"] = g.groupby("session").Q_sum.transform(lambda v: pd.qcut(v.rank(method="first"), 3, labels=False))
    m = g.groupby(["subject", "q_t", "tail_t"]).log_rt.mean().reset_index()
    fig, ax = plt.subplots(1, 3, figsize=(11, 3.3))
    cols = ["#999999", "#56B4E9", "#E69F00"]
    for qt in range(3):
        s = m[m.q_t == qt].groupby("tail_t").log_rt.agg(["mean", "sem"])
        ax[0].errorbar(s.index + (qt - 1) * 0.05, s["mean"], s["sem"], color=cols[qt], marker="o",
                       label=["Q_sum low", "Q_sum mid", "Q_sum high"][qt])
    ax[0].set_xticks([0, 1, 2], ["tail low", "mid", "high"])
    ax[0].set_ylabel("log RT, detrended within session")
    ax[0].set_title("RT by DA tail tercile within Q_sum tercile")
    ax[0].legend(frameon=False)
    for tt in range(3):
        s = m[m.tail_t == tt].groupby("q_t").log_rt.agg(["mean", "sem"])
        ax[1].errorbar(s.index + (tt - 1) * 0.05, s["mean"], s["sem"], color=cols[tt], marker="o",
                       label=["tail low", "tail mid", "tail high"][tt])
    ax[1].set_xticks([0, 1, 2], ["Q_sum low", "mid", "high"])
    ax[1].set_title("RT by Q_sum tercile within DA tail tercile")
    ax[1].legend(frameon=False)
    # correlations
    order = ["tail x Q_sum", "tail x Q_max", "tail x Q_chosen", "pre x Q_sum", "resid x Q_sum",
             "tail x log_rt", "Q_sum x log_rt", "Q_max x log_rt", "pre x log_rt", "resid x log_rt"]
    for i, p in enumerate(order):
        v = cm[cm.pair == p].rho
        ax[2].scatter(np.full(len(v), i) + np.random.default_rng(i).uniform(-.15, .15, len(v)), v, s=8, color="grey")
        ax[2].plot([i - .3, i + .3], [v.mean()] * 2, color="k", lw=2)
    ax[2].axhline(0, color="k", lw=0.5)
    ax[2].set_xticks(range(len(order)), order, rotation=60, ha="right")
    ax[2].set_ylabel("Spearman ρ per session, mouse mean")
    ax[2].set_title("correlations (detrended within session)")
    fig.suptitle("1. Raw: DA tail, Q and lick RT (DA lateral NAc, mice; mean ± SEM over mice)")
    fig.tight_layout()
    fig.savefig(f"{OUT}/fig1_raw.png")
    plt.close(fig)

    # fig2: coefficients and cv R2
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.5))
    terms = [("tail", "b_tail"), ("Q_sum", "b_Q_sum"), ("pre", "b_pre"), ("tail + Q_sum", "b_tail"),
             ("tail + Q_sum", "b_Q_sum"), ("tail + Q_sum + resid", "b_resid"), ("pre + Q_sum", "b_pre"),
             ("pre + Q_sum", "b_Q_sum")]
    for i, (mname, c) in enumerate(terms):
        v = res[res.model == mname][c]
        ax[0].scatter(np.full(len(v), i), v, s=8, color="grey")
        ax[0].plot([i - .3, i + .3], [v.mean()] * 2, color="k", lw=2)
    ax[0].axhline(0, color="k", lw=0.5)
    ax[0].set_xticks(range(len(terms)), [f"{c[2:]}\n| {m}" for m, c in terms], rotation=60, ha="right", fontsize=6)
    ax[0].set_ylabel("log RT per SD of predictor")
    ax[0].set_title("coefficients (per mouse)")
    order = ["tail", "pre", "Q_sum", "Q_max", "Q_chosen", "tail + Q_sum", "tail + Q_max", "tail + Q_chosen", "pre + Q_sum",
             "tail + Q_sum + resid"]
    w = res.pivot(index="subject", columns="model", values="cv_r2")[order]
    for s, r in w.iterrows():
        ax[1].plot(range(len(order)), r.values, color="lightgrey", lw=0.6)
    ax[1].plot(range(len(order)), w.mean().values, color="#D55E00", marker="o", lw=2)
    ax[1].set_xticks(range(len(order)), order, rotation=60, ha="right")
    ax[1].set_ylabel("held-out R² of log RT (5-fold by session)")
    ax[1].set_title("held-out R² (mice grey, mean)")
    fig.tight_layout()
    fig.savefig(f"{OUT}/fig2_models.png")
    plt.close(fig)


if __name__ == "__main__":
    main()
