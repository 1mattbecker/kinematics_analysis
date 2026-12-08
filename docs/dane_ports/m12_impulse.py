"""M-12 streaks, step 2: the impulse response of the pre-cue level to each outcome, and whether outcomes sum linearly.

Matt 2026-12-08: does the tail of each outcome response sum linearly over trials, and does that explain Rachel and
Kenta's monotonic pre-cue level by consecutive outcomes (``m12_streaks.py``)? Define the impulse response's
time constant and shape for reward vs no reward.

Model (per mouse, within site-session, plus a linear trend over trials in each site-session):

    pre_i = b_ss + c_ss * trial_i + sum over past events e: h_type(e)(T_i - t_e)

- pre_i: M-12's pre-cue level (mean z over -1..0 s before go cue i, ``site_trials.parquet``), all trials with one.
- T_i = go cue - 0.5 s (centre of the window); events e are the outcomes of earlier trials (``t_e`` before go cue - 1 s):
  ``R`` rewarded (earned or extra reward; at the outcome time), ``U`` responded and not rewarded (outcome time),
  ``N`` no response (at that trial's go cue). Events more than ``LMAX`` s back are ignored.
- h_type: the impulse response, estimated three ways:
  * ``fir``: free shape, piecewise linear between ``KNOTS`` (s); lags below the first knot count at it.
  * ``exp1``: a_type * exp(-lag / tau), one tau shared by the types (grid).
  * ``exp2``: a1_type * exp(-lag / tau1) + a2_type * exp(-lag / tau2), tau1 < tau2 shared (grid).
  * ``last_only``: ``fir`` but only the most recent event counts (no summation): the null for linear summation.
  * ``fir_hist``: ``fir`` with R and U each split by the previous outcome (R after R vs after not-R, U likewise):
    linear summation says the split kernels are equal.
  Per outcome type, 1- and 2-exponential curves are also fitted to the mouse's ``fir`` kernel (``tau`` per type).

Validity: 5-fold cross-validation by session within mouse (held-out R2 of the within-site-session level); held-out
prediction of Rachel's streak curve (``num_reward_past`` of the previous trial, -6..6) against the observed curve,
per mouse; residual by streak value (Wilcoxon over mice).

Outputs ``scratch/dane/m12/impulse/``: CSVs and ``fig1_kernels``, ``fig2_tau``, ``fig3_streak_prediction``,
``fig4_history_split``, ``fig5_cv``.
Run:  python docs/dane_ports/m12_impulse.py [N_JOBS]
"""
from __future__ import annotations

import os
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
from scipy.optimize import curve_fit
from scipy.stats import wilcoxon
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from m12_streaks import streaks  # noqa: E402  Rachel's streak, as in step 1

DATA = "/root/capsule/data/DANE_bilateral"
SITE_TRIALS = "/root/capsule/scratch/dane/m12/precue_state/site_trials.parquet"
OUT = "/root/capsule/scratch/dane/m12/impulse"
REGIONS = {"latNAcc": "DA (lateral NAc)", "PL": "NE (PL)", "medNAcc": "DA (medial NAc)"}
COL = {"latNAcc": "#D55E00", "PL": "#0072B2", "medNAcc": "#E69F00"}
TYPES = ["R", "U", "N"]
TCOL = {"R": "#E69F00", "U": "#999999", "N": "#56B4E9"}
KNOTS = np.array([5, 6, 7, 8.5, 10, 12.5, 15, 20, 27, 36, 50, 70, 100, 140, 200, 300], float)
LMAX = 300.0
MAXEV = 80                       # past events kept per trial (enough for 300 s)
TAU1 = np.geomspace(1, 20, 16)
TAU2 = np.geomspace(20, 600, 12)
TAU_EXP1 = np.geomspace(1, 600, 40)
NFOLD = 5
MAXK = 6
MIN_N = 5
plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False, "savefig.dpi": 150})


# --------------------------------------------------------------------------------------
def session_events(ses):
    """Lag and type matrices (trials x MAXEV) of the past events before each trial's pre-cue window."""
    subj = ses.split("_")[0]
    t = pd.read_parquet(f"{DATA}/{subj}/{ses}/df_trials.parquet").sort_values("trial").reset_index(drop=True)
    cue = t.goCue_start_time_in_session.to_numpy(float)
    resp = (t.animal_response < 2).to_numpy()
    rew = (t.earned_reward.astype(float) + t.extra_reward.astype(float)).to_numpy() > 0
    out_t = t.reward_outcome_time_in_session.to_numpy(float)
    rt = t.reward_time_in_session.to_numpy(float) if "reward_time_in_session" in t else np.full(len(t), np.nan)
    ev_t = np.where(resp, out_t, np.where(rew & np.isfinite(rt), rt, cue))
    ev_c = np.where(rew, 0, np.where(resp, 1, 2))          # R, U, N
    prev = np.r_[-1, ev_c[:-1]]                             # type of the event before this one (-1: none)
    n = len(t)
    L = np.full((n, MAXEV), np.nan)
    C = np.full((n, MAXEV), -1, int)
    P = np.full((n, MAXEV), -1, int)
    for i in range(n):
        j = np.arange(i)[::-1][:MAXEV]                     # earlier trials, most recent first
        lag = cue[i] - 0.5 - ev_t[j]
        ok = (ev_t[j] < cue[i] - 1.0) & (lag <= LMAX)
        k = ok.sum()
        L[i, :k], C[i, :k], P[i, :k] = lag[ok], ev_c[j][ok], prev[j][ok]
    return pd.DataFrame(dict(session=ses, trial=t.trial.to_numpy())), L, C, P


def tent(lag):
    """Trials x events x knots piecewise-linear weights (lags below the first knot count at it; beyond the last: 0)."""
    lag = np.where(np.isfinite(lag), np.maximum(lag, KNOTS[0]), np.nan)
    W = np.zeros(lag.shape + (len(KNOTS),))
    for k in range(len(KNOTS)):
        lo = KNOTS[k - 1] if k > 0 else KNOTS[0]
        hi = KNOTS[k + 1] if k < len(KNOTS) - 1 else KNOTS[-1]
        w = np.zeros(lag.shape)
        if k > 0:
            m = (lag >= lo) & (lag <= KNOTS[k])
            w[m] = (lag[m] - lo) / (KNOTS[k] - lo)
        if k < len(KNOTS) - 1:
            m = (lag >= KNOTS[k]) & (lag < hi)
            w[m] = (hi - lag[m]) / (hi - KNOTS[k])
        if k == 0:
            w[lag == KNOTS[0]] = 1.0
        W[..., k] = np.nan_to_num(w)
    return W


def build_design(L, C, P):
    """Regressor blocks: fir (types x knots), last_only, fir_hist, and exp sums per tau."""
    W = tent(L)                                            # n x ev x knots
    X = {}
    X["fir"] = np.concatenate([(W * (C == c)[..., None]).sum(1) for c in range(3)], 1)
    first = np.zeros_like(C, bool)
    first[:, 0] = C[:, 0] >= 0
    X["last_only"] = np.concatenate([(W * ((C == c) & first)[..., None]).sum(1) for c in range(3)], 1)
    hist = []
    for c in (0, 1):
        for after_r in (True, False):
            m = (C == c) & ((P == 0) if after_r else (P != 0))
            hist.append((W * m[..., None]).sum(1))
    hist.append((W * (C == 2)[..., None]).sum(1))
    X["fir_hist"] = np.concatenate(hist, 1)
    taus = np.unique(np.r_[TAU1, TAU2, TAU_EXP1])
    E = {}
    for tau in taus:
        e = np.nan_to_num(np.exp(-L / tau))
        E[tau] = np.column_stack([(e * (C == c)).sum(1) for c in range(3)])
    return X, E


def demean(A, codes, ng):
    A = np.asarray(A, float).reshape(len(A), -1)
    cnt = np.bincount(codes, minlength=ng).astype(float)
    out = np.empty_like(A)
    for k in range(A.shape[1]):
        out[:, k] = A[:, k] - (np.bincount(codes, A[:, k], minlength=ng) / cnt)[codes]
    return out


# --------------------------------------------------------------------------------------
def fit_mouse(args):
    """All models for one mouse x region. Returns kernels, cv, taus, per-trial held-out predictions."""
    reg, subj, d, order, mats = args
    rng = np.random.default_rng(0)
    L = np.concatenate([mats[s][0] for s in order])
    C = np.concatenate([mats[s][1] for s in order])
    P = np.concatenate([mats[s][2] for s in order])
    # rows of d are (site, session, trial); mats rows are per session trial; index into them
    idx = d.mat_row.to_numpy()
    L, C, P = L[idx], C[idx], P[idx]
    X, E = build_design(L, C, P)
    codes, uniq = pd.factorize(d.ss)
    ng = len(uniq)
    trial_dm = demean(d.trial.to_numpy(float), codes, ng)[:, 0]  # within site-session linear trend
    y = demean(d.pre.to_numpy(), codes, ng)[:, 0]
    Xd = {k: np.column_stack([demean(v, codes, ng), trial_dm]) for k, v in X.items()}
    Ed = {k: demean(v, codes, ng) for k, v in E.items()}

    sessions = d.session.unique()
    fold_of = dict(zip(sessions, rng.permutation(len(sessions)) % NFOLD))
    fold = d.session.map(fold_of).to_numpy()

    def lsq(A, b):
        # tiny ridge, scaled per column (1e-4 of each column's own sum of squares), so a near-empty knot in a
        # training fold cannot blow up while well-filled columns are left essentially unpenalized
        G = A.T @ A
        d = np.diag(G).copy()
        d[d <= 0] = 1e-12
        return np.linalg.solve(G + 1e-4 * np.diag(d) + 1e-12 * np.eye(len(d)), A.T @ b)

    def exp1_fit(tr):
        best = None
        for tau in TAU_EXP1:
            A = np.column_stack([Ed[tau][tr], trial_dm[tr]])
            b = lsq(A, y[tr])
            s = ((y[tr] - A @ b) ** 2).sum()
            if best is None or s < best[0]:
                best = (s, tau, b)
        return best

    def exp2_fit(tr):
        best = None
        for t1 in TAU1:
            for t2 in TAU2:
                A = np.column_stack([Ed[t1][tr], Ed[t2][tr], trial_dm[tr]])
                b = lsq(A, y[tr])
                s = ((y[tr] - A @ b) ** 2).sum()
                if best is None or s < best[0]:
                    best = (s, t1, t2, b)
        return best

    pred = {m: np.full(len(y), np.nan) for m in ["fir", "last_only", "fir_hist", "exp1", "exp2"]}
    for f in range(NFOLD):
        tr, te = fold != f, fold == f
        if te.sum() == 0:
            continue
        for m in ["fir", "last_only", "fir_hist"]:
            b = lsq(Xd[m][tr], y[tr])
            pred[m][te] = Xd[m][te][:, :-1] @ b[:-1]      # the outcome part only (trend left out of the prediction)
            pred[m][te] += trial_dm[te] * b[-1]
        _, tau, b = exp1_fit(tr)
        pred["exp1"][te] = np.column_stack([Ed[tau][te], trial_dm[te]]) @ b
        _, t1, t2, b = exp2_fit(tr)
        pred["exp2"][te] = np.column_stack([Ed[t1][te], Ed[t2][te], trial_dm[te]]) @ b
    ss = (y ** 2).sum()
    cv = [dict(region=reg, subject=subj, model=m, cv_r2=1 - ((y - p) ** 2).sum() / ss) for m, p in pred.items()]
    # trend only, for reference
    pt = np.full(len(y), np.nan)
    for f in range(NFOLD):
        tr, te = fold != f, fold == f
        b = lsq(trial_dm[tr, None], y[tr])
        pt[te] = trial_dm[te] * b[0]
    cv.append(dict(region=reg, subject=subj, model="trend only", cv_r2=1 - ((y - pt) ** 2).sum() / ss))

    # full-data fits: kernels and taus
    nk = len(KNOTS)
    b = lsq(Xd["fir"], y)
    kern = [dict(region=reg, subject=subj, model="fir", type=TYPES[c], lag=KNOTS[k], h=b[c * nk + k])
            for c in range(3) for k in range(nk)]
    bh = lsq(Xd["fir_hist"], y)
    names = ["R after R", "R after not-R", "U after R", "U after not-R", "N"]
    kern += [dict(region=reg, subject=subj, model="fir_hist", type=names[c], lag=KNOTS[k], h=bh[c * nk + k])
             for c in range(5) for k in range(nk)]
    s1, tau, b1 = exp1_fit(np.ones(len(y), bool))
    s2, t1, t2, b2 = exp2_fit(np.ones(len(y), bool))
    taus = dict(region=reg, subject=subj, n=len(y), site_sessions=ng, sessions=len(sessions),
                exp1_tau=tau, exp2_tau1=t1, exp2_tau2=t2,
                **{f"exp1_a_{TYPES[c]}": b1[c] for c in range(3)},
                **{f"exp2_a1_{TYPES[c]}": b2[c] for c in range(3)},
                **{f"exp2_a2_{TYPES[c]}": b2[3 + c] for c in range(3)},
                trend_per_100_trials=b2[-1] * 100)
    # per-type curve fits to the fir kernel
    for c, ty in enumerate(TYPES):
        h = b[c * nk:(c + 1) * nk]
        try:
            p1, _ = curve_fit(lambda t, a, ta: a * np.exp(-t / ta), KNOTS, h, p0=[h[0] * 2, 8],
                              bounds=([-20, 0.5], [20, 1000]))
            taus[f"kernel_{ty}_exp1_a"], taus[f"kernel_{ty}_exp1_tau"] = p1
        except Exception:
            pass
        try:
            p2, _ = curve_fit(lambda t, a1, ta1, a2, ta2: a1 * np.exp(-t / ta1) + a2 * np.exp(-t / ta2), KNOTS, h,
                              p0=[h[0] * 2, 5, h[0] / 2, 60], bounds=([-20, 0.5, -20, 15], [20, 15, 20, 2000]))
            taus.update({f"kernel_{ty}_exp2_a1": p2[0], f"kernel_{ty}_exp2_tau1": p2[1],
                         f"kernel_{ty}_exp2_a2": p2[2], f"kernel_{ty}_exp2_tau2": p2[3]})
        except Exception:
            pass
    preds = d[["subject", "session", "site", "trial", "streak"]].copy()
    preds["region"] = reg
    preds["obs"] = y
    for m, p in pred.items():
        preds[f"pred_{m}"] = p
    return kern, cv, taus, preds


# --------------------------------------------------------------------------------------
def main(n_jobs=8):
    os.makedirs(OUT, exist_ok=True)
    d = pd.read_parquet(SITE_TRIALS, columns=["subject", "session", "trial", "region", "site", "pre"])
    n0 = len(d)
    d = d[d.region.isin(REGIONS) & np.isfinite(d.pre)].copy()
    n1 = len(d)
    sessions = sorted(d.session.unique())
    with ProcessPoolExecutor(n_jobs) as ex:
        res = list(ex.map(session_events, sessions, chunksize=4))
    mats, rows = {}, []
    for (tab, L, C, P) in res:
        s = tab.session.iloc[0]
        mats[s] = (L, C, P)
        tab["row"] = np.arange(len(tab))
        rows.append(tab)
    tab = pd.concat(rows)
    d = d.merge(tab, on=["session", "trial"], how="inner")
    st = pd.concat([streaks(s) for s in sessions])[["session", "trial", "streak"]]
    d = d.merge(st, on=["session", "trial"], how="left")
    d["ss"] = d.site + "|" + d.session
    counts = pd.DataFrame([dict(step="site-trials in site_trials.parquet", n=n0),
                           dict(step="three regions, with a pre-cue level", n=n1),
                           dict(step="matched to the asset's trials", n=len(d))])
    for reg in REGIONS:
        x = d[d.region == reg]
        counts.loc[len(counts)] = dict(step=f"  {REGIONS[reg]}: site-trials / site-sessions / mice",
                                       n=f"{len(x)} / {x.ss.nunique()} / {x.subject.nunique()}")
    counts.to_csv(f"{OUT}/counts.csv", index=False)
    print(counts.to_string(index=False))

    jobs = []
    for (reg, subj), g in d.groupby(["region", "subject"]):
        g = g.sort_values(["session", "site", "trial"]).reset_index(drop=True)
        order = list(dict.fromkeys(g.session))
        offs = np.cumsum([0] + [len(mats[s][0]) for s in order])[:-1]
        off = dict(zip(order, offs))
        g["mat_row"] = g.session.map(off) + g.row
        jobs.append((reg, subj, g, order, {s: mats[s] for s in order}))
    with ProcessPoolExecutor(n_jobs) as ex:
        out = list(ex.map(fit_mouse, jobs))
    K = pd.DataFrame([r for o in out for r in o[0]])
    CV = pd.DataFrame([r for o in out for r in o[1]])
    T = pd.DataFrame([o[2] for o in out])
    PR = pd.concat([o[3] for o in out])
    K.to_csv(f"{OUT}/kernels_per_mouse.csv", index=False)
    CV.to_csv(f"{OUT}/cv_r2_per_mouse.csv", index=False)
    T.to_csv(f"{OUT}/taus_per_mouse.csv", index=False)
    PR.to_parquet(f"{OUT}/heldout_predictions.parquet")
    summarize(K, CV, T, PR)


def summarize(K, CV, T, PR):
    pd.set_option("display.width", 250)
    # cv
    cw = CV.pivot_table(index=["region", "subject"], columns="model", values="cv_r2").reset_index()
    rows = []
    for reg, g in cw.groupby("region"):
        for m in ["trend only", "last_only", "exp1", "exp2", "fir", "fir_hist"]:
            r = dict(region=reg, model=m, cv_r2_median=g[m].median(), mice=len(g))
            if m != "fir":
                dlt = g["fir"] - g[m]
                r.update(fir_better_mice=int((dlt > 0).sum()), p_vs_fir=wilcoxon(dlt).pvalue if len(g) > 1 else np.nan)
            rows.append(r)
    cvs = pd.DataFrame(rows)
    cvs.to_csv(f"{OUT}/cv_r2_summary.csv", index=False)
    print("\n== held-out R2 ==")
    print(cvs.round(4).to_string(index=False))
    # taus
    cols = [c for c in T.columns if c not in ("region", "subject")]
    ts = T.groupby("region")[cols].median().T
    ts.to_csv(f"{OUT}/taus_summary.csv")
    print("\n== taus and amplitudes (median over mice) ==")
    print(ts.round(3).to_string())
    # streak prediction
    x = PR[PR.streak.abs().le(MAXK)]
    rows = []
    for m in ["obs", "pred_fir", "pred_last_only", "pred_exp1", "pred_exp2", "pred_fir_hist"]:
        g = x.groupby(["region", "subject", "streak"])[m].agg(["mean", "size"]).reset_index()
        g = g[g["size"] >= MIN_N]
        g["series"] = m
        rows.append(g)
    S = pd.concat(rows)
    S.to_csv(f"{OUT}/streak_obs_vs_pred_per_mouse.csv", index=False)
    w = S.pivot_table(index=["region", "subject", "streak"], columns="series", values="mean").reset_index()
    res = []
    for (reg, k), g in w.groupby(["region", "streak"]):
        r = dict(region=reg, streak=k, mice=len(g), obs=g.obs.mean())
        for m in ["pred_fir", "pred_last_only", "pred_exp1", "pred_exp2", "pred_fir_hist"]:
            dd = g.obs - g[m]
            r[m] = g[m].mean()
            r[f"resid_{m}"] = dd.mean()
            r[f"p_{m}"] = wilcoxon(dd).pvalue if len(g) > 1 and np.any(dd != 0) else np.nan
        res.append(r)
    res = pd.DataFrame(res)
    res.to_csv(f"{OUT}/streak_obs_vs_pred_summary.csv", index=False)
    print("\n== streak curve: observed vs held-out predicted (within site-session, z) ==")
    print(res[["region", "streak", "mice", "obs", "pred_fir", "pred_last_only", "pred_exp1", "pred_exp2",
               "resid_pred_fir", "p_pred_fir", "resid_pred_exp2", "p_pred_exp2"]].round(3).to_string(index=False))
    # slope of observed vs predicted streak curve (per mouse): 1 = linear summation explains the curve
    sl = []
    for (reg, subj), g in w.groupby(["region", "subject"]):
        for m in ["pred_fir", "pred_last_only", "pred_exp2"]:
            ok = g[[m, "obs"]].dropna()
            if len(ok) >= 5:
                sl.append(dict(region=reg, subject=subj, model=m, slope=np.polyfit(ok[m], ok.obs, 1)[0],
                               r=np.corrcoef(ok[m], ok.obs)[0, 1]))
    sl = pd.DataFrame(sl)
    sl.to_csv(f"{OUT}/streak_slope_per_mouse.csv", index=False)
    print("\n== observed streak curve regressed on predicted, per mouse (slope 1 = fully explained) ==")
    print(sl.groupby(["region", "model"])[["slope", "r"]].median().round(3).to_string())
    figures(K, CV, T, S, res, sl)


def figures(K, CV, T, S, res, sl):
    regs = [r for r in REGIONS if r in K.region.unique()]
    # fig1 kernels
    fig, ax = plt.subplots(1, len(regs), figsize=(4.6 * len(regs), 3.8))
    lag_f = np.geomspace(KNOTS[0], KNOTS[-1], 200)
    for a, reg in zip(np.atleast_1d(ax), regs):
        for ty in TYPES:
            k = K[(K.region == reg) & (K.model == "fir") & (K.type == ty)]
            for _, g in k.groupby("subject"):
                a.plot(g.lag, g.h, color=TCOL[ty], lw=0.4, alpha=0.4)
            s = k.groupby("lag").h.agg(["mean", "sem"])
            a.errorbar(s.index, s["mean"], s["sem"], color=TCOL[ty], marker="o", ms=3, capsize=2, lw=1.5,
                       label={"R": "rewarded", "U": "unrewarded", "N": "no response"}[ty])
            t = T[T.region == reg]
            if f"kernel_{ty}_exp2_tau1" in t:
                f2 = np.nanmedian([r[f"kernel_{ty}_exp2_a1"] * np.exp(-lag_f / r[f"kernel_{ty}_exp2_tau1"])
                                   + r[f"kernel_{ty}_exp2_a2"] * np.exp(-lag_f / r[f"kernel_{ty}_exp2_tau2"])
                                   for _, r in t.iterrows()], axis=0)
                a.plot(lag_f, f2, color=TCOL[ty], ls="--", lw=1)
        a.axhline(0, color="k", lw=0.5)
        a.set_xscale("log")
        a.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
        a.set_xticks([5, 10, 20, 50, 100, 300])
        a.set_xticklabels([5, 10, 20, 50, 100, 300])
        a.set_xlabel("time from the outcome to the pre-cue window (s)")
        a.set_title(f"{REGIONS[reg]}: impulse response per outcome", fontsize=8)
        a.set_ylabel("contribution to pre-cue level (z)")
    np.atleast_1d(ax)[0].legend(fontsize=7)
    fig.suptitle("1. Impulse response of the pre-cue level (free shape, all past outcomes summed); mice thin, "
                 "mean ± SEM over mice; dashed: median 2-exponential fit to each mouse's kernel", fontsize=9)
    fig.tight_layout()
    fig.savefig(f"{OUT}/fig1_kernels.png")
    plt.close(fig)

    # fig2 taus
    fig, ax = plt.subplots(1, 3, figsize=(12, 3.6))
    for j, reg in enumerate(regs):
        t = T[T.region == reg]
        jit = np.random.default_rng(j).uniform(-.12, .12, len(t))
        ax[0].scatter(j + jit, t.exp1_tau, color=COL[reg], s=12)
        ax[1].scatter(j - 0.2 + jit, t.exp2_tau1, color=COL[reg], s=12, marker="o")
        ax[1].scatter(j + 0.2 + jit, t.exp2_tau2, color=COL[reg], s=12, marker="s")
        for c, ty in enumerate(TYPES):
            ax[2].scatter(j + (c - 1) * 0.25 + jit / 2, t[f"exp2_a1_{ty}"], color=TCOL[ty], s=10, marker="o")
            ax[2].scatter(j + (c - 1) * 0.25 + jit / 2, t[f"exp2_a2_{ty}"], color=TCOL[ty], s=10, marker="s",
                          edgecolor="k", linewidth=0.3)
    for a in ax:
        a.set_xticks(range(len(regs)))
        a.set_xticklabels([REGIONS[r] for r in regs], fontsize=7)
    ax[0].set_yscale("log")
    ax[0].set_title("one exponential (shared by outcomes): τ (s)", fontsize=8)
    ax[1].set_yscale("log")
    ax[1].set_title("two exponentials: τ fast (circles), τ slow (squares), s", fontsize=8)
    ax[2].axhline(0, color="k", lw=0.5)
    ax[2].set_title("two exponentials: amplitude at lag 0 (z)\nfast (circles), slow (squares); "
                    "orange R, grey U, blue N", fontsize=8)
    fig.suptitle("2. Time constants per mouse (fitted on all trials, outcomes summed)", fontsize=9)
    fig.tight_layout()
    fig.savefig(f"{OUT}/fig2_tau.png")
    plt.close(fig)

    # fig3 streak prediction
    series = [("obs", "observed", "k", "-"), ("pred_fir", "free shape, summed", None, "-"),
              ("pred_exp2", "2 exponentials, summed", None, "--"), ("pred_last_only", "last outcome only", None, ":")]
    fig, ax = plt.subplots(2, len(regs), figsize=(4.6 * len(regs), 6.5), sharex=True)
    for j, reg in enumerate(regs):
        a = ax[0, j]
        for m, lab, c, ls in series:
            s = S[(S.region == reg) & (S.series == m)].groupby("streak")["mean"].agg(["mean", "sem"])
            a.errorbar(s.index, s["mean"], s["sem"], color=c or COL[reg], ls=ls, marker="o" if m == "obs" else None,
                       capsize=2, label=lab, lw=1.5 if m == "obs" else 1.2)
        a.axvline(0, color="k", lw=0.4)
        a.set_title(f"{REGIONS[reg]}: streak curve, held-out prediction", fontsize=8)
        a.set_ylabel("pre-cue level, within site-session (z)")
        a = ax[1, j]
        r = res[res.region == reg]
        for m, lab, c, ls in series[1:]:
            a.plot(r.streak, r[f"resid_{m}"], color=COL[reg], ls=ls, marker="o", ms=3, label=lab)
            for _, rr in r.iterrows():
                if m == "pred_fir" and rr[f"p_{m}"] < 0.05:
                    a.text(rr.streak, rr[f"resid_{m}"], "*", ha="center", va="bottom", color=COL[reg])
        a.axhline(0, color="k", lw=0.5)
        a.axvline(0, color="k", lw=0.4)
        a.set_title(f"{REGIONS[reg]}: observed − predicted (* p<0.05, free shape)", fontsize=8)
        a.set_xlabel("streak before the trial (− unrewarded, + rewarded)")
        a.set_xticks(range(-MAXK, MAXK + 1))
    ax[0, 0].legend(fontsize=7)
    ax[1, 0].legend(fontsize=7)
    fig.suptitle("3. Linearity test: does the summed impulse response, fitted on other sessions, predict Rachel's "
                 "streak curve? (mean ± SEM over mice)", fontsize=9)
    fig.tight_layout()
    fig.savefig(f"{OUT}/fig3_streak_prediction.png")
    plt.close(fig)

    # fig4 history split
    names = [("R after R", TCOL["R"], "-"), ("R after not-R", TCOL["R"], "--"),
             ("U after R", TCOL["U"], "-"), ("U after not-R", TCOL["U"], "--")]
    fig, ax = plt.subplots(1, len(regs), figsize=(4.6 * len(regs), 3.6))
    for a, reg in zip(np.atleast_1d(ax), regs):
        for ty, c, ls in names:
            s = K[(K.region == reg) & (K.model == "fir_hist") & (K.type == ty)].groupby("lag").h.agg(["mean", "sem"])
            a.errorbar(s.index, s["mean"], s["sem"], color=c, ls=ls, capsize=2, label=ty)
        a.axhline(0, color="k", lw=0.5)
        a.set_xscale("log")
        a.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
        a.set_xticks([5, 10, 20, 50, 100, 300])
        a.set_xticklabels([5, 10, 20, 50, 100, 300])
        a.set_xlabel("time from the outcome (s)")
        a.set_title(f"{REGIONS[reg]}: impulse response by the outcome before it", fontsize=8)
    np.atleast_1d(ax)[0].legend(fontsize=7)
    fig.suptitle("4. Linearity: an outcome's response should not depend on the outcome before it", fontsize=9)
    fig.tight_layout()
    fig.savefig(f"{OUT}/fig4_history_split.png")
    plt.close(fig)

    # fig5 cv
    ms = ["trend only", "last_only", "exp1", "exp2", "fir", "fir_hist"]
    labels = ["trend\nonly", "last\noutcome", "1 exp\nsummed", "2 exp\nsummed", "free shape\nsummed",
              "free shape\nby history"]
    fig, ax = plt.subplots(1, len(regs), figsize=(4.6 * len(regs), 3.4))
    for a, reg in zip(np.atleast_1d(ax), regs):
        cw = CV[CV.region == reg].pivot(index="subject", columns="model", values="cv_r2")[ms]
        for _, r in cw.iterrows():
            a.plot(range(len(ms)), r, color="0.8", lw=0.6)
        a.plot(range(len(ms)), cw.median(), color=COL[reg], marker="o", lw=2)
        a.set_xticks(range(len(ms)))
        a.set_xticklabels(labels, fontsize=7)
        a.set_title(f"{REGIONS[reg]}: held-out R² (5-fold by session)", fontsize=8)
        lo = np.nanmin(cw.median()) - 0.02
        a.set_ylim(min(lo, -0.01), np.nanmax(cw.to_numpy()) + 0.01)
    fig.tight_layout()
    fig.savefig(f"{OUT}/fig5_cv.png")
    plt.close(fig)


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 8)
