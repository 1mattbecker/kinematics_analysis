"""M-12 leftover 1: is the reward kernel set in seconds or in trials?

Two targets: pre-cue DA in lateral NAc (one row per site-trial with a pre-cue level, as ``m12_impulse``) and log
lick RT (one row per trial of M-12's included set). Both are fitted, per mouse, within site-session (DA) or session
(RT) with a linear trial trend, against the summed past outcomes R / U / N with the kernel in

- seconds: lag = (go cue - 0.5 s) - outcome time, horizon 300 s; free shape (``KNOTS_S``) or one exponential;
- trials:  lag = trials back (1 = the previous trial), horizon 40 trials; free shape (``KNOTS_N``) or one
  exponential ``exp(-(n - 1) / tau_n)``;
- both: the two blocks together (free shapes; and exponentials with a 2-D tau grid).

Held-out R2 (5 folds by session, the impulse model's folds), Wilcoxon over mice. Raw first: the target by the
seconds and the trials since the most recent reward, each at fixed values of the other.

Outputs ``scratch/dane/m12/leftovers/seconds_vs_trials/``. Run: python docs/dane_ports/m12_seconds_vs_trials.py [N_JOBS]
"""
from __future__ import annotations

import os
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import m12_leftovers_common as cm  # noqa: E402

OUT = f"{cm.OUT}/seconds_vs_trials"
TAU_S = np.geomspace(1, 300, 24)
TAU_N = np.geomspace(0.3, 40, 24)
S_BINS = [4.5, 7, 9, 12, 16, 22, 30, 45, 70]
N_MAX_RAW = 6
MIN_CELL = 10
MODELS = ["trend only", "sec_exp", "trial_exp", "both_exp", "sec_fir", "trial_fir", "both_fir"]
LABEL = {"trend only": "trend\nonly", "sec_exp": "1 exp\nseconds", "trial_exp": "1 exp\ntrials",
         "both_exp": "1 exp\nboth", "sec_fir": "free\nseconds", "trial_fir": "free\ntrials", "both_fir": "free\nboth"}
plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False, "savefig.dpi": 150})


def load(n_jobs):
    counts = []
    s = pd.read_parquet(cm.SITE_TRIALS, columns=["subject", "session", "trial", "region", "site", "pre"])
    counts.append(("DA", "site-trials in site_trials.parquet (all regions)", len(s), s.session.nunique(),
                   s.subject.nunique(), np.nan))
    s = s[(s.region == "latNAcc") & np.isfinite(s.pre)].copy()
    s["group"] = s.site + "|" + s.session
    counts.append(("DA", "lateral NAc, with a pre-cue level", len(s), s.session.nunique(), s.subject.nunique(),
                   s.group.nunique()))
    t = pd.read_parquet(cm.M12_TRIALS, columns=["subject", "session", "trial", "include", "log_rt"])
    counts.append(("RT", "trials (M-12 trials.parquet)", len(t), t.session.nunique(), t.subject.nunique(), np.nan))
    t = t[t.include.astype(bool) & np.isfinite(t.log_rt)].copy()
    t["group"] = t.session
    counts.append(("RT", "M-12 included, with a lick RT", len(t), t.session.nunique(), t.subject.nunique(),
                   np.nan))
    sessions = sorted(set(s.session) | set(t.session))
    mats = cm.session_events_all(sessions, n_jobs=n_jobs)
    return s, t, mats, pd.DataFrame(counts, columns=["target", "step", "rows", "sessions", "mice", "site_sessions"])


def last_reward(M):
    """Seconds and trials since the most recent reward among the past events (NaN if none)."""
    isr = M["C"] == 0
    has = isr.any(1)
    k = np.argmax(isr, 1)
    r = np.arange(len(k))
    return np.where(has, M["Ls"][r, k], np.nan), np.where(has, M["Ln"][r, k], np.nan)


def fit_mouse(args):
    target, subj, d, M = args
    codes, uniq = pd.factorize(d.group)
    ng = len(uniq)
    y = cm.demean(d.y.to_numpy(float), codes, ng)[:, 0]
    trend = cm.demean(d.trial.to_numpy(float), codes, ng)[:, 0]
    fold = cm.folds(d.session.to_numpy())
    Xs = cm.demean(cm.fir_block(M["Ls"], M["C"], cm.KNOTS_S, cm.LMAX_S), codes, ng)
    Xn = cm.demean(cm.fir_block(M["Ln"], M["C"], cm.KNOTS_N, cm.NMAX), codes, ng)
    Es = {tau: cm.demean(cm.exp_block(M["Ls"], M["C"], tau, cm.LMAX_S), codes, ng) for tau in TAU_S}
    En = {tau: cm.demean(cm.exp_block(M["Ln"] - 1, M["C"], tau, cm.NMAX - 1), codes, ng) for tau in TAU_N}
    pred, cv = {}, {}
    cv["trend only"], pred["trend only"] = cm.cv_r2(np.zeros((len(y), 0)), y, fold, trend)
    cv["sec_fir"], pred["sec_fir"] = cm.cv_r2(Xs, y, fold, trend)
    cv["trial_fir"], pred["trial_fir"] = cm.cv_r2(Xn, y, fold, trend)
    cv["both_fir"], pred["both_fir"] = cm.cv_r2(np.column_stack([Xs, Xn]), y, fold, trend)

    def grid_fit(tr, kind):
        best = None
        pairs = ([(a, None) for a in TAU_S] if kind == "sec" else [(None, b) for b in TAU_N] if kind == "trial"
                 else [(a, b) for a in TAU_S for b in TAU_N])
        for a, b in pairs:
            blocks = ([Es[a]] if a is not None else []) + ([En[b]] if b is not None else [])
            A = np.column_stack(blocks + [trend])
            G = A[tr].T @ A[tr]
            rhs = A[tr].T @ y[tr]
            dg = np.diag(G).copy()
            dg[dg <= 0] = 1e-12
            coef = np.linalg.solve(G + 1e-4 * np.diag(dg) + 1e-12 * np.eye(len(dg)), rhs)
            sse = y[tr] @ y[tr] - 2 * coef @ rhs + coef @ G @ coef
            if best is None or sse < best[0]:
                best = (sse, a, b, coef, A)
        return best

    params = []
    for kind in ("sec", "trial", "both"):
        p = np.full(len(y), np.nan)
        for f in range(cm.NFOLD):
            tr, te = fold != f, fold == f
            if te.sum() == 0:
                continue
            _, a, b, coef, A = grid_fit(tr, kind)
            p[te] = A[te] @ coef
        cv[f"{kind}_exp"], pred[f"{kind}_exp"] = 1 - ((y - p) ** 2).sum() / (y ** 2).sum(), p
        _, a, b, coef, A = grid_fit(np.ones(len(y), bool), kind)
        row = dict(target=target, subject=subj, kind=kind, tau_s=a, tau_n=b)
        k = 0
        if a is not None:
            row.update({f"a_s_{ty}": coef[k + c] for c, ty in enumerate(cm.TYPES)})
            k += 3
        if b is not None:
            row.update({f"a_n_{ty}": coef[k + c] for c, ty in enumerate(cm.TYPES)})
        # variance of the predicted outcome part carried by each block (full fit)
        if a is not None and b is not None:
            ps, pn = Es[a] @ coef[:3], En[b] @ coef[3:6]
            row.update(var_sec=ps.var(), var_trial=pn.var(), cov=np.cov(ps, pn)[0, 1])
        params.append(row)

    kern = []
    nks, nkn = len(cm.KNOTS_S), len(cm.KNOTS_N)
    for name, X, knots, nk in (("sec_fir", Xs, cm.KNOTS_S, nks), ("trial_fir", Xn, cm.KNOTS_N, nkn)):
        b = cm.lsq(np.column_stack([X, trend]), y)
        kern += [dict(target=target, subject=subj, model=name, type=cm.TYPES[c], lag=knots[k], h=b[c * nk + k])
                 for c in range(3) for k in range(nk)]
    b = cm.lsq(np.column_stack([Xs, Xn, trend]), y)
    kern += [dict(target=target, subject=subj, model="both_fir:sec", type=cm.TYPES[c], lag=cm.KNOTS_S[k],
                  h=b[c * nks + k]) for c in range(3) for k in range(nks)]
    kern += [dict(target=target, subject=subj, model="both_fir:trial", type=cm.TYPES[c], lag=cm.KNOTS_N[k],
                  h=b[3 * nks + c * nkn + k]) for c in range(3) for k in range(nkn)]
    cvr = [dict(target=target, subject=subj, model=m, cv_r2=v, n=len(y)) for m, v in cv.items()]
    pr = d[["subject", "session", "trial", "s_lastR", "n_lastR"]].copy()
    pr["target"], pr["obs"] = target, y
    for m, p in pred.items():
        pr[f"pred_{m}"] = p
    return cvr, kern, params, pr


def raw_cells(P, cols):
    """Mouse means per (seconds bin, trials back) cell of the most recent reward."""
    x = P[np.isfinite(P.s_lastR) & (P.n_lastR >= 1)].copy()
    x["s_bin"] = pd.cut(x.s_lastR, S_BINS, right=False)
    x["n_bin"] = np.minimum(x.n_lastR, N_MAX_RAW).astype(int)
    x = x[x.s_bin.notna()]
    g = x.groupby(["target", "subject", "s_bin", "n_bin"], observed=True)
    m = g[cols].mean()
    m["size"] = g.size()
    return m[m["size"] >= MIN_CELL].reset_index()


def raw_slopes(P):
    """Per mouse: slope of the target on trials back with seconds-bin dummies (fixed time), and on log seconds with
    trials-back dummies (fixed trials). Rows with the last reward 1..6 trials and 4.5-70 s back."""
    x = P[np.isfinite(P.s_lastR) & P.n_lastR.between(1, N_MAX_RAW) & (P.s_lastR < 70)].copy()
    x["s_bin"] = pd.cut(x.s_lastR, S_BINS, right=False).cat.codes
    rows = []
    for (tg, subj), g in x.groupby(["target", "subject"]):
        y = g.obs.to_numpy()
        D = pd.get_dummies(g.s_bin).to_numpy(float)
        b1 = np.linalg.lstsq(np.column_stack([D, g.n_lastR]), y, rcond=None)[0][-1]
        Dn = pd.get_dummies(g.n_lastR.astype(int)).to_numpy(float)
        b2 = np.linalg.lstsq(np.column_stack([Dn, np.log(g.s_lastR)]), y, rcond=None)[0][-1]
        rows.append(dict(target=tg, subject=subj, per_trial_back_at_fixed_s=b1, per_log_s_at_fixed_n=b2, n=len(g)))
    return pd.DataFrame(rows)


def main(n_jobs=8):
    os.makedirs(OUT, exist_ok=True)
    s, t, mats, counts = load(n_jobs)
    jobs = []
    for target, d in (("DA", s.rename(columns={"pre": "y"})), ("RT", t.rename(columns={"log_rt": "y"}))):
        d = d.sort_values(["session", "group", "trial"]).reset_index(drop=True)
        M = cm.stack_rows(d, mats)
        d["s_lastR"], d["n_lastR"] = last_reward(M)
        for subj, g in d.groupby("subject"):
            ix = g.index.to_numpy()
            jobs.append((target, subj, g.reset_index(drop=True), {k: v[ix] for k, v in M.items()}))
    with ProcessPoolExecutor(n_jobs) as ex:
        out = list(ex.map(fit_mouse, jobs))
    CV = pd.DataFrame([r for o in out for r in o[0]])
    K = pd.DataFrame([r for o in out for r in o[1]])
    PAR = pd.DataFrame([r for o in out for r in o[2]])
    P = pd.concat([o[3] for o in out], ignore_index=True)
    no_r = P.groupby("target").s_lastR.apply(lambda v: int(v.isna().sum()))
    for tg, nn in no_r.items():
        counts.loc[len(counts)] = (tg, "of these, no reward in the last 600 s / 80 events (raw only)", nn,
                                   np.nan, np.nan, np.nan)
    counts.to_csv(f"{OUT}/counts.csv", index=False)
    CV.to_csv(f"{OUT}/cv_r2_per_mouse.csv", index=False)
    K.to_csv(f"{OUT}/kernels_per_mouse.csv", index=False)
    PAR.to_csv(f"{OUT}/exp_params_per_mouse.csv", index=False)
    P.to_parquet(f"{OUT}/heldout_predictions.parquet")
    summarize(counts, CV, K, PAR, P)


def summarize(counts, CV, K, PAR, P):
    pd.set_option("display.width", 250)
    print(counts.to_string(index=False))
    w = CV.pivot_table(index=["target", "subject"], columns="model", values="cv_r2").reset_index()
    rows = []
    for tg, g in w.groupby("target"):
        for m in MODELS:
            rows.append(dict(target=tg, model=m, mean=g[m].mean(), median=g[m].median(), mice=len(g)))
    cvs = pd.DataFrame(rows)
    cvs.to_csv(f"{OUT}/cv_r2_summary.csv", index=False)
    print("\n== held-out R2 ==")
    print(cvs.round(4).to_string(index=False))
    comps = [("sec_fir", "trial_fir"), ("sec_exp", "trial_exp"), ("both_fir", "sec_fir"), ("both_fir", "trial_fir"),
             ("both_exp", "sec_exp"), ("both_exp", "trial_exp")]
    inc = []
    for tg, g in w.groupby("target"):
        for a, b in comps:
            v = g[a] - g[b]
            inc.append(dict(target=tg, comparison=f"{a} - {b}", mean=v.mean(), median=v.median(),
                            mice_pos=f"{(v > 0).sum()}/{len(v)}", p=wilcoxon(v).pvalue))
    inc = pd.DataFrame(inc)
    inc.to_csv(f"{OUT}/cv_comparisons.csv", index=False)
    print("\n== held-out R2 differences (Wilcoxon over mice) ==")
    print(inc.round(5).to_string(index=False))
    ps = PAR.groupby(["target", "kind"]).median(numeric_only=True)
    ps.to_csv(f"{OUT}/exp_params_summary.csv")
    print("\n== exponential fits, median over mice ==")
    print(ps.round(3).to_string())
    pcols = ["obs"] + [f"pred_{m}" for m in ("sec_fir", "trial_fir", "both_fir")]
    cells = raw_cells(P, pcols)
    cells.to_csv(f"{OUT}/raw_cells_per_mouse.csv", index=False)
    cs = cells.groupby(["target", "s_bin", "n_bin"], observed=True).agg(
        obs=("obs", "mean"), sec=("pred_sec_fir", "mean"), trial=("pred_trial_fir", "mean"),
        mice=("subject", "nunique")).reset_index()
    cs.to_csv(f"{OUT}/raw_cells_summary.csv", index=False)
    print("\n== raw: target by seconds since the last reward (rows) and trials back (cols), mean over mice ==")
    for tg in ("DA", "RT"):
        x = cs[(cs.target == tg) & (cs.mice >= 8)]
        print(tg)
        print(x.pivot(index="s_bin", columns="n_bin", values="obs").round(3).to_string())
        print(x.pivot(index="s_bin", columns="n_bin", values="mice").to_string())
    sl = raw_slopes(P)
    sl.to_csv(f"{OUT}/raw_slopes_per_mouse.csv", index=False)
    # the same slopes on each model's held-out prediction
    slp = {}
    for m in ("sec_fir", "trial_fir"):
        Q = P.copy()
        Q["obs"] = Q[f"pred_{m}"]
        slp[m] = raw_slopes(Q)
    rows = []
    for tg, g in sl.groupby("target"):
        for c in ("per_trial_back_at_fixed_s", "per_log_s_at_fixed_n"):
            r = dict(target=tg, slope=c, obs=g[c].mean(), mice_neg=f"{(g[c] < 0).sum()}/{len(g)}",
                     p=wilcoxon(g[c]).pvalue)
            for m, q in slp.items():
                r[f"pred_{m}"] = q[q.target == tg][c].mean()
            rows.append(r)
    sls = pd.DataFrame(rows)
    sls.to_csv(f"{OUT}/raw_slopes_summary.csv", index=False)
    print("\n== raw slopes (mean over mice): observed and on each model's held-out prediction ==")
    print(sls.round(4).to_string(index=False))
    figures(CV, K, cells, sls)


def figures(CV, K, cells, sls):
    ylab = {"DA": "pre-cue DA, within site-session (z)", "RT": "log RT, within session"}
    # fig1 raw
    fig, ax = plt.subplots(2, 2, figsize=(10, 7))
    cmap = plt.get_cmap("viridis")
    for i, tg in enumerate(("DA", "RT")):
        c = cells[cells.target == tg].copy()
        c["s_mid"] = c.s_bin.apply(lambda iv: np.sqrt(iv.left * iv.right))
        for n in range(1, N_MAX_RAW + 1):
            s = c[c.n_bin == n].groupby("s_mid", observed=True).obs.agg(["mean", "sem", "count"])
            s = s[s["count"] >= 8]
            ax[i, 0].errorbar(s.index, s["mean"], s["sem"], color=cmap((n - 1) / (N_MAX_RAW - 1)), marker="o",
                              ms=3, capsize=2, label=f"{n}{'+' if n == N_MAX_RAW else ''} trials back")
        ax[i, 0].set_xscale("log")
        ax[i, 0].set_xticks([5, 7, 10, 15, 20, 30, 50])
        ax[i, 0].set_xticklabels([5, 7, 10, 15, 20, 30, 50])
        ax[i, 0].set_xlabel("seconds since the most recent reward")
        ax[i, 0].set_ylabel(ylab[tg])
        ax[i, 0].set_title(f"{tg}: by seconds, one line per trials back", fontsize=8)
        sb = sorted(c.s_mid.unique())
        for k, sm in enumerate(sb):
            s = c[c.s_mid == sm].groupby("n_bin").obs.agg(["mean", "sem", "count"])
            s = s[s["count"] >= 8]
            if len(s) < 2:
                continue
            ax[i, 1].errorbar(s.index + (k - len(sb) / 2) * 0.03, s["mean"], s["sem"],
                              color=plt.get_cmap("plasma")(k / max(len(sb) - 1, 1)), marker="o", ms=3, capsize=2,
                              label=f"{c[c.s_mid == sm].s_bin.iloc[0]} s")
        ax[i, 1].set_xlabel("trials since the most recent reward (6 = 6+)")
        ax[i, 1].set_title(f"{tg}: by trials back, one line per seconds bin", fontsize=8)
        ax[i, 0].legend(fontsize=6, frameon=False)
        ax[i, 1].legend(fontsize=6, frameon=False, ncol=2)
    fig.suptitle("1. Raw: target by time and by trials since the most recent reward (mean ± SEM over mice; "
                 "cells with ≥ 10 trials per mouse and ≥ 8 mice)", fontsize=9)
    fig.tight_layout()
    fig.savefig(f"{OUT}/fig1_raw.png")
    plt.close(fig)

    # fig2 cv
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.4))
    for a, tg in zip(ax, ("DA", "RT")):
        cw = CV[CV.target == tg].pivot(index="subject", columns="model", values="cv_r2")[MODELS]
        for _, r in cw.iterrows():
            a.plot(range(len(MODELS)), r, color="0.8", lw=0.6)
        a.plot(range(len(MODELS)), cw.mean(), color="#D55E00" if tg == "DA" else "k", marker="o", lw=2)
        a.set_xticks(range(len(MODELS)))
        a.set_xticklabels([LABEL[m] for m in MODELS], fontsize=7)
        a.set_ylabel("held-out R² (5-fold by session)")
        a.set_title(f"{tg}: mice grey, mean coloured", fontsize=8)
    fig.tight_layout()
    fig.savefig(f"{OUT}/fig2_cv.png")
    plt.close(fig)

    # fig3 kernels
    fig, ax = plt.subplots(2, 4, figsize=(15, 6.5))
    for i, tg in enumerate(("DA", "RT")):
        for j, m in enumerate(("sec_fir", "trial_fir", "both_fir:sec", "both_fir:trial")):
            a = ax[i, j]
            rel = "trial" in m      # per trials back, one event per trial: only differences between types are
            for ty in cm.TYPES:     # identified, so the trials kernels are drawn relative to unrewarded
                k = K[(K.target == tg) & (K.model == m) & (K.type == ty)]
                if rel:
                    u = K[(K.target == tg) & (K.model == m) & (K.type == "U")].set_index(["subject", "lag"]).h
                    k = k.assign(h=k.h.to_numpy() - u.reindex(pd.MultiIndex.from_frame(k[["subject", "lag"]])).to_numpy())
                s = k.groupby("lag").h.agg(["mean", "sem"])
                a.errorbar(s.index, s["mean"], s["sem"], color=cm.TCOL[ty], marker="o", ms=3, capsize=2,
                           label={"R": "rewarded", "U": "unrewarded", "N": "no response"}[ty])
            a.axhline(0, color="k", lw=0.5)
            a.set_xscale("log")
            a.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
            if "sec" in m:
                a.set_xticks([5, 10, 20, 50, 100, 300])
                a.set_xticklabels([5, 10, 20, 50, 100, 300])
                a.set_xlabel("seconds since the outcome")
            else:
                a.set_xticks([1, 2, 5, 10, 20, 40])
                a.set_xticklabels([1, 2, 5, 10, 20, 40])
                a.set_xlabel("trials back")
            a.set_title(f"{tg}: {m.replace('_fir', ' free shape').replace(':', ', part: ')}"
                        + (" (minus unrewarded)" if rel else ""), fontsize=8)
            if j == 0:
                a.set_ylabel(ylab[tg])
        ax[i, 0].legend(fontsize=6, frameon=False)
    fig.suptitle("3. Kernels (full fit, mean ± SEM over mice): seconds alone, trials alone, and each part of the "
                 "combined model", fontsize=9)
    fig.tight_layout()
    fig.savefig(f"{OUT}/fig3_kernels.png")
    plt.close(fig)

    # fig4 raw cells: observed vs each model's held-out prediction, vs trials back at fixed seconds
    fig, ax = plt.subplots(2, 3, figsize=(12, 6.5), sharey="row")
    for i, tg in enumerate(("DA", "RT")):
        c = cells[cells.target == tg]
        sb = list(c.s_bin.cat.categories) if hasattr(c.s_bin, "cat") else sorted(c.s_bin.unique())
        for j, (col, lab) in enumerate((("obs", "observed"), ("pred_sec_fir", "held-out: seconds kernel"),
                                        ("pred_trial_fir", "held-out: trials kernel"))):
            a = ax[i, j]
            for k, b in enumerate(sb):
                s = c[c.s_bin == b].groupby("n_bin")[col].agg(["mean", "count"])
                s = s[s["count"] >= 8]
                if len(s) < 2:
                    continue
                a.plot(s.index, s["mean"], color=plt.get_cmap("plasma")(k / max(len(sb) - 1, 1)), marker="o",
                       ms=3, label=f"{b} s")
            a.set_title(f"{tg}: {lab}", fontsize=8)
            a.set_xlabel("trials since the most recent reward (6 = 6+)")
        ax[i, 0].set_ylabel(ylab[tg])
        ax[i, 0].legend(fontsize=6, frameon=False, ncol=2)
    fig.suptitle("4. Does each model reproduce the raw pattern at fixed seconds? (mouse means)", fontsize=9)
    fig.tight_layout()
    fig.savefig(f"{OUT}/fig4_raw_vs_models.png")
    plt.close(fig)


def resummarize():
    """Tables and figures again from the saved CSVs (no refit)."""
    r = lambda f: pd.read_csv(f"{OUT}/{f}")  # noqa: E731
    summarize(r("counts.csv"), r("cv_r2_per_mouse.csv"), r("kernels_per_mouse.csv"), r("exp_params_per_mouse.csv"),
              pd.read_parquet(f"{OUT}/heldout_predictions.parquet"))


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--summarize":
        resummarize()
    else:
        main(int(sys.argv[1]) if len(sys.argv) > 1 else 8)
