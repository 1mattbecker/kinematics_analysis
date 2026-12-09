"""M-12 leftover 3: licks and movement (ME) as extra events in the impulse model.

Is the reward kernel's slow tail consumption movement? Rows: the impulse model's DA lateral NAc site-trials (pre-cue
level, mean z over -1..0 s before the go cue). Per mouse, within site-session with a linear trial trend, 5 folds by
session (the impulse model's rule), the outcome kernels R / U / N (free shape, ``KNOTS_S``) plus

- ``lick``: a lick kernel, tent basis on the lag from each lick to T_i = go cue - 0.5 s (licks before go cue - 1 s,
  lag <= 60 s, ``KNOTS_L``), plus the number of licks inside the pre-cue window (-1..0 s). Licks: S-4 version 2
  (40 ms refractory, choice licks kept; ``m12_leftovers_cache.py``).
- ``lick split``: the lick kernel split into licks after a rewarded outcome up to the next go cue (consumption) and
  every other lick (all sessions only).
- ``me``: bottom-camera ME (``floor_sd``, S-4's grid) as a distributed lag: its mean in lag bins (edges
  ``KNOTS_L``) before T_i, plus its mean inside the pre-cue window.

Models: ``base`` (outcomes only), ``+lick``, ``+me``, ``+lick+me``. All sessions for base / +lick; sessions with
usable bottom-camera ME for all four. Held-out R2; the reward kernel under each model (5-10 s and 15-50 s means, a
one-exponential tau fitted to it).

Outputs ``scratch/dane/m12/leftovers/impulse_events/``. Run: python docs/dane_ports/m12_impulse_events.py [N_JOBS]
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
import m12_leftovers_common as cm  # noqa: E402

OUT = f"{cm.OUT}/impulse_events"
KNOTS_L = np.array([0.5, 1, 1.5, 2, 3, 4, 5, 6, 7, 8.5, 10, 12.5, 15, 20, 27, 36, 50], float)
LMAX_L = 60.0
MODELS = ["base", "+lick", "+lick split", "+me", "+lick+me"]
MCOL = {"base": "k", "+lick": "#009E73", "+lick split": "#E69F00", "+me": "#CC79A7", "+lick+me": "#0072B2"}
plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False, "savefig.dpi": 150})


def session_extra(ses):
    """Per trial: lick tent sums, licks in the pre-cue window, ME lag-bin means, ME in the pre-cue window."""
    z = cm.load_cache(ses)
    cue, licks = z["go_cue"], np.sort(z["licks"])
    n = len(cue)
    T = cue - 0.5
    # licks after a rewarded outcome, up to the next go cue ("reward licks"); every other lick ("other licks")
    ev_t, ev_c = z["ev_t"], z["ev_c"]
    nxt = np.r_[cue[1:], np.inf]
    k = np.searchsorted(cue, licks, "right") - 1          # trial whose go cue precedes the lick
    kk = np.clip(k, 0, n - 1)
    rew_lick = (k >= 0) & (ev_c[kk] == 0) & (licks >= ev_t[kk]) & (licks < nxt[kk])
    Lk = np.zeros((n, len(KNOTS_L)))
    Lr = np.zeros((n, len(KNOTS_L)))
    lw = np.zeros(n)
    for i in range(n):
        a, b = np.searchsorted(licks, [T[i] - LMAX_L, cue[i] - 1.0])
        if b > a:
            W = cm.tent(T[i] - licks[a:b], KNOTS_L)
            Lk[i] = W.sum(0)
            Lr[i] = W[rew_lick[a:b]].sum(0)
        lw[i] = np.searchsorted(licks, cue[i]) - b
    out = dict(trial=z["trial"], lick=np.column_stack([Lk, lw]),
               lick_split=np.column_stack([Lr, Lk - Lr, lw]), n_rew_licks=int(rew_lick.sum()), n_licks=len(licks))
    if "me" in z:
        me, t0, fs = z["me"].astype(float), float(z["t0"]), float(z["fs"])
        cs = np.r_[0, np.cumsum(me)]

        def mean_between(t_lo, t_hi):
            i0 = np.clip(np.ceil((t_lo - t0) * fs - 1e-9).astype(int), 0, len(me))
            i1 = np.clip(np.ceil((t_hi - t0) * fs - 1e-9).astype(int), 0, len(me))
            with np.errstate(invalid="ignore", divide="ignore"):
                return np.where(i1 > i0, (cs[i1] - cs[i0]) / np.maximum(i1 - i0, 1), np.nan)
        cols = [mean_between(T - KNOTS_L[k + 1], T - KNOTS_L[k]) for k in range(len(KNOTS_L) - 1)]
        cols.append(mean_between(cue - 1.0, cue))
        out["me"] = np.column_stack(cols)
    return ses, out


def fit_mouse(args):
    subset, subj, d, M, E = args
    codes, uniq = pd.factorize(d.group)
    ng = len(uniq)
    y = cm.demean(d.pre.to_numpy(float), codes, ng)[:, 0]
    trend = cm.demean(d.trial.to_numpy(float), codes, ng)[:, 0]
    fold = cm.folds(d.session.to_numpy())
    Xo = cm.demean(cm.fir_block(M["Ls"], M["C"], cm.KNOTS_S, cm.LMAX_S), codes, ng)
    blocks = {"base": [Xo], "+lick": [Xo, cm.demean(E["lick"], codes, ng)]}
    if "lick_split" in E:
        blocks["+lick split"] = [Xo, cm.demean(E["lick_split"], codes, ng)]
    if "me" in E:
        Xm = cm.demean(np.nan_to_num(E["me"], nan=0.0), codes, ng)
        blocks["+me"] = [Xo, Xm]
        blocks["+lick+me"] = [Xo, cm.demean(E["lick"], codes, ng), Xm]
    cv, kern, other = [], [], []
    nk = len(cm.KNOTS_S)
    for m, bl in blocks.items():
        X = np.column_stack(bl)
        r2, _ = cm.cv_r2(X, y, fold, trend)
        cv.append(dict(subset=subset, subject=subj, model=m, cv_r2=r2, n=len(y)))
        b = cm.lsq(np.column_stack([X, trend]), y)
        kern += [dict(subset=subset, subject=subj, model=m, type=cm.TYPES[c], lag=cm.KNOTS_S[k], h=b[c * nk + k])
                 for c in range(3) for k in range(nk)]
        off = 3 * nk
        if m == "+lick split":
            nl = len(KNOTS_L)
            for j, name in enumerate(("reward licks", "other licks")):
                other += [dict(subset=subset, subject=subj, model=m, block=name, lag=KNOTS_L[k], h=b[off + j * nl + k])
                          for k in range(nl)]
            other.append(dict(subset=subset, subject=subj, model=m, block="lick", lag=0.0, h=b[off + 2 * nl]))
            off += 2 * nl + 1
        elif "+lick" in m:
            other += [dict(subset=subset, subject=subj, model=m, block="lick", lag=KNOTS_L[k], h=b[off + k])
                      for k in range(len(KNOTS_L))]
            other.append(dict(subset=subset, subject=subj, model=m, block="lick", lag=0.0, h=b[off + len(KNOTS_L)]))
            off += len(KNOTS_L) + 1
        if "me" in m:
            mids = np.sqrt(KNOTS_L[:-1] * KNOTS_L[1:])
            other += [dict(subset=subset, subject=subj, model=m, block="me", lag=mids[k], h=b[off + k])
                      for k in range(len(mids))]
            other.append(dict(subset=subset, subject=subj, model=m, block="me", lag=0.0, h=b[off + len(mids)]))
    return cv, kern, other


def kernel_stats(K):
    rows = []
    for (subset, subj, m), g in K[K.type == "R"].groupby(["subset", "subject", "model"]):
        g = g.sort_values("lag")
        h, lag = g.h.to_numpy(), g.lag.to_numpy()
        r = dict(subset=subset, subject=subj, model=m, h5=h[lag == 5][0],
                 early_5_10=h[(lag >= 5) & (lag <= 10)].mean(), slow_15_50=h[(lag >= 15) & (lag <= 50)].mean())
        try:
            p, _ = curve_fit(lambda t, a, ta: a * np.exp(-t / ta), lag, h, p0=[h[0] * 2, 8],
                             bounds=([-20, 0.5], [20, 1000]))
            r["tau_exp1"] = p[1]
        except Exception:
            r["tau_exp1"] = np.nan
        rows.append(r)
    return pd.DataFrame(rows)


def main(n_jobs=8):
    os.makedirs(OUT, exist_ok=True)
    s = pd.read_parquet(cm.SITE_TRIALS, columns=["subject", "session", "trial", "region", "site", "pre"])
    s = s[(s.region == "latNAcc") & np.isfinite(s.pre)].copy()
    s["group"] = s.site + "|" + s.session
    sessions = sorted(s.session.unique())
    mats = cm.session_events_all(sessions, n_jobs=n_jobs)
    with ProcessPoolExecutor(n_jobs) as ex:
        extra = dict(ex.map(session_extra, sessions, chunksize=4))
    me_ses = {k for k, v in extra.items() if "me" in v}
    counts = [("DA lateral NAc site-trials with a pre-cue level", len(s), s.session.nunique(), s.subject.nunique(),
               s.group.nunique())]
    sm = s[s.session.isin(me_ses)]
    counts.append(("  in sessions with usable bottom-camera ME", len(sm), sm.session.nunique(), sm.subject.nunique(),
                   sm.group.nunique()))
    lk = pd.concat([pd.DataFrame(dict(session=k, trial=v["trial"], lw=v["lick"][:, -1])) for k, v in extra.items()])
    x = s.merge(lk, on=["session", "trial"])
    counts.append(("  site-trials with >= 1 lick inside the pre-cue window", int((x.lw > 0).sum()), np.nan, np.nan,
                   np.nan))
    nr = sum(extra[k]["n_rew_licks"] for k in sessions)
    nl = sum(extra[k]["n_licks"] for k in sessions)
    counts.append(("licks (S-4 v2, 40 ms refractory) in these sessions / of them after a reward, before the next cue",
                   nl, nr, np.nan, np.nan))
    counts = pd.DataFrame(counts, columns=["step", "rows", "sessions", "mice", "site_sessions"])
    counts.to_csv(f"{OUT}/counts.csv", index=False)
    print(counts.to_string(index=False))

    jobs = []
    for subset, d0 in (("all sessions", s), ("ME sessions", sm)):
        for subj, g in d0.groupby("subject"):
            g = g.sort_values(["session", "site", "trial"]).reset_index(drop=True)
            M = cm.stack_rows(g, mats)
            E = {}
            for key in ("lick", "lick_split", "me"):
                if (key == "me" and subset == "all sessions") or (key == "lick_split" and subset != "all sessions"):
                    continue
                parts = []
                for ses, ix in g.groupby("session", sort=False).indices.items():
                    v = extra[ses]
                    pos = pd.Series(np.arange(len(v["trial"])), index=v["trial"]).reindex(g.trial.to_numpy()[ix])
                    parts.append(v[key][pos.to_numpy()])
                E[key] = np.concatenate(parts)
            jobs.append((subset, subj, g, M, E))
    with ProcessPoolExecutor(n_jobs) as ex:
        out = list(ex.map(fit_mouse, jobs))
    CV = pd.DataFrame([r for o in out for r in o[0]])
    K = pd.DataFrame([r for o in out for r in o[1]])
    O = pd.DataFrame([r for o in out for r in o[2]])
    CV.to_csv(f"{OUT}/cv_r2_per_mouse.csv", index=False)
    K.to_csv(f"{OUT}/kernels_per_mouse.csv", index=False)
    O.to_csv(f"{OUT}/lick_me_kernels_per_mouse.csv", index=False)
    summarize(CV, K, O)


def summarize(CV, K, O):
    pd.set_option("display.width", 250)
    rows = []
    for subset, g in CV.groupby("subset"):
        w = g.pivot(index="subject", columns="model", values="cv_r2")
        for m in [m for m in MODELS if m in w]:
            r = dict(subset=subset, model=m, cv_r2_mean=w[m].mean(), cv_r2_median=w[m].median(), mice=len(w))
            if m != "base":
                v = w[m] - w["base"]
                r.update(gain_vs_base=v.mean(), mice_pos=f"{(v > 0).sum()}/{len(v)}", p=wilcoxon(v).pvalue)
            rows.append(r)
    cvs = pd.DataFrame(rows)
    cvs.to_csv(f"{OUT}/cv_r2_summary.csv", index=False)
    print("\n== held-out R2 ==")
    print(cvs.round(5).to_string(index=False))
    ks = kernel_stats(K)
    ks.to_csv(f"{OUT}/reward_kernel_stats_per_mouse.csv", index=False)
    rows = []
    for subset, g in ks.groupby("subset"):
        for stat in ("h5", "early_5_10", "slow_15_50", "tau_exp1"):
            w = g.pivot(index="subject", columns="model", values=stat)
            for m in [m for m in MODELS if m in w]:
                r = dict(subset=subset, stat=stat, model=m, mean=w[m].mean(), median=w[m].median())
                if m != "base":
                    v = (w[m] - w["base"]).dropna()
                    r.update(change=v.mean(), change_median=v.median(), mice_lower=f"{(v < 0).sum()}/{len(v)}",
                             p=wilcoxon(v).pvalue)
                rows.append(r)
    kss = pd.DataFrame(rows)
    kss.to_csv(f"{OUT}/reward_kernel_stats_summary.csv", index=False)
    print("\n== reward kernel under each model ==")
    print(kss.round(4).to_string(index=False))
    km = K.groupby(["subset", "model", "type", "lag"]).h.mean().unstack("lag")
    km.to_csv(f"{OUT}/kernels_mean.csv")
    print("\n== mean kernels (R, U) ==")
    print(km.loc[(slice(None), slice(None), ["R", "U"]), :].round(3).to_string())
    om = O.groupby(["subset", "model", "block", "lag"]).h.agg(["mean", "sem"]).reset_index()
    om.to_csv(f"{OUT}/lick_me_kernels_mean.csv", index=False)
    print("\n== lick / ME kernels (mean over mice; lag 0 = inside the pre-cue window) ==")
    print(om.round(4).to_string(index=False))
    figures(CV, K, O)


def figures(CV, K, O):
    fig, ax = plt.subplots(1, 4, figsize=(16, 3.8))
    for j, (subset, models) in enumerate((("all sessions", ["base", "+lick", "+lick split"]),
                                                  ("ME sessions", ["base", "+lick", "+me", "+lick+me"]))):
        a = ax[j]
        for m in models:
            k = K[(K.subset == subset) & (K.model == m) & (K.type == "R")]
            s = k.groupby("lag").h.agg(["mean", "sem"])
            a.errorbar(s.index, s["mean"], s["sem"], color=MCOL[m], marker="o", ms=3, capsize=2, label=m)
        a.axhline(0, color="k", lw=0.5)
        a.set_xscale("log")
        a.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
        a.set_xticks([5, 10, 20, 50, 100, 300])
        a.set_xticklabels([5, 10, 20, 50, 100, 300])
        a.set_xlabel("time from the reward (s)")
        a.set_ylabel("reward kernel (z)")
        a.set_title(f"reward kernel, {subset}", fontsize=8)
        a.legend(fontsize=6, frameon=False)
    for j, (block, lab) in enumerate((("lick", "lick kernel (z per lick)"), ("me", "ME kernel (z per ME unit)"))):
        a = ax[2 + j]
        series = ([("all sessions", "+lick", "lick", MCOL["+lick"], "-"),
                   ("all sessions", "+lick split", "reward licks", MCOL["+lick split"], "-"),
                   ("all sessions", "+lick split", "other licks", MCOL["+lick split"], "--")] if block == "lick"
                  else [("ME sessions", "+me", "me", MCOL["+me"], "-"), ("ME sessions", "+lick+me", "me",
                                                                            MCOL["+lick+me"], "-")])
        for sub, m, blk, colr, ls in series:
            o = O[(O.subset == sub) & (O.model == m) & (O.block == blk) & (O.lag > 0)]
            s = o.groupby("lag").h.agg(["mean", "sem"])
            a.errorbar(s.index, s["mean"], s["sem"], color=colr, ls=ls, marker="o", ms=3, capsize=2,
                       label=f"{m}: {blk}")
        for sub, m, blk, colr, ls in series[:0]:
            o = O[(O.subset == sub) & (O.model == m) & (O.block == block) & (O.lag > 0)]
            s = o.groupby("lag").h.agg(["mean", "sem"])
            pass
        for sub, m, blk, colr, ls in series:
            o0 = O[(O.subset == sub) & (O.model == m) & (O.block == block) & (O.lag == 0)].h
            if len(o0):
                a.errorbar(0.3, o0.mean(), o0.sem(), color=colr, marker="s", ms=4, capsize=2)
        a.axhline(0, color="k", lw=0.5)
        a.set_xscale("log")
        a.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
        a.set_xticks([0.3, 1, 2, 5, 10, 20, 50])
        a.set_xticklabels(["in\nwindow", 1, 2, 5, 10, 20, 50])
        a.set_xlabel("time from the lick / ME to the window centre (s)")
        a.set_title(lab, fontsize=8)
        a.legend(fontsize=6, frameon=False)
    fig.suptitle("1. Impulse model with licks and ME as extra events (DA lateral NAc; mean ± SEM over mice)", fontsize=9)
    fig.tight_layout()
    fig.savefig(f"{OUT}/fig1_kernels.png")
    plt.close(fig)

    fig, ax = plt.subplots(1, 2, figsize=(8, 3.3))
    for a, (subset, models) in zip(ax, (("all sessions", ["base", "+lick", "+lick split"]),
                                    ("ME sessions", ["base", "+lick", "+me", "+lick+me"]))):
        w = CV[CV.subset == subset].pivot(index="subject", columns="model", values="cv_r2")[models]
        for _, r in w.iterrows():
            a.plot(range(len(models)), r, color="0.8", lw=0.6)
        a.plot(range(len(models)), w.mean(), color="#D55E00", marker="o", lw=2)
        a.set_xticks(range(len(models)))
        a.set_xticklabels(models)
        a.set_ylabel("held-out R² (5-fold by session)")
        a.set_title(f"{subset} (mice grey, mean)", fontsize=8)
    fig.tight_layout()
    fig.savefig(f"{OUT}/fig2_cv.png")
    plt.close(fig)


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 8)
