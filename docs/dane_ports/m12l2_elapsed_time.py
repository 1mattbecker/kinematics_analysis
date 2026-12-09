"""M-12 leftovers 2, item 1: elapsed time vs disengagement.

Is the reward-time effect on pre-cue DA (lateral NAc) and on log lick RT time since the last *reward*, or just time
since the animal last did anything? Per trial, at T_i = go cue - 0.5 s (the impulse model's reference):

- ``s_lastR``: seconds since the most recent reward (outcome time; rewards before go cue - 1 s, <= 600 s back;
  none: set to 600);
- ``s_prev``: seconds since the previous trial's go cue (reward-independent: every trial has one);
- ``s_resp``: seconds since the most recent responded outcome (R or U; none: 600);
- ``s_lick``: seconds since the most recent lick before go cue - 1 s (S-4 v2 licks; none: 600).

Raw first: the target binned by ``s_lastR`` at fixed ``s_prev`` (and at fixed ``s_lick``), and per-mouse slopes
(dummies for the fixed variable plus the log of the other).

Models, per mouse, within site-session (DA) or session (RT) with a linear trial trend, 5 folds by session (the
impulse model's rule), held-out R2:

- ``Eprev``: f(s_prev); ``Elick``: f(s_lick); ``E``: f(s_prev) + f(s_resp) + f(s_lick), each a tent basis in log s with knots at quantiles
  of the variable per mouse (``KNOT_Q``; values beyond the 98th percentile share the last knot), the elapsed-time terms;
- ``Rlast``: f(s_lastR); ``Eprev+Rlast``, ``Elick+Rlast``, ``E+Rlast``;
- ``impulse``: the free-shape R / U / N kernels (``m12_impulse``); ``impulseR``: the R kernel only;
- ``Eprev+impulse``, ``Elick+impulse``, ``E+impulseR``, ``E+impulse``.

s_prev - s_resp is the previous trial's RT when it was responded, so ``E`` (both terms) also carries RT persistence.

Rows: trials with a previous trial (trial 0 of each session dropped). Outputs
``scratch/dane/m12/leftovers2/elapsed_time/``. Run: python docs/dane_ports/m12l2_elapsed_time.py [N_JOBS]
"""
from __future__ import annotations

import os
import sys

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

from concurrent.futures import ProcessPoolExecutor  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.stats import wilcoxon  # noqa: E402
import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import m12_leftovers_common as cm  # noqa: E402

OUT2 = "/root/capsule/scratch/dane/m12/leftovers2"
OUT = f"{OUT2}/elapsed_time"
NONE_S = 600.0
#: knots of each elapsed-time term: per mouse and variable, at these quantiles of its values (so no knot is empty)
KNOT_Q = np.array([0, 0.05, 0.15, 0.3, 0.45, 0.6, 0.75, 0.85, 0.93, 0.98])
GRID = np.geomspace(2, 300, 40)        # where the fitted terms are drawn
BINS = [4.5, 7, 9, 12, 16, 22, 30, 45, 70]
MIN_CELL = 10
LABELS = [f"{a:g}-{b:g}" for a, b in zip(BINS[:-1], BINS[1:])]
ELAPSED = ["s_prev", "s_resp", "s_lick"]
MODELS = ["trend", "Eprev", "Elick", "E", "Rlast", "Eprev+Rlast", "Elick+Rlast", "E+Rlast", "impulseR", "impulse",
          "Eprev+impulse", "Elick+impulse", "E+impulseR", "E+impulse"]
plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False, "savefig.dpi": 150})


def session_elapsed(ses):
    """Per trial of a session: s_lastR, s_prev, s_resp, s_lick (see module docstring)."""
    z = cm.load_cache(ses)
    cue, ev_t, ev_c = z["go_cue"], z["ev_t"], z["ev_c"]
    licks = np.sort(z["licks"])
    n = len(cue)
    T = cue - 0.5
    out = {k: np.full(n, np.nan) for k in ("s_lastR", "s_prev", "s_resp", "s_lick")}
    for i in range(n):
        if i > 0:
            out["s_prev"][i] = T[i] - cue[i - 1]
        j = np.arange(i)
        ok = (ev_t[j] < cue[i] - 1.0) & np.isfinite(ev_t[j])
        for key, m in (("s_lastR", ev_c[j] == 0), ("s_resp", ev_c[j] <= 1)):
            sel = j[ok & m]
            out[key][i] = T[i] - ev_t[sel].max() if len(sel) else NONE_S
        b = np.searchsorted(licks, cue[i] - 1.0)
        out["s_lick"][i] = T[i] - licks[b - 1] if b > 0 else NONE_S
    for k in ("s_lastR", "s_resp", "s_lick"):
        out[k] = np.minimum(out[k], NONE_S)
    return ses, pd.DataFrame(dict(session=ses, trial=z["trial"], **out))


def knots_for(x):
    """Log-s knots at quantiles of ``x`` (duplicates merged)."""
    k = np.unique(np.round(np.log(np.quantile(x, KNOT_Q)), 3))
    return k


def logtent(x, lk):
    """Tent basis in log s on knots ``lk``, values clipped into the knot range (weights sum to 1 per row)."""
    return cm.tent(np.clip(np.log(x), lk[0], lk[-1]), lk)


def fit_mouse(args):
    target, subj, d, M = args
    codes, uniq = pd.factorize(d.group)
    ng = len(uniq)
    y = cm.demean(d.y.to_numpy(float), codes, ng)[:, 0]
    trend = cm.demean(d.trial.to_numpy(float), codes, ng)[:, 0]
    fold = cm.folds(d.session.to_numpy())

    def dm(A):
        return cm.demean(A, codes, ng)
    # each log-tent block sums to 1 per row, so after demeaning one column is redundant: drop the first
    KN = {c: knots_for(d[c].to_numpy(float)) for c in ELAPSED + ["s_lastR"]}
    EB = {c: dm(logtent(d[c].to_numpy(float), KN[c]))[:, 1:] for c in ELAPSED}
    E = np.column_stack([EB[c] for c in ELAPSED])
    Rl = dm(logtent(d.s_lastR.to_numpy(float), KN["s_lastR"]))[:, 1:]
    Xo = dm(cm.fir_block(M["Ls"], M["C"], cm.KNOTS_S, cm.LMAX_S))
    nk = len(cm.KNOTS_S)
    XR = Xo[:, :nk]
    blocks = {"trend": np.zeros((len(y), 0)), "E": E, "Rlast": Rl, "E+Rlast": np.column_stack([E, Rl]),
              "impulseR": XR, "impulse": Xo, "E+impulseR": np.column_stack([E, XR]),
              "E+impulse": np.column_stack([E, Xo]), "Eprev": EB["s_prev"], "Elick": EB["s_lick"],
              "Eprev+Rlast": np.column_stack([EB["s_prev"], Rl]), "Elick+Rlast": np.column_stack([EB["s_lick"], Rl]),
              "Eprev+impulse": np.column_stack([EB["s_prev"], Xo]),
              "Elick+impulse": np.column_stack([EB["s_lick"], Xo])}
    cv, pred = [], {}
    for m, X in blocks.items():
        r2, p = cm.cv_r2(X, y, fold, trend)
        cv.append(dict(target=target, subject=subj, model=m, cv_r2=r2, n=len(y)))
        pred[m] = p
    # fitted curves of the elapsed-time and Rlast terms (full fit), on the knot grid
    curves = []
    for m in ("E", "E+Rlast", "E+impulse", "Rlast"):
        b = cm.lsq(np.column_stack([blocks[m], trend]), y)
        names = (ELAPSED if m.startswith("E") else []) + (["s_lastR"] if "Rlast" in m else [])
        off = 0
        for name in names:
            lk = KN[name]
            coef = np.r_[0.0, b[off:off + len(lk) - 1]]
            off += len(lk) - 1
            inside = (np.log(GRID) >= lk[0]) & (np.log(GRID) <= lk[-1])
            h = np.interp(np.log(GRID), lk, coef)
            h = h - h[inside].mean()
            curves += [dict(target=target, subject=subj, model=m, term=name, knot=GRID[k], h=h[k])
                       for k in range(len(GRID)) if inside[k]]
    pr = d[["subject", "session", "trial", "s_lastR", "s_prev", "s_resp", "s_lick"]].copy()
    pr["target"], pr["obs"] = target, y
    for m in ("E", "E+Rlast", "impulse", "E+impulse"):
        pr[f"pred_{m}"] = pred[m]
    return cv, curves, pr


def raw_slopes(P, ycol="obs"):
    """Per mouse: slope on log s_lastR with dummies for the bin of the fixed variable, and the reverse."""
    rows = []
    for fixed in ("s_prev", "s_lick"):
        x = P[P.s_lastR.between(BINS[0], BINS[-1]) & P[fixed].between(BINS[0], BINS[-1])].copy()
        x["fb"] = pd.cut(x[fixed], BINS, right=False).cat.codes
        x["rb"] = pd.cut(x.s_lastR, BINS, right=False).cat.codes
        for (tg, subj), g in x.groupby(["target", "subject"]):
            yy = g[ycol].to_numpy()
            ok = np.isfinite(yy)
            g, yy = g[ok], yy[ok]
            D = pd.get_dummies(g.fb).to_numpy(float)
            b1 = np.linalg.lstsq(np.column_stack([D, np.log(g.s_lastR)]), yy, rcond=None)[0][-1]
            D2 = pd.get_dummies(g.rb).to_numpy(float)
            b2 = np.linalg.lstsq(np.column_stack([D2, np.log(g[fixed])]), yy, rcond=None)[0][-1]
            rows.append(dict(target=tg, subject=subj, fixed=fixed, per_log_s_reward_at_fixed=b1,
                             per_log_s_fixed_at_fixed_reward=b2, n=len(g)))
    return pd.DataFrame(rows)


def main(n_jobs=6):
    os.makedirs(OUT, exist_ok=True)
    counts = []
    s = pd.read_parquet(cm.SITE_TRIALS, columns=["subject", "session", "trial", "region", "site", "pre"])
    s = s[(s.region == "latNAcc") & np.isfinite(s.pre)].copy()
    s["group"] = s.site + "|" + s.session
    counts.append(("DA", "lateral NAc site-trials with a pre-cue level", len(s), s.session.nunique(),
                   s.subject.nunique()))
    t = pd.read_parquet(cm.M12_TRIALS, columns=["subject", "session", "trial", "include", "log_rt"])
    t = t[t.include.astype(bool) & np.isfinite(t.log_rt)].copy()
    t["group"] = t.session
    counts.append(("RT", "M-12 included trials with a lick RT", len(t), t.session.nunique(), t.subject.nunique()))
    sessions = sorted(set(s.session) | set(t.session))
    with ProcessPoolExecutor(n_jobs) as ex:
        el = pd.concat([v for _, v in ex.map(session_elapsed, sessions, chunksize=4)], ignore_index=True)
    mats = cm.session_events_all(sessions, n_jobs=n_jobs)
    jobs = []
    for target, d in (("DA", s.rename(columns={"pre": "y"})), ("RT", t.rename(columns={"log_rt": "y"}))):
        d = d.merge(el, on=["session", "trial"], how="left")
        d = d[np.isfinite(d.s_prev)]
        counts.append((target, "  with a previous trial (trial 0 of each session dropped)", len(d),
                       d.session.nunique(), d.subject.nunique()))
        for c in ("s_lastR", "s_resp", "s_lick"):
            counts.append((target, f"    of these, {c} none within 600 s (set to 600)", int((d[c] >= NONE_S).sum()),
                           np.nan, np.nan))
        d = d.sort_values(["session", "group", "trial"]).reset_index(drop=True)
        M = cm.stack_rows(d, mats)
        for subj, g in d.groupby("subject"):
            ix = g.index.to_numpy()
            jobs.append((target, subj, g.reset_index(drop=True), {k: v[ix] for k, v in M.items()}))
    counts = pd.DataFrame(counts, columns=["target", "step", "rows", "sessions", "mice"])
    counts.to_csv(f"{OUT}/counts.csv", index=False)
    with ProcessPoolExecutor(n_jobs) as ex:
        out = list(ex.map(fit_mouse, jobs))
    CV = pd.DataFrame([r for o in out for r in o[0]])
    CU = pd.DataFrame([r for o in out for r in o[1]])
    P = pd.concat([o[2] for o in out], ignore_index=True)
    CV.to_csv(f"{OUT}/cv_r2_per_mouse.csv", index=False)
    CU.to_csv(f"{OUT}/term_curves_per_mouse.csv", index=False)
    P.to_parquet(f"{OUT}/heldout_predictions.parquet")
    summarize(counts, CV, CU, P)


def summarize(counts, CV, CU, P):
    pd.set_option("display.width", 250)
    print(counts.to_string(index=False))
    # elapsed-time variables: how they relate (per mouse Spearman on log values, rows of the RT target)
    x = P[P.target == "RT"]
    vs = ["s_lastR", "s_prev", "s_resp", "s_lick"]
    corr = sum(g[vs].corr(method="spearman") for _, g in x.groupby("subject")) / x.subject.nunique()
    corr.to_csv(f"{OUT}/elapsed_corr_rt_rows.csv")
    print("\n== Spearman between the elapsed-time variables (RT rows, mean over mice) ==")
    print(corr.round(2).to_string())
    desc = P.groupby("target")[["s_lastR", "s_prev", "s_resp", "s_lick"]].quantile([.1, .5, .9]).unstack()
    print("\n== quantiles (s) ==")
    print(desc.round(1).to_string())
    w = CV.pivot_table(index=["target", "subject"], columns="model", values="cv_r2").reset_index()
    rows = []
    for tg, g in w.groupby("target"):
        for m in MODELS:
            rows.append(dict(target=tg, model=m, mean=g[m].mean(), median=g[m].median(), mice=len(g)))
    cvs = pd.DataFrame(rows)
    cvs.to_csv(f"{OUT}/cv_r2_summary.csv", index=False)
    print("\n== held-out R2 ==")
    print(cvs.pivot(index="model", columns="target", values="mean").loc[MODELS].round(4).to_string())
    comps = [("Eprev+Rlast", "Eprev"), ("Eprev+impulse", "Eprev"), ("Elick+Rlast", "Elick"),
             ("Elick+impulse", "Elick"), ("Eprev+impulse", "impulse"), ("Elick+impulse", "impulse"),
             ("E+Rlast", "E"), ("E+impulseR", "E"), ("E+impulse", "E"), ("E+impulse", "impulse"),
             ("E+Rlast", "Rlast"), ("E+impulseR", "impulseR"), ("impulse", "E"), ("Rlast", "E")]
    inc = []
    for tg, g in w.groupby("target"):
        for a, b in comps:
            v = g[a] - g[b]
            inc.append(dict(target=tg, comparison=f"{a} - {b}", mean=v.mean(), median=v.median(),
                            mice_pos=f"{(v > 0).sum()}/{len(v)}", p=wilcoxon(v).pvalue))
    inc = pd.DataFrame(inc)
    inc.to_csv(f"{OUT}/cv_comparisons.csv", index=False)
    print("\n== held-out R2 differences ==")
    print(inc.round(5).to_string(index=False))
    # raw cells: target by s_lastR bin at fixed s_prev bin / s_lick bin
    cells = []
    for fixed in ("s_prev", "s_lick"):
        q = P[P.s_lastR.between(BINS[0], BINS[-1]) & P[fixed].between(BINS[0], BINS[-1])].copy()
        q["fb"] = np.array(LABELS)[pd.cut(q[fixed], BINS, right=False).cat.codes]
        q["rb"] = np.array(LABELS)[pd.cut(q.s_lastR, BINS, right=False).cat.codes]
        g = q.groupby(["target", "subject", "fb", "rb"])
        m = g[["obs", "pred_E", "pred_E+Rlast", "pred_E+impulse"]].mean()
        m["size"] = g.size()
        m = m[m["size"] >= MIN_CELL].reset_index()
        m["fixed"] = fixed
        cells.append(m)
    cells = pd.concat(cells)
    cells.to_csv(f"{OUT}/raw_cells_per_mouse.csv", index=False)
    cs = cells.groupby(["fixed", "target", "fb", "rb"]).agg(obs=("obs", "mean"), mice=("subject", "nunique"))
    cs = cs.reset_index()
    cs.to_csv(f"{OUT}/raw_cells_summary.csv", index=False)
    order = LABELS
    for fixed in ("s_prev", "s_lick"):
        for tg in ("DA", "RT"):
            x = cs[(cs.fixed == fixed) & (cs.target == tg) & (cs.mice >= 8)]
            print(f"\n== raw {tg}: rows {fixed} bin, cols s_lastR bin (mean over mice, >= 8 mice) ==")
            print(x.pivot(index="fb", columns="rb", values="obs").reindex(index=order, columns=order)
                  .round(3).to_string())
    sl = raw_slopes(P)
    sl.to_csv(f"{OUT}/raw_slopes_per_mouse.csv", index=False)
    slp = {m: raw_slopes(P, f"pred_{m}") for m in ("E", "E+Rlast", "E+impulse")}
    rows = []
    for (tg, fixed), g in sl.groupby(["target", "fixed"]):
        for c in ("per_log_s_reward_at_fixed", "per_log_s_fixed_at_fixed_reward"):
            r = dict(target=tg, fixed=fixed, slope=c, obs=g[c].mean(), mice_neg=f"{(g[c] < 0).sum()}/{len(g)}",
                     p=wilcoxon(g[c]).pvalue)
            for m, q in slp.items():
                r[f"pred_{m}"] = q[(q.target == tg) & (q.fixed == fixed)][c].mean()
            rows.append(r)
    sls = pd.DataFrame(rows)
    sls.to_csv(f"{OUT}/raw_slopes_summary.csv", index=False)
    print("\n== raw slopes (mean over mice), observed and on held-out predictions ==")
    print(sls.round(4).to_string(index=False))
    figures(CV, CU, cells, order)


def figures(CV, CU, cells, order):
    ylab = {"DA": "pre-cue DA, within site-session (z)", "RT": "log RT, within session"}
    mids = [np.sqrt(a * b) for a, b in zip(BINS[:-1], BINS[1:])]
    fig, ax = plt.subplots(2, 2, figsize=(10, 7))
    cmap = plt.get_cmap("viridis")
    for i, tg in enumerate(("DA", "RT")):
        for j, fixed in enumerate(("s_prev", "s_lick")):
            a = ax[i, j]
            c = cells[(cells.target == tg) & (cells.fixed == fixed)]
            for k, fb in enumerate(order):
                s = c[c.fb == fb].groupby("rb").obs.agg(["mean", "sem", "count"]).reindex(order)
                s["x"] = mids
                s = s[s["count"] >= 8]
                if len(s) < 2:
                    continue
                a.errorbar(s.x * (1 + 0.02 * (k - 4)), s["mean"], s["sem"], color=cmap(k / (len(order) - 1)),
                           marker="o", ms=3, capsize=2, label=f"{fixed} {fb}")
            a.set_xscale("log")
            a.set_xticks([5, 7, 10, 15, 20, 30, 50])
            a.set_xticklabels([5, 7, 10, 15, 20, 30, 50])
            a.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
            a.set_xlabel("seconds since the most recent reward")
            a.set_ylabel(ylab[tg])
            lab = "previous trial's go cue" if fixed == "s_prev" else "last lick"
            a.set_title(f"{tg}: one line per bin of time since the {lab}", fontsize=8)
            a.legend(fontsize=5.5, frameon=False, ncol=2)
    fig.suptitle("1. Raw: target by time since the last reward at fixed time since the last trial / lick "
                 "(mean ± SEM over mice; cells ≥ 10 trials per mouse, ≥ 8 mice)", fontsize=9)
    fig.tight_layout()
    fig.savefig(f"{OUT}/fig1_raw.png")
    plt.close(fig)

    fig, ax = plt.subplots(1, 4, figsize=(17, 4))
    for i, tg in enumerate(("DA", "RT")):
        a = ax[i]
        w = CV[CV.target == tg].pivot(index="subject", columns="model", values="cv_r2")[MODELS]
        for _, r in w.iterrows():
            a.plot(range(len(MODELS)), r, color="0.8", lw=0.6)
        a.plot(range(len(MODELS)), w.mean(), color="#D55E00", marker="o", lw=2)
        a.set_xticks(range(len(MODELS)))
        a.set_xticklabels(MODELS, rotation=50, ha="right")
        a.set_ylabel("held-out R² (5-fold by session)")
        a.set_title(f"{tg} (mice grey, mean)", fontsize=8)
        a = ax[2 + i]
        cols = {"s_prev": "#0072B2", "s_resp": "#009E73", "s_lick": "#CC79A7", "s_lastR": "#E69F00"}
        for term in ("s_prev", "s_resp", "s_lick", "s_lastR"):
            c = CU[(CU.target == tg) & (CU.model == "E+Rlast") & (CU.term == term)]
            s = c.groupby("knot").h.agg(["mean", "sem"])
            a.errorbar(s.index, s["mean"], s["sem"], color=cols[term], marker="o", ms=3, capsize=2, label=term)
        a.axhline(0, color="k", lw=0.5)
        a.set_xscale("log")
        a.set_xlabel("elapsed time (s)")
        a.set_ylabel("partial effect (centred)")
        a.set_title(f"{tg}: terms of E+Rlast (full fit)", fontsize=8)
        a.legend(fontsize=6, frameon=False)
    fig.tight_layout()
    fig.savefig(f"{OUT}/fig2_models.png")
    plt.close(fig)


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 6)
