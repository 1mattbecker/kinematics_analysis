"""M-12 leftovers 2, item 3: do the outcome kicks to pre-cue DA scale with the outcome response or with RPE?

Impulse model of lateral NAc pre-cue DA (rows, kernels, folds as ``m12_impulse``; per mouse, within site-session
with a linear trial trend, 5 folds by session, the impulse model's rule). The R and U events of earlier trials are
either fixed (the current model) or weighted, per event, by

- ``resp_bs``: that trial's DA outcome response at the same site, S-4 ``rachel_0.33_1_bs`` (0.33-1 s after the
  outcome minus that trial's pre-cue level; the S-4 standard);
- ``resp_raw``: the same window without the baseline subtraction (``rachel_0.33_1``);
- ``early_bs``: ``early_0_0.5_bs`` (0-0.5 s; contains the go-cue response);
- ``rpe``: that trial's ``RPE_earned`` (S-4; sessions flagged ``poor_model_fit`` dropped).

The weight of an event comes from the response window of that earlier trial; the target is the pre-cue level of a
later trial (events before its go cue - 1 s), so a trial's own response never enters its own row. Missing weights
(no S-4 value at that site, or no RPE) are set to the mouse's mean weight for that outcome type; counted.

Models per weight ``w``: ``fixed`` (R / U / N free-shape kernels); ``w only`` (R and U kernels multiplied by ``w``,
N fixed: kicks proportional to the response); ``fixed + w`` (fixed kernels plus R and U kernels on ``w`` centred on
the mouse's type mean: does the trial-to-trial size of the response add?); ``fixed + w shuffled`` (``w`` permuted
within session and outcome type: the null for the added columns). Circularity check for ``resp_raw``: ``fixed +
pre_ev`` (R and U kernels weighted by the event trial's own pre-cue level, centred) and ``fixed + resp_raw + pre_ev``
(both), the model version of controlling for the state the raw window contains.

Raw first: site-trials whose previous trial was rewarded (or unrewarded), kept (responded, no auto water); the
pre-cue level of the current trial against the previous trial's raw response (quintile within site-session),
with the previous trial's pre-cue level as a covariate (so ``_bs`` and raw give the same slope); also with the
previous trial's licks to the next cue and the gap to the current go cue as covariates, and with the previous
trial's pre-outcome level (S-4 ``baseline_preoutcome``, -0.2-0 s) as a covariate.

Outputs ``scratch/dane/m12/leftovers2/kick_scaling/``. Run: python docs/dane_ports/m12l2_kick_scaling.py [N_JOBS]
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

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "..", "code", "dane"))
import m12_leftovers_common as cm  # noqa: E402
from analysis.rpe_decoding import poor_fit_sessions  # noqa: E402

DATA = "/root/capsule/data/DANE_bilateral"
OUT = "/root/capsule/scratch/dane/m12/leftovers2/kick_scaling"
WEIGHTS = {"resp_bs": "rachel_0.33_1_bs", "resp_raw": "rachel_0.33_1", "early_bs": "early_0_0.5_bs", "rpe": "RPE_earned",
           "pre_ev": "baseline_precue"}
NQ = 5
plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False, "savefig.dpi": 150})


def fir_block_w(T, C, W, types=(0, 1)):
    """Tent-basis kernels for the given types, each event weighted by ``W`` (rows x events); ``T`` the tent array."""
    Wz = np.nan_to_num(W)
    return np.concatenate([(T * ((C == c) * Wz)[..., None]).sum(1) for c in types], 1)


def fit_mouse(args):
    subset, subj, d, M, Wd = args
    codes, uniq = pd.factorize(d.group)
    ng = len(uniq)
    y = cm.demean(d.pre.to_numpy(float), codes, ng)[:, 0]
    trend = cm.demean(d.trial.to_numpy(float), codes, ng)[:, 0]
    fold = cm.folds(d.session.to_numpy())
    nk = len(cm.KNOTS_S)
    Xo = cm.demean(cm.fir_block(M["Ls"], M["C"], cm.KNOTS_S, cm.LMAX_S), codes, ng)
    XN = Xo[:, 2 * nk:]
    cv, kern = [], []
    r2, _ = cm.cv_r2(Xo, y, fold, trend)
    cv.append(dict(subset=subset, subject=subj, weight="none", model="fixed", cv_r2=r2, n=len(y)))
    b = cm.lsq(np.column_stack([Xo, trend]), y)
    kern += [dict(subset=subset, subject=subj, weight="none", model="fixed", type=cm.TYPES[c], lag=cm.KNOTS_S[k],
                  h=b[c * nk + k]) for c in range(3) for k in range(nk)]
    Tt = cm.tent(np.where(M["Ls"] <= cm.LMAX_S, M["Ls"], np.nan), cm.KNOTS_S)
    # the event trial's own pre-cue level as a weight: its state, which the raw response also contains
    Xp = cm.demean(fir_block_w(Tt, M["C"], Wd.pop("pre_ev")[1]), codes, ng)
    for mname, X in (("fixed + pre_ev", np.column_stack([Xo, Xp])),
                     ("fixed + resp_raw + pre_ev", np.column_stack([Xo, cm.demean(fir_block_w(
                         Tt, M["C"], Wd["resp_raw"][1]), codes, ng), Xp]))):
        r2, _ = cm.cv_r2(X, y, fold, trend)
        cv.append(dict(subset=subset, subject=subj, weight="pre_ev", model=mname, cv_r2=r2, n=len(y)))
        if mname == "fixed + resp_raw + pre_ev":
            b = cm.lsq(np.column_stack([X, trend]), y)
            for j, lab in ((3, "per unit of resp_raw"), (5, "per unit of pre_ev")):
                kern += [dict(subset=subset, subject=subj, weight="pre_ev", model=f"{mname}: {lab}",
                              type=cm.TYPES[c], lag=cm.KNOTS_S[k], h=b[j * nk + c * nk + k])
                         for c in range(2) for k in range(nk)]
    for wname, (W, Wc, Ws) in Wd.items():
        Xw = cm.demean(fir_block_w(Tt, M["C"], W), codes, ng)
        Xc = cm.demean(fir_block_w(Tt, M["C"], Wc), codes, ng)
        Xs = cm.demean(fir_block_w(Tt, M["C"], Ws), codes, ng)
        for mname, X in (("w only", np.column_stack([Xw, XN])), ("fixed + w", np.column_stack([Xo, Xc])),
                         ("fixed + w shuffled", np.column_stack([Xo, Xs]))):
            r2, _ = cm.cv_r2(X, y, fold, trend)
            cv.append(dict(subset=subset, subject=subj, weight=wname, model=mname, cv_r2=r2, n=len(y)))
            if mname == "w only":
                b = cm.lsq(np.column_stack([X, trend]), y)
                kern += [dict(subset=subset, subject=subj, weight=wname, model=mname, type=cm.TYPES[c],
                              lag=cm.KNOTS_S[k], h=b[c * nk + k]) for c in range(2) for k in range(nk)]
            if mname == "fixed + w":
                b = cm.lsq(np.column_stack([X, trend]), y)
                kern += [dict(subset=subset, subject=subj, weight=wname, model="fixed + w: fixed part",
                              type=cm.TYPES[c], lag=cm.KNOTS_S[k], h=b[c * nk + k]) for c in range(2) for k in range(nk)]
                kern += [dict(subset=subset, subject=subj, weight=wname, model="fixed + w: per unit of w",
                              type=cm.TYPES[c], lag=cm.KNOTS_S[k], h=b[3 * nk + c * nk + k])
                         for c in range(2) for k in range(nk)]
    return cv, kern


def weight_lookup(S, T, poor):
    """{(site, session): {weight name: array per cache trial position}} plus event-type means per mouse."""
    S = S.merge(T[["ses_idx", "trial", "RPE_earned"]], on=["ses_idx", "trial"], how="left")
    S.loc[S.ses_idx.isin(poor), "RPE_earned"] = np.nan
    look = {}
    for (site, ses), g in S.groupby(["site", "ses_idx"]):
        z = cm.load_cache(ses)
        pos = pd.Series(np.arange(len(z["trial"])), index=z["trial"])
        arr = {}
        for w, col in WEIGHTS.items():
            a = np.full(len(z["trial"]), np.nan)
            p = pos.reindex(g.trial.to_numpy()).to_numpy()
            ok = np.isfinite(p)
            a[p[ok].astype(int)] = g[col].to_numpy(float)[ok]
            arr[w] = a
        arr["ev_c"] = z["ev_c"]
        look[(site, ses)] = arr
    return look


def row_weights(d, M, look, rng):
    """Per weight: raw, centred and shuffled event-weight matrices (rows x events), and counts of imputed events."""
    n, E = M["C"].shape
    out, cnt = {}, []
    pos_rows = np.empty(n, int)
    for (site, ses), ix in d.groupby(["site", "session"], sort=False).indices.items():
        z_trial = cm.load_cache(ses)["trial"]
        pos_rows[ix] = pd.Series(np.arange(len(z_trial)), index=z_trial).reindex(d.trial.to_numpy()[ix]).to_numpy()
    ev_pos = pos_rows[:, None] - np.nan_to_num(M["Ln"], nan=0).astype(int)
    valid = M["C"] >= 0
    for w in WEIGHTS:
        W = np.full((n, E), np.nan)
        for (site, ses), ix in d.groupby(["site", "session"], sort=False).indices.items():
            a = look.get((site, ses), {}).get(w)
            if a is None:
                continue
            p = np.clip(ev_pos[ix], 0, len(a) - 1)
            W[ix] = np.where(valid[ix], a[p], np.nan)
        Wc = np.full_like(W, np.nan)
        Wi = W.copy()
        Ws = np.full_like(W, np.nan)
        for c in (0, 1):
            m = valid & (M["C"] == c)
            fin = m & np.isfinite(W)
            mu = W[fin].mean() if fin.any() else 0.0
            cnt.append(dict(weight=w, type=cm.TYPES[c], events=int(m.sum()), imputed=int((m & ~np.isfinite(W)).sum()),
                            mean=mu, sd=W[fin].std() if fin.any() else np.nan))
            Wi[m & ~np.isfinite(W)] = mu
            Wc[m] = Wi[m] - mu
        # shuffled: within session and type, permute the per-trial weights of the site-session lookup
        for (site, ses), ix in d.groupby(["site", "session"], sort=False).indices.items():
            a = look.get((site, ses), {}).get(w)
            if a is None:
                continue
            ev_c = look[(site, ses)]["ev_c"]
            b = a.copy()
            for c in (0, 1):
                k = np.where(ev_c == c)[0]
                b[k] = a[rng.permutation(k)]
            p = np.clip(ev_pos[ix], 0, len(b) - 1)
            Ws[ix] = np.where(valid[ix], b[p], np.nan)
        for c in (0, 1):
            m = valid & (M["C"] == c)
            fin = m & np.isfinite(Ws)
            mu = Ws[fin].mean() if fin.any() else 0.0
            Ws[m & ~np.isfinite(Ws)] = mu
            Ws[m] = Ws[m] - mu
        out[w] = (Wi, Wc, Ws)
    return out, cnt


def raw_view(S, T, st):
    """Pre-cue level of trial i by the previous trial's raw response quintile, controlling for pre_{i-1}."""
    T = T.sort_values(["ses_idx", "trial"])
    g = T.groupby("ses_idx")
    T["prev_kept"] = g.kept.shift(1, fill_value=False).astype(bool)
    T["prev_rewarded"] = g.rewarded.shift(1, fill_value=False).astype(bool)
    T["prev_licks"] = g.licks_to_next_cue.shift(1)
    T["prev_outcome"] = g.outcome.shift(1)
    T["prev_trial"] = g.trial.shift(1)
    x = st[["subject", "session", "site", "trial", "pre"]].rename(columns={"session": "ses_idx"})
    x = x.merge(T[["ses_idx", "trial", "go_cue", "prev_kept", "prev_rewarded", "prev_licks", "prev_outcome",
                   "prev_trial"]], on=["ses_idx", "trial"])
    x = x[x.prev_kept & (x.prev_trial == x.trial - 1)]
    prev = S[["site", "ses_idx", "trial", "rachel_0.33_1", "rachel_0.33_1_bs", "baseline_precue",
              "early_0_0.5", "baseline_preoutcome"]].rename(columns={"trial": "prev_trial", "baseline_precue": "pre_prev",
                                              "rachel_0.33_1": "resp", "rachel_0.33_1_bs": "resp_bs",
                                              "early_0_0.5": "resp_early", "baseline_preoutcome": "preout_prev"})
    x = x.merge(prev, on=["site", "ses_idx", "prev_trial"])
    x["gap"] = x.go_cue - x.prev_outcome
    x = x[np.isfinite(x[["pre", "pre_prev", "resp", "gap", "prev_licks", "preout_prev"]]).all(1)].copy()
    x["group"] = x.site + "|" + x.ses_idx
    x["prev"] = np.where(x.prev_rewarded, "R", "U")
    rows, cells = [], []
    for (subj, pv), g in x.groupby(["subject", "prev"]):
        codes, uniq = pd.factorize(g.group)
        ng = len(uniq)
        g = g.assign(lgap=np.log(np.clip(g.gap.to_numpy(), 1, None)))
        D = cm.demean(g[["pre", "pre_prev", "resp", "resp_bs", "resp_early", "lgap", "prev_licks", "trial",
                         "preout_prev"]], codes, ng)
        y, pp, r, rbs, re, gap, lk, tr, po = D.T
        b0 = np.linalg.lstsq(np.c_[r, tr], y, rcond=None)[0]
        b1 = np.linalg.lstsq(np.c_[r, pp, tr], y, rcond=None)[0]
        b1bs = np.linalg.lstsq(np.c_[rbs, pp, tr], y, rcond=None)[0]
        b2 = np.linalg.lstsq(np.c_[r, pp, gap, lk, tr], y, rcond=None)[0]
        b3 = np.linalg.lstsq(np.c_[re, pp, tr], y, rcond=None)[0]
        b4 = np.linalg.lstsq(np.c_[r, pp, po, tr], y, rcond=None)[0]
        rows.append(dict(subject=subj, prev=pv, n=len(g), sd_resp=r.std(), b_resp_alone=b0[0],
                         b_resp_given_pre=b1[0], b_pre_prev=b1[1], b_resp_bs_given_pre=b1bs[0],
                         b_resp_given_pre_gap_licks=b2[0], b_licks=b2[3], b_early_given_pre=b3[0],
                         b_resp_given_pre_preout=b4[0], b_preout=b4[2]))
        # residual of pre_i on pre_{i-1} and trend, by response quintile within site-session
        bb = np.linalg.lstsq(np.c_[pp, tr], y, rcond=None)[0]
        res = y - np.c_[pp, tr] @ bb
        q = g.groupby("group").resp.transform(lambda v: pd.qcut(v.rank(method="first"), NQ, labels=False))
        c = pd.DataFrame(dict(q=q.to_numpy(), res=res, resp=r, licks=lk, gap=gap)).groupby("q").mean()
        c["subject"], c["prev"] = subj, pv
        cells.append(c.reset_index())
    return x, pd.DataFrame(rows), pd.concat(cells)


def main(n_jobs=6):
    os.makedirs(OUT, exist_ok=True)
    rng = np.random.default_rng(1)
    counts = []
    st = pd.read_parquet(cm.SITE_TRIALS, columns=["subject", "session", "trial", "region", "site", "pre"])
    st = st[(st.region == "latNAcc") & np.isfinite(st.pre)].copy()
    st["group"] = st.site + "|" + st.session
    counts.append(("DA lateral NAc site-trials with a pre-cue level (all sessions)", len(st), st.session.nunique(),
                   st.subject.nunique(), st.group.nunique()))
    log = []
    poor = poor_fit_sessions(DATA, log)
    sg = st[~st.session.isin(poor)]
    counts.append((f"  sessions not flagged poor_model_fit ({len(poor)} flagged)", len(sg), sg.session.nunique(),
                   sg.subject.nunique(), sg.group.nunique()))
    S = pd.read_parquet(f"{cm.S4}/signals.parquet")
    S = S[(S.region == "latNAcc") & S.site.isin(set(st.site))]
    T = pd.read_parquet(f"{cm.S4}/trials.parquet")
    counts.append(("S-4 signal rows, lateral NAc, M-12 sites", len(S), S.ses_idx.nunique(), S.subject.nunique(),
                   S.groupby(["site", "ses_idx"]).ngroups))

    # ---- raw view
    x, sl, cells = raw_view(S, T, st)
    for pv in ("R", "U"):
        y = x[x.prev == pv]
        counts.append((f"raw: previous trial kept and {'rewarded' if pv == 'R' else 'unrewarded'}, all values finite",
                       len(y), y.ses_idx.nunique(), y.subject.nunique(), y.group.nunique()))
    sl.to_csv(f"{OUT}/raw_slopes_per_mouse.csv", index=False)
    cells.to_csv(f"{OUT}/raw_quintiles_per_mouse.csv", index=False)

    # ---- models
    look = weight_lookup(S, T, poor)
    sessions = sorted(st.session.unique())
    mats = cm.session_events_all(sessions, n_jobs=n_jobs)
    jobs, imp = [], []
    for subset, d0 in (("all sessions", st), ("good-fit sessions", sg)):
        for subj, g in d0.groupby("subject"):
            g = g.sort_values(["session", "site", "trial"]).reset_index(drop=True)
            M = cm.stack_rows(g, mats)
            Wd, cnt = row_weights(g, M, look, rng)
            if subset == "all sessions":
                Wd.pop("rpe")
            for r in cnt:
                imp.append(dict(subset=subset, subject=subj, **r))
            jobs.append((subset, subj, g, M, Wd))
    imp = pd.DataFrame(imp)
    imp = imp[~((imp.subset == "all sessions") & (imp.weight == "rpe"))]
    imp.to_csv(f"{OUT}/event_weights_per_mouse.csv", index=False)
    pd.DataFrame(counts, columns=["step", "rows", "sessions", "mice", "site_sessions"]).to_csv(f"{OUT}/counts.csv",
                                                                                               index=False)
    with ProcessPoolExecutor(n_jobs) as ex:
        out = list(ex.map(fit_mouse, jobs))
    CV = pd.DataFrame([r for o in out for r in o[0]])
    K = pd.DataFrame([r for o in out for r in o[1]])
    CV.to_csv(f"{OUT}/cv_r2_per_mouse.csv", index=False)
    K.to_csv(f"{OUT}/kernels_per_mouse.csv", index=False)
    summarize(pd.DataFrame(counts, columns=["step", "rows", "sessions", "mice", "site_sessions"]), imp, sl, cells,
              CV, K)


def summarize(counts, imp, sl, cells, CV, K):
    pd.set_option("display.width", 250)
    print(counts.to_string(index=False))
    ie = imp.groupby(["subset", "weight", "type"]).agg(events=("events", "sum"), imputed=("imputed", "sum"),
                                                       mean=("mean", "mean"), sd=("sd", "mean"))
    print("\n== event weights (events in the model rows' histories; imputed = no value, set to the type mean) ==")
    print(ie.round(3).to_string())
    rows = []
    for pv, g in sl.groupby("prev"):
        for c in [c for c in sl.columns if c.startswith("b_") or c == "sd_resp"]:
            v = g[c]
            rows.append(dict(prev=pv, term=c, mean=v.mean(), mice_pos=f"{(v > 0).sum()}/{len(v)}",
                             p=wilcoxon(v).pvalue if c != "sd_resp" else np.nan))
    sls = pd.DataFrame(rows)
    sls.to_csv(f"{OUT}/raw_slopes_summary.csv", index=False)
    print("\n== raw: pre-cue level of trial i on the previous trial's response (per z of response), "
          "within site-session, mean over mice ==")
    print(sls.round(4).to_string(index=False))
    cq = cells.groupby(["prev", "q"])[["res", "resp", "licks", "gap"]].mean()
    print("\n== raw: residual pre_i (given pre_{i-1}) by quintile of the previous trial's response ==")
    print(cq.round(3).to_string())
    rows = []
    for (subset, wname), g in CV[CV.weight != "none"].groupby(["subset", "weight"]):
        base = CV[(CV.subset == subset) & (CV.model == "fixed")].set_index("subject").cv_r2
        for m, gg in g.groupby("model"):
            v = gg.set_index("subject").cv_r2
            dlt = (v - base.reindex(v.index))
            rows.append(dict(subset=subset, weight=wname, model=m, cv_r2=v.mean(), fixed=base.mean(),
                             gain_vs_fixed=dlt.mean(), median_gain=dlt.median(),
                             mice_pos=f"{(dlt > 0).sum()}/{len(dlt)}", p=wilcoxon(dlt).pvalue))
    cvs = pd.DataFrame(rows)
    cvs.to_csv(f"{OUT}/cv_r2_summary.csv", index=False)
    print("\n== held-out R2 vs the fixed-kick model ==")
    print(cvs.round(5).to_string(index=False))
    # fixed + w vs fixed + w shuffled
    rows = []
    for (subset, wname), g in CV[CV.weight != "none"].groupby(["subset", "weight"]):
        w = g.pivot(index="subject", columns="model", values="cv_r2")
        if wname == "pre_ev":
            v = w["fixed + resp_raw + pre_ev"] - w["fixed + pre_ev"]
            rows.append(dict(subset=subset, weight=wname, comparison="fixed + resp_raw + pre_ev - fixed + pre_ev",
                             mean=v.mean(), mice_pos=f"{(v > 0).sum()}/{len(v)}", p=wilcoxon(v).pvalue))
            continue
        v = w["fixed + w"] - w["fixed + w shuffled"]
        rows.append(dict(subset=subset, weight=wname, comparison="fixed + w - fixed + w shuffled", mean=v.mean(),
                         mice_pos=f"{(v > 0).sum()}/{len(v)}", p=wilcoxon(v).pvalue))
    print(pd.DataFrame(rows).round(5).to_string(index=False))
    pd.DataFrame(rows).to_csv(f"{OUT}/cv_vs_shuffle.csv", index=False)
    # kernel summaries: per-unit-of-w R kernel at 5-10 and 15-50 s
    kk = K[K.model.isin(["fixed + w: per unit of w", "w only", "fixed",
                         "fixed + resp_raw + pre_ev: per unit of resp_raw",
                         "fixed + resp_raw + pre_ev: per unit of pre_ev"])].copy()
    kk["band"] = np.where(kk.lag <= 10, "5-10 s", np.where((kk.lag >= 15) & (kk.lag <= 50), "15-50 s", "other"))
    kk = kk[kk.band != "other"]
    ks = kk.groupby(["subset", "weight", "model", "type", "band", "subject"]).h.mean().reset_index()
    kss = ks.groupby(["subset", "weight", "model", "type", "band"]).h.agg(
        mean="mean", mice_pos=lambda v: f"{(v > 0).sum()}/{len(v)}",
        p=lambda v: wilcoxon(v).pvalue if len(v) > 5 else np.nan).reset_index()
    kss.to_csv(f"{OUT}/kernel_bands_summary.csv", index=False)
    print("\n== kernels: mean over the band (z per event, or per unit of w) ==")
    print(kss[kss.subset == "good-fit sessions"].round(4).to_string(index=False))
    figures(cells, sl, CV, K)


def figures(cells, sl, CV, K):
    fig, ax = plt.subplots(1, 4, figsize=(17, 3.8))
    for pv, colr in (("R", "#E69F00"), ("U", "#999999")):
        c = cells[cells.prev == pv]
        s = c.groupby("q").agg(res=("res", "mean"), sem=("res", "sem"), resp=("resp", "mean"),
                               resp_sem=("resp", "sem"), licks=("licks", "mean"), lsem=("licks", "sem"))
        ax[0].errorbar(s.resp, s.res, s["sem"], xerr=s.resp_sem, color=colr, marker="o", capsize=2,
                       label=f"previous trial {'rewarded' if pv == 'R' else 'unrewarded'}")
        ax[1].errorbar(s.resp, s.licks, s.lsem, color=colr, marker="o", capsize=2)
    ax[0].axhline(0, color="k", lw=0.5)
    ax[0].set_xlabel("previous trial's response, 0.33-1 s, within site-session (z)")
    ax[0].set_ylabel("pre-cue DA of the next trial, residual\nafter its own previous pre-cue level (z)")
    ax[0].set_title("raw: next pre-cue level by quintile of the response", fontsize=8)
    ax[0].legend(frameon=False, fontsize=6)
    ax[1].set_xlabel("previous trial's response quintile mean (z, within site-session)")
    ax[1].set_ylabel("previous trial's licks to next cue (within site-session)")
    ax[1].set_title("licking goes with the response", fontsize=8)
    terms = ["b_resp_alone", "b_resp_given_pre", "b_resp_bs_given_pre", "b_resp_given_pre_gap_licks",
             "b_resp_given_pre_preout", "b_early_given_pre"]
    for j, pv in enumerate(("R", "U")):
        for i, t in enumerate(terms):
            v = sl[sl.prev == pv][t]
            xx = i + (j - 0.5) * 0.3
            ax[2].scatter(np.full(len(v), xx), v, s=6, color=("#E69F00", "#999999")[j])
            ax[2].plot([xx - .12, xx + .12], [v.mean()] * 2, color="k", lw=2)
    ax[2].axhline(0, color="k", lw=0.5)
    ax[2].set_xticks(range(len(terms)), [t[2:] for t in terms], rotation=40, ha="right", fontsize=6)
    ax[2].set_ylabel("z of next pre-cue level per z of response")
    ax[2].set_title("raw slopes per mouse (orange prev R, grey prev U)", fontsize=8)
    order = ([("none", "fixed")] + [(w, m) for w in WEIGHTS if w != "pre_ev"
                                     for m in ("w only", "fixed + w", "fixed + w shuffled")]
             + [("pre_ev", "fixed + pre_ev"), ("pre_ev", "fixed + resp_raw + pre_ev")])
    c = CV[CV.subset == "good-fit sessions"]
    base = c[c.model == "fixed"].set_index("subject").cv_r2
    for i, (w, m) in enumerate(order):
        v = c[(c.weight == w) & (c.model == m)].set_index("subject").cv_r2 - base
        ax[3].scatter(np.full(len(v), i), v, s=6, color="grey")
        ax[3].plot([i - .3, i + .3], [v.mean()] * 2, color="k", lw=2)
    ax[3].axhline(0, color="k", lw=0.5)
    ax[3].set_xticks(range(len(order)), [f"{w}: {m}" if w != "none" else "fixed" for w, m in order], rotation=60,
                     ha="right", fontsize=6)
    ax[3].set_ylabel("held-out R² minus the fixed-kick model")
    ax[3].set_title("models (good-fit sessions, per mouse)", fontsize=8)
    fig.suptitle("3. Do the kicks to pre-cue DA scale with the outcome response or with RPE? "
                 "(lateral NAc; mean ± SEM over mice)", fontsize=9)
    fig.tight_layout()
    fig.savefig(f"{OUT}/fig1_raw_and_models.png")
    plt.close(fig)

    fig, ax = plt.subplots(1, 3, figsize=(13, 3.5))
    for a, (w, m, lab) in zip(ax, (("none", "fixed", "fixed kicks (z per event)"),
                                   ("resp_bs", "fixed + w: per unit of w", "resp_bs: extra kick per z of response"),
                                   ("rpe", "fixed + w: per unit of w", "rpe: extra kick per unit RPE"))):
        for ty in ("R", "U"):
            k = K[(K.subset == "good-fit sessions") & (K.weight == w) & (K.model == m) & (K.type == ty)]
            s = k.groupby("lag").h.agg(["mean", "sem"])
            a.errorbar(s.index, s["mean"], s["sem"], color=cm.TCOL[ty], marker="o", ms=3, capsize=2, label=ty)
        a.axhline(0, color="k", lw=0.5)
        a.set_xscale("log")
        a.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
        a.set_xticks([5, 10, 20, 50, 100, 300])
        a.set_xticklabels([5, 10, 20, 50, 100, 300])
        a.set_xlabel("time from the outcome (s)")
        a.set_title(lab, fontsize=8)
        a.legend(frameon=False, fontsize=6)
    fig.tight_layout()
    fig.savefig(f"{OUT}/fig2_kernels.png")
    plt.close(fig)


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 6)
