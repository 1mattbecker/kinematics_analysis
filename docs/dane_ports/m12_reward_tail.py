"""M-12 follow-up: is the pre-cue level the decaying tail of the previous outcome response?

Matt 2026-12-07: pre-cue DA after a reward falls with the time since that reward and meets the
unrewarded level only after ~20 s; quantify it, fit the tail, and lay the analysis out as
assumptions -> model validity -> result.

Inputs (no new extraction):
- ``scratch/dane/m12/precue_state/site_trials.parquet`` (M-12, branch ``remote/dane-m12-precue-state``):
  one row per trial x site; ``pre`` = mean z over -1..0 s from the go cue, ``log_rt``, ``include``.
- ``scratch/dane/s4/trial_table/{trials,signals}.parquet`` (S-4): outcome times, outcomes and each
  trial's outcome response.

Trials: ``include`` (M-12's rule) and the previous trial responded (its outcome is the last one).
dt1 = go cue - previous outcome; dt2 = go cue - the outcome two trials back (if that trial responded).

Sections (each writes CSVs and a figure to ``OUT``):
1. Raw: mean pre-cue level by previous outcome x dt1 bin, per mouse; rewarded - unrewarded per bin
   (Wilcoxon over mice).
2. Model: pre = b_site-session + exp(-dt1 / tau) * (a_R R + a_U U + g (resp - mean resp | outcome))
   [+ a2 R2 exp(-dt2 / tau)], fit per mouse, tau on a grid (linear given tau), within site-session.
3. Validity: (a) fitted vs binned means; (b) residuals by dt1 bin and outcome (should be flat);
   (c) separate tau for rewarded and unrewarded; (d) response size and two-back terms;
   (e) leave-one-session-out R2 against intercepts only and the linear step model used in M-12
   (previous outcome, log dt1, their product); (f) slow drift (trial number) added.
4. Result: detrended Spearman of the pre-cue level with log lick RT (M-12's statistic) before and after
   removing each model's fit; and of the fitted tail itself with RT.

Run from anywhere:  python docs/dane_ports/m12_reward_tail.py
"""
from __future__ import annotations

import os

import numpy as np
import pandas as pd
from scipy.stats import spearmanr, wilcoxon
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

SITE_TRIALS = "/root/capsule/scratch/dane/m12/precue_state/site_trials.parquet"
S4 = "/root/capsule/scratch/dane/s4/trial_table"
OUT = "/root/capsule/scratch/dane/m12/reward_tail"
REGIONS = {"latNAcc": "DA (lateral NAc)", "PL": "NE (PL)"}
COL = {"latNAcc": "#D55E00", "PL": "#0072B2"}
REW, UNR = "#E69F00", "#999999"
BINS = [5, 6, 7, 8, 10, 13, 20, 60]
MIN_BIN = 20                    # trials a mouse needs in a bin to count there
TAUS = np.geomspace(0.5, 120, 60)
TAUS2 = np.geomspace(0.5, 120, 24)
RESP_COL = "early_0_0.5"         # outcome response = mean 0-0.5 s after the outcome ...
RESP_BASE = "baseline_preoutcome"  # ... minus the mean 0.2 s before it
DETREND_WIN = 50                 # as M-12
plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False,
                     "savefig.dpi": 150})


# --------------------------------------------------------------------------------------
def load():
    d = pd.read_parquet(SITE_TRIALS)
    n0 = len(d)
    d = d[d.include & d.region.isin(REGIONS)].copy()
    n1 = len(d)
    t = pd.read_parquet(f"{S4}/trials.parquet",
                        columns=["ses_idx", "trial", "go_cue", "outcome", "responded", "rewarded"])
    t = t.sort_values(["ses_idx", "trial"])
    g = t.groupby("ses_idx")
    for k in (1, 2):
        t[f"out{k}"] = g.outcome.shift(k)
        t[f"resp{k}"] = g.responded.shift(k).astype(float)
        t[f"rew{k}"] = g.rewarded.shift(k).astype(float)
    d = d.merge(t[["ses_idx", "trial", "go_cue", "out1", "out2", "resp1", "resp2", "rew1", "rew2"]],
                left_on=["session", "trial"], right_on=["ses_idx", "trial"])
    d["dt1"] = d.go_cue - d.out1
    d["dt2"] = d.go_cue - d.out2
    s = pd.read_parquet(f"{S4}/signals.parquet",
                        columns=["ses_idx", "trial", "site", RESP_COL, RESP_BASE])
    s["resp_size"] = s[RESP_COL] - s[RESP_BASE]
    s["trial"] = s.trial + 1                     # previous trial's response, on this trial's row
    d = d.merge(s[["ses_idx", "trial", "site", "resp_size"]].rename(columns={"resp_size": "resp1_size"}),
                on=["ses_idx", "trial", "site"], how="left")
    d = d[(d.resp1 == 1) & np.isfinite(d.dt1) & np.isfinite(d.pre)].copy()
    n2 = len(d)
    d["R"] = (d.rew1 == 1).astype(float)
    d["U"] = 1 - d.R
    d["R2"] = ((d.rew2 == 1) & (d.resp2 == 1)).astype(float)
    d["dt2"] = d.dt2.where(d.resp2 == 1, np.inf)
    d["ss"] = d.site + "|" + d.session
    # response size centred within mouse x site x previous outcome (so a_R, a_U keep their meaning)
    d["resp_c"] = d.resp1_size - d.groupby(["site", "R"]).resp1_size.transform("mean")
    d["resp_c"] = d.resp_c.fillna(0.0)
    counts = pd.DataFrame([
        dict(step="site-trials in site_trials.parquet", n=n0),
        dict(step="included (M-12 rule), DA latNAcc + NE PL", n=n1),
        dict(step="previous trial responded, finite pre and dt1", n=n2),
    ])
    return d, counts


# --------------------------------------------------------------------------------------
def demean(a, groups):
    """Subtract the within-group mean (columns of a 2-D array or a 1-D array)."""
    a = np.asarray(a, float)
    A = a.reshape(len(a), -1)
    codes, uniq = pd.factorize(np.asarray(groups))
    cnt = np.bincount(codes, minlength=len(uniq)).astype(float)
    out = np.empty_like(A)
    for k in range(A.shape[1]):
        out[:, k] = A[:, k] - (np.bincount(codes, A[:, k], minlength=len(uniq)) / cnt)[codes]
    return out.reshape(a.shape)


def design(d, tau, model, tau_u=None):
    e = np.exp(-d.dt1.to_numpy() / tau)
    eu = e if tau_u is None else np.exp(-d.dt1.to_numpy() / tau_u)
    R, U = d.R.to_numpy(), d.U.to_numpy()
    cols = [R * e, U * eu]
    if model in ("exp+resp", "exp+resp+2back", "exp+resp+2back+drift"):
        cols.append(d.resp_c.to_numpy() * e)
    if model in ("exp+resp+2back", "exp+resp+2back+drift"):
        cols.append(d.R2.to_numpy() * np.exp(-d.dt2.to_numpy() / tau))
    if model == "exp+resp+2back+drift":
        cols.append(d.trial.to_numpy(float))
    return np.column_stack(cols)


def linear_design(d):
    R, l = d.R.to_numpy(), np.log(d.dt1.to_numpy())
    return np.column_stack([R, l, R * l])


MODELS = ["exp", "exp_sepTau", "exp+resp", "exp+resp+2back", "exp+resp+2back+drift"]


def fit(d, model, groups=None):
    """Within site-session least squares; tau(s) by grid. Returns dict with coef, tau, fitted, sse."""
    groups = d.ss.to_numpy() if groups is None else groups
    y = demean(d.pre.to_numpy(), groups)
    best = None
    if model == "linear":
        X = demean(linear_design(d), groups)
        b = np.linalg.lstsq(X, y, rcond=None)[0]
        return dict(coef=b, tau=np.nan, tau_u=np.nan, sse=float(((y - X @ b) ** 2).sum()))
    grid = [(t, None) for t in TAUS] if model != "exp_sepTau" else [(a, b) for a in TAUS2 for b in TAUS2]
    base = "exp" if model == "exp_sepTau" else model
    for tau, tau_u in grid:
        X = demean(design(d, tau, base, tau_u), groups)
        b = np.linalg.lstsq(X, y, rcond=None)[0]
        sse = float(((y - X @ b) ** 2).sum())
        if best is None or sse < best["sse"]:
            best = dict(coef=b, tau=tau, tau_u=tau if tau_u is None else tau_u, sse=sse)
    return best


def predict(d, model, f, groups=None):
    """Fitted tail (within site-session, i.e. demeaned) for the rows of d."""
    groups = d.ss.to_numpy() if groups is None else groups
    if model == "linear":
        X = linear_design(d)
    else:
        base = "exp" if model == "exp_sepTau" else model
        X = design(d, f["tau"], base, f["tau_u"] if model == "exp_sepTau" else None)
    return demean(X, groups) @ f["coef"]


def cv_r2(dm, model):
    """Leave-one-session-out R2 of the within-site-session pre-cue level."""
    sessions = dm.session.unique()
    num = den = 0.0
    for s in sessions:
        tr, te = dm[dm.session != s], dm[dm.session == s]
        y = demean(te.pre.to_numpy(), te.ss.to_numpy())
        den += (y ** 2).sum()
        if model == "intercepts":
            num += (y ** 2).sum()
            continue
        f = fit(tr, model)
        num += ((y - predict(te, model, f)) ** 2).sum()
    return 1 - num / den


def detrend(x):
    return x - pd.Series(x).rolling(DETREND_WIN, center=True, min_periods=10).median().to_numpy()


def rt_coupling(dm, series):
    """M-12 statistic: per site-session detrended Spearman of a series with log RT."""
    out = []
    for ss, g in dm.groupby("ss"):
        g = g.sort_values("trial")
        a, b = detrend(g[series].to_numpy(float)), detrend(g.log_rt.to_numpy(float))
        ok = np.isfinite(a) & np.isfinite(b)
        if ok.sum() >= 30:
            out.append(spearmanr(a[ok], b[ok])[0])
    return np.mean(out) if out else np.nan, len(out)


def wil(x):
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    return wilcoxon(x).pvalue if len(x) >= 2 and np.any(x != 0) else np.nan


# --------------------------------------------------------------------------------------
def main():
    os.makedirs(OUT, exist_ok=True)
    d, counts = load()
    for reg in REGIONS:
        x = d[d.region == reg]
        counts.loc[len(counts)] = dict(step=f"  {REGIONS[reg]}: site-trials / site-sessions / mice",
                                       n=f"{len(x)} / {x.ss.nunique()} / {x.subject.nunique()}")
    counts.loc[len(counts)] = dict(step="  previous outcome response missing (set to the outcome mean)",
                                   n=int(d.resp1_size.isna().sum()))
    counts.to_csv(f"{OUT}/counts.csv", index=False)
    print(counts.to_string(index=False))

    # ---- 1. raw
    d["tbin"] = pd.cut(d.dt1, BINS)
    mm = (d.groupby(["region", "R", "tbin", "subject"], observed=True)
          .agg(pre=("pre", "mean"), log_rt=("log_rt", "mean"), n=("pre", "size")).reset_index())
    mm = mm[mm.n >= MIN_BIN]
    raw = (mm.groupby(["region", "R", "tbin"], observed=True)
           .agg(mean=("pre", "mean"), sem=("pre", "sem"), mice=("subject", "nunique"), trials=("n", "sum"),
                log_rt=("log_rt", "mean")).reset_index())
    piv = mm.pivot_table(index=["region", "tbin", "subject"], columns="R", values="pre", observed=True).dropna()
    piv["diff"] = piv[1.0] - piv[0.0]
    diff = (piv.groupby(["region", "tbin"], observed=True)["diff"]
            .agg(mean="mean", sem="sem", mice="size", mice_positive=lambda v: int((v > 0).sum()),
                 p_wilcoxon=wil).reset_index())
    raw.to_csv(f"{OUT}/1_raw_bins.csv", index=False)
    diff.to_csv(f"{OUT}/1_raw_rewarded_minus_unrewarded.csv", index=False)
    pd.set_option("display.width", 220)
    print("\n== 1. rewarded - unrewarded pre-cue level by time since outcome ==")
    print(diff.to_string(index=False))

    # ---- 2-3. model per mouse
    fits, cvs, preds = [], [], []
    for reg in REGIONS:
        for subj, dm in d[d.region == reg].groupby("subject"):
            dm = dm.copy()
            for model in ["linear"] + MODELS:
                f = fit(dm, model)
                row = dict(region=reg, subject=subj, model=model, tau=f["tau"], tau_u=f["tau_u"],
                           n=len(dm), sessions=dm.session.nunique())
                names = (["R", "logdt", "R_x_logdt"] if model == "linear" else
                         ["a_R", "a_U", "g_resp", "a_2back", "drift"])
                for k, v in zip(names, f["coef"]):
                    row[k] = v
                y = demean(dm.pre.to_numpy(), dm.ss.to_numpy())
                row["r2_in"] = 1 - f["sse"] / (y ** 2).sum()
                if "a_2back" in row:
                    # a_2back alone is unstable when tau is short (exp(-dt2/tau) ~ 0); report the
                    # two-back reward's contribution at the median dt2 instead (z)
                    med2 = np.median(dm.dt2[np.isfinite(dm.dt2)])
                    row["c_2back"] = row["a_2back"] * np.exp(-med2 / f["tau"])
                    row["dt2_median"] = med2
                    # rewarded tail at the median dt1, same units
                    e1 = np.exp(-np.median(dm.dt1) / f["tau"])
                    row["c_R"] = row["a_R"] * e1
                    row["c_U"] = row["a_U"] * e1
                    # tail change per SD of the previous outcome response, at the median dt1
                    row["c_resp"] = row["g_resp"] * e1 * dm.resp_c.std()
                fits.append(row)
                dm[f"fit_{model}"] = predict(dm, model, f)
            for model in ["intercepts", "linear", "exp", "exp+resp", "exp+resp+2back"]:
                cvs.append(dict(region=reg, subject=subj, model=model, cv_r2=cv_r2(dm, model)))
            preds.append(dm)
            print(reg, subj, "done")
    fits = pd.DataFrame(fits)
    cvs = pd.DataFrame(cvs)
    P = pd.concat(preds)
    fits.to_csv(f"{OUT}/2_fits_per_mouse.csv", index=False)
    cvs.to_csv(f"{OUT}/3_cv_r2_per_mouse.csv", index=False)

    # summaries
    def summ(df, cols, by=("region", "model")):
        rows = []
        for key, g in df.groupby(list(by)):
            r = dict(zip(by, key))
            r["mice"] = len(g)
            for c in cols:
                v = g[c].to_numpy(float)
                if np.all(np.isnan(v)):
                    continue
                r[f"{c}_median"] = np.nanmedian(v)
                r[f"{c}_mice_pos"] = int((v > 0).sum())
                if c not in ("tau", "tau_u", "r2_in"):
                    r[f"{c}_p"] = wil(v)
            rows.append(r)
        return pd.DataFrame(rows)

    fs = summ(fits, ["tau", "tau_u", "a_R", "a_U", "g_resp", "a_2back", "c_R", "c_U", "c_resp", "c_2back", "dt2_median",
                     "drift", "r2_in"])
    fs.to_csv(f"{OUT}/2_fits_summary.csv", index=False)
    print("\n== 2. fits (median over mice) ==")
    print(fs.round(4).to_string(index=False))
    cw = cvs.pivot_table(index=["region", "subject"], columns="model", values="cv_r2").reset_index()
    cvsum = []
    for reg, g in cw.groupby("region"):
        for m in ["linear", "exp", "exp+resp", "exp+resp+2back"]:
            cvsum.append(dict(region=reg, model=m, cv_r2_median=g[m].median(),
                              vs_intercepts_mice_better=int((g[m] > g["intercepts"]).sum()),
                              vs_linear_mice_better=int((g[m] > g["linear"]).sum()) if m != "linear" else np.nan,
                              p_vs_linear=wil(g[m] - g["linear"]) if m != "linear" else np.nan,
                              mice=len(g)))
    cvsum = pd.DataFrame(cvsum)
    cvsum.to_csv(f"{OUT}/3_cv_r2_summary.csv", index=False)
    print("\n== 3e. leave-one-session-out R2 ==")
    print(cvsum.round(4).to_string(index=False))

    # residuals by bin
    P["resid"] = demean(P.pre.to_numpy(), P.ss.to_numpy()) - P["fit_exp+resp"]
    P["pre_dm"] = demean(P.pre.to_numpy(), P.ss.to_numpy())
    rb = (P.groupby(["region", "R", "tbin", "subject"], observed=True)
          .agg(resid=("resid", "mean"), pre_dm=("pre_dm", "mean"), fit=("fit_exp+resp", "mean"),
               fit_lin=("fit_linear", "mean"), n=("pre", "size")).reset_index())
    rb = rb[rb.n >= MIN_BIN]
    rbs = (rb.groupby(["region", "R", "tbin"], observed=True)
           .agg(pre_dm=("pre_dm", "mean"), fit=("fit", "mean"), fit_linear=("fit_lin", "mean"),
                resid=("resid", "mean"), resid_sem=("resid", "sem"), mice=("subject", "nunique"),
                resid_p=("resid", wil)).reset_index())
    rbs.to_csv(f"{OUT}/3_residuals_by_bin.csv", index=False)
    print("\n== 3b. residuals of exp+resp by bin (should be ~0) ==")
    print(rbs.round(3).to_string(index=False))

    # ---- 4. RT
    rt = []
    for (reg, subj), g in P.groupby(["region", "subject"]):
        for name, series in [("pre-cue level", "pre_dm"), ("minus linear step model", "res_linear"),
                             ("minus exp tail", "res_exp"), ("minus exp tail + response size", "res_exp+resp"),
                             ("minus exp + response + 2-back", "res_exp+resp+2back"),
                             ("fitted tail (exp + response)", "fit_exp+resp")]:
            if series.startswith("res_"):
                m = series[4:]
                g = g.assign(**{series: g.pre_dm - g[f"fit_{m}"]})
            r, n = rt_coupling(g, series)
            rt.append(dict(region=reg, subject=subj, series=name, r=r, site_sessions=n))
    rt = pd.DataFrame(rt)
    rt.to_csv(f"{OUT}/4_rt_coupling_per_mouse.csv", index=False)
    order = rt.series.unique()
    rts = (rt.groupby(["region", "series"], sort=False)
           .agg(mean_r=("r", "mean"), mice=("r", "size"), mice_negative=("r", lambda v: int((v < 0).sum())),
                p=("r", wil), site_sessions=("site_sessions", "sum")).reset_index())
    rts.to_csv(f"{OUT}/4_rt_coupling_summary.csv", index=False)
    print("\n== 4. detrended Spearman with log lick RT, mouse means ==")
    print(rts.round(4).to_string(index=False))

    figures(raw, diff, fits, cvs, rbs, rt, order)


# --------------------------------------------------------------------------------------
def logx(a):
    """Log time axis with plain second labels."""
    a.set_xscale("log")
    a.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    a.set_xticks([5, 7, 10, 15, 20, 30, 50])
    a.set_xticklabels([5, 7, 10, 15, 20, 30, 50])


SHORT = {"pre-cue level": "pre-cue\nlevel", "minus linear step model": "− linear\nstep model",
         "minus exp tail": "− exp\ntail", "minus exp tail + response size": "− exp tail\n+ response",
         "minus exp + response + 2-back": "− exp + resp\n+ 2-back", "fitted tail (exp + response)": "fitted tail\nitself"}


def figures(raw, diff, fits, cvs, rbs, rt, order):
    mid = lambda iv: np.sqrt(iv.left * iv.right)  # noqa: E731
    # Fig 1: raw
    fig, ax = plt.subplots(3, 2, figsize=(8.5, 8), sharex=True)
    for j, reg in enumerate(REGIONS):
        for i, var in enumerate(["mean", "log_rt"]):
            a = ax[i, j]
            for R, c, lab in [(1.0, REW, "previous rewarded"), (0.0, UNR, "previous unrewarded")]:
                s = raw[(raw.region == reg) & (raw.R == R)]
                x = [mid(v) for v in s.tbin]
                if var == "mean":
                    a.errorbar(x, s["mean"], s["sem"], color=c, marker="o", capsize=2, label=lab)
                else:
                    a.plot(x, s["log_rt"], color=c, marker="o", label=lab)
            a.set_title(f"{REGIONS[reg]}: " + ("pre-cue level, z (−1–0 s)" if var == "mean" else
                                               "log lick RT (mean over mice)"), fontsize=8)
        a = ax[2, j]
        s = diff[diff.region == reg]
        x = [mid(v) for v in s.tbin]
        a.errorbar(x, s["mean"], s["sem"], color=COL[reg], marker="o", capsize=2)
        a.axhline(0, color="k", lw=0.5)
        for xi, (_, r) in zip(x, s.iterrows()):
            star = "***" if r.p_wilcoxon < 0.001 else "**" if r.p_wilcoxon < 0.01 else "*" if r.p_wilcoxon < 0.05 else "n.s."
            a.text(xi, r["mean"] + r["sem"] + 0.005, f"{star}\n{r.mice_positive}/{r.mice}", ha="center", va="bottom", fontsize=6)
        a.set_ylim(top=a.get_ylim()[1] * 1.25 + 0.02)
        a.set_title(f"{REGIONS[reg]}: rewarded − unrewarded (per mouse; Wilcoxon, mice > 0)", fontsize=8)
        logx(a)
        a.set_xlabel("time from previous outcome to go cue (s)")
    ax[0, 0].legend(fontsize=7)
    fig.suptitle("1. Raw: pre-cue level by previous outcome and time since it (mean ± SEM over mice; "
                 f"a mouse counts in a bin with ≥ {MIN_BIN} trials)", fontsize=9)
    fig.tight_layout()
    fig.savefig(f"{OUT}/fig1_raw.png")
    plt.close(fig)

    # Fig 2: model fit and parameters
    fig, ax = plt.subplots(2, 3, figsize=(11, 6.5))
    for j, reg in enumerate(REGIONS):
        a = ax[j, 0]
        for R, c in [(1.0, REW), (0.0, UNR)]:
            s = rbs[(rbs.region == reg) & (rbs.R == R)]
            x = [mid(v) for v in s.tbin]
            a.plot(x, s.pre_dm, "o", color=c, label=f"data, previous {'rewarded' if R else 'unrewarded'}")
            a.plot(x, s.fit, "-", color=c, label="exp tail + response size")
            a.plot(x, s.fit_linear, ":", color=c, label="linear step model (M-12)")
        logx(a)
        a.set_title(f"{REGIONS[reg]}: data vs fit (within site-session, z)", fontsize=8)
        a.set_xlabel("time from previous outcome (s)")
        if j == 0:
            a.legend(fontsize=6)
        f = fits[(fits.region == reg)]
        a = ax[j, 1]
        e = f[f.model == "exp+resp"]
        a.scatter(np.zeros(len(e)) + np.random.default_rng(0).uniform(-.1, .1, len(e)), e.tau, color=COL[reg])
        s2 = f[f.model == "exp_sepTau"]
        a.scatter(1 + np.random.default_rng(1).uniform(-.1, .1, len(s2)), s2.tau, color=REW)
        a.scatter(2 + np.random.default_rng(2).uniform(-.1, .1, len(s2)), s2.tau_u, color=UNR)
        for (_, r1) in s2.iterrows():
            a.plot([1, 2], [r1.tau, r1.tau_u], color="0.8", lw=0.5, zorder=0)
        a.set_yscale("log")
        a.set_xticks([0, 1, 2])
        a.set_xticklabels(["shared τ", "τ rewarded\n(separate)", "τ unrewarded\n(separate)"])
        a.set_ylabel("τ (s), per mouse")
        a.set_title(f"{REGIONS[reg]}: time constant", fontsize=8)
        a = ax[j, 2]
        params = ["c_R", "c_U", "c_resp", "c_2back"]
        e = f[f.model == "exp+resp+2back"]
        for k, p in enumerate(params):
            v = e[p].to_numpy(float)
            a.scatter(k + np.random.default_rng(k).uniform(-.1, .1, len(v)), v, color=COL[reg], s=12)
            a.plot([k - .25, k + .25], [np.median(v)] * 2, color="k")
            a.text(k, np.nanmax(v), f"{(v > 0).sum()}/{len(v)}\np {wil(v):.2g}", ha="center", va="bottom", fontsize=6)
        a.axhline(0, color="k", lw=0.5)
        a.set_xticks(range(len(params)))
        a.set_xticklabels(["rewarded", "unrewarded", "+1 SD outcome\nresponse", "2-back reward\n(at median dt₂)"], fontsize=7)
        a.set_title(f"{REGIONS[reg]}: tail at the median interval, z (exp + resp + 2-back)", fontsize=8)
    fig.suptitle("2. Model: pre = b + exp(−dt/τ)·(a_R·R + a_U·U + g·response size) [+ a_2·R₋₂·exp(−dt₂/τ)], "
                 "per mouse, within site-session", fontsize=9)
    fig.tight_layout()
    fig.savefig(f"{OUT}/fig2_model.png")
    plt.close(fig)

    # Fig 3: validity
    fig, ax = plt.subplots(2, 2, figsize=(9, 6.5))
    for j, reg in enumerate(REGIONS):
        a = ax[j, 0]
        for R, c in [(1.0, REW), (0.0, UNR)]:
            s = rbs[(rbs.region == reg) & (rbs.R == R)]
            x = [mid(v) for v in s.tbin]
            a.errorbar(x, s.resid, s.resid_sem, color=c, marker="o", capsize=2,
                       label=f"previous {'rewarded' if R else 'unrewarded'}")
        a.axhline(0, color="k", lw=0.5)
        logx(a)
        a.set_title(f"{REGIONS[reg]}: residual of exp + response by time bin", fontsize=8)
        a.set_xlabel("time from previous outcome (s)")
        a.legend(fontsize=6)
        a = ax[j, 1]
        cw = cvs[cvs.region == reg].pivot(index="subject", columns="model", values="cv_r2")
        ms = ["intercepts", "linear", "exp", "exp+resp", "exp+resp+2back"]
        for _, r in cw.iterrows():
            a.plot(range(len(ms)), r[ms], color="0.75", lw=0.6)
        a.plot(range(len(ms)), cw[ms].median(), color=COL[reg], marker="o", lw=2)
        a.set_xticks(range(len(ms)))
        a.set_xticklabels(["none", "linear\nstep", "exp", "exp +\nresponse", "exp + resp\n+ 2-back"], fontsize=7)
        a.set_ylabel("held-out R² (leave one session out)")
        a.set_title(f"{REGIONS[reg]}: cross-validated fit, per mouse (grey) and median", fontsize=8)
    fig.suptitle("3. Validity: residuals should be flat in time; held-out R² compares the tail models", fontsize=9)
    fig.tight_layout()
    fig.savefig(f"{OUT}/fig3_validity.png")
    plt.close(fig)

    # Fig 4: RT
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.6), sharey=True)
    for j, reg in enumerate(REGIONS):
        a = ax[j]
        x = rt[rt.region == reg].pivot(index="subject", columns="series", values="r")[list(order)]
        for _, r in x.iterrows():
            a.plot(range(len(order)), r, color="0.8", lw=0.6)
        a.plot(range(len(order)), x.mean(), color=COL[reg], marker="o", lw=2)
        for k, c in enumerate(order):
            v = x[c].to_numpy(float)
            a.text(k, -0.47, f"{(v < 0).sum()}/{len(v)} < 0\np {wil(v):.2g}",
                   ha="center", fontsize=6)
        a.axhline(0, color="k", lw=0.5)
        a.set_xticks(range(len(order)))
        a.set_xticklabels([SHORT.get(o, o) for o in order], fontsize=7)
        a.set_title(f"{REGIONS[reg]}: detrended Spearman r with log lick RT (mouse means)", fontsize=8)
    ax[0].set_ylabel("r")
    ax[0].set_ylim(-0.5, 0.2)
    fig.suptitle("4. Result: pre-cue level vs RT before and after removing the previous outcome's tail", fontsize=9)
    fig.tight_layout()
    fig.savefig(f"{OUT}/fig4_rt.png")
    plt.close(fig)


if __name__ == "__main__":
    main()
