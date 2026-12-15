"""Consolidation checks E1 and E2 (docs/dane_consolidation.md, section 7), 2026-12-10.

E1  Where does NE's within-outcome RPE slope live: in the post-outcome level or in the pre-cue level
    that baseline subtraction puts into the response?  One fixed trial set (M-10 step 2's: site rule
    with usable bottom-camera ME, kept trials, poor_model_fit out).  For NE (PL), DA (latNAcc) and ME:
      a. raw: pre-cue level, post-outcome level and their difference by RPE tercile within outcome;
      b. RPE slopes of the pre-cue level, the raw window and the subtracted window;
      c. slopes under three baseline conventions (subtracted / raw / pre-cue level as a covariate) x
         movement covariate sets (none; ME window minus pre-cue [M-7, M-8]; ME level; ME pre-cue;
         ME level + ME pre-cue; + licks);
      d. the identity: change in a slope = - sum(gain_k x ME_k's own slope), per session, exact;
      e. matching on post-outcome ME (M-10 step 2), on pre-cue ME, and on both.
E2  M-8's reward-history kernel fit separately on rewarded and unrewarded trials.

Run from ``code/dane``:  python ../../docs/dane_ports/c1_ne_precue_check.py     (~4 min)
Output: /root/capsule/scratch/dane/consolidation/c1/
"""
from __future__ import annotations

import os
import sys
import time
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, os.getcwd())
from analysis import lick_matched_outcome as lmo            # noqa: E402
from analysis import lick_matched_outcome_step2 as s2       # noqa: E402
from analysis import reward_history_movement as m8          # noqa: E402
from shared import stats as st                              # noqa: E402
from shared import task_model as tm                         # noqa: E402
from shared.selection import session_table_from_asset       # noqa: E402

OUT = "/root/capsule/scratch/dane/consolidation/c1"
RPE = "RPE_earned"
WINDOWS = ["full_0_2", "early_0_0.5", "late_0.5_2"]
ME_WIN = {"full_0_2": "me_full", "early_0_0.5": "me_early", "late_0.5_2": "me_late"}
NUIS = {"trial_frac": ["trial_frac"], "rt+trial_frac": ["rt", "trial_frac"]}
REGIONS = ["PL", "latNAcc", "ME"]
LABEL = {"PL": "NE (PL)", "latNAcc": "DA (latNAcc)", "ME": "ME (bottom)"}
COLOR = {"PL": "#0072B2", "latNAcc": "#D55E00", "ME": "#444444"}
MIN_TRIALS = 50          # per site x session fit (M-7, M-8)
MIN_OUTCOME = 30         # per site x session x outcome kernel fit (E2)
TERMS = ["reward", "rpe_rew", "rpe_unrew"]
#: movement covariate sets; names are columns built per window in `frame`
COVSETS = {
    "none": [],
    "ME change (M-7/8)": ["me_bs"],
    "ME level": ["me_post"],
    "ME pre-cue": ["me_pre"],
    "ME level + pre-cue": ["me_post", "me_pre"],
    "licks": ["licks"],
    "ME level + pre-cue + licks": ["me_post", "me_pre", "licks"],
}
CONVENTIONS = ["subtracted", "raw", "pre-cue as covariate"]
LAGS = [f"R{k}" for k in range(1, 7)]


def fit(X, y):
    b, *_ = np.linalg.lstsq(X, y, rcond=None)
    return b


def rpe_design(g, covs):
    r = g["rewarded"].to_numpy(float)
    x = g[RPE].to_numpy(float)
    return np.c_[np.ones(len(g)), r, x * r, x * (1 - r), g[covs].to_numpy(float)]


def mouse_table(sess, keys, cols):
    """session -> site -> mouse means, then mean / Wilcoxon p / mice > 0 over mice."""
    site = sess.groupby(keys + ["subject", "site"])[cols].mean()
    mouse = site.groupby(level=keys + ["subject"]).mean()
    rows = []
    for k, g in mouse.groupby(level=keys):
        k = k if isinstance(k, tuple) else (k,)
        for c in cols:
            v = g[c].to_numpy(float)
            m, p, n = st.wilcoxon_animals(v)
            rows.append(dict(zip(keys, k), term=c, mean=m, p=p, n_mice=n,
                             n_pos=int(np.nansum(v > 0))))
    return mouse, pd.DataFrame(rows)


def frame():
    """One row per (kept signal) x trial of the fixed trial set, with the response and covariates."""
    log = []
    table = session_table_from_asset(lmo.DATA_DIR)
    keep, sites = s2.select_me(table, lmo.ME_ROOT, log=log)
    poor = lmo.poor_fit_sessions(lmo.DATA_DIR, log)
    trials, signals, _ = m8.load_s4(lmo.TABLE_DIR)          # adds trial_frac and R0..R6
    t = s2.trial_set_me(trials, signals, keep, poor, log)
    sg = signals.merge(keep, on=["ses_idx", "signal"])
    sg = sg[sg["region"].isin(REGIONS)]
    cols = ["ses_idx", "trial", "region", "site", "signal", "baseline_precue"] + WINDOWS
    d = sg[cols].merge(t, on=["ses_idx", "trial"], how="inner")
    me = d["region"] == "ME"
    d.loc[me, "site"] = d.loc[me, "subject"].astype(str) + "|" + d.loc[me, "signal"]
    d = d.rename(columns={"baseline_precue": "pre", "me_bl_precue": "me_pre"})
    need = ["pre", "me_pre", "rt", "trial_frac", RPE] + WINDOWS + list(ME_WIN.values()) + \
        [f"licks_{w}" for w in WINDOWS]
    n0 = len(d)
    d = d.dropna(subset=need).reset_index(drop=True)
    cnt = [dict(step="site x session x trial rows of the trial set", rows=n0),
           dict(step="  every response, ME and lick value finite", rows=len(d))]
    for reg in REGIONS:
        g = d[d["region"] == reg]
        cnt.append(dict(step=f"    {LABEL[reg]}", rows=len(g), sites=g["site"].nunique(),
                        sessions=g["ses_idx"].nunique(), mice=g["subject"].nunique(),
                        trials=g[["ses_idx", "trial"]].drop_duplicates().shape[0]))
    return d, t, pd.DataFrame(cnt), log


# ------------------------------------------------------------------ E1a raw
def raw_by_tercile(d):
    rows = []
    for w in ("full_0_2",):
        x = d.assign(post=d[w], bs=d[w] - d["pre"])
        g = x.groupby(["region", "subject", "site", "ses_idx", "rewarded", "rpe_bin"])[["pre", "post", "bs"]].mean()
        site = g.groupby(level=["region", "subject", "site", "rewarded", "rpe_bin"]).mean()
        mouse = site.groupby(level=["region", "subject", "rewarded", "rpe_bin"]).mean().reset_index()
        rows.append(mouse.assign(window=w))
    return pd.concat(rows, ignore_index=True)


# ------------------------------------------------------------------ E1b-d fits
def fit_all(d):
    rows, ident = [], []
    for (reg, subj, site, ses), g in d.groupby(["region", "subject", "site", "ses_idx"]):
        if len(g) < MIN_TRIALS or g["rewarded"].nunique() < 2:
            continue
        base = dict(region=reg, subject=subj, site=site, ses_idx=ses, n=len(g))
        for w in WINDOWS:
            g = g.assign(me_post=g[ME_WIN[w]], me_bs=g[ME_WIN[w]] - g["me_pre"], licks=g[f"licks_{w}"])
            post, pre = g[w].to_numpy(float), g["pre"].to_numpy(float)
            for nname, nuis in NUIS.items():
                k = dict(base, window=w, nuisance=nname)
                b = fit(rpe_design(g, nuis), pre)
                rows.append(dict(k, convention="pre-cue level", covset="none", **dict(zip(TERMS, b[1:4]))))
                for cname, covs in COVSETS.items():
                    if reg == "ME" and any(c.startswith("me_") for c in covs):
                        continue
                    X = rpe_design(g, nuis + covs)
                    for conv, y, extra in (("subtracted", post - pre, None), ("raw", post, None),
                                           ("pre-cue as covariate", post, pre)):
                        XX = X if extra is None else np.c_[X, extra]
                        b = fit(XX, y)
                        r = dict(k, convention=conv, covset=cname, **dict(zip(TERMS, b[1:4])))
                        nc = 4 + len(nuis)
                        r.update({f"gain_{c}": v for c, v in zip(covs, b[nc:nc + len(covs)])})
                        if extra is not None:
                            r["gain_pre"] = b[-1]
                        rows.append(r)
                # identity for the subtracted response: change = - sum gain_k * (ME_k's own slope)
                if reg != "ME":
                    b0 = fit(rpe_design(g, nuis), post - pre)
                    for cname in ("ME change (M-7/8)", "ME level + pre-cue"):
                        covs = COVSETS[cname]
                        b1 = fit(rpe_design(g, nuis + covs), post - pre)
                        nc = 4 + len(nuis)
                        for j, c in enumerate(covs):
                            gam = fit(rpe_design(g, nuis), g[c].to_numpy(float))
                            for ti, term in enumerate(TERMS, start=1):
                                ident.append(dict(k, covset=cname, cov=c, task_term=term, gain=b1[nc + j],
                                                  me_slope=gam[ti], product=-b1[nc + j] * gam[ti],
                                                  change=b1[ti] - b0[ti]))
    return pd.DataFrame(rows), pd.DataFrame(ident)


# ------------------------------------------------------------------ E1e matching
def matching(d, t):
    strata = {
        "ME post (M-10)": s2.qbin(t, "me_early", 5) * 10 + s2.qbin(t, "me_late", 5),
        "ME pre-cue": s2.qbin(t, "me_bl_precue", 5),
        "ME pre-cue + post": (s2.qbin(t, "me_bl_precue", 3) * 100 + s2.qbin(t, "me_early", 3) * 10
                              + s2.qbin(t, "me_late", 3)),
    }
    slopes, bal, surv = [], [], []
    for name, s in strata.items():
        tv = s2.match_on(t, np.asarray(s, dtype=np.int64))
        b = s2.balance(tv, ["me_bl_precue", "me_early", "me_late", "licks_0_2s", RPE])
        bal.append(b.groupby(["rewarded", "measure"])[["before", "after"]].mean().reset_index().assign(variant=name))
        surv.append(dict(variant=name, kept_unrew=tv.loc[~tv["rewarded"], "matched"].mean(),
                         kept_rew=tv.loc[tv["rewarded"], "matched"].mean(),
                         cells_ok=int(tv.drop_duplicates(["ses_idx", "rewarded"])["cell_ok"].sum())))
        x = d.merge(tv.loc[tv["cell_ok"], ["ses_idx", "trial", "w"]], on=["ses_idx", "trial"])
        for (reg, subj, site, ses, rew), g in x.groupby(["region", "subject", "site", "ses_idx", "rewarded"]):
            rp, w = g[RPE].to_numpy(float), g["w"].to_numpy(float)
            for yname, y in (("subtracted", g["full_0_2"] - g["pre"]), ("raw", g["full_0_2"]),
                             ("pre-cue level", g["pre"])):
                y = y.to_numpy(float)
                slopes.append(dict(variant=name, region=reg, subject=subj, site=site, ses_idx=ses,
                                   outcome="rewarded" if rew else "unrewarded", convention=yname,
                                   unmatched=lmo._slope(rp, y), matched=lmo._slope(rp, y, w)))
    return pd.DataFrame(slopes), pd.concat(bal, ignore_index=True), pd.DataFrame(surv)


# ------------------------------------------------------------------ E2 kernels by outcome
def kernels(d):
    w = "full_0_2"
    covsets = {"none": [], "ME change (M-8)": ["me_bs"], "ME change + licks (M-8)": ["me_bs", "licks"],
               "ME level + pre-cue": ["me_post", "me_pre"],
               "ME level + pre-cue + licks": ["me_post", "me_pre", "licks"]}
    d = d.dropna(subset=["R0"] + LAGS)
    d = d.assign(me_post=d[ME_WIN[w]], me_bs=d[ME_WIN[w]] - d["me_pre"], licks=d[f"licks_{w}"])
    rows = []
    for (reg, subj, site, ses), g in d.groupby(["region", "subject", "site", "ses_idx"]):
        if len(g) < MIN_TRIALS:
            continue
        for split, h in (("pooled", g), ("rewarded", g[g["R0"] > 0]), ("unrewarded", g[g["R0"] == 0])):
            if len(h) < (MIN_TRIALS if split == "pooled" else MIN_OUTCOME):
                continue
            hist = h[LAGS].to_numpy(float)
            lead = np.c_[np.ones(len(h)), h["R0"].to_numpy(float)] if split == "pooled" else np.ones((len(h), 1))
            for cname, covs in covsets.items():
                if reg == "ME" and any(c.startswith("me_") for c in covs):
                    continue
                X = np.c_[lead, hist, h[covs].to_numpy(float)]
                for conv, y, extra in (("subtracted", h[w] - h["pre"], None), ("raw", h[w], None),
                                       ("pre-cue as covariate", h[w], h["pre"])):
                    XX = X if extra is None else np.c_[X, extra.to_numpy(float)]
                    b = fit(XX, np.asarray(y, float))
                    kk = b[lead.shape[1]:lead.shape[1] + 6]
                    rows.append(dict(region=reg, subject=subj, site=site, ses_idx=ses, split=split,
                                     covset=cname, convention=conv, n=len(h), hist_sum=kk.sum(),
                                     **dict(zip(LAGS, kk))))
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ figures
def _style(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.axhline(0, color="0.6", lw=0.6)


def fig_raw(raw, path):
    fig, axes = plt.subplots(3, 3, figsize=(9.5, 8), sharex=True)
    for i, reg in enumerate(REGIONS):
        for j, (col, title) in enumerate((("pre", "pre-cue level (−1…0 s)"), ("post", "post-outcome level (0–2 s)"),
                                          ("bs", "post − pre (subtracted)"))):
            ax = axes[i, j]
            for rew, ls in ((True, "-"), (False, "--")):
                g = raw[(raw["region"] == reg) & (raw["rewarded"] == rew)]
                p = g.pivot(index="subject", columns="rpe_bin", values=col)
                m, s = p.mean(), p.std(ddof=1) / np.sqrt(len(p))
                ax.errorbar([0, 1, 2], m, s, color=COLOR[reg], ls=ls, marker="o", ms=4, capsize=2,
                            label=("rewarded" if rew else "unrewarded") + f" (n={len(p)})")
            _style(ax)
            if i == 0:
                ax.set_title(title, fontsize=10)
            if j == 0:
                ax.set_ylabel(f"{LABEL[reg]}\n" + ("SD above floor" if reg == "ME" else "z"))
            if j == 0:
                ax.legend(frameon=False, fontsize=7)
            ax.set_xticks([0, 1, 2], ["low", "mid", "high"])
    for ax in axes[-1]:
        ax.set_xlabel("RPE tercile within outcome\n(high RPE = low Q_chosen)")
    fig.suptitle("Raw: pre-cue level, post-outcome level and their difference by RPE tercile; mouse mean ± SEM",
                 fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def fig_slopes(mouse, summ, reg, nuis, path):
    covs = [c for c in COVSETS if not (reg == "ME" and "ME" in c)]
    fig, axes = plt.subplots(2, 3, figsize=(12, 6.5), sharey="row")
    for i, term in enumerate(("rpe_unrew", "rpe_rew")):
        for j, conv in enumerate(CONVENTIONS):
            ax = axes[i, j]
            for x, c in enumerate(covs):
                try:
                    v = mouse.loc[(reg, "full_0_2", nuis, conv, c), term].to_numpy(float)
                except KeyError:
                    continue
                ax.plot(np.full(len(v), x) + np.linspace(-0.15, 0.15, len(v)), v, "o", ms=3.5, color=COLOR[reg], alpha=0.5)
                ax.plot([x - 0.25, x + 0.25], [v.mean()] * 2, color="k", lw=2)
                s = summ[(summ.region == reg) & (summ.window == "full_0_2") & (summ.nuisance == nuis)
                         & (summ.convention == conv) & (summ.covset == c) & (summ.term == term)].iloc[0]
                ax.text(x, 0.99, f"{s['mean']:.2f}\np {s['p']:.3f}\n{int(s['n_pos'])}/{int(s['n_mice'])}",
                        ha="center", va="top", fontsize=6.5, transform=ax.get_xaxis_transform())
            _style(ax)
            ax.set_xticks(range(len(covs)), covs, rotation=35, ha="right", fontsize=7)
            if i == 0:
                ax.set_title(f"response: {conv}", fontsize=10)
            if j == 0:
                ax.set_ylabel(("RPE slope | unrewarded" if term == "rpe_unrew" else "RPE slope | rewarded") + "\n(per unit RPE)")
    for row in axes:                                   # headroom for the numbers above the dots
        lo, hi = row[0].get_ylim()
        row[0].set_ylim(lo, hi + 0.35 * (hi - lo))
    fig.suptitle(f"{LABEL[reg]}, 0–2 s: within-outcome RPE slope by baseline convention and movement covariate "
                 f"(nuisance: {nuis}); dots = mice, bar = mean", fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def fig_kernels(kmouse, path):
    fig, axes = plt.subplots(2, 3, figsize=(12, 6.5), sharey="row")
    covs = ["none", "ME change (M-8)", "ME change + licks (M-8)", "ME level + pre-cue", "ME level + pre-cue + licks"]
    cc = ["0.1", "#CC79A7", "#D55E00", "#56B4E9", "#009E73"]
    for i, reg in enumerate(("PL", "latNAcc")):
        for j, split in enumerate(("pooled", "rewarded", "unrewarded")):
            ax = axes[i, j]
            for c, col in zip(covs, cc):
                try:
                    g = kmouse.loc[(reg, split, "subtracted", c), LAGS]
                except KeyError:
                    continue
                m, s = g.mean(), g.std(ddof=1) / np.sqrt(len(g))
                ax.errorbar(range(1, 7), m, s, color=col, marker="o", ms=3, capsize=2, label=c)
            _style(ax)
            ax.set_title(f"{LABEL[reg]}: {split} trials", fontsize=10)
            ax.set_xlabel("reward n trials back")
            if j == 0:
                ax.set_ylabel("weight (z per reward)")
            if i == 0 and j == 0:
                ax.legend(frameon=False, fontsize=7)
    fig.suptitle("Reward-history kernel (0–2 s, subtracted response), pooled as M-8 and split by the current outcome; "
                 "mouse mean ± SEM", fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def main():
    os.makedirs(OUT, exist_ok=True)
    t0 = time.time()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        d, t, counts, log = frame()
        counts.to_csv(f"{OUT}/counts.csv", index=False)
        pd.DataFrame(log, columns=["step", "N", "mice"]).to_csv(f"{OUT}/selection_log.csv", index=False)
        print(counts.to_string(index=False))
        # equivalence of the local fit with shared.task_model.fit_rpe_terms on one site x session
        g = d[d["region"] == "PL"].groupby(["site", "ses_idx"]).head(10 ** 6)
        g = g[g["ses_idx"] == g["ses_idx"].iloc[0]]
        g = g.assign(y=g["full_0_2"] - g["pre"])
        a = tm.fit_rpe_terms(g, "y", RPE, ["rt", "trial_frac"])
        b = fit(rpe_design(g, ["rt", "trial_frac"]), g["y"].to_numpy(float))
        print("fit check vs shared.task_model.fit_rpe_terms:", float(np.abs(a[TERMS].to_numpy() - b[1:4]).max()))

        raw = raw_by_tercile(d)
        raw.to_csv(f"{OUT}/raw_by_tercile.csv", index=False)
        fig_raw(raw, f"{OUT}/c1_a_raw_by_tercile.png")

        sess, ident = fit_all(d)
        sess.to_csv(f"{OUT}/fits_sessions.csv", index=False)
        keys = ["region", "window", "nuisance", "convention", "covset"]
        gains = [c for c in sess.columns if c.startswith("gain_")]
        mouse, summ = mouse_table(sess, keys, TERMS + gains)
        summ.to_csv(f"{OUT}/slopes_summary.csv", index=False)
        mouse.reset_index().to_csv(f"{OUT}/slopes_mouse.csv", index=False)
        ident["resid"] = ident.groupby(["site", "ses_idx", "window", "nuisance", "covset", "task_term"])["product"] \
            .transform("sum") - ident["change"]
        print("identity: max |sum of products - change| over sessions:", float(ident["resid"].abs().max()))
        _, isum = mouse_table(ident, ["region", "window", "nuisance", "covset", "cov", "task_term"],
                              ["gain", "me_slope", "product", "change"])
        isum.to_csv(f"{OUT}/identity_summary.csv", index=False)
        for reg in REGIONS:
            for nn in NUIS:
                fig_slopes(mouse, summ, reg, nn, f"{OUT}/c1_c_slopes_{reg}_{nn.replace('+', '_')}.png")

        ms, bal, surv = matching(d, t)
        ms.to_csv(f"{OUT}/matching_sessions.csv", index=False)
        bal.to_csv(f"{OUT}/matching_balance.csv", index=False)
        surv.to_csv(f"{OUT}/matching_survival.csv", index=False)
        _, msum = mouse_table(ms, ["region", "outcome", "convention", "variant"], ["unmatched", "matched"])
        msum.to_csv(f"{OUT}/matching_summary.csv", index=False)

        k = kernels(d)
        k.to_csv(f"{OUT}/kernels_sessions.csv", index=False)
        kmouse, ksum = mouse_table(k, ["region", "split", "convention", "covset"], LAGS + ["hist_sum"])
        ksum.to_csv(f"{OUT}/kernels_summary.csv", index=False)
        fig_kernels(kmouse, f"{OUT}/c1_e2_kernels_by_outcome.png")
    print(f"done in {time.time() - t0:.0f} s -> {OUT}")


if __name__ == "__main__":
    main()
