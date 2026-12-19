"""Our DA and NE in the analyses of Su et al. (Nature 2026, LC-NE topography; switch, ignore and RPE tests).

Three parts, each first as the paper ran it and then with the terms the paper left out.

1. Switch versus stay at the go cue. The paper regressed LC-NE axon dF/F in PL on switch alone, in 0-0.75 s after the
   go cue (spikes: 0-0.5 s). Here, per site x session, OLS of the mean over 0-0.75 s after the go cue on: switch
   (the paper's model); + log reaction time; + expected reward and position in the session; + outcome and RPE
   (in this task the outcome arrives at the choice lick, median 0.2 s after the cue, so the window holds the
   outcome response). Same on the window minus the level 1 s before the cue. Traces aligned to the go cue by choice.
2. Before ignored go cues. The paper regressed the level 2 s before the go cue on respond versus ignore. Here the
   same per site x session on all go cues (ignored trials kept; trials with an extra reward and the next trial
   dropped), with the window 2 s and 1 s before the cue. Then, on responded trials, the pre-cue switch term of
   ``panel_switch.precue_summary`` with the previous trial ignored and log reaction time added.
3. Change in choice likelihood (the paper's Fig. 6h). DeltaL = logit P(c(t+1) = c(t)) - logit P(c(t)): the first from a
   per-session logistic regression of choice on 10 past rewarded choices and 10 past choices (the paper's choice
   model, Fig. 4c), evaluated with the history up to t; the second from the session's Q values through a per-session
   logistic fit of choice on Q_right - Q_left (the paper takes it from its fitted Q-learning model; our RL fit's
   softmax parameters are not in the stored tables). Centred per session. Per mouse, DeltaL against the outcome
   response 0-2 s (z within site x session, mean over the mouse's sites), all trials and within each outcome:
   binned curve and slope. The history half uses the earned reward by default (``DELTA_L_REWARD``): DeltaL subtracts a
   policy from model Q, and the Q values are fitted on earned reward only (review CHK3-1). This is a default pending
   Matt's decision on auto water by situation, not a settled rule; the run also writes the delivered-reward version
   (auto water counted, review H-1) to ``delta_l_*_delivered.csv`` and, per mouse, the trials whose 10-trial history
   differs between the two (``delta_l_history_diff.csv``).

Mouse is the unit; Wilcoxon over mice. Reads ``s5_rows`` and the session records; writes ``paper_panels/su_compare/``.

Run from ``code/dane``:  python -m fig.paper_2026_12.panel_su_compare
"""
from __future__ import annotations

import os
import warnings

import numpy as np
import pandas as pd
import statsmodels.api as sm

from analysis import precue_state as pcs
from fig.paper_2026_12 import common as cm
from shared import stats as st
from shared import switch as swr
from shared import trial_model as trm

PANEL = "su_compare"
REGIONS = {"latNAcc": "DA", "PL": "NE"}
LAGS = cm.lags(-2.0, 3.0)
CUE_WIN = (0.0, 0.75)          # the paper's axon window after the go cue
PRE2 = (-2.0, 0.0)             # the paper's baseline
PRE1 = (-1.0, 0.0)             # ours
MIN_TRIALS = 50
MIN_IGNORED = 5
MIN_TRACE = 3
N_HIST = 10
#: reward in DeltaL's history half: "earned" (default, the reward Q is fitted on; review CHK3-1, pending Matt) or
#: "delivered" (auto water counted, review H-1)
DELTA_L_REWARD = "earned"
N_BINS = 8
CUE_MODELS = {"switch (paper)": [], "+ reaction time": ["log_rt"],
              "+ expected reward": ["log_rt", "Q_chosen", "trial_frac"],
              "+ outcome and RPE": ["log_rt", "Q_chosen", "trial_frac", "rewarded", "RPE_earned"]}
PRE_MODELS = {"switch": [], "+ previous ignored": ["prev_ignored"],
              "+ previous ignored + reaction time": ["prev_ignored", "log_rt"]}


def _mean(M, lo, hi):
    ix = (LAGS >= lo - 1e-9) & (LAGS < hi - 1e-9)
    return cm.nanmean0(M[:, ix].T)


# ---- one table of all go cues ---------------------------------------------------------------------------------
def cue_table(recs):
    """One row per go cue x site, for the sites and sessions of stage 4 (``s5_rows``). Window means aligned to the go
    cue (cut at the next go cue), switch, ignored, previous ignored, reaction time; stage 4's trial columns merged on
    responded trials. Also the go-cue traces per site x session x choice type."""
    s5 = pd.read_parquet(os.path.join(cm.S6, "s5_rows.parquet"))
    s5 = s5[s5["region"].isin(REGIONS)]
    keep = s5.groupby(["ses_idx", "signal"]).agg(region=("region", "first"), site=("site", "first"),
                                                 subject=("subject", "first")).reset_index()
    cols = ["ses_idx", "trial", "signal", "Q_chosen", "RPE_earned", "rewarded", "trial_frac", "tail_cue",
            "full_0_2", "pre", "s5_ok"]
    s5 = s5[cols]
    rows, traces = [], []
    by_ses = {r["ses_idx"]: r for r in recs}
    for ses, g in keep.groupby("ses_idx"):
        rec = by_ses[ses]
        t = rec["trials"].sort_values("trial")
        o = pcs.trial_outcomes(t)
        cue = o["go_cue_time"].to_numpy(float)
        nxt = np.append(cue[1:], np.inf)
        ok = ~(o["outcome_unusable"] | o["after_unusable"]).to_numpy()
        rt = (t["choice_time_in_session"].to_numpy(float) - cue)
        base = pd.DataFrame(dict(ses_idx=ses, trial=o.index.to_numpy(), ignored=~o["responded"].to_numpy(),
                                 switch=o["switch"].astype("float").to_numpy(), rt=np.where(o["responded"], rt, np.nan),
                                 usable=ok))
        base["prev_ignored"] = base["ignored"].shift(1, fill_value=False).astype(float)
        base["log_rt"] = np.log(base["rt"].clip(lower=0.02))
        for _, k in g.iterrows():
            M = cm.peri(rec["z"][k["signal"]], rec, cue, nxt, LAGS)
            # level before the cue is not cut by the previous trial (as stage 4's baseline)
            x = base.assign(region=k["region"], site=k["site"], subject=str(k["subject"]), signal=k["signal"],
                            cue_075=_mean(M, *CUE_WIN), pre2=_mean(M, *PRE2), pre1=_mean(M, *PRE1))
            rows.append(x)
            sw = x["switch"].to_numpy()
            for kind, flag in (("stay", 0.0), ("switch", 1.0)):
                ix = np.flatnonzero((sw == flag) & x["usable"].to_numpy())
                if len(ix) >= MIN_TRACE:
                    traces.append(dict(region=k["region"], choice=kind, mouse=str(k["subject"]), site=k["site"],
                                       session=ses, trials=len(ix), trace=cm.nanmean0(M[ix]),
                                       n_at=np.isfinite(M[ix]).sum(0)))
            ix = np.flatnonzero(x["ignored"].to_numpy() & x["usable"].to_numpy())
            if len(ix) >= MIN_TRACE:
                for kind, sel in (("ignored", ix), ("responded", np.flatnonzero(~x["ignored"].to_numpy()
                                                                                & x["usable"].to_numpy()))):
                    traces.append(dict(region=k["region"], choice=kind, mouse=str(k["subject"]), site=k["site"],
                                       session=ses, trials=len(sel), trace=cm.nanmean0(M[sel]),
                                       n_at=np.isfinite(M[sel]).sum(0)))
    d = pd.concat(rows, ignore_index=True)
    d = d[d["usable"]].merge(s5, on=["ses_idx", "trial", "signal"], how="left")
    d["rewarded"] = d["rewarded"].astype(float)
    x = pd.DataFrame(traces)
    x = x[x.groupby(["site", "session"])["choice"].transform(
        lambda v: v.isin(["stay", "switch"]).sum() == 2 or v.isin(["ignored", "responded"]).sum() == 2)]
    tr, _ = cm.trace_rows(x.to_dict("records"), ["region", "choice"], LAGS)
    return d, tr


def _ols(g, y, terms):
    X = np.column_stack([np.ones(len(g))] + [g[c].to_numpy(float) for c in terms])
    b = np.linalg.lstsq(X, g[y].to_numpy(float), rcond=None)[0]
    return dict(zip(terms, b[1:]))


# ---- 1. switch at the go cue ----------------------------------------------------------------------------------
def cue_switch(d):
    x = d[~d["ignored"]].dropna(subset=["switch", "cue_075", "pre1", "log_rt", "Q_chosen", "trial_frac",
                                        "RPE_earned"]).copy()
    x["cue_change"] = x["cue_075"] - x["pre1"]
    out = []
    for (reg, subj, site, ses), g in x.groupby(["region", "subject", "site", "ses_idx"]):
        if len(g) < MIN_TRIALS or g["switch"].sum() < 5:
            continue
        for y in ("cue_075", "cue_change"):
            for name, extra in CUE_MODELS.items():
                b = _ols(g, y, ["switch"] + extra)
                out.append(dict(region=reg, subject=subj, site=site, ses_idx=ses, response=y, model=name,
                                switch=b["switch"]))
    f = pd.DataFrame(out)
    rt = x.groupby(["region", "subject", "site", "ses_idx", "switch"])["rt"].median().unstack("switch")
    rt = (rt[1.0] - rt[0.0]).rename("rt_switch_minus_stay").reset_index()
    rt["response"], rt["model"] = "reaction time (s)", "median, switch minus stay"
    return f, rt


# ---- 2. before ignored go cues ---------------------------------------------------------------------------------
def ignore_fits(d):
    out = []
    for (reg, subj, site, ses), g in d.dropna(subset=["pre2", "pre1"]).groupby(["region", "subject", "site", "ses_idx"]):
        if len(g) < MIN_TRIALS or g["ignored"].sum() < MIN_IGNORED:
            continue
        g = g.assign(ign=g["ignored"].astype(float))
        r = dict(region=reg, subject=subj, site=site, ses_idx=ses, n_ignored=int(g["ignored"].sum()))
        r["ignore_pre2"] = _ols(g, "pre2", ["ign"])["ign"]
        r["ignore_pre1"] = _ols(g, "pre1", ["ign"])["ign"]
        out.append(r)
    return pd.DataFrame(out)


def precue_switch(d):
    x = d[~d["ignored"] & (d["s5_ok"] == True)].dropna(  # noqa: E712  (merged column is object)
        subset=["pre", "Q_chosen", "trial_frac", "tail_cue", "switch", "log_rt"])
    out = []
    for (reg, subj, site, ses), g in x.groupby(["region", "subject", "site", "ses_idx"]):
        if len(g) < MIN_TRIALS:
            continue
        for name, extra in PRE_MODELS.items():
            b = _ols(g, "pre", ["Q_chosen", "trial_frac", "tail_cue", "switch"] + extra)
            out.append(dict(region=reg, subject=subj, site=site, ses_idx=ses, model=name, switch=b["switch"]))
    return pd.DataFrame(out)


# ---- 3. change in choice likelihood ---------------------------------------------------------------------------
def _history(c, r, n=N_HIST):
    """Rows t: [R(t-i) * C(t-i), C(t-i)] for i = 1..n, C = +1 right / -1 left (zero before the session)."""
    C = 2 * c - 1
    RC = r * C
    cols = []
    for v in (RC, C):
        for i in range(1, n + 1):
            cols.append(np.concatenate([np.zeros(i), v[:-i]]) if i < len(v) else np.zeros(len(v)))
    return np.column_stack(cols)


def _logit(p):
    p = np.clip(p, 1e-4, 1 - 1e-4)
    return np.log(p / (1 - p))


def delta_l(recs, reward: str = DELTA_L_REWARD):
    """Per responded trial t of each session: DeltaL (centred per session), the trial key and ``hist_differs`` (a
    responded trial among the 10 before t, or t itself, whose earned and delivered reward differ, i.e. responded auto
    water). ``reward``: "earned" (default; the reward the model's Q is fitted on, review CHK3-1, pending Matt) or
    "delivered" (water delivered, auto water counted, review H-1)."""
    if reward not in ("earned", "delivered"):
        raise ValueError(f"reward must be 'earned' or 'delivered', not {reward!r}")
    out = []
    for rec in recs:
        t = rec["trials"].sort_values("trial")
        o = pcs.trial_outcomes(t)
        o = o.assign(earned=swr.earned_reward(t))
        resp = o[o["responded"]]
        if len(resp) < 100:
            continue
        c = resp["choice"].to_numpy(float)
        r = resp["rewarded" if reward == "delivered" else "earned"].to_numpy(float)
        dif = (resp["rewarded"] != resp["earned"]).to_numpy(float)
        # trial t's history up to t (used for t+1): any differing reward among t-N_HIST+1 .. t
        hist_dif = pd.Series(dif).rolling(N_HIST, min_periods=1).max().to_numpy() > 0
        q = t.set_index("trial").loc[resp.index, ["Q_right", "Q_left"]]
        dq = (q["Q_right"] - q["Q_left"]).to_numpy(float)
        # history model: P(c(t) = right | history up to t-1), and with t's outcome for t+1
        H = _history(np.append(c, 0.0), np.append(r, 0.0))     # one extra row: history up to the last trial
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            try:
                fh = sm.Logit(c, sm.add_constant(H[:-1])).fit(disp=0, maxiter=200)
                fq = sm.Logit(c, sm.add_constant(dq)).fit(disp=0, maxiter=200)
            except Exception:
                continue
        p_next_right = fh.predict(sm.add_constant(H, has_constant="add"))[1:]   # P(c(t+1) = right | up to t)
        p_now_right = fq.predict(sm.add_constant(dq))                            # policy before t's outcome
        same_next = np.where(c == 1, p_next_right, 1 - p_next_right)
        same_now = np.where(c == 1, p_now_right, 1 - p_now_right)
        dl = _logit(same_next) - _logit(same_now)
        dl = dl[:-1]                                                             # last trial has no t+1
        out.append(pd.DataFrame(dict(ses_idx=rec["ses_idx"], trial=resp.index.to_numpy()[:-1],
                                     delta_l=dl - dl.mean(), hist_differs=hist_dif[:-1])))
    return pd.concat(out, ignore_index=True)


def delta_l_fits(d, dl):
    x = d[~d["ignored"]].dropna(subset=["full_0_2"]).copy()
    x["resp"] = x.groupby(["site", "ses_idx"])["full_0_2"].transform(lambda v: (v - v.mean()) / v.std(ddof=0))
    x = x.groupby(["region", "subject", "ses_idx", "trial", "rewarded"], as_index=False)["resp"].mean()
    x = x.merge(dl[["ses_idx", "trial", "delta_l"]], on=["ses_idx", "trial"], how="inner")
    curves, slopes = [], []
    for (reg, subj), g in x.groupby(["region", "subject"]):
        for oc, gg in (("all", g), ("rewarded", g[g["rewarded"] == 1]), ("unrewarded", g[g["rewarded"] == 0])):
            if len(gg) < 100:
                continue
            b = np.polyfit(gg["resp"], gg["delta_l"], 1)[0]
            slopes.append(dict(region=reg, signal=REGIONS[reg], mouse=subj, outcome=oc, slope=b, trials=len(gg)))
            q = pd.qcut(gg["resp"], N_BINS, labels=False, duplicates="drop")
            m = gg.groupby(q)[["resp", "delta_l"]].mean().reset_index(names="bin")
            curves.append(m.assign(region=reg, signal=REGIONS[reg], mouse=subj, outcome=oc))
    return pd.concat(curves, ignore_index=True), pd.DataFrame(slopes)


# ---- summaries ---------------------------------------------------------------------------------------------------
def _summ(f, keys, col):
    s = trm.summarise(f, keys, [col])
    return s["summary"], s["mouse"]


def main():
    recs = cm.records()
    d, tr = cue_table(recs)
    out = cm.out_dir(PANEL)
    tr.to_parquet(os.path.join(out, "cue_traces.parquet"), index=False)

    f1, rt = cue_switch(d)
    s1, m1 = _summ(f1, ["region", "response", "model"], "switch")
    s_rt, m_rt = _summ(rt, ["region", "response", "model"], "rt_switch_minus_stay")
    f2 = ignore_fits(d)
    s2, m2 = _summ(f2.melt(id_vars=["region", "subject", "site", "ses_idx", "n_ignored"], var_name="window",
                           value_name="ignored"), ["region", "window"], "ignored")
    f3 = precue_switch(d)
    s3, m3 = _summ(f3, ["region", "model"], "switch")
    dlv = {}
    for rw in ("earned", "delivered"):
        dl = delta_l(recs, rw)
        curves, slopes = delta_l_fits(d, dl)
        s4 = []
        for k, g in slopes.groupby(["region", "signal", "outcome"]):
            mean, p, n = st.wilcoxon_animals(g["slope"].to_numpy())
            s4.append(dict(zip(["region", "signal", "outcome"], k), mean=mean, p=p, n_mice=n,
                           n_pos=int((g["slope"] > 0).sum())))
        dlv[rw] = (dl, curves, slopes, pd.DataFrame(s4))
    # trials whose DeltaL history differs between earned and delivered reward, per mouse (on the fitted rows)
    x = d[~d["ignored"]].dropna(subset=["full_0_2"])[["region", "subject", "ses_idx", "trial"]].drop_duplicates(
        ["region", "subject", "ses_idx", "trial"])
    x = x.merge(dlv["earned"][0][["ses_idx", "trial", "hist_differs"]], on=["ses_idx", "trial"], how="inner")
    hdiff = x.groupby(["region", "subject"]).agg(trials=("trial", "size"),
                                                 history_differs=("hist_differs", "sum")).reset_index()
    hdiff.to_csv(os.path.join(out, "delta_l_history_diff.csv"), index=False)
    dl, curves, slopes, s4 = dlv[DELTA_L_REWARD]
    other = "delivered" if DELTA_L_REWARD == "earned" else "earned"
    _, c_o, sl_o, s4_o = dlv[other]
    c_o.to_csv(os.path.join(out, f"delta_l_curves_{other}.csv"), index=False)
    sl_o.to_csv(os.path.join(out, f"delta_l_slopes_{other}.csv"), index=False)
    s4_o.to_csv(os.path.join(out, f"delta_l_summary_{other}.csv"), index=False)

    m1.to_csv(os.path.join(out, "cue_switch_mouse.csv"), index=False)
    s1.to_csv(os.path.join(out, "cue_switch_summary.csv"), index=False)
    m_rt.to_csv(os.path.join(out, "rt_mouse.csv"), index=False)
    s_rt.to_csv(os.path.join(out, "rt_summary.csv"), index=False)
    m2.to_csv(os.path.join(out, "ignore_mouse.csv"), index=False)
    s2.to_csv(os.path.join(out, "ignore_summary.csv"), index=False)
    m3.to_csv(os.path.join(out, "precue_switch_mouse.csv"), index=False)
    s3.to_csv(os.path.join(out, "precue_switch_summary.csv"), index=False)
    curves.to_csv(os.path.join(out, "delta_l_curves.csv"), index=False)
    slopes.to_csv(os.path.join(out, "delta_l_slopes.csv"), index=False)
    s4.to_csv(os.path.join(out, "delta_l_summary.csv"), index=False)
    counts = d.groupby("region").agg(mice=("subject", "nunique"), sites=("site", "nunique"),
                                     sessions=("ses_idx", "nunique"), go_cues=("trial", "size"),
                                     ignored=("ignored", "sum"))
    counts.to_csv(os.path.join(out, "counts.csv"))
    cols = ["term", "mean", "p", "n_mice", "n_pos"]
    with pd.option_context("display.width", 220, "display.max_rows", 200, "display.float_format", "{:.3f}".format):
        print(counts)
        print(s1[["region", "response", "model"] + cols].to_string(index=False))
        print(s_rt[["region"] + cols].to_string(index=False))
        print(s2[["region", "window"] + cols].to_string(index=False))
        print(f2.groupby("region").subject.nunique(), f2.groupby("region").n_ignored.median())
        print(s3[["region", "model"] + cols].to_string(index=False))
        print(s4.to_string(index=False))


if __name__ == "__main__":
    main()
