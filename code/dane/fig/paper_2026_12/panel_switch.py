"""Switch against stay: does switching sides change the RPE results, and does DA or NE predict the next switch?

Question
    Mice switch spouts on about 9 % of trials, almost always onto the side the model values low, so within rewarded
    trials a switch goes with a large RPE (r 0.54). Two questions:
    1. Switch on this trial. Do the RPE slopes of the outcome response (stage 4's trial model, Figs 6 and 7) and the
       slope of the level before the go cue on expected reward (Fig 5d) survive a switch term, and is there a switch
       effect beyond them?
    2. Switch on the next trial. Does the outcome response predict whether the mouse switches next, beyond the
       outcome, the expected reward and the recent rewards?

Inputs
    Stage 6 section 5 rows (``reorg/precue_state/s5_rows.parquet``: stage 4's trial set with the window responses,
    motion energy and lick counts, and stage 6's past-reward prediction ``tail_cue``) and M-9's session records (all
    trials of a session, for the choices of trials outside the trial set).
Switch
    ``precue_state.trial_outcomes``' rule: a responded trial's choice differs from the last responded trial's choice
    (no-response trials are skipped). ``switch_next``: the switch value of the next responded trial.

1. Switch on this trial (DA lateral NAc and NE PL)
    Outcome response, per site and session (``shared.trial_model.fit_sessions``, stage 4's model and gates:
    50 trials, trial position as nuisance), windows 0-2, 0-0.5 and 0.5-2 s after the outcome, as recorded (``post``)
    and minus the level before the go cue (``change``). Covariate sets:
        none                      reward + RPE within rewarded + RPE within unrewarded + position
        switch                    + switch
        switch by outcome         + switch + switch x reward
        movement                  + motion energy after and before, licks in the window (stage 4's movement set)
        movement + switch by outcome
    Level before the go cue, per site and session (Fig 5d's regression, section 5 rows ``s5_ok``):
    level ~ expected reward + position, + switch, + past-reward prediction, + both.
    Every set of a window is fitted on the same sites and sessions: those with ``MIN_SWITCH`` or more switch
    trials, ``MIN_SWITCH_OUTCOME`` in each outcome (a site and session without switches would give the switch term
    a value of 0). Session -> site -> mouse; Wilcoxon over mice.
2. Switch on the next trial
    Per mouse a logistic regression within rewarded and within unrewarded trials:
        switch next ~ expected reward + rewards 1 and 2 trials back + position + response [+ movement]
    ``response`` is the 0-2 s (and 0-0.5, 0.5-2 s) response as recorded, z-scored within site and session, then
    averaged over a mouse's sites on the same trial (one row per trial). ``movement`` = motion energy after and
    before and licks in the same window. The response coefficient is the change in log-odds of switching per SD of
    response; Wilcoxon over mice. A mouse needs ``MIN_NEXT_SWITCH`` switches after that outcome.

Outputs (``scratch/dane/paper_panels/switch/``)
    ``outcome_fits.parquet`` (per site and session), ``outcome_summary.csv``, ``precue_summary.csv``,
    ``next_mouse.csv``, ``next_summary.csv``, ``counts.csv``.

Run from ``code/dane``:  python -m fig.paper_2026_12.panel_switch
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
from shared import trial_model as trm

PANEL = "switch"
REGIONS = {"latNAcc": "DA", "PL": "NE"}
WINDOWS = ("full_0_2", "early_0_0.5", "late_0.5_2")
CONVENTIONS = ("post", "change")
MIN_TRIALS = 50                # stage 4's gate per site and session
MIN_SWITCH = 5                 # switch trials of a site and session for the switch sets
MIN_SWITCH_OUTCOME = 2         # ... in each outcome, for the switch x reward term
MIN_NEXT_SWITCH = 15           # switches after the outcome, per mouse, for the next-switch model
MOVE = ["me_post", "me_pre", "licks"]
COVSETS = {"none": [], "switch": ["switch"], "switch by outcome": ["switch", "switch_x_reward"],
           "movement": MOVE, "movement + switch by outcome": MOVE + ["switch", "switch_x_reward"]}
PRECUE_SETS = {"none": [], "switch": ["switch"], "past rewards": ["tail_cue"],
               "past rewards + switch": ["tail_cue", "switch"]}


# ---- rows ----------------------------------------------------------------------------------------------------
def switch_table(recs):
    """Per session and trial: ``switch`` (against the last responded trial), ``switch_next`` (the next responded
    trial's switch) and ``prev_rewarded`` (the last responded trial's earned reward)."""
    out = []
    for r in recs:
        o = pcs.trial_outcomes(r["trials"])
        resp = o[o["responded"]]
        nxt = resp["switch"].shift(-1)
        prev_rew = resp["rewarded"].shift(1)
        x = pd.DataFrame(dict(ses_idx=r["ses_idx"], trial=o.index.to_numpy(), switch=o["switch"].astype("float")))
        x["switch_next"] = x["trial"].map(nxt.astype("float"))
        x["prev_rewarded"] = x["trial"].map(prev_rew.astype("float"))
        out.append(x)
    return pd.concat(out, ignore_index=True)


def rows(recs):
    d = pd.read_parquet(os.path.join(cm.S6, "s5_rows.parquet"))
    d = d[d["region"].isin(REGIONS)].copy()
    counts = [cm._count("stage 4 trial set (stage 6 section 5 rows, unfiltered), DA and NE", d)]
    d = d.merge(switch_table(recs), on=["ses_idx", "trial"], how="left")
    d = d[d["switch"].notna()].copy()
    counts.append(cm._count("with a switch value (not the first response of the session)", d))
    d["subject"] = d["subject"].astype(str)
    d["rewarded"] = d["rewarded"].astype(bool)
    d["switch_x_reward"] = d["switch"] * d["rewarded"]
    return d, pd.concat(counts, ignore_index=True)


def _with_window(d, w):
    return d.assign(me_post=d[f"me_{w}"], me_pre=d["me_pre"], licks=d[f"licks_{w}"])


def _switch_cells(d):
    """Site x session cells with enough switches for the switch sets."""
    g = d.groupby(["site", "ses_idx"])
    n = g["switch"].sum()
    n_rew = d[d["rewarded"]].groupby(["site", "ses_idx"])["switch"].sum().reindex(n.index, fill_value=0)
    n_unr = d[~d["rewarded"]].groupby(["site", "ses_idx"])["switch"].sum().reindex(n.index, fill_value=0)
    ok = (n >= MIN_SWITCH) & (n_rew >= MIN_SWITCH_OUTCOME) & (n_unr >= MIN_SWITCH_OUTCOME)
    return set(ok[ok].index)


# ---- 1. switch on this trial ---------------------------------------------------------------------------------
def outcome_fits(d):
    model = trm.Model(expectation="RPE_earned")
    out = []
    for w in WINDOWS:
        dw = _with_window(d, w).dropna(subset=[w, "pre", "RPE_earned", "trial_frac"] + MOVE)
        for name, covs in COVSETS.items():
            f = trm.fit_sessions(dw, [w], model, ["trial_frac"], covs, pre="pre", conventions=CONVENTIONS,
                                 min_trials=MIN_TRIALS, min_per_outcome=1)
            out.append(f.assign(window=w, covset=name))
    return pd.concat(out, ignore_index=True)


def outcome_summary(f):
    cols = [c for c in ("reward", "rpe_rew", "rpe_unrew", "switch", "switch_x_reward") if c in f]
    r = trm.summarise(f, ["region", "window", "convention", "covset"], cols)
    s = r["summary"]
    return s[s["n_mice"] > 0]


def precue_summary(d):
    x = d[d["s5_ok"]].dropna(subset=["pre", "Q_chosen", "trial_frac", "tail_cue"])
    rows_ = []
    for (reg, subj, site, ses), g in x.groupby(["region", "subject", "site", "ses_idx"]):
        if len(g) < MIN_TRIALS:
            continue
        y = g["pre"].to_numpy(float)
        for name, covs in PRECUE_SETS.items():
            X = np.column_stack([np.ones(len(g)), g["Q_chosen"], g["trial_frac"]] + [g[c] for c in covs])
            b = np.linalg.lstsq(X, y, rcond=None)[0]
            r = dict(region=reg, subject=subj, site=site, ses_idx=ses, covset=name, expected_reward=b[1])
            if "switch" in covs:
                r["switch"] = b[3 + covs.index("switch")]
            rows_.append(r)
    f = pd.DataFrame(rows_)
    return trm.summarise(f, ["region", "covset"], ["expected_reward", "switch"])["summary"], f


# ---- traces after a stay and after a switch -------------------------------------------------------------------
TRACE_LAGS = cm.lags(-2.0, 4.0)
MIN_TRACE_TRIALS = 3           # trials of a site x session x outcome x choice type for its trace


def traces(d, recs):
    """Outcome-aligned DA and NE (cut at the next go cue) after a stay and after a switch, by outcome; site x
    session cells need both choice types in an outcome. Also per mouse: the window means, expected reward and RPE
    of the same trials (``raw``)."""
    cells = []
    for (reg, ses, sig), g in d.groupby(["region", "ses_idx", "signal"]):
        rec = recs[ses]
        M = cm.peri(rec["z"][sig], rec, g["outcome"], g["next_cue"], TRACE_LAGS)
        sw, rew = g["switch"].to_numpy(float), g["rewarded"].to_numpy(bool)
        for kind, flag_sw in (("stay", 0.0), ("switch", 1.0)):
            for name, flag in (("rewarded", True), ("unrewarded", False)):
                ix = np.flatnonzero((sw == flag_sw) & (rew == flag))
                if len(ix) >= MIN_TRACE_TRIALS:
                    cells.append(dict(region=reg, outcome=name, choice=kind, mouse=g["subject"].iloc[0],
                                      site=g["site"].iloc[0], session=ses, trials=len(ix),
                                      trace=cm.nanmean0(M[ix]), n_at=np.isfinite(M[ix]).sum(0)))
    x = pd.DataFrame(cells)
    x = x[x.groupby(["site", "session", "outcome"])["choice"].transform("nunique") == 2]
    tr, _ = cm.trace_rows(x.to_dict("records"), ["region", "outcome", "choice"], TRACE_LAGS)
    keep = set(zip(x["site"], x["session"]))
    y = d[[k in keep for k in zip(d["site"], d["ses_idx"])]].assign(
        outcome=lambda v: np.where(v["rewarded"], "rewarded", "unrewarded"),
        choice=lambda v: np.where(v["switch"] > 0, "switch", "stay"))
    cols = ["pre", "full_0_2", "Q_chosen", "RPE_earned"]
    site = y.groupby(["region", "outcome", "choice", "subject", "site", "ses_idx"])[cols].mean()
    raw = site.groupby(level=["region", "outcome", "choice", "subject", "site"]).mean() \
              .groupby(level=["region", "outcome", "choice", "subject"]).mean().reset_index()
    return tr, raw


# ---- 2. switch on the next trial ------------------------------------------------------------------------------
def next_table(d, w):
    """One row per mouse and trial: the response in window ``w`` z-scored within site and session and averaged over
    the mouse's sites; the trial's other columns."""
    x = _with_window(d, w).dropna(subset=["switch_next", w, "Q_chosen", "R1", "R2", "trial_frac"] + MOVE).copy()
    x["resp"] = x.groupby(["site", "ses_idx"])[w].transform(lambda v: (v - v.mean()) / v.std(ddof=0))
    keep = ["region", "subject", "ses_idx", "trial", "rewarded", "switch_next", "Q_chosen", "R1", "R2",
            "trial_frac"] + MOVE
    return x.groupby(keep, as_index=False)["resp"].mean()


def _zscore(v):
    v = np.asarray(v, float)
    s = v.std()
    return (v - v.mean()) / s if s > 0 else v * 0


def next_fits(d):
    out = []
    for w in WINDOWS:
        t = next_table(d, w)
        for (reg, subj), g in t.groupby(["region", "subject"]):
            for oc, gg in g.groupby("rewarded"):
                y = gg["switch_next"].to_numpy(float)
                if y.sum() < MIN_NEXT_SWITCH:
                    continue
                base = [_zscore(gg[c]) for c in ("Q_chosen", "R1", "R2", "trial_frac")]
                for name, extra in (("task", []), ("task + movement", [_zscore(gg[c]) for c in MOVE])):
                    X = sm.add_constant(np.column_stack(base + extra + [gg["resp"].to_numpy(float)]))
                    with warnings.catch_warnings():
                        warnings.simplefilter("ignore")
                        try:
                            fit = sm.Logit(y, X).fit(disp=0, maxiter=200)
                            b = float(fit.params[-1])
                        except Exception:
                            b = np.nan
                    out.append(dict(region=reg, signal=REGIONS[reg], mouse=subj, window=w,
                                    outcome="rewarded" if oc else "unrewarded", model=name, response_coef=b,
                                    trials=len(gg), switches=int(y.sum()), switch_rate=float(y.mean())))
    return pd.DataFrame(out)


def next_summary(m):
    out = []
    for k, g in m.groupby(["region", "signal", "window", "outcome", "model"]):
        mean, p, n = st.wilcoxon_animals(g["response_coef"].to_numpy())
        out.append(dict(zip(["region", "signal", "window", "outcome", "model"], k), mean=mean,
                        mice_positive=int((g["response_coef"] > 0).sum()), mice=n, p_wilcoxon=p,
                        median_switches=float(g["switches"].median())))
    return pd.DataFrame(out)


def main_traces():
    recs = cm.records()
    d, _ = rows(recs)
    tr, raw = traces(d, {r["ses_idx"]: r for r in recs})
    out = cm.out_dir(PANEL)
    tr.to_parquet(os.path.join(out, "traces.parquet"), index=False)
    raw.to_csv(os.path.join(out, "raw.csv"), index=False)
    with pd.option_context("display.width", 200, "display.float_format", "{:.3f}".format):
        print(raw.groupby(["region", "outcome", "choice"])[["pre", "full_0_2", "Q_chosen", "RPE_earned"]].mean())
        print(raw.groupby(["region", "outcome", "choice"]).subject.nunique())


def main():
    recs = cm.records()
    d, counts = rows(recs)
    cells = _switch_cells(d)
    key = list(zip(d["site"], d["ses_idx"]))
    d_sw = d[[k in cells for k in key]].copy()
    counts = pd.concat([counts, cm._count(f"site x session cells with >= {MIN_SWITCH} switches "
                                          f"(>= {MIN_SWITCH_OUTCOME} per outcome), part 1", d_sw)], ignore_index=True)
    f = outcome_fits(d_sw)
    s1 = outcome_summary(f)
    s2, _ = precue_summary(d_sw)
    m = next_fits(d)
    s3 = next_summary(m)
    out = cm.out_dir(PANEL)
    f.to_parquet(os.path.join(out, "outcome_fits.parquet"), index=False)
    s1.to_csv(os.path.join(out, "outcome_summary.csv"), index=False)
    s2.to_csv(os.path.join(out, "precue_summary.csv"), index=False)
    m.to_csv(os.path.join(out, "next_mouse.csv"), index=False)
    s3.to_csv(os.path.join(out, "next_summary.csv"), index=False)
    counts.to_csv(os.path.join(out, "counts.csv"), index=False)
    with pd.option_context("display.width", 250, "display.max_rows", 400, "display.float_format", "{:.3f}".format):
        print(counts.to_string(index=False))
        sel = s1[(s1.window == "full_0_2") & s1.term.isin(["rpe_rew", "rpe_unrew", "switch", "switch_x_reward"])]
        print(sel[["region", "convention", "covset", "term", "mean", "p", "n_mice", "n_pos"]].to_string(index=False))
        print(s2[["region", "covset", "term", "mean", "p", "n_mice", "n_pos"]].to_string(index=False))
        print(s3.to_string(index=False))


if __name__ == "__main__":
    import sys
    main_traces() if sys.argv[1:] == ["traces"] else main()
