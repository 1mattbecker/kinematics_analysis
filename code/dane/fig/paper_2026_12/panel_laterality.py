"""Laterality: do the left and right DA sites of a mouse agree, and does a site depend on the side of the choice?

Question
    The paper averages the left and right lateral-NAc sites of a mouse (9 of 15 DA mice have both). That is safe if
    (A) the two sides carry the same signal, (B) the main per-trial measures are the same on each side, and (C) a
    site does not respond differently when the chosen spout is on its own side (ipsi) or the other side (contra).

Inputs
    Stage 6 section 5 rows (``reorg/precue_state/s5_rows.parquet``: per site and trial the level before the go cue,
    the outcome response, expected reward, RPE, choice, and the past-reward model's left-out-session prediction
    ``tail_cue``) and M-9's session records (the z-scored traces). Nothing is refitted from the stages.
Rows used
    Stage 6 section 5's comparison rows (``s5_ok``) with a left or right choice; DA lateral NAc and NE PL.
    The side of a site is read from its name (``latNAcc(L)-DA``); ``choice == 1`` is the right spout, so a left
    site's contra choice is right.

A  Agreement of the two sides (DA, sessions with both sides)
    Per session the correlation between the left and right site of: the whole-session trace (20 Hz), and across
    trials the level before the go cue (``pre``), the outcome response (``full_0_2``, mean 0-2 s) and the response
    minus the level before the cue (``change``). Session -> mouse.
B  The main measures on each side (per site and session, then site)
    ``q_slope``       level before the cue ~ expected reward + position in session (Fig 5d, no covariates)
    ``past_slope``    level before the cue ~ past-reward prediction + position
    ``q_given_past``  expected-reward coefficient with the past-reward prediction in the model (Fig 5d)
    ``rpe_rew`` / ``rpe_unrew``  response ~ reward + RPE within rewarded + RPE within unrewarded + position
    Left against right within the mice with both sides: paired difference and correlation across mice.
C  Choice side (contra minus ipsi, per site and session, then site, then mouse)
    Outcome-aligned traces by choice side and outcome; the level before the cue and the early (0-0.5 s) and late
    (0.5-2 s) response; the measures of B fitted on contra-choice and on ipsi-choice trials; and
    ``q_contra`` / ``q_ipsi``: level before the cue ~ expected reward of the contra spout + of the ipsi spout +
    position (equal coefficients if value is not coded by side).
    In a mouse with one site, contra against ipsi is also right against left (lick direction, spout). In a mouse
    with both sides the two sites have opposite contra sides, so their mean removes that; C is therefore given
    for all mice, for the mice with both sides and for the mice with one side. NE has one site per mouse in 8 of
    9 mice (9 of 10 sites left).

Outputs (``scratch/dane/paper_panels/laterality/``)
    ``agreement.csv`` (A, per mouse), ``site.csv`` (B and C, per site, trial subset and measure),
    ``traces.parquet`` (C, per mouse), ``tests.csv``, ``counts.csv``.

Run from ``code/dane``:  python -m fig.paper_2026_12.panel_laterality
"""
from __future__ import annotations

import os

import numpy as np
import pandas as pd

from fig.paper_2026_12 import common as cm
from shared import stats as st

PANEL = "laterality"
LAGS = cm.lags(-2.0, 4.0)
REGIONS = ("latNAcc", "PL")
MIN_SESSION_TRIALS = 50        # trials of a site and session for a fit on all its trials
MIN_SIDE_TRIALS = 30           # trials of one choice side for a fit on that side
MIN_PAIR_TRIALS = 30           # trials with both sides for a trial-by-trial correlation
MIN_CELL = 10                  # trials of a choice side (and outcome) for a session mean
AGREEMENT = {"pre": "level before the go cue", "full_0_2": "response 0 to 2 s", "change": "response minus level before"}
WINDOWS = {"pre": "before the go cue", "early_0_0.5": "0 to 0.5 s", "late_0.5_2": "0.5 to 2 s"}
FIT_MEASURES = ["q_slope", "past_slope", "q_given_past", "rpe_rew", "rpe_unrew"]
VALUE_BY_SIDE = ["q_contra", "q_ipsi"]


def rows():
    cols = ["ses_idx", "trial", "region", "site", "signal", "subject", "outcome", "next_cue", "rewarded", "choice",
            "Q_chosen", "Q_unchosen", "RPE_earned", "trial_frac", "pre", "early_0_0.5", "late_0.5_2", "full_0_2",
            "change", "tail_cue", "s5_ok"]
    d = pd.read_parquet(os.path.join(cm.S6, "s5_rows.parquet"), columns=cols)
    d = d[d["region"].isin(REGIONS)]
    counts = [cm._count("stage 6 section 5 rows, DA lateral NAc and NE PL", d)]
    d = d[d["s5_ok"]]
    counts.append(cm._count("with every section 5 covariate (s5_ok)", d))
    d = d[d["choice"].isin([0.0, 1.0])].copy()
    counts.append(cm._count("with a left or right choice", d))
    d["subject"] = d["subject"].astype(str)
    d["side"] = d["site"].str.extract(r"\((L|R)\)")[0]
    assert d["side"].notna().all(), "a site name without (L) or (R)"
    right = d["choice"] == 1.0
    d["contra"] = np.where(d["side"] == "L", right, ~right)
    d["rel"] = np.where(d["contra"], "contra", "ipsi")
    q_right = np.where(right, d["Q_chosen"], d["Q_unchosen"])
    q_left = np.where(right, d["Q_unchosen"], d["Q_chosen"])
    d["Q_contra"] = np.where(d["side"] == "L", q_right, q_left)
    d["Q_ipsi"] = np.where(d["side"] == "L", q_left, q_right)
    d["rewarded"] = d["rewarded"].astype(bool)
    d["both_sides"] = d.groupby(["region", "subject"])["side"].transform("nunique") == 2
    return d, pd.concat(counts, ignore_index=True)


# ---- A: agreement of the two sides ----------------------------------------------------------------------------
def agreement(d, recs):
    """Per mouse the left-right correlation of the DA trace and of the trial measures, session -> mouse."""
    x = d[(d["region"] == "latNAcc") & d["both_sides"]]
    out = []
    for ses, g in x.groupby("ses_idx"):
        if g["side"].nunique() < 2:
            continue                                            # one side recorded in this session
        mouse = g["subject"].iloc[0]
        z = recs[ses]["z"]
        left, right = (np.asarray(z[g[g["side"] == s]["signal"].iloc[0]], float) for s in ("L", "R"))
        ok = np.isfinite(left) & np.isfinite(right)
        out.append(dict(mouse=mouse, session=ses, measure="whole-session trace", r=np.corrcoef(left[ok], right[ok])[0, 1],
                        n=int(ok.sum())))
        for col, name in AGREEMENT.items():
            w = g.pivot(index="trial", columns="side", values=col).dropna()
            if len(w) >= MIN_PAIR_TRIALS:
                out.append(dict(mouse=mouse, session=ses, measure=name, r=np.corrcoef(w["L"], w["R"])[0, 1], n=len(w)))
    ses = pd.DataFrame(out)
    return ses.groupby(["measure", "mouse"]).agg(r=("r", "mean"), sessions=("session", "nunique")).reset_index()


# ---- B and C: fits per site and session -----------------------------------------------------------------------
def _ols(y, cols):
    X = np.column_stack([np.ones(len(y))] + cols)
    return np.linalg.lstsq(X, y, rcond=None)[0]


def _fits(g):
    """The five measures of B on the trials ``g`` of one site and session."""
    pre, q, pos, past = (g[c].to_numpy(float) for c in ("pre", "Q_chosen", "trial_frac", "tail_cue"))
    rew, rpe = g["rewarded"].to_numpy(bool), g["RPE_earned"].to_numpy(float)
    out = dict(q_slope=_ols(pre, [q, pos])[1], past_slope=_ols(pre, [past, pos])[1],
               q_given_past=_ols(pre, [q, past, pos])[1], rpe_rew=np.nan, rpe_unrew=np.nan)
    if min(rew.sum(), (~rew).sum()) >= MIN_CELL:
        b = _ols(g["full_0_2"].to_numpy(float), [rew.astype(float), rpe * rew, rpe * ~rew, pos])
        out["rpe_rew"], out["rpe_unrew"] = b[2], b[3]
    return out


def site_measures(d):
    """One row per site, trial subset (all / contra / ipsi choices) and measure: session values averaged."""
    out = []
    keys = ["region", "subject", "site", "side", "both_sides", "ses_idx"]
    for k, g in d.groupby(keys):
        base = dict(zip(keys, k))
        if len(g) >= MIN_SESSION_TRIALS:
            vals = _fits(g)
            b = _ols(g["pre"].to_numpy(float), [g["Q_contra"].to_numpy(float), g["Q_ipsi"].to_numpy(float),
                                                g["trial_frac"].to_numpy(float)])
            vals.update(q_contra=b[1], q_ipsi=b[2])
            out += [dict(base, subset="all", measure=m, value=v) for m, v in vals.items()]
        for rel, h in g.groupby("rel"):
            if len(h) >= MIN_SIDE_TRIALS:
                out += [dict(base, subset=rel, measure=m, value=v) for m, v in _fits(h).items()]
            # window means by choice side: the level before the cue over all outcomes, the response per outcome
            if len(h) >= MIN_CELL:
                out.append(dict(base, subset=rel, measure="before the go cue", value=h["pre"].mean()))
            for name, flag in (("rewarded", True), ("unrewarded", False)):
                hh = h[h["rewarded"] == flag]
                if len(hh) >= MIN_CELL:
                    out += [dict(base, subset=rel, measure=f"{WINDOWS[c]}, {name}", value=hh[c].mean())
                            for c in ("early_0_0.5", "late_0.5_2")]
    ses = pd.DataFrame(out).dropna(subset=["value"])
    # contra and ipsi are compared within the session: keep the sessions that have both
    rel = ses[ses["subset"] != "all"]
    n_rel = rel.groupby(["site", "ses_idx", "measure"])["subset"].transform("nunique")
    ses = pd.concat([ses[ses["subset"] == "all"], rel[n_rel == 2]], ignore_index=True)
    site = (ses.groupby(["region", "subject", "site", "side", "both_sides", "subset", "measure"])
               .agg(value=("value", "mean"), sessions=("ses_idx", "nunique")).reset_index())
    return site.rename(columns={"subject": "mouse"})


# ---- C: traces by choice side ---------------------------------------------------------------------------------
def traces(d, recs):
    cells = []
    for (reg, ses, sig), g in d.groupby(["region", "ses_idx", "signal"]):
        rec = recs[ses]
        M = cm.peri(rec["z"][sig], rec, g["outcome"], g["next_cue"], LAGS)
        rel, rew = g["rel"].to_numpy(), g["rewarded"].to_numpy(bool)
        for r in ("contra", "ipsi"):
            for name, flag in (("rewarded", True), ("unrewarded", False)):
                ix = np.flatnonzero((rel == r) & (rew == flag))
                if len(ix) >= MIN_CELL:
                    cells.append(dict(region=reg, outcome=name, rel=r, mouse=g["subject"].iloc[0], site=g["site"].iloc[0],
                                      session=ses, both_sides=bool(g["both_sides"].iloc[0]), trials=len(ix),
                                      trace=cm.nanmean0(M[ix]), n_at=np.isfinite(M[ix]).sum(0)))
    x = pd.DataFrame(cells)
    # a site and session counts for an outcome only with both choice sides
    n_rel = x.groupby(["site", "session", "outcome"])["rel"].transform("nunique")
    x = x[n_rel == 2]
    tr, _ = cm.trace_rows(x.to_dict("records"), ["region", "outcome", "rel"], LAGS)
    both = x.groupby(["region", "mouse"])["both_sides"].first().rename("both_sides").reset_index()
    return tr.merge(both, on=["region", "mouse"], how="left")       # both sides of that region, not of any region


# ---- tests ----------------------------------------------------------------------------------------------------
def _row(part, region, mice, measure, stat, v, **extra):
    m, p, n = st.wilcoxon_animals(np.asarray(v, float))
    return dict(part=part, region=region, mice_set=mice, measure=measure, statistic=stat, mean=m,
                mice_positive=int((np.asarray(v, float) > 0).sum()), mice=n, p_wilcoxon=p, **extra)


def tests(agree, site):
    out = []
    for name, g in agree.groupby("measure"):
        out.append(_row("A", "latNAcc", "both sides", name, "left-right correlation", g["r"]))
    # B: left against right within the mice with both sides
    b = site[(site["subset"] == "all") & site["both_sides"] & (site["region"] == "latNAcc") &
             site["measure"].isin(FIT_MEASURES)]
    for name, g in b.groupby("measure"):
        w = g.pivot(index="mouse", columns="side", values="value").dropna()
        out.append(_row("B", "latNAcc", "both sides", name, "left", w["L"]))
        out.append(_row("B", "latNAcc", "both sides", name, "right", w["R"]))
        out.append(_row("B", "latNAcc", "both sides", name, "left minus right", w["L"] - w["R"],
                        r_across_mice=float(np.corrcoef(w["L"], w["R"])[0, 1])))
    # C: contra minus ipsi per site, then mouse
    rel = site[site["subset"].isin(["contra", "ipsi"])]
    w = rel.pivot_table(index=["region", "mouse", "site", "both_sides", "measure"], columns="subset",
                        values="value").dropna().reset_index()
    w["diff"] = w["contra"] - w["ipsi"]
    val = site[(site["subset"] == "all") & site["measure"].isin(VALUE_BY_SIDE)].pivot_table(
        index=["region", "mouse", "site", "both_sides"], columns="measure", values="value").dropna().reset_index()
    for reg in REGIONS:
        for label, keep in (("all", lambda x: x["both_sides"] | True), ("both sides", lambda x: x["both_sides"]),
                            ("one side", lambda x: ~x["both_sides"])):
            ww = w[(w["region"] == reg) & keep(w)]
            for name, g in ww.groupby("measure"):
                m = g.groupby("mouse")[["contra", "ipsi", "diff"]].mean()
                if len(m) < 2:
                    continue
                out.append(_row("C", reg, label, name, "contra minus ipsi", m["diff"], contra=float(m["contra"].mean()),
                                ipsi=float(m["ipsi"].mean())))
            vv = val[(val["region"] == reg) & keep(val)].groupby("mouse")[VALUE_BY_SIDE].mean()
            if len(vv) >= 2:
                out.append(_row("C", reg, label, "expected reward of the contra and ipsi spout", "contra minus ipsi",
                                vv["q_contra"] - vv["q_ipsi"], contra=float(vv["q_contra"].mean()),
                                ipsi=float(vv["q_ipsi"].mean())))
    return pd.DataFrame(out)


def main():
    d, counts = rows()
    recs = {r["ses_idx"]: r for r in cm.records()}
    x = d[d["region"] == "latNAcc"]
    two = x.groupby("ses_idx")["side"].nunique()
    extra = pd.DataFrame([dict(step="DA mice with both sides", mice=int(x[x.both_sides].subject.nunique()),
                               sites=int(x[x.both_sides].site.nunique()), sessions=int((two == 2).sum()))])
    agree, site, tr = agreement(d, recs), site_measures(d), traces(d, recs)
    t = tests(agree, site)
    out = cm.out_dir(PANEL)
    agree.to_csv(os.path.join(out, "agreement.csv"), index=False)
    site.to_csv(os.path.join(out, "site.csv"), index=False)
    tr.to_parquet(os.path.join(out, "traces.parquet"), index=False)
    t.to_csv(os.path.join(out, "tests.csv"), index=False)
    pd.concat([counts, extra], ignore_index=True).to_csv(os.path.join(out, "counts.csv"), index=False)
    with pd.option_context("display.width", 250, "display.max_rows", 200, "display.float_format", "{:.3f}".format):
        print(pd.concat([counts, extra], ignore_index=True).to_string(index=False))
        print(t.to_string(index=False))


if __name__ == "__main__":
    main()
