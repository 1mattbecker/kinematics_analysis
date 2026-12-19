"""DA through a trial against the level predicted from past rewards at every moment of the trial.

Question
    Fig 7 has two findings: DA before the go cue carries the summed traces of past rewards, and after an omission
    DA falls to one level wherever it started. Do they fit one description: DA = the past-reward level + a response,
    except during the omission dip, when it sits at a floor and then returns to the past-reward level?

Inputs
    Stage 6 section 5 rows (``reorg/precue_state/s5_rows.parquet``), M-9's session records, and each mouse's fitted
    traces (``reorg/precue_state/impulse_kernels.csv``, ``model == "fir"``).
Rows used
    Stage 6 section 5's comparison rows (``s5_ok``), DA lateral NAc, the six RPE groups of Fig 7
    (``rpe_rachel_psth.rpe_group``: 0-2 unrewarded, 3-5 rewarded), (site, session, group) cells of 5 or more trials.
Per trial
    ``DA``: the recorded trace from -2 to 15 s around the outcome, cut at the next go cue. Half the trials reach
    7.6 s before the next go cue, a quarter 10 s, 7 % 15 s, so the later times hold the trials with long gaps
    only; every prediction is taken over the same trials and times as the recorded trace.
    ``past``: the past-reward level at the same times: the mouse's three traces (reward, no reward, no response)
    summed over every outcome before this trial's go cue, each evaluated at the time since that outcome (time
    differences under 5 s count as 5 s, as in the model). The trial's own outcome is left out, so ``past`` is what
    the earlier outcomes predict if their traces keep decaying through the trial. The traces are each mouse's fit
    to all its sessions (the per-fold traces are not stored), so ``past`` is not held out.
    ``past + own``: ``past`` plus the trace of the trial's own outcome (reward or no reward), from 5 s after the
    outcome on. The model has no value for the first 5 s after an outcome (it was fitted to levels before go cues,
    5 s or more after the last outcome), so nothing is drawn there.
    For display ``past`` is shifted per site and session by the mean difference between the level before the cue
    and ``past`` at the go cue - 0.5 s; slopes do not depend on that shift.
Measures
    ``traces``: DA, ``past`` and ``past + own`` per RPE group, trials -> session -> site -> mouse. A mouse's value
    at a time is kept with ``MIN_TRIALS_AT`` or more trials of the group at that time.
    ``slopes``: per mouse, outcome and time, the least-squares slope of DA on ``past`` over trials, both with the
    site and session mean removed. A slope of 1: the past-reward level is fully present in DA at that time; 0: DA
    at that time does not depend on it.
Outputs (``scratch/dane/paper_panels/joint/``)
    ``traces.parquet``, ``slopes.parquet``, ``tests.csv`` (window means of the slope and of the difference between
    the highest and lowest expected-reward group, recorded and predicted; from 5 to 8 s and 8 to 12 s, recorded minus each
    prediction per group), ``counts.csv``.

Run from ``code/dane``:  python -m fig.paper_2026_12.panel_joint
"""
from __future__ import annotations

import os

import numpy as np
import pandas as pd

from fig.paper_2026_12 import common as cm
from fig.wip_2026_12_14 import fig_tail_deck as td
from fig.wip_2026_12_14 import rpe_rachel_psth as rr
from shared import behavior as bh
from shared import stats as st

PANEL = "joint"
LAGS = cm.lags(-2.0, 15.0)
REGION = "latNAcc"
#: windows (s from the outcome) for the tests: before the trial's response, the omission dip, and late
WINDOWS = {"before (-2 to -1 s)": (-2.0, -1.0), "dip (0.5 to 1.5 s)": (0.5, 1.5), "late (3 to 5 s)": (3.0, 5.0)}
OWN_FROM_S = 5.0                                        # the model's first lag: the own-outcome trace starts here
OWN_WINDOWS = {"5 to 8 s": (5.0, 8.0), "8 to 12 s": (8.0, 12.0)}
MIN_TRIALS_AT = 20                                      # trials of a mouse and group at a time for its value
MIN_TRIALS_SLOPE = 200                                  # trials of a mouse at a time point for a slope


def rows():
    cols = ["ses_idx", "trial", "region", "site", "signal", "subject", "go_cue", "outcome", "next_cue", "rewarded",
            "Q_chosen", "RPE_earned", "pre", "tail_cue", "s5_ok"]
    d = pd.read_parquet(os.path.join(cm.S6, "s5_rows.parquet"), columns=cols)
    d = d[d["region"] == REGION]
    counts = [cm._count("stage 6 section 5 rows, DA lateral NAc", d)]
    d = d[d["s5_ok"]].copy()
    counts.append(cm._count("with every section 5 covariate (s5_ok)", d))
    d["bin"] = rr.rpe_group(d["RPE_earned"], d["rewarded"])
    d = d.dropna(subset=["bin", "outcome", "go_cue"]).copy()
    d["bin"] = d["bin"].astype(int)
    n = d.groupby(["site", "ses_idx", "bin"])["trial"].transform("size")
    d = d[n >= cm.MIN_TRIALS].copy()
    counts.append(cm._count(f"site x session x group cells with >= {cm.MIN_TRIALS} trials", d))
    d["subject"] = d["subject"].astype(str)
    return d, pd.concat(counts, ignore_index=True)


def session_events(rec):
    """Outcome times and types of a session as the model takes them: reward (earned or extra) and no reward at the
    outcome time, no response at the go cue (``fig4.example``)."""
    tr = rec["trials"]
    resp = (tr["animal_response"] < 2).to_numpy()
    rew = bh.reward_delivered(tr)                        # the one definition (review H-1, CHK2-9)
    t = np.where(resp, tr["reward_outcome_time_in_session"].to_numpy(float),
                 tr["goCue_start_time_in_session"].to_numpy(float))
    c = np.where(rew, "R", np.where(resp, "U", "N"))
    ok = np.isfinite(t)
    return t[ok], c[ok]


def past_matrix(g, ev_t, ev_c, h):
    """Trials x lags: the summed traces of the outcomes before each trial's go cue, at ``outcome + LAGS``."""
    tt = g["outcome"].to_numpy(float)[:, None] + LAGS[None, :]
    out = np.zeros(tt.shape)
    cue = g["go_cue"].to_numpy(float)
    for et, ec in zip(ev_t, ev_c):
        use = cue > et                                    # trials whose go cue comes after this outcome
        if not use.any():
            continue
        lag = tt[use] - et
        out[use] += np.where(lag > 0, h[ec](lag), 0.0)
    return out


def compute():
    d, counts = rows()
    k = pd.read_csv(os.path.join(cm.S6, "impulse_kernels.csv"))
    k = k[(k.model == "fir") & (k.region == REGION)]
    k["subject"] = k["subject"].astype(str)
    recs = {r["ses_idx"]: r for r in cm.records()}
    cells, per_trial = [], []
    for (ses, sig), g in d.groupby(["ses_idx", "signal"]):
        rec, subj = recs[ses], g["subject"].iloc[0]
        km = k[k.subject == subj]
        h = {ty: td._kernel_fn(km[km.type == ty].sort_values("lag").h.to_numpy(float)) for ty in "RUN"}
        ev_t, ev_c = session_events(rec)
        DA = cm.peri(rec["z"][sig], rec, g["outcome"], g["next_cue"], LAGS)
        P = past_matrix(g, ev_t, ev_c, h)
        P[~np.isfinite(DA)] = np.nan
        # the trace of the trial's own outcome, where the model has one
        own = np.where(LAGS >= OWN_FROM_S - 1e-9, 1.0, np.nan)[None, :] * np.where(
            g["rewarded"].to_numpy(bool)[:, None], h["R"](LAGS)[None, :], h["U"](LAGS)[None, :])
        at_cue = np.zeros(len(g))                          # past-reward level at the go cue - 0.5 s, for the shift
        cue = g["go_cue"].to_numpy(float)
        for et, ec in zip(ev_t, ev_c):
            use = cue > et
            at_cue[use] += h[ec](cue[use] - 0.5 - et)
        shift = np.nanmean(g["pre"].to_numpy(float) - at_cue)
        for b, ix in g.groupby("bin").indices.items():
            for kind, M in (("recorded", DA[ix]), ("past rewards", P[ix] + shift),
                            ("past rewards + this outcome", (P + own)[ix] + shift)):
                cells.append(dict(bin=int(b), kind=kind, mouse=subj, site=g["site"].iloc[0], session=ses,
                                  trials=len(ix), trace=cm.nanmean0(M), n_at=np.isfinite(M).sum(0)))
        per_trial.append((subj, g["site"].iloc[0], ses, g["rewarded"].to_numpy(bool), DA, P))
    tr, _ = cm.trace_rows(cells, ["bin", "kind"], LAGS)
    tr["outcome"] = np.where(tr["bin"] >= 3, "rewarded", "unrewarded")
    tr.loc[tr["trials_at_time"] < MIN_TRIALS_AT, "value"] = np.nan

    # slope of DA on the past-reward level per mouse, outcome and time, site and session means removed
    sl = []
    for mouse in sorted({p[0] for p in per_trial}):
        mine = [p for p in per_trial if p[0] == mouse]
        for name, flag in (("rewarded", True), ("unrewarded", False)):
            sxy, sxx, n = np.zeros(len(LAGS)), np.zeros(len(LAGS)), np.zeros(len(LAGS))
            for _, _, _, rew, DA, P in mine:
                m = rew == flag
                if m.sum() < 2:
                    continue
                y, x = DA[m], P[m]
                ok = np.isfinite(y) & np.isfinite(x)
                cnt = ok.sum(0)
                with np.errstate(invalid="ignore", divide="ignore"):
                    ym = np.where(ok, y, 0).sum(0) / np.maximum(cnt, 1)
                    xm = np.where(ok, x, 0).sum(0) / np.maximum(cnt, 1)
                yc, xc = np.where(ok, y - ym, 0), np.where(ok, x - xm, 0)
                sxy += (xc * yc).sum(0)
                sxx += (xc * xc).sum(0)
                n += cnt
            with np.errstate(invalid="ignore", divide="ignore"):
                slope = np.where((n >= MIN_TRIALS_SLOPE) & (sxx > 0), sxy / sxx, np.nan)
            sl.append(pd.DataFrame(dict(mouse=mouse, outcome=name, time_s=LAGS, slope=slope, trials_at_time=n)))
    sl = pd.concat(sl, ignore_index=True)
    return tr, sl, counts


def tests(tr, sl):
    out = []
    for (oc, win), (a, b) in [((o, w), WINDOWS[w]) for o in ("unrewarded", "rewarded") for w in WINDOWS]:
        g = sl[(sl.outcome == oc) & (sl.time_s >= a - 1e-9) & (sl.time_s < b - 1e-9)].groupby("mouse").slope.mean()
        m, p, n = st.wilcoxon_animals(g.to_numpy())
        out.append(dict(measure="slope of DA on the past-reward level", outcome=oc, window=win, mean=m,
                        mice_positive=int((g > 0).sum()), mice=n, p_wilcoxon=p))
    # highest minus lowest expected reward within an outcome: unrewarded group 0 minus 2, rewarded 3 minus 5
    for oc, hi, lo in (("unrewarded", 0, 2), ("rewarded", 3, 5)):
        for win, (a, b) in WINDOWS.items():
            for kind in ("recorded", "past rewards"):
                g = tr[(tr.kind == kind) & (tr.time_s >= a - 1e-9) & (tr.time_s < b - 1e-9)]
                w = g[g.bin.isin([hi, lo])].groupby(["mouse", "bin"]).value.mean().unstack("bin")
                dlt = (w[hi] - w[lo]).dropna()
                m, p, n = st.wilcoxon_animals(dlt.to_numpy())
                out.append(dict(measure=f"{kind}: highest minus lowest expected reward", outcome=oc, window=win,
                                mean=m, mice_positive=int((dlt > 0).sum()), mice=n, p_wilcoxon=p))
    # after 5 s: what is left of DA with the earlier outcomes only, and with the trial's own outcome added
    for win, (a, b) in OWN_WINDOWS.items():
        g = tr[(tr.time_s >= a - 1e-9) & (tr.time_s < b - 1e-9)]
        w = g.groupby(["outcome", "bin", "mouse", "kind"]).value.mean().unstack("kind")
        for kind in ("past rewards", "past rewards + this outcome"):
            left = (w["recorded"] - w[kind]).rename("left").dropna().reset_index()
            for oc, d in left.groupby("outcome"):
                rows = [(f"group {k}", v.set_index("mouse").left) for k, v in d.groupby("bin")]
                piv = d.pivot(index="mouse", columns="bin", values="left")
                rows.append(("mean of the three groups", piv.dropna().mean(1)))
                hi, lo = (0, 2) if oc == "unrewarded" else (3, 5)
                rows.append(("highest minus lowest expected reward", (piv[hi] - piv[lo]).dropna()))
                for name, v in rows:
                    m, p, n = st.wilcoxon_animals(v.to_numpy())
                    out.append(dict(measure=f"recorded minus {kind}: {name}", outcome=oc, window=win, mean=m,
                                    mice_positive=int((v > 0).sum()), mice=n, p_wilcoxon=p))
    return pd.DataFrame(out)


def main():
    tr, sl, counts = compute()
    out = cm.out_dir(PANEL)
    tr.to_parquet(os.path.join(out, "traces.parquet"), index=False)
    sl.to_parquet(os.path.join(out, "slopes.parquet"), index=False)
    t = tests(tr, sl)
    t.to_csv(os.path.join(out, "tests.csv"), index=False)
    counts.to_csv(os.path.join(out, "counts.csv"), index=False)
    with pd.option_context("display.width", 220, "display.float_format", "{:.3f}".format):
        print(counts.to_string(index=False))
        print(t.to_string(index=False))


if __name__ == "__main__":
    main()
