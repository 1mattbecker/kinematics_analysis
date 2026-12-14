"""Figures for the "reward tail" deck: why we looked at the pre-cue level as movement, then the tail model and how
well it carries the value dependence of the pre-cue level.

t1 ``t1_precue_by_q``     pre-cue DA, NE, ME by Q_chosen (observed only), mouse means: the starting observation.
t2 ``t2_lick_kernels``    DA reward kernel: base, + licks as events, + ME as events (stage 6 section 7).
t3 ``t3_kernels``         the fitted tail kernels (reward, no reward, no response) for DA, NE, ME.
t4 ``t4_example``         one DA session: continuous DA (1 s smoothed), outcomes, the tail curve, pre-cue levels.
t5 ``t5_streaks``         pre-cue level by reward / no-reward streak, observed vs held-out tail.
t6 ``t6_q_bins``          pre-cue level by Q_chosen, observed vs held-out tail, and observed - tail.
t7 ``t7_time_by_q``       DA and ME pre-cue level by time since the last reward, split by Q tercile: observed vs tail.
t8 ``t8_calibration``     observed pre-cue level by decile of the held-out tail (calibration).
t9 ``t9_variance``        per mouse, within-session R2 of the pre-cue level: Q alone, tail alone, both; Q after tail.
t10 ``t10_slopes``        pre-cue Q slope per mouse: no control, trials-back + elapsed time, tail (stage 6 section 5).

Inputs: ``scratch/dane/reorg/precue_state/`` (stage 6: ``s5_rows.parquet``, ``impulse_preds.parquet``,
``impulse_kernels.csv``, ``ev_kernels_per_mouse.csv``, ``s5_slope_mouse.csv``) and M-9's records cache for t4.
Writes ``scratch/dane/tail_deck/`` (also t0, the go-cue PSTH by Q, t11 movement control, t12 tail summary;
see the functions after ``main``).  Run from ``code/dane``:  python -m fig.wip_2026_12_14.fig_tail_deck
"""
from __future__ import annotations

import os
import pickle

import numpy as np
import pandas as pd

from fig import fig_deck_2026_12 as dk
from shared import stats as st

plt = dk.plt
SCRATCH = os.environ.get("DANE_SCRATCH", "/root/capsule/scratch/dane")   # stored tables; set DANE_SCRATCH to a local copy
S6 = os.path.join(SCRATCH, "reorg/precue_state")
RECS = os.path.join(SCRATCH, "m9/cache/records.pkl")
OUT = os.path.join(SCRATCH, "tail_deck")
REG = ("latNAcc", "PL", "ME")
COL = {"latNAcc": dk.DA, "PL": dk.NE, "ME": dk.ME}
NAME = {"latNAcc": "DA", "PL": "NE", "ME": "ME"}
YLAB = {"latNAcc": "pre-cue DA (z)", "PL": "pre-cue NE (z)", "ME": "pre-cue ME (SD)"}
Q_EDGES = [-0.01, 0.2, 0.4, 0.6, 0.8, 1.01]
Q_MID = [0.1, 0.3, 0.5, 0.7, 0.9]
T_EDGES = [0, 8, 12, 20, 40, 1e4]
T_LAB = ["5–8", "8–12", "12–20", "20–40", ">40"]
TERC = {0: ("low Q", "#c6dbef"), 1: ("mid Q", "#6baed6"), 2: ("high Q", "#08306b")}
KNOTS = (5, 6, 7, 8.5, 10, 12.5, 15, 20, 27, 36, 50, 70, 100, 140, 200, 300)
TYPES = {"R": ("reward", dk.REW), "U": ("no reward", dk.UNR), "N": ("no response", "#b0b0b0")}


def rows() -> pd.DataFrame:
    """Stage 6 section 5 rows (``s5_ok``: 110,461 trials, 251 sessions), with session-demeaned pre-cue level, tail,
    and bins. Demeaned within site x session because the tail model has a per-session intercept."""
    d = pd.read_parquet(os.path.join(S6, "s5_rows.parquet"))
    d = d[d["s5_ok"]].copy()
    for c in ("pre", "tail_cue", "Q_chosen"):
        d[c + "_dm"] = d[c] - d.groupby(["site", "session"])[c].transform("mean")
    d["resid_dm"] = d["pre_dm"] - d["tail_cue_dm"]
    d["qb"] = pd.cut(d["Q_chosen"], Q_EDGES, labels=False)
    d["tb"] = pd.cut(d["s_lastR"], T_EDGES, labels=False)
    d["q3"] = d.groupby(["site", "session"])["Q_chosen"].transform(
        lambda x: pd.qcut(x.rank(method="first"), 3, labels=False))
    return d


def _mouse_curve(g, by, col):
    """Mouse means of ``col`` per ``by`` level -> (levels, mean, sem, n mice)."""
    w = g.groupby(["subject", by])[col].mean().unstack(by)
    m, se, n = st.mean_sem(w.to_numpy(float))
    return w.columns.to_numpy(), m, se, _n(n)


def _n(n):
    """Mice in the most populated bin (mean_sem gives n per point)."""
    return int(np.nanmax(np.atleast_1d(n)))


def _band(a, x, m, se, color, ls="-", label=None, marker="o", lw=2.0):
    a.plot(x, m, color=color, ls=ls, lw=lw, marker=marker, ms=4, label=label)
    a.fill_between(x, m - se, m + se, color=color, alpha=0.18, lw=0)


def t1(d):
    fig, axs = plt.subplots(1, 3, figsize=(11, 3.6))
    for a, reg in zip(axs, REG):
        g = d[d["region"] == reg]
        x, m, se, _ = _mouse_curve(g, "qb", "pre_dm")
        _band(a, np.asarray(Q_MID)[x.astype(int)], m, se, COL[reg])
        a.axhline(0, color="0.6", lw=0.6, ls=":")
        a.set_xlabel("expected value (Q of the chosen side)")
        a.set_ylabel(YLAB[reg] + ", session mean removed")
        a.set_title(f"{NAME[reg]}  ({g.subject.nunique()} mice)", loc="left", color=COL[reg])
        a.set_xlim(0, 1)
    lo = min(a.get_ylim()[0] for a in axs); hi = max(a.get_ylim()[1] for a in axs)
    for a in axs:
        a.set_ylim(lo, hi)
    dk.finish(fig, (11, 3.6))
    return fig


def t2():
    k = pd.read_csv(os.path.join(S6, "ev_kernels_per_mouse.csv"))
    k = k[(k["subset"] == "ME sessions") & (k["type"] == "R")]
    fig, a = plt.subplots(figsize=(6.2, 4.0))
    sty = {"base": ("outcomes only", dk.DA, "-"), "+me": ("+ movement (ME) as events", dk.ME, "--"),
           "+lick": ("+ licks as events", dk.REW, "-")}
    for mod, (lab, c, ls) in sty.items():
        w = k[k["model"] == mod].pivot_table(index="subject", columns="lag", values="h")
        m, se, n = st.mean_sem(w.to_numpy(float))
        n = _n(n)
        _band(a, w.columns.to_numpy(float), m, se, c, ls=ls, label=lab, marker=None)
    a.set_xscale("log")
    a.set_xticks([5, 10, 20, 50, 100, 300]); a.set_xticklabels(["5", "10", "20", "50", "100", "300"])
    a.set_xlim(5, 300)
    a.axhline(0, color="0.6", lw=0.6, ls=":")
    a.set_xlabel("time since the reward (s, log)")
    a.set_ylabel("added to pre-cue DA (z)")
    a.set_title(f"DA reward kernel ({n} mice, sessions with ME)", loc="left", color=dk.DA)
    a.legend(frameon=False, loc="upper right")
    dk.finish(fig, (6.2, 4.0))
    return fig


def t3():
    k = pd.read_csv(os.path.join(S6, "impulse_kernels.csv"))
    k = k[k["model"] == "fir"]
    fig, axs = plt.subplots(1, 3, figsize=(11, 3.6), sharey=True)
    for a, reg in zip(axs, REG):
        g = k[k["region"] == reg]
        for t, (lab, c) in TYPES.items():
            w = g[g["type"] == t].pivot_table(index="subject", columns="lag", values="h")
            m, se, n = st.mean_sem(w.to_numpy(float))
            n = _n(n)
            _band(a, w.columns.to_numpy(float), m, se, c, label=lab, marker=None)
        a.set_xscale("log")
        a.set_xticks([5, 10, 20, 50, 100, 300]); a.set_xticklabels(["5", "10", "20", "50", "100", "300"])
        a.set_xlim(5, 300)
        a.axhline(0, color="0.6", lw=0.6, ls=":")
        a.set_xlabel("time since the outcome (s, log)")
        a.set_title(f"{NAME[reg]}  ({n} mice)", loc="left", color=COL[reg])
    axs[0].set_ylabel("added to the pre-cue level")
    axs[0].legend(frameon=False, loc="upper right")
    dk.finish(fig, (11, 3.6))
    return fig


def _kernel_fn(h):
    """Tent-basis kernel h (knots KNOTS) as a function of lag; lags < 5 s count at 5 s, beyond 300 s: 0."""
    def f(lag):
        lag = np.asarray(lag, float)
        out = np.interp(np.maximum(lag, KNOTS[0]), KNOTS, h)
        return np.where(lag > KNOTS[-1], 0.0, out)
    return f


def example_session(d):
    """A DA session near the 75th percentile of within-session r(pre, tail) among sessions with >= 250 trials
    and a typical spread of Q_chosen (SD >= 0.25, about the median; some sessions' Q stays low)."""
    g = d[d["region"] == "latNAcc"]
    r = g.groupby(["session", "signal"]).apply(lambda x: pd.Series(dict(
        r=np.corrcoef(x["pre"], x["tail_cue"])[0, 1], n=len(x), qsd=x["Q_chosen"].std())),
        include_groups=False).reset_index()
    r = r[(r["n"] >= 250) & (r["qsd"] >= 0.25)].sort_values("r")
    pick = r.iloc[int(0.75 * (len(r) - 1))]
    return pick["session"], pick["signal"], float(pick["r"]), int(pick["n"])


def t4(d, span=240.0):
    ses, sig, r, n = example_session(d)
    recs = pickle.load(open(RECS, "rb"))
    rec = next(x for x in recs if x["ses_idx"] == ses)
    subj = str(rec["subject"])
    k = pd.read_csv(os.path.join(S6, "impulse_kernels.csv"))
    k = k[(k["model"] == "fir") & (k["region"] == "latNAcc") & (k["subject"].astype(str) == subj)]
    h = {t: _kernel_fn(k[k["type"] == t].sort_values("lag")["h"].to_numpy(float)) for t in "RUN"}
    tr = rec["trials"]
    # stage 6's event rule (session_inputs): R = earned or extra reward, U = responded unrewarded (outcome time),
    # N = no response (go cue)
    resp = (tr["animal_response"] < 2).to_numpy()
    rew = (tr["earned_reward"].astype(float).fillna(0) + tr["extra_reward"].astype(float).fillna(0)).to_numpy() > 0
    ev_t = np.where(resp, tr["reward_outcome_time_in_session"].to_numpy(float),
                    tr["goCue_start_time_in_session"].to_numpy(float))
    ev_c = np.where(rew, "R", np.where(resp, "U", "N"))
    z = np.asarray(rec["z"][sig], float)
    t = rec["t0"] + np.arange(len(z)) / rec["fs"]
    zs = pd.Series(z).rolling(int(rec["fs"]), center=True, min_periods=1).mean().to_numpy()
    tail = np.zeros_like(t)
    since = np.full_like(t, np.inf)
    for et, ec in zip(ev_t, ev_c):
        if not np.isfinite(et):
            continue
        m = t > et
        tail[m] += h[ec](t[m] - et)
        since[m] = np.minimum(since[m], t[m] - et)
    g = d[(d["session"] == ses) & (d["signal"] == sig)]
    cue = g["go_cue"].to_numpy(float)
    tail_at = np.interp(cue - 0.5, t, tail)
    off = np.nanmean(g["pre"].to_numpy(float) - tail_at)        # the per-session intercept, for display
    # the span-s window (from a go cue) with the widest range of the tail at the go cues: shows its rise and fall
    rng = [np.ptp(tail_at[(cue >= c0) & (cue <= c0 + span)]) for c0 in cue]
    window = (cue[int(np.argmax(rng))] - 5.0, cue[int(np.argmax(rng))] + span)
    fig, a = plt.subplots(figsize=(11, 3.8))
    sel = (t >= window[0]) & (t <= window[1])
    a.plot(t[sel], z[sel], color=dk.DA, lw=0.5, alpha=0.25)
    a.plot(t[sel], zs[sel], color=dk.DA, lw=1.2, label="DA (1 s mean)")
    y = tail + off
    early = since < KNOTS[0]
    a.plot(t[sel], np.where(early, np.nan, y)[sel], color="k", lw=2.2, label="tail model (sum of kernels)")
    a.plot(t[sel], np.where(early, y, np.nan)[sel], color="k", lw=1.0, ls=":", alpha=0.6)
    w = (cue >= window[0]) & (cue <= window[1])
    a.scatter(cue[w] - 0.5, g["pre"].to_numpy(float)[w], s=28, color="white", edgecolor=dk.DA, zorder=5, lw=1.5,
              label="pre-cue level (1 s before go cue)")
    ymin = np.nanmin(z[sel])
    for et, ec in zip(ev_t, ev_c):
        if window[0] <= et <= window[1]:
            a.plot([et, et], [ymin - 0.6, ymin - 0.1], color=TYPES[ec][1], lw=2.5 if ec == "R" else 1.5)
    a.set_xlim(*window)
    a.set_ylim(ymin - 0.7, min(np.nanmax(z[sel]), 6))
    a.set_xlabel("time in session (s)")
    a.set_ylabel("DA (z)")
    hh = [plt.Line2D([], [], color=TYPES[c][1], lw=2.5) for c in "RU"]
    h0, l0 = a.get_legend_handles_labels()
    a.legend(h0 + hh, l0 + ["reward", "no reward"], frameon=False, loc="lower left", bbox_to_anchor=(0, 1.0),
             ncol=5, columnspacing=1.2, handlelength=1.6)
    dk.finish(fig, (11, 3.8))
    info = dict(session=ses, signal=sig, subject=subj, r=r, n=n, offset=off, window=window)
    return fig, info, g


def t4b(g, info):
    """The example session trial by trial: pre-cue DA, the held-out tail, and the best within-session linear fit
    on Q_chosen (in-sample), each with a 10-trial running mean."""
    g = g.sort_values("trial")
    y = g["pre"].to_numpy(float); q = g["Q_chosen"].to_numpy(float); tl = g["tail_cue"].to_numpy(float)
    X = np.column_stack([np.ones_like(q), q]); qfit = X @ np.linalg.lstsq(X, y, rcond=None)[0]
    X = np.column_stack([np.ones_like(tl), tl]); tfit = X @ np.linalg.lstsq(X, y, rcond=None)[0]
    tr = g["trial"].to_numpy(int)
    sm = lambda v: pd.Series(v).rolling(10, center=True, min_periods=3).mean().to_numpy()
    fig, a = plt.subplots(figsize=(11, 3.8))
    a.scatter(tr, y, s=5, color=dk.DA, alpha=0.25, lw=0)
    a.plot(tr, sm(y), color=dk.DA, lw=1.8, label="pre-cue DA (10-trial mean)")
    a.plot(tr, sm(tfit), color="k", lw=1.8, label=f"tail model (held out), r = {np.corrcoef(y, tl)[0, 1]:.2f}")
    a.plot(tr, sm(qfit), color="#9e9ac8", lw=1.8, ls="--", label=f"best line on Q (fitted here), r = {np.corrcoef(y, q)[0, 1]:.2f}")
    a.set_xlim(tr.min(), tr.max())
    lo, hi = np.nanpercentile(y, [1, 99])
    a.set_ylim(lo, hi)
    a.axhline(0, color="0.6", lw=0.6, ls=":")
    a.set_xlabel("trial")
    a.set_ylabel("pre-cue DA (z)")
    a.legend(frameon=False, loc="lower left", bbox_to_anchor=(0, 1.0), ncol=3)
    dk.finish(fig, (11, 3.8))
    return fig


def t5():
    p = pd.read_parquet(os.path.join(S6, "impulse_preds.parquet"))
    p = p[p["region"].isin(REG)].copy()
    p["s"] = p["streak"].clip(-6, 6)
    p = p[p["s"].notna() & (p["s"] != 0)]
    for c in ("obs", "pred_fir"):
        p[c] = p[c] - p.groupby(["site", "session"])[c].transform("mean")
    fig, axs = plt.subplots(1, 3, figsize=(11, 3.6))
    for a, reg in zip(axs, REG):
        g = p[p["region"] == reg]
        for c, lab, ls, col in (("obs", "observed", "-", COL[reg]), ("pred_fir", "tail model (held out)", "--", "k")):
            x, m, se, n = _mouse_curve(g, "s", c)
            _band(a, x.astype(float), m, se, col, ls=ls, label=lab)
        a.axhline(0, color="0.6", lw=0.6, ls=":"); a.axvline(0, color="0.6", lw=0.6, ls=":")
        a.set_xticks([-6, -3, -1, 1, 3, 6]); a.set_xticklabels(["≥6\nno rew.", "3", "1", "1", "3", "≥6\nrewards"])
        a.set_xlabel("previous outcomes in a row")
        a.set_title(f"{NAME[reg]}  ({n} mice)", loc="left", color=COL[reg])
        a.set_ylabel(YLAB[reg])
    axs[0].legend(frameon=False, loc="upper left")
    dk.finish(fig, (11, 3.6))
    return fig


def t6(d):
    fig, axs = plt.subplots(2, 3, figsize=(11, 6.4), sharex=True, gridspec_kw=dict(height_ratios=[1.6, 1]))
    for j, reg in enumerate(REG):
        g = d[d["region"] == reg]
        a = axs[0, j]
        for c, lab, ls, col in (("pre_dm", "observed", "-", COL[reg]), ("tail_cue_dm", "tail model (held out)", "--", "k")):
            x, m, se, n = _mouse_curve(g, "qb", c)
            _band(a, np.asarray(Q_MID)[x.astype(int)], m, se, col, ls=ls, label=lab)
        a.axhline(0, color="0.6", lw=0.6, ls=":")
        a.set_title(f"{NAME[reg]}  ({n} mice)", loc="left", color=COL[reg])
        a.set_ylabel(YLAB[reg].replace("pre-cue ", "pre-cue "))
        b = axs[1, j]
        x, m, se, n = _mouse_curve(g, "qb", "resid_dm")
        _band(b, np.asarray(Q_MID)[x.astype(int)], m, se, COL[reg])
        b.axhline(0, color="0.6", lw=0.6, ls=":")
        b.set_xlabel("expected value (Q of the chosen side)")
        b.set_ylabel("observed − tail")
        b.set_xlim(0, 1)
    lo = min(a.get_ylim()[0] for a in axs[0]); hi = max(a.get_ylim()[1] for a in axs[0])
    for a in axs[0]:
        a.set_ylim(lo, hi)
    for b in axs[1]:
        b.set_ylim(lo / 2, hi / 2)
    axs[0, 0].legend(frameon=False, loc="upper left")
    dk.finish(fig, (11, 6.4))
    return fig


def t7(d):
    fig, axs = plt.subplots(1, 2, figsize=(11, 4.0))
    for a, reg in zip(axs, ("latNAcc", "ME")):
        g = d[d["region"] == reg]
        for q, (lab, c) in TERC.items():
            gq = g[g["q3"] == q]
            for col, ls, lw in (("pre_dm", "-", 2.2), ("tail_cue_dm", "--", 1.4)):
                w = gq.groupby(["subject", "tb"])[col].mean().unstack("tb")
                cnt = gq.groupby(["subject", "tb"]).size().unstack("tb")
                w = w.where(cnt >= 20)
                m, se, n = st.mean_sem(w.to_numpy(float))
                x = w.columns.to_numpy(int)
                ok = n >= 5
                _band(a, x[ok], m[ok], se[ok], c, ls=ls, lw=lw, label=f"{lab}" if col == "pre_dm" else None,
                      marker="o" if col == "pre_dm" else None)
        a.set_xticks(range(5)); a.set_xticklabels(T_LAB)
        a.set_xlabel("time since the last reward (s)")
        a.set_ylabel(YLAB[reg] + ", session mean removed")
        a.axhline(0, color="0.6", lw=0.6, ls=":")
        a.set_title(f"{NAME[reg]}: solid observed, dashed tail model", loc="left", color=COL[reg])
    axs[0].legend(frameon=False, loc="upper right", title="Q tercile (within session)")
    dk.finish(fig, (11, 4.0))
    return fig


def t8(d):
    fig, axs = plt.subplots(1, 3, figsize=(11, 3.7))
    for a, reg in zip(axs, REG):
        g = d[d["region"] == reg].copy()
        g["dec"] = g.groupby(["site", "session"])["tail_cue_dm"].transform(
            lambda x: pd.qcut(x.rank(method="first"), 10, labels=False))
        xm = g.groupby(["subject", "dec"])["tail_cue_dm"].mean().groupby("dec").mean()
        x, m, se, n = _mouse_curve(g, "dec", "pre_dm")
        a.errorbar(xm.to_numpy(), m, yerr=se, color=COL[reg], marker="o", ms=4, lw=1.5, capsize=0)
        lo = min(xm.min(), np.nanmin(m)); hi = max(xm.max(), np.nanmax(m))
        a.plot([lo, hi], [lo, hi], color="0.5", lw=0.8, ls=":")
        sl = np.polyfit(xm.to_numpy(), m, 1)[0]
        a.text(0.04, 0.92, f"slope {sl:.2f}", transform=a.transAxes, fontsize=dk.MIN_PT)
        a.set_xlabel("tail model, decile mean (held out)")
        a.set_ylabel("observed " + YLAB[reg])
        a.set_title(f"{NAME[reg]}  ({n} mice)", loc="left", color=COL[reg])
    dk.finish(fig, (11, 3.7))
    return fig


def _r2(y, X):
    X = np.column_stack([np.ones(len(y))] + list(X))
    b, *_ = np.linalg.lstsq(X, y, rcond=None)
    e = y - X @ b
    return 1 - e.var() / y.var()


def variance_table(d):
    """Per site x session (in-sample OLS, intercept + trial_frac in every model): R2 gain over trial_frac of
    Q_chosen, tail, both; then averaged session -> site -> mouse."""
    rows_ = []
    for (reg, site, ses, subj), g in d[d["region"].isin(REG)].groupby(["region", "site", "session", "subject"]):
        if len(g) < 50:
            continue
        y = g["pre"].to_numpy(float); tf = g["trial_frac"].to_numpy(float)
        q = g["Q_chosen"].to_numpy(float); tl = g["tail_cue"].to_numpy(float)
        r0 = _r2(y, [tf])
        rq, rt, rb = _r2(y, [tf, q]) - r0, _r2(y, [tf, tl]) - r0, _r2(y, [tf, q, tl]) - r0
        rows_.append(dict(region=reg, site=site, session=ses, subject=subj, Q=rq, tail=rt, both=rb,
                          Q_after_tail=rb - rt, tail_after_Q=rb - rq, r_q_tail=np.corrcoef(q, tl)[0, 1] ** 2))
    v = pd.DataFrame(rows_)
    cols = ["Q", "tail", "both", "Q_after_tail", "tail_after_Q", "r_q_tail"]
    return v.groupby(["region", "subject", "site"])[cols].mean().groupby(["region", "subject"]).mean().reset_index()


def t9(vm):
    fig, axs = plt.subplots(1, 3, figsize=(11, 3.8), sharey=True)
    bars = [("Q", "Q alone"), ("tail", "tail alone"), ("both", "Q + tail"), ("Q_after_tail", "Q added\nto tail")]
    for a, reg in zip(axs, REG):
        g = vm[vm["region"] == reg]
        for i, (c, lab) in enumerate(bars):
            v = g[c].to_numpy(float) * 100
            col = "0.55" if c == "Q" else ("k" if c == "tail" else ("0.3" if c == "both" else COL[reg]))
            a.bar(i, v.mean(), color=col, alpha=0.35, width=0.7)
            a.scatter(np.full(len(v), i) + np.random.default_rng(i).uniform(-0.15, 0.15, len(v)), v, s=10,
                      color=col, zorder=3)
        a.set_xticks(range(len(bars))); a.set_xticklabels([b[1] for b in bars])
        a.set_title(f"{NAME[reg]}  ({len(g)} mice)", loc="left", color=COL[reg])
        a.axhline(0, color="k", lw=0.5)
    axs[0].set_ylabel("% of within-session variance\nof the pre-cue level")
    dk.finish(fig, (11, 3.8))
    return fig


def t10():
    m = pd.read_csv(os.path.join(S6, "s5_slope_mouse.csv"))
    m = m[m["nuisance"] == "trial_frac"]
    sets = [("none", "none"), ("lags + elapsed", "rewards 1–6\ntrials back\n+ elapsed time"),
            ("tail", "tail model\n(held out)")]
    fig, axs = plt.subplots(1, 3, figsize=(11, 3.8), sharey=True)
    for a, reg in zip(axs, REG):
        g = m[m["region"] == reg]
        piv = g.pivot_table(index="subject", columns="covset", values="rpe_unrew") * -1      # Q slope = -RPE slope
        for i, (cs, lab) in enumerate(sets):
            v = piv[cs].to_numpy(float)
            a.bar(i, v.mean(), color=COL[reg], alpha=0.3 if i else 0.6, width=0.7)
            a.errorbar(i, v.mean(), yerr=v.std(ddof=1) / np.sqrt(len(v)), color="k", capsize=3)
        for s_, row in piv.iterrows():
            a.plot(range(3), [row[cs] for cs, _ in sets], color="0.6", lw=0.6, alpha=0.7, marker="o", ms=2.5)
        a.axhline(0, color="k", lw=0.5)
        a.set_xticks(range(3)); a.set_xticklabels([s[1] for s in sets])
        a.set_title(f"{NAME[reg]}  ({len(piv)} mice)", loc="left", color=COL[reg])
    axs[0].set_ylabel("pre-cue level per unit Q\n(unrewarded trials, z per Q)")
    dk.finish(fig, (11, 3.8))
    return fig


def main():
    os.makedirs(OUT, exist_ok=True)
    d = rows()
    out = {}
    for name, f in (("t1_precue_by_q", lambda: t1(d)), ("t2_lick_kernels", t2), ("t3_kernels", t3),
                    ("t5_streaks", t5), ("t6_q_bins", lambda: t6(d)), ("t7_time_by_q", lambda: t7(d)),
                    ("t8_calibration", lambda: t8(d)), ("t10_slopes", t10)):
        fig = f()
        fig.savefig(os.path.join(OUT, name + ".png"), dpi=200)
        plt.close(fig)
    fig, info, g = t4(d)
    fig.savefig(os.path.join(OUT, "t4_example.png"), dpi=200); plt.close(fig)
    fig = t4b(g, info)
    fig.savefig(os.path.join(OUT, "t4b_trials.png"), dpi=200); plt.close(fig)
    out["example"] = info
    vm = variance_table(d)
    vm.to_csv(os.path.join(OUT, "variance_per_mouse.csv"), index=False)
    fig = t9(vm); fig.savefig(os.path.join(OUT, "t9_variance.png"), dpi=200); plt.close(fig)
    print(out)
    print(vm.groupby("region")[["Q", "tail", "both", "Q_after_tail", "tail_after_Q", "r_q_tail"]].mean().round(4))
    print(d.groupby("region").agg(trials=("pre", "size"), sessions=("session", "nunique"), mice=("subject", "nunique")))
    # figures added after the first pass (each run ad hoc at the time; same code)
    fig, _ = t0_post_outcome(); fig.savefig(os.path.join(OUT, "t0_post_outcome.png"), dpi=200); plt.close(fig)
    r, lags = psth_by_q()
    fig, info = fig_psth_by_q(r, lags); fig.savefig(os.path.join(OUT, "t_psth_q.png"), dpi=200); plt.close(fig)
    print(info)
    from fig.wip_2026_12_14 import tail_movement_control as tmc
    tmc.main()
    fig = fig_movement_control(); fig.savefig(os.path.join(OUT, "t11_movement_control.png"), dpi=200); plt.close(fig)
    fig, info = fig_tail_summary(); fig.savefig(os.path.join(OUT, "t12_tail_summary.png"), dpi=200); plt.close(fig)
    print(info)


def t0_post_outcome(lags=np.round(np.arange(-2.0, 20.0 + 1e-9, 0.05), 3)):
    """Lick rate (S-4 v2 licks: 40 ms refractory, choice lick kept; 0.5 s running mean) and bottom-camera ME
    after the outcome, rewarded vs unrewarded responded trials (kept: no auto water, not after it), each trial
    cut at the next go cue. Session means -> mouse means. Also the share of trials not yet cut."""
    from shared import movement_kernel as mk
    from shared import trial_table as s4
    recs = pickle.load(open(RECS, "rb"))
    rows_ = []
    for rec in recs:
        f = s4.trial_flags(rec["trials"])
        f = f[f["kept"] & f["responded"]]
        lick = pd.Series(mk.lick_rate(rec, keep_choice=True)[0]).rolling(10, center=True, min_periods=1).mean()
        for name, x in (("lick", lick.to_numpy()), ("me", np.asarray(rec["me"], float))):
            for rw, gg in f.groupby("rewarded"):
                M = s4.peri(x, rec["t0"], rec["fs"], gg["outcome"].to_numpy(float), gg["next_cue"].to_numpy(float), lags)
                rows_.append(dict(subject=str(rec["subject"]), session=rec["ses_idx"], var=name, rewarded=bool(rw),
                                  n=len(gg), mean=np.nanmean(M, 0), cover=np.mean(np.isfinite(M), 0)))
    r = pd.DataFrame(rows_)
    fig, axs = plt.subplots(2, 2, figsize=(11, 4.6), sharex=True, gridspec_kw=dict(height_ratios=[3, 1]))
    out = {}
    for j, (var, lab) in enumerate((("lick", "lick rate (licks/s)"), ("me", "movement (ME, SD above floor)"))):
        a = axs[0, j]
        for rw, col, nm in ((True, dk.REW, "rewarded"), (False, dk.UNR, "unrewarded")):
            g = r[(r["var"] == var) & (r["rewarded"] == rw)]
            mouse = g.groupby("subject")["mean"].apply(lambda s: np.nanmean(np.vstack(s), 0))
            m, se, n = st.mean_sem(np.vstack(mouse.to_numpy()))
            a.plot(lags, m, color=col, lw=2, label=nm)
            a.fill_between(lags, m - se, m + se, color=col, alpha=0.2, lw=0)
            cov = np.nanmean(np.vstack(g["cover"].to_numpy()), 0)
            axs[1, j].plot(lags, cov * 100, color=col, lw=1.5)
            out[(var, nm)] = dict(lags=lags, m=m, mice=_n(n), sessions=g.session.nunique(), trials=int(g.n.sum()))
        a.axvline(0, color="k", lw=0.7)
        a.set_ylabel(lab)
        a.set_title("licking" if var == "lick" else "face and body movement", loc="left")
        axs[1, j].set_xlabel("time from the outcome (s)")
        axs[1, j].set_ylabel("% trials\nbefore next cue")
        axs[1, j].set_ylim(0, 105)
        for k in (5, 10):
            axs[1, j].axvline(k, color="0.7", lw=0.5, ls=":"); a.axvline(k, color="0.7", lw=0.5, ls=":")
    axs[0, 0].legend(frameon=False, loc="upper right")
    axs[0, 0].set_xlim(-2, 20)
    dk.finish(fig, (11, 4.6))
    return fig, out


def psth_by_q(lags=np.round(np.arange(-3.0, 2.0 + 1e-9, 0.05), 3), guard_s=3.0):
    """Go-cue-aligned DA and NE (z, not baseline-subtracted) by within-session Q_chosen tercile, on stage 6's
    section 5 trials (``s5_ok``). Samples earlier than the previous outcome + ``guard_s`` are dropped, so the
    previous outcome's response is not in the trace. Site x session mean per tercile -> site -> mouse."""
    from shared import trial_table as s4
    d = rows()
    full = pd.read_parquet(os.path.join(S6, "s5_rows.parquet"), columns=["site", "session", "trial", "outcome"])
    full = full.sort_values(["site", "session", "trial"])
    full["prev_outcome"] = full.groupby(["site", "session"])["outcome"].shift(1)
    full["prev_trial_ok"] = full.groupby(["site", "session"])["trial"].shift(1) == full["trial"] - 1
    d = d.merge(full[["site", "session", "trial", "prev_outcome", "prev_trial_ok"]], on=["site", "session", "trial"])
    recs = {x["ses_idx"]: x for x in pickle.load(open(RECS, "rb"))}
    out = []
    for (reg, sig, site, ses, subj), g in d[d["region"].isin(["latNAcc", "PL"])].groupby(
            ["region", "signal", "site", "session", "subject"]):
        rec = recs.get(ses)
        if rec is None or sig not in rec["z"]:
            continue
        x = np.asarray(rec["z"][sig], float)
        cue = g["go_cue"].to_numpy(float)
        M = s4.peri(x, rec["t0"], rec["fs"], cue, np.full(len(cue), np.inf), lags)
        start = np.where(g["prev_trial_ok"], g["prev_outcome"].to_numpy(float) + guard_s, -np.inf)
        M[(cue[:, None] + lags[None, :]) < start[:, None]] = np.nan
        for q, gq in zip(range(3), [g["q3"].to_numpy() == k for k in range(3)]):
            if gq.sum() < 5:
                continue
            out.append(dict(region=reg, site=site, session=ses, subject=subj, q3=q, n=int(gq.sum()),
                            trace=np.nanmean(M[gq], 0), cover=np.mean(np.isfinite(M[gq]), 0)))
    return pd.DataFrame(out), lags


def fig_psth_by_q(r, lags):
    fig, axs = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True)
    info = {}
    for a, reg in zip(axs, ("latNAcc", "PL")):
        g = r[r["region"] == reg]
        for q, (lab, c) in TERC.items():
            gq = g[g["q3"] == q]
            site = gq.groupby(["subject", "site"])["trace"].apply(lambda s: np.nanmean(np.vstack(s), 0))
            mouse = site.groupby("subject").apply(lambda s: np.nanmean(np.vstack(s), 0))
            m, se, n = st.mean_sem(np.vstack(mouse.to_numpy()))
            a.plot(lags, m, color=c, lw=2, label=lab)
            a.fill_between(lags, m - se, m + se, color=c, alpha=0.2, lw=0)
            info[(reg, lab)] = dict(pre=float(np.nanmean(m[(lags >= -1) & (lags < 0)])), mice=_n(n),
                                    sites=gq.site.nunique(), sessions=gq.session.nunique(), trials=int(gq.n.sum()))
        a.axvspan(-1, 0, color="#ffd54f", alpha=0.35, lw=0)
        a.axvline(0, color="k", lw=0.7)
        a.axhline(0, color="0.6", lw=0.6, ls=":")
        a.set_xlim(lags[0], lags[-1])
        a.set_xlabel("time from the go cue (s)")
        a.set_title(f"{NAME[reg]}  ({info[(reg, 'high Q')]['mice']} mice)", loc="left", color=COL[reg])
    axs[0].set_ylabel("z (no baseline subtraction)")
    axs[0].legend(frameon=False, loc="upper left", title="Q tercile (within session)")
    dk.finish(fig, (11, 4.2))
    return fig, info


def fig_movement_control():
    """From ``tail_movement_control``: per mouse, Q slope of pre-cue DA under four covariate sets, and the tail's
    coefficient without and with the movement covariates."""
    m = pd.read_csv(os.path.join(OUT, "movement_control_mouse.csv"))
    m = m[m["region"] == "latNAcc"]
    sets = [("none", "none"), ("movement", "movement"), ("tail", "tail"), ("tail + movement", "tail +\nmovement")]
    fig, axs = plt.subplots(1, 2, figsize=(11, 4.0), gridspec_kw=dict(width_ratios=[2.2, 1]))
    a = axs[0]
    piv = m.pivot_table(index="subject", columns="set", values="q")
    for i, (s, lab) in enumerate(sets):
        v = piv[s].to_numpy(float)
        a.bar(i, v.mean(), color=dk.DA, alpha=0.65 if s in ("none", "movement") else 0.3, width=0.7)
        a.errorbar(i, v.mean(), yerr=v.std(ddof=1) / np.sqrt(len(v)), color="k", capsize=3)
    for _, rr_ in piv.iterrows():
        a.plot(range(4), [rr_[s] for s, _ in sets], color="0.6", lw=0.6, marker="o", ms=2.5)
    a.axhline(0, color="k", lw=0.5)
    a.set_xticks(range(4)); a.set_xticklabels([s[1] for s in sets])
    a.set_ylabel("pre-cue DA per unit Q (z)")
    a.set_title(f"value slope of pre-cue DA ({len(piv)} mice)", loc="left", color=dk.DA)
    b = axs[1]
    pt = m.pivot_table(index="subject", columns="set", values="tail")[["tail", "tail + movement"]]
    for i, s in enumerate(pt.columns):
        v = pt[s].to_numpy(float)
        b.bar(i, v.mean(), color="k", alpha=0.3, width=0.7)
        b.errorbar(i, v.mean(), yerr=v.std(ddof=1) / np.sqrt(len(v)), color="k", capsize=3)
    for _, rr_ in pt.iterrows():
        b.plot([0, 1], rr_.to_numpy(float), color="0.6", lw=0.6, marker="o", ms=2.5)
    b.axhline(1, color="0.5", lw=0.6, ls=":")
    b.set_xticks([0, 1]); b.set_xticklabels(["tail", "tail +\nmovement"])
    b.set_ylabel("tail coefficient")
    b.set_ylim(0, 1.15)
    b.set_title("tail weight", loc="left")
    dk.finish(fig, (11, 4.0))
    return fig


#: phasic peaks for scale (mean over mice, z, no baseline): DA go-cue response, mid-Q tercile (``fig_psth_by_q``),
#: and the choice-aligned reward response, middle rewarded RPE bin (``rpe_rachel_psth`` traces, raw)
CUE_PEAK, REWARD_PEAK = 2.45, 2.91


def _exp2(t, a1, t1, a2, t2):
    return a1 * np.exp(-t / t1) + a2 * np.exp(-t / t2)


def fig_tail_summary(iti=7.75):
    """What the DA tail is. (1) One reward: mean reward kernel (5-60 s, linear), a two-exponential fit to it with
    its fast and slow parts, and the part that licks as events take over (stage 6 section 7, all sessions).
    (2) Rewards in a row: the mean kernels summed for 1, 3 or 5 rewards ``iti`` s apart, then omissions at the same
    spacing. (3) Scale: the held-out tail at the go cue (session mean removed) across trials, against phasic peaks."""
    from scipy.optimize import curve_fit
    k = pd.read_csv(os.path.join(S6, "impulse_kernels.csv"))
    k = k[(k["model"] == "fir") & (k["region"] == "latNAcc")]
    H = {t: k[k["type"] == t].pivot_table(index="subject", columns="lag", values="h") for t in "RUN"}
    lagk = H["R"].columns.to_numpy(float)
    mR, seR, nR = st.mean_sem(H["R"].to_numpy(float))
    mU = np.nanmean(H["U"].to_numpy(float), 0)
    ev = pd.read_csv(os.path.join(S6, "ev_kernels_per_mouse.csv"))
    ev = ev[(ev["subset"] == "all sessions") & (ev["type"] == "R")]
    base = ev[ev["model"] == "base"].pivot_table(index="subject", columns="lag", values="h").mean().reindex(lagk)
    lick = ev[ev["model"] == "+lick"].pivot_table(index="subject", columns="lag", values="h").mean().reindex(lagk)
    p, _ = curve_fit(_exp2, lagk, mR, p0=(0.8, 6, 0.1, 30), bounds=([0, 0.5, 0, 10], [10, 15, 2, 300]))
    fig, axs = plt.subplots(1, 3, figsize=(13, 4.2), gridspec_kw=dict(width_ratios=[1.25, 1.25, 0.8]))
    a = axs[0]
    x = np.linspace(5, 60, 300)
    a.fill_between(lagk[lagk <= 60], lick[lagk <= 60], base[lagk <= 60], color=dk.REW, alpha=0.18, lw=0,
                   label="taken by licks as events")
    a.errorbar(lagk[lagk <= 60], mR[lagk <= 60], yerr=seR[lagk <= 60], fmt="o", color=dk.DA, ms=4, capsize=0,
               label="reward kernel (mean ± SEM)")
    a.plot(x, _exp2(x, *p), color="k", lw=2, label="two-exponential fit")
    a.plot(x, p[0] * np.exp(-x / p[1]), color="k", lw=1, ls="--", label=f"fast part, τ {p[1]:.1f} s")
    a.plot(x, p[2] * np.exp(-x / p[3]), color="k", lw=1, ls=":", label=f"slow part, τ {p[3]:.0f} s")
    a.axvspan(0, 5, color="0.92", lw=0)
    a.text(2.5, 0.22, "not modelled", ha="center", va="center", rotation=90, fontsize=dk.MIN_PT - 1, color="0.4")
    a.axhline(0, color="0.6", lw=0.6, ls=":")
    a.set_xlim(0, 60)
    a.set_xlabel("seconds after one reward")
    a.set_ylabel("added to DA (z)")
    a.set_title("1  what one reward leaves", loc="left")
    a.legend(frameon=False, loc="upper right", fontsize=dk.MIN_PT - 1)
    b = axs[1]
    # the model's own read-out: the summed tail at each following trial's pre-cue window (cue - 0.5 s), i.e.
    # outcome i at i * iti, its next cue at (i + 1) * iti - 0.15 s (median cue -> outcome)
    hR0 = lambda L: np.interp(np.maximum(L, 5), lagk, mR, right=0)
    hU0 = lambda L: np.interp(np.maximum(L, 5), lagk, mU, right=0)
    cols = {1: "#9ecae1", 3: "#4292c6", 5: "#08306b"}
    ntr = 14
    for nrew, c in cols.items():
        y = []
        for j in range(1, ntr + 1):                      # pre-cue window of trial j (outcomes 0..j-1 before it)
            T = j * iti - 0.15 - 0.5
            y.append(sum((hR0 if i < nrew else hU0)(T - i * iti) for i in range(j) if (j * iti - 0.15) - i * iti > 1.0))
        b.plot(range(1, ntr + 1), y, color=c, lw=2, marker="o", ms=4, label=f"{nrew} reward{'s' if nrew > 1 else ''}, then omissions")
        b.axvline(nrew + 0.5, color=c, lw=0.8, ls=":")
    b.axhline(0, color="0.6", lw=0.6, ls=":")
    b.set_xlim(0.5, ntr + 0.5)
    b.set_ylim(top=0.8)
    b.set_xticks([1, 5, 10, 14])
    b.set_xlabel(f"trial after the first reward (outcomes every {iti:.1f} s)")
    b.set_ylabel("predicted pre-cue tail (z)")
    b.set_title("2  rewards in a row, then omissions", loc="left")
    b.legend(frameon=False, loc="upper right")
    c_ = axs[2]
    d = pd.read_parquet(os.path.join(S6, "s5_rows.parquet"), columns=["region", "s5_ok", "tail_cue"])
    v = d[d["s5_ok"] & (d["region"] == "latNAcc")]["tail_cue"].to_numpy(float)
    lo, q25, med, q75, hi = np.percentile(v, [5, 25, 50, 75, 95])
    c_.bar(0, hi - lo, bottom=lo, width=0.5, color=dk.DA, alpha=0.25)
    c_.bar(0, q75 - q25, bottom=q25, width=0.5, color=dk.DA, alpha=0.6)
    c_.plot([-0.25, 0.25], [med, med], color="k", lw=1.5)
    c_.bar(1, CUE_PEAK, width=0.5, color="0.6")
    c_.bar(2, REWARD_PEAK, width=0.5, color=dk.REW)
    c_.set_xticks([0, 1, 2]); c_.set_xticklabels(["tail at\nthe cue", "cue\nresponse", "reward\nresponse"])
    c_.axhline(0, color="k", lw=0.5)
    c_.set_ylabel("z")
    c_.set_title("3  scale", loc="left")
    dk.finish(fig, (13, 4.2))
    info = dict(fit=dict(a_fast=p[0], tau_fast=p[1], a_slow=p[2], tau_slow=p[3]), mice=_n(nR),
                tail_pct=dict(p5=lo, p25=q25, p50=med, p75=q75, p95=hi), n_trials=len(v))
    return fig, info


if __name__ == "__main__":
    main()
