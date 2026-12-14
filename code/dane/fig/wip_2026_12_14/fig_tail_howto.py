""""How the tail model works" figures for the reward-tail deck, on the example session of ``fig_tail_deck``.

h1 ``h1_one_trial``   one trial: the 90 s before its go cue, past outcomes, the pre-cue window being predicted, lags.
h2 ``h2_basis``       the tent basis (16 nodes, 5-300 s) and how weights on it make each kernel (the mouse's fit).
h3 ``h3_sum``         that trial's prediction: each past outcome's kernel value at its lag, summed, vs observed.
h4 ``h4_design``      the design matrix for 40 consecutive trials (rows = trials, columns = type x node), and y.

Kernels: stage 6's per-mouse ``fir`` kernels (``impulse_kernels.csv``, all sessions); the held-out fits use the same
design with kernels from the mouse's other sessions. The display offset (session mean of pre - tail) stands in for
the per-session intercept and trend.  Run from ``code/dane``:  python -m fig.wip_2026_12_14.fig_tail_howto
"""
from __future__ import annotations

import os
import pickle

import numpy as np
import pandas as pd

from analysis.precue_state import tent
from fig import fig_deck_2026_12 as dk
from fig.wip_2026_12_14 import fig_tail_deck as td

plt = dk.plt
KN = np.asarray(td.KNOTS, float)
TCOL = {t: c for t, (_, c) in td.TYPES.items()}
TLAB = {t: lab for t, (lab, _) in td.TYPES.items()}


def setup():
    d = td.rows()
    ses, sig, r, n = td.example_session(d)
    rec = next(x for x in pickle.load(open(td.RECS, "rb")) if x["ses_idx"] == ses)
    subj = str(rec["subject"])
    k = pd.read_csv(os.path.join(td.S6, "impulse_kernels.csv"))
    k = k[(k["model"] == "fir") & (k["region"] == "latNAcc") & (k["subject"].astype(str) == subj)]
    W = {t: k[k["type"] == t].sort_values("lag")["h"].to_numpy(float) for t in "RUN"}
    tr = rec["trials"]
    resp = (tr["animal_response"] < 2).to_numpy()
    rew = (tr["earned_reward"].astype(float).fillna(0) + tr["extra_reward"].astype(float).fillna(0)).to_numpy() > 0
    ev_t = np.where(resp, tr["reward_outcome_time_in_session"].to_numpy(float),
                    tr["goCue_start_time_in_session"].to_numpy(float))
    ev_c = np.where(rew, "R", np.where(resp, "U", "N"))
    g = d[(d["session"] == ses) & (d["signal"] == sig)].sort_values("trial").reset_index(drop=True)
    z = np.asarray(rec["z"][sig], float)
    t = rec["t0"] + np.arange(len(z)) / rec["fs"]
    zs = pd.Series(z).rolling(int(rec["fs"]), center=True, min_periods=1).mean().to_numpy()
    return dict(d=d, g=g, W=W, ev_t=ev_t, ev_c=ev_c, t=t, z=z, zs=zs, subj=subj, ses=ses)


def history(S, cue):
    """Past events counted for a trial with go cue ``cue``: before cue - 1 s, lag to cue - 0.5 s, <= 300 s."""
    T = cue - 0.5
    ok = np.isfinite(S["ev_t"]) & (S["ev_t"] < cue - 1.0) & (T - S["ev_t"] <= KN[-1])
    return T - S["ev_t"][ok], S["ev_c"][ok]


def row(S, cue):
    lag, c = history(S, cue)
    Wt = tent(lag, KN)
    return np.concatenate([Wt[c == ty].sum(0) for ty in "RUN"])


def contributions(S, cue):
    lag, c = history(S, cue)
    Wt = tent(lag, KN)
    v = np.array([Wt[i] @ S["W"][c[i]] for i in range(len(lag))])
    return lag, c, v


def pick_trial(S):
    """The example's trial: the one in the example window with the largest predicted tail."""
    g = S["g"]
    tails = np.array([contributions(S, cue)[2].sum() for cue in g["go_cue"]])
    i = int(np.nanargmax(np.where(g["go_cue"].between(1019, 1265), tails, -np.inf)))
    off = np.nanmean(g["pre"].to_numpy(float) - tails)
    return i, tails, off


def h1(S, i):
    g = S["g"]; cue = g.loc[i, "go_cue"]
    fig, a = plt.subplots(figsize=(11, 4.0))
    m = (S["t"] >= cue - 90) & (S["t"] <= cue + 1.5)
    x = S["t"][m] - cue
    a.plot(x, S["z"][m], color=td.dk.DA, lw=0.5, alpha=0.25)
    a.plot(x, S["zs"][m], color=td.dk.DA, lw=1.3)
    a.axvspan(-1, 0, color="#ffd54f", alpha=0.6, lw=0)
    a.annotate("predicted: mean DA\n1 s before the go cue", xy=(-0.5, g.loc[i, "pre"]), xytext=(-25, 4.2),
               fontsize=dk.MIN_PT, arrowprops=dict(arrowstyle="->", color="0.3"))
    a.axvline(0, color="k", lw=0.8)
    a.text(0.3, 5.2, "go cue", fontsize=dk.MIN_PT)
    lag, c = history(S, cue)
    ymin = -2.2
    for L, ty in zip(lag, c):
        xe = -0.5 - L
        if xe < -90:
            continue
        a.plot([xe, xe], [ymin, ymin + 0.5], color=TCOL[ty], lw=3 if ty == "R" else 2)
    rec = sorted([(L, ty) for L, ty in zip(lag, c) if L <= 40])[:3]
    for k_, (L, ty) in enumerate(rec):
        y = ymin - 0.35 - 0.45 * k_
        a.annotate("", xy=(-0.5 - L, y), xytext=(-0.5, y), arrowprops=dict(arrowstyle="<->", color="0.35", lw=0.8))
        a.text(-0.5 - L / 2, y + 0.07, f"{L:.0f} s", ha="center", fontsize=dk.MIN_PT - 1, color="0.25")
    a.set_xlim(-90, 1.5); a.set_ylim(ymin - 1.6, 5.8)
    a.set_xlabel("time from this trial’s go cue (s)")
    a.set_ylabel("DA (z)")
    hh = [plt.Line2D([], [], color=TCOL[t], lw=3) for t in "RU"]
    a.legend(hh, ["reward", "no reward"], frameon=False, loc="upper left", ncol=2)
    dk.finish(fig, (11, 4.0))
    return fig


def h2(S):
    fig, axs = plt.subplots(1, 2, figsize=(11, 3.9))
    xs = np.exp(np.linspace(np.log(5), np.log(300), 600))
    B = tent(xs, KN)
    a = axs[0]
    for k in range(len(KN)):
        a.plot(xs, B[:, k], color="0.45", lw=1)
    a.plot(KN, np.ones_like(KN), "o", color="k", ms=3)
    a.set_title("16 tents, one per node", loc="left")
    a.set_ylabel("weight of a lag on each node")
    b = axs[1]
    for ty in "RUN":
        b.plot(xs, B @ S["W"][ty], color=TCOL[ty], lw=2.2, label=TLAB[ty])
        b.plot(KN, S["W"][ty], "o", color=TCOL[ty], ms=4)
    b.axhline(0, color="0.6", lw=0.6, ls=":")
    b.set_title(f"kernel = fitted value at each node, joined (mouse {S['subj']})", loc="left")
    b.set_ylabel("added to pre-cue DA (z)")
    b.legend(frameon=False, loc="upper right")
    for a in axs:
        a.set_xscale("log"); a.set_xlim(5, 300)
        a.set_xticks([5, 10, 20, 50, 100, 300]); a.set_xticklabels(["5", "10", "20", "50", "100", "300"])
        a.set_xlabel("seconds since the outcome (log)")
    dk.finish(fig, (11, 3.9))
    return fig


def h3(S, i, off):
    g = S["g"]; cue = g.loc[i, "go_cue"]
    lag, c, v = contributions(S, cue)
    fig, axs = plt.subplots(1, 2, figsize=(11, 4.0), gridspec_kw=dict(width_ratios=[1.35, 1]))
    a = axs[0]
    xs = np.exp(np.linspace(np.log(5), np.log(300), 600))
    B = tent(xs, KN)
    for ty in "RU":
        a.plot(xs, B @ S["W"][ty], color=TCOL[ty], lw=1.8, alpha=0.8, label=TLAB[ty] + " kernel")
    for L, ty, val in zip(lag, c, v):
        a.plot(max(L, 5), val, "o", color=TCOL[ty], ms=7, mec="k", mew=0.6)
    a.axhline(0, color="0.6", lw=0.6, ls=":")
    a.set_xscale("log"); a.set_xlim(4.5, 300)
    a.set_xticks([5, 10, 20, 50, 100, 300]); a.set_xticklabels(["5", "10", "20", "50", "100", "300"])
    a.set_xlabel("seconds from each past outcome to this window (log)")
    a.set_ylabel("contribution (z)")
    a.set_title("each past outcome, read off its kernel", loc="left")
    a.legend(frameon=False, loc="upper right")
    b = axs[1]
    order = np.argsort(lag)
    top = order[:8]
    labels = [f"{TLAB[c[j]]}, {lag[j]:.0f} s ago" for j in top]
    vals = list(v[top])
    rest = v[order[8:]].sum()
    labels += [f"{len(order) - 8} older outcomes", "session offset", "prediction (sum)", "observed"]
    vals += [rest, off, v.sum() + off, g.loc[i, "pre"]]
    cols = [TCOL[c[j]] for j in top] + ["0.6", "0.8", "k", td.dk.DA]
    y = np.arange(len(vals))[::-1]
    b.barh(y, vals, color=cols, height=0.7)
    for yy, val in zip(y, vals):
        b.text(val + (0.02 if val >= 0 else -0.02), yy, f"{val:+.2f}", va="center",
               ha="left" if val >= 0 else "right", fontsize=dk.MIN_PT - 1)
    b.set_yticks(y); b.set_yticklabels(labels, fontsize=dk.MIN_PT - 1)
    b.axvline(0, color="k", lw=0.6)
    b.axhline(y[-3] + 0.5, color="0.5", lw=0.6, ls=":")
    lo = min(vals) - 0.25; hi = max(vals) + 0.3
    b.set_xlim(min(lo, -0.1), hi)
    b.set_xlabel("z")
    b.set_title("added up", loc="left")
    dk.finish(fig, (11, 4.0))
    return fig, dict(trial=int(g.loc[i, "trial"]), pred=float(v.sum() + off), obs=float(g.loc[i, "pre"]),
                     n_events=int(len(v)), offset=float(off))


def h4(S, i):
    g = S["g"]
    lo = max(0, i - 30); idx = range(lo, lo + 40)
    X = np.array([row(S, g.loc[j, "go_cue"]) for j in idx])
    y = g.loc[list(idx), "pre"].to_numpy(float)
    fig, axs = plt.subplots(1, 2, figsize=(11, 4.6), gridspec_kw=dict(width_ratios=[12, 1]))
    a = axs[0]
    im = a.imshow(X, aspect="auto", cmap="Greys", vmin=0, vmax=2.0, interpolation="nearest")   # clipped at 2
    for k, ty in enumerate("RUN"):
        a.axvline(16 * k - 0.5, color="w" if k else "k", lw=2)
        a.text(16 * k + 7.5, -1.6, f"{TLAB[ty]} nodes 5 → 300 s", ha="center", color=TCOL[ty],
               fontsize=dk.MIN_PT)
    a.set_xticks([0, 8, 15, 24, 31, 40, 47]); a.set_xticklabels(["5", "27", "300", "27", "300", "27", "300"])
    a.set_yticks([0, 39]); a.set_yticklabels([f"trial {g.loc[lo, 'trial']}", f"trial {g.loc[lo + 39, 'trial']}"])
    a.set_xlabel("columns: summed tent weights of the past outcomes of each type (s since outcome)")
    a.set_ylim(39.5, -2.5)
    cb = fig.colorbar(im, ax=a, fraction=0.025, pad=0.01)
    cb.set_label("summed weight (clipped at 2)")
    b = axs[1]
    b.imshow(y[:, None], aspect="auto", cmap="RdBu_r", vmin=-1.5, vmax=1.5, interpolation="nearest")
    b.set_xticks([0]); b.set_xticklabels(["pre-cue\nDA"]); b.set_yticks([])
    b.set_ylim(39.5, -2.5)
    dk.finish(fig, (11, 4.6))
    return fig


def main():
    os.makedirs(td.OUT, exist_ok=True)
    S = setup()
    i, tails, off = pick_trial(S)
    f = h1(S, i); f.savefig(os.path.join(td.OUT, "h1_one_trial.png"), dpi=200); plt.close(f)
    f = h2(S); f.savefig(os.path.join(td.OUT, "h2_basis.png"), dpi=200); plt.close(f)
    f, info = h3(S, i, off); f.savefig(os.path.join(td.OUT, "h3_sum.png"), dpi=200); plt.close(f)
    f = h4(S, i); f.savefig(os.path.join(td.OUT, "h4_design.png"), dpi=200); plt.close(f)
    r = np.corrcoef(S["g"]["pre"], tails)[0, 1]
    print(info, "r(pre, all-session kernel tail) =", round(r, 3))


if __name__ == "__main__":
    main()
