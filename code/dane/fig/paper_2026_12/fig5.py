"""Fig 5. Past rewards account for most of the dependence of DA before the go cue on expected reward.

a  Level before the go cue by expected-reward bin (0.2 wide), recorded and predicted from past rewards for
   left-out sessions, and their difference; DA, with NE and motion energy beside it. ``fig_tail_deck.t6`` only
   plots; its aggregation is repeated here on ``fig_tail_deck.rows()`` (``precue_state/s5_rows``, comparison
   trials, session mean removed per site and session; mean per mouse and bin, then over mice).
b  DA before the go cue against time since the last reward, trials split in three by expected reward within the
   session: ``fig_tail_deck.t7``'s aggregation repeated on the same rows (mouse and bin cells with 20 or more
   trials; points with 5 or more mice). Below it, recorded minus predicted for the same cells: the three groups
   differ at 5 to 8 s (0.15 z between high and low, 15 of 15 mice) and not from 8 s on.
c  The trace a reward leaves in DA with outcomes only in the model, with motion-energy onsets added and with
   licks added: ``precue_state/ev_kernels_per_mouse`` (sessions with usable motion energy, reward term).
d  Slope of DA before the go cue on expected reward, one dot per mouse, with six sets of covariates. Trial
   summaries of movement and the prediction from past rewards: ``tail_deck/movement_control_mouse.csv`` (written by
   ``tail_movement_control.py``). The two "past licks" columns (2026-12-17) give movement the model form
   of the past-reward prediction (free-shape trace after each event, held out by session): stage 6 supporting T1,
   ``precue_state/supp_tail/t1_variant_mouse.csv``, built from every lick and motion-energy onset, and from those
   after unrewarded or no-response outcomes only (no reward consumed). Stars: Wilcoxon of the mouse slopes against 0.

DA is lateral NAc. No model is fitted here. Helpers shared with ``fig4.py`` are imported from it.

Run from ``code/dane``:  python -m fig.paper_2026_12.fig5
"""
from __future__ import annotations

import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from fig.paper_2026_12 import fig4 as f4
from fig.paper_2026_12 import paper_style as ps
from fig.wip_2026_12_14 import fig_tail_deck as td
from shared import stats as st

STAGE = "precue_state"
TAIL_DECK = os.path.join(ps.SCRATCH, "tail_deck")
MIN_TRIALS, MIN_MICE = 20, 5                              # panel b, as in fig_tail_deck.t7
TIME_BINS = ["5–8", "8–12", "12–20", "20–40", ">40"]      # fig_tail_deck.T_EDGES
MODELS = (("base", "outcomes only", ps.DA, "-"), ("+me", "+ motion-energy onsets", ps.ME, "--"),
          ("+lick", "+ licks", ps.LICK, "-"))
#: panel d columns: (source, set in the table, label). "deck" = tail_deck/movement_control_mouse.csv, "t1" = stage 6 T1
COVARIATES = (("deck", "none", "none"),
              ("deck", "movement", "movement measures"),
              ("t1", "every lick + ME onset (the movement tail)", "past licks"),
              ("t1", "licks + ME onsets after an unrewarded / no-response outcome",
               "past licks,\nunrewarded trials"),
              ("deck", "tail", "past rewards"),
              ("deck", "tail + movement", "past rewards +\nmovement measures"))


def by_mouse(d, by, col):
    """mice x ``by`` level: the mean of ``col`` over a mouse's trials at each level (``fig_tail_deck._mouse_curve``)."""
    return d.groupby(["subject", by])[col].mean().unstack(by)


def panel_a(sf):
    """Level before the go cue by expected reward: recorded, predicted, and recorded minus predicted."""
    d = f4.rows()
    axes = sf.subplots(2, 3, sharex=True, height_ratios=[1.6, 1], width_ratios=[1.7, 1, 1])
    for j, (reg, sig) in enumerate(f4.REGIONS):
        g = d[d.region == reg]
        top, bottom = axes[:, j]
        x = np.asarray(td.Q_MID)
        f4.binned(top, by_mouse(g, "qb", "pre_dm"), ps.SIGNAL_COLOR[sig], x=x)
        f4.binned(top, by_mouse(g, "qb", "tail_cue_dm"), "k", x=x, ls="--")
        f4.binned(bottom, by_mouse(g, "qb", "resid_dm"), ps.SIGNAL_COLOR[sig], x=x)
        for ax in (top, bottom):
            ps.zero_line(ax)
        f4._title(top, sig, g.subject.nunique())
        bottom.set_xlabel("expected reward")
        bottom.set_xlim(0, 1)
        bottom.set_xticks([0, 0.5, 1], ["0", "0.5", "1"])
    # one scale for the three signals, as in fig_tail_deck.t6: the sizes are the comparison
    lo = min(ax.get_ylim()[0] for ax in axes[0])
    hi = max(ax.get_ylim()[1] for ax in axes[0])
    for top, bottom in axes.T:
        top.set_ylim(lo, hi)
        bottom.set_ylim(lo / 2, hi / 2)
    axes[0, 0].set_ylabel("level before go cue\nminus session mean\n(z; motion energy: SD)")
    axes[1, 0].set_ylabel("recorded\nminus predicted")
    f4.recorded_predicted_legend(sf)


def panel_b(sf):
    """DA before the go cue by time since the last reward and expected reward (thirds within the session):
    recorded and predicted from past rewards (top), and recorded minus predicted (bottom)."""
    d = f4.rows()
    g = d[d.region == "latNAcc"]
    top, bottom = sf.subplots(2, 1, sharex=True, height_ratios=[1.7, 1])
    for q, lab in enumerate(f4.THIRDS):
        gq = g[g.q3 == q]
        count = gq.groupby(["subject", "tb"]).size().unstack("tb")
        for ax, col, ls, marker, alpha in ((top, "pre_dm", "-", "o", 0.2), (top, "tail_cue_dm", "--", None, 0.1),
                                           (bottom, "resid_dm", "-", "o", 0.2)):
            w = by_mouse(gq, "tb", col).where(count >= MIN_TRIALS)
            w = w.loc[:, w.notna().sum() >= MIN_MICE]
            f4.binned(ax, w, f4.THIRD_COLORS["DA"][q], label=lab if col == "pre_dm" else None, ls=ls, marker=marker,
                      alpha=alpha)
    for ax in (top, bottom):
        ps.zero_line(ax)
    bottom.set_xticks(range(len(TIME_BINS)), TIME_BINS)
    f4._title(top, "DA", g.subject.nunique())
    bottom.set_xlabel("time since last reward (s)")
    top.set_ylabel("DA before go cue\nminus session mean (z)")
    bottom.set_ylabel("recorded\nminus predicted")
    bottom.set_ylim(-0.2, 0.2)
    h = top.get_legend_handles_labels()[0]
    first = top.legend(handles=h, loc="upper right", title="expected reward", title_fontsize=ps.PT - 1)
    top.add_artist(first)
    top.legend(handles=[plt.Line2D([], [], color="0.45", label="recorded"),
                        plt.Line2D([], [], color="0.45", ls="--", label="predicted from\npast rewards")],
               loc="lower left", handlelength=2.2)
    sf.align_ylabels([top, bottom])


def panel_c(sf):
    """The trace a reward leaves in DA before later go cues, under three models."""
    k = ps.table(STAGE, "ev_kernels_per_mouse")
    k = k[(k.subset == "ME sessions") & (k.type == "R")]
    ax = sf.subplots()
    for model, lab, col, ls in MODELS:
        w = k[k.model == model].pivot(index="subject", columns="lag", values="h")
        f4.binned(ax, w, col, label=lab, ls=ls, marker=None)
    ps.zero_line(ax)
    f4.log_time(ax)
    ax.set_xlim(5, 300)
    f4._title(ax, "DA", w.shape[0])
    ax.set_xlabel("time since reward (s)")
    ax.set_ylabel("added to DA before\nthe go cue (z)")
    ax.legend(loc="upper right", title="in the model", title_fontsize=ps.PT - 1, alignment="left")


def panel_d(sf):
    """Slope of DA before the go cue on expected reward per mouse, by covariates."""
    src = {"deck": pd.read_csv(os.path.join(TAIL_DECK, "movement_control_mouse.csv")),
           "t1": ps.table(os.path.join(STAGE, "supp_tail"), "t1_variant_mouse")}
    src = {k: v[v.region == "latNAcc"] for k, v in src.items()}
    ax = sf.subplots()
    for i, (where, name, _) in enumerate(COVARIATES):
        q = src[where][src[where].set == name].q
        assert len(q) == 15, (name, len(q))
        ps.dots(ax, i, q, ps.DA, seed=i)
        ax.plot([i - 0.28, i + 0.28], [q.mean()] * 2, color="k", lw=1.0, zorder=3)
        ax.text(i, 1.0, ps.stars(st.wilcoxon_animals(q.to_numpy(float))[1]), transform=ax.get_xaxis_transform(),
                ha="center", va="bottom", fontsize=ps.PT - 1)
    ps.zero_line(ax)
    ax.set_xticks(range(len(COVARIATES)), [c[2] for c in COVARIATES], rotation=40, ha="right", rotation_mode="anchor",
                  fontsize=ps.PT - 1.5)
    ax.set_xlim(-0.6, len(COVARIATES) - 0.4)
    ax.set_title(f"DA, {src['deck'].subject.nunique()} mice", color=ps.DA, pad=12)
    ax.set_ylabel("slope of DA before go cue\non expected reward (z)")


SHARES = (0.36, 0.32, 0.32)
PANELS = [("fig5a", panel_a, 3.0, ps.WIDTH), ("fig5b", panel_b, 3.3, ps.WIDTH * 0.45),
          ("fig5c", panel_c, 2.7, ps.WIDTH * SHARES[1]), ("fig5d", panel_d, 2.7, ps.WIDTH * SHARES[2])]
ROWS = [(3.0, [(panel_a, 1)]), (3.0, [(panel_b, SHARES[0]), (panel_c, SHARES[1]), (panel_d, SHARES[2])])]


def main():
    out = [ps.alone(fn, name, h, w) for name, fn, h, w in PANELS]
    out.append(f4.compose_rows(ROWS, "fig5"))
    for o in out:
        print(o)


if __name__ == "__main__":
    main()
