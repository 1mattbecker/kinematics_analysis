"""Supplementary figure. Left and right DA sites agree, and neither DA nor NE depends on the side of the choice.

All panels read ``paper_panels/laterality/`` (written by ``panel_laterality.py``); nothing is fitted here.

a  Correlation between the left and right lateral-NAc site of a mouse (9 mice with both sides): the whole-session
   trace and, across trials, the level before the go cue, the outcome response and their difference
   (``agreement.csv``).
b  The paper's main per-trial slopes on the left site against the right site, one dot per mouse (``site.csv``,
   all trials).
c  Outcome-aligned DA after a choice on the other side of the site (contra) and on the same side (ipsi), and the
   difference, for all mice and for the mice with both sides (``traces.parquet``).
d  Contra minus ipsi per mouse: the level before the go cue and the response in two windows; the slopes of panel b
   fitted on contra and on ipsi trials, and the coefficient of the contra spout's expected reward minus the ipsi
   spout's. Filled dots: mice with both sides, where the two sites have opposite contra sides; open: one site,
   where contra against ipsi is also right against left.
e  As c and d (windows) for NE; 8 of 9 mice have one site.

Run from ``code/dane``:  python -m fig.paper_2026_12.figS_laterality
"""
from __future__ import annotations

import numpy as np
from matplotlib.lines import Line2D

from fig.paper_2026_12 import fig4 as f4
from fig.paper_2026_12 import fig6 as f6
from fig.paper_2026_12 import paper_style as ps

PANEL = "laterality"
AGREEMENT = [("whole-session trace", "whole session"), ("level before the go cue", "before go cue"),
             ("response 0 to 2 s", "response 0–2 s"), ("response minus level before", "response − before")]
#: measure, label over a small axis (three lines), label on a slanted tick (two lines)
SLOPES = [("q_slope", "before go cue\non expected\nreward", "before go cue on\nexpected reward"),
          ("past_slope", "before go cue\non past-reward\nprediction", "before go cue on\npast-reward prediction"),
          ("q_given_past", "expected reward,\npast rewards\nin the model", "expected reward,\npast rewards in model"),
          ("rpe_rew", "response\non RPE,\nrewarded", "response on RPE,\nrewarded"),
          ("rpe_unrew", "response\non RPE,\nunrewarded", "response on RPE,\nunrewarded")]
WINDOWS = [("before the go cue", "before\ngo cue"), ("0 to 0.5 s, rewarded", "0–0.5 s\nrewarded"),
           ("0 to 0.5 s, unrewarded", "0–0.5 s\nunrewarded"), ("0.5 to 2 s, rewarded", "0.5–2 s\nrewarded"),
           ("0.5 to 2 s, unrewarded", "0.5–2 s\nunrewarded")]
VALUE = ("value by side", "expected reward,\ncontra − ipsi spout")
OUTCOMES = (("rewarded", ps.REW), ("unrewarded", ps.UNR))
SIGNAL = {"latNAcc": ("DA", ps.DA), "PL": ("NE", ps.NE)}
STYLE = [Line2D([], [], color="0.3", label="contra choice"), Line2D([], [], color="0.3", ls="--", label="ipsi choice")]
MICE = [Line2D([], [], marker="o", ls="", ms=3.5, color="0.3", label="both sides"),
        Line2D([], [], marker="o", ls="", ms=3.5, mfc="none", color="0.3", label="one side")]


def _table(name):
    return f6.panel_table(PANEL, name)


def _dots(ax, x, values, color, filled=None, seed=0, width=0.5):
    """One dot per mouse (open where ``filled`` is False) and a bar at the mean."""
    v = np.asarray(values, float)
    f = np.ones(len(v), bool) if filled is None else np.asarray(filled, bool)
    keep = np.isfinite(v)
    v, f = v[keep], f[keep]
    jit = np.random.default_rng(seed).uniform(-width / 4, width / 4, len(v))
    ax.scatter(x + jit[f], v[f], s=8, color=color, alpha=0.6, lw=0, zorder=2)
    ax.scatter(x + jit[~f], v[~f], s=8, facecolors="none", edgecolors=color, alpha=0.8, lw=0.6, zorder=2)
    ax.plot([x - width / 2, x + width / 2], [v.mean()] * 2, color="k", lw=1.4, zorder=3, solid_capstyle="butt")


def _contra_minus_ipsi(site, region):
    """mice x measure: contra minus ipsi, site -> mouse; and whether the mouse has both sides. The value-by-side
    column is the coefficient of the contra spout's expected reward minus the ipsi spout's (all trials)."""
    s = site[site.region == region]
    w = s[s.subset.isin(["contra", "ipsi"])].pivot_table(index=["mouse", "site", "measure"], columns="subset",
                                                         values="value").dropna()
    d = (w["contra"] - w["ipsi"]).groupby(["mouse", "measure"]).mean().unstack("measure")
    v = s[(s.subset == "all") & s.measure.isin(["q_contra", "q_ipsi"])].pivot_table(
        index=["mouse", "site"], columns="measure", values="value").dropna()
    d[VALUE[0]] = (v["q_contra"] - v["q_ipsi"]).groupby("mouse").mean()
    return d, s.groupby("mouse").both_sides.first().reindex(d.index)


# ---- panels ----------------------------------------------------------------------------------------------------
def panel_a(sf):
    a = _table("agreement.csv")
    if a is None:
        return f6.missing(sf)
    ax = sf.subplots()
    for i, (name, _) in enumerate(AGREEMENT):
        _dots(ax, i, a[a.measure == name].r, ps.DA, seed=i)
    ax.set_xticks(range(len(AGREEMENT)), [lab for _, lab in AGREEMENT], rotation=35, ha="right",
                  rotation_mode="anchor")
    ax.set_xlim(-0.6, len(AGREEMENT) - 0.4)
    ax.set_ylim(0, 1)
    ax.set_ylabel("correlation of left\nand right site")
    ax.set_title(f"DA, {a.mouse.nunique()} mice\nwith both sides", color=ps.DA)


def panel_b(sf):
    s = _table("site.csv")
    if s is None:
        return f6.missing(sf)
    s = s[(s.region == "latNAcc") & (s.subset == "all") & s.both_sides]
    axes = sf.subplots(1, len(SLOPES))
    for ax, (name, lab, _) in zip(axes, SLOPES):
        w = s[s.measure == name].pivot(index="mouse", columns="side", values="value").dropna()
        lo, hi = min(w.min().min(), 0), max(w.max().max(), 0)
        pad = 0.08 * (hi - lo)
        ax.plot([lo - pad, hi + pad], [lo - pad, hi + pad], color="0.6", lw=0.6, zorder=0)
        ax.scatter(w["L"], w["R"], s=9, color=ps.DA, alpha=0.7, lw=0)
        ax.set_xlim(lo - pad, hi + pad)
        ax.set_ylim(lo - pad, hi + pad)
        ax.set_aspect("equal")
        ax.locator_params(nbins=3)
        ax.set_title(lab, color="0.2", fontsize=ps.PT - 1)
        ax.set_xlabel("left site")
    axes[0].set_ylabel("right site\n(slope, z)")


def _traces(sf, region, with_subset):
    t = _table("traces.parquet")
    if t is None:
        return f6.missing(sf)
    name, col = SIGNAL[region]
    t = t[t.region == region]
    sets = [("all mice", t)] + ([("mice with both sides", t[t.both_sides])] if with_subset else [])
    axes = sf.subplots(1, 2 + len(sets))
    for ax, (outcome, oc_col) in zip(axes, OUTCOMES):
        for rel, ls in (("contra", "-"), ("ipsi", "--")):
            w = t[(t.outcome == outcome) & (t.rel == rel)].pivot(index="mouse", columns="time_s", values="value")
            ps.trace(ax, w, oc_col, ls=ls, band=rel == "contra")
        ps.event_line(ax)
        ps.zero_line(ax)
        ax.set_xlim(-2, 4)
        ax.set_title(f"{name}, {outcome}, {w.shape[0]} mice", color=col)
        ax.set_xlabel("time from outcome (s)")
    axes[0].set_ylabel(f"{name} (z)")
    axes[1].legend(handles=STYLE, loc="center right")
    for ax, (label, g) in zip(axes[2:], sets):
        for outcome, oc_col in OUTCOMES:
            w = g[g.outcome == outcome].pivot_table(index=["mouse", "time_s"], columns="rel", values="value")
            d = (w["contra"] - w["ipsi"]).unstack("time_s")
            ps.trace(ax, d, oc_col, outcome)
        ps.event_line(ax)
        ps.zero_line(ax)
        ax.set_xlim(-2, 4)
        ax.set_ylim(-0.6, 0.6)
        ax.set_title(f"{label}, {d.shape[0]}", color=col)
        ax.set_xlabel("time from outcome (s)")
    axes[2].set_ylabel("contra minus ipsi (z)")
    axes[2].legend(loc="lower right")


def panel_c(sf):
    _traces(sf, "latNAcc", with_subset=True)


def _difference_dots(ax, d, both, measures, color, ylabel):
    for i, m in enumerate(measures):
        _dots(ax, i, d[m[0]], color, filled=both, seed=i)
    ps.zero_line(ax)
    ax.set_xticks(range(len(measures)), [m[-1] for m in measures], rotation=35, ha="right", rotation_mode="anchor")
    ax.set_xlim(-0.6, len(measures) - 0.4)
    ax.set_ylabel(ylabel)


def panel_d(sf):
    s = _table("site.csv")
    if s is None:
        return f6.missing(sf)
    d, both = _contra_minus_ipsi(s, "latNAcc")
    left, right = sf.subplots(1, 2, width_ratios=[5, 6])
    _difference_dots(left, d, both, WINDOWS, ps.DA, "contra minus ipsi (z)")
    left.set_title(f"DA level, {len(d)} mice", color=ps.DA)
    left.legend(handles=MICE, loc="upper left", title="mouse has", title_fontsize=ps.PT - 1, alignment="left")
    _difference_dots(right, d, both, SLOPES + [VALUE], ps.DA, "contra minus ipsi (slope, z)")
    right.set_title("DA slopes", color=ps.DA)


def panel_e(sf):
    s = _table("site.csv")
    if s is None:
        return f6.missing(sf)
    left, right = sf.subfigures(1, 2, width_ratios=[2.6, 1.4])
    _traces(left, "PL", with_subset=False)
    d, both = _contra_minus_ipsi(s, "PL")
    ax = right.subplots()
    _difference_dots(ax, d, both, WINDOWS, ps.NE, "contra minus ipsi (z)")
    ax.set_title(f"NE level, {len(d)} mice", color=ps.NE)


PANELS = [("figS_laterality_a", panel_a, 2.0, ps.WIDTH * 0.4), ("figS_laterality_b", panel_b, 1.8, ps.WIDTH),
          ("figS_laterality_c", panel_c, 2.0, ps.WIDTH), ("figS_laterality_d", panel_d, 2.4, ps.WIDTH),
          ("figS_laterality_e", panel_e, 2.3, ps.WIDTH)]
ROWS = [(2.1, [(panel_a, 0.27), (panel_b, 0.73)]), (2.0, [(panel_c, 1)]), (2.4, [(panel_d, 1)]), (2.3, [(panel_e, 1)])]


def main():
    out = [ps.alone(fn, name, h, w) for name, fn, h, w in PANELS]
    out.append(f4.compose_rows(ROWS, "figS_laterality"))
    for o in out:
        print(o)


if __name__ == "__main__":
    main()
