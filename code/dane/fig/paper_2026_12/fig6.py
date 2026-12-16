"""Fig 6. NE is graded by RPE within an outcome, and movement accounts for about a third of it.

Drawn from stored tables; no analysis here.

a  schematic, no data: RPE = 1 - expected reward (rewarded), -expected reward (unrewarded), six RPE groups.
b  ``rpe_rachel/traces.csv`` (``kind == "raw"``, region PL) and ``precue.csv``: choice-aligned NE per RPE group
   and the level before the go cue per group. The tables hold one row per site (the mean of its sessions,
   ``rpe_rachel_psth.traces``); here site -> mouse, then mean and SEM over the 9 mice
   (``fig_rpe_mock._psth_row`` drew mean and SEM over the 10 sites).
c  new, ``paper_panels/fig6c/traces.parquet`` (``panel_6c.py``): lick rate (per 50 ms bin, not smoothed; the
   choice lick alone is 20 licks/s at 0) and motion energy per RPE group.
d  new, ``paper_panels/fig6d/traces.parquet`` (``panel_6d.py``): NE of the lowest and highest RPE group of each
   outcome as recorded, predicted from movement, and the remainder.
e  ``outcome_coding``: RPE slope of the 0-2 s response per mouse with no control (``window_mouse``, covariate
   set ``none``), movement covariates (``window_mouse``, ``ME post + pre + licks``), the movement model
   (``kernel_fits``, ``iti_me_lick`` remainder; session -> site -> mouse) and movement-matched trials
   (``match_slopes``, default variant, ``matched``; session -> site -> mouse). Stars from ``methods_summary``
   (Wilcoxon over mice); the per-mouse values are checked against its means.
f  ``outcome_coding/lag_summary``: RPE slope of NE at each time from the choice (mean and SEM over mice as
   stored), all trials and trials with reaction time above 0.3 s; times with all 9 mice only.

For the slides only (not in the assembled figure): ``fig6_shared``, the variance of NE's response that goes with
movement only, with RPE only and with both (``paper_panels/ne_partition``, written by ``panel_ne_partition.py``).

The six RPE groups are read by their index only: 0-2 unrewarded, 3-5 rewarded, thirds of the RPE range within
the outcome (``GROUP_OUTCOME``, ``GROUP_LABELS``). Nothing here depends on trial counts, so the figure can be
rerun unchanged when the tables are regenerated. In the tables as first stored, group 3 also held the
unrewarded trials with RPE exactly 0 (``docs/dane_results/new_panels_report.md``); that is fixed where the
tables are made, not here. ``GROUP_COLORS`` is the one colour ramp for both Fig 6 and Fig 7.

Helpers that ``paper_style`` lacks, defined here and used by ``fig7.py``: ``GROUP_COLORS`` / ``GROUP_LABELS`` /
``GROUP_OUTCOME`` / ``EDGES``, ``shade``, ``group_traces``, ``group_precue``, ``group_axis``, ``group_legend``,
``panel_table`` / ``missing``, ``star_row``, ``top_labels``, ``compose_rows`` (panels side by side in a row).

Run from ``code/dane``:  python -m fig.paper_2026_12.fig6
"""
from __future__ import annotations

import functools
import os

import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

from fig.paper_2026_12 import paper_style as ps

OC = "outcome_coding"
RACHEL = os.path.join(ps.SCRATCH, "rpe_rachel")
PANEL_TABLES = os.path.join(ps.SCRATCH, "paper_panels")       # tables of the new panels (panel_*.py)
CHOICE_X = "time from choice (s)"


def shade(color, f):
    """``color`` mixed with white (f < 0) or black (f > 0) by ``|f|``."""
    c = np.array(mcolors.to_rgb(color))
    return mcolors.to_hex(c + (1 - c) * -f if f < 0 else c * (1 - f))


#: the six RPE groups by index: 0-2 unrewarded, 3-5 rewarded, each a third of the outcome's RPE range
EDGES = np.array([-1, -2 / 3, -1 / 3, 0, 1 / 3, 2 / 3, 1])
GROUP_LABELS = ["−1 to −0.67", "−0.67 to −0.33", "−0.33 to 0", "0 to 0.33", "0.33 to 0.67", "0.67 to 1"]
GROUP_OUTCOME = ["unrewarded"] * 3 + ["rewarded"] * 3
#: one light-to-dark ramp per outcome, darker = higher RPE: three greys (unrewarded), three ochres (rewarded)
GROUP_COLORS = [shade(ps.UNR, -0.45), ps.UNR, shade(ps.UNR, 0.6), shade(ps.REW, -0.5), ps.REW, shade(ps.REW, 0.5)]


# ---- stored tables -----------------------------------------------------------------------------------
@functools.lru_cache(None)
def _rachel(name):
    return pd.read_csv(os.path.join(RACHEL, name))


def group_traces(region, kind):
    """``{group: mice x time}`` of the choice-aligned traces; site rows of ``traces.csv`` averaged per mouse."""
    t = _rachel("traces.csv")
    t = t[(t.region == region) & (t.kind == kind)]
    site = t.pivot_table(index=["bin", "subject", "site"], columns="lag_s", values="value")
    mouse = site.groupby(level=["bin", "subject"]).mean()
    return {k: mouse.xs(k, level="bin") for k in range(6)}


def group_precue(region):
    """mice x group: level before the go cue (-1 to 0 s); site rows of ``precue.csv`` averaged per mouse."""
    p = _rachel("precue.csv")
    return p[p.region == region].groupby(["subject", "bin"]).pre.mean().unstack("bin")


def panel_table(panel, name):
    """A table of one of the new panels, or None while it has not been downloaded."""
    path = os.path.join(PANEL_TABLES, panel, name)
    if not os.path.exists(path):
        return None
    return pd.read_parquet(path) if name.endswith(".parquet") else pd.read_csv(path)


def missing(sf):
    ax = sf.subplots()
    ax.set_xticks([])
    ax.set_yticks([])
    ax.text(0.5, 0.5, "table not downloaded", transform=ax.transAxes, ha="center", va="center", color="0.4")


# ---- drawing helpers ---------------------------------------------------------------------------------
def group_axis(ax):
    """x axis of a per-group summary: the six groups named by their RPE range, the outcome above."""
    ax.set_xticks(range(6), GROUP_LABELS, rotation=40, ha="right", rotation_mode="anchor")
    ax.set_xlim(-0.6, 5.6)
    ax.set_xlabel("RPE")
    ax.axvline(2.5, color="0.8", lw=0.6)
    top_labels(ax, [1, 4], ["unrewarded", "rewarded"], pad=2)


def group_legend(ax, groups=range(6), **kw):
    """Legend of the RPE groups: their RPE range under the outcome."""
    h = []
    for outcome in ("unrewarded", "rewarded"):
        ks = [k for k in groups if GROUP_OUTCOME[k] == outcome]
        if ks:
            h.append(Line2D([], [], ls="none", label=f"{outcome}, RPE"))
            h += [Line2D([], [], color=GROUP_COLORS[k], label=GROUP_LABELS[k]) for k in ks]
    return ax.legend(handles=h, **kw)


def star_row(ax, x, p):
    """Stars or n.s. above a dot column, outside the layout (as ``fig1.panel_d``)."""
    ax.text(x, 1.0, ps.stars(p), transform=ax.get_xaxis_transform(), ha="center", va="bottom",
            fontsize=ps.PT - 1).set_in_layout(False)


def top_labels(ax, at, labels, pad=9):
    """Group names above an axis (as ``fig1.panel_d``); ``pad`` 9 leaves room for a row of stars."""
    top = ax.secondary_xaxis("top")
    top.set_xticks(at, labels)
    top.tick_params(length=0, pad=pad, labelcolor="0.4", labelsize=ps.PT)
    top.spines["top"].set_visible(False)


def compose_rows(rows, heights, name, letters="abcdefgh"):
    """Like ``paper_style.compose`` with several panels in a row: ``rows`` is a list of rows, each a list of
    (panel function, relative width); a panel function of None leaves its place empty."""
    ps.setup()
    fig = plt.figure(figsize=(ps.WIDTH, sum(heights)), layout="constrained")
    letters = iter(letters)
    for row_sf, row in zip(np.atleast_1d(fig.subfigures(len(rows), 1, height_ratios=heights)), rows):
        for sf, (panel, _) in zip(np.atleast_1d(row_sf.subfigures(1, len(row), width_ratios=[w for _, w in row])), row):
            if panel is not None:
                panel(sf)
                ps.letter(sf, next(letters))
    return ps.save(fig, name)


# ---- panels ------------------------------------------------------------------------------------------
def panel_a(sf):
    """RPE against expected reward for the two outcomes; the six RPE groups."""
    ax = sf.subplots()
    for k, (lo, hi) in enumerate(zip(EDGES[:-1], EDGES[1:])):
        q = np.array([1 - hi, 1 - lo]) if lo >= 0 else np.array([-hi, -lo])     # expected reward of this RPE range
        ax.plot(q, (1 - q) if lo >= 0 else -q, color=GROUP_COLORS[k], lw=2.2, solid_capstyle="butt")
        ax.axhspan(lo, hi, xmin=0.955, xmax=1.0, color=GROUP_COLORS[k], lw=0)
    ps.zero_line(ax)
    ax.set_xlim(0, 1.07)
    ax.set_xticks([0, 0.5, 1])
    ax.set_yticks(EDGES, ["−1", "−0.67", "−0.33", "0", "0.33", "0.67", "1"])
    ax.set_xlabel("expected reward")
    ax.set_ylabel("RPE")
    h = [Line2D([], [], color=ps.REW, lw=2.2, label="rewarded: RPE = 1 − expected reward"),
         Line2D([], [], color=ps.UNR, lw=2.2, label="unrewarded: RPE = −expected reward")]
    ax.legend(handles=h, loc="lower left", bbox_to_anchor=(-0.02, 1.02))


def panel_b(sf):
    """Choice-aligned NE per RPE group, and its level before the go cue."""
    axes = sf.subplots(1, 2, width_ratios=[1.7, 1])
    w = group_traces("PL", "raw")
    ax = axes[0]
    for k in range(6):
        ps.trace(ax, w[k], GROUP_COLORS[k])
    ps.event_line(ax)
    ax.set_xlim(-1, 4)
    ax.set_title(f"NE, {w[0].shape[0]} mice", color=ps.NE)
    ax.set_xlabel(CHOICE_X)
    ax.set_ylabel("NE (z)")
    ax = axes[1]
    pre = group_precue("PL")
    for k in range(6):
        ps.dots(ax, k, pre[k], GROUP_COLORS[k], seed=k)
    ps.zero_line(ax)
    group_axis(ax)
    ax.set_ylabel("NE before the go cue (z)")


def panel_c(sf):
    """Lick rate and motion energy per RPE group, choice-aligned (new panel)."""
    t = panel_table("fig6c", "traces.parquet")
    if t is None:
        return missing(sf)
    axes = sf.subplots(1, 2)
    for ax, (measure, title, ylabel) in zip(axes, (("lick rate", "lick rate", "licks per s"),
                                                   ("ME", "motion energy", "SD above session floor"))):
        d = t[t.measure == measure]
        for k in range(6):
            ps.trace(ax, d[d.rpe_bin == k].pivot(index="mouse", columns="time_s", values="value"), GROUP_COLORS[k])
        ps.event_line(ax)
        ax.set_xlim(-1, 4)
        ax.set_title(f"{title}, {d.mouse.nunique()} mice", color=ps.ME if measure == "ME" else "k")
        ax.set_xlabel(CHOICE_X)
        ax.set_ylabel(ylabel)
    group_legend(axes[1], loc="center left", bbox_to_anchor=(1.03, 0.5))


def panel_d(sf):
    """NE of the lowest and highest RPE group of each outcome: recorded, predicted from movement, remainder
    (new panel)."""
    t = panel_table("fig6d", "traces.parquet")
    if t is None:
        return missing(sf)
    axes = sf.subplots(1, 3, sharey=True)
    groups = sorted(t.rpe_bin.unique())                       # lowest and highest RPE group of each outcome
    titles = (("observed", f"NE as recorded, {t.mouse.nunique()} mice"), ("predicted", "predicted from movement"),
              ("remainder", "recorded minus predicted"))
    for ax, (kind, title) in zip(axes, titles):
        d = t[t.trace == kind]
        for k in groups:
            ps.trace(ax, d[d.rpe_bin == k].pivot(index="mouse", columns="time_s", values="value"), GROUP_COLORS[k])
        ps.event_line(ax)
        ps.zero_line(ax)
        ax.set_xlim(-1, 4)
        ax.set_title(title, color=ps.NE)
        ax.set_xlabel(CHOICE_X)
    axes[0].set_ylabel("NE (z)")
    group_legend(axes[2], groups, loc="center left", bbox_to_anchor=(1.03, 0.5))


#: panel e: label, and the method's name in ``methods_summary`` with its ``nuisance`` value
METHODS = [("no control", "covariates: none", "trial_frac"),
           ("movement covariates", "covariates: ME post + pre + licks", "trial_frac"),
           ("movement model", "kernel: ITI, ME + licks (default)", "trial_frac"),
           ("matched trials", "matching: matched slope", "(none: simple slope)")]
OUTCOMES = [("rewarded", "rpe_rew", ps.REW), ("unrewarded", "rpe_unrew", ps.UNR)]


def method_slopes(convention):
    """Per-mouse RPE slope of NE (0-2 s) for the four methods: ``{(term, label): (values, p)}``.

    ``convention`` is ``post`` (response as recorded) or ``change`` (minus the level before the cue).
    """
    wm, kf, mt, ms = (ps.table(OC, n) for n in ("window_mouse", "kernel_fits", "match_slopes", "methods_summary"))
    wm = wm[(wm.region == "PL") & (wm.window == "full_0_2") & (wm.nuisance == "trial_frac") & (wm.convention == convention)]
    kf = kf[(kf.region == "PL") & (kf.variant == "iti_me_lick") & (kf.kind == "resid") & (kf.nuisance == "trial_frac")
            & (kf.convention == convention) & (kf.window == "full_0_2")]
    kf = kf.groupby(["subject", "site"])[["rpe_rew", "rpe_unrew"]].mean().groupby("subject").mean()
    mt = mt[(mt.region == "PL") & (mt.variant == "ME pre + post + licks (default)") & (mt.convention == convention)
            & (mt.window == "full_0_2")]
    mt = mt.groupby(["outcome", "subject", "site"]).matched.mean().groupby(["outcome", "subject"]).mean()
    ms = ms[(ms.region == "PL") & (ms.convention == convention)]
    out = {}
    for outcome, term, _ in OUTCOMES:
        values = [wm[wm.covset == "none"][term], wm[wm.covset == "ME post + pre + licks"][term], kf[term], mt[outcome]]
        for (label, method, nuisance), v in zip(METHODS, values):
            s = ms[(ms.method == method) & (ms.nuisance == nuisance) & (ms.term == term)].iloc[0]
            v = np.asarray(v, float)
            assert len(v) == s.n_mice and np.isclose(v.mean(), s["mean"], atol=1e-6), (convention, term, label)
            out[term, label] = (v, s.p)
    return out


def panel_e(sf):
    """RPE slope of NE per mouse under four movement controls; response as recorded, and minus the level
    before the cue."""
    axes = sf.subplots(1, 2, sharey=True)
    n_m = len(METHODS)
    for ax, (convention, title) in zip(axes, (("post", "NE as recorded"), ("change", "NE minus level before the cue"))):
        sl = method_slopes(convention)
        for g, (outcome, term, col) in enumerate(OUTCOMES):
            for i, (label, _, _) in enumerate(METHODS):
                v, p = sl[term, label]
                x = g * (n_m + 0.6) + i
                ps.dots(ax, x, v, col, seed=i)
                star_row(ax, x, p)
        ps.zero_line(ax)
        ax.axvline(n_m - 0.2, color="0.8", lw=0.6)
        at = [g * (n_m + 0.6) + i for g in range(2) for i in range(n_m)]
        ax.set_xticks(at, [m[0] for m in METHODS] * 2, rotation=35, ha="right", rotation_mode="anchor")
        ax.set_xlim(-0.7, at[-1] + 0.7)
        top_labels(ax, [(n_m - 1) / 2, n_m + 0.6 + (n_m - 1) / 2], [o[0] for o in OUTCOMES])
        ax.set_title(f"{title}, {len(v)} mice", color=ps.NE, pad=24)
    axes[0].set_ylabel("RPE slope, 0–2 s after choice\n(z per unit RPE)")


def panel_f(sf):
    """RPE slope of NE at each time from the choice: all trials and trials with reaction time above 0.3 s."""
    ls = ps.table(OC, "lag_summary")
    ls = ls[(ls.region == "PL") & (ls["align"] == "choice") & (ls.nuisance == "trial_frac") & (ls.convention == "post")]
    axes = sf.subplots(1, 2, sharey=True)
    for ax, (outcome, _, _) in zip(axes, OUTCOMES):
        for subset, label, style in (("all", "all trials", dict(ls="-", color=ps.NE)),
                                     ("rt>0.3", "reaction time > 0.3 s", dict(ls="-", color=shade(ps.NE, 0.65)))):
            d = ls[(ls.subset == subset) & (ls.outcome == outcome)].dropna(subset=["mean"])
            d = d[d.n_mice == d.n_mice.max()]                   # times at which every mouse has a slope
            ax.fill_between(d.lag, d["mean"] - d["sem"], d["mean"] + d["sem"], color=style["color"], alpha=0.2, lw=0)
            ax.plot(d.lag, d["mean"], label=label, **style)
        ps.event_line(ax)
        ps.zero_line(ax)
        ax.set_xlim(-0.5, 3)
        ax.set_title(f"NE, {outcome}, {int(d.n_mice.max())} mice", color=ps.NE)
        ax.set_xlabel(CHOICE_X)
    axes[0].set_ylabel("RPE slope\n(z per unit RPE)")
    axes[1].legend(loc="upper right")


PANELS = [("fig6a", panel_a, 2.1, 2.5), ("fig6b", panel_b, 2.1, 4.7), ("fig6c", panel_c, 1.7, ps.WIDTH),
          ("fig6d", panel_d, 1.7, ps.WIDTH), ("fig6e", panel_e, 2.4, ps.WIDTH), ("fig6f", panel_f, 1.7, ps.WIDTH)]


# ---- slide panel: movement and RPE in NE's response, shared and own ----------------------------------------
PARTS = [("only_movement", "movement\nonly", ps.ME), ("shared", "shared", "0.55"), ("only_rpe", "RPE\nonly", ps.NE)]


def panel_shared(sf):
    """Variance of NE's response 0-2 s after the outcome, trial to trial within an outcome, that goes with
    movement only, with RPE only, and with both, per mouse (``paper_panels/ne_partition/mouse.csv``, written by
    ``panel_ne_partition.py``). Right: the two small parts on their own scale."""
    t = panel_table("ne_partition", "mouse.csv")
    if t is None:
        return missing(sf)
    left, right = sf.subplots(1, 2, width_ratios=[3, 2])
    for ax, parts in ((left, PARTS), (right, PARTS[1:])):
        for j, (outcome, _, _) in enumerate(OUTCOMES):
            g = t[t.outcome == outcome]
            for i, (col, _, color) in enumerate(parts):
                ps.dots(ax, j * (len(parts) + 0.6) + i, 100 * g[col], color, seed=10 * j + i)
        ps.zero_line(ax)
        n = len(parts)
        ax.set_xticks([j * (n + 0.6) + i for j in range(2) for i in range(n)], [p[1] for p in parts] * 2)
        top_labels(ax, [(n - 1) / 2, n + 0.6 + (n - 1) / 2], [o[0] for o in OUTCOMES], pad=3)
        ax.axvline(n - 0.2, color="0.8", lw=0.6)
    left.set_ylabel("NE response variance\nexplained (%)", color=ps.NE)
    right.set_ylabel("the same, enlarged (%)", color=ps.NE)
    left.set_title(f"NE, {t.mouse.nunique()} mice", color=ps.NE, loc="left", pad=16)


#: drawn for the slides only, not part of the assembled figure
SLIDE_PANELS = [("fig6_shared", panel_shared, 2.5, ps.WIDTH * 0.8)]


def main():
    out = [ps.alone(fn, name, h, w) for name, fn, h, w in PANELS + SLIDE_PANELS]
    p = {name: (fn, w) for name, fn, _, w in PANELS}
    rows = [[p["fig6a"], p["fig6b"]], [p["fig6c"]], [p["fig6d"]], [p["fig6e"]], [p["fig6f"]]]
    out.append(compose_rows(rows, [2.1, 1.7, 1.7, 2.4, 1.6], "fig6"))
    for o in out:
        print(o)


if __name__ == "__main__":
    main()
