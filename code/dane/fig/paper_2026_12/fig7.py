"""Fig 7. DA's within-outcome grading depends on the baseline.

Drawn from stored tables; no analysis here.

a  ``rpe_rachel/traces.csv`` (``kind == "raw"``, region latNAcc): choice-aligned DA per RPE group, as recorded.
b  the same table, ``kind == "baselined"``: each trial minus its mean over the 1 s before the go cue.
   For a and b the table holds one row per site (the mean of its sessions, ``rpe_rachel_psth.traces``); here
   site -> mouse, then mean and SEM over the 15 mice (``fig_rpe_mock._psth_row`` used the 24 sites). The
   annotations of the working figure are left out.
c  new, ``paper_panels/fig7c/summary.csv`` (``panel_7c.py``): level before the go cue per RPE group and the
   level predicted from past rewards on the same trials, both with the session mean removed.
d  ``precue_state/s5_tc_mouse`` (position in session as the only other term): RPE slope of the 0-2 s response
   per mouse as recorded (``post``), minus the prediction from past rewards (``post_tc``) and minus the level
   before the cue (``change``), for DA, NE and motion energy. Stars from ``s5_tc_summary`` (Wilcoxon over mice);
   the per-mouse values are checked against its means. As ``fig_rpe_mock.m4``, with the rewarded slopes of all
   three signals.
e  new, ``paper_panels/floor/summary_tail_quintiles.csv`` (``panel_floor.py``): DA on unrewarded trials, per
   fifth of the level predicted from past rewards: the level just before the outcome and the lowest level
   0-2 s after it.

For the slides only (not in the assembled figure): ``fig7_joint_traces`` and ``fig7_joint_slope``, DA through
the trial against the level the earlier rewards predict at each moment (``paper_panels/joint``, written by
``panel_joint.py``), and ``fig7_schematic``, a drawn example of the description (no data).

The RPE groups, their colours and the shared helpers come from ``fig6.py``.

Run from ``code/dane``:  python -m fig.paper_2026_12.fig7
"""
from __future__ import annotations

import numpy as np
from matplotlib.lines import Line2D

from fig.paper_2026_12 import fig6 as f6
from fig.paper_2026_12 import paper_style as ps

S6 = "precue_state"


def _da_ylim():
    """One y range for a and b, so that what the subtraction moves can be read across the two panels."""
    lo, hi = np.inf, -np.inf
    for kind in ("raw", "baselined"):
        for w in f6.group_traces("latNAcc", kind).values():
            m, se = ps.mean_sem(w)
            lo, hi = min(lo, np.min(m - se)), max(hi, np.max(m + se))
    pad = 0.04 * (hi - lo)
    return lo - pad, hi + pad


def _da_traces(sf, kind, title, legend=False):
    ax = sf.subplots()
    w = f6.group_traces("latNAcc", kind)
    for k in range(6):
        ps.trace(ax, w[k], f6.GROUP_COLORS[k])
    ps.event_line(ax)
    ps.zero_line(ax)
    ax.set_xlim(-1, 4)
    ax.set_ylim(*_da_ylim())
    ax.set_title(f"{title}, {w[0].shape[0]} mice", color=ps.DA)
    ax.set_xlabel(f6.CHOICE_X)
    ax.set_ylabel("DA (z)")
    if legend:
        f6.group_legend(ax, loc="upper right", labelspacing=0.25)


def panel_a(sf):
    """Choice-aligned DA per RPE group, as recorded."""
    _da_traces(sf, "raw", "DA as recorded", legend=True)


def panel_b(sf):
    """The same traces minus the level before the go cue."""
    _da_traces(sf, "baselined", "minus level before the cue")


def panel_c(sf):
    """Level before the go cue per RPE group, with the level predicted from past rewards (new panel)."""
    t = f6.panel_table("fig7c", "summary.csv")
    if t is None:
        return f6.missing(sf)
    t = t[t.signal == "DA"]
    ax = sf.subplots()
    rec = t.pivot(index="mouse", columns="rpe_bin", values="precue_session_mean_removed")
    pred = t.pivot(index="mouse", columns="rpe_bin", values="tail_session_mean_removed")
    for k in range(6):
        ps.dots(ax, k - 0.12, rec[k], f6.GROUP_COLORS[k], width=0.44, seed=k)
    m, se = ps.mean_sem(pred[list(range(6))])
    ax.errorbar(np.arange(6) + 0.3, m, se, ls="none", marker="D", ms=3.2, mfc="white", mec="k", mew=0.8, ecolor="k",
                elinewidth=0.8, zorder=4)
    ps.zero_line(ax)
    f6.group_axis(ax)
    ax.set_title(f"DA, {rec.shape[0]} mice", color=ps.DA, pad=14)
    ax.set_ylabel("DA before the go cue\n(z, session mean removed)")
    h = [Line2D([], [], ls="none", marker="o", ms=3, color="0.4", label="recorded"),
         Line2D([], [], ls="none", marker="D", ms=3.2, mfc="white", mec="k", mew=0.8, label="predicted from\npast rewards")]
    lo, hi = ax.get_ylim()
    ax.set_ylim(lo - 0.4 * (hi - lo), hi)                     # room for the legend under the dots
    ax.legend(handles=h, loc="lower left", handletextpad=0.3)


#: panel d: baseline label and the response's name in ``s5_tc_mouse``
BASELINES = [("as recorded", "post"), ("minus prediction\nfrom past rewards", "post_tc"),
             ("minus level\nbefore the cue", "change")]
SIGNALS = [("latNAcc", "DA"), ("PL", "NE"), ("ME", "ME")]
TITLE = {"DA": "DA", "NE": "NE", "ME": "motion energy"}


def baseline_slopes():
    """Per-mouse RPE slope of the 0-2 s response: ``{(signal, response, term): (values, p)}``."""
    mouse, summ = ps.table(S6, "s5_tc_mouse"), ps.table(S6, "s5_tc_summary")
    mouse, summ = mouse[mouse.nuisance == "trial_frac"], summ[summ.nuisance == "trial_frac"]
    out = {}
    for region, sig in SIGNALS:
        for _, resp in BASELINES:
            for _, term, _ in f6.OUTCOMES:
                v = mouse[(mouse.region == region) & (mouse.response == resp)][term].to_numpy(float)
                s = summ[(summ.region == region) & (summ.response == resp) & (summ.term == term)].iloc[0]
                assert len(v) == s.n_mice and np.isclose(v.mean(), s["mean"], atol=1e-6), (sig, resp, term)
                out[sig, resp, term] = (v, s.p)
    return out


def panel_d(sf):
    """RPE slope of the 0-2 s response per mouse under three baselines; DA, NE, motion energy."""
    sl = baseline_slopes()
    axes = sf.subplots(1, 3)
    for ax, (_, sig) in zip(axes, SIGNALS):
        for i, (_, resp) in enumerate(BASELINES):
            for j, (_, term, col) in enumerate(f6.OUTCOMES):
                v, p = sl[sig, resp, term]
                x = i + (j - 0.5) * 0.44
                ps.dots(ax, x, v, col, width=0.36, seed=3 * i + j)
                f6.star_row(ax, x, p)
        ps.zero_line(ax)
        ax.set_xticks(range(3), [b[0] for b in BASELINES], rotation=30, ha="right", rotation_mode="anchor")
        ax.set_xlim(-0.6, 2.6)
        ax.set_title(f"{TITLE[sig]}, {len(v)} mice", color=ps.SIGNAL_COLOR[sig], pad=12)
        ax.set_ylabel(f"RPE slope ({'SD' if sig == 'ME' else 'z'} per unit RPE)")
    h = [Line2D([], [], ls="none", marker="o", ms=3, color=col, alpha=0.7, label=name) for name, _, col in f6.OUTCOMES]
    axes[0].legend(handles=h, loc="lower right", handletextpad=0.2)


def panel_e(sf):
    """DA on unrewarded trials per fifth of the level predicted from past rewards: the level just before the
    outcome and the lowest level 0-2 s after it (new panel)."""
    t = f6.panel_table("floor", "summary_tail_quintiles.csv")
    if t is None:
        return f6.missing(sf)
    t = t[t.signal == "DA"]
    ax = sf.subplots()
    x, xe = ps.mean_sem(t.pivot(index="mouse", columns="tail_bin", values="tail"))
    for col, label, style in (("before", "just before the outcome", dict(mfc=ps.DA, ls="-")),
                              ("response", "lowest, 0–2 s after", dict(mfc="white", ls="--"))):
        m, se = ps.mean_sem(t.pivot(index="mouse", columns="tail_bin", values=col))
        ax.errorbar(x, m, se, xerr=xe, color=ps.DA, marker="o", ms=3.5, mec=ps.DA, mew=0.9, elinewidth=0.8,
                    label=label, **style)
    ps.zero_line(ax)
    ax.set_title(f"DA, unrewarded, {t.mouse.nunique()} mice", color=ps.DA)
    ax.set_xlabel("DA predicted from past rewards (z)")
    ax.set_ylabel("DA (z)")
    ax.legend(loc="center right", bbox_to_anchor=(1.0, 0.3))


# ---- slide panels: DA through the trial against the past-reward level ---------------------------------------
JOINT_XLIM = (-2, 15)
JOINT_MIN_MICE = 12                                       # a time point is drawn with this many mice or more


def _enough_mice(w):
    """Columns (times) of a mice x time table with ``JOINT_MIN_MICE`` or more mice."""
    return w.loc[:, w.notna().sum() >= JOINT_MIN_MICE]


STYLE_HANDLES = [Line2D([], [], color="0.35", label="recorded"),
                 Line2D([], [], color="0.35", ls="--", label="predicted from the outcomes\nbefore this trial"),
                 Line2D([], [], color="0.35", ls=":", lw=1.6, label="with this trial's outcome\nadded (model starts at 5 s)")]


def panel_joint_traces(sf):
    """Outcome-aligned DA per RPE group (solid) with the level the earlier outcomes predict at each moment (dashed)
    and, from 5 s on, with the trace of the trial's own outcome added (dotted): unrewarded and rewarded trials.
    ``paper_panels/joint/traces.parquet`` (``panel_joint.py``)."""
    t = f6.panel_table("joint", "traces.parquet")
    if t is None:
        return f6.missing(sf)
    axes = sf.subplots(1, 2, sharey=True)
    for ax, (outcome, groups) in zip(axes, (("unrewarded", (0, 1, 2)), ("rewarded", (3, 4, 5)))):
        for k in groups:
            for kind, ls, band in (("recorded", "-", True), ("past rewards", "--", False),
                                   ("past rewards + this outcome", ":", False)):
                w = t[(t.bin == k) & (t.kind == kind)].pivot(index="mouse", columns="time_s", values="value")
                if not len(w):
                    continue                                   # a table written before the own outcome was added
                w = _enough_mice(w)
                ps.trace(ax, w, f6.GROUP_COLORS[k], ls=ls, band=band, **({"lw": 1.6} if ls == ":" else {}))
        ps.event_line(ax)
        ps.zero_line(ax)
        ax.set_xlim(*JOINT_XLIM)
        ax.set_ylim(-1.2, 1.2)                                 # the first peak is cut off
        ax.set_title(f"DA, {outcome}, {w.shape[0]} mice", color=ps.DA)
        ax.set_xlabel("time from outcome (s)")
        first = f6.group_legend(ax, groups=groups, loc="upper right", labelspacing=0.25)
        if outcome == "rewarded":                              # the line styles, where the axes are empty
            ax.add_artist(first)
            ax.legend(handles=STYLE_HANDLES, loc="lower left", handlelength=2.2, labelspacing=0.35)
    axes[0].set_ylabel("DA (z)")


def panel_joint_slope(sf):
    """How much of the past-reward level is present in DA at each moment: the slope of DA on that level over
    trials, per mouse. ``paper_panels/joint/slopes.parquet``."""
    t = f6.panel_table("joint", "slopes.parquet")
    if t is None:
        return f6.missing(sf)
    ax = sf.subplots()
    for name, _, col in f6.OUTCOMES:
        w = _enough_mice(t[t.outcome == name].pivot(index="mouse", columns="time_s", values="slope"))
        ps.trace(ax, w, col, name)
    ps.event_line(ax)
    ps.zero_line(ax)
    ax.axhline(1, color="0.6", lw=0.6, ls="--", zorder=0)
    ax.set_xlim(*JOINT_XLIM)
    ax.set_title(f"DA, {w.shape[0]} mice", color=ps.DA)
    ax.set_xlabel("time from outcome (s)")
    ax.set_ylabel("slope of DA on the level predicted\nfrom the outcomes before this trial")
    ax.legend(loc="upper left")


def _schematic():
    """A drawn example of the description, not data: times (s), the summed reward traces, DA, and the events.
    Sizes are the measured ones: a trace of 0.43 z at 5 s decaying with 6.6 s, a floor of -0.88 z."""
    t = np.arange(0, 62, 0.05)
    rewards, omissions = [3.0, 11.0, 19.0, 46.0], [24.5, 36.0, 54.0]
    amp, tau, rest, floor = 0.92, 6.6, -0.35, -0.88
    level = rest + sum(np.where(t > r, amp * np.exp(-(t - r) / tau), 0.0) for r in rewards)
    peak = lambda u, size, width: np.where(u > 0, size * (u / width) * np.exp(1 - u / width), 0.0)
    da = level + sum(peak(t - r, 2.0, 0.35) for r in rewards)   # a brief response added to the level
    for o in omissions:                                          # a fall to the floor, whatever the level
        u = t - o
        gate = np.where(u > 0, (1 - np.exp(-u / 0.25)) * np.exp(-np.maximum(u - 1.0, 0) / 1.2), 0.0)
        da = da * (1 - gate) + floor * gate
    return t, level, da, rewards, omissions, floor


def panel_schematic(sf):
    """The description drawn: rewards add decaying traces, a reward response rides on the summed traces, and after
    an omission DA falls to one level and then returns to the summed traces."""
    t, level, da, rewards, omissions, floor = _schematic()
    ax = sf.subplots()
    ax.plot(t, da, color=ps.DA, lw=1.2, label="DA")
    ax.plot(t, level, color="k", lw=1.0, ls="--", label="sum of the traces of past rewards")
    ax.axhline(floor, color="0.5", lw=0.6, ls=":")
    ax.text(t[-1], floor - 0.06, "level reached after every omission", color="0.4", ha="right", va="top",
            fontsize=ps.PT - 1)
    y0 = floor - 0.75
    ax.vlines(rewards, y0, y0 + 0.3, color=ps.REW, lw=1.6)
    ax.vlines(omissions, y0, y0 + 0.3, color=ps.UNR, lw=1.6)
    h = ax.get_legend_handles_labels()[0] + [Line2D([], [], color=ps.REW, lw=1.6, label="reward"),
                                             Line2D([], [], color=ps.UNR, lw=1.6, label="no reward")]
    ax.legend(handles=h, loc="lower left", bbox_to_anchor=(0, 1.0), ncol=4, columnspacing=1.4)
    ax.set_xlim(0, t[-1])
    ax.set_ylim(y0 - 0.1, 2.3)
    ax.set_xlabel("time (s)")
    ax.set_ylabel("DA (z)")


PANELS = [("fig7a", panel_a, 2.4, 2.3), ("fig7b", panel_b, 2.4, 2.3), ("fig7c", panel_c, 2.4, 2.6),
          ("fig7d", panel_d, 2.4, ps.WIDTH), ("fig7e", panel_e, 2.1, 2.9)]


#: drawn for the slides only, not part of the assembled figure
SLIDE_PANELS = [("fig7_joint_traces", panel_joint_traces, 2.6, ps.WIDTH * 0.85),
                ("fig7_joint_slope", panel_joint_slope, 2.4, 3.4), ("fig7_schematic", panel_schematic, 2.3, ps.WIDTH)]


def main():
    out = [ps.alone(fn, name, h, w) for name, fn, h, w in PANELS + SLIDE_PANELS]
    p = {name: (fn, w) for name, fn, _, w in PANELS}
    rows = [[p["fig7a"], p["fig7b"], p["fig7c"]], [p["fig7d"]], [p["fig7e"], (None, ps.WIDTH - p["fig7e"][1])]]
    out.append(f6.compose_rows(rows, [2.4, 2.4, 2.1], "fig7"))
    for o in out:
        print(o)


if __name__ == "__main__":
    main()
