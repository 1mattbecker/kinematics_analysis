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


PANELS = [("fig7a", panel_a, 2.4, 2.3), ("fig7b", panel_b, 2.4, 2.3), ("fig7c", panel_c, 2.4, 2.6),
          ("fig7d", panel_d, 2.4, ps.WIDTH), ("fig7e", panel_e, 2.1, 2.9)]


def main():
    out = [ps.alone(fn, name, h, w) for name, fn, h, w in PANELS]
    p = {name: (fn, w) for name, fn, _, w in PANELS}
    rows = [[p["fig7a"], p["fig7b"], p["fig7c"]], [p["fig7d"]], [p["fig7e"], (None, ps.WIDTH - p["fig7e"][1])]]
    out.append(f6.compose_rows(rows, [2.4, 2.4, 2.1], "fig7"))
    for o in out:
        print(o)


if __name__ == "__main__":
    main()
