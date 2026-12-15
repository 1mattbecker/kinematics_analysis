"""Fig 1. NE rises with every movement; DA rises at the go cue and the outcome.

Drawn from the stored tables of ``signals_overview`` (stage 1): ``example_traces`` / ``example_events`` (a),
``context_traces`` (b, c: mouse-mean traces per event kind) and ``context_values`` (d: one response per mouse,
mean 0 to 1 s minus mean -1 to -0.2 s). DA is lateral NAc (15 mice), NE is PL (9 mice with usable motion
energy), ME 15 mice. No analysis here.

Run from ``code/dane``:  python -m fig.paper_2026_12.fig1
"""
from __future__ import annotations

import numpy as np

from fig.paper_2026_12 import paper_style as ps

STAGE = "signals_overview"
SIGNALS = ("DA", "NE", "ME")
TASK = [("task: rewarded", "rewarded", ps.REW), ("task: unrewarded", "unrewarded", ps.UNR),
        ("task: no response", "no response", ps.NORESP)]
ITI = [("ITI: lick bout", "lick bout", ps.LICK), ("ITI: ME onset with licking", "movement with licking", ps.MOVE_LICK),
       ("ITI: ME onset without licking", "movement, no licking", ps.MOVE)]
TITLE = {"DA": "DA", "NE": "NE", "ME": "motion energy"}


def _wide(t, signal, measure):
    d = t[(t.unit == "animals") & (t.signal == signal) & (t.measure == measure)]
    return d.pivot(index="subject", columns="lag_s", values="value")


def panel_a(sf):
    """One minute of one session."""
    tr, ev = ps.table(STAGE, "example_traces"), ps.table(STAGE, "example_events")
    axes = sf.subplots(4, 1, sharex=True, height_ratios=[1, 1, 1, 0.45])
    rows = [("latNAcc(L)-DA", "DA (z)", ps.DA), ("PL(L)-LCAxonCa", "NE (z)", ps.NE), ("ME", "motion\nenergy (SD)", ps.ME)]
    cues = ev.t[ev.kind == "go cue"]
    for ax, (sig, lab, col) in zip(axes, rows):
        d = tr[tr.signal == sig]
        ax.plot(d.t, d.value, color=col, lw=0.7)
        ax.set_ylabel(lab)
        for c in cues:
            ax.axvline(c, color="0.75", lw=0.6, zorder=0)
        ax.spines["bottom"].set_visible(False)
        ax.tick_params(bottom=False)
    ax = axes[3]
    ax.vlines(ev.t[ev.kind == "lick"], 0, 0.8, color="k", lw=0.5)
    ax.scatter(ev.t[ev.kind == "rewarded"], [1.5] * (ev.kind == "rewarded").sum(), marker="v", s=14, color=ps.REW, lw=0)
    ax.scatter(ev.t[ev.kind == "unrewarded"], [1.5] * (ev.kind == "unrewarded").sum(), marker="x", s=12, color=ps.UNR, lw=0.9)
    for c in cues:
        ax.axvline(c, color="0.75", lw=0.6, zorder=0)
    ax.set_ylim(-0.1, 2.1)
    ax.set_yticks([0.4, 1.5], ["licks", "outcome"])
    ax.tick_params(left=False)
    ax.spines["left"].set_visible(False)
    ax.set_xlabel("time in session (s)")
    t0 = tr.t.min()
    ax.set_xlim(t0, tr.t.max())
    axes[0].text(cues.iloc[0], axes[0].get_ylim()[1], " go cue", color="0.45", fontsize=ps.PT - 1, va="top")
    h = [ax.scatter([], [], marker="v", s=14, color=ps.REW, lw=0, label="rewarded"),
         ax.scatter([], [], marker="x", s=12, color=ps.UNR, lw=0.9, label="unrewarded")]
    axes[0].legend(handles=h, loc="upper right", ncol=2, bbox_to_anchor=(1, 1.3))


def _traces(sf, kinds, xlabel, legend_in=0, legend_loc="upper right"):
    t = ps.table(STAGE, "context_traces")
    axes = sf.subplots(1, 3)
    for ax, sig in zip(axes, SIGNALS):
        for measure, lab, col in kinds:
            ps.trace(ax, _wide(t, sig, measure), col, lab)
        ps.event_line(ax)
        n = _wide(t, sig, kinds[0][0]).shape[0]
        ax.set_title(f"{TITLE[sig]}, {n} mice", color=ps.SIGNAL_COLOR[sig])
        ax.set_xlabel(xlabel)
        ax.set_ylabel("SD above session floor" if sig == "ME" else "z")
        ax.set_xlim(-2, 3)
    axes[legend_in].legend(loc=legend_loc)
    return axes


def panel_b(sf):
    """Trials aligned to the go cue."""
    _traces(sf, TASK, "time from go cue (s)")


def panel_c(sf):
    """Events between trials, aligned to their start."""
    _traces(sf, ITI, "time from start of movement (s)", legend_in=2)


def panel_d(sf):
    """Response per mouse: mean 0 to 1 s minus mean -1 to -0.2 s."""
    v, num = ps.table(STAGE, "context_values"), ps.table(STAGE, "context_numbers")
    v = v[v.level == "animal"]
    axes = sf.subplots(1, 3)
    kinds = TASK + ITI
    for ax, sig in zip(axes, SIGNALS):
        for i, (measure, lab, col) in enumerate(kinds):
            vals = v[(v.signal == sig) & (v.measure == measure)].value
            ps.dots(ax, i, vals, col, seed=i)
            p = num[(num.signal == sig) & (num.measure == measure) & (num.unit == "animals")].p.iloc[0]
            ax.text(i, 1.0, ps.stars(p), transform=ax.get_xaxis_transform(), ha="center", va="bottom", fontsize=ps.PT - 1).set_in_layout(False)
        ps.zero_line(ax)
        ax.axvline(2.5, color="0.8", lw=0.6)
        ax.set_xticks(range(6), [k[1] for k in kinds], rotation=35, ha="right", rotation_mode="anchor")
        ax.set_ylabel(f"{TITLE[sig]} response ({'SD' if sig == 'ME' else 'z'})", color=ps.SIGNAL_COLOR[sig])
        top = ax.secondary_xaxis("top")                      # group labels above the stars
        top.set_xticks([1, 4], ["trials", "between trials"])
        top.tick_params(length=0, pad=9, labelcolor="0.4", labelsize=ps.PT)
        top.spines["top"].set_visible(False)


PANELS = [("fig1a", panel_a, 2.6), ("fig1b", panel_b, 1.9), ("fig1c", panel_c, 1.9), ("fig1d", panel_d, 2.4)]


def main():
    out = [ps.alone(fn, name, h) for name, fn, h in PANELS]
    out.append(ps.compose([p[1] for p in PANELS], [p[2] for p in PANELS], "fig1"))
    for o in out:
        print(o)


if __name__ == "__main__":
    main()
