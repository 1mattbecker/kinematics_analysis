"""Supplementary figure. DA and NE in the switch, ignore and choice-change analyses of Su et al. (Nature 2026).

All panels read ``paper_panels/su_compare/`` (``panel_su_compare.py``); nothing is fitted here.

a  DA and NE aligned to the go cue on stay and switch trials (cut at the next go cue).
b  Switch term for the mean 0-0.75 s after the go cue, per mouse: switch alone (the paper's model), + log reaction
   time, + expected reward and position in the session, + outcome and RPE.
c  Reaction time on switch minus stay trials (median per site x session, then mouse).
d  Level before the go cue: ignored minus responded go cues (2 s before the cue, the paper's window), and the switch
   term of the level 1 s before the cue on responded trials (expected reward, position, past-reward prediction in
   the model), with the previous trial ignored and log reaction time added.
e  Change in choice likelihood (DeltaL, the paper's Fig. 6h) against the outcome response 0-2 s, in 8 bins per mouse;
   all trials and within each outcome. Right: slope per mouse.

Stars: Wilcoxon over mice against zero; n.s. p >= 0.05, * < 0.05, ** < 0.01, *** < 0.001.

Run from ``code/dane``:  python -m fig.paper_2026_12.figS_su_compare
"""
from __future__ import annotations

import numpy as np
from matplotlib.lines import Line2D

from fig.paper_2026_12 import fig4 as f4
from fig.paper_2026_12 import fig6 as f6
from fig.paper_2026_12 import paper_style as ps
from shared import stats as st

PANEL = "su_compare"
SIGNAL = {"latNAcc": ("DA", ps.DA), "PL": ("NE", ps.NE)}
CUE_MODELS = [("switch (paper)", "switch\nalone"), ("+ reaction time", "+ RT"),
              ("+ expected reward", "+ value"), ("+ outcome and RPE", "+ outcome,\nRPE")]
PRE_MODELS = [("switch", "switch"), ("+ previous ignored", "+ prev.\nignored"),
              ("+ previous ignored + reaction time", "+ RT")]
OUTCOME_STYLE = {"all": ("0.2", "all trials"), "rewarded": (ps.REW, "rewarded"), "unrewarded": (ps.UNR, "unrewarded")}


def _table(name):
    return f6.panel_table(PANEL, name)


def _columns(ax, values_by_x, color, labels, filled=True):
    for i, v in enumerate(values_by_x):
        v = np.asarray(v, float)
        v = v[np.isfinite(v)]
        jit = np.random.default_rng(i).uniform(-0.1, 0.1, len(v))
        if filled:
            ax.scatter(i + jit, v, s=8, color=color, alpha=0.6, lw=0, zorder=2)
        else:
            ax.scatter(i + jit, v, s=8, facecolors="none", edgecolors=color, alpha=0.8, lw=0.6, zorder=2)
        ax.plot([i - 0.2, i + 0.2], [v.mean()] * 2, color="k", lw=1.4, solid_capstyle="butt", zorder=3)
        f6.star_row(ax, i, st.wilcoxon_animals(v)[1])
    ps.zero_line(ax)
    ax.set_xticks(range(len(labels)), labels)
    ax.set_xlim(-0.5, len(labels) - 0.5)


def panel_a(sf):
    t = _table("cue_traces.parquet")
    if t is None:
        return f6.missing(sf)
    axes = sf.subplots(1, 2)
    for ax, reg in zip(axes, ("latNAcc", "PL")):
        name, col = SIGNAL[reg]
        g = t[t.region == reg]
        for kind, ls in (("stay", "-"), ("switch", "--")):
            w = g[g.choice == kind].pivot(index="mouse", columns="time_s", values="value")
            ps.trace(ax, w, col, ls=ls)
        ax.axvspan(0, 0.75, color="0.9", lw=0, zorder=0)
        ps.event_line(ax)
        ps.zero_line(ax)
        ax.set_xlim(-2, 3)
        ax.set_title(f"{name}, {w.shape[0]} mice", color=col)
        ax.set_xlabel("time from go cue (s)")
        ax.set_ylabel(f"{name} (z)")
    axes[0].legend(handles=[Line2D([], [], color="0.3", label="stay"),
                            Line2D([], [], color="0.3", ls="--", label="switch")], loc="upper right")


def panel_b(sf):
    m = _table("cue_switch_mouse.csv")
    if m is None:
        return f6.missing(sf)
    m = m[m.response == "cue_075"]
    axes = sf.subplots(1, 2)
    for ax, reg in zip(axes, ("latNAcc", "PL")):
        name, col = SIGNAL[reg]
        g = m[m.region == reg]
        _columns(ax, [g[g.model == k].switch for k, _ in CUE_MODELS], col, [lab for _, lab in CUE_MODELS])
        ax.set_title(f"{name}, 0–0.75 s after go cue", color=col, pad=11)
        ax.tick_params(axis="x", labelsize=ps.PT - 2)
    axes[0].set_ylabel("switch minus stay (z)")


def panel_c(sf):
    m = _table("rt_mouse.csv")
    if m is None:
        return f6.missing(sf)
    ax = sf.subplots()
    vals = [m[m.region == r].rt_switch_minus_stay * 1000 for r in ("latNAcc", "PL")]
    for i, (v, reg) in enumerate(zip(vals, ("latNAcc", "PL"))):
        ps.dots(ax, i, v, SIGNAL[reg][1], width=0.4, seed=i)
        f6.star_row(ax, i, st.wilcoxon_animals(v)[1])
    ps.zero_line(ax)
    ax.set_xticks([0, 1], ["DA", "NE"])
    ax.set_xlim(-0.5, 1.5)
    ax.set_ylabel("reaction time,\nswitch minus stay (ms)")
    ax.set_title(" ", pad=11)


def panel_d(sf):
    ig, ps_ = _table("ignore_mouse.csv"), _table("precue_switch_mouse.csv")
    if ig is None or ps_ is None:
        return f6.missing(sf)
    left, mid, right = sf.subplots(1, 3, width_ratios=[1, 1.5, 1.5])
    for i, reg in enumerate(("latNAcc", "PL")):
        name, col = SIGNAL[reg]
        v = ig[(ig.region == reg) & (ig.window == "ignore_pre2")].ignored
        ps.dots(left, i, v, col, width=0.4, seed=i)
        f6.star_row(left, i, st.wilcoxon_animals(v)[1])
    ps.zero_line(left)
    left.set_xticks([0, 1], ["DA", "NE"])
    left.set_xlim(-0.5, 1.5)
    left.set_ylabel("level 2 s before go cue,\nignored minus responded (z)")
    left.set_title(" ", pad=11)
    for ax, reg in ((mid, "latNAcc"), (right, "PL")):
        name, col = SIGNAL[reg]
        g = ps_[ps_.region == reg]
        _columns(ax, [g[g.model == k].switch for k, _ in PRE_MODELS], col, [lab for _, lab in PRE_MODELS])
        ax.set_title(f"{name}, before go cue", color=col, pad=11)
        ax.tick_params(axis="x", labelsize=ps.PT - 2)
    mid.set_ylabel("switch minus stay,\nlevel 1 s before go cue (z)")


def panel_e(sf):
    c, s = _table("delta_l_curves.csv"), _table("delta_l_slopes.csv")
    if c is None or s is None:
        return f6.missing(sf)
    axes = sf.subplots(1, 3, width_ratios=[1.2, 1.2, 1.3])
    for ax, reg in zip(axes[:2], ("latNAcc", "PL")):
        name, col = SIGNAL[reg]
        for oc, (oc_col, lab) in OUTCOME_STYLE.items():
            g = c[(c.region == reg) & (c.outcome == oc)].groupby("bin")[["resp", "delta_l"]]
            mean, sem = g.mean(), g.sem()
            ax.errorbar(mean.resp, mean.delta_l, yerr=sem.delta_l, color=oc_col, marker="o", ms=2.5, lw=1,
                        capsize=0, label=lab)
        ps.zero_line(ax)
        ax.set_xlabel(f"{name} 0–2 s after outcome\n(z within session)")
        ax.set_title(name, color=col)
    axes[0].set_ylabel("change in choice likelihood\n(log odds, centered)")
    axes[0].legend(loc="lower right")
    ax = axes[2]
    x, ticks, labels = 0, [], []
    for reg in ("latNAcc", "PL"):
        name, col = SIGNAL[reg]
        for oc in ("all", "rewarded", "unrewarded"):
            v = s[(s.region == reg) & (s.outcome == oc)].slope
            ps.dots(ax, x, v, OUTCOME_STYLE[oc][0], width=0.5, seed=int(x * 2))
            f6.star_row(ax, x, st.wilcoxon_animals(v)[1])
            ticks.append(x)
            labels.append(f"{name} {oc[:5]}." if oc != "all" else f"{name} all")
            x += 1
        x += 0.5
    ps.zero_line(ax)
    ax.set_xticks(ticks, labels, rotation=45, ha="right", rotation_mode="anchor", fontsize=ps.PT - 2)
    ax.set_ylabel("slope per mouse")
    ax.set_title(" ", pad=11)


PANELS = [("figS_su_compare_a", panel_a, 2.0, ps.WIDTH * 0.5), ("figS_su_compare_b", panel_b, 2.0, ps.WIDTH * 0.5),
          ("figS_su_compare_c", panel_c, 2.2, ps.WIDTH * 0.2), ("figS_su_compare_d", panel_d, 2.2, ps.WIDTH * 0.8),
          ("figS_su_compare_e", panel_e, 2.3, ps.WIDTH)]
ROWS = [(2.1, [(panel_a, 0.45), (panel_b, 0.55)]), (2.2, [(panel_c, 0.18), (panel_d, 0.82)]),
        (2.4, [(panel_e, 1)])]


def main():
    out = [ps.alone(fn, name, h, w) for name, fn, h, w in PANELS]
    out.append(f4.compose_rows(ROWS, "figS_su_compare"))
    for o in out:
        print(o)


if __name__ == "__main__":
    main()
