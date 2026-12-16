"""Supplementary figure. Switching sides: DA's reward response is smaller after a switch, and the outcome responses
predict the next choice.

All panels read ``paper_panels/switch/`` (written by ``panel_switch.py``); the per-mouse values of panels c and d
are the session -> site -> mouse means of ``outcome_fits.parquet`` (``trial_model.summarise``).

a  DA and NE aligned to the outcome, after a stay (solid) and after a switch (dashed), by outcome (``traces.parquet``;
   site x session cells with both choice types in the outcome, cut at the next go cue).
b  Rewarded trials, per mouse: expected reward of the chosen side and the DA response 0-2 s, after a stay and after
   a switch (``raw.csv``).
c  DA's and NE's RPE slope within rewarded trials, response 0-2 s as recorded and minus the level before the go cue, in three
   models: no switch term, switch terms, switch terms and movement. One line per mouse.
d  Switch x reward term of the trial model (response 0-2 s, as recorded): the extra response on rewarded switch
   trials relative to the model's RPE, with switch terms (colour) and with the movement covariates too (grey).
e  Next choice: change in log-odds of switching on the next trial per SD of the response 0-2 s, within outcome,
   with expected reward, the last two rewards and position in the session in the model (filled), and with movement
   too (open) (``next_mouse.csv``).

Stars: Wilcoxon over mice against zero (b: after a switch minus after a stay); n.s. p >= 0.05, * < 0.05,
** < 0.01, *** < 0.001.

Run from ``code/dane``:  python -m fig.paper_2026_12.figS_switch
"""
from __future__ import annotations

import numpy as np
from matplotlib.lines import Line2D

from fig.paper_2026_12 import fig4 as f4
from fig.paper_2026_12 import fig6 as f6
from fig.paper_2026_12 import paper_style as ps
from shared import stats as st
from shared import trial_model as trm

PANEL = "switch"
SIGNAL = {"latNAcc": ("DA", ps.DA), "PL": ("NE", ps.NE)}
OUTCOMES = (("rewarded", ps.REW), ("unrewarded", ps.UNR))
MODELS = [("none", "none"), ("switch by outcome", "switch"),
          ("movement + switch by outcome", "switch +\nmovement")]
STYLE = [Line2D([], [], color="0.3", label="after a stay"),
         Line2D([], [], color="0.3", ls="--", label="after a switch")]


def _table(name):
    return f6.panel_table(PANEL, name)


def _mouse_terms(window="full_0_2"):
    f = _table("outcome_fits.parquet")
    if f is None:
        return None
    f = f[f.window == window]
    return trm.summarise(f, ["region", "convention", "covset"], ["rpe_rew", "switch_x_reward"])["mouse"]


def _paired(ax, x0, x1, a, b, color):
    """Per mouse a line from a (at x0) to b (at x1); black bars at the means."""
    for va, vb in zip(a, b):
        ax.plot([x0, x1], [va, vb], color=color, alpha=0.35, lw=0.7)
    for x, v in ((x0, a), (x1, b)):
        ax.plot([x - 0.18, x + 0.18], [np.nanmean(v)] * 2, color="k", lw=1.4, solid_capstyle="butt", zorder=3)
    f6.star_row(ax, (x0 + x1) / 2, st.wilcoxon_animals(np.asarray(b, float) - np.asarray(a, float))[1])


# ---- panels ----------------------------------------------------------------------------------------------------
def panel_a(sf):
    t = _table("traces.parquet")
    if t is None:
        return f6.missing(sf)
    axes = sf.subplots(1, 4, sharey=False)
    i = 0
    for reg in ("latNAcc", "PL"):
        name, col = SIGNAL[reg]
        for outcome, oc_col in OUTCOMES:
            ax = axes[i]
            g = t[(t.region == reg) & (t.outcome == outcome)]
            for kind, ls in (("stay", "-"), ("switch", "--")):
                w = g[g.choice == kind].pivot(index="mouse", columns="time_s", values="value")
                ps.trace(ax, w, oc_col, ls=ls, band=True)
            ps.event_line(ax)
            ps.zero_line(ax)
            ax.set_xlim(-2, 4)
            ax.set_ylim(*((-0.7, 3.2) if reg == "latNAcc" else (-0.5, 1.5)))
            ax.set_title(f"{name}, {outcome}, {w.shape[0]} mice", color=col)
            ax.set_xlabel("time from outcome (s)")
            if i in (0, 2):
                ax.set_ylabel(f"{name} (z)")
            i += 1
    axes[1].legend(handles=STYLE, loc="center right")


def panel_b(sf):
    r = _table("raw.csv")
    if r is None:
        return f6.missing(sf)
    r = r[(r.region == "latNAcc") & (r.outcome == "rewarded")]
    w = r.pivot(index="subject", columns="choice", values=["Q_chosen", "full_0_2"])
    left, right = sf.subplots(1, 2)
    _paired(left, 0, 1, w["Q_chosen"]["stay"], w["Q_chosen"]["switch"], ps.REW)
    left.set_ylabel("expected reward")
    left.set_ylim(0, 1)
    _paired(right, 0, 1, w["full_0_2"]["stay"], w["full_0_2"]["switch"], ps.DA)
    right.set_ylabel("DA 0–2 s (z)")
    right.set_ylim(bottom=0)
    for ax in (left, right):
        ax.set_xticks([0, 1], ["after\nstay", "after\nswitch"])
        ax.set_xlim(-0.5, 1.5)
    for ax in (left, right):
        ax.set_title(" ", pad=11)                     # room for the stars
    sf.suptitle(f"rewarded trials, {len(w)} mice", fontsize=ps.PT, color="0.2")


def panel_c(sf):
    m = _mouse_terms()
    if m is None:
        return f6.missing(sf)
    m = m[m.convention == "post"]
    ax = sf.subplots()
    for i, reg in enumerate(("latNAcc", "PL")):
        name, col = SIGNAL[reg]
        for j, (cov, shade) in enumerate((("switch by outcome", col), ("movement + switch by outcome", "0.55"))):
            v = m[(m.region == reg) & (m.covset == cov)].switch_x_reward
            ps.dots(ax, i * 1.2 + j * 0.5, v, shade, width=0.4, seed=i * 2 + j)
            f6.star_row(ax, i * 1.2 + j * 0.5, st.wilcoxon_animals(v)[1])
    ps.zero_line(ax)
    ax.set_xticks([0, 0.5, 1.2, 1.7], ["DA", "DA +\nmovement", "NE", "NE +\nmovement"])
    for lab, c in zip(ax.get_xticklabels(), (ps.DA, ps.DA, ps.NE, ps.NE)):
        lab.set_color(c)
    ax.set_xlim(-0.4, 2.1)
    ax.set_ylabel("extra response on rewarded\nswitch trials, relative to\nthe model's RPE (z)")
    ax.set_title("switch × reward, 0–2 s", color="0.2", pad=11)


def panel_d(sf):
    m = _mouse_terms()
    if m is None:
        return f6.missing(sf)
    axes = sf.subplots(1, 4, gridspec_kw=dict(wspace=0.15))
    short = ["none", "switch", "switch +\nmovement"]
    for i, reg in enumerate(("latNAcc", "PL")):
        name, col = SIGNAL[reg]
        pair = axes[2 * i: 2 * i + 2]
        pair[1].sharey(pair[0])
        for ax, (conv, title) in zip(pair, (("post", "as recorded"), ("change", "minus level\nbefore go cue"))):
            w = m[(m.region == reg) & (m.convention == conv)].pivot(index="subject", columns="covset",
                                                                      values="rpe_rew")
            w = w[[c for c, _ in MODELS]]
            for _, row in w.iterrows():
                ax.plot(range(len(MODELS)), row.to_numpy(), color=col, alpha=0.3, lw=0.7)
            for k, c in enumerate(w.columns):
                ax.plot([k - 0.2, k + 0.2], [w[c].mean()] * 2, color="k", lw=1.4, solid_capstyle="butt", zorder=3)
                f6.star_row(ax, k, st.wilcoxon_animals(w[c])[1])
            ps.zero_line(ax)
            ax.set_xticks(range(len(MODELS)), short, rotation=40, ha="right", rotation_mode="anchor",
                          fontsize=ps.PT - 2)
            ax.set_xlim(-0.4, len(MODELS) - 0.6)
            ax.set_title(f"{name}, {title}", color=col, pad=11, fontsize=ps.PT - 1)
        pair[1].tick_params(labelleft=False)
        pair[0].set_ylabel(f"{name} slope on RPE,\nrewarded trials, 0–2 s")
    sf.supxlabel("switch terms in model", fontsize=ps.PT)


def panel_e(sf):
    n = _table("next_mouse.csv")
    if n is None:
        return f6.missing(sf)
    n = n[n.window == "full_0_2"]
    ax = sf.subplots()
    ticks, labels = [], []
    x = 0.0
    for reg in ("latNAcc", "PL"):
        name, col = SIGNAL[reg]
        for outcome, lab in (("rewarded", "\nafter reward"), ("unrewarded", "\nafter no reward")):
            g = n[(n.region == reg) & (n.outcome == outcome)]
            for j, model in enumerate(("task", "task + movement")):
                v = g[g.model == model].response_coef.to_numpy(float)
                v = v[np.isfinite(v)]
                jit = np.random.default_rng(int(x * 10) + j).uniform(-0.08, 0.08, len(v))
                xx = x + j * 0.35
                if j == 0:
                    ax.scatter(xx + jit, v, s=8, color=col, alpha=0.6, lw=0, zorder=2)
                else:
                    ax.scatter(xx + jit, v, s=8, facecolors="none", edgecolors=col, alpha=0.8, lw=0.6, zorder=2)
                ax.plot([xx - 0.14, xx + 0.14], [v.mean()] * 2, color="k", lw=1.4, solid_capstyle="butt", zorder=3)
                f6.star_row(ax, xx, st.wilcoxon_animals(v)[1])
            ticks.append(x + 0.175)
            labels.append(f"{name} {lab}")
            x += 1.0
        x += 0.3
    ps.zero_line(ax)
    ax.set_xticks(ticks, labels)
    for lab, c in zip(ax.get_xticklabels(), (ps.DA, ps.DA, ps.NE, ps.NE)):
        lab.set_color(c)
    ax.set_title(" ", pad=11)                         # room for the stars
    ax.set_ylabel("log-odds of switching next\nper SD of response 0–2 s")
    ax.legend(handles=[Line2D([], [], marker="o", ls="", ms=3.5, color="0.3", label="expected reward, last 2 rewards"),
                       Line2D([], [], marker="o", ls="", ms=3.5, mfc="none", color="0.3", label="+ movement")],
              loc="lower right")


PANELS = [("figS_switch_a", panel_a, 2.0, ps.WIDTH), ("figS_switch_b", panel_b, 2.0, ps.WIDTH * 0.35),
          ("figS_switch_c", panel_c, 2.3, ps.WIDTH * 0.34), ("figS_switch_d", panel_d, 2.3, ps.WIDTH * 0.7),
          ("figS_switch_e", panel_e, 2.3, ps.WIDTH * 0.66)]
ROWS = [(2.0, [(panel_a, 1)]), (2.3, [(panel_b, 0.3), (panel_d, 0.7)]),
        (2.3, [(panel_c, 0.34), (panel_e, 0.66)])]


def main():
    out = [ps.alone(fn, name, h, w) for name, fn, h, w in PANELS]
    out.append(f4.compose_rows(ROWS, "figS_switch"))
    for o in out:
        print(o)


if __name__ == "__main__":
    main()
