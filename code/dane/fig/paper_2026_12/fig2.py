"""Fig 2. Over the session NE follows movement; DA's correlations are confined to lick bouts.

Drawn from the stored tables of ``signal_relations`` (stage 2): ``example_traces`` (a: 90 s of one session with
its lick bouts and go cues), ``xcorr_curves`` (b: one cross-correlation curve per mouse and pair, whole session),
``coherence_curves`` (c: one coherence spectrum per mouse and pair, and each pair's 95 % shift null) and
``corr_animals`` / ``corr_summary`` (d: zero-lag r per mouse over the whole session and outside lick bouts, with
the Wilcoxon p over mice of each column). DA–NE is the same-side DA and NE pair of a session (10 mice);
DA–motion energy uses every lateral-NAc mouse (15) and NE–motion energy every NE mouse with usable motion energy
(9). The two medial-NAc mice are left out. No analysis here.

Lag sign of panel b (the stored curves' convention): at a positive lag NE is later than DA (DA–NE), and the
signal is later than motion energy (DA– and NE–motion energy).

Run from ``code/dane``:  python -m fig.paper_2026_12.fig2
"""
from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from fig.paper_2026_12 import paper_style as ps

STAGE = "signal_relations"
PAIR_DA_NE = "#7B4F9E"                                          # neutral purple; the other two take their signal's colour
#: pair id, (set, region) rows of the stored tables, label, colour
PAIRS = [("ne_da", ("dane", "pair"), "DA–NE", PAIR_DA_NE),
         ("da_me", ("movement", "latNAcc"), "DA–motion energy", ps.DA),
         ("ne_me", ("movement", "PL"), "NE–motion energy", ps.NE)]
MASKS = [("all", "whole session"), ("out", "outside lick bouts")]
FREQ_HZ = (0.02, 2.0)                                           # coherence range drawn (as the stage figure)
NULL = "0.4"


def _rows(t, pair, where):
    return t[(t.pair == pair) & (t.set == where[0]) & (t.region == where[1])]


def _curves(t, pair, where, x):
    """Mice x lag (or frequency) frame of one pair's per-mouse curves."""
    d = _rows(t, pair, where)
    return d[d.kind == "animal"].pivot(index="subject", columns=x, values="value")


def compose_rows(panels, rows, name, letters="abcdefgh"):
    """Like ``paper_style.compose`` but with several panels side by side in a row. ``panels`` is the module's
    ``PANELS`` list of (name, function, height, width); ``rows`` lists the panel names of each row."""
    ps.setup()
    by = {p[0]: p for p in panels}
    heights = [max(by[n][2] for n in row) for row in rows]
    fig = plt.figure(figsize=(ps.WIDTH, sum(heights)), layout="constrained")
    letters = iter(letters)
    for row_sf, row in zip(np.atleast_1d(fig.subfigures(len(rows), 1, height_ratios=heights)), rows):
        subs = np.atleast_1d(row_sf.subfigures(1, len(row), width_ratios=[by[n][3] for n in row]))
        for sf, n in zip(subs, row):
            by[n][1](sf)
            ps.letter(sf, next(letters))
    return ps.save(fig, name)


def panel_a(sf):
    """90 s of one session; lick bouts shaded."""
    tr = ps.table(STAGE, "example_traces")
    axes = sf.subplots(4, 1, sharex=True, height_ratios=[1, 1, 1, 0.7])
    rows = [("DA", "DA (z)", ps.DA), ("NE", "NE (z)", ps.NE), ("ME", "motion\nenergy (SD)", ps.ME),
            ("lick rate", "licks\nper s", "k")]
    bout = tr[tr.trace == "inside lick bout"]
    cues = tr.t[tr.trace == "go cue"]
    for ax, (name, lab, col) in zip(axes, rows):
        d = tr[tr.trace == name]
        ax.plot(d.t, d.value, color=col, lw=0.7)
        ax.fill_between(bout.t, 0, 1, where=bout.value.to_numpy() > 0, color=ps.LICK, alpha=0.18, lw=0,
                        transform=ax.get_xaxis_transform(), zorder=0)
        for c in cues:
            ax.axvline(c, color="0.75", lw=0.6, zorder=0)
        ax.set_ylabel(lab)
        if ax is not axes[-1]:
            ax.spines["bottom"].set_visible(False)
            ax.tick_params(bottom=False)
    axes[-1].set_xlabel("time in session (s)")
    axes[-1].set_xlim(bout.t.min(), bout.t.max())
    fig_label = axes[0].text(cues.iloc[0], 1.0, " go cue", color="0.45", fontsize=ps.PT - 1, va="bottom",
                             transform=axes[0].get_xaxis_transform())
    fig_label.set_in_layout(False)
    axes[0].legend(handles=[Patch(color=ps.LICK, alpha=0.18, lw=0, label="lick bout")], loc="lower right",
                   bbox_to_anchor=(1, 1.0), handlelength=1.0)
    sf.align_ylabels(axes)


def _pair_legend(ax, n, extra=()):
    h = [Line2D([], [], color=col, label=f"{lab}, {n[pair]} mice") for pair, _, lab, col in PAIRS]
    ax.legend(handles=h + list(extra), loc="lower left", bbox_to_anchor=(0, 1.0))


def panel_b(sf):
    """Cross-correlation over the whole session, mean and SEM over mice."""
    t = ps.table(STAGE, "xcorr_curves")
    t = t[t["mask"] == "all"]
    ax = sf.subplots()
    n = {}
    for pair, where, lab, col in PAIRS:
        w = _curves(t, pair, where, "lag_s")
        n[pair] = len(w)
        ps.trace(ax, w, col)
    ps.event_line(ax)
    ps.zero_line(ax)
    ax.set_xlim(-3, 3)
    ax.set_xlabel("lag (s)")
    ax.set_ylabel("correlation r")
    _pair_legend(ax, n)


def panel_c(sf):
    """Coherence over the whole session, mean and SEM over mice; dashed: each pair's 95 % shift null."""
    t = ps.table(STAGE, "coherence_curves")
    ax = sf.subplots()
    n = {}
    for pair, where, lab, col in PAIRS:
        w = _curves(t, pair, where, "freq_hz")
        w = w.loc[:, (w.columns >= FREQ_HZ[0]) & (w.columns <= FREQ_HZ[1])]
        n[pair] = len(w)
        ps.trace(ax, w, col)
        null = _rows(t, pair, where)
        null = null[(null.kind == "null") & null.freq_hz.between(*FREQ_HZ)].sort_values("freq_hz")
        ax.plot(null.freq_hz, null.value, color=NULL, lw=0.8, ls="--")   # the three nulls coincide
    ax.set_xscale("log")
    ax.set_xlim(0.03, FREQ_HZ[1])
    ax.set_xticks([0.1, 1], ["0.1", "1"])
    ax.set_ylim(0, None)
    ax.set_xlabel("frequency (Hz)")
    ax.set_ylabel("coherence")
    ax.add_artist(ax.legend(handles=[Line2D([], [], color=NULL, lw=0.8, ls="--", label="shift null")],
                            loc="upper right"))                 # kept as an artist; the pair legend is the axes' own
    _pair_legend(ax, n)


def panel_d(sf):
    """Zero-lag r per mouse: whole session and outside lick bouts, one line per mouse."""
    a, num = ps.table(STAGE, "corr_animals"), ps.table(STAGE, "corr_summary")
    ax = sf.subplots()
    centres, names = [], []
    for i, (pair, where, lab, col) in enumerate(PAIRS):
        w = _rows(a, pair, where).pivot(index="subject", columns="mask", values="r0")[[m for m, _ in MASKS]]
        x = 2.6 * i + np.arange(2)
        ax.plot(x, w.to_numpy().T, color=col, lw=0.6, alpha=0.45, zorder=1)
        for xi, (mask, _) in zip(x, MASKS):
            ax.scatter(np.full(len(w), xi), w[mask], s=7, color=col, alpha=0.7, lw=0, zorder=2)
            ax.plot([xi - 0.3, xi + 0.3], [w[mask].mean()] * 2, color="k", lw=1.4, zorder=3, solid_capstyle="butt")
            s = _rows(num, pair, where)
            p = s[(s["mask"] == mask) & (s.measure == "r0")].p.iloc[0]
            ax.text(xi, 1.0, ps.stars(p), transform=ax.get_xaxis_transform(), ha="center", va="bottom",
                    fontsize=ps.PT - 1).set_in_layout(False)
        centres.append(x.mean())
        names.append(f"{lab}\n{len(w)} mice")
    ps.zero_line(ax)
    ticks = [c + d for c in centres for d in (-0.5, 0.5)]
    ax.set_xticks(ticks, [m[1] for m in MASKS] * len(PAIRS), rotation=35, ha="right", rotation_mode="anchor")
    ax.set_xlim(ticks[0] - 0.7, ticks[-1] + 0.7)
    ax.set_ylabel("correlation r at zero lag")
    top = ax.secondary_xaxis("top")                             # pair names above the stars
    top.set_xticks(centres, names)
    top.tick_params(length=0, pad=9, labelsize=ps.PT - 1)
    top.spines["top"].set_visible(False)
    for lab_, (_, _, _, col) in zip(top.get_xticklabels(), PAIRS):
        lab_.set_color(col)


def numbers():
    """The plan's numbers for this figure, from the tables the panels are drawn from."""
    a, num = ps.table(STAGE, "corr_animals"), ps.table(STAGE, "corr_summary")
    x = ps.table(STAGE, "xcorr_curves")
    rows = []
    for pair, where, lab, _ in PAIRS:
        g, s = _rows(a, pair, where), _rows(num, pair, where)
        w = _curves(x[x["mask"] == "all"], pair, where, "lag_s")
        r = dict(pair=lab, mice=g.subject.nunique(), sessions_or_fits=int(s.n_units.iloc[0]),
                 xcorr_peak_lag_of_mean_s=float(w.columns[np.argmax(ps.mean_sem(w)[0])]))
        for mask, name in MASKS:
            v = g[g["mask"] == mask].r0
            q = s[(s["mask"] == mask) & (s.measure == "r0")].iloc[0]
            r.update({f"r0 {name}": v.mean(), f"mice>0 {name}": f"{int((v > 0).sum())}/{len(v)}", f"p {name}": q.p})
        for band in ("0.02–0.1 Hz", "0.1–0.5 Hz"):
            r[f"coherence above null {band}"] = g[g["mask"] == "all"][f"coh_effect[{band}]"].mean()
        rows.append(r)
    return pd.DataFrame(rows).set_index("pair").T


PANELS = [("fig2a", panel_a, 2.9, ps.WIDTH), ("fig2b", panel_b, 2.7, 2.05), ("fig2c", panel_c, 2.7, 2.05),
          ("fig2d", panel_d, 2.7, 3.1)]
ROWS = [["fig2a"], ["fig2b", "fig2c", "fig2d"]]


def main():
    out = [ps.alone(fn, name, h, w) for name, fn, h, w in PANELS]
    out.append(compose_rows(PANELS, ROWS, "fig2"))
    for o in out:
        print(o)
    with pd.option_context("display.width", 200, "display.float_format", "{:.3g}".format):
        print(numbers().to_string())


if __name__ == "__main__":
    main()
