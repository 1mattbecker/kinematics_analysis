"""Fig 3. A movement relation learned between trials predicts NE in the task and leaves DA above it.

Drawn from the stored tables of ``encoding_model`` (stage 3) and, for panel d, of ``paper_panels/fig3d``:

a  ``example`` (30 s of one session's NE, the regression's prediction and its three parts). The table has no
   event times; go cues, outcomes and licks of that window are read from the session's record in
   ``m9/cache/records.pkl`` as ``encoding_model.example_session`` does (same start, same lick filter). Without
   that file the panel is drawn without them.
b  ``variance_mouse`` (R² per mouse of each part alone, and what the full regression loses without it), tests
   from ``variance_summary``. The R² is cross-validated within a session: five contiguous blocks, each
   predicted from a fit to the other four.
c  ``kernel_shapes`` (variant ``me_lick_iti``: the weights per mouse of the model fitted between trials on
   motion energy and lick rate), beside a schematic of the two fitting times.
d  ``paper_panels/fig3d/traces`` (written by ``panel_3d.py``): go-cue-aligned NE and DA per mouse, recorded and
   predicted by c's model, all trials with a response pooled. Untested until the table is downloaded.
   For the slides, ``panel_c_example`` draws that model for the example session (``fig3c_example``): motion
   energy, lick rate, and NE and DA recorded and predicted, with the time used for fitting shaded. This one
   session is fitted here with ``shared.movement_kernel`` from the session records (a ridge fit, under a second).
e  ``fitset_mouse`` (per mouse, fit sets ``default`` and ``clean``: recorded minus predicted in the task period
   = go cue to 3 s after the outcome, and the outcome period = 0 to 2 s after the outcome; R² in the task
   period), tests from ``kernel_fit_sets``.

NE 9 mice, DA (lateral NAc) 15 mice; the two medial-NAc mice are left out. No analysis here, except the
one-session fit of ``panel_c_example``.

Run from ``code/dane``:  python -m fig.paper_2026_12.fig3
"""
from __future__ import annotations

import os

import numpy as np
import pandas as pd

from fig.paper_2026_12 import paper_style as ps
from fig.paper_2026_12.fig2 import compose_rows

STAGE = "encoding_model"
SIGNALS = [("PL", "NE"), ("latNAcc", "DA")]                    # region code of the stored tables, signal
EXAMPLE_SESSION = "818586_2026-01-29"                           # the session of ``example.csv`` (its NE site)
RECORDS = os.path.join(ps.SCRATCH, "m9", "cache", "records.pkl")
FIG3D = os.path.join(ps.SCRATCH, "paper_panels", "fig3d", "traces.parquet")
PREDICTED = "k"                                                 # every prediction is drawn in black
#: the regression's three parts: column of ``example``, block letter of ``variance_mouse``, label, colour
PARTS = [("task_events", "E", "task events", ps.MOVE_LICK), ("licks", "L", "licks", ps.LICK),
         ("me_part", "M", "motion energy", ps.ME)]
VARIANT = "me_lick_iti"                                         # between-trial model: motion energy + lick rate
#: fit set of the stored tables -> (label, s after the outcome, s before the next go cue)
FIT_TIMES = [("default", "between trials", 3.0, 0.5), ("clean", "far from trials", 6.4, 1.4)]
FIT_TICKS = ["between\ntrials", "far from\ntrials"]
PERIODS = [("offset_task", "task period"), ("offset_outcome", "outcome period")]


def _missing(sf, text="table not downloaded"):
    ax = sf.subplots()
    ax.text(0.5, 0.5, text, ha="center", va="center", transform=ax.transAxes, color="0.4")
    ax.set_xticks([])
    ax.set_yticks([])
    return ax


def _stars(ax, x, p):
    ax.text(x, 1.0, ps.stars(p), transform=ax.get_xaxis_transform(), ha="center", va="bottom",
            fontsize=ps.PT - 1).set_in_layout(False)


def _groups(ax, centres, labels, colors=None):
    """Group names above the stars (as Fig 1d)."""
    top = ax.secondary_xaxis("top")
    top.set_xticks(centres, labels)
    top.tick_params(length=0, pad=9, labelcolor="0.4", labelsize=ps.PT)
    top.spines["top"].set_visible(False)
    for lab, c in zip(top.get_xticklabels(), colors or []):
        lab.set_color(c)


def example_events():
    """Go cues, outcomes and licks of the example window, in the window's time (s), or None without the session
    records. The same lines as ``encoding_model.example_session``: the window starts 2 s before the first go cue
    at or after the session's median go cue; licks after the 40 ms filter with the choice lick kept."""
    if not os.path.exists(RECORDS):
        return None
    from analysis import encoding_model as em
    from shared import trial_table as s4
    from shared.stage4_trials import read_m9_records          # key-checked (review F-3)
    rec = next(r for r in read_m9_records(RECORDS) if r["ses_idx"] == EXAMPLE_SESSION)
    cues = rec["trials"][em.CUE].to_numpy()
    start = cues[cues >= np.nanmedian(cues)][0] - 2.0
    fl = s4.trial_flags(rec["trials"])
    ev = [pd.DataFrame(dict(event="go cue", time=fl["go_cue"])),
          # rewarded = water delivered (earned or auto water, review H-1), as stage 3's outcome events
          pd.DataFrame(dict(event=np.where(fl["rewarded"], "rewarded", "unrewarded"), time=fl["outcome"])),
          pd.DataFrame(dict(event="lick", time=em.filtered_licks(rec, em.Settings())))]
    ev = pd.concat(ev, ignore_index=True).dropna()
    ev["time"] -= start
    return ev[(ev.time >= 0) & (ev.time < em.WIN_S)]


def panel_a(sf):
    """30 s of one session: NE, the regression's prediction, its three parts."""
    ex, ev = ps.table(STAGE, "example"), example_events()
    axes = sf.subplots(3, 1, sharex=True, height_ratios=[1.3, 1.1, 0.4])
    axes[0].plot(ex.time, ex.signal, color=ps.NE, lw=0.8, label="NE, recorded")
    axes[0].plot(ex.time, ex.fit, color=PREDICTED, lw=1.0, label="predicted from task events, licks and motion energy")
    axes[0].set_ylabel("NE (z)")
    axes[0].legend(loc="lower left", bbox_to_anchor=(0.12, 1.0), ncol=2)
    for col, _, lab, c in PARTS:
        axes[1].plot(ex.time, ex[col], color=c, lw=1.0, label=lab)
    axes[1].set_ylabel("part of the\nprediction (z)")
    axes[1].legend(loc="upper left", ncol=3, bbox_to_anchor=(0.12, 1.1))
    ax = axes[2]
    cues = [] if ev is None else ev.time[ev.event == "go cue"]
    for a in axes:
        for c in cues:
            a.axvline(c, color="0.75", lw=0.6, zorder=0)
        if a is not ax:
            a.spines["bottom"].set_visible(False)
            a.tick_params(bottom=False)
    if ev is not None:
        ax.vlines(ev.time[ev.event == "lick"], 0, 0.8, color="k", lw=0.5)
        for kind, kw in (("rewarded", dict(marker="v", s=14, color=ps.REW, lw=0)),
                         ("unrewarded", dict(marker="x", s=12, color=ps.UNR, lw=0.9))):
            t = ev.time[ev.event == kind]
            ax.scatter(t, [1.5] * len(t), **kw)
        axes[0].text(cues.iloc[0], 1.0, " go cue", color="0.45", fontsize=ps.PT - 1, va="bottom",
                     transform=axes[0].get_xaxis_transform()).set_in_layout(False)
        h = [ax.scatter([], [], marker="v", s=14, color=ps.REW, lw=0, label="rewarded"),
             ax.scatter([], [], marker="x", s=12, color=ps.UNR, lw=0.9, label="unrewarded")]
        axes[0].add_artist(axes[0].get_legend())                # keep the trace legend; outcomes at the right
        axes[0].legend(handles=h, loc="lower right", ncol=2, bbox_to_anchor=(1, 1.0))
    ax.set_ylim(-0.1, 2.1)
    ax.set_yticks([0.4, 1.5], ["licks", "outcome"])
    ax.tick_params(left=False)
    ax.spines["left"].set_visible(False)
    ax.set_xlabel("time (s)")
    ax.set_xlim(0, 30)
    sf.align_ylabels(axes[:2])


def panel_b(sf):
    """Variance explained by each part alone, and lost without it (unique), per mouse."""
    v, num = ps.table(STAGE, "variance_mouse"), ps.table(STAGE, "variance_summary")
    axes = sf.subplots(1, 2)
    kinds = [("alone", "alone"), ("added last", "unique")]
    for ax, (region, sig) in zip(axes, SIGNALS):
        g = v[v.region == region]
        for i, (_, block, _, col) in enumerate(PARTS):
            for j, (kind, _) in enumerate(kinds):
                measure = f"R2cv: {block} {kind}"
                ps.dots(ax, 2 * i + j, g[measure], col, seed=2 * i + j)
                _stars(ax, 2 * i + j, num[(num.region == region) & (num.measure == measure)].p.iloc[0])
        ps.zero_line(ax)
        for x in (1.5, 3.5):
            ax.axvline(x, color="0.8", lw=0.6)
        ax.set_xticks(range(6), [k[1] for k in kinds] * 3)
        ax.set_ylabel(f"{sig} variance explained\nin left-out data (R²)", color=ps.SIGNAL_COLOR[sig])
        _groups(ax, [0.5, 2.5, 4.5], [p[2] for p in PARTS])
        side = dict(NE=(0.02, "left"), DA=(0.99, "right"))[sig]   # the corner without dots
        ax.text(side[0], 0.97, f"{sig}, {len(g)} mice", color=ps.SIGNAL_COLOR[sig], transform=ax.transAxes,
                ha=side[1], va="top")
    lim = max(ax.get_ylim()[1] for ax in axes)                  # NE and DA are compared: one scale
    for ax in axes:
        ax.set_ylim(-0.02, lim)


def _fit_time_strip(sf):
    """Schematic: the time between two trials used to fit the movement model (two rules)."""
    left, right = sf.subplots(1, 2, sharey=True, gridspec_kw=dict(wspace=0.08))
    for y, (_, _, after, before) in zip((1, 0), FIT_TIMES):
        left.plot([after, 20], [y, y], color="0.45", lw=5, solid_capstyle="butt")
        right.plot([-20, -before], [y, y], color="0.45", lw=5, solid_capstyle="butt")
    for ax in (left, right):
        ps.event_line(ax)
        ax.set_ylim(-0.7, 1.7)
    left.set_xlim(-1, 9)
    left.set_xticks([0] + [f[2] for f in FIT_TIMES], ["0"] + [f"{f[2]:g}" for f in FIT_TIMES])
    left.set_yticks([1, 0], [f[1] for f in FIT_TIMES])
    left.tick_params(left=False)
    left.spines["left"].set_visible(False)
    left.set_xlabel("time from\noutcome (s)")
    right.set_xlim(-1.9, 0.3)
    right.set_xticks([-f[3] for f in FIT_TIMES[::-1]] + [0], [f"−{f[3]:g}" for f in FIT_TIMES[::-1]] + ["0"])
    right.spines["left"].set_visible(False)
    right.tick_params(left=False)
    right.set_xlabel("time to next\ngo cue (s)")
    left.set_title("time used for fitting", loc="left")


def panel_c(sf):
    """The movement model fitted between trials: the time it is fitted on, and its weights against lag."""
    s = ps.table(STAGE, "kernel_shapes")
    s = s[s.variant == VARIANT]
    strip, weights = sf.subfigures(1, 2, width_ratios=[1.25, 1.75])
    _fit_time_strip(strip)
    axes = weights.subplots(1, 2)
    for ax, (trace, title, xlabel, unit) in zip(axes, [("me", "motion energy", "time from movement (s)", "z per SD"),
                                                       ("lick", "lick rate", "time from lick (s)", "z per lick/s")]):
        for region, sig in SIGNALS:
            w = s[(s.region == region) & (s.trace == trace)].pivot(index="subject", columns="lag", values="weight")
            ps.trace(ax, w, ps.SIGNAL_COLOR[sig], f"{sig}, {len(w)} mice")
        ps.zero_line(ax)
        ps.event_line(ax)
        ax.set_title(title)
        ax.set_xlabel(xlabel)
        ax.set_ylabel(f"weight ({unit})")
    axes[0].legend(loc="upper right")


def movement_example(length_s=45.0):
    """The movement model of panel c for the example session, fitted here as stage 3 fits it
    (``shared.movement_kernel``: motion energy and lick rate, raised cosines, fitted between trials): the
    session grid's time, motion energy, lick rate, NE and DA recorded and predicted, and the samples used for
    fitting, cut to ``length_s`` seconds from the start of panel a's window. None without the session records."""
    if not os.path.exists(RECORDS):
        return None
    from shared import config as cfg
    from shared import movement_kernel as mk
    from shared.stage4_trials import read_m9_records          # key-checked (review F-3)
    rec = next(r for r in read_m9_records(RECORDS) if r["ses_idx"] == EXAMPLE_SESSION)
    fl, masks = mk.session_masks(rec, span=mk.COS_SPAN)
    lick = mk.lick_rate(rec, keep_choice=True)[0]
    _, _, preds = mk.session_fits(rec, fl, masks, traces=[rec["me"], lick], form="cos", fit_set="iti_span")
    t = rec["t0"] + np.arange(rec["n"]) / rec["fs"]
    cues = fl["go_cue"].to_numpy(float)
    start = cues[cues >= np.nanmedian(cues)][0] - 2.0
    sel = (t >= start) & (t < start + length_s)
    out = dict(time=t[sel] - start, me=np.asarray(rec["me"], float)[sel], lick=lick[sel],
               fitted=masks["iti_span"][sel], session=rec["ses_idx"])
    for ch in rec["z"]:
        sig = dict(SIGNALS).get(cfg.region_of(ch))
        if sig:
            out[sig] = (np.asarray(rec["z"][ch], float)[sel], preds[ch][sel])
    for name in ("go_cue", "outcome"):
        v = fl[name].to_numpy(float) - start
        out[name] = v[(v >= 0) & (v < length_s)]
    return out


def panel_c_example(sf):
    """One session: motion energy and lick rate, and NE and DA recorded and predicted by the movement model;
    the time used for fitting is shaded."""
    e = movement_example()
    if e is None:
        return _missing(sf, "session records not downloaded")
    rows = [("me", "motion\nenergy (SD)", ps.ME), ("lick", "licks\nper s", "k"), ("NE", "NE (z)", ps.NE),
            ("DA", "DA (z)", ps.DA)]
    axes = sf.subplots(4, 1, sharex=True, height_ratios=[0.9, 0.6, 1.3, 1.3])
    for ax, (key, ylabel, col) in zip(axes, rows):
        edges = np.flatnonzero(np.diff(np.r_[0, e["fitted"].astype(int), 0]))
        for a, b in zip(edges[::2], edges[1::2]):
            ax.axvspan(e["time"][a], e["time"][b - 1], color="0.9", lw=0, zorder=0)
        for c in e["go_cue"]:
            ax.axvline(c, color="0.6", lw=0.6, ls=":", zorder=1)
        if key in ("NE", "DA"):
            ax.plot(e["time"], e[key][0], color=col, lw=0.8, label="recorded")
            ax.plot(e["time"], e[key][1], color=PREDICTED, lw=1.0, label="predicted from movement")
        else:
            ax.plot(e["time"], e[key], color=col, lw=0.8)
        ax.set_ylabel(ylabel)
        if ax is not axes[-1]:
            ax.spines["bottom"].set_visible(False)
            ax.tick_params(bottom=False)
    axes[2].legend(loc="lower right", bbox_to_anchor=(1, 0.93), ncol=2)
    axes[0].text(e["go_cue"][0], 1.0, " go cue", color="0.45", fontsize=ps.PT - 1, va="bottom",
                 transform=axes[0].get_xaxis_transform()).set_in_layout(False)
    axes[0].set_title("gray: time used for fitting", loc="right", color="0.4")
    axes[-1].set_xlabel("time (s)")
    axes[-1].set_xlim(0, e["time"][-1])
    sf.align_ylabels(axes)


def panel_d(sf):
    """Go-cue-aligned NE and DA, recorded and predicted from movement (mouse mean and SEM)."""
    if not os.path.exists(FIG3D):
        return _missing(sf)
    t = pd.read_parquet(FIG3D)
    t = t[t.outcome == "pooled"]
    axes = sf.subplots(1, 2)
    for ax, (_, sig) in zip(axes, SIGNALS):
        g = t[t.signal == sig]
        for kind, col, lab in (("observed", ps.SIGNAL_COLOR[sig], "recorded"),
                               ("predicted", PREDICTED, "predicted from movement")):
            ps.trace(ax, g[g.trace == kind].pivot(index="mouse", columns="time_s", values="value"), col, lab)
        ps.event_line(ax)
        ax.set_title(f"{sig}, {g.mouse.nunique()} mice", color=ps.SIGNAL_COLOR[sig])
        ax.set_xlabel("time from go cue (s)")
        ax.set_ylabel("z")
        ax.set_xlim(-2, 6)
        ax.legend(loc="upper right")
    return axes


def panel_e(sf):
    """Recorded minus predicted per mouse (task and outcome period, two fitting times), and NE's R² in the task."""
    m, num = ps.table(STAGE, "fitset_mouse"), ps.table(STAGE, "kernel_fit_sets")
    m, num = m[m.variant == VARIANT], num[num.variant == VARIANT]
    axes = sf.subplots(1, 3, width_ratios=[4, 4, 2.6])

    def column(ax, x, region, fit_set, measure, col):
        ps.dots(ax, x, m[(m.region == region) & (m.fit_set == fit_set)][measure], col, seed=x)
        q = num[(num.region == region) & (num.fit_set == fit_set) & (num.measure == measure)]
        _stars(ax, x, q.p.iloc[0])

    for ax, (region, sig) in zip(axes, SIGNALS):
        for i, (measure, _) in enumerate(PERIODS):
            for j, (fit_set, *_) in enumerate(FIT_TIMES):
                column(ax, 2 * i + j, region, fit_set, measure, ps.SIGNAL_COLOR[sig])
        ps.zero_line(ax)
        ax.axvline(1.5, color="0.8", lw=0.6)
        ax.set_xticks(range(4), FIT_TICKS * 2)
        ax.set_ylabel(f"{sig} recorded minus\npredicted from movement (z)", color=ps.SIGNAL_COLOR[sig])
        _groups(ax, [0.5, 2.5], [p[1] for p in PERIODS])
        ax.set_xlabel("time used for fitting")
    lim = [f(a.get_ylim()[k] for a in axes[:2]) for k, f in ((0, min), (1, max))]   # NE against DA: one scale
    for ax in axes[:2]:
        ax.set_ylim(lim)
    ax = axes[2]
    for j, (fit_set, *_) in enumerate(FIT_TIMES):
        column(ax, j, "PL", fit_set, "r2_task", ps.NE)
    ps.zero_line(ax)
    ax.set_xticks(range(2), FIT_TICKS)
    ax.set_xlim(-0.6, 1.6)
    ax.set_ylabel("NE variance predicted\nfrom movement (R²)", color=ps.NE)
    _groups(ax, [0.5], ["task period"])
    ax.set_xlabel("time used for fitting")


def numbers():
    """The plan's numbers for this figure, from the tables the panels are drawn from."""
    v, m = ps.table(STAGE, "variance_mouse"), ps.table(STAGE, "fitset_mouse")
    m = m[m.variant == VARIANT]
    rows = []
    for region, sig in SIGNALS:
        g = v[v.region == region]
        for _, block, lab, _ in PARTS:
            for kind, name in (("alone", "alone"), ("added last", "unique")):
                x = g[f"R2cv: {block} {kind}"]
                rows.append(dict(panel="b", signal=sig, measure=f"{lab} {name}", mean=x.mean(), median=x.median(),
                                 mice_positive=f"{int((x > 0).sum())}/{len(x)}"))
        for fit_set, lab, *_ in FIT_TIMES:
            for col in ("offset_task", "offset_outcome", "r2_task"):
                x = m[(m.region == region) & (m.fit_set == fit_set)][col]
                rows.append(dict(panel="e", signal=sig, measure=f"{col}, fitted {lab}", mean=x.mean(),
                                 median=x.median(), mice_positive=f"{int((x > 0).sum())}/{len(x)}"))
    if os.path.exists(FIG3D):
        t = pd.read_parquet(FIG3D)
        t = t[(t.outcome == "pooled") & (t.trace == "observed minus predicted")]
        for (sig, a, b), g in [((s, a, b), t[(t.signal == s) & (t.time_s >= a - 1e-9) & (t.time_s < b - 1e-9)])
                               for s in ("NE", "DA") for a, b in ((0, 2), (2, 6))]:
            x = g.groupby("mouse").value.mean()
            rows.append(dict(panel="d", signal=sig, measure=f"recorded minus predicted, {a}-{b} s", mean=x.mean(),
                             median=x.median(), mice_positive=f"{int((x > 0).sum())}/{len(x)}"))
    return pd.DataFrame(rows)


PANELS = [("fig3a", panel_a, 2.3, ps.WIDTH), ("fig3b", panel_b, 1.8, ps.WIDTH), ("fig3c", panel_c, 1.7, ps.WIDTH),
          ("fig3d", panel_d, 1.6, ps.WIDTH), ("fig3e", panel_e, 1.95, ps.WIDTH)]
ROWS = [[p[0]] for p in PANELS]
#: drawn for the slides only, not part of the assembled figure
SLIDE_PANELS = [("fig3c_example", panel_c_example, 3.0, ps.WIDTH)]


def main():
    out = [ps.alone(fn, name, h, w) for name, fn, h, w in PANELS + SLIDE_PANELS]
    out.append(compose_rows(PANELS, ROWS, "fig3"))
    for o in out:
        print(o)
    with pd.option_context("display.width", 200, "display.float_format", "{:.3f}".format):
        print(numbers().to_string(index=False))


if __name__ == "__main__":
    main()
