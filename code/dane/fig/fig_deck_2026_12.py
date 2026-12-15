"""Deck figures, 2026-12: the results figures relabelled for an outside audience.

A presentation pass only. Each figure is drawn by its stage module's own plot function from the stored stage
outputs (``scratch/dane/reorg/<stage>/``), so data, selection and numbers are those of the results; then this
script relabels it in plain words, applies the house style (Arial, DA #1f4e9c, NE #d95f02, ME #404040, rewarded
#B87F00, unrewarded #7A7A7A, no top/right spines, text >= 10 pt at 11 in wide), keeps the panels the deck shows,
and writes PNG (300 dpi) and SVG to ``docs/dane_results/figures/deck_2026-12/``.

The two single-session figures made for the deck (slides 19 and 28) are drawn here with the same code as
``scratch/dane/deck/deck_figures.py``, from the same inputs.

Every number printed on a figure (annotations, titles, legends; not tick labels) is compared before and after the
relabelling; ``numbers_check.csv`` lists them.

Run from ``code/dane``:  /opt/conda/bin/python -m fig.fig_deck_2026_12 [slide numbers]
Needs the stage outputs in /root/capsule/scratch/dane/reorg/ and, for slides 19 and 28, scratch/dane/s4b/.
Arial is used where installed; the PNGs here render with Liberation Sans (metric-compatible with Arial); the
SVGs keep text as text with font-family Arial.
"""
from __future__ import annotations

import glob
import os
import re
import sys
from collections import Counter

import logging

import matplotlib

matplotlib.use("Agg")
logging.getLogger("matplotlib.font_manager").setLevel(logging.ERROR)
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import colors as mcolors
from matplotlib.collections import Collection
from matplotlib.gridspec import GridSpec
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.text import Text

from analysis import encoding_model as em
from analysis import outcome_coding as oc
from analysis import precue_state as ps
from analysis import signal_relations as sr
from analysis import signals_overview as so
from analysis import trial_coupling as tc

SCRATCH = os.environ.get("DANE_SCRATCH", "/root/capsule/scratch/dane")   # stored tables; set DANE_SCRATCH to a local copy
REORG = os.path.join(SCRATCH, "reorg")
OUT = "/root/capsule/docs/dane_results/figures/deck_2026-12"
DA, NE, ME, REW, UNR = "#1f4e9c", "#d95f02", "#404040", "#B87F00", "#7A7A7A"
WIDTH_IN = 11.0                      # figures wider than this are scaled down to it (aspect kept)
MIN_PT = 10.0                        # smallest text, pt, at that width

plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "Liberation Sans", "DejaVu Sans"],
                     "svg.fonttype": "none", "axes.spines.top": False, "axes.spines.right": False,
                     "pdf.fonttype": 42})

# ---- relabelling: (regex, replacement), applied in order to every text --------------------------------------
GLOBAL = [
    (r"ME \(SD above floor\)", "ME (SD above session floor)"),
    (r"SD above floor", "SD above session floor"),
    (r"ME floor-SD", "ME: SD above session floor"),
    (r"DA \(lateral NAc, dLight\)", "DA"), (r"NE \(PL, LC-axon GCaMP\)", "NE"), (r"ME \(bottom camera\)", "ME"),
    (r"DA \(latNAcc\)", "DA"), (r"NE \(PL\)", "NE"), (r"ME \(bottom\)", "ME"),
    (r"latNAcc\(L\)-DA", "DA"), (r"PL\(L\)-LCAxonCa", "NE"),
    (r"Q_sum", "summed Q"), (r"Q_chosen", "Q chosen"),
]

# ---- colours: exact old colours -> house colours, per kind -----------------------------------------------------
C_REW = {"#E69F00": REW}
C_UNR = {"#9b9b9b": UNR, "#999999": UNR}
C_UNR055 = {"0.55": UNR}
C_ME = {"0.3": ME, "#444444": ME, "0.25": ME}


def _rgb(c):
    return np.array(mcolors.to_rgb(c))


def recolor(fig, cmap):
    """Replace colours equal (within 0.01) to a key of ``cmap`` by its value, keeping alpha, on every artist."""
    if not cmap:
        return
    keys = [(_rgb(k), mcolors.to_rgb(v)) for k, v in cmap.items()]

    def sub(c):
        try:
            rgba = mcolors.to_rgba(c)
        except (ValueError, TypeError):
            return c
        for k, v in keys:
            if np.all(np.abs(np.array(rgba[:3]) - k) < 0.01):
                return (*v, rgba[3])
        return c

    def sub_arr(arr):
        arr = np.array(arr, dtype=float, copy=True)
        if arr.ndim == 2 and arr.shape[1] == 4:
            for i in range(len(arr)):
                arr[i] = sub(tuple(arr[i]))
        return arr

    for a in fig.findobj(Line2D):
        a.set_color(sub(a.get_color()))
        for get, put in ((a.get_markerfacecolor, a.set_markerfacecolor),
                         (a.get_markeredgecolor, a.set_markeredgecolor)):
            c = get()
            if not (isinstance(c, str) and c in ("none", "auto")):
                put(sub(c))
    for a in fig.findobj(Patch):
        a.set_facecolor(sub(a.get_facecolor()))
        a.set_edgecolor(sub(a.get_edgecolor()))
    for a in fig.findobj(Collection):
        fc, ec = a.get_facecolor(), a.get_edgecolor()
        if len(fc):
            a.set_facecolor(sub_arr(fc))
        if len(ec):
            a.set_edgecolor(sub_arr(ec))
    for a in fig.findobj(Text):
        a.set_color(sub(a.get_color()))


# ---- helpers -----------------------------------------------------------------------------------------------
def _is_tick(t, fig):
    for ax in fig.axes:
        for axis in (ax.xaxis, ax.yaxis):
            if t in axis.get_ticklabels(minor=False) or t in axis.get_ticklabels(minor=True):
                return True
    return False


NUM = re.compile(r"[−\-+]?\d[\d,]*(?:\.\d+)?")


def numbers(fig):
    """Numbers in every non-tick text (titles, labels, legends, annotations)."""
    out = []
    for t in fig.findobj(Text):
        s = t.get_text()
        if s and t.get_visible() and not _is_tick(t, fig):
            out += [x.replace("−", "-").lstrip("+") for x in NUM.findall(s)]
    return Counter(out)


def relabel(fig, rules):
    for t in fig.findobj(Text):
        s = t.get_text()
        if not s:
            continue
        for pat, rep in rules:
            s = re.sub(pat, rep, s)
        t.set_text(s)


def keep_axes(fig, keep):
    """Delete every axes not in ``keep`` and lay the kept ones out on a fresh grid of their own rows/columns."""
    keep = list(keep)
    for ax in list(fig.axes):
        if ax not in keep:
            fig.delaxes(ax)
    specs = [ax.get_subplotspec() for ax in keep]
    if any(s is None for s in specs):
        return
    r0 = min(s.rowspan.start for s in specs); r1 = max(s.rowspan.stop for s in specs)
    c0 = min(s.colspan.start for s in specs); c1 = max(s.colspan.stop for s in specs)
    gs = GridSpec(r1 - r0, c1 - c0, figure=fig)
    for ax, s in zip(keep, specs):
        ax.set_subplotspec(gs[s.rowspan.start - r0:s.rowspan.stop - r0, s.colspan.start - c0:s.colspan.stop - c0])


def finish(fig, size=None):
    """Size (aspect kept, width capped at WIDTH_IN), min font, spines, layout."""
    w, h = size if size is not None else fig.get_size_inches()
    if w > WIDTH_IN:
        w, h = WIDTH_IN, h * WIDTH_IN / w
    fig.set_size_inches(w, h)
    for t in fig.findobj(Text):
        if t.get_fontsize() < MIN_PT:
            t.set_fontsize(MIN_PT)
        t.set_fontfamily(plt.rcParams["font.sans-serif"])
    for ax in fig.axes:
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
    if fig._suptitle is not None and not fig._suptitle.get_text().strip():
        fig._suptitle.remove(); fig._suptitle = None
    fig.tight_layout()


def drop_suptitle(fig):
    if fig._suptitle is not None:
        fig._suptitle.set_text("")


def set_suptitle(fig, text, size=11):
    drop_suptitle(fig)
    fig.suptitle(text, x=0.01, ha="left", fontsize=size)


def legend_size(fig, size=MIN_PT):
    for ax in fig.axes:
        lg = ax.get_legend()
        if lg is not None:
            for t in lg.get_texts():
                t.set_fontsize(size)


# ---- stored stage outputs -----------------------------------------------------------------------------------
def load(stage):
    d = {}
    for f in glob.glob(f"{REORG}/{stage}/*.parquet"):
        d[os.path.basename(f)[:-8]] = pd.read_parquet(f)
    for f in glob.glob(f"{REORG}/{stage}/*.csv"):
        k = os.path.basename(f)[:-4]
        d.setdefault(k, pd.read_csv(f))
    return d


_T = {}


def T(stage):
    if stage in _T:
        return _T[stage]
    d = load(stage)
    if stage == "outcome_coding":
        d["_settings"] = oc.Settings()
    if stage == "precue_state":
        d["_settings"] = ps.Settings()

        def iv(x):
            a, b = re.match(r"[\(\[]([^,]+), ([^\]\)]+)[\]\)]", x).groups()
            return pd.Interval(float(a), float(b), closed="right")

        d["tail_raw_bins"]["tbin"] = d["tail_raw_bins"]["tbin"].map(iv)
    if stage == "encoding_model":
        d["_variance_mouse"] = d["variance_mouse"].set_index(["region", "subject"])
        d["_fitset_mouse"] = d["fitset_mouse"].set_index(["fit_set", "variant", "region", "subject"])
        # the example session's window is stored without its metadata (session, channel, task events); rebuild
        # it with the module's own function on that one session (checked identical to example.csv)
        res = em.run(sections=["variance"], sessions=["818586_2026-01-29"], n_jobs=1, verbose=False)
        old = d["example"]
        new = res["example"]
        assert np.allclose(old.to_numpy(float), new[old.columns].to_numpy(float), atol=1e-9), "example changed"
        d["example"] = new
    _T[stage] = d
    return d


# ======================================================================================================
# one builder per slide: returns (fig, note on what changed)
# ======================================================================================================
def s06():
    fig = so.plot_example(T("signals_overview"))
    a = fig.axes
    relabel(fig, GLOBAL + [
        (r"One session \(818586_2026-01-20\): DA, NE and movement with licks and task events",
         "One minute of one session: DA, NE and movement (ME), with licks and task events"),
        (r"^ME\n\(SD above floor\)$", "ME (SD above\nsession floor)"),
        (r"^ME onset$", "movement onset"), (r"session time \(s\); dashed lines: go cues", "time in session (s) · dashed lines: go cues"),
    ])
    a[0].set_ylabel("DA (z)"); a[1].set_ylabel("NE (z)"); a[2].set_ylabel("ME (SD above\nsession floor)")
    recolor(fig, {**C_REW, **C_UNR, **C_UNR055})
    finish(fig)
    return fig, "channel codes in y labels -> DA / NE / ME; session ID out of the title; ME unit; house colours; text >= 10 pt"


def s07():
    fig = so.plot_task_traces(T("signals_overview"))
    relabel(fig, GLOBAL + [
        (r"DA, NE and ME by outcome \(kept trials, each cut at the next go cue; mean ± SEM over mice\)",
         "DA, NE and movement (ME) by outcome · mean ± SEM over mice · each trial ends at the next go cue"),
        (r"aligned to the choice \(outcome\)", "aligned to the choice (= outcome)"),
        (r"\(n=(\d+) mice\)", r"(\1 mice)"),
    ])
    recolor(fig, {**C_REW, **C_UNR})
    legend_size(fig)
    finish(fig)
    return fig, "'kept trials' out of the title; ME unit; house colours; legend text 10 pt"


CTX_SHORT = {"ME onset, licking": "movement + licking", "ME onset, no licking": "movement only"}
CTX_LEG = [(r" \(n=\d+\)$", ""), (r"^ME onset, licking$", "movement onset with licking"),
           (r"^ME onset, no licking$", "movement onset, no licking")]


def _contexts(rows):
    fig = so.plot_movement_contexts(T("signals_overview"))
    drop_suptitle(fig)
    ax = fig.axes
    relabel(fig, GLOBAL + [
        (r"^(rewarded|unrewarded|no response|lick bout) \(n=\d+\)$", r"\1"),
        (r"^ME onset, licking \(n=\d+\)$", "movement with licking"),
        (r"^ME onset, no licking \(n=\d+\)$", "movement, no licking"),
        (r"time from event onset", "time from onset"),
    ])
    recolor(fig, {**C_REW, **C_UNR055})
    mice = {"DA": 15, "NE": 9, "ME": 15}
    if rows == "traces":
        keep = ax[0:6]
        for k, a in enumerate(keep):
            sig = ["DA", "NE", "ME"][k % 3]
            a.set_title(f"{sig}, {'task trials' if k < 3 else 'ITI'} ({mice[sig]} mice)", loc="left",
                        color={"DA": DA, "NE": NE, "ME": ME}[sig], fontsize=11)
            lg = a.get_legend()
            if lg is not None:
                lg.remove()
            if k % 3 == 0:
                h, l = a.get_legend_handles_labels()
                for pat, rep in CTX_LEG:
                    l = [re.sub(pat, rep, x) for x in l]
                a.legend(h, l, fontsize=MIN_PT, frameon=False, loc="upper right")
            if sig == "ME":
                a.set_ylabel("ME (SD above\nsession floor)")
        for k in range(3):  # head room for the legends, same range in both rows (as in the module figure)
            lo, hi = keep[k].get_ylim()
            for a in (keep[k], keep[k + 3]):
                a.set_ylim(lo, hi + 0.35 * (hi - lo))
    else:
        keep = ax[6:9]
        for a, sig in zip(keep, ["DA", "NE", "ME"]):
            a.set_title(sig, loc="left", color={"DA": DA, "NE": NE, "ME": ME}[sig], fontsize=11, pad=4)
            a.set_xticks(a.get_xticks(), [CTX_SHORT.get(t.get_text(), t.get_text()) for t in a.get_xticklabels()],
                         rotation=40, ha="right", rotation_mode="anchor")
            for t in a.texts:  # "15/15 ***" -> two lines
                t.set_text(t.get_text().replace(" ", "\n", 1))
            if sig == "ME":
                a.set_ylabel("response (SD above\nsession floor)")
        fig.suptitle("Response per mouse: mean 0–1 s after minus −1 to −0.2 s before the event (task trials: the go "
                     "cue) · bar = mean · above: mice above zero, Wilcoxon test over mice", x=0.01, ha="left",
                     fontsize=MIN_PT)
    keep_axes(fig, keep)
    return fig


def s08():
    fig = _contexts("traces")
    finish(fig, (11, 11 / 2.088))
    return fig, ("deck crop (traces) as its own figure; 'inter-trial' -> 'ITI'; 'ME onset' -> 'movement'; "
                 "number of mice in the panel titles, one legend per row; y range extended upwards for the legend "
                 "(still shared between rows); ME unit; house colours")


def s09():
    fig = _contexts("responses")
    finish(fig, (11, 11 / 2.6))
    return fig, ("deck crop (per-mouse responses) as its own figure; panel titles shortened, the response definition "
                 "in one line above; tick labels in words; ME unit; house colours; a little taller than the deck crop")


def _corr(panel):
    fig = sr.fig_correlation(T("signal_relations"))
    drop_suptitle(fig)
    relabel(fig, GLOBAL + [
        (r"^example session 800886_2025-09-03 \(traces offset; ME and lick rate z-scored for display\)$",
         "One session (traces offset; ME and lick rate z-scored for display)"),
        (r"green = inside lick bouts, dotted = go cue", "green = inside lick bouts · dotted lines = go cue"),
        (r"^zero-lag r \(mouse means\)$", "correlation r\n(mean per mouse)"),
        (r"^all time$", "all of the session"),
    ])
    ax = fig.axes
    if panel == "example":
        keep_axes(fig, [ax[0]])
        x0 = min(l.get_xdata()[0] for l in ax[0].get_lines() if len(l.get_xdata()) > 100)
        for t in ax[0].texts:  # trace names: left of the traces, outside the drawn data
            t.set_fontsize(MIN_PT)
            t.set_x(x0 - 1.5)
        ax[0].set_xlim(x0 - 13, ax[0].get_xlim()[1])
        ax[0].spines["left"].set_visible(False); ax[0].set_yticks([])
    else:
        keep_axes(fig, ax[1:4])
        for a in ax[1:4]:
            a.set_xticks(a.get_xticks(), [t.get_text() for t in a.get_xticklabels()], rotation=35, ha="right")
    return fig


def s11():
    fig = _corr("example")
    finish(fig, (11, 11 / 4.58))
    return fig, "deck crop (example session) as its own figure; session ID out of the title; text >= 10 pt"


PAIRS3 = ["ne_da", "da_me", "ne_me"]   # slide 12: the three signal pairs, no lick-rate pairs
EXAMPLE_MOUSE = "800886"                # the example session's mouse (slide 11); has DA, NE and ME


def s12():
    """Examples (one mouse), averages (mean ± SEM over mice) and summary for DA–NE, DA–ME, NE–ME, from stage 2's
    stored tables, drawn with the stage module's own plot functions on the three pairs only."""
    t = dict(T("signal_relations"))
    a = t["corr_animals"]
    t["corr_animals"] = a[a["pair"].isin(PAIRS3)]
    ex = dict(t)
    for k in ("xcorr_curves", "coherence_curves"):
        c = t[k]
        ex[k] = c[(c["kind"] == "null") | (c["subject"].astype(str) == EXAMPLE_MOUSE)]
    fig = plt.figure(figsize=(11, 6.2))
    gs = GridSpec(2, 12, figure=fig, height_ratios=[1, 1.1])
    axs = [fig.add_subplot(gs[0, i * 3:(i + 1) * 3]) for i in range(4)]
    sr.plot_xcorr(ex, axs[0]); sr.plot_xcorr(t, axs[1])
    sr.plot_coherence(ex, axs[2]); sr.plot_coherence(t, axs[3])
    for ln in [l for l in axs[2].get_lines() if l.get_linestyle() == "--"]:
        ln.remove()   # the null is pooled over mice, not this mouse's own; shown on the average only
    b = [fig.add_subplot(gs[1, i * 4:(i + 1) * 4]) for i in range(3)]
    sr.plot_r0(t, b[0], mask="all"); sr.plot_coherence_bands(t, b[1]); sr.plot_r0(t, b[2], mask="out")
    for ax in axs[:2]:
        ax.set_xlim(-3, 3); ax.set_xlabel("lag (s)"); ax.set_ylabel("correlation r")
    for ax in axs[1:]:
        if ax.get_legend():
            ax.get_legend().remove()
    axs[0].legend(fontsize=MIN_PT, frameon=False, loc="upper left", handlelength=1.2)
    for ax in axs[2:]:
        ax.set_ylabel("coherence")
    lo = min(ax.get_ylim()[0] for ax in axs[:2]); hi = max(ax.get_ylim()[1] for ax in axs[:2])
    for ax in axs[:2]:
        ax.set_ylim(lo, hi)
    hi = max(ax.get_ylim()[1] for ax in axs[2:])
    for ax in axs[2:]:
        ax.set_ylim(0, hi)
    axs[0].set_title("Example mouse:\ncross-correlation", loc="left")
    axs[1].set_title("Mean ± SEM over mice:\ncross-correlation", loc="left")
    axs[2].set_title("Example mouse:\ncoherence", loc="left")
    axs[3].set_title("Mean ± SEM over mice:\ncoherence (dashed: null)", loc="left")
    b[0].set_title("Zero-lag r, whole session", loc="left", pad=14)
    b[1].set_title("Coherence above shift null, by band", loc="left", pad=14)
    b[2].set_title("Zero-lag r, outside lick bouts", loc="left", pad=14)
    b[1].get_legend().remove()
    b[1].set_xticks(b[1].get_xticks(), [x.get_text().replace(" Hz", "") + " Hz" for x in b[1].get_xticklabels()],
                    rotation=35, ha="right")
    for ax in (b[0], b[2]):
        ax.set_ylabel("r (mean per mouse)")
        ax.set_xticks(ax.get_xticks(), [x.get_text() for x in ax.get_xticklabels()], rotation=35, ha="right")
    b[0].set_ylim(b[2].get_ylim()[0], max(b[0].get_ylim()[1], b[2].get_ylim()[1]))
    b[2].set_ylim(b[0].get_ylim())
    finish(fig, (11, 6.2))
    return fig, ("new layout (examples, averages, summary) for DA–NE, DA–ME, NE–ME only; lick-rate pairs and the "
                 "inside-bout column dropped; drawn with signal_relations.plot_xcorr / plot_coherence / "
                 "plot_coherence_bands / plot_r0 on the stored tables; example = mouse 800886 (its sessions' mean); "
                 "+ lag = first named signal of the pair id later (NE for DA–NE and NE–ME, DA for DA–ME)")


def s14():
    fig = em.plot_example(T("encoding_model"))
    ax = fig.axes
    ax[0].set_title("")
    relabel(fig, GLOBAL + [
        (r"^ME \(SD above session floor\)$", "ME (SD above\nsession floor)"),
        (r"^NE \(z\)$", "NE (z)"),
        (r"^fit: events \+ licks \+ ME$", "model fit: task events + licks + movement"),
        (r"^signal$", "NE, recorded"),
        (r"^ME part$", "movement part"),
        (r"^fitted part \(z\)$", "model fit, by part (z)"),
        (r"time \(s\); blue lines go cue, orange outcome, green ticks licks",
         "time (s) · blue lines: go cue · orange lines: outcome · green ticks: licks"),
    ])
    ax[1].set_ylabel("NE (z)")
    legend_size(fig)
    finish(fig)
    return fig, "session/channel ID title removed; legend and axis labels in words; text >= 10 pt"


VAR_TICKS = [(r"^(task events|licks|ME) added last$", r"\1, unique"), (r"^ME alone$", "movement alone"),
             (r"^ME, unique$", "movement, unique"), (r"^all three$", "all three together")]


def s15():
    fig = em.plot_variance(T("encoding_model"))
    relabel(fig, GLOBAL + VAR_TICKS + [(r"^R² \(cross-validated\)$", "variance explained\n(cross-validated R²)")])
    for a in fig.axes:
        labs = [t.get_text() for t in a.get_xticklabels()]
        for pat, rep in VAR_TICKS:
            labs = [re.sub(pat, rep, x) for x in labs]
        a.set_xticks(a.get_xticks(), labs, rotation=35, ha="right")
    finish(fig, (9.2, 4.0))
    return fig, ("'added last' -> 'unique' (variance only that group explains); 'ME' -> 'movement'; y label in words; "
                 "region codes out of titles; slightly taller for the labels")


COV_TICKS = [(r"^total$", "total"), (r"^E first$", "task events"), (r"^M first$", "movement"),
             (r"^L after E$", "+ licks"), (r"^M after E\+L$", "+ movement"), (r"^L after M$", "+ licks"),
             (r"^E after L\+M$", "+ task events"), (r"^all three$", "all three"), (r"^residual$", "not explained")]


def s16():
    fig = em.plot_covariance(T("encoding_model"))
    relabel(fig, GLOBAL + [
        (r"^task first \(E -> L -> M\), (\d+) mice$", r"task events entered first, then licks, then movement (\1 mice)"),
        (r"^movement first \(M -> L -> E\), (\d+) mice$", r"movement entered first, then licks, then task events (\1 mice)"),
        (r"^DA–NE covariance \(z²\)$", "DA–NE covariance (z²)"),
    ])
    for a in fig.axes:
        labs = [t.get_text() for t in a.get_xticklabels()]
        for pat, rep in COV_TICKS:
            labs = [re.sub(pat, rep, x) for x in labs]
        a.set_xticks(a.get_xticks(), labs, rotation=35, ha="right")
        a.set_title(a.get_title(), fontsize=MIN_PT, wrap=True)
    finish(fig, (9.6, 4.0))
    return fig, ("E / L / M -> task events / licks / movement; entry order written out in the titles; "
                 "'residual' -> 'not explained'; slightly taller for the labels")


FITSET = {"default\n3.0 / 0.5 s": "3.0 s / 0.5 s", "gap\n4.5 / 0.5 s": "4.5 s / 0.5 s",
          "default,\n35 % chunks": "3.0 s / 0.5 s,\n35 % of the time", "clean\n6.4 / 1.4 s": "6.4 s / 1.4 s"}


def s17():
    fig = em.plot_kernel_fit_sets(T("encoding_model"))
    drop_suptitle(fig)
    ax = fig.axes
    keep = [ax[1], ax[4]]
    keep_axes(fig, keep)
    relabel(fig, GLOBAL + [
        (r"^observed − predicted \(z\)$", "recorded minus movement-model\nprediction (z)"),
        (r"^task period$", "task period (go cue to 3 s after outcome)"),
        (r"^outcome period$", "outcome period (0–2 s after outcome)"),
    ])
    for a in keep:
        labs = [FITSET.get(t.get_text(), t.get_text()) for t in a.get_xticklabels()]
        a.set_xticks(a.get_xticks(), labs)
    keep[1].set_xlabel("time used to fit the movement model:\nfrom ... after the outcome / to ... before the next cue")
    legend_size(fig)
    finish(fig, (5.2, 5.2 / 0.651))
    return fig, ("deck crop (middle column) as its own figure; fit-set names -> the time windows they are; y label "
                 "and legend in words; title removed")


# ---- slide 19: one session, every trial (same code as scratch/dane/deck/deck_figures.py) ---------------------
SES = "818586_2026-01-20"


def _s4_rows():
    keys = pd.read_parquet(os.path.join(SCRATCH, "s4b/trial_traces_keys.parquet"))
    M = np.load(os.path.join(SCRATCH, "s4b/trial_traces.npy"), mmap_mode="r")
    rows = pd.read_parquet(f"{REORG}/precue_state/s5_rows.parquet",
                           columns=["ses_idx", "trial", "signal", "region", "pre", "post", "change", "tail_cue",
                                    "pre_tc", "post_tc", "RPE_earned", "rewarded", "go_cue", "outcome",
                                    "s_lastR", "kept", "responded"])
    return keys, M, rows[rows.ses_idx == SES]


def s19():
    keys, M, ses_rows = _s4_rows()
    lags = np.round(np.arange(-2, 4.0001, 0.05), 2)
    sig = {"DA": "latNAcc(L)-DA", "NE": "PL(L)-LCAxonCa"}
    col = {"DA": DA, "NE": NE}
    fig, axes = plt.subplots(2, 3, figsize=(15, 8.2), gridspec_kw={"width_ratios": [1, 1, 1.15]})
    for i, s in enumerate(["DA", "NE"]):
        k = keys[(keys.ses_idx == SES) & (keys.signal == sig[s])].reset_index()
        tab = k.merge(ses_rows[ses_rows.signal == sig[s]], on=["ses_idx", "trial", "signal"])
        tr = np.asarray(M[tab["index"].to_numpy()])
        for j, (rew, lab) in enumerate([(True, "rewarded"), (False, "unrewarded")]):
            sel = (tab.rewarded == rew).to_numpy()
            order = np.argsort(tab.RPE_earned.to_numpy()[sel])
            ax = axes[i, j]
            im = ax.imshow(tr[sel][order], aspect="auto", cmap="RdBu_r", vmin=-3, vmax=3,
                           extent=[lags[0], lags[-1], sel.sum(), 0], interpolation="nearest")
            ax.axvline(0, color="k", lw=0.8)
            ax.axvspan(0, 2, ymin=0.985, ymax=1.0, color="k")
            ax.set_title(f"{s}, {lab} trials ({sel.sum()})", color=col[s], loc="left")
            ax.set_ylabel("trials, sorted by RPE (low → high)")
            if i == 1:
                ax.set_xlabel("time from outcome (s)")
            plt.colorbar(im, ax=ax, fraction=0.04, pad=0.02, label=f"{s} (z)")
        ax = axes[i, 2]
        post = tr[:, (lags >= 0) & (lags < 2)].mean(1)
        for rew, c, lab in [(True, REW, "rewarded"), (False, UNR, "unrewarded")]:
            sel = (tab.rewarded == rew).to_numpy()
            x, y = tab.RPE_earned.to_numpy()[sel], post[sel]
            ax.scatter(x, y, s=9, color=c, alpha=0.6, lw=0)
            b = np.polyfit(x, y, 1)
            xx = np.array([x.min(), x.max()])
            ax.plot(xx, np.polyval(b, xx), color=c, lw=2.2, label=f"{lab}: slope {b[0]:+.2f}")
        if i == 1:
            ax.set_xlabel("RPE (from the behavioral model)")
        ax.set_title("slope: z per unit RPE", loc="left", fontsize=11)
        ax.set_ylabel(f"{s}, mean 0–2 s after outcome (z)")
        ax.legend(frameon=False, fontsize=11, loc="upper left")
    fig.suptitle("One session: every trial, aligned to the outcome; black bar = the 0–2 s window", x=0.01, ha="left")
    finish(fig)
    return fig, ("session ID out of the title; colour bars named; 'RPE (model)' in words; house colours "
                 "(rewarded #B87F00, unrewarded #7A7A7A)")


def s20():
    fig = oc.plot_raw(T("outcome_coding"))
    drop_suptitle(fig)
    relabel(fig, GLOBAL + [
        (r"^NE\n\(z; ME: SD above session floor\)$", "NE (z)"),
        (r"^DA\n\(z; ME: SD above session floor\)$", "DA (z)"),
        (r"^ME\n\(z; ME: SD above session floor\)$", "ME (SD above\nsession floor)"),
        (r"RPE tercile within outcome", "RPE third, within outcome"),
        (r"^pre-cue level \(−1–0 s from cue\)$", "pre-cue level (−1 to 0 s)"),
        (r"\((\d+) mice\)", r"(\1 mice)"),
    ])
    recolor(fig, {**C_REW, "#777777": UNR, "dimgray": UNR, "#696969": UNR, "#666666": UNR})
    legend_size(fig)
    finish(fig, (8.1, 6.6))
    return fig, "title (section number) removed; y labels per signal with their own units; 'tercile' -> 'third'; house colours"


METHODS = {
    "covariates: none": "no movement control",
    "covariates: ME post + pre": "regress out movement before and after",
    "covariates: ME post + pre + licks": "regress out movement and licks",
    "kernel: ITI, ME + licks (default)": "subtract a movement model fitted in the ITI",
    "kernel: lick-free ITI, ME only (bound)": "same, fitted only on lick-free time, movement only",
    "kernel: non-outcome samples, ME + licks (bound)": "same, fitted on all time outside outcomes",
    "matching: unmatched slope": "all trials (before matching)",
    "matching: matched slope": "trials matched for movement",
}


def s21():
    fig = oc.PLOTS["fig4_methods"][1](T("outcome_coding"))
    drop_suptitle(fig)
    relabel(fig, GLOBAL + [(re.escape(k), v) for k, v in METHODS.items()] + [
        (r"^(NE|DA): rpe_rew, post$", r"\1, rewarded: post-outcome level"),
        (r"^(NE|DA): rpe_unrew, post$", r"\1, unrewarded: post-outcome level"),
        (r"^(NE|DA): rpe_rew, change$", r"\1, rewarded: change (post − pre)"),
        (r"^(NE|DA): rpe_unrew, change$", r"\1, unrewarded: change (post − pre)"),
    ])
    ax = [a for a in fig.axes if a.get_title()]
    for a in ax[0::4]:
        a.set_ylabel("RPE slope\n(z per unit RPE)")
    for a in ax:
        a.set_title(a.get_title(), fontsize=MIN_PT)
        for t in a.texts:  # "**\n9/9" -> "9/9 **", turned upright so eight bars' labels fit side by side
            parts = t.get_text().split("\n")
            t.set_text(" ".join(reversed([x for x in parts if x])))
            t.set_rotation(90); t.set_fontsize(MIN_PT)
        lo, hi = a.get_ylim()
        a.set_ylim(lo - (0.45 * (hi - lo) if lo < 0 else 0), hi + (0.45 * (hi - lo) if hi > 0 else 0))
    for lg in fig.legends:
        for t in lg.get_texts():
            t.set_fontsize(MIN_PT)
        lg.set_bbox_to_anchor((0.5, 0.0), transform=fig.transFigure)
        lg._loc = 8  # lower center
    finish(fig, (12, 7.4))
    fig.tight_layout(rect=(0, 0.13, 1, 1))
    return fig, ("title (section number, 'nuisance trial_frac') removed; panel titles and legend in words "
                 "(covariates / kernel / matching -> what each control does); y label added; bar labels "
                 "('mice positive / mice', stars) on one line, turned upright, 10 pt; legend below the panels")


def s22():
    fig = oc.PLOTS["fig5c_timecourse_rt03"][1](T("outcome_coding"))
    ax = fig.axes
    keep = [ax[0], ax[1], ax[4], ax[5]]
    keep_axes(fig, keep)
    set_suptitle(fig, "RPE slope at each time point · trials with RT > 0.3 s · controlled for position in session\n"
                      "mean ± SEM over mice · ticks at the top: p < .05 at that time (uncorrected)", size=10)
    relabel(fig, GLOBAL + [
        (r"^(rewarded|unrewarded): cue-aligned, nuisance trial_frac$", r"\1, aligned to the go cue"),
        (r"^(rewarded|unrewarded): choice-aligned, nuisance trial_frac$", r"\1, aligned to the outcome"),
        (r"RPE slope at each lag\n\(raw level, not baselined;\nz or ME: SD above session floor per unit RPE\)",
         "RPE slope (per unit RPE;\nDA, NE: z · ME: SD above session floor)"),
        (r"^s from go cue$", "time from go cue (s)"), (r"^s from outcome \(first lick\)$", "time from outcome (s)"),
        (r"^(NE|DA|ME), (\d+) mice$", r"\1, \2 mice"),
    ])
    h, l = keep[0].get_legend_handles_labels()
    for a in keep:
        if a.get_legend() is not None:
            a.get_legend().remove()
    finish(fig, (8.0, 8.0 / 1.25))
    for pat, rep in GLOBAL:
        l = [re.sub(pat, rep, x) for x in l]
    fig.legend(h, l, fontsize=MIN_PT, frameon=False, loc="lower center", ncol=3)
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    return fig, ("deck crop (left two columns) as its own figure; 'nuisance trial_frac' -> 'controlled for position "
                 "in session'; y label in words; title rewritten in plain words")


def _raw():
    fig = tc.plot_raw(T("trial_coupling"))
    drop_suptitle(fig)
    return fig


def s24a():
    fig = _raw()
    ax = [a for a in fig.axes if a.get_title().startswith("mouse 818586")][0]
    keep_axes(fig, [ax])
    ax.set_title("one mouse, one session")
    relabel(fig, GLOBAL + [
        (r"^rewar\. r=([−\-\d.]+) \(n=(\d+)\)\nunrew\. r=([−\-\d.]+) \(n=(\d+)\)$",
         r"rewarded: r = \1 (\2 trials)\nunrewarded: r = \3 (\4 trials)"),
        (r"^DA, 0–2 s change \(post − pre\) \(z\)$", "DA change, 0–2 s after outcome\nminus pre-cue (z)"),
        (r"^NE \(z\)$", "NE change, same window (z)"),
    ])
    recolor(fig, {**C_REW, **C_UNR})
    finish(fig, (5.0, 4.0))
    return fig, "deck crop (one mouse) as its own figure; mouse/session IDs out; legend text and axis labels in words; house colours"


def s24b():
    fig = _raw()
    ax = [a for a in fig.axes if "every session" in a.get_title()][0]
    keep_axes(fig, [ax])
    relabel(fig, GLOBAL + [
        (r"^every session, change \(post − pre\)\n\(n = sessions per mouse\)$",
         "every session (n = sessions per mouse)"),
        (r"^per-session r \(within outcome\)$", "DA–NE r per session\n(within outcome)"),
    ])
    ax.set_xticks(ax.get_xticks(), [t.get_text() for t in ax.get_xticklabels()], rotation=90)
    ax.set_xlabel("mouse (sessions)")
    recolor(fig, {**C_REW, **C_UNR})
    legend_size(fig)
    finish(fig, (5.0, 4.6))
    return fig, "deck crop (per-session r) as its own figure; title and y label in words; mouse ticks 10 pt; house colours"


def s25():
    fig = tc.plot_triple(T("trial_coupling"))
    ax = fig.axes
    keep_axes(fig, [ax[0]])
    ax[0].set_title("DA–NE correlation within outcome, 0–2 s\ndots: mice · black: mean ± SEM (10 mice)")
    relabel(fig, GLOBAL + [
        (r"^post\nlevels$", "post-outcome\nlevels"),
        (r"^post, own\npre partialled$", "post-outcome,\neach adjusted\nfor its pre-cue"),
        (r"^DA–NE r within outcome \(mouse mean\)$", "DA–NE r within outcome\n(mean per mouse)"),
    ])
    for t in ax[0].get_xticklabels():
        t.set_text(re.sub(r"^post\nlevels$", "post-outcome\nlevels", t.get_text()))
    ax[0].set_xticks(ax[0].get_xticks(), [{"post\nlevels": "post-outcome\nlevels",
                                           "post, own\npre partialled": "post-outcome,\nadjusted for\nown pre-cue"}
                                          .get(t.get_text(), t.get_text()) for t in ax[0].get_xticklabels()])
    recolor(fig, {**C_REW, **C_UNR})
    legend_size(fig)
    finish(fig, (6.0, 4.5))
    return fig, "deck crop (left panel) as its own figure; 'the triple' and 'partialled' in words; house colours"


def s26():
    fig = tc.plot_removal(T("trial_coupling"))
    ax = fig.axes
    keep_axes(fig, [ax[0]])
    ax[0].set_title("change (post − pre-cue), 0–2 s\nopen: no control · filled: with the control, same trials")
    ax[0].set_xticks(ax[0].get_xticks(), [{"ME (post + pre-cue)": "movement, before\nand after",
                                           "ME + licks": "movement + licks", "position in session": "position in\nsession",
                                           "all, no RT": "all except RT", "all + RT": "all + RT"}
                                          .get(t.get_text(), t.get_text()) for t in ax[0].get_xticklabels()],
                     rotation=40, ha="right")
    relabel(fig, GLOBAL + [(r"^DA–NE r \(mean of mice\)$", "DA–NE r (mean over mice)")])
    recolor(fig, {**C_REW, **C_UNR})
    legend_size(fig)
    finish(fig, (6.4, 4.6))
    return fig, "deck crop (top-left panel) as its own figure; title and control names in words; house colours"


def s28():
    _, _, ses_rows = _s4_rows()
    x = ses_rows[(ses_rows.signal == "latNAcc(L)-DA")].sort_values("trial")
    fig, axes = plt.subplots(2, 1, figsize=(15, 7.6), gridspec_kw={"height_ratios": [1.5, 1]})
    ax = axes[0]
    seg = x[(x.go_cue >= 600) & (x.go_cue <= 1200)]
    t = seg.go_cue / 60
    ax.plot(t, seg.pre, "o", color=DA, ms=5, label="pre-cue DA (−1 to 0 s before the go cue), one dot per trial")
    ax.plot(t, seg.tail_cue + seg.pre.mean() - seg.tail_cue.mean(), "-", color="k", lw=1.6,
            label="reward tail predicted from other sessions (shifted to the mean)")
    rw = seg[seg.rewarded]
    ax.plot(rw.outcome / 60, np.full(len(rw), seg.pre.max() + 0.25), "v", color=REW, ms=7, label="reward")
    ax.set_ylabel("DA (z)")
    ax.set_xlabel("time in session (min)")
    ax.legend(frameon=False, ncol=2, fontsize=11, loc="lower left", bbox_to_anchor=(0, 1.0))
    ax = axes[1]
    prev_rew = x.rewarded.shift(1).astype("boolean").fillna(False).astype(bool)
    for m, c, lab in [(prev_rew, REW, "previous trial rewarded"), (~prev_rew, UNR, "previous trial not rewarded")]:
        ax.scatter(x.s_lastR[m], x.pre[m], s=10, color=c, alpha=0.7, lw=0, label=lab)
    ax.set_xscale("log")
    ax.set_xlim(4, 200)
    ax.set_xticks([5, 10, 20, 50, 100, 200]); ax.set_xticklabels(["5", "10", "20", "50", "100", "200"])
    ax.set_ylim(-1.2, 2)
    ax.set_xlabel("time since the last reward (s, log scale)")
    ax.set_ylabel("pre-cue DA (z)")
    ax.legend(frameon=False, fontsize=11)
    fig.suptitle("One session, DA: the pre-cue level after rewards", x=0.01, ha="left")
    finish(fig)
    return fig, ("session ID and region code out of the title; 'held-out' explained in the legend; house colours")


def _stage6(name):
    fig = ps.PLOTS[name][1](T("precue_state"))
    drop_suptitle(fig)
    return fig


def s29():
    fig = _stage6("fig1_raw")
    relabel(fig, GLOBAL + [(r"^ME\n", "ME\n")])
    ax = fig.axes
    ax[0].set_ylabel("pre-cue level, −1 to 0 s\n(DA, NE: z)")
    ax[2].set_ylabel("ME (SD above session floor)")
    recolor(fig, {**C_REW, **C_UNR})
    legend_size(fig)
    finish(fig)
    return fig, "title removed; region codes out of panel titles; ME panel gets its own unit; house colours"


def s30():
    fig = _stage6("fig2_kernels")
    relabel(fig, GLOBAL + [(r"^contribution to the pre-cue level \(z\)$",
                            "contribution to the\npre-cue level (z; ME: SD\nabove session floor)")])
    recolor(fig, {**C_REW, **C_UNR})
    legend_size(fig)
    finish(fig)
    return fig, "title removed; region codes out of panel titles; ME unit in the y label; house colours"


S31_TICKS = {"pre\n− tail": "pre-cue − tail", "pre": "pre-cue", "post": "post-outcome",
             "post\n− tail": "post-outcome − tail", "change\n− tails": "change − tails", "change": "change"}


def s31():
    fig = _stage6("fig5b_tail_removed")
    relabel(fig, GLOBAL + [(r"(\d[\d,]*) rows", r"\1 trials")])
    for a in fig.axes:
        a.set_xticks(a.get_xticks(), [S31_TICKS.get(t.get_text(), t.get_text()) for t in a.get_xticklabels()],
                     rotation=40, ha="right", rotation_mode="anchor")
        if a.get_ylabel():
            a.set_ylabel("RPE slope, unrewarded\ntrials (per unit RPE)")
    finish(fig, (11, 4.6))
    return fig, ("title removed; region codes out; 'rows' -> 'trials'; tick labels in words; taller for the "
                 "rotated labels")


def s32():
    fig = _stage6("fig4_rt")
    ax = fig.axes
    keep_axes(fig, [ax[0]])
    ax[0].set_title("DA pre-cue level and the next RT, 15 mice")
    ax[0].set_xticks(ax[0].get_xticks(), [{"pre-cue\nlevel": "pre-cue\nlevel", "minus\ntail": "minus\nreward tail",
                                           "minus tail\n+ resp + 2-back": "minus tail,\nresponse size,\nreward 2 back",
                                           "the tail\nitself": "reward tail\nalone"}.get(t.get_text(), t.get_text())
                                          for t in ax[0].get_xticklabels()])
    relabel(fig, GLOBAL + [(r"^detrended r with log RT \(mouse\)$", "correlation with log RT\n(detrended; mean per mouse)")])
    finish(fig, (6.0, 6.0 / 1.45))
    return fig, "deck crop (left panel) as its own figure; title and tick labels in words ('resp', '2-back')"


SLIDES = {
    6: ("example_session", s06), 7: ("task_traces_by_outcome", s07), 8: ("task_vs_between_trial_traces", s08),
    9: ("task_vs_between_trial_responses", s09), 11: ("correlation_example_session", s11),
    12: ("correlation_coherence", s12), 14: ("encoding_model_example", s14), 15: ("variance_explained", s15),
    16: ("covariance_by_entry_order", s16), 17: ("between_trial_model_offset", s17),
    19: ("example_session_trials_by_rpe", s19), 20: ("rpe_by_third", s20), 21: ("rpe_slope_movement_controls", s21),
    22: ("rpe_slope_timecourse_rt03", s22), "24a": ("da_ne_one_mouse", s24a), "24b": ("da_ne_r_per_session", s24b),
    25: ("da_ne_r_three_measures", s25), 26: ("da_ne_r_with_controls", s26),
    28: ("example_session_precue_tail", s28), 29: ("precue_by_previous_outcome", s29),
    30: ("reward_tail_kernels", s30), 31: ("tail_removed_rpe_slopes", s31), 32: ("precue_da_and_rt", s32),
}


def _orig(key):
    """The figure as the module draws it, for the numbers check (before relabelling)."""
    fn = SLIDES[key][1]
    src = {s06: lambda: so.plot_example(T("signals_overview")),
           s07: lambda: so.plot_task_traces(T("signals_overview")),
           s08: lambda: so.plot_movement_contexts(T("signals_overview")),
           s09: lambda: so.plot_movement_contexts(T("signals_overview")),
           s11: lambda: sr.fig_correlation(T("signal_relations")), s12: lambda: sr.fig_correlation(T("signal_relations")),
           s14: lambda: em.plot_example(T("encoding_model")), s15: lambda: em.plot_variance(T("encoding_model")),
           s16: lambda: em.plot_covariance(T("encoding_model")),
           s17: lambda: em.plot_kernel_fit_sets(T("encoding_model")), s20: lambda: oc.plot_raw(T("outcome_coding")),
           s21: lambda: oc.PLOTS["fig4_methods"][1](T("outcome_coding")),
           s22: lambda: oc.PLOTS["fig5c_timecourse_rt03"][1](T("outcome_coding")),
           s24a: _raw, s24b: _raw, s25: lambda: tc.plot_triple(T("trial_coupling")),
           s26: lambda: tc.plot_removal(T("trial_coupling")), s29: lambda: _stage6("fig1_raw"),
           s30: lambda: _stage6("fig2_kernels"), s31: lambda: _stage6("fig5b_tail_removed"),
           s32: lambda: _stage6("fig4_rt")}.get(fn)
    return src() if src else None


def main(keys=None):
    os.makedirs(OUT, exist_ok=True)
    keys = keys or list(SLIDES)
    rows, checks = [], []
    for key in keys:
        name, fn = SLIDES[key]
        tag = f"slide{int(str(key)[:2]):02d}{str(key)[2:]}" if isinstance(key, str) else f"slide{key:02d}"
        orig = _orig(key)
        before = numbers(orig) if orig is not None else Counter()
        if orig is not None:
            plt.close(orig)
        fig, note = fn()
        after = numbers(fig)
        # numbers on the kept panels must be a subset of those the module drew (a crop drops some)
        added = after - before
        checks.append(dict(slide=key, file=f"{tag}_{name}", numbers_after=sum(after.values()),
                           numbers_not_in_module_figure=", ".join(f"{k}×{v}" for k, v in added.items())))
        for ext, kw in (("png", dict(dpi=300)), ("svg", {})):
            fig.savefig(os.path.join(OUT, f"{tag}_{name}.{ext}"), **kw)
        plt.close(fig)
        rows.append(dict(slide=key, file=f"{tag}_{name}", note=note))
        print(key, "written", f"{tag}_{name}", flush=True)
    pd.DataFrame(checks).to_csv(os.path.join(OUT, "numbers_check.csv"), index=False)


if __name__ == "__main__":
    args = [a if not a.isdigit() else int(a) for a in sys.argv[1:]]
    main(args or None)
