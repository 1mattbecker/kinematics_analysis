"""Fig 4. DA before the go cue carries the summed, decaying traces of recent rewards.

a  Go-cue-aligned DA and NE, trials split in three by expected reward within the session. Not a stored table:
   ``fig.wip_2026_12_14.fig_tail_deck.psth_by_q`` computes the session traces from ``precue_state/s5_rows`` and the
   session records (``m9/cache/records.pkl``); it is imported and called here, and its site -> mouse averaging
   (``fig_psth_by_q``) repeated.
b  Outcome-aligned DA, NE, lick rate (per 50 ms bin, not smoothed) and motion energy to 12 s. New panel: ``paper_panels/fig4b/traces.parquet``
   (written by ``panel_4b.py``). Drawn as an empty axes while that table is not downloaded.
c  Level before the go cue against time since the previous outcome: ``precue_state/tail_raw_bins`` (stored mean
   and SEM over mice per bin), each bin drawn at the median time of its trials (``bin_medians``; the last bin,
   20 to 60 s, at 24 s).
d  One session: ``fig_tail_deck.t4``'s computation repeated (that function only plots): the session chosen by
   ``fig_tail_deck.example_session``, the mouse's fitted traces from ``precue_state/impulse_kernels`` summed over
   the session's outcomes, the levels before each go cue from ``s5_rows``.
e  The fitted traces: ``precue_state/impulse_kernels`` (``model == "fir"``), one row per mouse, type and lag.
f  Runs of the same outcome: ``precue_state/streak_obs_vs_pred_per_mouse`` (``obs`` and ``pred_fir``).

For the slides only (not in the assembled figure): ``fig4_trials_seconds``, DA before the go cue by the seconds
and by the trials since the last reward (``precue_state/svt_raw_cells_per_mouse``), and ``fig4_exponential``, the
reward trace of panel e with each mouse's one- and two-exponential fit (``precue_state/impulse_taus``).

DA is lateral NAc. No model is fitted here.

Helpers that ``paper_style`` lacks, also used by ``fig5.py``: :func:`shades`, :func:`band`, :func:`binned`,
:func:`log_time`, :func:`compose_rows`, :func:`records`, :func:`rows`.

Run from ``code/dane``:  python -m fig.paper_2026_12.fig4
"""
from __future__ import annotations

import functools
import os
import pickle
import types

import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

from fig.paper_2026_12 import paper_style as ps
from fig.wip_2026_12_14 import fig_tail_deck as td
from shared import behavior as bh

STAGE = "precue_state"
REGIONS = (("latNAcc", "DA"), ("PL", "NE"), ("ME", "ME"))
TITLE = {"DA": "DA", "NE": "NE", "ME": "motion energy"}
UNIT = {"DA": "z", "NE": "z", "ME": "SD"}
THIRDS = ("low", "middle", "high")                       # expected reward, thirds within the session
OUTCOME_TYPES = (("R", "reward", ps.REW), ("U", "no reward", ps.UNR), ("N", "no response", ps.NORESP))
WINDOW_SHADE = "0.92"                                    # the 1 s before the go cue
PANEL_4B = os.path.join(ps.SCRATCH, "paper_panels", "fig4b", "traces.parquet")


# ---- helpers shared with fig5 -----------------------------------------------------------------------------
def shades(color, n=3, lightest=0.7):
    """``n`` shades of one colour from light to ``color`` itself (mixed with white)."""
    rgb = np.asarray(mcolors.to_rgb(color))
    return [mcolors.to_hex(rgb + (1 - rgb) * f) for f in np.linspace(lightest, 0, n)]


THIRD_COLORS = {"DA": shades(ps.DA), "NE": shades(ps.NE), "ME": shades(ps.ME)}


def band(ax, x, mean, sem, color, label=None, ls="-", marker="o", alpha=0.2):
    """A mean line with a SEM band at binned x values."""
    x, mean, sem = (np.asarray(v, float) for v in (x, mean, sem))
    ax.fill_between(x, mean - sem, mean + sem, color=color, alpha=alpha, lw=0)
    ax.plot(x, mean, color=color, ls=ls, marker=marker, ms=2.5, label=label)


def binned(ax, wide, color, x=None, **kw):
    """Mean and SEM over the mice (rows) of ``wide``, one point per column."""
    m, se = ps.mean_sem(wide)
    band(ax, wide.columns if x is None else x, m, se, color, **kw)


def recorded_predicted_legend(sf, loc="outside upper center"):
    """One legend above the panel: recorded (solid, drawn in each signal's colour) and predicted (dashed)."""
    h = [plt.Line2D([], [], color="0.45", marker="o", ms=2.5, label="recorded"),
         plt.Line2D([], [], color="k", ls="--", marker="o", ms=2.5, label="predicted from past rewards, left-out sessions")]
    sf.legend(handles=h, loc=loc, ncol=2, handlelength=2.6)


def log_time(ax, ticks=(5, 10, 20, 50, 100, 300)):
    ax.set_xscale("log")
    ax.set_xticks(list(ticks), [f"{t:g}" for t in ticks])
    ax.minorticks_off()


def compose_rows(rows_, name, letters="abcdefgh"):
    """Like ``paper_style.compose`` with several panels in a row: ``rows_`` is a list of
    ``(height in inches, [(panel function, width share), ...])``; letters run left to right, top to bottom."""
    ps.setup()
    fig = plt.figure(figsize=(ps.WIDTH, sum(r[0] for r in rows_)), layout="constrained")
    it = iter(letters)
    for row, (_, panels) in zip(np.atleast_1d(fig.subfigures(len(rows_), 1, height_ratios=[r[0] for r in rows_])), rows_):
        for sf, (panel, _) in zip(np.atleast_1d(row.subfigures(1, len(panels), width_ratios=[p[1] for p in panels])), panels):
            panel(sf)
            ps.letter(sf, next(it))
    return ps.save(fig, name)


@functools.lru_cache(maxsize=1)
def records():
    """The per-session records (``m9/cache/records.pkl``, about 600 MB), read once, after the cache key check
    (``stage4_trials.read_m9_records``, review F-3)."""
    from shared.stage4_trials import read_m9_records
    return read_m9_records(td.RECS)


def _with_records(fn, *args, **kwargs):
    """Call a ``fig_tail_deck`` function that unpickles the records itself, handing it the copy read by
    :func:`records` so that the file is read once."""
    real = td.pickle
    td.pickle = types.SimpleNamespace(load=lambda fh: (fh.close(), records())[1])
    try:
        return fn(*args, **kwargs)
    finally:
        td.pickle = real


@functools.lru_cache(maxsize=1)
def rows():
    """``fig_tail_deck.rows``: the comparison trials of ``s5_rows`` with the session mean removed and the bins."""
    return td.rows()


def _missing(sf):
    ax = sf.subplots()
    ax.text(0.5, 0.5, "table not downloaded", transform=ax.transAxes, ha="center", va="center", color="0.4")
    ax.set_xticks([])
    ax.set_yticks([])


def _title(ax, signal, n):
    ax.set_title(f"{TITLE[signal]}, {n} mice", color=ps.SIGNAL_COLOR[signal])


# ---- a ----------------------------------------------------------------------------------------------------
@functools.lru_cache(maxsize=1)
def cue_traces():
    """``{(region, third): mice x time}`` from ``fig_tail_deck.psth_by_q`` (session traces as recorded, samples
    within 3 s of the previous outcome dropped), averaged session -> site -> mouse as in ``fig_psth_by_q``."""
    r, lags = _with_records(td.psth_by_q)
    out = {}
    for (reg, q), g in r.groupby(["region", "q3"]):
        site = g.groupby(["subject", "site"])["trace"].apply(lambda s: np.nanmean(np.vstack(s), 0))
        mouse = site.groupby("subject").apply(lambda s: np.nanmean(np.vstack(s), 0))
        out[(reg, int(q))] = pd.DataFrame(np.vstack(mouse.to_numpy()), index=mouse.index, columns=lags)
    return out


def panel_a(sf):
    """Go-cue-aligned DA and NE by expected reward (thirds within the session), as recorded."""
    tr = cue_traces()
    axes = sf.subplots(1, 2)
    for ax, (reg, sig) in zip(axes, REGIONS[:2]):
        ax.axvspan(-1, 0, color=WINDOW_SHADE, lw=0, zorder=0)
        for q, lab in enumerate(THIRDS):
            ps.trace(ax, tr[(reg, q)], THIRD_COLORS[sig][q], lab)
        ps.event_line(ax)
        _title(ax, sig, tr[(reg, 0)].shape[0])
        ax.set_xlabel("time from go cue (s)")
        ax.set_ylabel("z")
        ax.set_xlim(-3, 2)
        ax.set_xticks([-3, -2, -1, 0, 1, 2])
        ax.legend(loc="upper left", title="expected\nreward", title_fontsize=ps.PT - 1, alignment="left")


# ---- b (new panel) ----------------------------------------------------------------------------------------
B_SIGNALS = (("DA", "DA", "z", ps.DA), ("NE", "NE", "z", ps.NE),
             ("lick rate", "lick rate", "licks per s", "k"), ("ME", "motion energy", "SD above\nsession floor", ps.ME))


#: y range of the DA, NE and lick axes of panel b; the peak after the outcome (shown in Fig 1) is cut off. The lick
#: rate is counted per 50 ms bin without smoothing, so the choice lick alone makes 20 licks/s in the bin at 0.
#: drawn to 12 s (Matt, 2026-12-17): NE and motion energy have converged by then, DA has not; 60 % of rewarded
#: trials have had their next go cue by 12 s, and the stored traces still run to 20 s (stage 6 T5)
B_XMAX = 12
B_YLIM = {"DA": (-0.7, 1.0), "NE": (-0.5, 0.6), "lick rate": (0, 12)}


def panel_b(sf, path=None):
    """Outcome-aligned DA, NE, lick rate and motion energy to 12 s (``B_XMAX``), rewarded against unrewarded; each trial ends
    at its next go cue. Columns of ``traces.parquet``: time_s, signal, outcome, mouse, value."""
    path = path or PANEL_4B
    if not os.path.exists(path):
        return _missing(sf)
    t = pd.read_parquet(path)
    axes = sf.subplots(2, 2, sharex=True)
    for ax, (sig, title, ylab, col) in zip(axes.flat, B_SIGNALS):
        d = t[t.signal == sig]
        for oc, c in (("rewarded", ps.REW), ("unrewarded", ps.UNR)):
            ps.trace(ax, d[d.outcome == oc].pivot(index="mouse", columns="time_s", values="value"), c, oc)
        ps.event_line(ax)
        ax.set_title(f"{title}, {d.mouse.nunique()} mice", color=col)
        ax.set_ylabel(ylab)
        ax.set_xlim(-2, B_XMAX)
        ax.set_xticks([0, 4, 8, 12])
        if sig in B_YLIM:                                    # the first peak is cut off to show the slow part
            ax.set_ylim(*B_YLIM[sig])
    for ax in axes[1]:
        ax.set_xlabel("time from outcome (s)")
    axes[0, 1].legend(loc="upper right")


# ---- c ----------------------------------------------------------------------------------------------------
def _bin_mid(tbin):
    lo, hi = (float(v) for v in tbin.strip("(]").split(","))
    return np.sqrt(lo * hi)


@functools.lru_cache(maxsize=1)
def bin_medians():
    """Where to draw each bin of ``tail_raw_bins``: the median time since the previous outcome of the trials in
    it, by previous outcome (``R`` 1 / 0). ``tail_raw_bins`` stores no position, so the medians are taken from
    ``rows()`` (one row per trial, the DA site-trials; ``dt1`` = go cue minus the previous outcome, finite when
    the previous trial was responded; ``R1`` = previous trial rewarded) with the stage's bin edges. The trial set
    is close to, not the same as, the stage's ``tail_rows``; the medians are only x positions."""
    d = rows()
    d = d[d.region == "latNAcc"].drop_duplicates(["ses_idx", "trial"])
    d = d[np.isfinite(d.dt1)]
    edges = list(STAGE_TAIL_BINS)
    tb = pd.cut(d.dt1, edges).astype(str)
    return d.groupby([(d.R1 > 0).astype(float), tb]).dt1.median().rename_axis(["R", "tbin"])


STAGE_TAIL_BINS = (5, 6, 7, 8, 10, 13, 20, 60)          # precue_state Settings.tail_bins


def panel_c(sf):
    """Level before the go cue by the previous outcome and the time since it; each bin drawn at the median
    time of its trials (:func:`bin_medians`)."""
    raw = ps.table(STAGE, "tail_raw_bins")
    med = bin_medians()
    axes = sf.subplots(1, 3)
    for ax, (reg, sig) in zip(axes, REGIONS):
        d = raw[raw.region == reg]
        for R, col, lab in ((1.0, ps.REW, "after reward"), (0.0, ps.UNR, "after no reward")):
            x = d[d.R == R]
            xpos = [med.get((R, str(b)), _bin_mid(b)) for b in x.tbin]
            band(ax, xpos, x["mean"], x["sem"], col, lab)
        log_time(ax, (5, 7, 10, 15, 20, 30))
        ax.set_xlim(5, 30)
        _title(ax, sig, int(d.mice.max()))
        ax.set_xlabel("time since previous outcome (s)")
        ax.set_ylabel(f"{TITLE[sig]} before\nthe go cue ({UNIT[sig]})")
    axes[0].legend(loc="upper right")


# ---- d ----------------------------------------------------------------------------------------------------
@functools.lru_cache(maxsize=1)
def example(span=240.0):
    """The example session of ``fig_tail_deck.t4``, computed as there: outcomes (reward = earned or extra reward,
    at the outcome time; no reward = responded, unrewarded; no response, at the go cue), the mouse's three fitted
    traces summed over them on the session grid, shifted by the session's mean difference between the level
    before the cue and that sum (display only), and the ``span``-s stretch where the sum at the go cues varies
    most."""
    d = rows()
    ses, sig, r, n = td.example_session(d)
    rec = next(x for x in records() if x["ses_idx"] == ses)
    subj = str(rec["subject"])
    k = ps.table(STAGE, "impulse_kernels")
    k = k[(k.model == "fir") & (k.region == "latNAcc") & (k.subject.astype(str) == subj)]
    h = {t: td._kernel_fn(k[k.type == t].sort_values("lag").h.to_numpy(float)) for t in "RUN"}
    tr = rec["trials"]
    resp = (tr["animal_response"] < 2).to_numpy()
    rew = bh.reward_delivered(tr)                        # the one definition (review H-1, CHK2-9)
    ev_t = np.where(resp, tr["reward_outcome_time_in_session"].to_numpy(float),
                    tr["goCue_start_time_in_session"].to_numpy(float))
    ev_c = np.where(rew, "R", np.where(resp, "U", "N"))
    z = np.asarray(rec["z"][sig], float)
    t = rec["t0"] + np.arange(len(z)) / rec["fs"]
    smooth = pd.Series(z).rolling(int(rec["fs"]), center=True, min_periods=1).mean().to_numpy()
    pred = np.zeros_like(t)
    since = np.full_like(t, np.inf)
    for et, ec in zip(ev_t, ev_c):
        if not np.isfinite(et):
            continue
        m = t > et
        pred[m] += h[ec](t[m] - et)
        since[m] = np.minimum(since[m], t[m] - et)
    g = d[(d.session == ses) & (d.signal == sig)]
    cue, pre = g.go_cue.to_numpy(float), g.pre.to_numpy(float)
    pred_at = np.interp(cue - 0.5, t, pred)
    offset = np.nanmean(pre - pred_at)
    spread = [np.ptp(pred_at[(cue >= c0) & (cue <= c0 + span)]) for c0 in cue]
    c0 = cue[int(np.argmax(spread))]
    return dict(session=ses, signal=sig, subject=subj, r=r, n=n, t=t, z=z, smooth=smooth, pred=pred + offset,
                estimated=since >= td.KNOTS[0], cue=cue, pre=pre, ev_t=ev_t, ev_c=ev_c, window=(c0 - 5.0, c0 + span))


def panel_d(sf):
    """One session: DA, the outcomes, the sum of the traces they leave, and the level before each go cue."""
    e = example()
    ax = sf.subplots()
    lo, hi = e["window"]
    sel = (e["t"] >= lo) & (e["t"] <= hi)
    t = e["t"][sel]
    ax.plot(t, e["smooth"][sel], color=ps.DA, lw=0.7, label="DA (1 s mean)")
    # thick where the traces are estimated (5 s or more after the last outcome), thin before that
    ax.plot(t, e["pred"][sel], color="k", lw=0.6, ls=":")
    ax.plot(t, np.where(e["estimated"], e["pred"], np.nan)[sel], color="k", lw=1.6, label="predicted from past rewards")
    w = (e["cue"] >= lo) & (e["cue"] <= hi)
    ax.scatter(e["cue"][w] - 0.5, e["pre"][w], s=12, facecolor="white", edgecolor=ps.DA, lw=0.9, zorder=5,
               label="level before each go cue")
    ymin = np.nanmin(e["smooth"][sel])
    handles = ax.get_legend_handles_labels()[0]
    for code, lab, col in OUTCOME_TYPES:
        ts = e["ev_t"][(e["ev_c"] == code) & (e["ev_t"] >= lo) & (e["ev_t"] <= hi)]
        if len(ts):
            ax.vlines(ts, ymin - 0.75, ymin - 0.25, color=col, lw=1.4)
            handles.append(plt.Line2D([], [], color=col, lw=1.4, label=lab))
    ax.set_xlim(lo, hi)
    ax.set_ylim(ymin - 0.85, min(np.nanmax(e["smooth"][sel]) * 1.03, 6))
    ax.set_xlabel("time in session (s)")
    ax.set_ylabel("DA (z)")
    ax.legend(handles=handles, loc="lower left", bbox_to_anchor=(0, 1.0), ncol=len(handles), columnspacing=1.4)


# ---- e ----------------------------------------------------------------------------------------------------
def kernels(region, kind):
    """mice x lag for one signal and outcome kind (``R``, ``U``, ``N``)."""
    k = ps.table(STAGE, "impulse_kernels")
    k = k[(k.model == "fir") & (k.region == region) & (k.type == kind)]
    return k.pivot(index="subject", columns="lag", values="h")


def panel_e(sf):
    """The trace each outcome leaves in the level before later go cues (fitted from 5 s on)."""
    axes = sf.subplots(1, 3, sharey=True)
    for ax, (reg, sig) in zip(axes, REGIONS):
        for kind, lab, col in OUTCOME_TYPES:
            w = kernels(reg, kind)
            binned(ax, w, col, label=lab, marker=None)
        ps.zero_line(ax)
        log_time(ax)
        ax.set_xlim(5, 300)
        _title(ax, sig, w.shape[0])
        ax.set_xlabel("time since outcome (s)")
    axes[0].set_ylabel("added to level before\nthe go cue (z or SD)")
    axes[0].legend(loc="upper right")


# ---- f ----------------------------------------------------------------------------------------------------
def panel_f(sf):
    """Level before the go cue after runs of the same outcome, recorded and predicted for left-out sessions."""
    s = ps.table(STAGE, "streak_obs_vs_pred_per_mouse")
    axes = sf.subplots(1, 3)
    for ax, (reg, sig) in zip(axes, REGIONS):
        for series, col, ls in (("obs", ps.SIGNAL_COLOR[sig], "-"), ("pred_fir", "k", "--")):
            w = s[(s.region == reg) & (s.series == series)].pivot(index="subject", columns="streak", values="mean")
            binned(ax, w, col, ls=ls)
        ps.zero_line(ax)
        ax.axvline(0, color="0.8", lw=0.6, zorder=0)
        ax.set_xticks([-6, -4, -2, 2, 4, 6], ["6", "4", "2", "2", "4", "6"])
        _title(ax, sig, w.shape[0])
        ax.set_xlabel("no reward        reward\ntrials in a row before this one")
        ax.set_ylabel(f"level before go cue\nminus session mean ({UNIT[sig]})")
    recorded_predicted_legend(sf)


# ---- slide panels: seconds against trials, and the exponential ---------------------------------------------
ST_MIN_MICE = 12                                          # a point is drawn with this many mice or more
N_LABELS = ["1", "2", "3", "4", "5", "6 or more"]


def trials_seconds():
    """DA before the go cue (session mean removed) per mouse, by the seconds and by the trials since the last
    reward: ``precue_state/svt_raw_cells_per_mouse`` (cells of 10 or more trials per mouse; trials of 6 or more
    are one group). Returns ``(cells, bin labels, bin geometric mids)``."""
    c = ps.table(STAGE, "svt_raw_cells_per_mouse")
    c = c[c.target == "DA"].copy()
    bins = sorted(c.s_bin.unique(), key=lambda b: float(b.strip("[)").split(",")[0]))
    edges = [[float(v) for v in b.strip("[)").split(",")] for b in bins]
    return c, bins, [np.sqrt(lo * hi) for lo, hi in edges], [f"{lo:g}–{hi:g}" for lo, hi in edges]


def panel_trials_seconds(sf):
    """Left: DA before the go cue against the seconds since the last reward, one line per number of trials since
    it. Right: the same cells against the number of trials, one line per time bin."""
    c, bins, mids, labels = trials_seconds()
    left, right = sf.subplots(1, 2, sharey=True)
    for n, col in zip(range(1, 7), shades(ps.DA, 6, 0.75)[::-1]):
        w = c[c.n_bin == n].pivot(index="subject", columns="s_bin", values="obs").reindex(columns=bins)
        keep = (w.notna().sum() >= ST_MIN_MICE).to_numpy()
        binned(left, w.loc[:, keep], col, x=np.asarray(mids)[keep], label=N_LABELS[n - 1])
    log_time(left, (5, 10, 20, 50))
    left.set_xlim(5, 62)
    left.set_xlabel("time since last reward (s)")
    left.set_ylabel("DA before go cue\nminus session mean (z)")
    left.legend(loc="upper right", title="trials since\nlast reward", title_fontsize=ps.PT - 1, alignment="left")
    for b, lab, col in zip(bins, labels, shades("k", len(bins), 0.8)[::-1]):
        w = c[c.s_bin == b].pivot(index="subject", columns="n_bin", values="obs")
        w = w.loc[:, w.notna().sum() >= ST_MIN_MICE]
        binned(right, w, col)
        m = np.nanmean(w.to_numpy(float), 0)
        right.text(w.columns[-1] + 0.15, m[-1], f"{lab} s", color=col, va="center", fontsize=ps.PT - 1)
    right.set_xticks(range(1, 7), ["1", "2", "3", "4", "5", "6+"])
    right.set_xlim(0.7, 7.6)
    right.set_xlabel("trials since last reward")
    right.set_title("time since last reward", loc="right", color="0.4")
    for ax in (left, right):
        ps.zero_line(ax)
    left.set_title(f"DA, {c.subject.nunique()} mice", color=ps.DA)


EXP_T = np.linspace(5, 60, 221)


def exponentials():
    """Per mouse (lateral NAc): the one- and two-exponential curves fitted to its reward trace
    (``precue_state/impulse_taus``: ``kernel_R_exp1_*``, ``kernel_R_exp2_*``) on ``EXP_T``, and the one-exponential
    time constant. Returns ``(one, two, tau)`` with mice as rows."""
    t = ps.table(STAGE, "impulse_taus")
    t = t[t.region == "latNAcc"].set_index("subject")
    e = lambda a, tau: pd.DataFrame(np.outer(t[a], np.ones_like(EXP_T)) * np.exp(-EXP_T[None, :] / t[tau].to_numpy()[:, None]),
                                    index=t.index, columns=EXP_T)
    one = e("kernel_R_exp1_a", "kernel_R_exp1_tau")
    two = e("kernel_R_exp2_a1", "kernel_R_exp2_tau1") + e("kernel_R_exp2_a2", "kernel_R_exp2_tau2")
    return one, two, t["kernel_R_exp1_tau"]


def panel_exponential(sf):
    """The trace a reward leaves in DA (free shape, mean and SEM over mice) with the mean of the mice's one- and
    two-exponential fits; beside it each mouse's time constant with the median."""
    one, two, tau = exponentials()
    left, right = sf.subplots(1, 2, width_ratios=[3, 1])
    binned(left, kernels("latNAcc", "R"), ps.REW, label="fitted trace, free shape", marker=None)
    left.plot(EXP_T, one.mean(), color="k", ls="--", label="one exponential")
    left.plot(EXP_T, two.mean(), color="k", ls=":", label="two exponentials")
    ps.zero_line(left)
    left.set_xlim(5, 60)
    left.set_xticks([5, 10, 20, 30, 40, 50, 60])
    left.set_xlabel("time since reward (s)")
    left.set_ylabel("added to DA before\nthe go cue (z)")
    left.set_title(f"DA, {len(tau)} mice", color=ps.DA)
    left.legend(loc="upper right")
    jit = np.random.default_rng(0).uniform(-0.12, 0.12, len(tau))
    right.scatter(jit, tau, s=9, color=ps.DA, alpha=0.6, lw=0, zorder=2)
    right.plot([-0.25, 0.25], [tau.median()] * 2, color="k", lw=1.4, zorder=3, solid_capstyle="butt")
    right.set_xlim(-0.6, 0.6)
    right.set_xticks([0], ["one\nexponential"])
    right.set_ylim(0, None)
    right.set_ylabel("time constant (s)")


A_SHARE, B_SHARE = 0.46, 0.54
PANELS = [("fig4a", panel_a, 2.4, ps.WIDTH * A_SHARE), ("fig4b", panel_b, 2.4, ps.WIDTH * B_SHARE),
          ("fig4c", panel_c, 1.65, ps.WIDTH), ("fig4d", panel_d, 1.6, ps.WIDTH),
          ("fig4e", panel_e, 1.7, ps.WIDTH), ("fig4f", panel_f, 1.95, ps.WIDTH)]
def _share(y, factors):
    """Share of the variance of ``y`` that the group means of ``factors`` (label arrays, additive) account for."""
    X = np.column_stack([np.ones(len(y))] + [pd.get_dummies(f, drop_first=True).to_numpy(float) for f in factors])
    b = np.linalg.lstsq(X, y, rcond=None)[0]
    return 1 - ((y - X @ b) ** 2).sum() / ((y - y.mean()) ** 2).sum()


def _shuffled_within(labels, within, rng):
    """``labels`` shuffled among the cells that share a value of ``within``."""
    out = labels.copy()
    for v in np.unique(within):
        i = np.flatnonzero(within == v)
        out[i] = labels[rng.permutation(i)]
    return out


def trials_seconds_shares(n_shuffle=500, seed=0):
    """How much of the variation between a mouse's cells of :func:`trials_seconds` (each cell counted once) the
    time bin and the number of trials account for. One row per mouse: ``time_alone`` and ``trials_alone`` (cell
    means described by that label only), ``both`` (the two added), ``time_adds`` = both − trials alone,
    ``trials_adds`` = both − time alone, and the mean of each "adds" with that label shuffled among the cells
    that share the other label (``*_adds_shuffled``, what the extra free values give by chance);
    ``seconds_model`` / ``trials_model`` = 1 − squared error / variance of the left-out-session predictions
    stored with the cells (``pred_sec_fir``, ``pred_trial_fir``), below 0 when worse than a flat line."""
    c = trials_seconds()[0]
    rng = np.random.default_rng(seed)
    rows = []
    for subject, d in c.groupby("subject"):
        y, t, n = d.obs.to_numpy(float), d.s_bin.to_numpy(), d.n_bin.to_numpy()
        both, sst = _share(y, [t, n]), ((y - y.mean()) ** 2).sum()
        row = dict(subject=subject, cells=len(d), time_alone=_share(y, [t]), trials_alone=_share(y, [n]), both=both)
        row["time_adds"], row["trials_adds"] = both - row["trials_alone"], both - row["time_alone"]
        row["time_adds_shuffled"] = np.mean([_share(y, [_shuffled_within(t, n, rng), n]) for _ in range(n_shuffle)]
                                            ) - row["trials_alone"]
        row["trials_adds_shuffled"] = np.mean([_share(y, [t, _shuffled_within(n, t, rng)])
                                               for _ in range(n_shuffle)]) - row["time_alone"]
        for name, col in (("seconds_model", "pred_sec_fir"), ("trials_model", "pred_trial_fir")):
            row[name] = 1 - ((y - d[col].to_numpy(float)) ** 2).sum() / sst
        rows.append(row)
    return pd.DataFrame(rows)


ROWS = [(2.4, [(panel_a, A_SHARE), (panel_b, B_SHARE)]), (1.65, [(panel_c, 1)]), (1.6, [(panel_d, 1)]),
        (1.7, [(panel_e, 1)]), (1.95, [(panel_f, 1)])]


#: drawn for the slides only, not part of the assembled figure
SLIDE_PANELS = [("fig4_trials_seconds", panel_trials_seconds, 2.6, ps.WIDTH),
                ("fig4_exponential", panel_exponential, 2.4, ps.WIDTH * 0.8)]


def main():
    out = [ps.alone(fn, name, h, w) for name, fn, h, w in PANELS + SLIDE_PANELS]
    out.append(compose_rows(ROWS, "fig4"))
    for o in out:
        print(o)
    sh = trials_seconds_shares()
    print("fig4_trials_seconds, share of the variation between cells, per mouse:")
    print(sh.drop(columns="subject").agg(["mean", "median", "min", "max"]).round(3).T.to_string())
    for a, b in (("time_alone", "trials_alone"), ("time_adds", "trials_adds"), ("seconds_model", "trials_model"),
                 ("trials_adds", "trials_adds_shuffled"), ("time_adds", "time_adds_shuffled")):
        v = sh[a] - sh[b]
        print(f"  {a} > {b}: {(v > 0).sum()} of {len(v)} mice, p {wilcoxon(v).pvalue:.2g}")


if __name__ == "__main__":
    main()
