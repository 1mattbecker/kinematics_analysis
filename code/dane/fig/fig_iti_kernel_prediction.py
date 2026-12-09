"""Figures for M-9 ``iti_kernel_prediction`` step 1, from the tables the module writes.

Run from ``code/dane``:  python -m fig.fig_iti_kernel_prediction [OUT_DIR]
"""
import os
import pickle
import sys
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from analysis import iti_kernel_prediction as ik
from shared import config as cfg
from shared import stats as st
from shared import style as sty

OUT = "/root/capsule/scratch/dane/m9"
REG = ["PL", "latNAcc"]
REG_LABEL = {"PL": "NE, PL", "latNAcc": "DA, lateral NAc", "medNAcc": "DA, medial NAc"}
COL = {"PL": sty.region_color["PL"], "latNAcc": sty.region_color["latNAcc"], "ME": "#CC79A7"}
GROUP_LS = {"ITI": "-", "task": "--"}
EXAMPLE = "800886_2025-08-22"


def _ax(ax):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    return ax


def _mouse_traces(tr, region, group):
    """session means -> site -> mouse (ME: session -> mouse)."""
    g = tr[tr.group == group]
    if region == "ME":
        g = g[g.channel == "ME"]
        g = g.assign(site=g.subject)
    else:
        g = g[g.channel.map(lambda c: c != "ME" and cfg.region_of(c) == region)]
        g = g.assign(site=[cfg.site_id(s, c) for s, c in zip(g.subject, g.channel)])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        site = g.groupby(["subject", "site"])["trace"].apply(lambda s: np.nanmean(np.stack(s), 0))
        mouse = site.groupby(level=0).apply(lambda s: np.nanmean(np.stack(s), 0))
    return np.stack(mouse.values) if len(mouse) else np.empty((0, len(ik.ONSET_LAGS)))


def _band(ax, x, arr, color, ls="-", label=None):
    m, sem, _ = st.mean_sem(arr)
    ax.plot(x, m, color=color, ls=ls, lw=1.6, label=label)
    ax.fill_between(x, m - sem, m + sem, color=color, alpha=0.2, lw=0)


def fig_iti(out):
    mc = pd.read_csv(f"{out}/iti_counts_mice.csv")
    tr = pd.read_pickle(f"{out}/onset_traces.pkl")
    fig, axes = plt.subplots(1, 4, figsize=(17, 3.8))
    ax = _ax(axes[0])
    x = np.arange(len(mc))
    ax.bar(x - 0.2, mc.iti_span_min, 0.4, color="0.75", label="ITI span")
    ax.bar(x + 0.2, mc.iti_min, 0.4, color="0.3", label="ITI, lick-free")
    ax.set_xticks(x)
    ax.set_xticklabels(mc.subject, rotation=60, fontsize=7)
    ax.set_ylabel("min (all sessions)")
    ax2 = ax.twinx()
    ax2.plot(x, mc.onsets_iti, "o", color="#CC79A7", ms=4, label="ITI ME onsets")
    ax2.set_ylabel("ITI ME onsets (n)", color="#CC79A7")
    ax.legend(fontsize=7, loc="upper left", frameon=False)
    ax.set_title("ITI time and onsets per mouse", loc="left", fontsize=10)
    for ax, region in zip(axes[1:], ["ME", "PL", "latNAcc"]):
        _ax(ax)
        for g in ("ITI", "task"):
            arr = _mouse_traces(tr, region, g)
            _band(ax, ik.ONSET_LAGS, arr, COL[region], GROUP_LS[g], f"{g} ({len(arr)} mice)")
        ax.axvline(0, color="0.5", lw=0.7, ls=":")
        ax.set_xlabel("s from ME onset")
        ax.set_ylabel("SD above p1" if region == "ME" else "z")
        ax.set_title(f"{'ME bottom' if region == 'ME' else REG_LABEL[region]} at ME onsets",
                     loc="left", fontsize=10)
        ax.legend(fontsize=7, frameon=False)
    fig.suptitle("M-9 step 1: ME onsets in the lick-free ITI (no lick / go cue −1…+2 s) vs the task "
                 "period (go cue → outcome + 3 s); mouse mean ± SEM", x=0.01, ha="left", fontsize=10)
    fig.tight_layout()
    return fig


def fig_kernel(out):
    k = pd.read_pickle(f"{out}/kernels.pkl")
    mice = pd.read_csv(f"{out}/kernel_fits_mice.csv")
    fig, axes = plt.subplots(1, 3, figsize=(14, 3.8), gridspec_kw=dict(width_ratios=[1.2, 1, 1]))
    ax = _ax(axes[0])
    for region in REG:
        g = k[k.region == region]
        site = g.groupby(["subject", "site"])["weight"].apply(lambda s: np.mean(np.stack(s), 0))
        mouse = np.stack(site.groupby(level=0).apply(lambda s: np.mean(np.stack(s), 0)).values)
        _band(ax, g.lag.iloc[0], mouse * ik.FS, COL[region], label=f"{REG_LABEL[region]} ({len(mouse)} mice)")
    ax.axhline(0, color="0.5", lw=0.7, ls=":")
    ax.axvline(0, color="0.5", lw=0.7, ls=":")
    ax.set_xlabel("lag, s (+ = signal after ME)")
    ax.set_ylabel("weight × fs (z per SD·s)")
    ax.set_title("ITI kernel (fit on lick-free ITI samples)", loc="left", fontsize=10)
    ax.legend(fontsize=7, frameon=False)
    cols = ["r2_iti_cv", "r2_transfer", "r2_transfer_shape", "r2_outcome_cv"]
    labs = ["ITI, held out", "outcome period,\nITI kernel", "outcome period,\nITI kernel r²",
            "outcome period,\nown kernel held out"]
    rng = np.random.default_rng(0)
    for ax, region in zip(axes[1:], REG):
        _ax(ax)
        d = mice[mice.region == region]
        for _, r in d.iterrows():
            ax.plot(range(len(cols)), r[cols].values, color="0.85", lw=0.8, zorder=1)
        for j, c in enumerate(cols):
            v = d[c].to_numpy(float)
            ax.scatter(j + (rng.random(len(v)) - 0.5) * 0.15, v, s=16, color=COL[region], zorder=2)
            ax.plot([j - 0.25, j + 0.25], [v.mean()] * 2, color="k", lw=2, zorder=3)
            ax.text(j, 1.01, f"{v.mean():.2f}", transform=ax.get_xaxis_transform(), ha="center", fontsize=8)
        ax.axhline(0, color="0.5", lw=0.7, ls=":")
        ax.set_xticks(range(len(cols)))
        ax.set_xticklabels(labs, fontsize=7)
        ax.set_ylabel("R² (points = mice)")
        ax.set_title(f"{REG_LABEL[region]} ({len(d)} mice)", loc="left", fontsize=10, pad=14)
    fig.suptitle("ME kernel (bottom camera, lags −1…+3 s) fit on ITI samples: held-out R² in the ITI and "
                 "R² of its prediction in the outcome period (0–2 s)", x=0.01, ha="left", fontsize=10)
    fig.tight_layout()
    return fig


def fig_rpe(out):
    s = pd.read_csv(f"{out}/rpe_mice.csv")
    kinds = ["raw", "raw_mecov", "resid", "pred"]
    klab = ["raw", "raw + ME\ncovariate", "residual\n(ITI kernel)", "ITI-kernel\nprediction"]
    terms = ["reward", "rpe_rew", "rpe_unrew"]
    tlab = {"reward": "reward", "rpe_rew": "RPE | rewarded", "rpe_unrew": "RPE | unrewarded"}
    fig, axes = plt.subplots(len(REG), len(terms) * len(ik.WINDOWS), figsize=(26, 7), sharey="row")
    rng = np.random.default_rng(0)
    for i, region in enumerate(REG):
        for j, (t, w) in enumerate([(t, w) for t in terms for w in ik.WINDOWS]):
            ax = _ax(axes[i, j])
            d = s[(s.region == region) & (s.window == w)]
            cols = [f"{t}|{k}" for k in kinds]
            for _, r in d.iterrows():
                ax.plot(range(4), r[cols].values, color="0.85", lw=0.7, zorder=1)
            for q, c in enumerate(cols):
                v = d[c].to_numpy(float)
                m, p, n = st.wilcoxon_animals(v)
                ax.scatter(q + (rng.random(len(v)) - 0.5) * 0.15, v, s=10, color=COL[region], zorder=2)
                ax.plot([q - 0.25, q + 0.25], [m, m], color="k", lw=2, zorder=3)
                ax.text(q, 1.0, st.stars(p), transform=ax.get_xaxis_transform(), ha="center", fontsize=8)
            ax.axhline(0, color="0.5", lw=0.7, ls=":")
            ax.set_xticks(range(4))
            ax.set_xticklabels(klab if i == len(REG) - 1 else [], fontsize=6, rotation=90)
            if i == 0:
                ax.set_title(f"{tlab[t]}\n{w}", fontsize=8)
            if j == 0:
                ax.set_ylabel(f"{REG_LABEL[region]}\ncoef (z per unit)")
    fig.suptitle("Within-outcome terms on the raw window value, with the ME window value as covariate (M-7), "
                 "on the residual after the ITI kernel, and on the kernel's prediction; points = mice, "
                 "stars = Wilcoxon over mice", x=0.01, ha="left", fontsize=10)
    fig.tight_layout()
    return fig


def fig_example(out, session=EXAMPLE):
    with open(f"{out}/cache/records.pkl", "rb") as fh:
        rec = next(r for r in pickle.load(fh) if r["ses_idx"] == session)
    fl, masks = ik.session_masks(rec)
    X = ik.design(rec["me"])
    t = rec["t0"] + np.arange(rec["n"]) / rec["fs"]
    chans = sorted(rec["z"], key=lambda c: (cfg.region_of(c) != "PL", c))[:2]
    cues = fl.go_cue.to_numpy()
    start = cues[len(cues) // 2] - 2
    win = (t >= start) & (t < start + 60)
    fig, axes = plt.subplots(len(chans) + 1, 1, figsize=(14, 6.5), sharex=True)
    ax = _ax(axes[0])
    ax.plot(t[win], rec["me"][win], color=COL["ME"], lw=0.8)
    ax.set_ylabel("ME (SD above p1)")
    for ax, ch in zip(axes[1:], chans):
        _ax(ax)
        y = np.nan_to_num(rec["z"][ch])
        yhat = X @ ik.fit(X, y, masks["iti"])
        ax.plot(t[win], y[win], color=COL[cfg.region_of(ch)], lw=1, label=f"{ch} observed")
        ax.plot(t[win], yhat[win], color="k", lw=1, label="ITI-kernel prediction")
        ax.set_ylabel("z")
        ax.legend(fontsize=7, frameon=False, loc="upper right")
    for ax in axes:
        lo, hi = ax.get_ylim()
        ax.fill_between(t[win], lo, hi, where=masks["iti"][win], color="0.9", lw=0, zorder=0)
        ax.fill_between(t[win], lo, hi, where=masks["outcome"][win], color="#E69F00", alpha=0.15, lw=0, zorder=0)
        for c in cues[(cues >= start) & (cues < start + 60)]:
            ax.axvline(c, color="#56B4E9", lw=0.8)
        for l in rec["licks"][(rec["licks"] >= start) & (rec["licks"] < start + 60)]:
            ax.plot([l, l], [hi - (hi - lo) * 0.05, hi], color="#009E73", lw=0.6)
        ax.set_ylim(lo, hi)
    axes[-1].set_xlabel("s (session clock)")
    fig.suptitle(f"{session}: grey = lick-free ITI samples (the fit), orange = outcome period (0–2 s), "
                 "blue = go cue, green ticks = licks", x=0.01, ha="left", fontsize=10)
    fig.tight_layout()
    return fig


if __name__ == "__main__":
    out = sys.argv[1] if len(sys.argv) > 1 else OUT
    fdir = os.path.join(out, "figures")
    os.makedirs(fdir, exist_ok=True)
    for name, f in [("m9_1_iti_onsets", fig_iti), ("m9_2_kernel_r2", fig_kernel),
                    ("m9_3_rpe_terms", fig_rpe), ("m9_4_example", fig_example)]:
        fig = f(out)
        fig.savefig(os.path.join(fdir, f"{name}.png"), dpi=130, bbox_inches="tight")
        plt.close(fig)
        print("saved", os.path.join(fdir, f"{name}.png"))
