"""Style and small drawing helpers for the paper figures (``fig1.py`` … ``fig7.py``).

One look for every panel: Arial 8 pt at 7.2 in figure width, no top/right spines, DA blue, NE orange, motion
energy dark grey, rewarded ochre, unrewarded grey. Panels carry a short label and axis names; numbers and
tests go in the legend text of the paper or on the slide, not on the axes.

Each figure module defines its panels as functions that draw into a matplotlib ``SubFigure``. ``compose``
puts them on one page; ``alone`` draws one panel as its own image for a slide. Both write PNG (300 dpi) and
SVG to ``OUT``.

Stored tables are read from ``$DANE_SCRATCH`` (default ``/root/capsule/scratch/dane``); images go to
``$DANE_PAPER_OUT`` (default ``<repo>/scratch/dane_paper/figures``).
"""
from __future__ import annotations

import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..", ".."))
SCRATCH = os.environ.get("DANE_SCRATCH", "/root/capsule/scratch/dane")
REORG = os.path.join(SCRATCH, "reorg")
OUT = os.environ.get("DANE_PAPER_OUT", os.path.join(REPO, "scratch", "dane_paper", "figures"))

DA, NE, ME = "#1f4e9c", "#d95f02", "#404040"
REW, UNR, NORESP = "#B87F00", "#7A7A7A", "#000000"
LICK, MOVE_LICK, MOVE = "#009E73", "#56B4E9", "#CC79A7"       # between-trial events (Okabe-Ito)
SIGNAL_COLOR = {"DA": DA, "NE": NE, "ME": ME}
SIGNAL_LABEL = {"DA": "DA (z)", "NE": "NE (z)", "ME": "motion energy (SD)"}
WIDTH = 7.2                                                    # page width, inches
PT = 8


def setup():
    plt.rcParams.update({
        "font.family": "sans-serif", "font.sans-serif": ["Arial", "Liberation Sans", "DejaVu Sans"],
        "font.size": PT, "axes.titlesize": PT, "axes.labelsize": PT, "xtick.labelsize": PT - 1,
        "ytick.labelsize": PT - 1, "legend.fontsize": PT - 1, "legend.frameon": False,
        "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.6,
        "xtick.major.width": 0.6, "ytick.major.width": 0.6, "xtick.major.size": 2.5, "ytick.major.size": 2.5,
        "lines.linewidth": 1.2, "svg.fonttype": "none", "pdf.fonttype": 42, "figure.dpi": 100,
        "axes.titlepad": 3, "legend.handlelength": 1.4, "legend.borderaxespad": 0.2})


def table(stage, name):
    """A stored stage table, parquet if present, else csv."""
    base = os.path.join(REORG, stage, name)
    return pd.read_parquet(base + ".parquet") if os.path.exists(base + ".parquet") else pd.read_csv(base + ".csv")


def mean_sem(wide):
    """Mean and SEM over the rows (mice) of a mice x time frame, ignoring missing mice per time point."""
    a = np.asarray(wide, float)
    n = np.sum(~np.isnan(a), axis=0)
    return np.nanmean(a, axis=0), np.nanstd(a, axis=0, ddof=1) / np.sqrt(np.maximum(n, 1))


def trace(ax, wide, color, label=None, ls="-", lw=1.2, band=True):
    """Mean over mice with a SEM band; ``wide`` is mice x time with the time values as columns."""
    m, se = mean_sem(wide)
    x = np.asarray(wide.columns, float)
    if band:
        ax.fill_between(x, m - se, m + se, color=color, alpha=0.2, lw=0)
    ax.plot(x, m, color=color, ls=ls, lw=lw, label=label)


def dots(ax, x, values, color, width=0.5, size=7, seed=0):
    """One dot per mouse and a bar at the mean."""
    v = np.asarray(values, float)
    v = v[~np.isnan(v)]
    jit = np.random.default_rng(seed).uniform(-width / 4, width / 4, len(v))
    ax.scatter(x + jit, v, s=size, color=color, alpha=0.55, lw=0, zorder=2)
    ax.plot([x - width / 2, x + width / 2], [v.mean()] * 2, color="k", lw=1.4, zorder=3, solid_capstyle="butt")


def stars(p):
    return "n.s." if not p < 0.05 else "*" if p >= 0.01 else "**" if p >= 0.001 else "***"


def event_line(ax, x=0.0):
    ax.axvline(x, color="0.6", lw=0.6, ls=":", zorder=0)


def zero_line(ax):
    ax.axhline(0, color="0.6", lw=0.6, zorder=0)


def letter(sf, s):
    sf.text(0.004, 0.995, s, fontsize=PT + 3, fontweight="bold", va="top", ha="left")


def save(fig, name):
    os.makedirs(OUT, exist_ok=True)
    for ext in ("png", "svg"):
        fig.savefig(os.path.join(OUT, f"{name}.{ext}"), dpi=300, facecolor="white")
    plt.close(fig)
    return os.path.join(OUT, name + ".png")


def alone(panel, name, height, width=WIDTH):
    """Draw one panel function as its own image."""
    setup()
    fig = plt.figure(figsize=(width, height), layout="constrained")
    panel(fig.subfigures(1, 1))
    return save(fig, name)


def compose(panels, heights, name, letters="abcdefgh"):
    """Stack panel functions on one page (full width each); ``heights`` in inches."""
    setup()
    fig = plt.figure(figsize=(WIDTH, sum(heights)), layout="constrained")
    for sf, panel, s in zip(np.atleast_1d(fig.subfigures(len(panels), 1, height_ratios=heights)), panels, letters):
        panel(sf)
        letter(sf, s)
    return save(fig, name)
