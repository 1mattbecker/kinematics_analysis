"""Figures for M-9 step 2 (:mod:`analysis.iti_kernel_step2`), from the tables it writes.

Run from ``code/dane``:  python -m fig.fig_iti_kernel_step2 [OUT_DIR]

``m9s2_1_null.png``      observed change (raw - residual) against the shifted-ME null, step 1 kernel
``m9s2_1b_null_mice.png`` the same per mouse for the NE terms
``m9s2_2_kernels.png``   kernels: raw lags vs raised cosines; side camera, whisker pad; ME + lick
``m9s2_3_rpe_<window>.png`` RPE terms on raw / covariate / residual for every variant
"""
import os
import sys
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from analysis import iti_kernel_step2 as k2
from shared import stats as st
from shared import style as sty

OUT = k2.OUT_DIR
REG = ["PL", "latNAcc"]
REG_LABEL = {"PL": "NE, PL", "latNAcc": "DA, lateral NAc"}
COL = {"PL": sty.region_color["PL"], "latNAcc": sty.region_color["latNAcc"]}
TERM_LABEL = {"reward": "reward", "rpe_rew": "RPE | rewarded", "rpe_unrew": "RPE | unrewarded"}
WIN_LABEL = {"early_0_0.5": "early", "late_0.5_2": "late", "full_0_2": "full",
             "rachel_0.33_1": "Rachel"}
VAR_LABEL = {"raw_bottom": "raw lags, bottom", "cos_bottom": "cosines, bottom",
             "cos_side@side_set": "side", "cos_whiskerpad@side_set": "whisker pad",
             "cos_bottom@side_set": "bottom (side set)",
             "cos_bottom_nonout": "bottom, non-outcome", "cos_bottom_lick_nonout": "ME + lick, non-outcome"}


def _ax(ax):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    return ax


def fig_null(out, variant="raw_bottom"):
    ns = pd.read_csv(f"{out}/null_summary.csv")
    nf = pd.read_csv(f"{out}/null_fixed_summary.csv")
    fig, axes = plt.subplots(1, 2, figsize=(14, 4))
    for ax, reg in zip(axes, REG):
        _ax(ax)
        g = ns[(ns.variant == variant) & (ns.region == reg)]
        gf = nf[(nf.variant == variant) & (nf.region == reg)]
        x = 0
        ticks, labels = [], []
        for t in k2.TERMS:
            for w in k2.WINDOWS:
                r = g[(g.term == t) & (g.window == w)].iloc[0]
                rf = gf[(gf.term == t) & (gf.window == w)].iloc[0]
                ax.plot([x + 0.18, x + 0.18], [rf.null_p2_5, rf.null_p97_5], color="0.8", lw=5,
                        solid_capstyle="butt", label="fixed-kernel null 95%" if x == 0 else None)
                ax.plot([x, x], [r.null_p2_5, r.null_p97_5], color="0.35", lw=5, solid_capstyle="butt",
                        label="refit null 95%" if x == 0 else None)
                ax.plot(x, r.null_mean, "_", color="0.3", ms=12)
                ax.plot(x, r.obs_change, "o", color=COL[reg], ms=6,
                        label="observed" if x == 0 else None)
                if r.p_two_sided < 0.05:
                    ax.text(x, max(r.obs_change, r.null_p97_5) + 0.03, "*", ha="center")
                ticks.append(x)
                labels.append(f"{TERM_LABEL[t]}\n{WIN_LABEL[w]}")
                x += 1
            x += 0.6
        ax.axhline(0, color="0.5", lw=0.7)
        ax.legend(fontsize=7, frameon=False, loc="upper right")
        ax.set_xticks(ticks)
        ax.set_xticklabels(labels, fontsize=6.5, rotation=60)
        ax.set_ylabel("raw − residual term (mouse mean)")
        ax.set_title(f"{REG_LABEL[reg]} ({int(g.n_mice.iloc[0])} mice): observed vs shifted-ME nulls"
                     f", {int(g.n_shifts.iloc[0])} shifts", loc="left", fontsize=9)
    fig.suptitle(f"M-9 step 2: change in each RPE term vs a kernel fit on circularly shifted ME "
                 f"({VAR_LABEL.get(variant, variant)})", fontsize=10)
    fig.tight_layout()
    fig.savefig(f"{out}/figures/m9s2_1_null.png", dpi=130)
    plt.close(fig)


def fig_null_mice(out, variant="raw_bottom", reg="PL", window="full_0_2"):
    nm = pd.read_csv(f"{out}/null_fixed_mice.csv")
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.6))
    for ax, t in zip(axes, k2.TERMS):
        _ax(ax)
        g = nm[(nm.variant == variant) & (nm.region == reg) & (nm.term == t) & (nm.window == window)]
        g = g.reset_index(drop=True)
        for i, r in g.iterrows():
            ax.plot([i, i], [r.null_p2_5, r.null_p97_5], color="0.6", lw=4, solid_capstyle="butt")
            ax.plot(i, r.null_mean, "_", color="0.3", ms=10)
            ax.plot(i, r.obs_change, "o", color=COL[reg], ms=5)
        ax.axhline(0, color="0.5", lw=0.7)
        ax.set_xticks(range(len(g)))
        ax.set_xticklabels(g.subject, rotation=60, fontsize=7)
        ax.set_title(f"{TERM_LABEL[t]}, {WIN_LABEL[window]}", loc="left", fontsize=9)
    axes[0].set_ylabel("raw − residual term")
    fig.suptitle(f"{REG_LABEL[reg]} per mouse: observed change vs fixed-kernel shifted-ME null 95% "
                 f"({VAR_LABEL.get(variant, variant)})", fontsize=10)
    fig.tight_layout()
    fig.savefig(f"{out}/figures/m9s2_1b_null_mice_{reg}.png", dpi=130)
    plt.close(fig)


def _mouse_kernel(kern, variant, reg, col="me"):
    g = kern[(kern.variant == variant) & (kern.region == reg)]
    if g.empty:
        return None, None
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        site = g.groupby(["subject", "site"])[col].apply(lambda s: np.mean(np.stack(s), 0))
        mouse = site.groupby(level=0).apply(lambda s: np.mean(np.stack(s), 0))
    return g["lag"].iloc[0], np.stack(mouse.values)


def _band(ax, x, arr, color, ls="-", label=None):
    m, sem, _ = st.mean_sem(arr)
    ax.plot(x, m, color=color, ls=ls, lw=1.5, label=label)
    ax.fill_between(x, m - sem, m + sem, color=color, alpha=0.18, lw=0)


def fig_kernels(out):
    kern = pd.read_pickle(f"{out}/kernels.pkl")
    side_sites = pd.read_csv(f"{out}/side_sites.csv")
    fig, axes = plt.subplots(2, 3, figsize=(15, 7))
    for row, reg in enumerate(REG):
        ax = _ax(axes[row, 0])
        for v, c, ls in (("raw_bottom", "0.55", "-"), ("cos_bottom", COL[reg], "-")):
            lag, arr = _mouse_kernel(kern, v, reg)
            _band(ax, lag, arr, c, ls, f"{VAR_LABEL[v]} ({len(arr)} mice)")
        ax.set_title(f"{REG_LABEL[reg]}: raw lags vs raised cosines (ITI fit)", loc="left", fontsize=9)
        ax = _ax(axes[row, 1])
        keep = set(side_sites.site)
        ks = kern[kern.site.isin(keep)]
        for v, c in (("cos_bottom", COL[reg]), ("cos_side", "#009E73"), ("cos_whiskerpad", "#CC79A7")):
            lag, arr = _mouse_kernel(ks, v, reg)
            if arr is not None:
                lab = {"cos_bottom": "bottom", "cos_side": "side", "cos_whiskerpad": "whisker pad"}[v]
                _band(ax, lag, arr, c, "-", f"{lab} ({len(arr)} mice)")
        ax.set_title(f"{REG_LABEL[reg]}: by camera (side set, ITI fit)", loc="left", fontsize=9)
        ax = _ax(axes[row, 2])
        lag, arr = _mouse_kernel(kern, "cos_bottom_nonout", reg)
        _band(ax, lag, arr, "0.55", "-", "ME alone, non-outcome fit")
        lag, arr = _mouse_kernel(kern, "cos_bottom_lick_nonout", reg)
        _band(ax, lag, arr, COL[reg], "-", "ME (with licks)")
        ax2 = ax.twinx()
        lag, arr = _mouse_kernel(kern, "cos_bottom_lick_nonout", reg, "lick")
        _band(ax2, lag, arr, "#E69F00", "--", "lick rate (right axis)")
        ax2.set_ylabel("z per lick/s", color="#E69F00")
        ax2.spines["top"].set_visible(False)
        h1, l1 = ax.get_legend_handles_labels()
        h2, l2 = ax2.get_legend_handles_labels()
        ax.legend(h1 + h2, l1 + l2, fontsize=7, frameon=False, loc="upper right")
        ax.set_title(f"{REG_LABEL[reg]}: ME + lick kernels (non-outcome fit)", loc="left", fontsize=9)
        for ax in axes[row]:
            ax.axhline(0, color="0.5", lw=0.6)
            ax.axvline(0, color="0.5", lw=0.6, ls=":")
            ax.set_xlabel("lag (s; + = signal after ME)")
        axes[row, 0].set_ylabel("z per ME unit (per lag)")
        axes[row, 0].legend(fontsize=7, frameon=False)
        axes[row, 1].legend(fontsize=7, frameon=False)
    fig.tight_layout()
    fig.savefig(f"{out}/figures/m9s2_2_kernels.png", dpi=130)
    plt.close(fig)


RPE_COLS = [  # (variant in rpe_mice, kind, label)
    ("raw_bottom", "raw", "raw"),
    ("mecov", "raw_mecov_ME_bottom", "raw + ME cov"),
    ("raw_bottom", "resid", "resid: raw lags"),
    ("cos_bottom", "resid", "resid: cosines"),
    ("cos_bottom_nonout", "resid", "resid: non-out ME"),
    ("cos_bottom_lick_nonout", "resid", "resid: ME + lick"),
    ("cos_bottom@side_set", "raw", "side set: raw"),
    ("cos_bottom@side_set", "resid", "side set: bottom"),
    ("cos_side@side_set", "resid", "side set: side"),
    ("cos_whiskerpad@side_set", "resid", "side set: pad"),
]


def fig_rpe(out, window="full_0_2"):
    rm = pd.read_csv(f"{out}/rpe_mice.csv")
    fig, axes = plt.subplots(3, 2, figsize=(14, 9), sharex=True)
    for ci, reg in enumerate(REG):
        for ri, t in enumerate(k2.TERMS):
            ax = _ax(axes[ri, ci])
            for xi, (v, kind, lab) in enumerate(RPE_COLS):
                g = rm[(rm.variant == v) & (rm.region == reg) & (rm.window == window)]
                col = f"{t}|{kind}"
                if g.empty or col not in g:
                    continue
                y = g[col].dropna().to_numpy()
                jit = (np.random.default_rng(xi).random(len(y)) - 0.5) * 0.3
                ax.plot(xi + jit, y, "o", color=COL[reg], alpha=0.35, ms=3)
                m, sem, _ = st.mean_sem(y)
                ax.errorbar(xi, m, sem, fmt="s", color="k", ms=5, capsize=2)
                _, p, _ = st.wilcoxon_animals(y)
                if p < 0.05:
                    ax.text(xi, ax.get_ylim()[1] if False else m + sem + 0.05, "*", ha="center")
            ax.axhline(0, color="0.5", lw=0.7)
            ax.axvline(5.5, color="0.8", lw=0.8)
            ax.set_ylabel(TERM_LABEL[t])
            if ri == 0:
                ax.set_title(f"{REG_LABEL[reg]}, {WIN_LABEL[window]} window (mouse means ± SEM; "
                             f"* Wilcoxon p < 0.05)", loc="left", fontsize=9)
        axes[-1, ci].set_xticks(range(len(RPE_COLS)))
        axes[-1, ci].set_xticklabels([c[2] for c in RPE_COLS], rotation=50, fontsize=7.5, ha="right")
    fig.tight_layout()
    fig.savefig(f"{out}/figures/m9s2_3_rpe_{WIN_LABEL[window]}.png", dpi=130)
    plt.close(fig)


def main(out=OUT):
    os.makedirs(f"{out}/figures", exist_ok=True)
    fig_null(out)
    fig_null_mice(out, reg="PL")
    fig_kernels(out)
    for w in ("full_0_2", "early_0_0.5", "late_0.5_2"):
        fig_rpe(out, w)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else OUT)
