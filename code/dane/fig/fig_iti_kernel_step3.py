"""Figures for M-9 step 3 (:mod:`analysis.iti_kernel_step3`), from the tables it and step 2 write.

Run from ``code/dane``:  python -m fig.fig_iti_kernel_step3 [OUT_DIR]

``m9s3_1_iti_licks.png``     licking in the ITI per mouse; ITI minutes before (lick-free) and now
``m9s3_2_kernels.png``       ME and lick kernels: step 3 default vs step 2's lick-free ITI and
                             non-outcome ME + lick kernels
``m9s3_3_transfer.png``      transfer to the outcome period per mouse: R², shape r², offset
``m9s3_4_rpe_<window>.png``  RPE terms on raw / residual / prediction, steps 1-3
``m9s3_5_null.png``          change (raw - residual) of the default against the fixed-kernel null,
                             pooled and per mouse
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
from analysis import iti_kernel_step3 as k3
from shared import stats as st
from shared import style as sty

OUT = k3.OUT_DIR
S2 = k3.STEP2_DIR
REG = ["PL", "latNAcc"]
REG_LABEL = {"PL": "NE, PL", "latNAcc": "DA, lateral NAc"}
COL = {"PL": sty.region_color["PL"], "latNAcc": sty.region_color["latNAcc"]}
TERM_LABEL = {"reward": "reward", "rpe_rew": "RPE | rewarded", "rpe_unrew": "RPE | unrewarded"}
WIN_LABEL = {"early_0_0.5": "early", "late_0.5_2": "late", "full_0_2": "full",
             "rachel_0.33_1": "Rachel"}
VAR = {  # variant: (label, color)
    "raw_bottom": ("s1: ITI ME, raw lags", "0.7"),
    "cos_bottom": ("s2: lick-free ITI ME, cosines", "0.45"),
    "cos_bottom_lick_nonout": ("s2: ME + lick, non-outcome", "#56B4E9"),
    "cos_bottom_iti": ("s3: ITI ME alone (licks kept)", "#CC79A7"),
    "cos_bottom_lick_iti": ("s3: ITI ME + lick (default)", "k"),
}


def _ax(ax):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    return ax


def fig_licks(out):
    m = pd.read_csv(f"{out}/iti_licks_mice.csv", dtype={"subject": str}).sort_values("subject")
    x = np.arange(len(m))
    fig, axes = plt.subplots(1, 3, figsize=(15, 3.8))
    ax = _ax(axes[0])
    ax.bar(x, m.iti_lickfree_min, color="0.45", label="lick-free ITI (steps 1-2)")
    ax.bar(x, m.excluded_min, bottom=m.iti_lickfree_min, color="#E69F00",
           label="added back (0.5 s before to 2 s after a lick)")
    ax.set_ylabel("ITI minutes (all sessions)")
    ax.legend(fontsize=7, frameon=False)
    ax.set_title(f"ITI time: {m.iti_lickfree_min.sum():.0f} → {m.iti_span_min.sum():.0f} min",
                 loc="left", fontsize=9)
    ax = _ax(axes[1])
    ax.bar(x - 0.2, m.licks_per_iti_min, 0.4, color="#E69F00", label="licks / ITI min")
    ax2 = ax.twinx()
    ax2.bar(x + 0.2, m.bouts_per_iti_min, 0.4, color="0.3", label="bout starts / ITI min")
    ax2.spines["top"].set_visible(False)
    ax.set_ylabel("licks per ITI minute", color="#E69F00")
    ax2.set_ylabel("bout starts per ITI minute (gap > 0.7 s)")
    ax.set_title("ITI licking rate", loc="left", fontsize=9)
    ax = _ax(axes[2])
    ax.bar(x - 0.2, 100 * m.frac_bins_with_lick, 0.4, color="#E69F00",
           label="% of ITI 50-ms bins with a lick")
    ax.bar(x + 0.2, 100 * m.frac_iti_licks_of_session, 0.4, color="0.45",
           label="% of the session's licks inside the ITI")
    ax.set_ylabel("%")
    ax.legend(fontsize=7, frameon=False)
    ax.set_title("share of ITI with licks", loc="left", fontsize=9)
    for ax in axes:
        ax.set_xticks(x)
        ax.set_xticklabels(m.subject, rotation=60, fontsize=7)
    fig.suptitle(f"M-9 step 3: licking inside the ITI (outcome + 3 s → next go cue − 0.5 s), "
                 f"{int(m.sessions.sum())} sessions, {len(m)} mice", fontsize=10)
    fig.tight_layout()
    fig.savefig(f"{out}/figures/m9s3_1_iti_licks.png", dpi=130)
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
    ax.fill_between(x, m - sem, m + sem, color=color, alpha=0.15, lw=0)


def fig_kernels(out, s2=S2):
    k3k = pd.read_pickle(f"{out}/kernels.pkl")
    k2k = pd.read_pickle(f"{s2}/kernels.pkl")
    k2k = k2k[k2k.variant.isin(["cos_bottom", "cos_bottom_lick_nonout"])]
    kern = pd.concat([k2k, k3k[k3k.variant.isin(["cos_bottom_iti", "cos_bottom_lick_iti"])]],
                     ignore_index=True)
    fig, axes = plt.subplots(2, 2, figsize=(13, 7.5))
    for row, reg in enumerate(REG):
        ax = _ax(axes[row, 0])
        for v in ("cos_bottom", "cos_bottom_lick_nonout", "cos_bottom_iti", "cos_bottom_lick_iti"):
            lag, arr = _mouse_kernel(kern, v, reg)
            lab, c = VAR[v]
            _band(ax, lag, arr, c, "-", f"{lab} ({len(arr)} mice)")
        ax.set_ylabel("z per ME unit (per lag)")
        ax.set_title(f"{REG_LABEL[reg]}: ME kernel", loc="left", fontsize=9)
        ax.legend(fontsize=7, frameon=False)
        ax = _ax(axes[row, 1])
        for v in ("cos_bottom_lick_nonout", "cos_bottom_lick_iti"):
            lag, arr = _mouse_kernel(kern, v, reg, "lick")
            lab, c = VAR[v]
            _band(ax, lag, arr, c, "-", f"{lab} ({len(arr)} mice)")
        ax.set_ylabel("z per lick/s (per lag)")
        ax.set_title(f"{REG_LABEL[reg]}: lick-rate kernel", loc="left", fontsize=9)
        ax.legend(fontsize=7, frameon=False)
        for ax in axes[row]:
            ax.axhline(0, color="0.5", lw=0.6)
            ax.axvline(0, color="0.5", lw=0.6, ls=":")
            ax.set_xlabel("lag (s; + = signal after movement)")
    fig.suptitle("M-9 step 3: kernels (mouse mean ± SEM)", fontsize=10)
    fig.tight_layout()
    fig.savefig(f"{out}/figures/m9s3_2_kernels.png", dpi=130)
    plt.close(fig)


def _fit_mice(out, s2=S2):
    f2 = pd.read_csv(f"{s2}/fit_mice.csv", dtype={"subject": str})
    f3 = pd.read_csv(f"{out}/fit_mice.csv", dtype={"subject": str})
    return pd.concat([f2[f2.variant.isin(k3.STEP2_COMPARE)], f3], ignore_index=True)


def fig_transfer(out, s2=S2):
    fm = _fit_mice(out, s2)
    order = ["raw_bottom", "cos_bottom", "cos_bottom_lick_nonout", "cos_bottom_iti",
             "cos_bottom_lick_iti"]
    meas = [("r2_fit_cv", "R² on fit samples, held out"), ("r2_transfer", "transfer R² (outcome 0–2 s)"),
            ("r2_transfer_shape", "transfer shape r²"), ("offset_outcome", "offset: observed − predicted (z)")]
    fig, axes = plt.subplots(2, 4, figsize=(16, 7))
    for ri, reg in enumerate(REG):
        for ci, (c, lab) in enumerate(meas):
            ax = _ax(axes[ri, ci])
            for xi, v in enumerate(order):
                g = fm[(fm.variant == v) & (fm.region == reg)].sort_values("subject")
                y = g[c].to_numpy()
                ax.plot(np.full(len(y), xi) + (np.random.default_rng(xi).random(len(y)) - .5) * .3,
                        y, "o", color=COL[reg], alpha=.35, ms=3)
                m, sem, _ = st.mean_sem(y)
                ax.errorbar(xi, m, sem, fmt="s", color=VAR[v][1] if v != "cos_bottom_lick_iti" else "k",
                            ms=6, capsize=2)
            ax.axhline(0, color="0.5", lw=0.6)
            ax.set_xticks(range(len(order)))
            ax.set_xticklabels([VAR[v][0] for v in order], rotation=55, ha="right", fontsize=6.5)
            ax.set_title(f"{REG_LABEL[reg]}: {lab}", loc="left", fontsize=8.5)
    fig.suptitle("M-9 step 3: fit and transfer to the outcome period, per mouse (mean ± SEM)", fontsize=10)
    fig.tight_layout()
    fig.savefig(f"{out}/figures/m9s3_3_transfer.png", dpi=130)
    plt.close(fig)


RPE_COLS = [  # (variant, kind, label, source)
    ("raw_bottom", "raw", "raw", "s2"),
    ("raw_bottom", "resid", "resid s1: ITI ME raw lags", "s2"),
    ("cos_bottom", "resid", "resid s2: lick-free ITI ME", "s2"),
    ("cos_bottom_lick_nonout", "resid", "resid s2: ME+lick non-out", "s2"),
    ("cos_bottom_iti", "resid", "resid s3: ITI ME alone", "s3"),
    ("cos_bottom_lick_iti", "resid", "resid s3: ITI ME+lick", "s3"),
    ("cos_bottom_lick_iti", "pred", "pred s3: ITI ME+lick", "s3"),
    ("cos_bottom_lick_iti@side_set", "raw", "side set: raw", "s3"),
    ("cos_bottom_lick_iti@side_set", "resid", "side set: bottom ME+lick", "s3"),
    ("cos_side_lick_iti@side_set", "resid", "side set: side ME+lick", "s3"),
]


def fig_rpe(out, window, s2=S2):
    rm = {"s2": pd.read_csv(f"{s2}/rpe_mice.csv"), "s3": pd.read_csv(f"{out}/rpe_mice.csv")}
    fig, axes = plt.subplots(3, 2, figsize=(15, 9.5), sharex=True)
    for ci, reg in enumerate(REG):
        for ri, t in enumerate(k2.TERMS):
            ax = _ax(axes[ri, ci])
            for xi, (v, kind, lab, src) in enumerate(RPE_COLS):
                d = rm[src]
                g = d[(d.variant == v) & (d.region == reg) & (d.window == window)]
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
                    ax.text(xi, m + sem + 0.04, "*", ha="center")
            ax.axhline(0, color="0.5", lw=0.7)
            ax.axvline(6.5, color="0.8", lw=0.8)
            ax.set_ylabel(TERM_LABEL[t])
            if ri == 0:
                ax.set_title(f"{REG_LABEL[reg]}, {WIN_LABEL[window]} window (mouse means ± SEM; "
                             f"* Wilcoxon p < 0.05)", loc="left", fontsize=9)
        axes[-1, ci].set_xticks(range(len(RPE_COLS)))
        axes[-1, ci].set_xticklabels([c[2] for c in RPE_COLS], rotation=50, fontsize=7.5, ha="right")
    fig.tight_layout()
    fig.savefig(f"{out}/figures/m9s3_4_rpe_{WIN_LABEL[window]}.png", dpi=130)
    plt.close(fig)


def fig_null(out, variant="cos_bottom_lick_iti", window="full_0_2"):
    nf = pd.read_csv(f"{out}/null_fixed_summary.csv")
    nm = pd.read_csv(f"{out}/null_fixed_mice.csv", dtype={"subject": str})
    fig = plt.figure(figsize=(16, 8))
    gs = fig.add_gridspec(2, 3)
    for ci, reg in enumerate(REG):
        ax = _ax(fig.add_subplot(gs[0, ci]))
        g = nf[(nf.variant == variant) & (nf.region == reg)]
        x, ticks, labels = 0, [], []
        for t in k2.TERMS:
            for w in k2.WINDOWS:
                r = g[(g.term == t) & (g.window == w)].iloc[0]
                ax.plot([x, x], [r.null_p2_5, r.null_p97_5], color="0.7", lw=5, solid_capstyle="butt",
                        label="fixed-kernel null 95%" if x == 0 else None)
                ax.plot(x, r.obs_change, "o", color=COL[reg], ms=6, label="observed" if x == 0 else None)
                if r.p_two_sided < 0.05:
                    ax.text(x, max(r.obs_change, r.null_p97_5) + 0.03, "*", ha="center")
                ticks.append(x)
                labels.append(f"{TERM_LABEL[t]}\n{WIN_LABEL[w]}")
                x += 1
            x += 0.6
        ax.axhline(0, color="0.5", lw=0.7)
        ax.margins(y=0.15)
        ax.legend(fontsize=7, frameon=False, loc="lower right")
        ax.set_xticks(ticks)
        ax.set_xticklabels(labels, fontsize=6.5, rotation=60)
        ax.set_ylabel("raw − residual term (mouse mean)")
        ax.set_title(f"{REG_LABEL[reg]} ({int(g.n_mice.iloc[0])} mice), {int(g.n_shifts.iloc[0])} shifts",
                     loc="left", fontsize=9)
    for ci, t in enumerate(k2.TERMS):
        ax = _ax(fig.add_subplot(gs[1, ci]))
        g = nm[(nm.variant == variant) & (nm.region == "PL") & (nm.term == t)
               & (nm.window == window)].reset_index(drop=True)
        for i, r in g.iterrows():
            ax.plot([i, i], [r.null_p2_5, r.null_p97_5], color="0.7", lw=4, solid_capstyle="butt")
            ax.plot(i, r.obs_change, "o", color=COL["PL"], ms=5)
        ax.axhline(0, color="0.5", lw=0.7)
        ax.set_xticks(range(len(g)))
        ax.set_xticklabels(g.subject, rotation=60, fontsize=7)
        ax.set_title(f"NE, PL per mouse: {TERM_LABEL[t]}, {WIN_LABEL[window]}", loc="left", fontsize=9)
    fig.suptitle("M-9 step 3 default (ITI ME + lick): change in each RPE term vs ME and licks "
                 "circularly shifted together, own kernels fixed", fontsize=10)
    fig.tight_layout()
    fig.savefig(f"{out}/figures/m9s3_5_null.png", dpi=130)
    plt.close(fig)


def main(out=OUT):
    os.makedirs(f"{out}/figures", exist_ok=True)
    fig_licks(out)
    fig_kernels(out)
    fig_transfer(out)
    for w in k2.WINDOWS:
        fig_rpe(out, w)
    fig_null(out)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else OUT)
