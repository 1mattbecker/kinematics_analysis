"""Mock-up figures for a rebuilt RPE section (review only; not yet in the deck).

m1 ``m1_expectation``   RPE within an outcome is expectation: RPE = 1 - Q (rewarded), -Q (unrewarded); Rachel's
                        six fixed bins drawn on those lines.
m2 ``m2_ne``            NE with Rachel's recipe: no baseline subtraction | minus 1 s before the go cue | the pre-cue
                        level by bin.
m3 ``m3_da``            the same for DA, annotated (tail offset at 3-4 s; common level at the omission dip).
m4 ``m4_baselines``     RPE slope per mouse under three baselines: none (post), predicted tail removed (post - tail),
                        pre-cue removed (change); DA, NE, ME. Stage 6's ``s5_tc_mouse.csv`` (``trial_frac``).

Inputs: ``scratch/dane/rpe_rachel/`` (``fig/rpe_rachel_psth.py``) and ``scratch/dane/reorg/precue_state/``.
Writes ``scratch/dane/rpe_mock/``.  Run from ``code/dane``:  python -m fig.wip_2026_12_14.fig_rpe_mock
"""
from __future__ import annotations

import os

import numpy as np
import pandas as pd

from fig import fig_deck_2026_12 as dk
from fig.wip_2026_12_14 import rpe_rachel_psth as rr
from shared import stats as st

plt = dk.plt
SCRATCH = os.environ.get("DANE_SCRATCH", "/root/capsule/scratch/dane")   # stored tables; set DANE_SCRATCH to a local copy
IN = os.path.join(SCRATCH, "rpe_rachel")
S6 = os.path.join(SCRATCH, "reorg/precue_state")
OUT = os.path.join(SCRATCH, "rpe_mock")
COL = {"latNAcc": dk.DA, "PL": dk.NE, "ME": dk.ME}
NAME = {"latNAcc": "DA", "PL": "NE", "ME": "ME"}


def m1():
    fig, a = plt.subplots(figsize=(5.2, 4.0))
    q = np.linspace(0, 1, 50)
    a.plot(q, 1 - q, color=dk.REW, lw=3, label="rewarded: RPE = 1 − Q")
    a.plot(q, -q, color=dk.UNR, lw=3, label="unrewarded: RPE = −Q")
    for k, (lo, hi) in enumerate(zip(rr.EDGES[:-1], np.minimum(rr.EDGES[1:], 1))):
        a.axhspan(lo, hi, xmin=0.965, xmax=1.0, color=rr.COLORS[k], lw=0)
    a.axhline(0, color="0.6", lw=0.6, ls=":")
    a.set_xlabel("expectation: Q of the chosen side")
    a.set_ylabel("RPE")
    a.set_xlim(0, 1.04)
    a.text(1.06, 0, "Rachel's\n6 bins", transform=a.get_yaxis_transform(), va="center", fontsize=dk.MIN_PT)
    a.legend(frameon=False, loc="lower left")
    a.annotate("high RPE = low expectation", xy=(0.12, 0.88), xytext=(0.3, 0.75), fontsize=dk.MIN_PT,
               arrowprops=dict(arrowstyle="->", color="0.4"))
    dk.finish(fig, (5.2, 4.0))
    return fig


def _psth_row(reg, notes=None):
    tr = pd.read_csv(os.path.join(IN, "traces.csv"))
    pre = pd.read_csv(os.path.join(IN, "precue.csv"))
    fig, axs = plt.subplots(1, 3, figsize=(11, 3.9), gridspec_kw=dict(width_ratios=[1, 1, 0.5]))
    for j, kind in enumerate(("raw", "baselined")):
        a = axs[j]
        for k in range(6):
            w = tr[(tr["region"] == reg) & (tr["kind"] == kind) & (tr["bin"] == k)].pivot(
                index="site", columns="lag_s", values="value")
            m, se, _ = st.mean_sem(w.to_numpy(float))
            x = w.columns.to_numpy(float)
            a.plot(x, m, color=rr.COLORS[k], lw=1.8, label=rr.LABELS[k])
            a.fill_between(x, m - se, m + se, color=rr.COLORS[k], alpha=0.2, lw=0)
        a.axvline(0, color="k", lw=0.7)
        a.axhline(0, color="0.6", lw=0.6, ls=":")
        a.set_xlim(-1, 4)
        a.set_xlabel("time from choice (s)")
        a.set_ylabel(f"{NAME[reg]} (z)")
        a.set_title("as recorded" if kind == "raw" else "minus 1 s before go cue (Rachel)", loc="left",
                    color=COL[reg])
    lo = min(a.get_ylim()[0] for a in axs[:2]); hi = max(a.get_ylim()[1] for a in axs[:2])
    for a in axs[:2]:
        a.set_ylim(lo, hi)
    a = axs[2]
    p = pre[pre["region"] == reg]
    for k in range(6):
        v = p[p["bin"] == k]["pre"].to_numpy(float)
        a.bar(k, v.mean(), yerr=v.std(ddof=1) / np.sqrt(len(v)), color=rr.COLORS[k], capsize=2)
    a.axhline(0, color="k", lw=0.5)
    a.set_xticks([0, 5], ["RPE −1", "+1"])
    a.set_ylabel(f"pre-cue {NAME[reg]} (z)")
    a.set_title("pre-cue level\n(what is subtracted)", loc="left")
    axs[1].legend(title="RPE bin", frameon=False, fontsize=dk.MIN_PT - 1, title_fontsize=dk.MIN_PT - 1,
                  loc="upper right")
    for ax_i, x, y, txt in (notes or []):
        axs[ax_i].annotate(txt[0], xy=(x, y), xytext=txt[1], fontsize=dk.MIN_PT, color="0.2",
                           arrowprops=dict(arrowstyle="->", color="0.4"))
    dk.finish(fig, (11, 3.9))
    return fig


def m4():
    t = pd.read_csv(os.path.join(S6, "s5_tc_mouse.csv"))
    t = t[t["nuisance"] == "trial_frac"]
    resp = [("post", "none"), ("post_tc", "predicted\ntail"), ("change", "pre-cue\n(Rachel)")]
    groups = [("latNAcc", "rpe_unrew", "DA unrewarded"), ("latNAcc", "rpe_rew", "DA rewarded"),
              ("PL", "rpe_unrew", "NE unrewarded"), ("PL", "rpe_rew", "NE rewarded"),
              ("ME", "rpe_unrew", "ME unrewarded")]
    fig, axs = plt.subplots(1, 5, figsize=(11, 3.8), sharey=True)
    for a, (reg, term, title) in zip(axs, groups):
        w = t[t["region"] == reg].pivot(index="subject", columns="response", values=term)[[r for r, _ in resp]]
        for _, row in w.iterrows():
            a.plot(range(3), row.to_numpy(), color="0.82", lw=0.7, zorder=1)
        for i, (r, _) in enumerate(resp):
            v = w[r].to_numpy(float)
            m, p, _ = st.wilcoxon_animals(v)
            a.scatter(np.full(len(v), i), v, s=14, color=COL[reg], alpha=0.6, lw=0, zorder=2)
            a.plot([i - 0.25, i + 0.25], [m, m], color="k", lw=2, zorder=3)
            a.text(i, 1.0, f"{(v > 0).sum()}/{len(v)}\n{st.stars(p)}", transform=a.get_xaxis_transform(),
                   ha="center", va="bottom", fontsize=dk.MIN_PT - 1)
        a.axhline(0, color="0.6", lw=0.7, ls=":")
        a.set_xticks(range(3), [lab for _, lab in resp], fontsize=dk.MIN_PT - 1)
        a.set_xlim(-0.5, 2.5)
        a.set_title(title, color=COL[reg], pad=30)
    axs[0].set_ylabel("RPE slope, 0–2 s\n(z per unit RPE)")
    fig.text(0.5, 0.0, "baseline removed from the 0–2 s response", ha="center", fontsize=dk.MIN_PT)
    dk.finish(fig, (11, 3.8))
    fig.subplots_adjust(bottom=0.2)
    return fig


def main():
    os.makedirs(OUT, exist_ok=True)
    da_notes = [(0, 1.0, -0.6, ("omission: all bins reach ≈ −0.6", (1.4, 0.8))),
                (0, 3.5, -0.2, ("pre-cue offset still ~half its size\n(reward tail, τ ≈ 6.6 s)", (1.4, 1.7)))]
    figs = {"m1_expectation": m1(), "m2_ne": _psth_row("PL"), "m3_da": _psth_row("latNAcc", da_notes),
            "m4_baselines": m4()}
    for name, f in figs.items():
        f.savefig(os.path.join(OUT, f"{name}.png"), dpi=200)
        plt.close(f)


if __name__ == "__main__":
    main()
