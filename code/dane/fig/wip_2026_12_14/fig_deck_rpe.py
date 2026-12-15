"""Figures for the reworked RPE section of the December 2026 deck (for review before they replace slides 18-22).

A. ``rpe_psth_go_cue``: DA, NE and ME aligned to the go cue, by RPE third within outcome, raw level.
B. ``rpe_psth_movement_removed``: DA and NE, the ITI movement model's prediction and what is left after it is
   subtracted, by RPE third (stage 4's default kernel, fitted on ITI samples only).
C. ``rpe_slopes_movement_removed``: RPE slope per mouse with no movement control and with the ITI movement
   model removed, post-outcome level and change from pre-cue.

Inputs: ``scratch/dane/rpe_psth/rpe_psth_traces.csv`` (``fig/rpe_psth.py``) for A and B; stage 4's stored
per-session fits (``window_fits.csv``, ``kernel_fits.csv``) for C. Writes PNG (300 dpi) and SVG to
``scratch/dane/rpe_section/``.

Run from ``code/dane``:  python -m fig.wip_2026_12_14.fig_deck_rpe
"""
from __future__ import annotations

import os

import numpy as np
import pandas as pd

from fig import fig_deck_2026_12 as dk  # house style (rcParams, finish, MIN_PT)
from shared import stats as st

plt = dk.plt
SCRATCH = os.environ.get("DANE_SCRATCH", "/root/capsule/scratch/dane")   # stored tables; set DANE_SCRATCH to a local copy
TRACES = os.path.join(SCRATCH, "rpe_psth/rpe_psth_traces.csv")
OC = os.path.join(SCRATCH, "reorg/outcome_coding")
OUT = os.path.join(SCRATCH, "rpe_section")

SIG = {"latNAcc": "DA", "PL": "NE", "ME": "ME"}
SIG_COLOR = {"latNAcc": "#1f4e9c", "PL": "#d95f02", "ME": "#404040"}
YLAB = {"latNAcc": "DA (z)", "PL": "NE (z)", "ME": "ME (SD above floor)"}
OUTCOME = {True: "rewarded", False: "unrewarded"}
#: RPE thirds, low -> high: light -> dark of the outcome colour (rewarded #B87F00, unrewarded #7A7A7A)
THIRD_COLOR = {True: ["#E8CF8F", "#C9962B", "#7A5400"], False: ["#C4C4C4", "#8A8A8A", "#3D3D3D"]}
THIRD = ["low RPE", "mid RPE", "high RPE"]


def _traces():
    t = pd.read_csv(TRACES)
    return t[t["kind"] == "raw"]


def _draw(a, t, reg, rew, align):
    g = t[(t["region"] == reg) & (t["rewarded"] == rew) & (t["align"] == align)]
    n = 0
    for b in range(3):
        w = g[g["rpe_bin"] == b].pivot(index="subject", columns="lag_s", values="value")
        m, se, _ = st.mean_sem(w.to_numpy(float))
        x = w.columns.to_numpy(float)
        a.plot(x, m, color=THIRD_COLOR[rew][b], lw=1.8, label=THIRD[b])
        a.fill_between(x, m - se, m + se, color=THIRD_COLOR[rew][b], alpha=0.25, lw=0)
        n = max(n, w.shape[0])
    a.axvspan(-1, 0, color="0.93", lw=0, zorder=0)
    a.axvline(0, color="k", lw=0.7)
    a.axhline(0, color="0.6", lw=0.6, ls=":")
    a.set_xlim(-1, 3)
    return n


def _share_y(axs):
    lo = min(a.get_ylim()[0] for a in axs)
    hi = max(a.get_ylim()[1] for a in axs)
    for a in axs:
        a.set_ylim(lo, hi)


def fig_a():
    t = _traces()
    regs = ["latNAcc", "PL", "ME"]
    fig, axs = plt.subplots(2, 3, figsize=(11, 6.0), sharex=True)
    for j, reg in enumerate(regs):
        for i, rew in enumerate((True, False)):
            n = _draw(axs[i, j], t, reg, rew, "cue")
            axs[i, j].set_title(f"{SIG[reg]}, {OUTCOME[rew]} ({n} mice)", loc="left", color=SIG_COLOR[reg])
            if i == 1:
                axs[i, j].set_xlabel("time from go cue (s)")
            axs[i, j].set_ylabel(YLAB[reg])
            if j == 2:
                axs[i, j].legend(frameon=False, loc="upper right", fontsize=dk.MIN_PT)
        _share_y(axs[:, j])
    axs[0, 0].text(-0.5, axs[0, 0].get_ylim()[1], "pre-cue", ha="center", va="top", color="0.35",
                   fontsize=dk.MIN_PT)
    dk.finish(fig, (11, 6.0))
    return fig


def fig_b():
    t = _traces()
    fig, axs = plt.subplots(2, 4, figsize=(11, 5.6), sharex=True)
    cols = [("latNAcc", "cue_pred", "movement model's prediction"), ("latNAcc", "cue_resid", "movement removed"),
            ("PL", "cue_pred", "movement model's prediction"), ("PL", "cue_resid", "movement removed")]
    for j, (reg, align, what) in enumerate(cols):
        for i, rew in enumerate((True, False)):
            a = axs[i, j]
            n = _draw(a, t, reg, rew, align)
            a.set_title(f"{SIG[reg]}, {OUTCOME[rew]}:\n{what}", loc="left", color=SIG_COLOR[reg])
            if i == 1:
                a.set_xlabel("time from go cue (s)")
            if j in (0, 2):
                a.set_ylabel(f"{YLAB[reg]}")
            if j == 3 and i == 0:
                a.legend(frameon=False, loc="upper right", fontsize=dk.MIN_PT)
    _share_y(axs[:, :2].ravel())
    _share_y(axs[:, 2:].ravel())
    dk.finish(fig, (11, 5.6))
    return fig


def _mouse(fits: pd.DataFrame) -> pd.DataFrame:
    """Session fits -> site -> mouse means of the two RPE slopes."""
    site = fits.groupby(["region", "convention", "subject", "site"])[["rpe_rew", "rpe_unrew"]].mean()
    return site.groupby(level=["region", "convention", "subject"]).mean().reset_index()


def slopes() -> pd.DataFrame:
    wf = pd.read_csv(os.path.join(OC, "window_fits.csv"))
    kf = pd.read_csv(os.path.join(OC, "kernel_fits.csv"))
    sel = dict(nuisance="trial_frac", window="full_0_2")
    none = wf[(wf["covset"] == "none") & wf["region"].isin(["latNAcc", "PL"])
              & wf["convention"].isin(["post", "change"])]
    kern = kf[(kf["variant"] == "iti_me_lick") & (kf["kind"] == "resid") & kf["convention"].isin(["post", "change"])]
    for k, v in sel.items():
        none, kern = none[none[k] == v], kern[kern[k] == v]
    out = pd.concat([_mouse(none).assign(control="none"), _mouse(kern).assign(control="ITI movement model")])
    return out.melt(id_vars=["region", "convention", "subject", "control"], value_vars=["rpe_rew", "rpe_unrew"],
                    var_name="outcome", value_name="slope")


def fig_c():
    s = slopes()
    groups = [("latNAcc", "rpe_rew"), ("latNAcc", "rpe_unrew"), ("PL", "rpe_rew"), ("PL", "rpe_unrew")]
    lab = {"rpe_rew": "rewarded", "rpe_unrew": "unrewarded"}
    fig, axs = plt.subplots(1, 2, figsize=(11, 4.6), sharey=True)
    rows = []
    for a, conv, title in ((axs[0], "post", "Post-outcome level (0–2 s)"),
                           (axs[1], "change", "Change from pre-cue (post − pre)")):
        for i, (reg, oc) in enumerate(groups):
            g = s[(s["region"] == reg) & (s["convention"] == conv) & (s["outcome"] == oc)]
            w = g.pivot(index="subject", columns="control", values="slope")[["none", "ITI movement model"]]
            x0, x1 = i - 0.17, i + 0.17
            for _, r in w.iterrows():
                a.plot([x0, x1], r.to_numpy(), color="0.75", lw=0.7, zorder=1)
            for x, c, face in ((x0, "none", "white"), (x1, "ITI movement model", SIG_COLOR[reg])):
                v = w[c].to_numpy(float)
                a.scatter(np.full(len(v), x), v, s=22, facecolor=face, edgecolor=SIG_COLOR[reg], lw=1, zorder=3)
                m, p, _ = st.wilcoxon_animals(v)
                a.plot([x - 0.12, x + 0.12], [m, m], color="k", lw=2, zorder=4)
                npos = int((v > 0).sum())
                a.text(x, 1.0, f"{npos}/{len(v)}\n{st.stars(p)}", transform=a.get_xaxis_transform(), ha="center",
                       va="bottom", fontsize=dk.MIN_PT)
                rows.append(dict(convention=conv, signal=SIG[reg], outcome=lab[oc], control=c, mean=m, p=p,
                                 mice_positive=f"{npos}/{len(v)}"))
        a.axhline(0, color="0.6", lw=0.7, ls=":")
        a.set_xticks(range(4), [f"{SIG[r]}\n{lab[o]}" for r, o in groups])
        a.set_title(title, loc="left", pad=36)
        a.set_xlim(-0.6, 3.6)
    axs[0].set_ylabel("RPE slope (z per unit RPE)")
    h = [plt.Line2D([], [], marker="o", ls="", mfc="white", mec="0.3", label="no movement control"),
         plt.Line2D([], [], marker="o", ls="", mfc="0.3", mec="0.3", label="ITI movement model removed")]
    axs[1].legend(handles=h, frameon=False, loc="lower right", fontsize=dk.MIN_PT)
    dk.finish(fig, (11, 4.6))
    return fig, pd.DataFrame(rows)


def main():
    os.makedirs(OUT, exist_ok=True)
    for name, f in (("rpe_psth_go_cue", fig_a), ("rpe_psth_movement_removed", fig_b)):
        fig = f()
        for ext in ("png", "svg"):
            fig.savefig(os.path.join(OUT, f"{name}.{ext}"), dpi=300)
        plt.close(fig)
    fig, tab = fig_c()
    for ext in ("png", "svg"):
        fig.savefig(os.path.join(OUT, f"rpe_slopes_movement_removed.{ext}"), dpi=300)
    plt.close(fig)
    tab.to_csv(os.path.join(OUT, "rpe_slopes_movement_removed.csv"), index=False)
    print(tab.round(3).to_string())


if __name__ == "__main__":
    main()
