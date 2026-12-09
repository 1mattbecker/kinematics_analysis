"""M-7 step 3a: licks vs RPE within outcome, the raw look (Matt, 2026-12-06).

Is the RPE term, NE's in particular, tied to licking? Within each outcome (so drinking itself
cannot drive it):
 (i)  do lick count, bout length and the other lick measures follow RPE (raw distributions,
      tercile means per mouse, per-mouse rho and slopes);
 (ii) the RPE slope of DA, NE and ME within outcome, without and with lick covariates, in every
      S-4 window (baseline-subtracted).
(iii) (M-10 matching) is not here.

Machinery: ``analysis.rpe_coding.run_licks`` and the functions above it (step 3a section).
Selection: site rule per FIP signal (every session with the channel counts), ME bottom camera
as a site; kept trials, poor_model_fit sessions out, flat-RPE sessions out, every window value
finite (as step 2).

Run from ``code/dane``:  python ../../docs/dane_ports/m7_step3_licks_raw.py [OUT_DIR]
"""
import os
import pickle
import sys
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, os.getcwd())
from analysis import rpe_coding as rpc  # noqa: E402
from shared.selection import session_table_from_asset  # noqa: E402

warnings.filterwarnings("ignore")
OUT = sys.argv[1] if len(sys.argv) > 1 else "/root/capsule/scratch/dane/m7/step3"
DATA = "/root/capsule/data/DANE_bilateral"
ME_ROOT = "/root/capsule/data/fip_motion_energy_aligned"
os.makedirs(OUT, exist_ok=True)

REGIONS = ["latNAcc", "PL", "medNAcc", "ME"]
OUT_COLOR = rpc.OUT_COLOR
SET_COLOR = {"none": "k", "count": "#0072B2", "bout": "#009E73", "count+bout": "#D55E00",
             "all": "#CC79A7"}
MEAS_SHOW = ["licks_0_2s", "bout_licks", "bout_duration", "licks_to_next_cue", "bout_rate",
             "licks_other_spout", "last_lick_after_choice"]
UNITS = {"licks_0_2s": "licks", "bout_licks": "licks", "bout_duration": "s",
         "licks_to_next_cue": "licks", "bout_rate": "licks/s", "licks_other_spout": "licks",
         "last_lick_after_choice": "s", "bout_median_ili": "s"}


def compute():
    cache = os.path.join(OUT, "res.pkl")
    if os.path.exists(cache):
        with open(cache, "rb") as f:
            return pickle.load(f)
    log = []
    table = session_table_from_asset(DATA)
    poor = rpc.poor_fit_sessions(DATA, rpc.POOR_FIT_FALLBACK, log)
    res = rpc.run_licks(table, rpc.TABLE_DIR, ME_ROOT, rpc.ME_TRACE, None, poor, log)
    res["log"] = pd.DataFrame(res["log"], columns=["step", "N", "animals"])
    with open(cache, "wb") as f:
        pickle.dump(res, f)
    return res


def write_tables(res):
    res["log"].to_csv(f"{OUT}/counts.csv", index=False)
    for k in ("lick_sessions", "terms_sessions", "terc_sessions"):
        res[k].to_csv(f"{OUT}/{k}.csv", index=False)
    for k in ("lick_animals", "terms_animals", "terms_sites", "terc_animals"):
        res[k].reset_index().to_csv(f"{OUT}/{k}.csv", index=False)
    res["lick_summary"].to_csv(f"{OUT}/lick_summary.csv", index=False)
    res["terms_summary"].to_csv(f"{OUT}/terms_summary.csv", index=False)
    lt = res["lick_trials"]
    per_mouse = lt.groupby(["subject", "outcome"]).agg(
        sessions=("session", "nunique"), trials=("trial", "size")).unstack()
    per_mouse.columns = [f"{a}_{b}" for a, b in per_mouse.columns]
    per_mouse.to_csv(f"{OUT}/trials_per_mouse.csv")
    return per_mouse


def _style(ax):
    ax.spines[["top", "right"]].set_visible(False)


def fig_distributions(lt, path):
    """Raw: pooled per-trial distributions of each lick measure by outcome and RPE tercile."""
    meas = ["licks_0_2s", "bout_licks", "bout_duration", "licks_to_next_cue"]
    fig, axes = plt.subplots(2, len(meas), figsize=(3.6 * len(meas), 6.2))
    shades = {0: 0.35, 1: 0.65, 2: 1.0}
    for i, o in enumerate(rpc.OUTCOMES):
        g = lt[lt.outcome == o]
        for j, m in enumerate(meas):
            ax = axes[i, j]
            v = g[m].replace([np.inf, -np.inf], np.nan)
            hi = np.nanpercentile(v, 99)
            disc = m != "bout_duration"
            bins = np.arange(0.5, hi + 1.5) if disc else np.linspace(0, hi, 40)
            for b in (0, 1, 2):
                x = v[g.rpe_bin == b].dropna()
                ax.hist(x, bins=bins, density=True, histtype="step", lw=1.6,
                        color=OUT_COLOR[o], alpha=shades[b],
                        label=f"RPE tercile {b + 1} (n={len(x)}, median {np.median(x):.3g})")
            ax.set_xlabel(f"{m} ({UNITS[m]})")
            ax.set_title(f"{o}", fontsize=10)
            ax.legend(fontsize=6.5, frameon=False)
            _style(ax)
        axes[i, 0].set_ylabel("density (trials pooled)")
    fig.suptitle("Lick measures by within-session RPE tercile (1 = lowest), per outcome; "
                 f"{lt.subject.nunique()} mice, {lt.session.nunique()} sessions; 99th pct cut", fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def fig_terciles(terc, path):
    """Per-mouse mean of each lick measure in each RPE tercile, per outcome."""
    fig, axes = plt.subplots(2, len(MEAS_SHOW), figsize=(2.6 * len(MEAS_SHOW), 5.6))
    for i, o in enumerate(rpc.OUTCOMES):
        for j, m in enumerate(MEAS_SHOW):
            ax = axes[i, j]
            g = terc[(terc.outcome == o) & (terc.measure == m)].pivot(index="subject", columns="rpe_bin",
                                                                        values="value")
            for _, r in g.iterrows():
                ax.plot([1, 2, 3], r.to_numpy(), color="0.7", lw=.8)
            mu, se = g.mean(), g.sem()
            ax.errorbar([1, 2, 3], mu, se, color=OUT_COLOR[o], lw=2.2, marker="o", capsize=2)
            ax.set_xticks([1, 2, 3], ["low", "mid", "high"])
            ax.set_title(f"{m}\n{o}", fontsize=8.5)
            if j == 0:
                ax.set_ylabel(f"mouse mean (n={len(g)})")
            _style(ax)
    fig.supxlabel("RPE tercile within session and outcome", fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def fig_rho(an, summ, path):
    """Per-mouse Spearman rho and slope (with rt, trial position) of each measure on RPE."""
    meas = [m for m in rpc.LICK_MEASURES_3]
    fig, axes = plt.subplots(2, 2, figsize=(13, 7))
    for c, col in enumerate(("rho", "slope_nuis")):
        for i, o in enumerate(rpc.OUTCOMES):
            ax = axes[c, i]
            for k, m in enumerate(meas):
                v = an.xs((o, m), level=["outcome", "measure"])[col].to_numpy()
                if col == "slope_nuis":  # per-measure scale: in units of that measure's across-mouse SD
                    pass
                ax.scatter(np.full(len(v), k) + np.random.default_rng(k).uniform(-.12, .12, len(v)), v,
                           s=14, color=OUT_COLOR[o], alpha=.85)
                ax.plot([k - .25, k + .25], [np.mean(v)] * 2, color="k", lw=2)
                s = summ[(summ.outcome == o) & (summ.measure == m) & (summ.term == col)].iloc[0]
                ax.text(k, 1.02, f"{s.n_positive}/{s.n_animals}\np={s.p:.2g}", ha="center", va="bottom",
                        fontsize=6.5, transform=ax.get_xaxis_transform())
            ax.axhline(0, color="k", lw=.6)
            ax.set_xticks(range(len(meas)), meas, rotation=30, ha="right", fontsize=8)
            ax.set_title(f"{o}: {'Spearman ρ(RPE, measure)' if col == 'rho' else 'slope (measure per unit RPE), + rt, trial position'}",
                         fontsize=9, pad=22)
            _style(ax)
        axes[c, 0].set_ylabel("session mean per mouse" + ("" if col == "rho" else " (measure units)"))
    axes[1, 0].set_yscale("symlog", linthresh=1)
    axes[1, 1].set_yscale("symlog", linthresh=1)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def fig_slopes(summ, sess, path):
    """RPE slope per window and lick covariate set, mean +- SEM over mice."""
    regs = [r for r in REGIONS if (summ.region == r).any()]
    sets = list(rpc.LICK_COVSETS)
    fig, axes = plt.subplots(len(regs), 2, figsize=(13, 2.9 * len(regs)), squeeze=False, sharex=True)
    for a, reg in enumerate(regs):
        for b, o in enumerate(rpc.OUTCOMES):
            ax = axes[a, b]
            for w_i, w in enumerate(rpc.WINDOW_SETS):
                for s_i, s in enumerate(sets):
                    r = summ[(summ.region == reg) & (summ.outcome == o) & (summ.window == w) &
                             (summ.term == f"rpe_{s}")]
                    if r.empty:
                        continue
                    r = r.iloc[0]
                    x = w_i + (s_i - 2) * 0.14
                    ax.errorbar(x, r["mean"], r["sem"], color=SET_COLOR[s], marker="o", ms=4, lw=1.2,
                                label=s if w_i == 0 else None)
                    if s == "none":
                        ax.text(w_i, 1.0, f"{r.n_positive}/{r.n_animals}", ha="center", va="bottom",
                                fontsize=7, transform=ax.get_xaxis_transform())
            ax.axhline(0, color="k", lw=.6)
            g = sess[(sess.region == reg) & (sess.outcome == o) & (sess.window == "full_0_2")]
            ax.set_title(f"{rpc.REGION_LABEL[reg]}, {o} trials  ({g.subject.nunique()} mice, "
                         f"{g.site.nunique()} sites, {g.session.nunique()} sessions)", fontsize=9, pad=14)
            ax.set_ylabel("RPE slope\n(z or ME per unit RPE)", fontsize=8)
            _style(ax)
    for ax in axes[-1]:
        ax.set_xticks(range(len(rpc.WINDOW_SETS)), [rpc.WINDOW_LABEL[w] for w in rpc.WINDOW_SETS], fontsize=8)
    fig.suptitle("Within-outcome RPE slope (+ rt, trial position) without and with lick covariates; "
                 "mean ± SEM over mice; numbers = mice positive (no covariates)", fontsize=10)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    h, lab = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, [f"lick covariates: {s}  {rpc.LICK_COVSETS[s]}" if s != "none" else "no lick covariates"
                   for s in lab], loc="lower center", ncol=3, fontsize=7, frameon=False)
    fig.savefig(path, dpi=130)
    plt.close(fig)


def fig_paired(animals, path, sets=("none", "count+bout", "all"), windows=("rachel_0.33_1", "full_0_2")):
    """Per mouse: the RPE slope without and with lick covariates (two windows)."""
    regs = [r for r in REGIONS if r in animals.index.get_level_values("region")]
    fig, axes = plt.subplots(2 * len(windows), len(regs), figsize=(3.2 * len(regs), 2.6 * 2 * len(windows)),
                             squeeze=False)
    for wi, w in enumerate(windows):
        for oi, o in enumerate(rpc.OUTCOMES):
            row = wi * 2 + oi
            for j, reg in enumerate(regs):
                ax = axes[row, j]
                try:
                    g = animals.xs((reg, o, w), level=["region", "outcome", "window"])
                except KeyError:
                    ax.set_visible(False)
                    continue
                v = g[[f"rpe_{s}" for s in sets]].to_numpy()
                for r in v:
                    ax.plot(range(len(sets)), r, color="0.65", lw=.8, marker="o", ms=2.5)
                ax.plot(range(len(sets)), np.nanmean(v, 0), color=OUT_COLOR[o], lw=2.5, marker="o")
                ax.axhline(0, color="k", lw=.6)
                ax.set_xticks(range(len(sets)), sets, fontsize=7.5)
                ax.set_title(f"{rpc.REGION_LABEL[reg]}, {o}\n{w} (n={len(g)} mice)", fontsize=8)
                _style(ax)
            axes[row, 0].set_ylabel("RPE slope")
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def fig_lick_beta(animals, summ, path):
    """Per mouse: each signal's slope on licks_0_2s within outcome (+ rt, trial position)."""
    regs = [r for r in REGIONS if r in animals.index.get_level_values("region")]
    fig, axes = plt.subplots(1, len(regs), figsize=(3.6 * len(regs), 3.6), squeeze=False)
    for j, reg in enumerate(regs):
        ax = axes[0, j]
        for oi, o in enumerate(rpc.OUTCOMES):
            for wi, w in enumerate(rpc.WINDOW_SETS):
                v = animals.xs((reg, o, w), level=["region", "outcome", "window"])["lick_beta"].to_numpy()
                x = wi + (oi - .5) * .32
                ax.scatter(np.full(len(v), x) + np.random.default_rng(wi).uniform(-.06, .06, len(v)), v,
                           s=7, color=OUT_COLOR[o], alpha=.7)
                ax.plot([x - .12, x + .12], [v.mean()] * 2, color="k", lw=1.8)
                s = summ[(summ.region == reg) & (summ.outcome == o) & (summ.window == w) &
                         (summ.term == "lick_beta")].iloc[0]
                ax.text(x, 1.0 + .06 * oi, f"{s.n_positive}/{s.n_animals}", ha="center", fontsize=5.5,
                        color=OUT_COLOR[o], transform=ax.get_xaxis_transform())
        ax.axhline(0, color="k", lw=.6)
        ax.set_xticks(range(len(rpc.WINDOW_SETS)), [rpc.WINDOW_LABEL[w] for w in rpc.WINDOW_SETS], fontsize=6.5)
        ax.set_title(f"{rpc.REGION_LABEL[reg]}", fontsize=9, pad=18)
        _style(ax)
    axes[0, 0].set_ylabel("slope on licks_0_2s (per lick)\norange rewarded, grey unrewarded")
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def main():
    res = compute()
    per_mouse = write_tables(res)
    pd.set_option("display.width", 250)
    pd.set_option("display.max_colwidth", 110)
    print(res["log"].to_string(index=False))
    print(per_mouse.to_string())
    fmt = lambda v: f"{v:.3g}"  # noqa: E731
    print(res["lick_summary"].to_string(index=False, float_format=fmt))
    ts = res["terms_summary"]
    print(ts[ts.term.isin(["rpe_none", "rpe_count", "rpe_bout", "rpe_count+bout", "rpe_all",
                           "chg_count+bout", "chg_all"])].to_string(index=False, float_format=fmt))
    fig_distributions(res["lick_trials"], f"{OUT}/f1_lick_distributions_by_rpe.png")
    fig_terciles(res["terc_animals"], f"{OUT}/f2_lick_measures_by_rpe_tercile.png")
    fig_rho(res["lick_animals"], res["lick_summary"], f"{OUT}/f3_lick_rpe_per_mouse.png")
    fig_slopes(res["terms_summary"], res["terms_sessions"], f"{OUT}/f4_rpe_slope_with_licks.png")
    fig_paired(res["terms_animals"], f"{OUT}/f5_rpe_slope_with_licks_per_mouse.png")
    fig_lick_beta(res["terms_animals"], ts, f"{OUT}/f6_signal_slope_on_licks.png")
    print(ts[ts.term == "lick_beta"].to_string(index=False, float_format=fmt))


if __name__ == "__main__":
    main()
