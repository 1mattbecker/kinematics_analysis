"""M-7 step 3b: step 3a rerun on the S-4 version-2 table (Matt, 2026-12-09).

(a) the lick measures after the 40 ms refractory filter (both spouts, choice licks kept);
(b) the licks inside each window as that window's lick covariate (``win_count``), next to step
3a's licks in 0-2 s for every window (``count``).

Same selection and model as step 3a (``analysis.rpe_coding.run_licks``, now with
``window_counts=True`` on ``trial_table.TABLE_DIR_V2``). Step 3a's results are read from its
cache (``scratch/dane/m7/step3/res.pkl``; rebuilt with the step 3a driver if missing).

Run from ``code/dane``:  python ../../docs/dane_ports/m7_step3b_licks.py [OUT_DIR]
"""
import importlib.util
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
from shared import trial_table as tt  # noqa: E402
from shared.selection import session_table_from_asset  # noqa: E402

warnings.filterwarnings("ignore")
OUT = sys.argv[1] if len(sys.argv) > 1 else "/root/capsule/scratch/dane/m7/step3b"
OUT_3A = "/root/capsule/scratch/dane/m7/step3"
DATA = "/root/capsule/data/DANE_bilateral"
ME_ROOT = "/root/capsule/data/fip_motion_energy_aligned"
os.makedirs(OUT, exist_ok=True)
REGIONS = ["PL", "latNAcc", "ME", "medNAcc"]

# step 3a's figure functions, pointed at this OUT
_spec = importlib.util.spec_from_file_location(
    "m7_step3_licks_raw", os.path.join(os.path.dirname(os.path.abspath(__file__)), "m7_step3_licks_raw.py"))
_argv, sys.argv = sys.argv, [sys.argv[0], OUT]
s3a = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(s3a)
sys.argv = _argv


def compute(path, table_dir, window_counts):
    if os.path.exists(path):
        with open(path, "rb") as f:
            return pickle.load(f)
    log = []
    table = session_table_from_asset(DATA)
    poor = rpc.poor_fit_sessions(DATA, rpc.POOR_FIT_FALLBACK, log)
    res = rpc.run_licks(table, table_dir, ME_ROOT, rpc.ME_TRACE, None, poor, log, window_counts=window_counts)
    res["log"] = pd.DataFrame(res["log"], columns=["step", "N", "animals"])
    with open(path, "wb") as f:
        pickle.dump(res, f)
    return res


def cell(s, term):
    r = s[s.term == term]
    if r.empty:
        return "", np.nan, np.nan, np.nan
    r = r.iloc[0]
    return f"{r['mean']:.2f} ({int(r.n_positive)}/{int(r.n_animals)}, {r.p:.2g})", r["mean"], r.n_positive, r.p


def comparison(s_a, s_b):
    rows = []
    for reg in REGIONS:
        for o in rpc.OUTCOMES:
            for w in rpc.WINDOW_SETS:
                a = s_a[(s_a.region == reg) & (s_a.outcome == o) & (s_a.window == w)]
                b = s_b[(s_b.region == reg) & (s_b.outcome == o) & (s_b.window == w)]
                if a.empty and b.empty:
                    continue
                r = dict(region=reg, outcome=o, window=w)
                for lab, s, term in (("3a none", a, "rpe_none"), ("3a +count 0-2", a, "rpe_count"),
                                     ("3b none", b, "rpe_none"), ("3b +count 0-2", b, "rpe_count"),
                                     ("3b +window count", b, "rpe_win_count"),
                                     ("3b slope on window count", b, "lick_beta_win")):
                    txt, m, npos, p = cell(s, term)
                    r[lab] = txt
                    r[f"{lab}|mean"], r[f"{lab}|npos"], r[f"{lab}|p"] = m, npos, p
                rows.append(r)
    return pd.DataFrame(rows)


def fig_compare(s_a, s_b, path):
    """RPE slope per window: 3a none / +count 0-2, 3b none / +count 0-2 / +window count."""
    regs = [r for r in REGIONS if (s_b.region == r).any()]
    sets = (("3a, no licks", s_a, "rpe_none", "0.6", "o"), ("3a, + licks 0-2 s", s_a, "rpe_count", "#56B4E9", "o"),
            ("3b, no licks", s_b, "rpe_none", "k", "s"), ("3b, + licks 0-2 s", s_b, "rpe_count", "#0072B2", "s"),
            ("3b, + licks in the window", s_b, "rpe_win_count", "#D55E00", "D"))
    fig, axes = plt.subplots(len(regs), 2, figsize=(13, 2.9 * len(regs)), squeeze=False, sharex=True)
    for a, reg in enumerate(regs):
        for b, o in enumerate(rpc.OUTCOMES):
            ax = axes[a, b]
            for w_i, w in enumerate(rpc.WINDOW_SETS):
                for k, (lab, s, term, col, mk) in enumerate(sets):
                    r = s[(s.region == reg) & (s.outcome == o) & (s.window == w) & (s.term == term)]
                    if r.empty:
                        continue
                    r = r.iloc[0]
                    ax.errorbar(w_i + (k - 2) * 0.13, r["mean"], r["sem"], color=col, marker=mk, ms=4, lw=1.2,
                                label=lab if w_i == 0 else None)
                    if term == "rpe_win_count":
                        ax.text(w_i + (k - 2) * 0.13, 1.0, f"{int(r.n_positive)}/{int(r.n_animals)}", ha="center",
                                va="bottom", fontsize=6.5, color=col, transform=ax.get_xaxis_transform())
            ax.axhline(0, color="k", lw=.6)
            ax.set_title(f"{rpc.REGION_LABEL[reg]}, {o} trials", fontsize=9, pad=12)
            ax.set_ylabel("RPE slope", fontsize=8)
            s3a._style(ax)
    for ax in axes[-1]:
        ax.set_xticks(range(len(rpc.WINDOW_SETS)), [rpc.WINDOW_LABEL[w] for w in rpc.WINDOW_SETS], fontsize=8)
    h, lab = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, lab, loc="lower center", ncol=5, fontsize=7.5, frameon=False)
    fig.suptitle("Within-outcome RPE slope (+ rt, trial position), mean ± SEM over mice: step 3a (unfiltered licks) "
                 "vs 3b (40 ms refractory); numbers = mice positive with the window's own lick count", fontsize=9.5)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(path, dpi=130)
    plt.close(fig)


def fig_paired_win(animals, path, windows=("early_0_0.5", "rachel_0.33_1", "full_0_2")):
    """Per mouse: RPE slope none -> + licks 0-2 s -> + licks in the window (3b)."""
    sets = ("none", "count", "win_count")
    regs = [r for r in REGIONS if r in animals.index.get_level_values("region") and r != "medNAcc"]
    fig, axes = plt.subplots(2 * len(windows), len(regs), figsize=(3.2 * len(regs), 2.4 * 2 * len(windows)),
                             squeeze=False)
    for wi, w in enumerate(windows):
        for oi, o in enumerate(rpc.OUTCOMES):
            for j, reg in enumerate(regs):
                ax = axes[wi * 2 + oi, j]
                g = animals.xs((reg, o, w), level=["region", "outcome", "window"])
                v = g[[f"rpe_{s}" for s in sets]].to_numpy()
                for r in v:
                    ax.plot(range(3), r, color="0.65", lw=.8, marker="o", ms=2.5)
                ax.plot(range(3), np.nanmean(v, 0), color=rpc.OUT_COLOR[o], lw=2.5, marker="o")
                ax.axhline(0, color="k", lw=.6)
                ax.set_xticks(range(3), ["none", "licks 0-2 s", "licks in window"], fontsize=7)
                ax.set_title(f"{rpc.REGION_LABEL[reg]}, {o}\n{w} (n={len(g)} mice)", fontsize=8)
                s3a._style(ax)
            axes[wi * 2 + oi, 0].set_ylabel("RPE slope")
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def main():
    pd.set_option("display.width", 260)
    pd.set_option("display.max_colwidth", 120)
    pd.set_option("display.max_rows", 500)
    res_a = compute(f"{OUT_3A}/res.pkl", tt.TABLE_DIR_V1, False)
    res_b = compute(f"{OUT}/res.pkl", tt.TABLE_DIR_V2, True)
    s_a, s_b = res_a["terms_summary"], res_b["terms_summary"]
    s3a.OUT = OUT
    s3a.write_tables(res_b)
    print(res_b["log"].to_string(index=False))
    # n: 3a vs 3b log, side by side
    la, lb = res_a["log"].set_index("step"), res_b["log"].set_index("step")
    nlog = la[["N", "animals"]].join(lb[["N", "animals"]], how="outer", lsuffix="_3a", rsuffix="_3b")
    nlog.to_csv(f"{OUT}/counts_3a_vs_3b.csv")
    diff = nlog[(nlog.N_3a != nlog.N_3b) & ~(nlog.N_3a.isna() & nlog.N_3b.isna())]
    print("log rows that differ between 3a and 3b:\n", diff.to_string())

    # (i) lick measures vs RPE, 3a vs 3b
    la_, lb_ = res_a["lick_summary"], res_b["lick_summary"]
    li = la_.merge(lb_, on=["outcome", "measure", "term"], suffixes=("_3a", "_3b"))
    li.to_csv(f"{OUT}/lick_summary_3a_vs_3b.csv", index=False)
    show = li[li.term.isin(["rho", "slope_nuis"])][
        ["outcome", "measure", "term", "mean_3a", "n_positive_3a", "p_3a", "mean_3b", "n_positive_3b", "p_3b"]]
    print(show.to_string(index=False, float_format=lambda v: f"{v:.3g}"))

    # (ii) comparison table
    cmp_ = comparison(s_a, s_b)
    cmp_.to_csv(f"{OUT}/rpe_slope_3a_vs_3b.csv", index=False)
    print(cmp_[[c for c in cmp_.columns if "|" not in c]].to_string(index=False))
    ts = s_b
    print(ts[ts.term.isin(["chg_win_count", "chg_count", "lick_beta", "lick_beta_win"])].to_string(
        index=False, float_format=lambda v: f"{v:.3g}"))

    # figures: 3a's set on the 3b result, then the comparison
    s3a.fig_distributions(res_b["lick_trials"], f"{OUT}/f1_lick_distributions_by_rpe.png")
    s3a.fig_terciles(res_b["terc_animals"], f"{OUT}/f2_lick_measures_by_rpe_tercile.png")
    s3a.fig_rho(res_b["lick_animals"], res_b["lick_summary"], f"{OUT}/f3_lick_rpe_per_mouse.png")
    fig_compare(s_a, s_b, f"{OUT}/f4_rpe_slope_3a_vs_3b.png")
    fig_paired_win(res_b["terms_animals"], f"{OUT}/f5_rpe_slope_window_count_per_mouse.png")
    s3a.fig_lick_beta(res_b["terms_animals"], ts, f"{OUT}/f6_signal_slope_on_licks.png")


if __name__ == "__main__":
    main()
