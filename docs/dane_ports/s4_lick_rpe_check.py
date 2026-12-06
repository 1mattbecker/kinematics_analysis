"""S-4, step 2: quick check of licks against RPE within outcome.

Question (Matt, 2026-12-06): is the RPE term of the outcome response, NE's in particular, tied to
lick count and bout length? Two parts, both within one outcome so drinking itself cannot drive them:

(a) Do the lick measures follow RPE within rewarded trials, and within unrewarded trials?
    Spearman per session and outcome, then mean per animal.
(b) RPE slope of DA, NE and ME in the early / late / full windows, within outcome, without and with
    lick covariates (licks in 0-2 s, first-bout duration; z-scored within session and outcome).
    OLS per site-session and outcome -> site -> animal.

Same sessions, trials and lick measures as step 1 (``s4_raw_look.py``). Signal: our z-scored dF/F
(``rec["z"]``); ME on the floor_sd scale. Window values are cut at the next go cue.
Session x outcome cells with fewer than MIN_TRIALS trials are skipped (counted in the log).

Run from ``code/dane``:  python ../../docs/dane_ports/s4_lick_rpe_check.py OUT_DIR [N_JOBS]
"""
import os
import sys
import warnings
from concurrent.futures import ProcessPoolExecutor

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, os.getcwd())
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import s4_raw_look as raw  # noqa: E402  (trial filter, lick measures, loading constants)
from shared import config as cfg  # noqa: E402
from shared import fip_sessions as fsn  # noqa: E402
from shared.motion_energy import me_sessions  # noqa: E402
from shared.selection import session_table_from_asset  # noqa: E402
from analysis.task_regression import select_sites  # noqa: E402  exploration script only

warnings.filterwarnings("ignore")
OUT = sys.argv[1] if len(sys.argv) > 1 else "/root/capsule/scratch/dane/s4/lick_rpe"
N_JOBS = int(sys.argv[2]) if len(sys.argv) > 2 else 6
WINDOWS = {"early 0–0.5": (0.0, 0.5), "late 0.5–2": (0.5, 2.0), "full 0–2": (0.0, 2.0)}
LICK_X = ["licks_0_2s", "bout_licks", "bout_duration", "licks_to_next_cue", "bout_rate"]
COVARS = ["licks_0_2s", "bout_duration"]
MIN_TRIALS = 20
REGIONS = ["PL", "latNAcc", "medNAcc", "ME"]
LABEL = {"PL": "NE", "latNAcc": "DA lat NAc", "medNAcc": "DA med NAc", "ME": "ME"}
os.makedirs(OUT, exist_ok=True)


def window_means(x, t0, fs, times, stops):
    """trials x windows: mean of ``x`` in each window after ``times``, cut at ``stops``."""
    out = {}
    m = raw.peri(np.asarray(x, float), t0, fs, times, stops)
    for name, (a, b) in WINDOWS.items():
        sel = (raw.LAGS >= a - 1e-9) & (raw.LAGS < b - 1e-9)
        out[name] = np.nanmean(m[:, sel], axis=1)
    return out


def one_session(args):
    rec, chans = args
    tr, _ = raw.trial_filter(rec["trials"])
    le = rec["lick_events"].sort_values("timestamps")
    lm = raw.lick_measures(tr, le["timestamps"].to_numpy(), le["event"].to_numpy())
    lm["RPE_earned"] = tr["RPE_earned"].to_numpy(float)
    lm["Q_chosen"] = tr["Q_chosen"].to_numpy(float)
    times = tr["reward_outcome_time_in_session"].to_numpy(float)
    stops = tr["next_cue"].to_numpy(float)
    sigs = {ch: rec["z"][ch] for ch in chans}
    sigs["ME"] = rec["me"]
    rows = []
    for name, x in sigs.items():
        wm = window_means(x, rec["t0"], rec["fs"], times, stops)
        d = lm.copy()
        d["signal"] = name
        for w, v in wm.items():
            d[w] = v
        rows.append(d)
    out = pd.concat(rows, ignore_index=True)
    out.insert(0, "subject", rec["subject_id"])
    out.insert(1, "ses_idx", rec["ses_idx"])
    return out


def ols_slope(y, X):
    """Coefficient of the first column of X (with intercept)."""
    A = np.column_stack([np.ones(len(y)), X])
    return np.linalg.lstsq(A, y, rcond=None)[0][1]


def zs(v):
    s = np.nanstd(v)
    return (v - np.nanmean(v)) / s if s > 0 else v * 0.0


def part_a(lm, log):
    """Spearman of each lick measure with RPE within session x outcome."""
    rows, skipped = [], 0
    for (subj, ses, rew), g in lm.groupby(["subject", "ses_idx", "rewarded"]):
        if len(g) < MIN_TRIALS:
            skipped += 1
            continue
        for m in LICK_X + ["rt"]:
            ok = g[[m, "RPE_earned"]].notna().all(1)
            if ok.sum() < MIN_TRIALS or g.loc[ok, m].nunique() < 2:
                continue
            r = stats.spearmanr(g.loc[ok, "RPE_earned"], g.loc[ok, m]).correlation
            rows.append(dict(subject=subj, ses_idx=ses, outcome="rewarded" if rew else "unrewarded",
                             measure=m, rho=r, n=int(ok.sum())))
    log.append(("(a) session x outcome cells skipped (< %d trials)" % MIN_TRIALS, skipped, np.nan))
    ses = pd.DataFrame(rows)
    an = ses.groupby(["outcome", "measure", "subject"])["rho"].mean().reset_index()
    summ = []
    for (o, m), g in an.groupby(["outcome", "measure"]):
        p = stats.wilcoxon(g.rho).pvalue if len(g) > 5 else np.nan
        summ.append(dict(outcome=o, measure=m, n_animals=len(g), mean_rho=g.rho.mean(),
                         animals_positive=int((g.rho > 0).sum()), wilcoxon_p=p))
    return ses, an, pd.DataFrame(summ)


def part_b(tab, log):
    """RPE slope of each window value within outcome, without and with lick covariates."""
    rows, skipped = [], 0
    for (subj, ses, sig, rew), g in tab.groupby(["subject", "ses_idx", "signal", "rewarded"]):
        g = g.dropna(subset=["RPE_earned"] + COVARS)
        if len(g) < MIN_TRIALS:
            skipped += 1
            continue
        C = np.column_stack([zs(g[c].to_numpy(float)) for c in COVARS])
        for w in WINDOWS:
            ok = np.isfinite(g[w].to_numpy(float))
            if ok.sum() < MIN_TRIALS:
                continue
            y, x = g[w].to_numpy(float)[ok], g["RPE_earned"].to_numpy(float)[ok]
            rows.append(dict(subject=subj, ses_idx=ses, signal=sig,
                             outcome="rewarded" if rew else "unrewarded", window=w, n=int(ok.sum()),
                             slope=ols_slope(y, x[:, None]),
                             slope_licks=ols_slope(y, np.column_stack([x, C[ok]]))))
    log.append(("(b) site-session x outcome cells skipped (< %d trials)" % MIN_TRIALS, skipped, np.nan))
    ses = pd.DataFrame(rows)
    ses["region"] = ses.signal.map(lambda s: "ME" if s == "ME" else cfg.region_of(s))
    site = ses.groupby(["region", "outcome", "window", "subject", "signal"])[["slope", "slope_licks"]].mean()
    an = site.groupby(level=[0, 1, 2, 3]).mean().reset_index()
    summ = []
    for (reg, o, w), g in an.groupby(["region", "outcome", "window"]):
        def p(v):
            return stats.wilcoxon(v).pvalue if len(v) > 5 else np.nan
        summ.append(dict(region=reg, outcome=o, window=w, n_animals=len(g),
                         slope=g.slope.mean(), p_slope=p(g.slope),
                         slope_with_licks=g.slope_licks.mean(), p_with_licks=p(g.slope_licks),
                         ratio=g.slope_licks.mean() / g.slope.mean(),
                         p_change=p(g.slope_licks - g.slope)))
    return ses, an, pd.DataFrame(summ)


def fig_a(an, path):
    meas = LICK_X + ["rt"]
    fig, axes = plt.subplots(1, 2, figsize=(12, 3.8), sharey=True)
    for ax, o in zip(axes, ("rewarded", "unrewarded")):
        for i, m in enumerate(meas):
            v = an[(an.outcome == o) & (an.measure == m)].rho.to_numpy()
            ax.scatter(np.full(len(v), i) + np.random.default_rng(i).uniform(-.12, .12, len(v)), v,
                       s=14, color=raw.COND_COLOR[o], alpha=.8)
            ax.plot([i - .25, i + .25], [v.mean()] * 2, color="k", lw=2)
        ax.axhline(0, color="k", lw=.6)
        ax.set_xticks(range(len(meas)), meas, rotation=30, ha="right")
        ax.set_title(f"{o} trials: Spearman(RPE, lick measure), one dot per mouse")
    axes[0].set_ylabel("ρ (session mean per mouse)")
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def fig_b(an, path):
    regs = [r for r in REGIONS if (an.region == r).any()]
    fig, axes = plt.subplots(2, len(regs), figsize=(3.4 * len(regs), 6.4), squeeze=False)
    for j, reg in enumerate(regs):
        for i, o in enumerate(("rewarded", "unrewarded")):
            ax = axes[i, j]
            for k, w in enumerate(WINDOWS):
                g = an[(an.region == reg) & (an.outcome == o) & (an.window == w)]
                for _, r in g.iterrows():
                    ax.plot([k - .15, k + .15], [r.slope, r.slope_licks], color="0.6", lw=.7)
                ax.plot([k - .15, k + .15], [g.slope.mean(), g.slope_licks.mean()], color=raw.COND_COLOR[o],
                        lw=2.5, marker="o")
            ax.axhline(0, color="k", lw=.6)
            ax.set_xticks(range(len(WINDOWS)), [w.split()[0] for w in WINDOWS])
            ax.set_title(f"{LABEL[reg]}, {o}", fontsize=10)
            if j == 0:
                ax.set_ylabel("RPE slope (z or ME per unit RPE)\nleft: alone · right: + licks")
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def main():
    log = []
    table = session_table_from_asset(raw.DATA)
    me_ok = me_sessions(raw.ME_ROOT, "BottomCamera")
    sites, load_rows, chans = select_sites(table, me_ok, log=log)
    recs = fsn.load_sessions(load_rows, [raw.DATA], fs=raw.FS, window="stored", me_root=raw.ME_ROOT,
                             camera="BottomCamera", me_norm="floor_sd", onset_fs=None,
                             trial_cols=raw.TRIAL_COLS, verbose=False)
    recs = [r for r in recs if r["me_status"] == "ok"]
    log.append(("sessions used (with ME)", len(recs), len({r["subject_id"] for r in recs})))
    with ProcessPoolExecutor(N_JOBS) as ex:
        tab = pd.concat(list(ex.map(one_session, [(r, chans[r["ses_idx"]]) for r in recs])), ignore_index=True)
    lm = tab[tab.signal == "ME"].drop(columns=list(WINDOWS) + ["signal"])
    log.append(("trials kept", len(lm), lm.subject.nunique()))
    log.append(("  trials without RPE_earned", int(lm.RPE_earned.isna().sum()), np.nan))
    tab.to_parquet(f"{OUT}/trial_windows_licks.parquet")
    a_ses, a_an, a_sum = part_a(lm, log)
    b_ses, b_an, b_sum = part_b(tab, log)
    for nm, d in dict(a_sessions=a_ses, a_animals=a_an, a_summary=a_sum,
                      b_sessions=b_ses, b_animals=b_an, b_summary=b_sum).items():
        d.to_csv(f"{OUT}/{nm}.csv", index=False)
    log = pd.DataFrame(log, columns=["step", "N", "animals"])
    log.to_csv(f"{OUT}/counts.csv", index=False)
    pd.set_option("display.width", 220)
    print(log.to_string(index=False))
    print(a_sum.to_string(index=False, float_format=lambda v: f"{v:.3g}"))
    print(b_sum.to_string(index=False, float_format=lambda v: f"{v:.3g}"))
    fig_a(a_an, f"{OUT}/licks_vs_rpe.png")
    fig_b(b_an, f"{OUT}/rpe_slope_with_licks.png")


if __name__ == "__main__":
    main()
