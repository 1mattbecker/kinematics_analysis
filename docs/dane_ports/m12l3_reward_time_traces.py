"""M-12 leftovers 3, traces: the outcome-aligned DA and NE trace by time since the last earned reward.

The figure behind ``m12l3_response_by_reward_time.py``'s slopes. Rows: that script's ``rows.parquet`` (same
filters). Per session the z-scored signal is cut around each trial's outcome (``trial_table.peri``: -2..4 s, NaN
from the next go cue on), raw and minus the trial's held-out model tail at the ``data_A`` window (one number per
trial, so it shifts the trace without changing its shape).

Groups: gap = time since the last earned reward (``GAPS``), by current outcome; also within the lowest Q_chosen
tercile (the only tercile that spans every gap). Mouse mean per group (pooled site-trials, >= MIN_N), then
mean +- SEM over mice; longest - shortest gap as a paired difference over mice.

Outputs ``scratch/dane/m12/leftovers3/response_by_reward_time/`` (``traces_*.png``, ``traces_per_mouse.pkl``).
Run: python docs/dane_ports/m12l3_reward_time_traces.py [N_JOBS]
"""
from __future__ import annotations

import os
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

sys.path.insert(0, "/root/capsule/code/dane")
from shared import fip_sessions as fsn  # noqa: E402
from shared import trial_table as tt  # noqa: E402
from shared.selection import session_table_from_asset  # noqa: E402

OUT = "/root/capsule/scratch/dane/m12/leftovers3/response_by_reward_time"
REGIONS = {"latNAcc": "DA (lateral NAc)", "PL": "NE (PL)"}
GAPS = [4.5, 8.5, 21, 44, 600]
GLAB = ["4.5–8.5 s", "8.5–21 s", "21–44 s", "> 44 s"]
GCOL = plt.cm.viridis(np.linspace(0, 0.9, 4))
MIN_N = 30
LAGS = tt.LAGS
SHOW = (LAGS >= -1.0) & (LAGS <= 3.0)
plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False, "savefig.dpi": 150})


def one_session(args):
    """Sums and counts of traces per (site, cur, gap, qt, kind) for one session."""
    sel, rows = args
    rec = fsn.load_sessions(sel, [tt.DATA_DIR], fs=tt.FS, window="stored", me_root=None, camera="BottomCamera",
                            me_norm=tt.ME_NORM, onset_fs=None, trial_cols=tt.TRIAL_COLS, verbose=False)[0]
    t = tt.trial_flags(rec["trials"]).set_index("trial")
    out = []
    for sig, r in rows.groupby("signal"):
        x = np.asarray(rec["z"][sig], float)
        tr = t.loc[r.trial.to_numpy()]
        m = tt.peri(x, rec["t0"], rec["fs"], tr.outcome.to_numpy(), tr.next_cue.to_numpy())
        mt = m - r.tail_data_A.to_numpy()[:, None]
        for (cur, gap, qt), ix in r.groupby(["cur", "gap", "qt"], dropna=False).indices.items():
            for kind, M in (("raw", m), ("tc", mt)):
                out.append(dict(subject=r.subject.iloc[0], region=r.region.iloc[0], cur=cur, gap=gap, qt=qt,
                                kind=kind, s=np.nansum(M[ix], 0), n=np.isfinite(M[ix]).sum(0), trials=len(ix)))
    return out


def mouse_traces(A, extra=()):
    """Mouse mean trace per group from the pooled sums."""
    keys = ["region", "kind", "cur", "gap", "subject"]
    rows = []
    for k, g in A.groupby(keys):
        n = np.sum(np.stack(g.n), 0)
        if g.trials.sum() < MIN_N:
            continue
        with np.errstate(invalid="ignore"):
            rows.append(dict(zip(keys, k), trace=np.sum(np.stack(g.s), 0) / np.where(n > 0, n, np.nan),
                             trials=int(g.trials.sum())))
    return pd.DataFrame(rows)


def msem(M):
    M = np.stack(M)
    return np.nanmean(M, 0), np.nanstd(M, 0, ddof=1) / np.sqrt(np.isfinite(M).sum(0))


def figure(Mt, kind, title, path):
    fig, ax = plt.subplots(2, 4, figsize=(14.5, 5.6))
    for i, reg in enumerate(REGIONS):
        x = Mt[(Mt.region == reg) & (Mt.kind == kind)]
        for j, cur in enumerate("RU"):
            a = ax[i, j]
            for g in range(4):
                y = x[(x.cur == cur) & (x.gap == g)]
                if len(y) < 5:
                    continue
                mu, se = msem(y.trace)
                a.fill_between(LAGS[SHOW], (mu - se)[SHOW], (mu + se)[SHOW], color=GCOL[g], alpha=0.2, lw=0)
                a.plot(LAGS[SHOW], mu[SHOW], color=GCOL[g], lw=1.2,
                       label=f"{GLAB[g]} ({y.trials.sum():,} site-trials, {len(y)} mice)")
            a.axvline(0, color="0.6", lw=0.5)
            a.set_title(f"{REGIONS[reg]}: {'rewarded' if cur == 'R' else 'unrewarded'}")
            a.set_ylabel("z")
            a.legend(frameon=False, fontsize=5.5, title="time since the last earned reward", title_fontsize=5.5)
        # zoom on the unrewarded dip / response, and the paired long - short difference
        a = ax[i, 2]
        for g in range(4):
            y = x[(x.cur == "U") & (x.gap == g)]
            mu, se = msem(y.trace)
            a.fill_between(LAGS[SHOW], (mu - se)[SHOW], (mu + se)[SHOW], color=GCOL[g], alpha=0.2, lw=0)
            a.plot(LAGS[SHOW], mu[SHOW], color=GCOL[g], lw=1.2)
        a.axvline(0, color="0.6", lw=0.5)
        a.set_xlim(0, 3)
        z = np.concatenate([msem(x[(x.cur == "U") & (x.gap == g)].trace)[0][(LAGS >= 0.25) & (LAGS <= 3)]
                            for g in range(4)])
        a.set_ylim(np.nanmin(z) - 0.1, np.nanmax(z) + 0.1)
        a.set_title(f"{REGIONS[reg]}: unrewarded, zoomed")
        a.set_ylabel("z")
        a = ax[i, 3]
        for cur, col in (("R", "#E69F00"), ("U", "#666666")):
            w = x[x.cur == cur].pivot(index="subject", columns="gap", values="trace").dropna(subset=[0, 3])
            mu, se = msem([b - c for b, c in zip(w[3], w[0])])
            a.fill_between(LAGS[SHOW], (mu - se)[SHOW], (mu + se)[SHOW], color=col, alpha=0.25, lw=0)
            a.plot(LAGS[SHOW], mu[SHOW], color=col, lw=1.2,
                   label=f"{'rewarded' if cur == 'R' else 'unrewarded'} ({len(w)} mice)")
        a.axhline(0, color="0.6", lw=0.5)
        a.axvline(0, color="0.6", lw=0.5)
        a.set_title("> 44 s minus 4.5–8.5 s (paired over mice)")
        a.set_ylabel("difference (z)")
        a.legend(frameon=False, fontsize=6)
    for a in ax[1]:
        a.set_xlabel("time from the outcome (s)")
    fig.suptitle(title, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def main(n_jobs=8):
    if os.path.exists(f"{OUT}/traces_per_mouse.pkl") and "--redraw" in sys.argv:
        d = pd.read_pickle(f"{OUT}/traces_per_mouse.pkl")
        return draw(d["all"], d["low_q"])
    R = pd.read_parquet(f"{OUT}/rows.parquet",
                        columns=["subject", "ses_idx", "trial", "signal", "region", "cur", "s_lastR", "qt",
                                 "tail_data_A"])
    R["gap"] = pd.cut(R.s_lastR, GAPS, labels=False, include_lowest=True)
    print("site-trials in rows.parquet:", len(R), "| beyond 600 s (dropped):", int(R.gap.isna().sum()))
    R = R.dropna(subset=["gap"])
    R["gap"] = R.gap.astype(int)
    print(R.groupby(["region", "cur", "gap"]).size().unstack().to_string())
    table = session_table_from_asset(tt.DATA_DIR)
    table = table[table.ses_idx.isin(set(R.ses_idx))]
    by = dict(tuple(R.groupby("ses_idx")))
    jobs = [(g[["ses_idx", "subject_id", "channel"]], by[s]) for s, g in table.groupby("ses_idx")]
    with ProcessPoolExecutor(n_jobs) as ex:
        A = pd.DataFrame([x for r in ex.map(one_session, jobs, chunksize=2) for x in r])
    print("site-trials with a trace:", int(A[A.kind == "raw"].trials.sum()), "| sessions:", len(jobs))
    Mt = mouse_traces(A)
    Ml = mouse_traces(A[A.qt == 0])
    pd.to_pickle(dict(all=Mt, low_q=Ml, lags=LAGS), f"{OUT}/traces_per_mouse.pkl")
    draw(Mt, Ml)


def draw(Mt, Ml):
    sub = "mean ± SEM over mice"
    figure(Mt, "raw", f"Outcome-aligned traces by time since the last earned reward: raw z ({sub})",
           f"{OUT}/traces_raw.png")
    figure(Mt, "tc", f"The same with each trial's model tail subtracted ({sub})", f"{OUT}/traces_tail_removed.png")
    figure(Ml, "tc", f"Lowest Q_chosen tercile only, model tail subtracted ({sub})",
           f"{OUT}/traces_tail_removed_lowQ.png")


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 and sys.argv[1].isdigit() else 8)
