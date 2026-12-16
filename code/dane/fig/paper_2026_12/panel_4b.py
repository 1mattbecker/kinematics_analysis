"""Fig 4b. Outcome-aligned DA and NE out to 20 s, rewarded against unrewarded, with lick rate and ME.

Inputs
    M-9's session records (``scratch/dane/m9/cache/records.pkl``).
Rows used
    ``fig_tail_deck.t0_post_outcome``'s trials: every session of the records (258, usable bottom-camera ME),
    responded trials without auto water and not after it (``kept``), split by ``rewarded``. DA = latNAcc and NE = PL
    channels of the records (stage 3/4's site rule: DA 24 sites in 15 mice, NE 10 sites in 9 mice); lick rate and
    ME once per session.
Traces
    -2 to 20 s from the outcome at 20 Hz; each trial cut at the next go cue (later samples missing, not zero).
    DA, NE as recorded (z, no baseline); lick rate (S-4 v2 licks, 40 ms refractory, choice lick kept, counted
    per 50 ms bin, not smoothed; licks/s); ME (bottom camera, SD above floor). Trials -> session -> site -> mouse.
    ``trials_at_time``: trials still before their next go cue at that time, per mouse (summed over sessions and
    sites).
Outputs (``scratch/dane/paper_panels/fig4b/``)
    ``traces.parquet`` (time_s, signal, outcome, mouse, value, trials_at_time, trials, sessions, sites),
    ``trials_at_time.parquet`` (all mice together), ``summary.csv`` (window means per mouse), ``tests.csv``
    (rewarded - unrewarded per window), ``counts.csv``, ``quicklook.png``.

Run from ``code/dane``:  python -m fig.paper_2026_12.panel_4b
"""
from __future__ import annotations

import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from fig.paper_2026_12 import common as cm  # noqa: E402
from shared import stats as st  # noqa: E402
from shared import trial_table as s4  # noqa: E402

PANEL = "fig4b"
LAGS = cm.lags(-2.0, 20.0)
REGIONS = {"PL": "NE", "latNAcc": "DA"}
WINDOWS = ((-2, 0), (0, 2), (2, 5), (5, 10), (10, 20))


def compute():
    rows, counts = [], []
    for rec in cm.records():
        fl = s4.trial_flags(rec["trials"])
        f = fl[fl["kept"] & fl["responded"] & np.isfinite(fl["outcome"])]
        subj, ses = str(rec["subject"]), rec["ses_idx"]
        series = [("lick rate", f"{subj}|lick", cm.lick_rate(rec)),
                  ("ME", f"{subj}|ME_bottom", np.asarray(rec["me"], float))]
        series += [(REGIONS[cm.region_of(c)], f"{subj}|{c}", rec["z"][c]) for c in rec["z"]
                   if cm.region_of(c) in REGIONS]
        for sig, site, x in series:
            counts.append(dict(signal=sig, mouse=subj, site=site, session=ses, trials_all=len(fl), trials_kept=len(f),
                               rewarded=int(f["rewarded"].sum()), unrewarded=int((~f["rewarded"]).sum())))
            for rw, g in f.groupby("rewarded"):
                M = cm.peri(x, rec, g["outcome"], g["next_cue"], LAGS)
                rows.append(dict(signal=sig, outcome="rewarded" if rw else "unrewarded", mouse=subj, site=site,
                                 session=ses, trials=len(g), trace=cm.nanmean0(M), n_at=np.isfinite(M).sum(0)))
    tr, _ = cm.trace_rows(rows, ["signal", "outcome"], LAGS)
    return tr, pd.DataFrame(counts)


def summarise(tr):
    w = pd.concat([cm.window_mean(tr, a, b, ["signal", "outcome"]).assign(window=f"{a:g}-{b:g} s")
                   for a, b in WINDOWS])
    tests = []
    for (sig, win), g in w.groupby(["signal", "window"]):
        tests += cm.paired_test(g.assign(signal=sig, window=win), "outcome", "rewarded", "unrewarded",
                                ["signal", "window"], label="window mean")
    return w.rename(columns={"value": "mean"}), pd.DataFrame(tests)


def counts_table(c):
    out = []
    for sig, g in c.groupby("signal"):
        u = g.drop_duplicates("session")
        out.append(dict(signal=sig, mice=g.mouse.nunique(), sites=g.site.nunique(), sessions=g.session.nunique(),
                        site_sessions=len(g), trials_all=int(u.trials_all.sum()), trials_kept=int(u.trials_kept.sum()),
                        rewarded=int(u.rewarded.sum()), unrewarded=int(u.unrewarded.sum()),
                        site_trials_kept=int(g.trials_kept.sum()),
                        excluded="no response, auto water and the trial after it; medNAcc; samples at or after the "
                                 "next go cue"))
    return pd.DataFrame(out)


def quicklook(tr, path):
    sigs = ["DA", "NE", "lick rate", "ME"]
    fig, axs = plt.subplots(5, 1, figsize=(8, 12), sharex=True)
    for a, sig in zip(axs, sigs):
        for oc, c in (("rewarded", "#E69F00"), ("unrewarded", "0.4")):
            w = tr[(tr.signal == sig) & (tr.outcome == oc)].pivot(index="mouse", columns="time_s", values="value")
            m, se, _ = st.mean_sem(w.to_numpy(float))
            a.plot(w.columns, m, color=c, label=f"{oc} ({w.shape[0]} mice)")
            a.fill_between(w.columns, m - se, m + se, color=c, alpha=0.2, lw=0)
        a.set_ylabel(sig); a.axvline(0, color="0.5", lw=0.6); a.axhline(0, color="0.5", lw=0.6, ls=":")
        a.legend(frameon=False, fontsize=8)
    n = tr[tr.signal == "lick rate"].groupby(["outcome", "time_s"])["trials_at_time"].sum().unstack(0)
    axs[4].plot(n.index, n.values); axs[4].set_ylabel("trials before\nnext go cue"); axs[4].legend(n.columns, frameon=False)
    axs[4].set_xlabel("time from outcome (s)")
    fig.tight_layout(); fig.savefig(path, dpi=120); plt.close(fig)


def main():
    out = cm.out_dir(PANEL)
    tr, c = compute()
    tr.to_parquet(os.path.join(out, "traces.parquet"), index=False)
    tr.groupby(["signal", "outcome", "time_s"])["trials_at_time"].sum().reset_index().to_parquet(
        os.path.join(out, "trials_at_time.parquet"), index=False)
    w, tests = summarise(tr)
    w.to_csv(os.path.join(out, "summary.csv"), index=False)
    tests.to_csv(os.path.join(out, "tests.csv"), index=False)
    ct = counts_table(c)
    ct.to_csv(os.path.join(out, "counts.csv"), index=False)
    quicklook(tr, os.path.join(out, "quicklook.png"))
    print(ct.to_string()); print(tests.to_string())


if __name__ == "__main__":
    main()
