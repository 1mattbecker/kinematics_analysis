"""Fig 6d. The movement control on traces: choice-aligned NE for the lowest and highest RPE bin within each outcome,
observed, the between-trial movement model's prediction, and the remainder.

Inputs
    Stage 4's trial frame (``analysis.outcome_coding.load_inputs``) and M-9's session records.
Rows used
    The NE rows of ``rpe_rachel_psth.py`` (Fig 6b): stage 4's trial set, PL sites with usable bottom-camera ME (10
    sites, 9 mice, 105 sessions), Rachel's six ``RPE_earned`` bins, (site, session, bin) cells >= 5 trials. Here the
    lowest and highest bin of each outcome group: unrewarded bins 0 (-1 to -0.67) and 2 (-0.33 to 0), rewarded bins
    3 (0 to 0.33) and 5 (0.67 to 1). Bins as in ``rpe_rachel_psth`` (bin 3 also holds the unrewarded trials with
    Q_chosen = 0; see ``bins.csv``, ``rewarded_share``).
Model
    Stage 3 section 5's default between-trial kernel (bottom ME + lick rate, ITI fit set), fit per site x session
    (:func:`common.kernel_prediction`); prediction over the whole session.
Traces
    -1 to 4 s from the choice, continuous (not cut at the next go cue, as the Fig 6b traces); observed NE as recorded
    (z), predicted, remainder = observed - predicted. Trials -> session -> site -> mouse.
Outputs (``scratch/dane/paper_panels/fig6d/``)
    ``traces.parquet`` (time_s, outcome, bin, rpe_bin, trace, mouse, value, trials_at_time, trials, sessions, sites),
    ``bins.csv``, ``summary.csv`` (0-2 s means per mouse), ``tests.csv`` (high - low bin per trace), ``counts.csv``,
    ``quicklook.png``.

Run from ``code/dane``:  python -m fig.paper_2026_12.panel_6d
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

PANEL = "fig6d"
LAGS = cm.CHOICE_LAGS
PICK = {0: ("unrewarded", "low"), 2: ("unrewarded", "high"), 3: ("rewarded", "low"), 5: ("rewarded", "high")}
TRACES = ("observed", "predicted", "remainder")


def compute():
    d, counts = cm.rachel_rows("PL")
    d = d[d["bin"].isin(list(PICK))]
    counts.append(cm._count("bins 0, 2, 3, 5 (lowest and highest of each outcome group)", d))
    recs = {r["ses_idx"]: r for r in cm.records()}
    rows, binrows = [], []
    for ses, gs in d.groupby("ses_idx"):
        rec = recs[ses]
        chans = sorted(gs["signal"].unique())
        kp = cm.kernel_prediction(rec, chans)
        for (sig, site, b), g in gs.groupby(["signal", "site", "bin"]):
            outcome, level = PICK[int(b)]
            Mo = cm.peri(rec["z"][sig], rec, g["choice_time"], None, LAGS)
            Mp = cm.peri(kp[sig][1], rec, g["choice_time"], None, LAGS)
            Mp[~np.isfinite(Mo)] = np.nan
            binrows.append(dict(mouse=str(rec["subject"]), site=site, session=ses, rpe_bin=int(b), outcome=outcome,
                                bin=level, trials=len(g), rpe=g["RPE_earned"].mean(), rewarded_share=g["rewarded"].mean()))
            for kind, M in zip(TRACES, (Mo, Mp, Mo - Mp)):
                rows.append(dict(outcome=outcome, bin=level, rpe_bin=int(b), trace_kind=kind, mouse=str(rec["subject"]),
                                 site=site, session=ses, trials=len(g), trace=cm.nanmean0(M), n_at=np.isfinite(M).sum(0)))
    tr, _ = cm.trace_rows(rows, ["outcome", "bin", "rpe_bin", "trace_kind"], LAGS)
    tr = tr.rename(columns={"trace_kind": "trace"})
    b = pd.DataFrame(binrows)
    bins = cm.to_mouse(b.rename(columns={"rpe": "mean_rpe"}), ["outcome", "bin", "rpe_bin"],
                       ["mean_rpe", "rewarded_share"])
    return tr, bins, pd.concat(counts, ignore_index=True)


def summarise(tr):
    w = cm.window_mean(tr, 0, 2, ["outcome", "bin", "trace"])
    tests = []
    for (oc, kind), g in w.groupby(["outcome", "trace"]):
        tests += cm.paired_test(g.assign(outcome_=oc, trace_=kind), "bin", "high", "low", ["outcome_", "trace_"],
                                label="0-2 s mean after choice")
    t = pd.DataFrame(tests).rename(columns={"outcome_": "outcome", "trace_": "trace"})
    return w.rename(columns={"value": "mean_0_2s"}), t


def quicklook(tr, path):
    fig, axs = plt.subplots(2, 3, figsize=(13, 6.5), sharex=True, sharey="row")
    for i, oc in enumerate(("rewarded", "unrewarded")):
        for j, kind in enumerate(TRACES):
            a = axs[i, j]
            for lvl, c in (("low", "0.6"), ("high", "#7a5400" if oc == "rewarded" else "k")):
                w = tr[(tr.outcome == oc) & (tr.trace == kind) & (tr.bin == lvl)].pivot(
                    index="mouse", columns="time_s", values="value")
                m, se, _ = st.mean_sem(w.to_numpy(float))
                a.plot(w.columns, m, color=c, label=f"{lvl} RPE")
                a.fill_between(w.columns, m - se, m + se, color=c, alpha=0.2, lw=0)
            a.axvline(0, color="0.5", lw=0.6); a.axhline(0, color="0.5", lw=0.6, ls=":")
            a.set_title(f"NE {oc}: {kind} ({w.shape[0]} mice)", loc="left")
    axs[0, 0].legend(frameon=False)
    for a in axs[1]:
        a.set_xlabel("time from choice (s)")
    fig.tight_layout(); fig.savefig(path, dpi=120); plt.close(fig)


def main():
    out = cm.out_dir(PANEL)
    tr, bins, counts = compute()
    tr.to_parquet(os.path.join(out, "traces.parquet"), index=False)
    bins.to_csv(os.path.join(out, "bins.csv"), index=False)
    w, tests = summarise(tr)
    w.to_csv(os.path.join(out, "summary.csv"), index=False)
    tests.to_csv(os.path.join(out, "tests.csv"), index=False)
    per = bins.groupby(["outcome", "bin", "rpe_bin"]).agg(mice=("mouse", "nunique"), trials=("trials", "sum"),
                                                          sessions=("sessions", "sum"), sites=("sites", "sum")).reset_index()
    counts = pd.concat([counts, per.assign(step="per bin (site x trial rows)")], ignore_index=True)
    counts.to_csv(os.path.join(out, "counts.csv"), index=False)
    quicklook(tr, os.path.join(out, "quicklook.png"))
    print(counts.to_string()); print(tests.to_string())


if __name__ == "__main__":
    main()
