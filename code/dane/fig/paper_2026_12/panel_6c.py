"""Fig 6c. Lick rate and motion energy by RPE bin, choice-aligned, under the NE traces of Fig 6b.

Inputs
    Stage 4's trial frame (``analysis.outcome_coding.load_inputs``) and M-9's session records.
Rows used
    The NE rows of ``fig/wip_2026_12_14/rpe_rachel_psth.py`` (drawn by ``fig_rpe_mock._psth_row("PL")``): stage 4's
    trial set, PL sites (10 sites, 9 mice, 105 sessions), Rachel's six fixed ``RPE_earned`` bins, (site, session,
    bin) cells with >= 5 trials. Lick rate and ME are per trial, so each (session, trial) enters once even where a
    mouse has two PL sites in the session.
Traces
    -1 to 4 s from the choice (``choice_time``), continuous (not cut at the next go cue), as the NE traces. Lick
    rate as in ``t0_post_outcome`` (40 ms refractory, choice lick kept, 0.5 s running mean, licks/s); ME bottom
    camera (SD above floor). Trials -> session mean per bin -> mouse.
Outputs (``scratch/dane/paper_panels/fig6c/``)
    ``traces.parquet`` (time_s, measure, rpe_bin, bin_label, outcome, mouse, value, trials_at_time, trials,
    sessions), ``bins.csv`` (per mouse and bin: outcome, mean RPE, trials), ``summary.csv`` (0-2 s means per mouse
    and bin), ``tests.csv`` (highest minus lowest bin within outcome), ``counts.csv``, ``quicklook.png``.

Run from ``code/dane``:  python -m fig.paper_2026_12.panel_6c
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

PANEL = "fig6c"
LAGS = cm.CHOICE_LAGS
COLORS = ["#2b2b2b", "#6e6e6e", "#b0b0b0", "#ecd28f", "#c9962b", "#7a5400"]   # rpe_rachel_psth.COLORS


def outcome_of(b):
    return "rewarded" if b >= 3 else "unrewarded"


def compute():
    d, counts = cm.rachel_rows("PL")
    t = d.drop_duplicates(["ses_idx", "trial"])[["ses_idx", "trial", "subject", "bin", "choice_time", "RPE_earned",
                                                  "rewarded"]]
    assert (t.groupby(["ses_idx", "trial"]).bin.nunique() == 1).all()
    recs = {r["ses_idx"]: r for r in cm.records()}
    rows, rpe = [], []
    for ses, g in t.groupby("ses_idx"):
        rec = recs[ses]
        series = (("lick rate", cm.lick_rate_smoothed(rec)), ("ME", np.asarray(rec["me"], float)))
        for b, gb in g.groupby("bin"):
            rpe.append(dict(mouse=str(rec["subject"]), session=ses, rpe_bin=int(b), trials=len(gb),
                            rpe=gb["RPE_earned"].mean(), rewarded_share=gb["rewarded"].mean()))
            for meas, x in series:
                M = cm.peri(x, rec, gb["choice_time"], None, LAGS)
                rows.append(dict(measure=meas, rpe_bin=int(b), mouse=str(rec["subject"]), site=str(rec["subject"]),
                                 session=ses, trials=len(gb), trace=cm.nanmean0(M), n_at=np.isfinite(M).sum(0)))
    tr, _ = cm.trace_rows(rows, ["measure", "rpe_bin"], LAGS)
    tr = tr.drop(columns="sites")
    r = pd.DataFrame(rpe)
    bins = r.groupby(["mouse", "rpe_bin"]).agg(mean_rpe=("rpe", "mean"), trials=("trials", "sum"),
                                               sessions=("session", "nunique"),
                                               rewarded_share=("rewarded_share", "mean")).reset_index()
    for x in (tr, bins):
        x["bin_label"] = [cm.BIN_LABELS[b] for b in x["rpe_bin"]]
        x["outcome"] = [outcome_of(b) for b in x["rpe_bin"]]
    tr = tr.merge(bins[["mouse", "rpe_bin", "mean_rpe"]], on=["mouse", "rpe_bin"])
    return tr, bins, pd.concat(counts, ignore_index=True)


def summarise(tr):
    w = cm.window_mean(tr, 0, 2, ["measure", "rpe_bin", "outcome"])
    tests = []
    for (meas, oc), g in w.groupby(["measure", "outcome"]):
        hi, lo = (5, 3) if oc == "rewarded" else (2, 0)
        tests += cm.paired_test(g.assign(measure_=meas, outcome_=oc), "rpe_bin", hi, lo, ["measure_", "outcome_"],
                                label="0-2 s mean after choice")
    t = pd.DataFrame(tests).rename(columns={"measure_": "trace_measure", "outcome_": "outcome"})
    return w.rename(columns={"value": "mean_0_2s"}), t


def quicklook(tr, path):
    fig, axs = plt.subplots(1, 2, figsize=(11, 4))
    for a, meas in zip(axs, ("lick rate", "ME")):
        for b in range(6):
            w = tr[(tr.measure == meas) & (tr.rpe_bin == b)].pivot(index="mouse", columns="time_s", values="value")
            m, se, _ = st.mean_sem(w.to_numpy(float))
            a.plot(w.columns, m, color=COLORS[b], label=cm.BIN_LABELS[b])
            a.fill_between(w.columns, m - se, m + se, color=COLORS[b], alpha=0.2, lw=0)
        a.axvline(0, color="0.5", lw=0.6); a.set_title(f"{meas} ({w.shape[0]} mice)", loc="left")
        a.set_xlabel("time from choice (s)")
    axs[0].legend(frameon=False, fontsize=7, title="RPE bin")
    fig.tight_layout(); fig.savefig(path, dpi=120); plt.close(fig)


def main():
    out = cm.out_dir(PANEL)
    tr, bins, counts = compute()
    tr.to_parquet(os.path.join(out, "traces.parquet"), index=False)
    bins.to_csv(os.path.join(out, "bins.csv"), index=False)
    w, tests = summarise(tr)
    w.to_csv(os.path.join(out, "summary.csv"), index=False)
    tests.to_csv(os.path.join(out, "tests.csv"), index=False)
    per_bin = bins.groupby(["rpe_bin", "bin_label", "outcome"]).agg(mice=("mouse", "nunique"), trials=("trials", "sum"),
                                                                    sessions=("sessions", "sum")).reset_index()
    counts = pd.concat([counts, per_bin.assign(step="per bin, trials counted once per session x trial")],
                       ignore_index=True)
    counts.to_csv(os.path.join(out, "counts.csv"), index=False)
    quicklook(tr, os.path.join(out, "quicklook.png"))
    print(counts.to_string()); print(tests.to_string())


if __name__ == "__main__":
    main()
