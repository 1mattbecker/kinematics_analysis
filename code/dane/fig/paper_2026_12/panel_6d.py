"""Fig 6d. The movement control on traces: choice-aligned NE for the lowest and highest RPE bin within each outcome,
observed, the between-trial movement model's prediction, and the remainder.

Inputs
    Since 2026-12-16 only the stored tables of stage 4's supporting file (``analysis.outcome_coding_supp``, section
    ``rpe_panels``, tables ``p6d_*``; directory ``common.STAGE4_SUPP``), which hold the computation described below
    (moved there unchanged; outputs compared in ``docs/dane_reorg/equiv_stage4_wip.csv``). Computed from
    stage 4's trial frame and M-9's session records.
Rows used
    The NE rows of ``rpe_rachel_psth.py`` (Fig 6b): stage 4's trial set, PL sites with usable bottom-camera ME (10
    sites, 9 mice, 105 sessions), Rachel's six ``RPE_earned`` bins, (site, session, bin) cells >= 5 trials. Here the
    lowest and highest bin of each outcome group: unrewarded bins 0 (-1 to -0.67) and 2 (-0.33 to 0), rewarded bins
    3 (0 to 0.33) and 5 (0.67 to 1). Groups are outcome first (``outcome_coding_supp.rpe_group``,
    rule ``outcome_first``): bins 0-2 only unrewarded trials, 3-5 only rewarded (``bins.csv``, ``rewarded_share``).
    Before fe60110 bin 3 also held the unrewarded trials with Q_chosen = 0.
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

from fig.paper_2026_12 import common as cm  # noqa: E402
from shared import stats as st  # noqa: E402

PANEL = "fig6d"
TRACES = ("observed", "predicted", "remainder")


def compute():
    """The stored tables (``outcome_coding_supp``, section ``rpe_panels``: ``p6d_*``)."""
    return {k: cm.supp_table(f"p6d_{k}") for k in ("traces", "bins", "summary", "tests", "counts")}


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
    T = compute()
    T["traces"].to_parquet(os.path.join(out, "traces.parquet"), index=False)
    for k in ("bins", "summary", "tests", "counts"):
        T[k].to_csv(os.path.join(out, f"{k}.csv"), index=False)
    quicklook(T["traces"], os.path.join(out, "quicklook.png"))
    print(T["counts"].to_string()); print(T["tests"].to_string())


if __name__ == "__main__":
    main()
