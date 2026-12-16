"""Fig 6c. Lick rate and motion energy by RPE bin, choice-aligned, under the NE traces of Fig 6b.

Inputs
    Since 2026-12-16 only the stored tables of stage 4's supporting file (``analysis.outcome_coding_supp``, section
    ``rpe_panels``, tables ``p6c_*``; directory ``common.STAGE4_SUPP``), which hold the computation described below
    (moved there unchanged; outputs compared in ``docs/dane_reorg/equiv_stage4_wip.csv``). Computed from
    stage 4's trial frame and M-9's session records.
Rows used
    The NE rows of ``fig/wip_2026_12_14/rpe_rachel_psth.py`` (drawn by ``fig_rpe_mock._psth_row("PL")``): stage 4's
    trial set, PL sites (10 sites, 9 mice, 105 sessions), Rachel's six fixed ``RPE_earned`` bins, (site, session,
    bin) cells with >= 5 trials. Lick rate and ME are per trial, so each (session, trial) enters once even where a
    mouse has two PL sites in the session.
Traces
    -1 to 4 s from the choice (``choice_time``), continuous (not cut at the next go cue), as the NE traces. Lick
    rate: S-4 v2 licks (40 ms refractory, choice lick kept) per 50 ms bin, not smoothed, licks/s (stage 4
    ``Settings.lick_smooth = 0`` since 2026-12-17, I-9; before, a 0.5 s centred running mean, ``LEGACY_LICK_SMOOTH``);
    ME bottom camera (SD above floor). Trials -> session mean per bin -> mouse.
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

from fig.paper_2026_12 import common as cm  # noqa: E402
from shared import stats as st  # noqa: E402

PANEL = "fig6c"

COLORS = ["#2b2b2b", "#6e6e6e", "#b0b0b0", "#ecd28f", "#c9962b", "#7a5400"]   # rpe_rachel_psth.COLORS


def compute():
    """The stored tables (``outcome_coding_supp``, section ``rpe_panels``: ``p6c_*``)."""
    return {k: cm.supp_table(f"p6c_{k}") for k in ("traces", "bins", "summary", "tests", "counts")}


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
    T = compute()
    T["traces"].to_parquet(os.path.join(out, "traces.parquet"), index=False)
    for k in ("bins", "summary", "tests", "counts"):
        T[k].to_csv(os.path.join(out, f"{k}.csv"), index=False)
    quicklook(T["traces"], os.path.join(out, "quicklook.png"))
    print(T["counts"].to_string()); print(T["tests"].to_string())


if __name__ == "__main__":
    main()
