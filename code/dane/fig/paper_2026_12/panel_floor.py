"""Section 3 gap 3: the omission floor test. Does DA after an omission fall to a common level (a floor), or by a fixed
amount from where the tail left it (a response added to the tail)?

Inputs
    Since 2026-12-16 only the stored tables of stage 4's supporting file (``analysis.outcome_coding_supp``, section
    ``omission_floor``, tables ``pfloor_*``; directory ``common.STAGE4_SUPP``), which hold the computation described
    below (moved there unchanged; outputs compared in ``docs/dane_reorg/equiv_stage4_wip.csv``). Computed from
    stage 6 section 5 rows (``scratch/dane/reorg/precue_state/s5_rows.parquet``) and M-9's session records.
Rows used
    Stage 6 section 5's comparison rows (``s5_ok``: stage 4's trial set with every section 5 covariate; DA 24 sites
    in 15 mice, 251 sessions), unrewarded trials only. ME: the same rows for the bottom-camera ME (15 mice).
Per trial
    ``tail``: the held-out tail prediction at the outcome (stage 6's ``tail_win``: kernels fitted without the
    trial's session, outcomes before the current go cue - 1 s, evaluated at the outcome + 1 s, the centre of the
    0-2 s window). ``before``: level just before the outcome (S-4 ``baseline_preoutcome``, -0.2 to 0 s).
    DA ``minimum``: minimum of DA 0-2 s after the outcome as recorded (z; cut at the next go cue). ``drop`` =
    minimum - before. ME: ``mean_0_2s`` (S-4 ``full_0_2``, the 0-2 s mean) in place of the minimum, ``change`` =
    mean_0_2s - before; ME bins use ME's own tail.
Bins
    (a) quintiles of ``tail`` within mouse (all its sites and sessions pooled); (b) terciles of ``tail`` within mouse,
    then terciles of ``Q_chosen`` within mouse x tail tercile. Trials -> session -> site -> mouse.
Readings
    A common floor: the minimum is the same in every tail bin (slope of the minimum on the bin's tail ~ 0) and the drop
    follows the starting level. A fixed response added to the tail: the drop is the same in every bin and the minimum
    follows the tail. ``slopes.csv`` gives, per mouse, the OLS slope over the five bins of each measure on the bin's
    mean tail and on its mean ``before`` level.
Outputs (``scratch/dane/paper_panels/floor/``)
    ``summary_tail_quintiles.csv``, ``summary_tail_by_q.csv`` (per mouse and bin: mean tail, before, minimum or
    0-2 s mean, drop or change, Q_chosen, trials, sessions, sites), ``slopes.csv``, ``tests.csv``, ``counts.csv``,
    ``quicklook.png``.

Run from ``code/dane``:  python -m fig.paper_2026_12.panel_floor
"""
from __future__ import annotations

import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from fig.paper_2026_12 import common as cm  # noqa: E402
from shared import stats as st  # noqa: E402

PANEL = "floor"


def compute():
    """The stored tables (``outcome_coding_supp``, section ``omission_floor``: ``pfloor_*``)."""
    return {k: cm.supp_table(f"pfloor_{k}") for k in ("summary_tail_quintiles", "summary_tail_by_q", "slopes", "tests",
                                                       "counts")}


def quicklook(q5, q3, path):
    fig, axs = plt.subplots(2, 2, figsize=(11, 8))
    for i, sig in enumerate(("DA", "ME")):
        a = axs[i, 0]
        g = q5[q5.signal == sig]
        for v, c in (("tail", "tab:red"), ("before", "0.5"), ("response", "k"), ("response_minus_before", "tab:blue")):
            w = g.pivot(index="mouse", columns="tail_bin", values=v)
            m, se, _ = st.mean_sem(w.to_numpy(float))
            a.errorbar(w.columns, m, se, color=c, marker="o", label=v)
        a.set_title(f"{sig}, unrewarded, by tail quintile ({g.mouse.nunique()} mice)", loc="left")
        a.set_xlabel("tail quintile (within mouse)"); a.legend(frameon=False, fontsize=8)
        a = axs[i, 1]
        g = q3[q3.signal == sig]
        for tb, ls in zip(range(3), (":", "--", "-")):
            for v, c in (("response", "k"), ("response_minus_before", "tab:blue")):
                w = g[g.tail_bin == tb].pivot(index="mouse", columns="q_bin", values=v)
                m, se, _ = st.mean_sem(w.to_numpy(float))
                a.errorbar(w.columns + 0.05 * tb, m, se, color=c, ls=ls, marker="o",
                           label=f"{v}, tail tercile {tb}")
        a.set_xlabel("Q_chosen tercile within tail tercile"); a.legend(frameon=False, fontsize=6)
        a.set_title(f"{sig}: by Q within tail tercile", loc="left")
    fig.tight_layout(); fig.savefig(path, dpi=120); plt.close(fig)


def main():
    out = cm.out_dir(PANEL)
    T = compute()
    for k in ("summary_tail_quintiles", "summary_tail_by_q", "slopes", "tests", "counts"):
        T[k].to_csv(os.path.join(out, f"{k}.csv"), index=False)
    quicklook(T["summary_tail_quintiles"], T["summary_tail_by_q"], os.path.join(out, "quicklook.png"))
    print(T["counts"].to_string())
    print(T["summary_tail_quintiles"].groupby(["signal", "tail_bin"])[["tail", "before", "response",
                                                                       "response_minus_before", "trials"]]
          .mean().round(3).to_string())


if __name__ == "__main__":
    main()
