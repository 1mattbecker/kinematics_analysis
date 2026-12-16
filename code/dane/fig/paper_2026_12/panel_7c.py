"""Fig 7c. Reward tail by RPE bin: pre-cue level and the held-out tail prediction at the go cue, per RPE bin.

Inputs
    Since 2026-12-16 only the stored tables of stage 4's supporting file (``analysis.outcome_coding_supp``, section
    ``rpe_panels``, tables ``p7c_*``; directory ``common.STAGE4_SUPP``), which hold the computation described below
    (moved there unchanged; outputs compared in ``docs/dane_reorg/equiv_stage4_wip.csv``). Computed from
    stage 4's trial frame and stage 6 section 5 rows
    (``scratch/dane/reorg/precue_state/s5_rows.parquet``, column ``tail_cue``: the held-out tail, kernels fitted
    without the row's session, evaluated at the pre-cue window from outcomes before it).
Rows used
    The rows of Fig 7a / 6b (``rpe_rachel_psth.py``; ``fig_rpe_mock._psth_row("latNAcc")`` and ``("PL")``): stage
    4's trial set, DA latNAcc (24 sites, 15 mice) and NE PL (10 sites, 9 mice), Rachel's six fixed ``RPE_earned``
    bins, (site, session, bin) cells >= 5 trials; then only rows with a held-out tail (``tail_cue`` finite), so both
    numbers come from the same trials.
Values
    ``precue``: mean signal -1 to 0 s before the go cue (S-4 ``baseline_precue``, as recorded, z). ``tail``: mean
    ``tail_cue``. The tail has no intercept (the tail model's per-session intercept is not part of it), so the two
    are also given with the site x session mean removed (``*_session_mean_removed``; mean over that site x session's
    rows here), as in ``fig_tail_deck.t6``. Trials -> session -> site -> mouse.
Outputs (``scratch/dane/paper_panels/fig7c/``)
    ``summary.csv`` (signal, rpe_bin, bin_label, outcome, mouse, mean_rpe, rewarded_share, precue, tail,
    precue_session_mean_removed, tail_session_mean_removed, trials, sessions, sites), ``tests.csv`` (highest minus
    lowest bin within outcome), ``counts.csv``, ``quicklook.png``.

Run from ``code/dane``:  python -m fig.paper_2026_12.panel_7c
"""
from __future__ import annotations

import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from fig.paper_2026_12 import common as cm  # noqa: E402
from shared import stats as st  # noqa: E402

PANEL = "fig7c"
VALUES = ["mean_rpe", "rewarded_share", "precue", "tail", "precue_session_mean_removed", "tail_session_mean_removed"]


def compute():
    """The stored tables (``outcome_coding_supp``, section ``rpe_panels``: ``p7c_*``)."""
    return {k: cm.supp_table(f"p7c_{k}") for k in ("summary", "tests", "counts")}


def quicklook(m, path):
    fig, axs = plt.subplots(2, 2, figsize=(10, 7))
    for i, sig in enumerate(("DA", "NE")):
        for j, (a_, b_, lab) in enumerate((("precue", "tail", "as computed"),
                                          ("precue_session_mean_removed", "tail_session_mean_removed",
                                           "site x session mean removed"))):
            a = axs[i, j]
            g = m[m.signal == sig]
            for v, c in ((a_, "k"), (b_, "tab:red")):
                w = g.pivot(index="mouse", columns="rpe_bin", values=v)
                mm, se, _ = st.mean_sem(w.to_numpy(float))
                a.errorbar(w.columns, mm, se, color=c, marker="o", label=v)
            a.set_xticks(range(6), cm.BIN_LABELS, rotation=30, fontsize=7)
            a.set_title(f"{sig} ({g.mouse.nunique()} mice), {lab}", loc="left"); a.legend(frameon=False, fontsize=8)
    fig.tight_layout(); fig.savefig(path, dpi=120); plt.close(fig)


def main():
    out = cm.out_dir(PANEL)
    T = compute()
    for k in ("summary", "tests", "counts"):
        T[k].to_csv(os.path.join(out, f"{k}.csv"), index=False)
    quicklook(T["summary"], os.path.join(out, "quicklook.png"))
    print(T["counts"].to_string()); print(T["tests"].to_string())
    print(T["summary"].groupby(["signal", "rpe_bin"])[VALUES].mean().round(3).to_string())


if __name__ == "__main__":
    main()
