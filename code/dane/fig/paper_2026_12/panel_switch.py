"""Switch against stay: does switching sides change the RPE results, and does DA or NE predict the next switch?

Since 2026-12-17 (I-9) this script only reads stored tables; the computation moved unchanged into the stages:

* stage 4, ``analysis.outcome_coding_supp`` section ``switch`` (supporting, a control): part 1 (the outcome response
  with switch terms), the traces after a stay and a switch, part 2 (the next switch); tables ``switch_*`` in
  ``common.STAGE4_SUPP`` (``DANE_STAGE4_SUPP``);
* stage 6, ``analysis.precue_state_supp`` tail section T8 ``switch_precue``: the level before the go cue on expected
  reward with a switch term (Fig 5d's regression); tables ``t8_*`` in ``common.STAGE6_SUPP_TAIL``
  (``DANE_STAGE6_SUPP_TAIL``).

The rows (``shared/switch.py``): stage 6 section 5's rows (stage 4's trial set), switch = the choice differs from the
last responded trial's (``trial_outcomes``); site x session cells with >= 5 switches, >= 2 per outcome, for part 1 and
the pre-cue fits. Results and n at every filter: ``docs/dane_results/stage4_outcome_coding.md`` ("Supporting: switch
against stay") and ``stage6_precue_state.md`` (T8).

Outputs (``<DANE_PANEL_OUT>/switch/``, the same files as before): ``outcome_fits.parquet``, ``outcome_summary.csv``,
``precue_summary.csv``, ``next_mouse.csv``, ``next_summary.csv``, ``counts.csv``, ``traces.parquet``, ``raw.csv``.

Run from ``code/dane``:  python -m fig.paper_2026_12.panel_switch
"""
from __future__ import annotations

import os

import pandas as pd

from fig.paper_2026_12 import common as cm

PANEL = "switch"
#: the stage 4 counts rows this panel did not write (control sets, traces and next-switch rows, added 2026-12-17)
COUNT_STEPS_DROP = ("part 1 rows with the previous responded trial's reward", "traces:", "next switch:")


def load() -> dict:
    """The stored tables, under the names this panel wrote before 2026-12-17."""
    counts = cm.supp_table("switch_counts")
    counts = counts[~counts["step"].str.startswith(COUNT_STEPS_DROP)].reset_index(drop=True)
    return dict(outcome_fits=cm.supp_table("switch_outcome_fits"), outcome_summary=cm.supp_table("switch_outcome_summary"),
                precue_summary=cm.supp6_table("t8_switch_precue_summary"), next_mouse=cm.supp_table("switch_next_mouse"),
                next_summary=cm.supp_table("switch_next_summary"), counts=counts,
                traces=cm.supp_table("switch_traces"), raw=cm.supp_table("switch_trace_raw"))


def main():
    T = load()
    out = cm.out_dir(PANEL)
    for k, v in T.items():
        if k in ("outcome_fits", "traces"):
            v.to_parquet(os.path.join(out, f"{k}.parquet"), index=False)
        else:
            v.to_csv(os.path.join(out, f"{k}.csv"), index=False)
    s1, s2, s3 = T["outcome_summary"], T["precue_summary"], T["next_summary"]
    with pd.option_context("display.width", 250, "display.max_rows", 400, "display.float_format", "{:.3f}".format):
        print(T["counts"].to_string(index=False))
        sel = s1[(s1.window == "full_0_2") & s1.term.isin(["rpe_rew", "rpe_unrew", "switch", "switch_x_reward"])]
        print(sel[["region", "convention", "covset", "term", "mean", "p", "n_mice", "n_pos"]].to_string(index=False))
        print(s2[["region", "covset", "term", "mean", "p", "n_mice", "n_pos"]].to_string(index=False))
        print(s3.to_string(index=False))


if __name__ == "__main__":
    main()
