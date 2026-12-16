"""Laterality: do the left and right DA sites of a mouse agree, and does a site depend on the side of the choice?

Since 2026-12-17 (I-9) this script only reads stored tables: the computation described below moved unchanged into
stage 6's supporting tail section T9 ``laterality`` (``analysis.precue_state_supp``; tables ``t9_*`` in
``common.STAGE6_SUPP_TAIL`` / ``DANE_STAGE6_SUPP_TAIL``). Results and n at every filter:
``docs/dane_results/stage6_precue_state.md``, T9.

Question
    The paper averages the left and right lateral-NAc sites of a mouse (9 of 15 DA mice have both). That is safe if
    (A) the two sides carry the same signal, (B) the main per-trial measures are the same on each side, and (C) a
    site does not respond differently when the chosen spout is on its own side (ipsi) or the other side (contra).

Inputs
    Stage 6 section 5 rows (``reorg/precue_state/s5_rows.parquet``: per site and trial the level before the go cue,
    the outcome response, expected reward, RPE, choice, and the past-reward model's left-out-session prediction
    ``tail_cue``) and M-9's session records (the z-scored traces). Nothing is refitted from the stages.
Rows used
    Stage 6 section 5's comparison rows (``s5_ok``) with a left or right choice; DA lateral NAc and NE PL.
    The side of a site is read from its name (``latNAcc(L)-DA``); ``choice == 1`` is the right spout, so a left
    site's contra choice is right.

A  Agreement of the two sides (DA, sessions with both sides)
    Per session the correlation between the left and right site of: the whole-session trace (20 Hz), and across
    trials the level before the go cue (``pre``), the outcome response (``full_0_2``, mean 0-2 s) and the response
    minus the level before the cue (``change``). Session -> mouse.
B  The main measures on each side (per site and session, then site)
    ``q_slope``       level before the cue ~ expected reward + position in session (Fig 5d, no covariates)
    ``past_slope``    level before the cue ~ past-reward prediction + position
    ``q_given_past``  expected-reward coefficient with the past-reward prediction in the model (Fig 5d)
    ``rpe_rew`` / ``rpe_unrew``  response ~ reward + RPE within rewarded + RPE within unrewarded + position
    Left against right within the mice with both sides: paired difference and correlation across mice.
C  Choice side (contra minus ipsi, per site and session, then site, then mouse)
    Outcome-aligned traces by choice side and outcome; the level before the cue and the early (0-0.5 s) and late
    (0.5-2 s) response; the measures of B fitted on contra-choice and on ipsi-choice trials; and
    ``q_contra`` / ``q_ipsi``: level before the cue ~ expected reward of the contra spout + of the ipsi spout +
    position (equal coefficients if value is not coded by side).
    In a mouse with one site, contra against ipsi is also right against left (lick direction, spout). In a mouse
    with both sides the two sites have opposite contra sides, so their mean removes that; C is therefore given
    for all mice, for the mice with both sides and for the mice with one side. NE has one site per mouse in 8 of
    9 mice (9 of 10 sites left).

Outputs (``<DANE_PANEL_OUT>/laterality/``, the same files as before)
    ``agreement.csv`` (A, per mouse), ``site.csv`` (B and C, per site, trial subset and measure),
    ``traces.parquet`` (C, per mouse), ``tests.csv``, ``counts.csv``.

Run from ``code/dane``:  python -m fig.paper_2026_12.panel_laterality
"""
from __future__ import annotations

import os

import pandas as pd

from fig.paper_2026_12 import common as cm

PANEL = "laterality"


def main():
    T = {k: cm.supp6_table(f"t9_{k}") for k in ("agreement", "site", "traces", "tests", "counts")}
    out = cm.out_dir(PANEL)
    T["agreement"].to_csv(os.path.join(out, "agreement.csv"), index=False)
    T["site"].to_csv(os.path.join(out, "site.csv"), index=False)
    T["traces"].to_parquet(os.path.join(out, "traces.parquet"), index=False)
    T["tests"].to_csv(os.path.join(out, "tests.csv"), index=False)
    T["counts"].to_csv(os.path.join(out, "counts.csv"), index=False)
    with pd.option_context("display.width", 250, "display.max_rows", 200, "display.float_format", "{:.3f}".format):
        print(T["counts"].to_string(index=False))
        print(T["tests"].to_string(index=False))


if __name__ == "__main__":
    main()
