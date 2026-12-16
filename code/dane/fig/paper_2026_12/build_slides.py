"""Slides for the DA/NE movement figures: one or two panels per slide, built from a slide list.

Each entry of ``SLIDES`` is a dict. ``title``; then one of: ``bullets`` (a text slide); ``kind="section"`` with
``section`` (the outline of ``SECTIONS`` with that entry in black); ``kind="diagram"`` with ``boxes`` (heading and
lines per box, side by side), ``lines`` above and ``footer`` below; or a figure slide: ``fig`` (an image file, or
a list of rows stacked top to bottom, a row being one file or a list side by side), ``old`` (the image shown until
``fig`` exists), ``todo`` (text for an empty box when neither exists) and ``lines`` (short lines under or beside
the figure).

Every slide can carry ``ask`` (the question that leads to the next slide, drawn in a box along the bottom) and
three texts for the speaker notes: ``main`` (written as "Main point: ..."), ``transition`` ("Transition: ...", the
longer version of ``ask``) and ``notes`` (source and n).

The deck takes its slide size, fonts and layouts from an existing PowerPoint file (``--template``), whose own
slides are dropped. Images are looked up in ``--panels`` first (redrawn panels), then in the repo's stored
figures (``docs/dane_results/figures``).

Runs on a laptop, not in the capsule (python-pptx is not in the image):

    uv run --with python-pptx --with pillow python code/dane/fig/paper_2026_12/build_slides.py \
        --template <talk.pptx> --out scratch/dane_paper/dane_movement_slides.pptx
"""
from __future__ import annotations

import argparse
import os

from PIL import Image
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.dml import MSO_LINE
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Inches, Pt

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..", ".."))
STORED = os.path.join(REPO, "docs", "dane_results", "figures")
DECK = "deck_2026-12/"
GREY, DARK, LIGHT = RGBColor(0x7A, 0x7A, 0x7A), RGBColor(0x20, 0x20, 0x20), RGBColor(0xB5, 0xB5, 0xB5)
TEXT_FONT, TEXT_PT, TITLE_PT, ASK_PT, BULLET_PT_SMALL = "Arial", 14, 30, 16, 22
LEFT, RIGHT = 0.6, 12.73                                # content margins, inches
ASK_Y, ASK_H = 6.72, 0.55                               # the question box along the bottom

# ---- the slides ---------------------------------------------------------------------------------------------
#: the three sections; an outline slide opens each one with its entry in black and the others in grey
SECTIONS = [
    ("DA, NE and movement", "How do DA and NE relate to movement, in the task and between trials?"),
    ("DA before the go cue", "DA before the go cue follows expected reward. Is that movement, earlier rewards, or "
                             "expected reward itself?"),
    ("Reward prediction error at the outcome", "How much of the grading of NE and DA by reward prediction error "
                                               "(RPE) is movement, and how much is the baseline?"),
]

SLIDES = [
    dict(kind="title", title="DA, NE and movement in dynamic foraging",
         sub="Draft figures\nMatt Becker, 2026-12-14",
         main="Three questions about DA and NE in dynamic foraging: how they relate to movement, what sets DA's "
              "level before the go cue, and what is left of RPE coding once movement and baseline are handled."),
    dict(title="Dataset", bullets=[
        "DA: dLight in lateral nucleus accumbens, 15 mice",
        "NE: GCaMP in locus coeruleus axons in prelimbic cortex, 9 to 10 mice",
        "Movement: motion energy (ME) of the bottom camera, and licks",
        "296 sessions of dynamic foraging; DA and NE z-scored per session",
        "One value per mouse; Wilcoxon signed-rank test over mice"],
        main="Two signals and two movement measures recorded together in the same sessions. Every number in the "
             "talk is a mean over mice, tested over mice."),

    # ---- 1: DA and NE against movement
    dict(kind="section", section=0,
         main="Section 1 asks how DA and NE relate to movement. Three approaches in turn: responses at events, "
              "correlations over the whole session, and regression models."),
    dict(title="Example session: DA, NE and motion energy", fig="fig1a.png", old=DECK + "slide06_example_session.png",
         main="By eye, NE goes up whenever the mouse moves. DA goes up at the go cue and at rewards.",
         notes="One minute of session 818586_2026-01-20 (900-960 s). Fig 1a."),
    dict(title="NE rises with every movement; DA rises at the go cue and the reward",
         fig=["fig1b.png", "fig1c.png"], old=DECK + "slide08_task_vs_between_trial_traces.png",
         lines=["Top: trials aligned to the go cue. Bottom: lick bouts and movements between trials"],
         main="Averaged over mice the picture of the example holds: NE responds at movement in the task and "
              "between trials; DA responds at the go cue and the reward.",
         notes="258 sessions; DA 15 mice, NE 9, ME 15. Fig 1b-c."),
    dict(title="Between trials NE responds to movement; DA shows no net response",
         fig="fig1d.png", old=DECK + "slide09_task_vs_between_trial_responses.png",
         lines=["NE: +0.39 to +0.56 z at every kind of movement between trials (9 of 9 mice)",
                "DA: −0.02 z at lick bouts (7 of 15 mice positive), +0.09 z at movement without licking",
                "Go cue without a response: DA +0.51 z, NE +0.51 z",
                "Response: mean 0 to 1 s minus mean −1 to −0.2 s"],
         ask="Does this hold over the whole session, not only at chosen events?",
         main="Movement outside the task is enough to drive NE and is not enough to drive DA. The go cue drives "
              "both, also when the mouse does not respond.",
         transition="These are averages at events we picked. If NE follows movement in general, the two traces "
                    "should be correlated over the whole session, also when the mouse is not licking.",
         notes="Fig 1d. DA at a lick bout has two phases (+0.2 z at onset, −0.25 z at 0.5 s) that average to zero."),
    dict(title="DA, NE, motion energy and licking over 90 s",
         fig="fig2a.png", old=DECK + "slide11_correlation_example_session.png",
         lines=["Lick bouts are shaded. The correlations on the next slide are computed over the whole "
                "session and again outside the shaded times"],
         main="What goes into the correlations: the full traces, and the same traces with licking removed.",
         notes="Session 800886_2025-09-03. Fig 2a."),
    dict(title="NE follows motion energy also outside licking; DA's correlations do not hold there",
         fig=[["fig2b.png", "fig2c.png", "fig2d.png"]], old=DECK + "slide12_correlation_coherence.png",
         lines=["NE and ME: r 0.53 over the session, 0.46 outside lick bouts (9 of 9 mice)",
                "DA and ME: 0.30, then 0.03. DA and NE: 0.21, then 0.03"],
         ask="Can one model separate task events, licks and movement?",
         main="NE is correlated with motion energy throughout the session. DA's correlation with motion energy, "
              "and with NE, comes from the times when the mouse licks, which are the times of cues and rewards.",
         transition="The event averages and the correlations point the same way: NE depends on movement, DA on "
                    "the task. But cues, rewards, licks and movement come together in a trial. Can we put them "
                    "in one model and ask what each explains?",
         notes="DA-NE 127 sessions, 10 mice; DA-ME 15 mice; NE-ME 9 mice. Fig 2b-d."),
    dict(title="A regression of each signal on task events, licks and motion energy",
         fig="fig3a.png", old=DECK + "slide14_encoding_model_example.png",
         lines=["NE, 30 s of one session: the recorded trace, the fitted trace, and its three parts",
                "Linear regression per site and session. Each task event (go cue, reward, no reward) and each lick "
                "adds a response of free shape; motion energy enters at time shifts of −1 to +3 s"],
         main="One linear model per site and session with three parts: task events, licks and motion energy. "
              "Each part can be left out to ask what it explains.",
         notes="Session 818586_2026-01-29. Fig 3a. Variance explained is cross-validated within the session: five "
               "blocks in time, each predicted from a fit to the other four."),
    dict(title="Motion energy explains NE; task events explain DA",
         fig="fig3b.png", old=DECK + "slide15_variance_explained.png",
         lines=["NE: ME alone explains 0.40 of the variance; ME added last adds 0.24, events and licks under 0.01",
                "DA: events alone 0.40; added last, events add 0.11, licks 0.044, ME 0.015",
                "Variance explained in parts of each session left out of the fit"],
         ask="Does movement between trials predict the signals during trials?",
         main="A double dissociation in one model. For NE, motion energy carries what the task events carry and "
              "more. For DA, task events carry it and motion energy adds almost nothing.",
         transition="This regression is fitted on the whole session, where movement and task events coincide, so "
                    "it has to divide shared variance between them. A stricter test: learn how each signal "
                    "follows movement where there is no trial at all, then ask what that predicts inside the "
                    "trial.",
         notes="NE 9 mice, 111 fits; DA 15 mice, 392 fits; 258 sessions. Fig 3b."),
    dict(title="A movement model fitted only on time between trials",
         fig="fig3c_example.png", old="fig3c.png",
         lines=["Linear regression (ridge), one fit per recording site and session",
                "Inputs: motion energy and lick rate. The signal at each moment is a weighted sum of both, from "
                "3.35 s before that moment to 1.35 s after it (12 weights each)",
                "Fitted only on time between trials (gray): from 3 s after the outcome to 0.5 s before the next "
                "go cue, about 43 min per session",
                "Prediction: the fitted weights applied to the movement of the whole session. Trials were not in "
                "the fit, so the prediction during a trial is a test",
                "Recorded minus predicted is averaged per session, then per site, then per mouse"],
         main="How the movement model works. It learns the relation between movement and each signal from time "
              "between trials only, and is then asked to predict the signal during trials from the movement "
              "there. Whatever the signal does beyond the prediction is not explained by movement as it relates "
              "to the signal between trials.",
         notes="Example: session 818586_2026-01-29, 45 s, fitted here as stage 3 fits it. 557 site x session "
               "fits, 258 sessions in the full analysis. The weights are 12 smooth bumps (raised cosines) per "
               "input, ridge 0.001. Caveat: the first 3.35 s of each fitted stretch read movement from the "
               "outcome period, and the last 0.85 s read movement after the next go cue. A stricter fitting "
               "time (6.4 s after the outcome to 1.4 s before the cue) is shown two slides on."),
    dict(title="The fitted weights: NE follows motion energy within a fraction of a second",
         fig="fig3c.png", old="stage3/between_trial_kernel.png",
         lines=["NE: the weight on motion energy peaks 0.1 s after the movement (0.10 z per SD of motion energy)",
                "DA: weights on motion energy stay within ±0.02; its largest weights are on licking, around the lick",
                "Left: the two fitting times compared later, between trials (used here) and far from trials"],
         main="What the model learned between trials: NE has one large, fast weight on motion energy. DA has "
              "small weights on motion energy and a brief one on licks.",
         notes="Mean and SEM over mice of the per-session weights. NE 9 mice, DA 15. Fig 3c."),
    dict(title="Around the go cue movement predicts most of NE and little of DA",
         fig="fig3d.png", todo="Go-cue-aligned NE and DA: recorded trace and the trace predicted from movement",
         lines=["Recorded minus predicted, 0 to 2 s after the cue: DA +0.56 z (15 of 15 mice), NE +0.11 z (8 of 9)",
                "NE's first peak is about 0.45 z above the prediction; from 2 to 6 s NE matches it (−0.03 z)"],
         main="Applied to trials, the between-trial model predicts NE's level through the trial but not its "
              "first peak after the cue. It predicts almost none of DA.",
         notes="NE 9 mice, 106 sessions; DA 15 mice, 258 sessions. New panel, Fig 3d."),
    dict(title="In the task NE's level matches the movement prediction; DA is above it in 15 of 15 mice",
         fig="fig3e.png", old=DECK + "slide17_between_trial_model_offset.png",
         lines=["Recorded minus predicted, go cue to outcome and outcome to 2 s",
                "NE: +0.04 and +0.07 z (not significant)",
                "DA: +0.32 and +0.44 z (15 of 15 mice)",
                "NE variance predicted in the task: 0.38; 0.19 when the model is fitted only far from trials"],
         main="The summary per mouse. NE in the task is at the level its movement predicts. DA is above it in "
              "every mouse, with either fitting time.",
         notes="Fig 3e. Fitted far from trials: from 6.4 s after the outcome to 1.4 s before the next go cue. The "
               "offsets hold with every fitting time; the variance predicted depends on it."),
    dict(title="Summary: DA, NE and movement", bullets=[
        "NE rises with every movement, in the task and between trials",
        "NE follows motion energy over the whole session, also outside licking",
        "A movement model fitted between trials predicts NE's level during trials, not its first peak after the cue",
        "DA rises at the go cue and the reward, above what movement predicts",
        "To do: check for a fiber movement artifact with the isosbestic channel"],
        ask="DA is above the movement prediction through the trial. What sets its level?",
        main="NE is largely a movement signal with an extra response at the cue. DA is a task signal that "
             "movement does not explain.",
        transition="DA sits above the movement prediction already before the outcome, and it is known to follow "
                   "expected reward before the cue. The next section asks where that level comes from."),

    # ---- 2: DA before the go cue
    dict(kind="section", section=1,
         main="Section 2 asks what sets DA's level before the go cue: movement, earlier rewards, or expected "
              "reward itself."),
    dict(title="Before the go cue DA is higher when expected reward is higher",
         fig="fig4a.png", old="t_psth_q.png", todo="Go-cue-aligned DA and NE, trials split in three by expected reward",
         lines=["DA before the cue: −0.34, −0.23 and −0.03 z for low, middle and high expected reward",
                "NE: −0.20, −0.21 and −0.15 z"],
         ask="Is this expected reward, or what recent rewards leave behind?",
         main="The starting observation: DA before the go cue is ordered by expected reward. NE is not.",
         transition="Expected reward is high when rewards were recent. So this ordering could be a signal of "
                    "expected reward, or it could be whatever recent rewards leave in DA. First, how long does a "
                    "reward stay visible in DA?",
         notes="DA 24 sites, 251 sessions, 15 mice; NE 10 sites, 105 sessions, 9 mice. Fig 4a. Expected reward: the "
               "behavioral model's value of the chosen side, split in thirds within the session."),
    dict(title="After a reward DA stays raised for many seconds",
         fig="fig4b.png", todo="Outcome-aligned DA, NE, lick rate and motion energy out to 20 s, rewarded and unrewarded",
         lines=["DA, rewarded minus unrewarded: +0.45 z at 2 to 5 s, +0.28 at 5 to 10 s, +0.12 at 10 to 20 s "
                "(15 of 15 mice). The first peak of DA and NE is cut off",
                "Motion energy: +0.46, +0.18, +0.01. NE: +0.24, +0.08, −0.04",
                "Each trial ends at the next go cue: 28 % of trials remain at 10 s, 3 % at 20 s",
                "Lick rate per 50 ms bin, not smoothed: the first bin is the choice lick"],
         main="A reward leaves DA raised for longer than the gap to the next trial, and for longer than licking "
              "and motion energy stay raised.",
         notes="258 sessions, 54,025 rewarded and 61,098 unrewarded trials; DA 15 mice, NE 9. New panel, Fig 4b."),
    dict(title="DA before the cue depends on the time since the last reward",
         fig="fig4c.png", old=DECK + "slide29_precue_by_previous_outcome.png",
         lines=["DA after a reward: +0.40 z at 5 to 6 s, +0.11 z at 13 to 20 s (15 of 15 mice)",
                "ME: +0.22 z at 5 to 7 s, gone by 13 s. NE: raised in one time bin only",
                "Each point is drawn at the median time of its trials; the last covers 20 to 60 s (median 24 s, "
                "2 % of trials)"],
         ask="Is it the time since the reward, or the number of trials since it?",
         main="So the level before the next go cue depends on how long ago the last reward was.",
         transition="Time since the last reward and trials since the last reward go together. A learned value "
                    "is updated once per trial; a leftover of the reward response decays in seconds. The two "
                    "can be separated because trial lengths vary.",
         notes="DA 15 mice, NE 10, ME 15. Fig 4c. Time since the previous outcome is one interval: the previous "
               "trial was responded, and the time runs from its outcome to this go cue. Its distribution starts "
               "at 5 s and falls off smoothly, with no sharp upper edge: median 7.6 s, 99 % under 27 s. The 20 to "
               "60 s bin is mostly from a few mice (99th percentile 19 to 49 s across mice). Bin positions: median "
               "of the DA trials in each bin (fig4.bin_medians)."),
    dict(title="At equal time since the last reward, the number of trials since it does not matter",
         fig="fig4_trials_seconds.png",
         lines=["Left: the lines for 1 to 6 trials since the last reward fall on one curve of time",
                "Right: within a time bin DA is flat across trials (−0.002 z per trial, not significant)",
                "Time alone accounts for 87 % of the variation between these points, trial number alone for 41 % "
                "(15 of 15 mice)",
                "A decay in seconds, fitted on other sessions, reproduces 85 % of it. A decay in trials does "
                "worse than a flat line in 10 of 15 mice"],
         ask="Can the summed traces of past rewards predict DA before every go cue?",
         main="Time matters and trial number does not. Whatever a reward leaves in DA runs on a clock in "
              "seconds.",
         transition="If each reward leaves a trace that decays in seconds, then the level before any go cue "
                    "should be the sum of the traces of all earlier rewards. That is a model we can fit and "
                    "test on sessions it has not seen.",
         notes="DA before the go cue minus the session mean, 15 mice, 296 sessions. Cells with 10 or more trials "
               "per mouse; points with 12 or more mice. Slope per trial at fixed time: −0.002, 10 of 15 mice "
               "negative, p 0.49. Slope per e-fold of time at fixed trials: −0.28 z, 15 of 15. "
               "Shares are per mouse over its 19 to 26 points, each point counted once (fig4.trials_seconds_shares): "
               "time bin alone 0.87, trial number alone 0.41, both 0.94. Left-out-session predictions against the "
               "points: decay in seconds 0.85 (0.69 to 0.97), decay in trials −0.18 (below 0 in 10 mice), seconds "
               "better in 15 of 15. Added to the other: time 0.52 (0.30 with time labels shuffled), trial number "
               "0.07 (0.04 shuffled; 11 of 15, p 0.035), so a small part may belong to trial number. "
               "Over single trials the same models explain 0.19 and 0.14 of the variance of left-out sessions "
               "(15 of 15). That gap is small because most single-trial variance is noise and most trials sit "
               "where the two clocks agree (one trial back, a few seconds back); the points weight the places "
               "where they disagree. In one model, trials add nothing to a free-shaped decay in seconds "
               "(−0.001, p 0.93) and 0.014 to a single exponential (15 of 15), which may be the slow part a "
               "single exponential misses. Slides only, not in the assembled figure."),
    dict(title="A model: every past outcome leaves a decaying trace, and the traces add",
         fig="fig4d.png", old="t4_example.png",
         lines=["Linear regression, one fit per mouse over all its sessions. One value per trial: mean DA in the "
                "1 s before the go cue, minus the session mean",
                "Each outcome in the last 300 s adds a trace that depends only on the time since it. Three trace "
                "shapes are fitted: after a reward, after no reward, after no response",
                "The shapes are free: 16 points from 5 to 300 s. A go cue never comes sooner than about 5 s "
                "after an outcome, so nothing is estimated before 5 s",
                "Prediction: fitted on four fifths of a mouse's sessions, then applied to the outcome times of "
                "the left-out fifth"],
         main="How the past-reward model works. It knows only when earlier outcomes happened. It learns one "
              "curve per outcome type from most of a mouse's sessions and predicts the level before each go cue "
              "in the remaining sessions by adding the curves up.",
         notes="Mouse 800886. Fig 4d. In this example the prediction uses the mouse's traces fitted on all its "
               "sessions; every prediction on the following slides is for left-out sessions. The model also has "
               "a linear trend over trial number within the session. A mouse with two DA sites has both in its "
               "fit, each site and session with its own mean removed."),
    dict(title="Only rewards leave a trace, and only in DA does it last",
         fig="fig4e.png", old=DECK + "slide30_reward_tail_kernels.png",
         lines=["DA: +0.43 z at 5 s after a reward, +0.04 z at 36 s",
                "ME: +0.27 z at 5 s, gone by about 15 s. NE: within ±0.05 z after 7 s"],
         main="The fitted curves. A reward adds to DA for tens of seconds. An unrewarded trial or a missed trial "
              "adds almost nothing. NE has no such trace.",
         notes="DA 15 mice (296 sessions), NE 10 (132), ME 15 (258). Fig 4e."),
    dict(title="The reward trace in DA decays with a time constant of about 7 s, plus a slower part",
         fig="fig4_exponential.png",
         lines=["One exponential fitted to each mouse's trace: time constant 6.6 s (median; middle half of the "
                "mice 5.4 to 9.2 s)",
                "It misses a slower part from 20 to 50 s; two exponentials follow the trace",
                "Predicting left-out sessions: free shape 0.191 of the variance, one exponential 0.183, "
                "two exponentials 0.192"],
         main="The trace is close to an exponential decay of about 7 s, with a smaller slow part. One number "
              "describes most of it.",
         notes="DA, 15 mice. Curves: mean over mice of each mouse's fit to its own trace. The two-exponential fit "
               "to the trace has medians of 2.9 s and 22 s. The time constants depend on how they are fitted: "
               "with exponentials fitted to the data directly, one time constant for all three outcome types, "
               "the single one is 9.9 s and the pair is 6.0 s and 94 s. The split into two is poorly "
               "constrained. Free shape beats one exponential in 11 of 15 mice (p 0.015) and ties with two. "
               "Slides only, not in the assembled figure."),
    dict(title="The summed traces predict DA after runs of rewards and of omissions",
         fig="fig4f.png", old="t5_streaks.png",
         lines=["Predicted for sessions left out of the fit",
                "Recorded against predicted: slope 1.01, r 0.99 (median over mice)",
                "From the last outcome alone: slope 1.31"],
         ask="Do the summed traces account for DA's relation to expected reward?",
         main="Traces add. DA keeps climbing over five rewards in a row, as the sum predicts and as the last "
              "outcome alone does not.",
         transition="The model was never told about expected reward. Expected reward is high after several "
                    "recent rewards, which is when the summed traces are high. Is that enough to produce the "
                    "ordering by expected reward we started with?",
         notes="DA 15 mice. Fig 4f."),
    dict(title="The summed traces account for DA's relation to expected reward",
         fig="fig5a.png", old="t6_q_bins.png",
         lines=["Recorded and predicted overlap for expected reward from 0 to 0.7",
                "Above 0.7 DA is 0.06 z over the prediction"],
         main="Sorted by expected reward, DA before the cue is where the summed traces put it, for most of the "
              "range.",
         notes="110,461 trials, 251 sessions, DA 15 mice. Fig 5a."),
    dict(title="At equal time since the last reward, earlier rewards predict the remaining difference, "
               "except in the first 8 s",
         fig="fig5b.png", old="t7_time_by_q.png",
         lines=["Top: at every time since the last reward DA is higher when expected reward is higher: "
                "0.30 z between high and low at 5 to 8 s, 0.12 to 0.04 z later",
                "The model predicts a difference too (dashed): trials with high expected reward had more "
                "rewards before the last one",
                "Bottom: from 8 s on the model predicts all of it (remainder within ±0.02 z, not significant)",
                "At 5 to 8 s it predicts half: 0.15 z remains between high and low (15 of 15 mice)"],
         ask="Rewards are followed by licking. Is the trace movement?",
         transition="The trace is tied to rewards, and rewards are followed by licking. Section 1 showed DA has "
                    "weights on licking. Is the trace a movement signal?",
         main="A direct test of whether expected reward adds anything beyond past rewards. From 8 s after a "
              "reward it does not. In the first 8 s the groups differ by 0.15 z more than the model predicts, "
              "and that part is not explained.",
         notes="15 mice. Fig 5b. High minus low expected reward by time bin (5-8, 8-12, 12-20, 20-40, over 40 s): "
               "recorded 0.30, 0.12, 0.10, 0.07, 0.04; predicted 0.15, 0.11, 0.10, 0.09, 0.04; remainder 0.15 "
               "(p 0.0001), 0.01, −0.00, −0.01, 0.00 (p 0.36 to 0.95). At 5 to 8 s the previous trial was "
               "rewarded, so low expected reward here means that reward was a surprise: DA is 0.11 z below "
               "the prediction after a surprising reward and 0.04 z above it after an expected one. Possible "
               "readings, none tested: a signal of expected reward visible only soon after a reward; traces "
               "that do not simply add when rewards come in quick succession; licking, which differs with "
               "expected reward in these seconds."),
    dict(title="Licking accounts for half of the first 10 s after a reward; motion energy for none",
         fig="fig5c.png", old="t2_lick_kernels.png",
         lines=["DA 5 to 10 s after a reward: 0.29 z; 0.12 z with licks in the model (15 of 15 mice); 0.26 z with ME",
                "From 15 to 50 s neither changes it"],
         main="Part of the early trace goes with the licking that follows a reward. The trace beyond 15 s does "
              "not go with licking or with motion energy.",
         notes="DA, sessions with usable ME, 15 mice. Fig 5c."),
    dict(title="Past rewards carry most of DA's relation to expected reward; movement carries little",
         fig="fig5d.png", old="t11_movement_control.png",
         lines=["Slope alone: 0.54. With movement: 0.44. With past rewards: 0.09. With both: 0.07",
                "* Movement here is three numbers per trial. A movement model as flexible as the reward "
                "model has not been tried"],
         main="In one number per mouse: the slope of DA before the cue on expected reward falls from 0.54 to "
              "0.09 once past rewards are in the model. Movement takes it only to 0.44.",
         notes="159,071 site-trials, 251 sessions, 15 mice. Fig 5d. The 0.09 that remains is positive in 13 of 15 "
               "mice (p 0.0006). Regression per site and session: DA in the 1 s before the go cue on expected "
               "reward and position in the session, plus the covariates named. Movement is three numbers per "
               "trial. Motion energy before the go cue: mean in the same 1 s window as the DA. Time since the "
               "last lick: log seconds from the previous trial's last lick to this go cue. Licks since the "
               "previous choice: the count between the previous trial's choice and this go cue. Past rewards: "
               "the past-reward model's prediction for left-out sessions."),
    dict(title="Summary: DA before the go cue", bullets=[
        "DA before the cue follows expected reward; NE does not",
        "A reward leaves DA raised with a time constant of about 7 s, set in seconds and not in trials; "
        "successive rewards add",
        "That sum accounts for most of DA's relation to expected reward (slope 0.54 to 0.09)",
        "In the first 8 s after a reward a difference by expected reward remains (0.15 z)",
        "This is reward rate over seconds. The analysis cannot say whether it is a signal or a leftover",
        "To do: a movement model of equal flexibility; isosbestic check of the slow decay"],
        ask="DA before the cue carries past rewards. What does that do to RPE measured against a baseline?",
        main="Most of what looks like expected reward in DA before the cue is the summed, decaying trace of "
             "recent rewards.",
        transition="RPE at the outcome is usually measured after subtracting the level before the cue. If that "
                   "level already depends on expected reward, the subtraction can make or remove a grading by "
                   "RPE. The last section looks at RPE in NE and DA with that in mind."),

    # ---- 3: RPE at the outcome
    dict(kind="section", section=2,
         main="Section 3 asks whether NE and DA are graded by RPE within rewarded and within unrewarded trials, "
              "and how much of that grading is movement or baseline."),
    dict(title="Within an outcome, RPE is expected reward with the sign reversed",
         fig="fig6a.png", old="m1_expectation.png",
         lines=["Rewarded trials: RPE = 1 − expected reward", "Unrewarded trials: RPE = −expected reward"],
         main="Within rewarded trials, or within unrewarded trials, RPE and expected reward are the same "
              "variable with opposite sign. Anything that depends on expected reward before the outcome "
              "therefore shows up as a slope on RPE.",
         notes="Fig 6a."),
    dict(title="NE after the choice is larger the less reward was expected",
         fig="fig6b.png", old="m2_ne.png",
         lines=["0 to 2 s after the choice, highest minus lowest RPE group: +0.19 z rewarded, +0.10 z unrewarded "
                "(9 of 9 mice each)",
                "NE before the cue differs little between groups (0.05 to 0.07 z)"],
         ask="NE follows movement. Does movement differ between the RPE groups?",
         main="NE is graded by RPE within rewarded and within unrewarded trials, and the grading is not there "
              "before the cue.",
         transition="Section 1 showed that NE follows movement. Before reading this as RPE, we need to know "
                    "whether the mouse moves differently in the six groups.",
         notes="10 sites, 9 mice. Fig 6b. Six groups: thirds of RPE within unrewarded and within rewarded trials."),
    dict(title="Licking falls with RPE while NE rises; motion energy does not change",
         fig="fig6c.png", todo="Lick rate and motion energy in the same six RPE groups, choice-aligned",
         lines=["Lick rate 0 to 2 s, highest minus lowest RPE group: −0.45 licks/s rewarded (0 of 9 mice positive), "
                "−0.25 unrewarded (1 of 9)",
                "Motion energy: +0.03 and +0.01 (not significant)"],
         ask="How much of NE's grading does that movement predict?",
         main="Movement does differ between the groups, but in the wrong direction to produce NE's grading: "
              "licking falls where NE rises, and motion energy is flat.",
         transition="Averages of movement do not settle it, because NE's relation to licking and to motion "
                    "energy has its own time course. So we take movement out of NE in three different ways and "
                    "ask what is left of the grading each time.",
         notes="9 NE mice, 105 sessions, 47,223 trials. New panel, Fig 6c. Per trial over all 15 mice the lick "
               "slope on RPE is −1.57 rewarded, −0.79 unrewarded."),
    dict(kind="diagram", title="Three ways to take movement out of NE's response",
         lines=["The RPE slope: per site and session, NE's mean 0 to 2 s after the choice is regressed on RPE, "
                "within rewarded and within unrewarded trials. One slope per mouse"],
         boxes=[("Movement model",
                 ["The model of section 1: NE predicted from motion energy and lick rate, with weights fitted "
                  "only on time between trials",
                  "Its prediction is subtracted from NE in every trial",
                  "RPE slope of what remains"]),
                ("Movement covariates",
                 ["Each trial's movement is added to the regression: motion energy 0 to 2 s after the choice, "
                  "motion energy before the cue, number of licks",
                  "RPE slope with those in the model"]),
                ("Matched trials",
                 ["Within a session and outcome, trials are sorted by movement: motion energy before the cue, "
                  "motion energy and licks after the choice, three levels each",
                  "Trials are weighted so that every RPE level has the same mix of movement",
                  "RPE slope on those trials (80 % kept)"])],
         footer=["The first uses the relation between movement and NE learned outside the task. The second lets "
                 "the trials set that relation. The third assumes no relation and compares like with like"],
         main="Three controls with different assumptions. If the grading survives all three, it does not "
              "depend on how movement is modeled.",
         notes="Stage 4 section 4. The regression also has a term for the position of the trial in the session. "
               "Movement model: 12 smooth weights each for motion energy and lick rate, 1.35 s before to 3.35 s "
               "after, ridge, fitted from 3 s after the outcome to 0.5 s before the next go cue."),
    dict(title="Movement predicts a third to a half of NE's difference between high and low RPE",
         fig="fig6d.png", todo="Choice-aligned NE for the highest and lowest RPE group: recorded, predicted from movement, remainder",
         lines=["Predicted from movement: the model of section 1. Per site and session NE is predicted from "
                "motion energy and lick rate, with weights fitted only between trials",
                "The predicted trace is cut around each choice and averaged per RPE group, like the recorded "
                "one. Remainder = recorded minus predicted",
                "Rewarded, highest minus lowest RPE group, 0 to 2 s: recorded +0.19 z, predicted from movement "
                "+0.07, remainder +0.13 (8 of 9 mice)",
                "Unrewarded: +0.10, +0.04, +0.05 (7 of 9 mice)"],
         main="The first control, shown on the traces. The movement in each group predicts part of NE's "
              "difference between high and low RPE. Most of it remains on rewarded trials.",
         notes="9 mice, 105 sessions, 31,694 trials. New panel, Fig 6d."),
    dict(title="About a third of NE's RPE slope on rewarded trials goes with movement",
         fig="fig6e.png", old=DECK + "slide21_rpe_slope_movement_controls.png",
         lines=["The three controls as slopes, one dot per mouse. Left: NE as recorded. Right: with the level "
                "before the cue subtracted",
                "Rewarded: 0.29; 0.23 with movement covariates, 0.19 with the movement model, "
                "0.26 on trials matched for movement (9 of 9 mice each)",
                "Unrewarded: 0.11; 0.10, 0.06, 0.17",
                "Unrewarded with the level before the cue subtracted: 0.22; 0.02, 0.04, 0.09 (not detected)"],
         ask="Is the grading a response to the outcome? Then it should not begin before it",
         main="Three ways of taking movement out agree for rewarded trials: the slope shrinks by about a third "
              "and stays in every mouse. For unrewarded trials the answer depends on the method.",
         transition="One more check on what this slope is. If it is a response to the outcome, it cannot be "
                    "there before the outcome is known.",
         notes="9 mice, 105 sessions, 47,233 trials; matching keeps 80 % of trials. Fig 6e."),
    dict(title="On rewarded trials NE's RPE slope begins after the outcome",
         fig="fig6f.png", old=DECK + "slide22_rpe_slope_timecourse_rt03.png",
         lines=["Plotted: the RPE slope of the last slide, computed at each moment around the choice instead of "
                "over 0 to 2 s",
                "On all trials the slope is +0.39 already 0.2 s before the outcome (9 of 9 mice), which a response "
                "to the outcome cannot be",
                "In most trials the choice comes within 0.3 s of the go cue, so the response to the cue falls in "
                "that time. On trials with a reaction time above 0.3 s the slope is +0.01 before the outcome "
                "and rises after it"],
         ask="How large is RPE next to movement in NE?",
         main="Once the go cue and the outcome are separated in time, NE's grading by RPE is absent before the "
              "outcome and appears after it. It is a response to the outcome.",
         transition="So the grading is real, it is not movement, and it starts at the outcome. The remaining "
                    "question is one of size: NE is mostly a movement signal, so how big is the RPE part "
                    "beside it, and how much do the two overlap?",
         notes="All: 111,805 trials; RT > 0.3 s: 15,898 trials (14 %), 246 sessions. Fig 6f. The slow trials are a "
               "selected 14 %, which is why their curve is noisy."),
    dict(title="Movement explains far more of NE's response than RPE; half of RPE's part is its own",
         fig="fig6_shared.png",
         lines=["NE's response 0 to 2 s after the outcome, trial to trial within an outcome. Movement: the "
                "response predicted by the movement model",
                "Rewarded: movement explains 32 % of the variance, RPE 3.6 %. Movement only 30 %, shared 1.9 %, "
                "RPE only 1.8 % (9 of 9 mice)",
                "Unrewarded: movement 48 %, RPE 0.8 %; RPE only 0.2 %",
                "The same split of the slope, rewarded: 0.28 in total, 0.09 predicted by movement, 0.18 not"],
         main="What is shared and what is each one's own. Movement carries about a third to a half of NE's "
              "trial-to-trial response; RPE carries a few percent, and about half of that does not overlap "
              "with movement.",
         notes="New analysis, computed on the laptop from the stored trial table and session records; not yet "
               "rerun on Code Ocean. 47,233 trials, 105 sessions, 10 sites, 9 mice. Per mouse and outcome, site "
               "and session means removed: R² of the response by the movement prediction alone, by RPE alone, "
               "and by both. Movement only = both minus RPE alone; RPE only = both minus movement alone; "
               "shared = the rest. Shared is positive in 8 of 9 mice on rewarded trials (p 0.07). "
               "Slides only, not in the assembled figure."),
    dict(title="NE: RPE coding holds although NE is strongly related to movement", bullets=[
        "After the outcome NE is larger the less the reward was expected, within rewarded trials, in 9 of 9 mice",
        "Movement does not produce this: licking goes the other way and motion energy is flat",
        "Three ways of taking movement out leave two thirds or more of the slope (0.29 to between 0.19 and 0.26)",
        "The grading begins at the outcome, not before it",
        "RPE is a small signal beside movement: 3.6 % of NE's response against 32 %",
        "On unrewarded trials the answer depends on the method",
        "With switching in the model the grading is unchanged (0.29 to 0.23, 9 of 9 mice)"],
        ask="Is DA graded by RPE in the same way?",
        main="NE has a grading by RPE on rewarded trials that movement does not account for, on top of a much "
             "larger movement signal.",
        transition="DA is the signal RPE is usually assigned to. The same six groups for DA."),
    dict(title="DA in six RPE groups: an offset before the cue, one level after an omission",
         fig=[["fig7a.png", "fig7b.png"]], old="m3_da.png",
         lines=["Before the cue DA is higher with higher expected reward: +0.35 z (rewarded), +0.38 z (unrewarded)",
                "After an omission every group reaches −0.59 to −0.61 z",
                "With the level before the cue subtracted, the omission dip looks graded"],
         ask="Where does the offset before the cue come from?",
         main="For DA the groups already differ before the cue. As recorded, the dip after an omission is the "
              "same in every group. Subtract the level before the cue and it looks graded by RPE.",
         transition="So whether DA's omission dip is graded depends on the baseline. The offset between groups "
                    "before the cue is the ordering by expected reward of section 2.",
         notes="24 sites, 15 mice. Fig 7a-b. The unrewarded groups separate again from about 2 s; that is taken "
               "up three slides on."),
    dict(title="The offset before the cue is the trace of past rewards",
         fig="fig7c.png", todo="DA before the cue per RPE group, with the level predicted from past rewards",
         lines=["Predicted from past rewards: the model of section 2. Each mouse's reward traces, fitted on its "
                "other sessions, are summed over the outcomes before each go cue",
                "DA before the cue, highest minus lowest RPE group: −0.35 z rewarded, −0.38 z unrewarded",
                "Predicted from past rewards: −0.31 and −0.34 z, 89 % of the difference"],
         main="The past-reward model of section 2 predicts nine tenths of the offset between RPE groups before "
              "the cue.",
         notes="DA 15 mice, 251 sessions, 111,766 trials. New panel, Fig 7c."),
    dict(title="On unrewarded trials DA's RPE slope changes sign with the baseline",
         fig="fig7d.png", old=DECK + "slide31_tail_removed_rpe_slopes.png",
         lines=["DA as recorded: −0.245. Past-reward prediction subtracted: +0.172 (13 of 15 mice). "
                "Level before the cue subtracted: +0.275 (15 of 15)",
                "Motion energy does the same: +0.004, +0.158, +0.209",
                "DA on rewarded trials: −0.54 as recorded; −0.14 and −0.01 with a baseline subtracted "
                "(not significant)"],
         ask="Which baseline is right? Does the dip depend on where DA started?",
         main="The sign of DA's RPE slope on unrewarded trials is set by the choice of baseline. Motion energy, "
              "which is not an RPE signal, behaves the same way under the same subtraction.",
         transition="Subtracting a baseline is right if the response adds to wherever DA started. If instead "
                    "DA falls to a fixed level, the subtraction puts the baseline into the response with its "
                    "sign reversed.",
         notes="110,461 trials, 251 sessions; DA 15 mice, NE 9, ME 15. Fig 7d."),
    dict(title="After an omission DA falls to the same level wherever it started",
         fig="fig7e.png", todo="Lowest DA after an omission against the level DA started from, per mouse",
         lines=["Trials in fifths by the level predicted from past rewards: the level before the outcome "
                "rises by 0.34 z across fifths (15 of 15 mice)",
                "Lowest level 0 to 2 s after the omission: −0.88, −0.89, −0.90, −0.88, −0.84 z (not significant)",
                "Subtracting a starting level then makes the dip look graded. A lower limit of the sensor "
                "would give the same picture"],
         ask="Do past rewards and the omission level fit one description?",
         main="DA after an omission goes to one level whatever it started from. So the graded dip after "
              "baseline subtraction is the baseline, not the response.",
         transition="Two findings now: rewards leave traces that add, and an omission takes DA to one level. "
                    "Put together they make a prediction: after the dip, DA should come back to wherever the "
                    "past rewards put it.",
         notes="58,466 unrewarded trials, 251 sessions, 15 mice. New analysis, Fig 7e."),
    dict(title="One description: DA rides on the traces of past rewards, except in the dip after an omission",
         fig="fig7_schematic.png",
         lines=["Each reward adds a trace that decays over about 7 s, and the traces add (section 2)",
                "A reward response rides on that level",
                "After an omission DA falls to one level wherever it started, then returns to the level the "
                "past rewards predict",
                "Drawn with the measured sizes. A sketch, not data"],
         main="One picture for DA: a slowly decaying level set by past rewards, a reward response on top of "
              "it, and after an omission a fall to a fixed level followed by a return to the past-reward "
              "level.",
         notes="Sketch only. Sizes used: a trace of 0.43 z at 5 s decaying with 6.6 s, a level of −0.88 z after "
               "an omission. The response to the go cue is left out. This has not been fitted as a single "
               "model; the next slide tests its one new prediction."),
    dict(title="The past-reward level leaves DA in the omission dip and is back by 3 s",
         fig=[["fig7_joint_traces.png", "fig7_joint_slope.png"]],
         lines=["Dashed: the level predicted from the outcomes before this trial, if their traces keep decaying "
                "through it. This trial's own outcome is not in it",
                "Unrewarded: before the trial DA carries that level in full (slope 0.97); in the dip it does "
                "not (0.18); at 3 to 5 s it does again (0.86, 15 of 15 mice). The late divergence is reward "
                "history: 0.22 z recorded, 0.24 z predicted",
                "Rewarded: DA sits above the dashed line because of this trial's reward. Dotted adds that "
                "reward's trace from 5 s, where the model starts: the gap goes from 0.35 z to 0.02 z at 5 to "
                "8 s, and from 0.19 z to 0.00 z at 8 to 12 s",
                "Not explained: at 5 to 8 s after a reward DA is 0.12 z higher when expected reward was high "
                "(14 of 15 mice; 0.03 z at 8 to 12 s). After an omission the slope falls again, to 0.61 at 8 "
                "to 12 s"],
         ask="Does switching sides change these responses?",
         main="The test of the description. On unrewarded trials DA carries the past-reward level before the "
              "trial, loses it in the dip, and has it again by 3 s. On rewarded trials DA is that level plus "
              "the trace of the new reward.",
         notes="New analysis, computed on the laptop from stored tables; not yet rerun on Code Ocean. DA 15 mice, "
               "24 sites, 251 sessions, 110,422 trials. Dashed: each mouse's three traces summed over every "
               "outcome before the trial's go cue, evaluated at each moment of the trial; the trial's own "
               "outcome is left out. Dotted: the same plus the trace of the trial's own outcome. The model was "
               "fitted to levels before go cues, 5 s or more after the last outcome, so it has no value for the "
               "first 5 s after an outcome and the dotted line starts at 5 s. The traces are each mouse's fit "
               "to all its sessions, so neither prediction is held out. "
               "5 to 8 s after a reward, recorded minus dashed: 0.35 z (15 of 15); recorded minus dotted: "
               "0.02 z (10 of 15, p 0.21). By group, recorded minus dotted is +0.08, +0.02 and −0.04 z from "
               "high to low expected reward; high minus low 0.12 z (14 of 15, p 0.0001). This is the same "
               "leftover as the 0.15 z at 5 to 8 s in section 2. Unrewarded, 5 to 8 s: recorded minus dotted "
               "0.01 z. At 8 to 12 s after a reward: recorded minus dashed 0.19 z (15 of 15), minus dotted "
               "0.00 z; high minus low expected reward 0.03 z (p 0.15). At 8 to 12 s after an omission the "
               "groups are 0.06 z closer than predicted (13 of 15, p 0.003). "
               "Traces are cut at the next go cue: half the trials reach 7.6 s, a quarter 10 s, 7 % 15 s, so "
               "the later times hold only the trials with long gaps; each prediction is taken over the same "
               "trials. A mouse counts at a time with 20 or more trials of the group; a time is drawn with 12 "
               "or more mice. Slope after 5 s: unrewarded 0.75 at 5 to 8 s, 0.61 at 8 to 12 s (below the 3 to "
               "5 s slope in 13 of 15 mice, p 0.0006), 0.56 at 12 to 15 s; rewarded 1.29, 0.96, 0.88. Not "
               "tested: whether this is the trials with long gaps, or errors in the predicted level counting "
               "for more as the traces decay. Slope: DA on the dashed level over trials, per mouse, site and session means removed; "
               "adding the trial's own outcome does not change it. Windows: before = −2 to −1 s, dip = 0.5 to "
               "1.5 s, late = 3 to 5 s from the outcome. Unrewarded groups differ by 0.41 z before, 0.05 z in "
               "the dip, 0.22 z late. The slope swings around the choice (−0.3 to 0.3 s), where the fast "
               "response sits; that is not described here. Rewarded, 3 to 5 s: slope 1.56, so the new reward "
               "adds more when the earlier level is high. Licking after a reward also rises with expected "
               "reward. Slides only, not in the assembled figure."),
    dict(title="After a switch DA's reward response is smaller, although the model expected less",
         fig=["figS_switch_a.png", ["figS_switch_b.png", "figS_switch_c.png"]],
         lines=["Mice switch sides on 9 % of trials. On a switch the model's expected reward is 0.07, against "
                "0.51 after a stay, so RPE is larger",
                "Yet DA's reward response is smaller after a switch: 0.79 z against 1.21 (15 of 15 mice). At equal "
                "RPE, −0.24 z (0 of 15 positive). After no reward, no difference",
                "With switching in the model, DA minus the level before the cue has a positive RPE slope on "
                "rewarded trials: 0.23 (12 of 15 mice), 0.37 with movement. As recorded it stays negative",
                "NE's slope is unchanged: 0.29, then 0.23 and 0.20 (9 of 9 mice)"],
         ask="Do the outcome responses predict what the mouse does next?",
         main="Switch trials are where the model's expected reward is lowest, and DA's reward response is "
              "smallest there. Taking switching into account gives DA a positive RPE slope on rewarded trials "
              "once the level before the cue is removed. NE does not change.",
         transition="If DA's response after a switch is smaller, does the size of the outcome response go with "
                    "the mouse's next choice?",
         notes="New analysis, computed on the laptop from stored tables; not yet rerun on Code Ocean. Switch: the "
               "choice differs from the last responded trial's. 3 to 15 % per mouse; 11 % after no reward, 6 % "
               "after a reward. Trial model per site and session with ≥ 5 switches: DA 230 of 251 sessions, 15 "
               "mice; NE 96 of 105, 9 mice. Window 0 to 2 s. Supplementary figure, panels a to c. Alternative: "
               "on a switch the model's value of the chosen side may be wrong. A mouse that switches may expect "
               "reward on the new side, so its RPE would be smaller than the model's. The data cannot separate "
               "that from a smaller DA response after a switch."),
    dict(title="A larger DA response predicts staying; a larger NE response after no reward predicts switching",
         fig=[["figS_switch_d.png", "figS_switch_e.png"]],
         lines=["Left: the extra response on rewarded switch trials, relative to the model's RPE. DA −0.24 z (0 of 15 "
                "mice positive), first trial after a switch only; about 60 % goes with fewer licks; NE not different",
                "Right: log-odds of switching on the next trial per SD of the response 0 to 2 s, with expected "
                "reward and the last two rewards in the model",
                "DA: −0.46 after a reward (0 of 15 mice positive), −0.25 after no reward (3 of 15); with "
                "movement −0.29 and −0.38",
                "NE after no reward: +0.20 (9 of 9 mice), +0.13 with movement. After a reward: nothing"],
         main="The outcome responses go with the next choice beyond what the value model and the last two "
              "rewards carry: larger DA, the mouse stays; larger NE after an omission, the mouse switches.",
         notes="New analysis, laptop. Per mouse logistic regression within outcome: switch next ~ expected reward "
               "+ rewards 1 and 2 trials back + position in the session + response (z within site and session). "
               "Median 183 (DA) and 97 (NE) switches after a reward per mouse, 449 and 369 after no reward. Not "
               "done: a cross-validated version; reward history beyond two trials. Supplementary figure, panels "
               "d and e."),
    dict(title="Summary: RPE at the outcome", bullets=[
        "NE is graded by RPE within rewarded trials in 9 of 9 mice, with every movement method",
        "Movement accounts for about a third of that slope; RPE is a small part of NE beside movement",
        "On rewarded trials DA shows no positive RPE slope as recorded; minus the level before the cue it is "
        "positive once switching is in the model (0.23, 12 of 15 mice)",
        "DA's reward response is smaller after a switch; larger DA predicts staying, larger NE after no reward "
        "predicts switching",
        "On unrewarded trials the sign of DA's slope is set by the baseline",
        "DA fits one description: a level set by past rewards, a reward response on top, and after an "
        "omission a fall to one level and a return to the past-reward level"],
        main="NE carries a grading by RPE that movement does not remove. DA's grading within an outcome is not "
             "separable from its baseline, which carries past rewards."),

    # ---- the assembled figures
    dict(title="Figure 1", fig="fig1.png"), dict(title="Figure 2", fig="fig2.png"),
    dict(title="Figure 3", fig="fig3.png"), dict(title="Figure 4", fig="fig4.png"),
    dict(title="Figure 5", fig="fig5.png"), dict(title="Figure 6", fig="fig6.png"),
    dict(title="Figure 7", fig="fig7.png"),

    # ---- supplementary
    dict(title="Supplementary: left and right DA sites agree; choice side matters little",
         fig="figS_laterality.png",
         main="Averaging the left and right site of a mouse is safe: the two sides correlate above 0.9 and give "
              "the same slopes, and neither DA nor NE differs by the side of the choice in the mice with both "
              "sides.",
         notes="New analysis, computed on the laptop from stored tables; not yet rerun on Code Ocean. 9 of 15 DA "
               "mice have both sides (129 of 251 sessions). a: left-right correlation, whole-session trace 0.93, "
               "level before the go cue 0.90, response 0.96. b: slopes on the left and right site, none differs "
               "(p 0.43 to 0.65). c, d: contra minus ipsi choice. Mice with both sides: nothing differs. All 15 "
               "mice: the 0.5 to 2 s response after a reward is 0.17 z larger after a contra choice (11 of 15, "
               "p 0.018, one of 11 measures, uncorrected); it comes from the six mice with one site (0.35 z, 5 "
               "of 6), where contra against ipsi is also right against left spout. The RPE slopes and the slopes "
               "on expected reward and past rewards do not differ by choice side. e: NE, no difference; 8 of 9 "
               "mice have one site."),
    dict(title="Compared with Su et al. 2026: NE is higher after the go cue on switch trials, also at equal "
               "reaction time",
         fig=[["figS_su_compare_a.png", "figS_su_compare_b.png", "figS_su_compare_c.png"]],
         lines=["Their test on our data: mean 0 to 0.75 s after the go cue, switch minus stay",
                "NE: +0.13 z (9 of 9 mice); unchanged with reaction time or expected reward in the model; +0.05 "
                "with outcome and RPE too (8 of 9)",
                "DA: no switch effect alone (+0.05, n.s.); +0.54 at equal expected reward; none once outcome and "
                "RPE are in the model",
                "Switch trials are slower by about 100 ms (93 ms DA sessions, 117 ms NE sessions)"],
         main="The paper's NE result holds in our PL axons and is not a reaction-time effect. Part of it is the "
              "higher NE level before the go cue. DA has no switch effect beyond expected reward, outcome and "
              "RPE.",
         notes="Su et al., Nature 659 (2026): LC spikes 0 to 0.5 s, PL axons 0 to 0.75 s after the go cue, switch "
               "as the only regressor. Here per site and session (≥ 50 trials, ≥ 5 switches), mouse means, "
               "Wilcoxon over mice. DA 15 mice, 251 sessions; NE 9 mice, 105 sessions. Minus the level 1 s "
               "before the cue, NE switch alone is 0.09 (7 of 9, p 0.07). No isosbestic regressor, unlike the "
               "paper. New analysis, laptop; not yet rerun on Code Ocean. Supplementary figure, panels a to c."),
    dict(title="Compared with Su et al. 2026: before the go cue, and the change in choice likelihood",
         fig=["figS_su_compare_d.png", "figS_su_compare_e.png"],
         lines=["Before ignored go cues NE is higher (+0.11 z, 6 of 9 mice, n.s.), as in the paper; DA is lower "
                "(−0.12 z, 14 of 15)",
                "Before switches NE is higher (+0.07 z, 9 of 9 mice), also with the previous trial ignored and "
                "reaction time in the model. The paper tested only after the cue",
                "Change in choice likelihood (their Fig. 6h) uses choice and reward history only, not the next "
                "choice, so it follows RPE: NE slope +0.29 on rewarded trials (9 of 9), DA −0.23 (1 of 15 "
                "positive)"],
         main="NE before the go cue is raised on trials where the mouse will switch. The paper's change in "
              "choice likelihood repeats the RPE slopes; the test with the actual next choice is the earlier "
              "slide.",
         notes="Ignored: 2 s before the go cue, the paper's window; median 32 (DA) and 37 (NE) ignored go cues per "
               "session. Pre-cue switch term: level 1 s before the cue on responded trials, with expected reward, "
               "position and the past-reward prediction in the model. Change in choice likelihood: logit of "
               "repeating from a 10-lag history model minus logit of the current choice from a per-session "
               "logistic fit on Q_right − Q_left (in place of the paper's Q-learning softmax), centered per "
               "session; slope on the response 0 to 2 s, per mouse. All trials: NE 0.41 (9 of 9), DA 0.27 (13 "
               "of 15); unrewarded: NE 0.08 (8 of 9), DA −0.25 (3 of 15 positive). New analysis, laptop. "
               "Supplementary figure, panels d and e."),
]


# ---- building -----------------------------------------------------------------------------------------------
def _layout(prs, name):
    return next(l for l in prs.slide_layouts if l.name == name)


def _drop_slides(prs):
    ids = prs.slides._sldIdLst
    for sld in list(ids):
        prs.part.drop_rel(sld.rId)
        ids.remove(sld)


def _find(name, panels):
    for root in (panels or []) + [STORED]:
        p = os.path.join(root, name)
        if os.path.exists(p):
            return p
    return None


def _text(slide, lines, x, y, w, h, size=TEXT_PT, color=None, align=None, anchor=None):
    box = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = box.text_frame
    tf.word_wrap = True
    if anchor is not None:
        tf.vertical_anchor = anchor
    for i, line in enumerate(lines):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        r = p.add_run()
        r.text = line
        r.font.name, r.font.size = TEXT_FONT, Pt(size)
        if color is not None:
            r.font.color.rgb = color
        if align is not None:
            p.alignment = align
        p.space_after = Pt(4)
    return box


def _todo(slide, text, x, y, w, h):
    box = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(x), Inches(y), Inches(w), Inches(h))
    box.fill.background()
    box.line.color.rgb, box.line.width, box.line.dash_style = GREY, Pt(1), MSO_LINE.DASH
    box.shadow.inherit = False
    tf = box.text_frame
    tf.word_wrap, tf.vertical_anchor = True, MSO_ANCHOR.MIDDLE
    p = tf.paragraphs[0]
    p.alignment = PP_ALIGN.CENTER
    r = p.add_run()
    r.text = "Panel to come\n" + text
    r.font.name, r.font.size, r.font.color.rgb = TEXT_FONT, Pt(TEXT_PT), GREY


def _notes(slide, s):
    """Speaker notes: the main point, the transition to the next slide, then source and n."""
    parts = []
    if s.get("main"):
        parts.append("Main point: " + s["main"])
    if s.get("transition"):
        parts.append("Transition: " + s["transition"])
    if s.get("notes"):
        parts.append(s["notes"])
    if parts:
        slide.notes_slide.notes_text_frame.text = "\n\n".join(parts)


def _ask(slide, text):
    """The question that leads to the next slide, in a box along the bottom."""
    box = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(LEFT), Inches(ASK_Y), Inches(RIGHT - LEFT), Inches(ASK_H))
    box.fill.background()
    box.line.color.rgb, box.line.width = GREY, Pt(1)
    box.shadow.inherit = False
    tf = box.text_frame
    tf.word_wrap, tf.vertical_anchor = True, MSO_ANCHOR.MIDDLE
    p = tf.paragraphs[0]
    p.alignment = PP_ALIGN.CENTER
    r = p.add_run()
    r.text = text
    r.font.name, r.font.size, r.font.color.rgb = TEXT_FONT, Pt(ASK_PT), DARK


def _title_only(prs, s):
    slide = prs.slides.add_slide(_layout(prs, "Title Only"))
    t = slide.shapes.title
    t.left, t.top, t.width, t.height = Inches(LEFT), Inches(0.3), Inches(RIGHT - LEFT), Inches(1.05)
    t.text_frame.text = s["title"]
    t.text_frame.paragraphs[0].runs[0].font.size = Pt(TITLE_PT)
    return slide


def _figure_slide(prs, s, panels):
    slide = _title_only(prs, s)
    lines = s.get("lines", [])
    # ``fig``: one image, or a list of rows stacked top to bottom; a row is one image or a list side by side
    want = s.get("fig") or []
    rows = [[r] if isinstance(r, str) else list(r) for r in ([want] if isinstance(want, str) else want)]
    rows = [[_find(f, panels) for f in r] for r in rows]
    state = "new"
    if not rows or any(f is None for r in rows for f in r):            # not all redrawn yet: the old image
        old = _find(s["old"], panels) if s.get("old") else None
        rows, state = ([[old]], "old") if old else ([], "empty")
    top, bottom, left, right = 1.45, (ASK_Y - 0.15 if s.get("ask") else 7.25), LEFT, RIGHT
    aspects = []                                                        # per row: per-image width / height
    for r in rows:
        aspects.append([])
        for f in r:
            with Image.open(f) as im:
                aspects[-1].append(im.size[0] / im.size[1])
    # images in a row share a height, rows share a width; the block's aspect is width / total height
    aspect = 1 / sum(1 / sum(a) for a in aspects) if rows else None
    side = bool(lines) and aspect is not None and aspect < 1.5          # tall figure: text beside it
    text_h = 0 if (side or not lines) else sum(_line_h(l, right - left) for l in lines) + 0.2
    fx, fy, fw, fh = left, top, (7.0 if side else right - left), bottom - top - text_h
    if rows:
        w = min(fw, fh * aspect)
        px, y = (fx if side else fx + (fw - w) / 2), fy
        for r, a in zip(rows, aspects):
            h, x = w / sum(a), px
            for f, ai in zip(r, a):
                slide.shapes.add_picture(f, Inches(x), Inches(y), Inches(h * ai), Inches(h))
                x += h * ai
            y += h
        used_w, used_h = w, y - fy
    else:
        used_w, used_h = fw, min(fh, 4.6)
        _todo(slide, s.get("todo", s["title"]), fx, fy, used_w, used_h)
    if lines and side:
        _text(slide, lines, fx + used_w + 0.4, top + 0.2, right - (fx + used_w + 0.4), bottom - top - 0.2)
    elif lines:
        _text(slide, lines, left, fy + used_h + 0.12, right - left, text_h)
    return slide, state


def _line_h(line, width, size=TEXT_PT):
    """Height in inches of one paragraph of ``line`` at ``size`` pt in a box ``width`` inches wide (Arial: about
    0.5 em per character)."""
    per_line = max(1, int((width - 0.2) * 72 / (0.5 * size)))
    return (-(-len(line) // per_line)) * size * 1.2 / 72 + 4 / 72


def _bullet_slide(prs, s):
    slide = prs.slides.add_slide(_layout(prs, "Title and Content"))
    slide.shapes.title.text_frame.text = s["title"]
    if len(s["title"]) > 34:                                            # a long title stays on one line
        slide.shapes.title.text_frame.paragraphs[0].runs[0].font.size = Pt(TITLE_PT)
    body = slide.placeholders[1]
    tf = body.text_frame
    for i, b in enumerate(s["bullets"]):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.text = b
        p.space_after = Pt(10)
        if len(s["bullets"]) > 5 or s.get("ask"):
            p.runs[0].font.size = Pt(BULLET_PT_SMALL)
    if s.get("ask"):                                                    # keep the body clear of the box
        src = next(ph for ph in slide.slide_layout.placeholders if ph.placeholder_format.idx == 1)
        body.left, body.top, body.width = src.left, src.top, src.width
        body.height = Inches(ASK_Y - 0.15) - src.top
    return slide


def _section_slide(prs, s):
    """The outline: the three sections, the current one in black and the others in grey."""
    slide = _title_only(prs, dict(title="Outline"))
    y = 1.75
    for i, (name, question) in enumerate(SECTIONS):
        on = i == s["section"]
        box = slide.shapes.add_textbox(Inches(LEFT + 0.4), Inches(y), Inches(RIGHT - LEFT - 0.8), Inches(1.5))
        tf = box.text_frame
        tf.word_wrap = True
        for j, (text, size) in enumerate(((f"{i + 1}   {name}", 28), (question, 18))):
            p = tf.paragraphs[0] if j == 0 else tf.add_paragraph()
            r = p.add_run()
            r.text = text
            r.font.name, r.font.size, r.font.bold = TEXT_FONT, Pt(size), (on and j == 0)
            r.font.color.rgb = DARK if on else LIGHT
            p.space_after = Pt(6)
        y += 1.7
    return slide


def _diagram_slide(prs, s):
    """Boxes side by side, each a heading and a few lines; a line of text above and below."""
    slide = _title_only(prs, s)
    top = 1.45
    if s.get("lines"):
        h = sum(_line_h(l, RIGHT - LEFT) for l in s["lines"]) + 0.15
        _text(slide, s["lines"], LEFT, top, RIGHT - LEFT, h)
        top += h + 0.1
    foot = s.get("footer", [])
    foot_h = sum(_line_h(l, RIGHT - LEFT) for l in foot) + 0.15 if foot else 0
    bottom = (ASK_Y - 0.15 if s.get("ask") else 7.25) - foot_h - (0.1 if foot else 0)
    n, gap = len(s["boxes"]), 0.3
    w = (RIGHT - LEFT - gap * (n - 1)) / n
    for i, (head, body) in enumerate(s["boxes"]):
        x = LEFT + i * (w + gap)
        box = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(x), Inches(top), Inches(w), Inches(bottom - top))
        box.fill.background()
        box.line.color.rgb, box.line.width = GREY, Pt(1)
        box.shadow.inherit = False
        tf = box.text_frame
        tf.word_wrap, tf.vertical_anchor = True, MSO_ANCHOR.TOP
        tf.margin_left = tf.margin_right = Inches(0.18)
        tf.margin_top = Inches(0.15)
        for j, text in enumerate([head] + list(body)):
            p = tf.paragraphs[0] if j == 0 else tf.add_paragraph()
            p.alignment = PP_ALIGN.LEFT
            r = p.add_run()
            r.text = text
            r.font.name, r.font.size, r.font.bold = TEXT_FONT, Pt(18 if j == 0 else TEXT_PT), j == 0
            r.font.color.rgb = DARK
            p.space_after = Pt(10)
    if foot:
        _text(slide, foot, LEFT, bottom + 0.1, RIGHT - LEFT, foot_h)
    return slide


def build(template, out, panels=None):
    prs = Presentation(template)
    _drop_slides(prs)
    states = {"old": [], "empty": []}
    for s in SLIDES:
        kind = s.get("kind")
        if kind == "title":
            slide = prs.slides.add_slide(_layout(prs, "Title Slide"))
            slide.shapes.title.text_frame.text = s["title"]
            slide.placeholders[1].text_frame.text = s["sub"]
        elif kind == "section":
            slide = _section_slide(prs, s)
        elif kind == "diagram":
            slide = _diagram_slide(prs, s)
        elif "bullets" in s:
            slide = _bullet_slide(prs, s)
        else:
            slide, state = _figure_slide(prs, s, panels)
            if state in states:
                states[state].append(s["title"])
        if s.get("ask"):
            _ask(slide, s["ask"])
        _notes(slide, s)
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    prs.save(out)
    print(f"{len(SLIDES)} slides -> {out}")
    for k, label in (("old", "still showing the old image"), ("empty", "with an empty box")):
        print(f"{len(states[k])} slides {label}:")
        for m in states[k]:
            print("  ", m)
    for i, s in enumerate(SLIDES, 1):
        print(f"{i:3d}  {'[' + s['kind'] + '] ' if s.get('kind') else ''}{s.get('title', 'Outline: ' + SECTIONS[s.get('section', 0)][0])}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--template", required=True, help="PowerPoint file whose theme and layouts are used")
    ap.add_argument("--out", required=True)
    ap.add_argument("--panels", nargs="*", default=None,
                    help="folders of panel images, looked up in this order before the stored figures")
    a = ap.parse_args()
    build(a.template, a.out, a.panels)
