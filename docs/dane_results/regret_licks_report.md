# Regret licks: what they are, what they predict, and their DA / NE correlates

_Branch `remote/dane-r-regret-licks`. Started 2026-12-19. Code: `code/dane/analysis/regret_licks.py`,
`regret_licks_supp.py`, `code/dane/shared/regret_events.py`. Outputs: `/root/capsule/scratch/dane/regret_licks/`._

**Status: in progress.** Section 0 below was written and committed before any neural trace was looked at;
it is kept as written. The results sections follow once each has been checked independently.

A **regret lick** is a lick on the spout the mouse did NOT choose, made after an unrewarded choice and
before the next go cue.

## 0. Stated before the analysis (2026-12-19, before any neural data were drawn)

### The prediction under test (question 3)

Matt's prediction: dopamine (DA; dLight in lateral nucleus accumbens) or norepinephrine (NE; GCaMP in
locus coeruleus axons in prelimbic cortex) shows a very large negative reward prediction error (a dip
below the level of comparable trials) at some time around regret licks.

Three things overlap in time and have to be separated:

- (a) the ordinary dip after any unrewarded choice, which is locked to the outcome and lasts through the
  latencies at which regret licks occur;
- (b) signal locked to the regret lick itself;
- (c) movement: licks and body movement (motion energy, ME) drive both signals.

**Measures, fixed in advance.** Signals are the 20 Hz z-scored traces, not smoothed. "Failure" trials are
answered trials with no water, leaving out auto-water trials and the trial after one. A regret trial (R+)
has its first other-spout lick at latency L after the choice lick. Its comparison trials (R−) are failure
trials of the same session with no other-spout lick and no go cue until at least L + 1 s, matched on the
behavioural model's reward prediction error (or chosen value), the previous outcome and the time in the
session; they are aligned to the same latency L (a pseudo-event). The lick-aligned difference is R+ minus
matched R−. Two windows: **before** the lick (−0.5 to 0 s) and **after** it (0 to +1 s). Mice are the
unit: one value per mouse, Wilcoxon signed-rank across mice, mice negative / n.

**What counts as support** (all four):

1. *Sign.* The lick-aligned difference is negative for DA or NE in the before or the after window, in at
   least three quarters of the mice, with p < 0.0125 across mice (four tests: two signals × two windows;
   p < 0.05 is reported as suggestive only).
2. *Time-locked.* The difference follows the lick: it is seen in the lick-aligned view, it moves with the
   lick latency in the outcome-aligned view, and in a joint event model with both alignments the
   regret-lick kernel is negative given the outcome kernel.
3. *Not movement.* It remains with lick and ME terms in the joint model, and it is more negative than at
   same-spout licks at the same latency and than at other-spout licks after rewarded choices.
4. *Large.* Its size is at least half of that signal's ordinary omission dip in the same mice (the mean
   unrewarded response below the pre-outcome level). A reliable but smaller effect is reported as
   "present but small", which does not support "very large".

**What counts against it:** a difference of zero within its confidence interval (the interval is then
stated, as the largest dip the data still allow), or a positive one; a dip of the same size at same-spout
licks or at other-spout licks after reward (then it is movement or spout switching, not regret); a
difference that disappears once trials are matched on the model's prediction error (then it is the
ordinary scaling of the omission dip with expectation); a difference locked to the outcome only (then the
statement is the different one, "a larger omission dip is followed more often by a regret lick").

**Direction in time, both tested.** A dip *before* the regret lick would accompany abandoning the chosen
spout. A dip *after* it would be a second omission (the other spout also yields nothing). They are
reported separately. Two further questions are asked whatever the answer: is the dip on regret trials
larger than the model's prediction error for that trial predicts, and does the size of the dip (measured
only up to a given moment) predict a regret lick after that moment.

### The prediction question (question 2)

"Predicts" means added prediction: a regret lick in a window improves the prediction of a switch of
choice on the next answered trial beyond what the outcome history and the behavioural model's values
already predict, on sessions held out from the fit, per mouse. A window "carries" prediction if adding
its regret-lick indicator raises the held-out log-likelihood in most mice. A regret lick that predicts a
switch may be the early expression of a switch already decided; this design cannot separate that from a
cause, and the report says so.

## 1. Task facts and lick data

_To come._

## 2. Question 1: what regret licks are and when they occur

_To come._

## 3. Question 2: which window predicts a switch

_To come._

## 4. Question 3: neural correlates

_To come._

## 5. What could not be determined

_To come._

## Choices I made

_To come._
