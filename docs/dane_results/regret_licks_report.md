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

Established from the raw trial and event files of all 296 sessions (15 mice, 143,839 trials, of which
134,512 were answered), before anything was defined. Figures:
`events/fig/1_task_timing.png`, `2_lick_qc.png`, `3_example_rasters.png`, `4_first_other_lick.png`.

**The task.** Every session is the "Uncoupled Baiting" task: each spout has its own reward probability
(0.1, 0.4 or 0.7) that changes on its own schedule, about every 29 trials. *Baiting* means that once a
side has a reward armed it stays armed until the mouse chooses that side. After an unrewarded choice the
other side was armed in 85.9 % of cases (n = 68,036), so going to the other side next is usually the
paying move. This is the background for everything below: a lick to the other spout after a failure is a
lick towards where the reward most likely is.

**When the failure becomes knowable.** In 283 of the 296 sessions earned water arrives 1.7 ms after the
choice lick (median; 1st to 99th percentile 1.1 to 5.6 ms; 61,262 water events). One lick cycle is about
165 ms (median interval between licks in a train; 5th to 95th percentile 126 to 247 ms). So the absence of
water is knowable at the choice lick itself, certainly by the next lick (under 0.2 s). The other 13
sessions (5 mice) deliver earned water after a random delay (0 to 1 s in 6 sessions, 1 to 8 s in 7); there
the mouse cannot know at the choice lick that nothing is coming, and these sessions are left out by
default (a choice of mine; 4,002 answered trials; see "Choices I made").

**Timing between trials.** After the choice lick comes a 3 s reward-consumption period, then the
inter-trial interval (programmed; median 3.1 s, at least 1 s), then a 1 s delay, then the next go cue. The
time from the choice lick to the next go cue is at least about 5 s (median 7.6 s; 5th to 95th percentile
5.2 to 16.5 s; 7.3 s after failures, 7.8 s after successes).

**Licking has one consequence: it can postpone the next cue.** A lick during the 1 s delay window before
a go cue restarts the whole inter-trial interval and then the delay (one such lick postpones the cue by a
median of about 3.2 s; this rule reproduces 143,652 of the 143,839 recorded go-cue times to within 50 ms).
Licks during the consumption period or the inter-trial interval change nothing. No water is delivered for
any lick other than the choice lick after a failure. Consequences for this analysis: 7.5 % of failures and
17.7 % of successes have at least one postponing lick; 5 % of first other-spout licks after failures fall
in a delay window and so postponed the cue themselves. The time in which a regret lick can occur
therefore depends partly on the mouse's own late licking. Licks in the first 3 s never affect it, and
every trial offers at least about 5 s.

**Auto water** (water given by the experimenter or the training program, 19 ms after the go cue, before
the choice lick): 1,247 trials (1,161 answered). By default auto-water trials and the trial after one are
in neither the failure nor the success set (settings; sensitivity checks are given with each headline).

**The lick data.** Left and right contacts less than 1 ms apart (1,856 pairs, concentrated in three mice)
are electrical cross-talk, not two licks. The project's lick rule (drop a contact that follows the
previous kept contact on either spout by less than 40 ms; always keep the choice lick) removes them and
keeps the earlier contact. On top of it, a single contact lying between two licks on the other spout that
are less than 0.25 s apart (one lick cycle) is not counted as a separate lick. Spout identity is the
spout of the kept contact. The rule hardly matters for counting: failures with an other-spout lick
before the next cue number 11,765 under the default rule, 11,772 with the 40 ms rule alone, 11,293 with a
stricter rule (0.40 s), of 68,086.

What cannot be settled from contact times alone is whether a *single* other-spout contact is a deliberate
lick. An independent look at 30 randomly drawn first other-spout licks after failures judged 11 clearly
real (two or more other-spout licks in rhythm), none cross-talk, and 19 unclear (5 a single contact inside
a regular train on the chosen spout, 8 an isolated single lick, 6 a single lick right after a train on the
chosen spout). 44.5 % of trials with an other-spout lick have exactly one. Every headline below is
therefore also given for the stricter rule and for "two or more other-spout licks".

**Trial sets used throughout** (answered trials; a session's last trial has no next go cue and is left
out):

| Set | Sessions | Mice | Trials |
|---|---|---|---|
| All trials | 296 | 15 | 143,839 |
| Answered | 296 | 15 | 134,512 |
| Unrewarded / rewarded (water delivered) | 296 | 15 | 70,735 / 63,777 |
| Auto water on the trial / trial after one | 258 / 259 | 15 | 1,161 / 1,176 |
| In the 13 reward-delay sessions | 13 | 5 | 4,002 |
| **Failure** (default) | 283 | 15 | 68,086 |
| **Success** (default) | 283 | 15 | 59,949 |
| Failure with behavioural-model values | 273 | 15 | 65,695 |
| Failure in sessions with NE (prelimbic) | 124 | 10 | 29,751 |
| Failure in sessions with DA (lateral accumbens) | 283 | 15 | 68,086 |
| Failure in sessions with video (motion energy) | 249 | 15 | 59,608 |

*Checked independently:* a second agent rebuilt the trial and lick tables from the raw files of all 296
sessions with its own code and found no mismatch in trial rows, outcomes, times, lick flags (1,213,122
licks), next-trial and history columns or model values; it reproduced every task fact above.

*What else could explain it:* nothing here is an inference; the open point is the single-contact
question above.

## 2. Question 1: what regret licks are and when they occur

Trial sets from here on: 67,646 failures and 59,611 successes in 281 sessions of 15 mice (section 1's
sets minus two sessions of mouse 816883 in which nearly all post-reward licks are on the spout not
chosen, so that spout identity cannot be trusted; see "Choices I made"). Mouse values are means over the
mouse's sessions; tests are Wilcoxon signed-rank across the 15 mice.

### 2.1 How often, and when (figures `behavior/fig/1_incidence.png`, `2_timing.png`)

| First other-spout lick | After failure | After success | Mice failure > success | p |
|---|---|---|---|---|
| any time before the next go cue | 17.1 % of trials (mouse mean 0.178) | 9.7 % (0.113) | 13 / 15 | 0.0009 |
| **early: less than 1.0 s after the choice lick** | **10.3 % (0.103)** | **2.2 % (0.024)** | **15 / 15** | **0.00006** |
| late: 1.0 s or later | 6.8 % (0.075) | 7.5 % (0.088) | 5 / 15 | 0.14 |

The time to the first other-spout lick was treated as censored by the next go cue (a trial stops
counting once its cue arrives). The rate of first other-spout licks per trial still at risk (the hazard)
after a failure peaks 0.3 to 0.4 s after the choice lick, at 0.36 per second, about 15 times the rate
after a success at the same latency (above the success rate in 15/15 mice from 0.2 to 0.5 s). It falls
back to the success level by 1.0 s (ratio 1.45 at 0.9 to 1.0 s, 1.14 at 1.0 to 1.1 s). From 1 s on, both
outcomes show the same flat rate, 0.013 first other-spout licks per trial per second: licking between
trials that has nothing to do with the outcome. Seen from the other end, the last 4.5 s before the next
cue hold the same number of first other-spout licks after failures and successes (0.031 per trial), and
almost none fall in the last second (a lick there postpones the cue, section 1).

So the licks that are specific to failures are **early**: within about a second of the unrewarded lick,
most of them two or three lick cycles after it. This is the working definition used below: an **early
regret lick** is the first lick on the other spout less than 1.0 s after the choice lick of a failure
trial. The 1.0 s boundary is where the failure-to-success ratio of the hazard returns to 1; it is a
convention read from the data, not a sharp edge (1.5 s is carried as a sensitivity value). Because every
trial has at least 5 s before the next cue and licks in the first 3 s never move the cue, censoring and
cue postponement do not touch the early class. "Late" other-spout licks are reported beside it
throughout, but they are not regret licks in any sense the data can support: they are as common after
rewards.

Putting auto-water trials and the trial after one back changes nothing (any: 17.2 % vs 10.3 %, 13/15
mice). Leaving out any one mouse leaves the early difference at 0.069 to 0.083 (at least 14/15 mice,
p at most 0.0001).

*What else could explain it:* the early excess could be motor overflow, a lick train that is stopped by
the absence of water and whose last lick strays to the other spout, and not a visit to the other spout.
Two observations bear on this (2.2 and 2.3) without settling it.

### 2.2 What the lick sequence looks like (figure `behavior/fig/3_sequence.png`, `8_example_rasters.png`)

After a failure most mice stop licking almost at once: the commonest sequences of the first six licks
are the choice lick alone (32.5 %), two licks on the chosen spout (19.9 %) and three (9.2 %). After a
success 92 % of trials have six licks in a row on the chosen spout.

An early regret lick comes after 0 (38 %) or 1 (50 %) further licks on the chosen spout, a median of
0.21 s after the previous lick, which is one lick cycle (0.17 s between licks on the same spout): it
continues the rhythm of the lick train on the other spout and does not start a new bout. On average 2.1
other-spout licks follow in a row, and in 42 % of these trials the mouse licks the chosen spout again
before the next cue.

By what surrounds it (classes depend on two thresholds, a 0.5 s window for "followed by" and 0.35 s for
"inside a train"; shares are descriptive):

| Class of early first other-spout lick | Share of early regret licks | Incidence, failure ÷ success | P(switch next) |
|---|---|---|---|
| followed by another other-spout lick within 0.5 s | 40 % | 4.3 | 0.41 |
| single contact after the chosen-spout licking has stopped | 34 % | 7.9 | 0.33 |
| single contact inside a continuing chosen-spout train | 16 % | 1.9 | 0.24 |
| isolated single lick | 8 % | 7.8 | 0.29 |
| (failure trials with no other-spout lick) | | | 0.08 |

The contacts inside a continuing train on the chosen spout are the least specific to failures and the
least tied to the next choice; they are the ones most likely to be the tongue brushing the other spout.
A stricter lick rule removes about half of them, and "two or more other-spout licks" keeps only the
first class. Both variants are shown with every later result; neither changes a conclusion in this
section (early incidence 9.5 % vs 1.6 % under the stricter rule, 4.5 % vs 0.9 % with two or more licks,
both 15/15 mice).

### 2.3 Which mice, sessions and task states (figures `behavior/fig/4_mice_sessions.png`, `5_task_states.png`)

- **Mice.** Early regret licks follow 4 % to 25 % of failures depending on the mouse; all 15 mice show
  them more after failures than after successes.
- **Sessions.** They become rarer over a mouse's sessions (mean Spearman correlation with session order
  −0.48, negative in 12/15 mice, p = 0.0009). Other-spout licks after successes decline as much (−0.44),
  so this is not specific to regret licks, and session order cannot be separated here from training,
  habituation or the rig. Within a session the rate is flat.
- **Side.** Slightly fewer after right than after left choices (−0.013, p = 0.06) and fewer after
  choosing the session's preferred side (−0.029, p = 0.02): a small side effect, not excluded.
- **Knowing the outcome.** In the 7 sessions where water comes 1 to 8 s after the choice lick (3 mice;
  882 failures, 775 successes), early other-spout licks are no more frequent after failures (0.19) than
  after successes (0.22). Where the mouse cannot yet know that nothing is coming, the early excess is
  absent. This fits a reaction to the known absence of water, on few mice.
- **Task state** (65,255 failures with model values, 271 sessions). Early regret licks are most frequent
  after choices the behavioural model rated unlikely: by fifths of the model's probability of the
  choice just made, 19 %, 11 %, 9 %, 7 % and 4 % of failures. They follow 29 % of failures on trials
  that were themselves a switch of side, against 9 % otherwise (switch trials are 3.9 % of failures).
  They are also more frequent when the value of the failed choice was low (15 % in the lowest fifth,
  6 % in the highest), after longer runs of failures, and early in a block. In a per-mouse logistic
  model the probability of the choice just made is the strongest term (−0.54 per standard deviation,
  negative in 15/15 mice); the model's value of the chosen side adds nothing beside it, but the two are
  correlated (0.49), as are the probability and "this trial was a switch" (−0.79), so the model cannot
  say which of them matters. What the data show is: **regret licks follow the choices the model least
  expected, and are rarer when the failed choice had a high value.** An early other-spout lick is then
  mostly a lick back towards the side the mouse had been favouring.

That last point matters for question 3. On regret trials the mouse expected *less* from the choice
that failed, so the model's reward prediction error is on average *less* negative than on other
failures. Any comparison of the DA or NE dip has to match trials on that expectation.

*What else could explain it:* the dependence on the model's choice probability could be about the lick
itself and not about failure (after successes the same dependence is seen, at a lower level): a mouse
that has just licked its less favoured spout may tend to drift back to the favoured one whatever the
outcome, with failure only freeing the tongue to do so because there is no water to drink.

### 2.4 What follows (raw; the model is section 3) (figure `behavior/fig/6_next_choice.png`)

After a failure the mouse chooses the other side on the next answered trial in 34.5 % of trials with an
early regret lick and 8.2 % of trials with no other-spout lick at all (15/15 mice; the difference stays
between 0.25 and 0.27 whichever mouse is left out). A late other-spout lick goes with a switch just as
often (34.3 %). So does an other-spout lick after a *reward* (early 28.8 %, late 20.5 %, against 4.9 %
without). An other-spout lick is therefore a sign that the mouse is heading for the other side whatever
the outcome; what is specific to failures is how often the early lick occurs, not how well it goes with
a switch.

*Checked independently:* a second agent recomputed every number in this section from the lick table with
its own code (including the hazard, the classes, the per-mouse model and all eight candidate
definitions); all reproduce. Its corrections to wording (the side effect, the session trend not being
specific, the collinearity) are included above.

## 3. Question 2: which window predicts a switch

_To come._

## 4. Question 3: neural correlates

_To come._

## 5. What could not be determined

_To come._

## Choices I made

_To come._
