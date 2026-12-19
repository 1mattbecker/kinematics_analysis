# Regret licks: what they are, what they predict, and their DA / NE correlates

_Branch `remote/dane-r-regret-licks`, 2026-12-19. Code: `code/dane/shared/regret_events.py`
(event tables and definitions), `code/dane/analysis/regret_licks.py` (behaviour, prediction, raw neural
comparisons, robustness), `regret_licks_supp.py` (joint event model), `regret_licks_supp_trials.py`
(trial-level tests). Outputs and figures: `/root/capsule/scratch/dane/regret_licks/` (figure paths below
are relative to it). A copy of this report with the figures embedded:
`/root/capsule/scratch/dane/regret_licks/regret_licks_report.html`._

A **regret lick** is a lick on the spout the mouse did NOT choose, made after an unrewarded choice and
before the next go cue. Data: 296 sessions of 15 mice in the two-spout foraging task; dopamine (DA) from
dLight in lateral nucleus accumbens (15 mice), norepinephrine (NE) from locus coeruleus axons in
prelimbic cortex (10 mice); body movement from video motion energy (ME).

## Summary

**What was predicted, what was found, what could not be tested.** The prediction was that DA or NE shows
a very large negative prediction-error-like dip around regret licks. It was not found: against matched
unrewarded trials at the same moment, DA is unchanged in the second after a regret lick (+0.02 z; the
data allow at most −0.05 z for early and −0.10 z for late licks, against an ordinary omission dip of
−1.33 z) and slightly higher in the half second before it (+0.18 z, no mouse of 15 negative); NE is
higher before and after (+0.13 and +0.55 z; none or one of 10 mice negative), mostly together with body
movement. The same holds when a regret lick is required to be two or more licks. Two things could not be
tested: whether the DA *minimum* goes lower after an early regret lick (it already sits at the floor of
the signal, so only the mean could be tested), and, by a regression model, whether anything special to
early-regret trials is locked to the lick or to the outcome a few tenths of a second before it (raw
traces split by lick latency show a small rise travelling with the lick and no dip at either alignment).

**Question 1: what regret licks are and when they occur.** After 17 % of unrewarded choices the mouse
licks the other spout before the next cue (10 % after rewarded ones). What is specific to failures is
the first second: 10.3 % of failures against 2.2 % of successes have an other-spout lick within 1.0 s of
the choice lick (15/15 mice), most of them 0.2 to 0.5 s after it, that is one to three lick cycles after
the dry lick. From 1 s on, other-spout licks are equally common after rewards and failures. Early regret
licks are most frequent when the mouse has just chosen its less favoured or less expected side (29 %
after a switch trial, 9 % otherwise), range from 4 to 25 % of failures across mice and become rarer with
training. Four in ten are a run of two or more licks; the rest are single contacts whose status as
deliberate licks cannot be settled from contact times.

**Question 2: which window predicts a switch.** No window is special. An other-spout lick at any time
before the next cue, after a failure or after a reward, raises the odds of a switch on the next trial
about five-fold beyond what outcome history and the behavioural model predict (held-out sessions, 15/15
mice). Licks late in the interval predict somewhat more strongly than early ones, and the early
post-failure lick adds nothing once the later licks and the last lick before the cue are known. A
regret lick is best read as the first visible part of a move to the other side; whether it causes the
switch or announces it cannot be separated here.

**Question 3: neural correlates.** No large negative deflection in DA or NE (above). What is there: (i)
every lick that starts a bout between trials, on either spout, after either outcome, is preceded by a
small DA rise (about +0.3 z) and followed by a small DA trough (−0.13 z at 0.4 to 0.7 s); a late
other-spout lick has exactly this and no more (other minus chosen spout +0.02 z [−0.06, 0.09]); (ii)
DA before an other-spout lick is, if anything, higher, the opposite of the prediction, and most simply
the same pre-lick rise; (iii) NE rises with these licks along with movement.

**Open for Matt:** whether other-spout licks 1 s or more after the choice count as regret licks (the
numbers are given for both throughout; they are not specific to failures); what happened at the rig in
two sessions of mouse 816883 (section 1.1); whether to drop licks in the first 0.2 s, which look like
one movement across both spouts (section 4.4).

**Status.** Section 0 below was written and committed before any neural trace was looked at, and is
kept as written. Every headline number was recomputed by a second agent with its own code (section 6
lists what was and was not).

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
`main/fig/phase0/1_task_timing.png`, `2_lick_qc.png`, `3_example_rasters.png`, `4_first_other_lick.png`.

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
stricter rule (0.40 s), of 68,086 (counted before the two sessions of section 1.1 were set aside).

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
| In the 2 sessions with crossed sensor and valve (section 1.1): failures / successes | 2 | 1 | 440 / 338 |
| **Failure** (default) | 281 | 15 | 67,646 |
| **Success** (default) | 281 | 15 | 59,611 |
| Failure with behavioural-model values | 271 | 15 | 65,255 |
| Failure in sessions with NE (prelimbic) | 124 | 10 | 29,751 |
| Failure in sessions with DA (lateral accumbens) | 281 | 15 | 67,646 |
| Failure in sessions with video (motion energy) | 247 | 15 | 59,168 |

With auto-water trials and the trial after one put back: 68,125 failures (+479, all of them trials after
an auto-water trial) and 61,272 successes (+1,661).

*Checked independently:* a second agent rebuilt the trial and lick tables from the raw files of all 296
sessions with its own code and found no mismatch in trial rows, outcomes, times, lick flags (1,213,122
licks), next-trial and history columns or model values; it reproduced every task fact above.

*What else could explain it:* nothing here is an inference; the open point is the single-contact
question above.

### 1.1 Two sessions left out: lick channels and valves do not pair up (mouse 816883, 2025-12-23 and 2025-12-24)

Table `main/spout_identity/sessions.csv` (one row per session), note `main/spout_identity/suspect_evidence.md`,
figure `main/fig/phase2/10_spout_identity.png`; 20 raw trials of 2025-12-24 in `check_p2e/item2_20trials.csv`.

| Measure | 2025-12-23 | 2025-12-24 | All other sessions |
|---|---|---|---|
| Choices (left / right), answered trials | 279 / 33 of 312 | 395 / 86 of 481 | |
| Earned rewards (left / right) | 105 / 26 | 147 / 64 | |
| Rewarded trials: licks in 0 to 1 s after the choice lick that are on the channel of the side NOT chosen, after left / right choices | 96.1 % (561 of 584) / 96.5 % (139 of 144) | 99.5 % / 99.2 % | median 1.4 % |
| Rewarded trials with at least one such lick | 96.9 % of 131 | 100 % of 211 | highest 55.1 % (818580, 2025-11-12, a reward-delay session); then 35 %, 32 %, 24 %, 7 % |
| Unrewarded trials with an other-channel lick in 0 to 1 s | 38.4 % of 177 | 35.6 % of 267 | highest 42 % |
| Valve side = choice column; first lick after the cue = choice column | 100 % | 100 % | 100 % in every session |

What the raw trials look like on 2025-12-24 (11 rewarded of 20 drawn at random): one lick on channel X
0.1 to 0.7 s after the go cue; the water command for side X 1 to 3 ms later; then, starting 0.15 to
0.27 s after that first lick, a regular 7 Hz train of 12 to 14 licks on the *other* channel Y for more
than 2 s. The 9 unrewarded trials have one to four licks, mostly on the chosen channel.

So in these two sessions the mouse touches one sensor, water is commanded on that side, and it then
drinks on the other sensor, on essentially every rewarded trial. The last row of the table does not bear
on this: the choice column *is* the channel of the first lick after the cue, and the logged water event
is the task's command for that side, so both agree by construction whatever the wiring. Two wirings give
exactly this table and cannot be told apart from the data: the two lick sensors exchanged, or the two
valve lines exchanged. In both, **the pairing of sensor and valve is crossed**: a touch on one spout
delivers water at the other spout, and the mouse goes there to drink. Under either version "the spout
not chosen" does not mean in these sessions what it means elsewhere (it is where the water arrives), so
they are left out (440 failures, 338 successes). Both sessions follow a 12-day gap (previous session
2025-12-11, next 2026-01-05; both normal), and the recorded choice was "left" in 82 to 89 % of trials.

To settle it, at the rig: the wiring and labels of lick sensors and valves on those two dates and what
changed after 2025-12-11; the Bonsai / Harp channel configuration of that box on those days; and the
video of a few rewarded trials (which spout the tongue touches first, where the drop appears), compared
with a session before or after. If the pairing was crossed the licks could be relabelled instead of the
sessions being dropped; including the sessions as they are changes no headline (section 4.11).

*What else could explain it:* with correct wiring the mouse would have to touch one spout, receive water
there, and drink at the other spout on every rewarded trial, which makes no sense; a wiring fault is the
only reading that fits, but which line was crossed is for the rig records to say.

## 2. Question 1: what regret licks are and when they occur

Trial sets from here on: 67,646 failures and 59,611 successes in 281 sessions of 15 mice (section 1's
sets minus two sessions of mouse 816883 in which nearly all post-reward licks are on the spout not
chosen, so that spout identity cannot be trusted; see "Choices I made"). Mouse values are means over the
mouse's sessions; tests are Wilcoxon signed-rank across the 15 mice.

### 2.1 How often, and when (figures `main/fig/behavior/1_incidence.png`, `2_timing.png`)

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

### 2.2 What the lick sequence looks like (figure `main/fig/behavior/3_sequence.png`, `8_example_rasters.png`)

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

### 2.3 Which mice, sessions and task states (figures `main/fig/behavior/4_mice_sessions.png`, `5_task_states.png`)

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

### 2.4 What follows (raw; the model is section 3) (figure `main/fig/behavior/6_next_choice.png`)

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

### 2.5 Single contacts against runs (table `main/single_contact/`, figure `main/fig/phase2/11_single_contact.png`)

The lick data hold contact times only (no contact duration, no tongue tracking), so whether a single
early contact on the other spout is a lick aimed at that spout or the tongue brushing it as the mouse
leaves the dry one can only be approached through timing. Of the 6,976 early regret licks, 3,942 are
single contacts (no second other-spout lick within 0.5 s) and 3,034 start a run.

- Both come one slightly long lick cycle after the last chosen-spout lick: median 0.202 s (single) and
  0.203 s (run); an ordinary interval between licks on one spout is 0.163 s.
- After a single contact the mouse goes back to the chosen spout in 44.5 % (median 0.23 s later), licks
  nothing more before the cue in 42.7 %, and licks the other spout again later in 12.7 %.
- 17 % of single contacts sit inside an ongoing train on the chosen spout (a chosen-spout lick less than
  0.25 s before and after), 48 % end the train, 35 % come after a pause.
- A run goes with a switch on the next trial more often than a single contact (0.405 against 0.291,
  15/15 mice, p = 0.00006), and both far more often than no other-spout lick (0.08). By class (trains
  defined with a 0.35 s gap here): run 0.41, single contact after a train 0.33, touch inside a train
  0.24, isolated single lick 0.29.
- After rewards the picture differs: 779 single contacts and 532 runs; 48 % of the single contacts are
  inside the drinking train and 80 % are followed by a return to the rewarded spout.

So a single contact is not noise (it carries information about the next choice, and it is timed like the
first lick of a run), but it is the weaker and more ambiguous event; the touches inside a train are the
most likely to be the tongue sweeping across. That is why every result below is also given for "two or
more licks".

*What else could explain it:* a run may simply be a switch already under way, and a single contact an
aborted one; timing cannot tell a deliberate single lick from a graze.

## 3. Question 2: which window predicts a switch

**Short answer.** No window after an unrewarded outcome is special. A lick on the other spout at *any*
time before the next go cue, after a failure *or after a reward*, predicts a switch on the next trial
beyond everything the outcome history and the behavioural model's values already predict, and by the same
odds ratio per lick (about 5). Licks later in the interval predict somewhat more strongly than early
ones. The early post-failure window (the regret lick of section 2) adds nothing once it is known whether
the mouse licked the other spout later and where its last lick before the cue was.

### 3.1 How it was measured

The target is whether the next answered choice is on the other side. For each mouse a logistic model
was fitted on some sessions and scored on the others (whole sessions held out, up to five folds); the
score is the held-out log-likelihood per trial, in thousandths of a bit (mbit), and the area under the ROC
curve (AUC). One value per mouse; Wilcoxon across mice.

- Baseline 1, history: for each of the last five answered trials, whether it was on the same side,
  rewarded on the same side, rewarded on the other side; whether the current choice was itself a switch;
  the run of unrewarded trials; position in the session; the programmed time until the next cue.
- Baseline 2, history + model: adds the model's value of the chosen and unchosen side and their
  difference, the prediction error, and the model's own probability of choosing the other side next.
- A lick term is then added to baseline 2: "an other-spout lick in window W" (0 or 1), on identical rows.

Rows: 67,646 failures → 67,596 with a next answered trial (8,217 switches, 12 %) → 66,883 with five
earlier answered trials → 64,516 with model values (271 sessions without the 10 poor-fit sessions; 7,793
switches; 15 mice). Successes: 59,611 → 59,603 (3,681 switches, 6 %) → 58,925 → 57,129 (14 mice: mouse
816214 has 18 switches after rewards, below the minimum of 30 for a per-mouse fit). A window that ends
later than a trial's next cue does not count that trial (so windows beyond 5 s keep 41 to 87 % of trials).

Baselines, over the mouse's own switch rate: history +38 mbit (AUC 0.69; 14/15 mice); history + model
+71 mbit (AUC 0.76; 15/15). After rewards: +43 and +65 mbit (AUC 0.82).

### 3.2 By window, failures and successes side by side (figures `main/fig/predict/2_added_by_window.png`, `6_failure_vs_success_strength.png`, `3_sliding.png`)

Added over baseline 2 (history + model), other-spout lick, mean across mice:

| Lick term | After failure: added mbit (mice > 0) | After success: added mbit (mice > 0) | Per-lick log-odds, failure / success |
|---|---|---|---|
| any time before the cue | +24 (15/15) | +8.2 (14/14) | 1.53 / 1.46 |
| early, < 1.0 s after the choice lick | +11 (15/15) | +1.6 (11/14) | 1.19 / 1.16 (p = 0.95) |
| late, 1.0 s or later | +18 (15/15) | +7.6 (14/14) | 1.54 / 1.52 (p = 0.86) |
| the last lick before the cue was on the other spout | +26 (15/15) | +12 (14/14) | 1.67 / 2.06 |
| a lick on the *chosen* spout, any time | +1.8 (13/15) | | −0.50 (weakly predicts staying) |

By fine window from the choice lick, after failures: 0 to 0.25 s +4.1; 0.25 to 0.5 s +6.5; 0.5 to 1 s
+6.5; 1 to 2 s under +3; 4 to 6 s +9.1; 6 s to the cue +12.7 mbit. In sliding 0.5 s windows there is an
early peak (0 to 0.5 s, +9 mbit), a trough at 1.5 to 2 s (+0.8) and a rise again after 5 s; counted back
from the cue the peak is 2 to 2.5 s before it.

Three things follow.

1. *The bits follow how often the lick happens, not how much one lick tells.* After failures early
   other-spout licks are five times as frequent as after rewards (section 2), so they add more bits per
   trial; but the fitted strength of one lick is the same after a reward as after a failure, early
   (1.16 vs 1.19) and late (1.52 vs 1.54), on the 14 mice with both fits. The held-out gain per trial
   *with* the lick is 0.12 bits after a failure against 0.08 after a reward for early licks (p = 0.36)
   and 0.21 against 0.14 for late ones (p = 0.013); that measure also depends on how common switching
   is after each outcome (12 % vs 6 %), so the fitted strength is the cleaner comparison.
   Without any model the same holds: within fifths of the model's own predicted probability of
   switching, the odds of a switch are about five times higher with an other-spout lick than without,
   after failures (log-odds difference 1.58) and after rewards (1.65; 14 mice, p = 0.43). On the
   probability scale the lick adds more after failures (+0.22 against +0.15, p = 0.0002), because
   switching is more common there to begin with: "the same per lick" is a statement about odds.
2. *Early is weaker than late, per lick:* 1.25 vs 1.58 (p = 0.005; early stronger in only 2/15 mice).
3. *The early window carries nothing of its own.* Given the late term, early still adds +6.4 mbit
   (15/15). Given the late term and "last lick on the other spout", it adds +0.6 mbit (7/15, p = 0.36);
   the reverse, late + last lick given early, adds +17 mbit (15/15). In a model with every window, taking
   out all of 0 to 1 s costs 6 mbit and taking out 4 s to the cue costs 8.6. The reason is simple: on
   69 % of trials with an early regret lick the last lick before the cue is also on the other spout
   (the mouse does not go back), and 30 % have a late other-spout lick as well. Among trials with no
   late other-spout lick the early lick still adds +7.9 mbit (15/15): it predicts, but through where
   the mouse ends up.

The baseline explains about a quarter of the raw difference: with and without a regret lick the switch
rates differ by 0.26; baseline 2 predicts a difference of 0.07; 0.19 is left (15/15 mice).

Sensitivity (any / early / late, mbit after failures): `strict` lick rule 24 / 11 / 18; two or more
other-spout licks 19 / 8.3 / 13.9; only trials whose very next trial was answered 26 / 12 / 19; over the
history baseline alone 31 / 15 / 21. "Early given late + last lick" stays null under the strict rule
(p = 0.17) and with two or more licks (p = 0.15). Leaving out trials on which a lick in the delay window
postponed the cue (such licks lengthen the interval and are themselves late licks): 20 / 11 / 13, last
lick 20, all 15/15; the late terms shrink by about a quarter and stay. Leaving out any one mouse: any 22
to 25, early 9.9 to 11.3, late 16 to 19.

### 3.3 What this does and does not mean

An other-spout lick is a marker of where the mouse is heading. It is not specific to failure (same
odds ratio after rewards), not specific to a window (every window from 0 s to the cue carries it, the
ones nearest the cue most), and the early regret lick tells nothing more than where the tongue ends up
before the cue. Of the three readings one could have had ("any window, equally", "the early window",
"the window just before the cue"), the last is closest, with the caveat that "last lick on the other
spout" mostly means that the mouse went over and stayed. The regret lick may therefore simply be the first visible part of a switch that is
already decided, or the mouse may be positioning itself at the spout it will choose; nothing in this
design can separate that from the lick (or what it finds there) causing the switch. What *is* specific to
failures is the rate of early other-spout licks (section 2), not their meaning for the next choice.

*What else could explain it:* windows late in the interval keep only the trials with long intervals,
some of them long because the mouse licked in the delay window and postponed the cue; the late windows'
strength partly rests on those trials. The per-lick comparison between outcomes rests on few post-reward
early licks per mouse (wide spread across mice in figure 6).

For plan §7 item 12 (switch against stay): on 45 % of post-failure switches (3,681 of 8,217; 28 % with an
early lick) the mouse has already licked the new side between the outcome and the cue, against 13 % of
stays. Any DA / NE difference between switch and stay
trials needs other-spout licking between trials (the late window or the last lick before the cue) and
its movement as a covariate or a matching variable.

*Checked independently:* a second agent rebuilt the rows, the baselines and every lick term with its own
predictors, folds and a standard library fit. Row counts are identical; added bits agree within 1 mbit
for failures (any 24.1, early 10.7, late 18.3, last lick 25.7; conditional +5.8, +0.3, +17.4) and
within 1.1 mbit after rewards (early +2.1, late +6.5, any +7.3); per-lick strengths 1.20 vs 1.55 (early
vs late, p = 0.003) and no difference between outcomes (p = 0.39, 0.36). It confirmed that no predictor
uses anything after the next go cue and that the model's next-trial probability is formed before that
trial's choice. Its three corrections are in the text above: equal strength holds for odds, not for
probabilities; late is stronger than early; part of the late windows' strength (about a quarter) comes
from trials where the mouse's own delay-window licks postponed the cue.

## 4. Question 3: neural correlates

The prediction (section 0): DA or NE shows a very large negative deflection around regret licks. The
measures, windows and criteria are the ones fixed in section 0. Signals: DA = dLight in lateral nucleus
accumbens (`latNAcc`; 24 of 25 sites have at least 5 sessions; 15 mice; two hemispheres averaged within
mouse), NE = LC axons in prelimbic cortex (`PL`; 12 of 13 sites; 10 mice; 124 sessions). Medial accumbens
has 2 mice and is not interpreted. Traces are the 20 Hz z-scores as recorded, not smoothed, missing
samples left missing, each trial cut at its next go cue. Values are trial → session → site → mouse; tests
are Wilcoxon signed-rank across mice; intervals are 95 % across mice.

**Trials.** Of the 67,646 failures, 11,571 in DA sessions have an other-spout lick before the next cue
(R+): 6,976 early (< 1.0 s; per-mouse median latency 0.26 to 0.41 s) and 4,595 late (3 more have their
cue less than 1 s after the lick and are left out). In NE sessions (29,751 failures): 2,249 early and
1,492 late. Each R+ trial is compared with the failure trials of the same session that have no
other-spout lick and no cue until L + 1 s, in the same third of the session, with the same previous
outcome and the same third of the model's prediction error (R−), aligned at the same latency L. A full
match exists for 10,474 of the 11,571 R+ trials (91 %; the rest are mostly the 10 sessions without a
usable model fit, which enter only the latency-only comparison). The match balances what it should
(prediction error −0.27 vs −0.28, previous trial rewarded 0.29 vs 0.29); matching on latency alone does
not (−0.27 vs −0.36; 0.29 vs 0.41), and gives the same results. "Two or more licks" is the stricter
event carried beside the default throughout: the first other-spout lick that is followed by another within 0.5 s
(5,237 R+ trials in DA sessions, 2,052 in NE sessions; all mice contribute).

### 4.1 Aligned to the outcome: nothing in DA moves with the regret lick (figures `main/fig/neural/2_outcome_aligned.png`, `2b_heatmaps.png`, `9b_outcome_aligned_min2.png`)

Raw traces first. After an unrewarded choice DA falls to about −0.6 z by 0.8 to 1.0 s, and it does so
identically on failures with an early regret lick and on failures with no other-spout lick at all.
Splitting regret trials by the latency of the lick (0 to 0.3, 0.3 to 0.5, 0.5 to 1, 1 s or more) moves no
feature of the DA trace: the most negative difference from no-lick failures anywhere from 0 to 8 s is
−0.04 to −0.07 z. NE is different: its decline after the outcome is delayed in step with the lick (still
+0.71 z at 1.0 s on early-regret trials against +0.03 z without a lick; back at zero at about 2 s instead
of 1.1 s), and so are motion energy and licking. The same is seen with the two-or-more definition.

*What else could explain it:* for NE, the longer elevation coincides with longer movement (the extra
licks and ME); section 4.10 asks how much is left once movement is in a model.

### 4.2 Aligned to the lick: no dip (figures `main/fig/neural/9a_lick_aligned_default_vs_min2_early.png`, `9a2_lick_aligned_default_vs_min2_late.png`, `3c_windows_per_mouse.png`)

R+ minus matched R−, z; mean [95 % interval], mice with a negative value / n, p.

| Signal | Lick | Window | First other-spout lick (default) | Two or more other-spout licks |
|---|---|---|---|---|
| DA | early | before (−0.5 to 0 s) | **+0.18** [0.08, 0.27], 0/15, p = 0.00006 | +0.19 [0.09, 0.29], 1/15, p = 0.0001 |
| DA | early | after (0 to +1 s) | **+0.02** [−0.05, 0.09], 6/15, p = 0.36 | +0.08 [0.00, 0.16], 2/15, p = 0.07 |
| DA | late | before | +0.17 [0.11, 0.24], 1/15, p = 0.0001 | +0.22 [0.15, 0.29], 0/15, p = 0.00006 |
| DA | late | after | −0.00 [−0.10, 0.09], 6/15, p = 0.98 | +0.09 [−0.03, 0.20], 4/15, p = 0.17 |
| NE | early | before | +0.13 [0.06, 0.20], 1/10, p = 0.006 | +0.13 [0.03, 0.22], 1/10, p = 0.014 |
| NE | early | after | **+0.55** [0.36, 0.74], 0/10, p = 0.002 | +0.60 [0.42, 0.79], 0/10, p = 0.002 |
| NE | late | before | +0.84 [0.59, 1.10], 0/10, p = 0.002 | +0.87 [0.66, 1.07], 0/10, p = 0.002 |
| NE | late | after | +1.03 [0.81, 1.24], 0/10, p = 0.002 | +1.17 [0.95, 1.39], 0/10, p = 0.002 |

No cell is negative. In DA the after window is zero; the before window is positive, that is, DA is
slightly *higher* before a regret lick than on matched trials at the same moment. In NE both windows are
positive. Criterion 1 of section 0 (a negative difference in at least three quarters of the mice) fails
for both signals, both windows, early and late licks, and both definitions.

- *The largest DA dip the data still allow* (the lower end of the after-window interval): −0.05 z for
  early and −0.10 z for late licks. The ordinary omission dip in the same mice is −1.33 z as section 0
  defined it (the most negative 0.5 s after the choice lick, 0.75 to 1.25 s, below the 0.2 s before the
  choice lick; NE −0.83 z at 1.95 to 2.45 s). That reference level sits on the rise to the go cue and the
  first lick; against the quiet level 1 to 2 s before the choice lick the dip is −0.40 z (DA) and
  −0.20 z (NE). So a lick-locked DA dip larger than 4 to 7 % of the omission dip as defined, or 12 to
  25 % of the smaller one, is excluded; "at least half" (criterion 4) is far outside the interval either
  way (figure `main/fig/neural/6_omission_dip.png`).
- *The positive before-window difference in DA* is not the choice-lick transient leaking into the
  window: for licks 0.5 to 1.0 s after the choice lick, where the whole window lies after the choice
  lick, it is +0.24 [0.13, 0.36], 0/15 negative. For the very earliest licks (L < 0.5 s) it shrinks to
  +0.09 [−0.01, 0.19] once only samples after the choice lick are used. Measured from the outcome instead
  (0.2 s after the choice lick up to the regret lick), DA on regret trials is +0.14 z above matched
  trials for early licks and +0.01 z for licks after 1 s: the dip is not deeper before a regret lick.
- *Before the choice lick* (−1 to 0 s) R+ and R− do not differ in DA (+0.02, p = 0.28), so the match is
  not hiding a pre-existing DA difference. In NE there is a small one (+0.07 [0.02, 0.12], p = 0.02),
  about half of NE's before-window value.
- *Late licks, DA:* the window means hide a brief two-phase transient: a rise that peaks just before the
  lick (+0.28 z at −0.05 s; 1/15 mice negative) and a trough 0.55 s after it (−0.12 z; 11/15 mice below
  zero), about 9 % of the omission dip. It was not one of the pre-stated measures; section 4.5 asks
  whether it belongs to the other spout or to any lick that starts a bout between trials.
- *Movement differs between R+ and R−*, as it must: motion energy is higher on R+ before (+0.29 SD
  above floor) and after (+0.62) an early regret lick in 15/15 mice, and the mouse licks the chosen
  spout less in the half second before it (15/15 mice; −0.5 to −1.3 licks per second depending on how
  the window is cut around the choice lick).
- Leaving out any one mouse: DA after 0.01 to 0.04 (never significant), DA before 0.15 to 0.19
  (p < 0.001 each time), NE after 0.50 to 0.59 (p = 0.004), NE before 0.12 to 0.15. The `strict` lick
  rule, auto-water trials put back, and a 1.5 s boundary give the same signs and sizes.

*What else could explain it:* a real lick-locked dip could be hidden if R+ trials had a higher DA level
for another reason at the same moment (for example a movement-related rise). The joint model (4.9)
estimates the lick-locked part with the outcome, lick and movement terms held fixed, and states how small
a dip it could have detected. A floor could also hide a further decrease early on, when DA is falling
fastest (4.7).

### 4.3 Against other licks at the same moment (figures `main/fig/neural/4_same_spout.png`, `9d_single_vs_multi_early.png`, `5_success_lick_aligned.png`)

- **A lick on the chosen spout at the same latency** (failure trials with no other-spout lick and a
  chosen-spout lick within 50 ms of L; found for 6,965 of 6,976 early and 3,315 of 4,595 late R+
  trials). DA is higher around such a lick than at the pseudo-event of matched trials (+0.28 before,
  +0.12 after), and the regret lick sits just below it: R+ minus same-spout, early, after window,
  −0.08 z [−0.13, −0.03], 13/15 mice negative, p = 0.007, when the control licks are matched on latency
  only; −0.04 z [−0.08, 0.01], 11/15, p = 0.06, when they are matched like R− (prediction error,
  previous outcome, time in session; the independent check's version). With two or more licks the
  difference is gone (−0.01 [−0.07, 0.05], p = 0.72); it comes from single contacts (−0.11 to −0.14).
  So at most a 0.1 z difference, 3 to 8 % of the omission dip, not robust to the matching, and confined
  to the events that are least certainly visits to the other spout. NE is *higher* at regret licks than
  at same-spout licks (+0.38 after, 0/10 mice negative; +0.44 with two or more licks).
- **Single contacts versus runs.** Regret licks followed by no second other-spout lick within 0.5 s
  (3,942 early in DA sessions): DA after −0.03 [−0.09, 0.03], 9/15 negative, p = 0.30; NE after +0.49.
  First licks of a run (3,034): DA after +0.08, NE after +0.60. Motion energy rises as much before a
  single contact as before a run (+0.34 vs +0.25 over matched trials, no mouse below zero) and less
  after it (+0.43 vs +0.82), and chosen-spout licking resumes after a single contact. The two kinds
  therefore differ in the movement that follows, and their small DA difference cannot be told apart
  from that here.
- **Other-spout licks after rewarded choices.** Early ones are rare (1,311 in DA sessions) and fall
  while the mouse is drinking; DA is then *lower* than on matched rewarded trials (−0.89 z after,
  15/15 mice), because the mouse that breaks off has stopped receiving or collecting reward. The
  failure-minus-success difference of differences is therefore positive (+0.92). This control cannot
  be used as section 0 intended for early licks: it measures the end of drinking, not spout switching.
  Late licks after rewards are the usable comparison and are taken up in 4.5; what the early ones are
  is taken up in 4.8.

*What else could explain it:* a small lower DA at single contacts than at chosen-spout licks could be a
difference in lick force or reach (a contact that brushes the far spout), not a value signal.

### 4.4 Early regret licks: locked to the lick or to the outcome? (figures `controls/trialtests/fig/8_sA_early_latency_bins_default.png`, `8b_sA_early_latency_bins_min2.png`)

Early regret licks come 0.2 to 0.6 s after the outcome, so anything seen around them could belong to
either event. The model-free test: failures split by the latency of the first other-spout lick, each bin
against matched failures without one, traces aligned to the choice lick; then the same difference traces
re-aligned to the lick. If something belongs to the lick, the bins agree when aligned to the lick and are
staggered when aligned to the choice.

| Latency bin | DA trials (mice) | NE trials (mice) |
|---|---|---|
| 0 to 0.2 s | 1,185 (14) | 319 (8) |
| 0.2 to 0.4 s | 3,085 (15) | 850 (10) |
| 0.4 to 0.6 s | 1,446 (15) | 509 (10) |
| 0.6 to 0.8 s | 450 (15) | 212 (9) |
| 0.8 to 1.0 s | 224 (14) | 89 (8) |
| 1.0 to 1.5 s (for comparison) | 341 (15) | 142 (9) |

- **DA.** There is no dip in any bin at any fixed time from the choice or from the lick. What differs
  from matched trials is a *positive* bump of 0.2 to 0.35 z that peaks 0.35 to 0.6 s **before** the
  other-spout lick in every bin; in the later bins (0.6 to 1.0 s) it is followed by a shallow trough
  about 0.5 s after the lick (−0.13 z at most; nothing lower in any bin at any time), the same
  two-phase shape as at late licks (4.5). The bins' difference traces agree better aligned to the lick
  than aligned to the choice (mean squared distance between bins about a fifth smaller; 14/15 mice;
  p = 0.001; it holds with any one mouse left out), so this pattern travels with the lick. The bump is
  broad (it starts at the choice lick), and the time of its maximum is too unstable to give a slope
  (0.09 per second of lick latency, 95 % interval −1.1 to 1.3: neither 0 nor 1 can be excluded). As a check, the
  same slope for motion energy is 0.91 [0.44, 1.39], as it must be. With two or more licks the
  alignment advantage is not significant (p = 0.23; 13 mice with enough trials) although the traces look
  the same.
- **NE.** The excess over matched trials grows with the latency of the lick (peak of the difference
  +1.1 z per second of latency, p = 0.008, 9 mice) and its peak sits 0.8 to 1.2 s after the choice
  in the four main bins, moving much less than the lick does (slope −0.06 [−0.88, 0.75], different from
  1 at p = 0.004). Neither alignment makes the bins agree better (p = 0.23). NE on these trials looks like the
  choice-locked response prolonged for as long as the mouse keeps moving, not like a response to the
  lick.
- **Licks in the first 0.2 s** are a different thing: the DA difference there starts before the choice
  lick (the two contacts are parts of one movement across both spouts). They are 17 % of early regret
  licks after failures, and almost half of the (rare) early other-spout licks after rewards (4.8);
  leaving them out is one of the robustness variants (4.11).

So for early licks the question "lick-locked or outcome-locked" is answered for what is there (a rise
before the lick, travelling with it), and there is no dip to assign to either.

*What else could explain it:* the rise before the lick may be nothing more than what precedes any lick
that starts a new bout (4.5): matched trials, by construction, start no bout at that moment.

### 4.5 The lick that starts a bout: a DA rise before it and a trough after it, on either spout (figures `controls/trialtests/fig/1_s5_bout_start_traces.png`, `2_s5_trough_per_mouse.png`, `1d_s5_bout_start_traces_min2.png`)

Late other-spout licks (4.2) showed a DA rise just before the lick and a brief trough about 0.55 s after
it. Is that about the other spout? Bout starts were taken as licks with no lick on either spout in the
preceding second (and no cue for 1.5 s), from 1 s after the choice lick on failures and 3 s on successes,
each compared with matched trials that have no lick from 1 s before to 1 s after the same moment
(matched on prediction-error third, previous outcome, session third). DA sessions, bout starts with at
least one matched trial: 4,246 other-spout and 14,687 chosen-spout after failures; 1,548 and 18,369
after successes.

| Bout start | DA, 0.4 to 0.7 s after the lick (z) | Mice below 0 | p | Per-mouse minimum (time) |
|---|---|---|---|---|
| other spout, after failure | −0.13 [−0.24, −0.02] | 10/15 | 0.048 | −0.17 (0.65 s) |
| chosen spout, after failure | −0.14 [−0.23, −0.06] | 14/15 | < 0.001 | −0.20 (0.59 s) |
| other spout, after success | −0.33 [−0.48, −0.17] | 14/15 | < 0.001 | −0.40 (0.44 s) |
| chosen spout, after success | −0.20 [−0.31, −0.08] | 14/15 | 0.001 | −0.26 (0.52 s) |

(The 0.4 to 0.7 s window was set from the raw trough of 4.2, so it is not independent for the first row;
the per-mouse minima do not use it.)

- **The trough is not about the other spout.** Other minus chosen after failure: +0.02 [−0.06, 0.09],
  p = 0.28 (−0.02 with latency-only matching; −0.00 for bout starts 3 s or later). It is *larger* after
  rewards (other spout, failure minus success: +0.20, p = 0.005). It does not go away when motion energy
  is taken into account (−0.12 and −0.13).
- **Neither is the rise before the lick.** DA in the 0.3 s before the lick, other minus chosen after
  failure: +0.02 [−0.08, 0.11], 5/15 mice negative, p = 0.36 (per-mouse peak: −0.04, p = 0.64). The
  difference from matched trials peaks at about +0.3 z just before the lick on either spout (+0.28 to
  +0.33 other, +0.33 to +0.36 chosen, depending on how the peak is read). With two or more licks the
  rise is slightly larger before other-spout bout starts (+0.13 [0.03, 0.22], p = 0.022), not significant
  at the pre-stated level.
- **NE** rises at every bout start, most at other-spout ones after failure (+0.98 z at 0.4 to 0.7 s;
  other minus chosen +0.33, 0/10 mice negative), together with motion energy (other minus chosen +0.48
  before the lick).

So every lick that starts a bout between trials, on either spout and after either outcome, is preceded
by a small DA rise and followed by a small DA trough (0.1 to 0.3 z). The late "regret" lick has exactly
this and nothing more.

*What else could explain it:* a component of the DA signal tied to the movement or to an unrewarded
contact (each such lick is itself a small omission: nothing comes out), which whole-body motion energy
does not capture. Either reading makes it a property of licking between trials, not of regret.

### 4.6 Is the dip deeper before a regret lick, or does a deeper dip lead to one? (figures `controls/trialtests/fig/3_s2_indicator.png`, `4_s3_hazard.png`)

Regret trials follow choices the model expected less to pay (prediction error −0.28 on regret trials
against −0.36 on other failures), so their dip should be smaller for that reason alone. With the
prediction error, the value of the other side, the pre-cue level and the time in session held fixed
(per-site regression; the response window ends before any other-spout lick):

- **DA is higher, not lower, before an early regret lick:** +0.29 z [0.17, 0.40] at 0.15 to 0.5 s after
  the choice lick, 0/15 mice negative, p < 0.001 (+0.22 with chosen-spout licking and motion energy in
  the regression, 2/15 negative; +0.33 with two or more licks). By plain matching without a regression
  the same comparison gives +0.15 z [0.04, 0.25] (2/15 negative): +0.24 (0/15) for licks later than
  0.4 s and +0.05 (6/15) for licks at 0.2 to 0.4 s, where only one to four samples lie before the lick.
  The sign is solid; the size depends on the method. This is the same pre-lick rise as in 4.4. NE: +0.09 (p = 0.04), +0.005 with the movement terms.
- **Before a late lick the dip is the same:** DA at 0.5 to 1.5 s −0.02 [−0.04, 0.01], 11/15 negative,
  p = 0.12; NE +0.07 (p = 0.002), −0.003 with the movement terms.
- **Moment by moment (does the signal just before predict an other-spout lick in the next quarter
  second?).** From 1 s to the next cue, where the dip is established: higher DA in the preceding 0.5 s
  goes with a *higher* chance of an other-spout lick (+0.13 log-odds per SD [0.07, 0.18], 1/14 mice
  negative, p < 0.001; +0.15 with motion energy; nothing of the kind after rewards, −0.05, p = 0.80).
  NE: +0.69 (0/9 negative), +0.19 (p = 0.10) with motion energy. For early licks the test is weak (licks
  before 0.4 s cannot enter, and the signal just before is the choice-lick transient, not the dip, whose
  single-trial minimum comes at a median of 1.18 s): DA +0.21 (2/15 negative), NE +0.20.

The sign is the opposite of the prediction throughout: an other-spout lick is preceded by slightly
*higher* DA.

*What else could explain it:* the pre-lick rise that precedes any bout start (4.5) falls inside the
windows used here, so "higher DA predicts the lick" is probably the same thing as "DA rises before a
lick". It does not show that a shallower dip causes the lick.

### 4.7 Could a further DA decrease have been seen? (figure `controls/trialtests/fig/5_s6_floor.png`)

Earlier work on this dataset found that the DA omission dip does not add to the starting level (it ends
near the same low value wherever it starts). The same is seen here: across prediction-error thirds the
size of the dip changes a little (−1.39, −1.25, −1.20 z) but its minimum does not (−0.88, −0.89,
−0.87 z); single-trial minima sit at the 5th percentile of the session's trace in the median, and 19 %
are below the 1st percentile.

- **Early licks.** The DA minimum in the second after an early regret lick is only 0.04 z above the
  average single-trial minimum (0.20 z above the session's 1st percentile). A *deeper minimum* after an
  early regret lick could therefore not have been seen. The 0 to 1 s *mean* of matched trials still has
  0.62 z of room, so the test of 4.2 could have shown a lower mean; it did not.
- **Late licks.** DA in the half second before a late lick is 0.84 z above the 1st percentile and 0.68 z
  above the average trial minimum: a dip of half the omission dip (0.64 z) could just have shown; the
  data allow at most −0.10 z.
- **NE** is nowhere near a floor (about 3 z of room).

*What else could explain it:* whether the floor is the sensor's or the dopamine release itself cannot be
told from these data.

### 4.8 Other-spout licks after rewarded choices are not a clean control (figure `controls/trialtests/fig/9_sB_success_other_lick.png`)

Section 0 planned to compare regret licks with other-spout licks after rewards. For late licks that
works (4.5). For early licks it does not, and the reason is itself of interest. Rewarded trials with an
early other-spout lick and no cue for a second after it (1,311 in DA sessions, 242 sessions, 15 mice;
1,187 with matched rewarded trials of the same session without one):

- The other-spout lick comes very soon: median 0.205 s after the choice lick, 48 % under 0.2 s. 59 % are
  single contacts; only 6 % sit inside a drinking train.
- The mouse then licks the rewarded spout much less: 2.4 against 5.2 licks in the first second (15/15
  mice), 5.8 against 9.8 in three seconds; on 30 % of these trials (against 5 %) there is no further
  lick on the rewarded spout within a second.
- The DA reward response is much smaller. On matched rewarded trials DA keeps rising after the choice
  lick to its peak about 0.4 s later; on these trials it does not: it falls from the choice lick on, with
  only a shoulder (mean over 0 to 1 s: −0.91 z against matched, 15/15 mice; peak in 0 to 0.5 s 2.71
  against 3.58 z, and the unrewarded trials' own choice-lick transient is about 2 z). When the matched
  rewarded trials are also required to have the same number of rewarded-spout licks before the moment
  of the other-spout lick, their peak falls to 2.86 z and the difference in the peak disappears
  (−0.10 [−0.35, 0.14], p = 0.45); a later difference stays (−0.30 over 0 to 1 s, 12/15 mice) while the
  difference in licking stays. NE is not lower (+0.12).

Mean DA (z) at fixed times after the choice lick, 15 mice (from the independent check):

| Trials | 0.05 s | 0.2 s | 0.4 s | 0.6 s | 1.0 s |
|---|---|---|---|---|---|
| Rewarded, early other-spout lick | 1.84 | 1.43 | 0.99 | 0.96 | 0.43 |
| Rewarded, matched, no other-spout lick | 1.94 | 2.27 | 2.85 | 2.00 | 0.86 |
| Unrewarded, no other-spout lick within 1 s | 2.04 | 1.31 | 0.07 | −0.43 | −0.59 |

So these trials are not unrewarded trials in disguise (they stay about 1 z above unrewarded trials from
0.4 s on), but their reward response is a third to a half of the usual one. The DA response to reward
follows how much the mouse licks at the rewarded spout, and these are trials on which it did so much
less: the tongue touched one spout and went straight to the other. Whether
the mouse did not notice the water, or noticed it later, cannot be told from contact times; either way
these trials are not "a rewarded trial plus a lick to the other spout", and the large negative DA
difference there (−0.89 z in 4.3, −0.55 z in the model) is a missing or cut-short reward response, not
a response to the lick. It says nothing for or against a regret signal.

*What else could explain it:* some of these trials may be mis-assigned choices (the first contact counted
as the choice was a brush on the way to the spout the mouse was going for). That would equally produce
a small reward response and an immediate lick elsewhere.

### 4.9 A joint event model with both alignments and movement (figures `controls/model/fig/1_kernels_noME.png`, `11_lick_span.png`, `4_recovery.png`, `10_separation.png`, `3_window_means.png`)

One regression per session and signal on the 20 Hz trace (nothing smoothed, missing samples left out),
with a response shape (kernel) for each kind of event: the go cue; the outcome at the choice lick
(rewarded, unrewarded, auto water) and its scaling with the model's prediction error; every lick, and
every other-spout lick; and, each with its own kernel from −1.5 to +2.5 s, early and late regret licks,
early and late other-spout licks after rewards, and late chosen-spout bout starts after failures and
after rewards; with or without motion energy. A regret-lick kernel here means "what is extra at this
lick beyond an ordinary lick, an ordinary other-spout lick and the outcome response". DA: 24 sites, 15
mice, 281 sessions (247 with video), 6,971 early and 4,596 late regret licks. NE: 12 sites, 10 mice, 124
sessions (107 with video), 2,244 and 1,493.

Regret-lick kernels, mean over the pre-stated windows (z; [95 % interval], p, mice negative / n):

| Signal | Lick | Window | Without ME | With ME | Two or more licks, without ME |
|---|---|---|---|---|---|
| DA | early | before | +0.04 [−0.06, 0.14], p = 0.56, 7/15 | +0.05, p = 0.45 | +0.01, n.s. |
| DA | early | after | −0.04 [−0.09, 0.02], p = 0.21, 9/15 | −0.03, p = 0.23 | +0.03, n.s. |
| DA | late | before | −0.11 [−0.19, −0.02], p = 0.030, 12/15 | −0.06, p = 0.17 | −0.13, p = 0.042 |
| DA | late | after | **−0.14 [−0.24, −0.04], p = 0.007, 12/15** | −0.11, p = 0.018, 11/15 | −0.03, n.s. |
| NE | early | before | −0.03, p = 0.70 | −0.01 | −0.21 [−0.34, −0.07], p = 0.020, 8/10 |
| NE | early | after | +0.13 [−0.05, 0.30], p = 0.23 | +0.07 | −0.22 [−0.39, −0.05], p = 0.027, 8/10 |
| NE | late | before | +0.62 [0.41, 0.83], p = 0.002, 0/10 | +0.09, p = 0.020 | +0.40 [0.32, 0.48], p = 0.004, 0/9 |
| NE | late | after | +0.59 [0.40, 0.78], p = 0.002, 0/10 | −0.04, p = 0.28 | +0.18 [0.07, 0.30], p = 0.020, 2/9 |

- **The one cell that passes the sign criterion, DA after late licks (−0.14 z), is not about regret.**
  The same kernel is found at chosen-spout bout starts after failures (−0.13) and after rewards (−0.12),
  and a larger one at late other-spout licks after rewards (−0.22). Late regret minus chosen-spout bout
  start after failure: −0.01 (p = 0.64); in the 0.4 to 0.7 s trough window +0.00 (p = 0.93). This is the
  model's version of 4.5 and agrees with it. With motion energy it no longer meets p < 0.0125. With two
  or more licks it is absent (−0.03) and the trough is *shallower* than at chosen-spout bout starts
  (+0.13, p = 0.02).
- **Early licks: a brief dip of about −0.17 z from 0 to 0.3 s after the lick** is visible in the early
  DA kernel (the 0 to 1 s mean is −0.04, not different from zero). The generic lick kernel has the same
  shape (a rise before a lick, a dip after it); the regret kernel says the dip after this particular
  lick is slightly deeper than after an average lick. Its size is about a tenth of the omission dip.
- **NE with two or more licks, early:** −0.21 before and −0.22 after (p = 0.02 and 0.03, 8/10 mice), not
  significant at the pre-stated level, and gone with motion energy in the model (−0.00, +0.06). This is
  the only place where NE shows a negative sign; the matched-trial comparison of the same events is
  clearly positive (+0.13, +0.60; 4.2), so it reflects what the model has already assigned to the lick
  and outcome kernels, not a dip in the trace.
- **A design artefact, and what depends on it.** In the first version the kernels for "every lick" ran
  only from −0.5 to +1 s, and every event kernel showed a step at −0.5 s, exactly at the edge of the
  before window. Refitted with the lick kernels as wide as the event kernels (−1.5 to +2.5 s; the design
  stays well conditioned: window variances within 3 % of the original), the step is gone. The after
  windows and the trough do not move (DA late after −0.136, p = 0.008, 12/15; trough contrasts
  unchanged). The before windows move by 0.01 to 0.04 z: DA late before becomes −0.10 (p = 0.064, 11/15)
  and so does not hold; the early regret kernels do not change (+0.02, −0.04). The matched-trial
  comparison of 4.2 has no such problem and is the reference for the before window (DA +0.18, 0/15 mice
  negative).
- **How small a dip the model could have found.** Dips of known size were added to the data at the
  regret licks and the model refitted: it returns 99 % of what was added. From the spread across mice,
  the smallest window-mean dip that would have passed the sign criterion is about −0.08 z (after) to
  −0.18 z (before) for DA at early licks, −0.14 / −0.13 z at late licks, and about −0.3 z for NE. A DA
  dip of half the omission dip (−0.64 z) would have been found many times over.
- **What the model cannot do for early licks.** An extra response locked to the *outcome* but present
  only on regret trials, when added to the data, ends up almost entirely in the early regret-lick kernel
  (97 to 108 %). The model therefore cannot say whether something specific to early-regret trials is
  locked to the lick or to the outcome 0.2 to 0.6 s earlier. A design that gives regret trials their own
  outcome kernel removes the leak, at the price of a 10- to 20-fold loss of precision for the early
  kernel; it then returns a negative lick kernel (DA before −0.18, p = 0.004; after −0.17, p = 0.018)
  together with a positive outcome kernel on the same trials (+0.25 z at 0.1 to 0.4 s). The two trade
  off against each other and neither can be trusted alone. The raw latency split of 4.4 is the answer
  to this question instead: the difference from matched trials is a rise that travels with the lick,
  and no dip at either alignment.
- Adding the regret-lick kernels does not improve the prediction of held-out data (change in explained
  variance −0.0010 for DA, −0.0005 for NE; slightly negative in every version), whereas adding motion
  energy does (+0.013 DA, +0.22 NE). Other bases and penalties, and auto water put back, give the same
  results.

*What else could explain it:* each kernel is measured against an average lick. A lick that starts a bout
after a pause lacks the rise that precedes licks inside a train, so a "dip" relative to the average lick
can appear with no change in dopamine release specific to that lick.

*Not checked independently:* the joint model was fitted once, by one agent, and not recomputed by a second. Each conclusion drawn from
it above has a model-free counterpart that was recomputed independently (4.2, 4.4, 4.5).

### 4.10 NE and movement

NE is higher around other-spout licks in every comparison. How much of that is the movement?

| NE, late other-spout licks after failure | Raw | With motion energy accounted for | Left |
|---|---|---|---|
| Joint model kernel, after window (10 mice, 88 sessions, 1,234 licks) | +0.60 [0.40, 0.79] | −0.04 [−0.14, 0.05], p = 0.28 | about 0 % |
| Joint model kernel, before window | +0.63 | +0.09 [0.01, 0.17], p = 0.020 | 15 % |
| Same, motion energy at short lags only (−0.2 to +0.5 s) | +0.60 | −0.05 | about 0 % |
| Regret minus matched trials, after window, per-mouse regression on the ME difference (10 mice, 99 sessions, 1,171 trials) | +0.99 | +0.49 [0.26, 0.71], p = 0.002, 0/10 negative | about half |
| Bout start minus pseudo-event, 0.4 to 0.7 s (per-site regression on ME) | +0.98 | +0.42 [0.12, 0.73] | about 40 % |
| Other-spout minus chosen-spout bout start, 0.4 to 0.7 s | +0.33, 0/10 negative | +0.25, p = 0.027 | most |
| Joint model: late regret kernel minus chosen-spout bout start kernel | about +0.05 | −0.15, p = 0.006 | none |

For early regret licks: regret minus matched +0.55 raw, +0.11 [−0.01, 0.22] (p = 0.064) with the ME
difference regressed out; model kernel +0.12 without and +0.07 with ME (neither different from zero).

The two approaches disagree on how much is left (none, or about half) and the reason is method, not
biology: the model fits motion energy sample by sample in every session (it explains 22 % of held-out NE
variance), while the trial-wise regressions use one slope on a noisy per-trial difference, which
under-corrects. What can be said: most of NE's elevation around other-spout licks goes with body
movement, and in the model none of it is specific to the other spout. What cannot be said: whether the
remainder (if any) is arousal that accompanies movement or a separate signal at the lick; motion energy
is a coarse measure of movement (it does not see the tongue), and removing it removes anything that
co-varies with it. In no version is there a negative NE deflection.

*What else could explain it:* NE on these trials is also slightly higher before the choice lick
(+0.07 z, 4.2), a state difference between trials that no lick can have caused.

### 4.11 Robustness of the headlines (table `main/robustness/robustness.csv`; figures `main/fig/phase2/12_robustness_00.png` to `12_robustness_15.png`)

Every headline of sections 2 to 4.3 was recomputed with the same code under 20 to 22 other settings:
other definitions of the regret lick (strict lick rule; the 40 ms rule alone; two or more other-spout
licks; early licks from 0.2 s only; a 1.5 s boundary; any lick before the cue; late only), other trial
sets (auto water put back; the 13 reward-delay sessions included; the 2 suspect sessions included),
subsets (left and right choices; first and second half of the session; each mouse's earlier and later
sessions; task stage; sessions with video; DA hemispheres separately) and with each mouse left out.

**Auto water** (the treatment under review). Putting auto-water trials and the trial after one back adds
479 failures (67,646 → 68,125; all of them trials *after* an auto-water trial, since an auto-water trial
with water delivered is a success; 197 sessions, 15 mice) and 1,661 successes (59,611 → 61,272: 1,100
auto-water trials and 639 trials after one, some both). No headline changes: incidence difference and
hazard ratio unchanged (hazard ratio log2 2.03 against 2.21), P(switch) difference 0.264 against 0.263,
added prediction unchanged, DA and NE differences identical to two decimals. One line moves: the
per-lick strength of an early other-spout lick after a failure minus after a reward goes from +0.03
(p = 0.95) to −0.26 log-odds (p = 0.049, 10/14 mice), that is, towards a *stronger* lick after rewards;
one nominal result among about 20 variants, and in the direction that further weakens any claim that the
post-failure lick is special.

| Headline | Default | Range over variants | Does any variant change the conclusion? |
|---|---|---|---|
| Early other-spout lick, failure minus success (share of trials) | 0.078 (0.103 vs 0.024), 15/15 | 0.035 (two or more licks) to 0.111 (final task stage); 0.056 in later, 0.098 in earlier sessions | No. "Late only" is −0.013 (5/15, p = 0.14): late licks are not specific to failures (section 2) |
| Rate of first other-spout licks in the first second, failure / success | 4.6 times (log2 2.21), 15/15 | log2 2.03 to 2.59 (from 0.2 s) | No |
| P(switch next), early regret lick vs no other-spout lick | 0.345 vs 0.082 | difference 0.24 to 0.31 | No |
| Added prediction over history + model: any / early / late (mbit) | 23.9 / 11.1 / 17.7, 15/15 | all positive, p < 0.001 everywhere; two or more licks 18.8 / 8.3 / 13.9; earlier sessions 30.6, later 20.0 | No |
| Per-lick strength, early, failure minus success (log-odds) | +0.03, p = 0.95 | −0.26 to +0.26, sign changes in 9 variants | No: no difference in any direction that holds |
| Early window given late + last lick (mbit) | +0.6, p = 0.36, 7/15 | −0.4 to +2.1; only left choices reach p = 0.015 | No: nothing added |
| DA before an early / late regret lick (R+ − R−, z) | +0.18 / +0.18 | positive and significant in every variant (minimum +0.12) | No |
| DA after an early / late regret lick | +0.02 / −0.00 | not different from zero in any variant; largest +0.08 (two or more licks, p = 0.07) | No: no dip in any variant |
| NE before / after, early; before / after, late | +0.13 / +0.55; +0.84 / +1.03 | positive and significant in every variant | No |

*What else could explain it:* the variants share the same data and are not independent tests; they show
that no single choice of definition or trial set produces or hides the results, not that the results
are replicated.

### 4.12 Verdict against the criteria of section 0

| Criterion (section 0) | DA (lateral accumbens) | NE (prelimbic) |
|---|---|---|
| 1. Sign: negative around the regret lick in at least 3/4 of mice, p < 0.0125 | **Not met** in the pre-stated comparison: early before +0.18 (0/15 mice negative), after +0.02 (6/15); late before +0.17 (1/15), after −0.00 (6/15). Same with two or more licks. In the joint model one cell is negative: late, after, −0.14 z (12/15, p = 0.007) | **Not met:** positive in every cell (+0.13 to +1.03; 0 or 1 of 10 mice negative) |
| 2. Time-locked to the lick | What travels with the lick is a *rise* before it (4.4), then, for licks that start a bout, a shallow trough 0.4 to 0.7 s after it (−0.13 z) | The excess is not locked to the lick (its peak stays about 1 s after the choice) and grows with how long the mouse keeps moving |
| 3. Not movement; more negative than at same-spout licks and at other-spout licks after rewards | **Not met.** The trough is the same at chosen-spout bout starts (other minus chosen +0.02 [−0.06, 0.09]) and larger after rewards (−0.33); with motion energy in the model it no longer reaches p < 0.0125. Against a same-spout lick at the same latency the regret lick is −0.04 z [−0.08, 0.01] lower, single contacts only | Not applicable (no negative deflection); the positive one mostly goes with motion energy |
| 4. Large: at least half of the omission dip (−1.33 z as defined; −0.40 z against the quiet level) | **Not met.** The trough at late licks is −0.13 z: 10 % of the dip as defined, a third of the smaller reference, and not specific to regret licks. A regret-specific part (other minus chosen) is at most −0.06 z | Not applicable |

**The prediction is not supported.** Neither DA nor NE shows a large negative deflection around regret
licks, before or after them, early or late, with one contact or with two or more. Three statements have
to be kept apart:

1. **Late other-spout licks (1 s or later), DA:** a dip of half the omission dip could have been seen
   (0.7 to 0.8 z of room above the floor) and is excluded; the largest dip the data allow in the window
   mean is −0.10 z, and the small trough that is there (−0.13 z at 0.4 to 0.7 s) follows every lick that
   starts a bout.
2. **Early regret licks (under 1 s), DA:** no dip is detectable in the mean over the second after the
   lick (+0.02 z; at most −0.05 z; there was 0.62 z of room for the mean), **and a deeper minimum could
   not have been detected**, because the minimum after an early lick already sits at the floor of the
   signal (0.04 z above the average trial minimum). "No dip" for early licks therefore means "no dip in
   the mean, and the test of the minimum is uninformative", not "shown to be absent".
3. **NE:** not at a floor (about 3 z of room); it is higher, not lower, around regret licks, and most or
   all of that goes with movement.

What was found instead, with the opposite sign from the prediction: DA is slightly **higher** before an
other-spout lick (+0.18 z in the half second before it against matched trials, 0/15 mice negative;
+0.15 to +0.29 z at 0.15 to 0.5 s after the outcome, depending on the method, with the model's
prediction error held fixed or matched), and moment by moment higher DA precedes other-spout licks. The
plain alternative is that this is the rise that precedes any lick starting a bout: before a late
other-spout lick and before a late chosen-spout lick it is about +0.3 z (difference +0.02
[−0.08, 0.11]).

## 5. What could not be determined

- **Whether DA falls further after an early regret lick.** The minimum is at the floor (4.7); only the
  mean could be tested. Whether the floor is the sensor's or that of dopamine release is also unknown.
- **Lick-locked or outcome-locked, by a model.** For early licks the joint model cannot assign an effect
  to the lick or to the outcome 0.2 to 0.6 s before it (4.9). The raw latency split (4.4) shows that
  what differs from matched trials in DA is a rise that travels with the lick; the timing of its peak is
  too noisy to give a slope (95 % interval −1.1 to 1.3).
- **Whether a single early contact on the other spout is a deliberate lick.** There is no contact
  duration and no tongue tracking in these data. Timing says single contacts come one lick cycle after
  the last chosen-spout lick (0.20 s, like the first lick of a run; an ordinary interval is 0.16 s), 17 %
  sit inside an ongoing train on the chosen spout, 48 % end it, 35 % come after a pause; after 44 % of
  them the mouse goes back to the chosen spout. They predict a switch less well than runs (0.29 against
  0.41, 15/15 mice) but far above no lick (0.08). Licks in the first 0.2 s look like one movement across
  both spouts. This is why "two or more licks" is carried throughout; it changes no conclusion.
- **Whether the regret lick causes the switch or announces it** (section 3.3).
- **What the small DA trough after a bout-starting lick is:** a movement-related component (possibly
  including a movement artefact in the fluorescence; no artefact control was applied here, and the
  dLight isosbestic channel is not a clean one), or the response to a contact that yields nothing. It is
  the same on both spouts either way.
- **How much of NE's elevation is more than movement** (none in the model, about half in trial-wise
  regressions; 4.10).
- **What happened in the two sessions of mouse 816883** (section 1.1): that needs the rig records.
- **Whether early other-spout licks after rewards are trials on which the mouse did not notice the
  water** (4.8).
- **Medial accumbens:** 2 mice; nothing can be concluded.
- **Whether other-spout licks at 1 s or later should be called regret licks.** They are as frequent
  after rewards as after failures, predict a switch at least as well as early ones, and carry the DA
  pattern of any bout-starting lick. Every table gives early and late separately so that either
  definition can be read off; the choice is Matt's.

## 6. What was checked independently

Each of the following was recomputed by a second agent with its own code, from the raw files or from
the verified event tables and session traces, without using the first agent's code:

- the event and lick tables and every task fact of section 1 (all 296 sessions; no mismatch);
- section 2 (incidence, hazard, sequence classes, per-mouse and task-state effects, next-choice rates,
  all candidate definitions): all reproduce;
- section 3 (rows, baselines, every lick term, conditional models, variants, leakage): all reproduce
  within about 1 mbit; three statements were corrected (odds against probability scale; late stronger
  than early; the share of the late effect due to cue postponement);
- sections 4.1 to 4.3 (counts, matched differences per mouse, same-spout control, after-reward control,
  omission dip, variants, leave-one-mouse-out): reproduce to two or three decimals; the same-spout
  difference was found to depend on how the control is matched and is reported that way;
- sections 4.4, 4.5 and 4.8 (latency split, bout starts on either spout, early other-spout licks after
  rewards), from the session traces without the first agents' code: every bout-start statistic reproduces
  to three decimals; the latency-split counts, the position and size of the DA bump, the absence of any
  deflection below −0.13 z and the alignment comparison (direction and significance) reproduce; the
  after-reward numbers reproduce. Not reproduced, and removed or restated above: the times of the
  maximum of the DA difference per bin (unstable), the size of the pre-lick DA excess of 4.6 (+0.15 by
  plain matching against +0.29 by regression), one trial count (1,311, not 1,219), and "NE peaks at
  about 1.0 s in every bin" (0.8 to 1.2 s);
- the integration into one module (112 tables of the separate runs reproduced by the single module,
  largest difference 9e-16; six tables compared directly, identical), the spout-identity numbers, the
  single-contact numbers and the auto-water counts and robustness rows: all reproduce. One correction of
  framing (section 1.1): that the valve side and the first lick agree with the choice column is true by
  construction and is no evidence about the wiring.

Not recomputed independently: the joint event model (4.9, 4.10 model rows), the hazard models and
regression-adjusted values of 4.6, the floor measures of 4.7, and the robustness table beyond its
auto-water and definition rows (it calls the same code as the checked headlines).

## Choices I made

Each line: the choice, the main alternative, and whether it likely matters. None of these was specified
by Matt unless marked.

**What counts as a regret lick**

- *Working definition: the first other-spout lick less than 1.0 s after the choice lick of a failure.*
  The 1.0 s boundary is where the failure-to-success ratio of the lick rate returns to 1 (section 2.1).
  Alternative: any other-spout lick before the next cue, or a 1.5 s boundary. It matters for question 1
  (late licks are as common after rewards) and not for questions 2 and 3 (late licks are reported beside
  early ones everywhere; 1.5 s gives the same numbers). **Whether licks at 1 s or later count as regret
  licks is Matt's decision; every table gives both.**
- *One contact is enough.* Alternative: two or more other-spout licks within 0.5 s (43 % of early regret
  licks). Carried beside the default in every neural result and in the prediction; it changes no
  conclusion. It lowers the incidence (4.5 % of failures against 0.9 % of successes).
- *Lick identity:* the project's 40 ms rule, plus dropping the later member of a left/right pair less than
  1 ms apart (cross-talk) and a single contact lying between two licks of the other spout less than 0.25 s
  apart. Alternatives: the 40 ms rule alone, or a strict 0.40 s rule. Hardly matters (11,765 / 11,772 /
  11,293 trials with an other-spout lick).

**Which trials**

- *Failure = an answered trial on which no water was delivered* (delivered auto water counts as reward:
  the project's rule). A session's last trial is left out (no next cue).
- *Auto water (under review): auto-water trials (1,161 answered) and the trial after one (1,176) are in
  neither the failure nor the success set.* Alternative: put both back. Shown for every headline
  (section 4.11); nothing changes.
- *The 13 sessions with a delay between the choice lick and water (5 mice, 4,002 answered trials) are left
  out,* because the mouse cannot know at the choice lick that nothing is coming. Alternative: keep them.
  Matters little for the totals; in the 7 sessions with 1 to 8 s delays early other-spout licks are not
  specific to failures (0.19 vs 0.22), as expected if the mouse is still waiting.
- *Two sessions of mouse 816883 (2025-12-23, 2025-12-24) are left out* because the lick channels look
  swapped relative to the water valves (section 1.1). Rule: an immediate-reward session with at least 20
  rewarded trials in which more than half have an other-spout lick within 1 s; no other session comes
  near. 440 failures and 338 successes. Alternative: keep them, or relabel their licks once the rig
  records say which line was crossed (robustness table); matters little.
- *Sites need at least 5 sessions* (the project's `MIN_SESSIONS`); two hemispheres of a mouse are averaged
  before the mouse enters a test. DA = lateral accumbens only, NE = prelimbic only; medial accumbens
  (2 mice) is shown but not interpreted.

**How the neural comparisons are made**

- *Matched trials (R−):* failures of the same session without an other-spout lick and without a cue until
  L + 1 s, in the same third of the session, with the same previous outcome and the same third of the
  model's prediction error; all candidates averaged. Alternative: latency only. Same results, but only
  the full match balances prediction error and previous outcome.
- *Windows:* before = −0.5 to 0 s, after = 0 to +1 s from the lick, fixed in section 0 before the neural
  data were drawn; a window value needs 90 % of its samples. The trough window for late licks
  (0.4 to 0.7 s) was set afterwards from the raw data and is marked as such wherever it is used.
- *Size reference:* the omission dip as section 0 defined it (below the 0.2 s before the choice lick:
  DA −1.33 z) and, because that reference sits on the rise to the choice lick, also below the quiet level
  1 to 2 s before it (−0.40 z). Fractions are given against both.
- *Significance:* p < 0.0125 for the four pre-stated tests, as stated in section 0; other tests are
  descriptive. Mice are the unit throughout (Wilcoxon signed-rank; t-based 95 % intervals).
- *No smoothing or filtering of any trace;* missing samples stay missing; every trial is cut at its next
  go cue.
- *Motion energy:* bottom camera, in SDs above the session floor; analyses with ME use the sessions with
  usable video only (247 of 281), and comparisons with and without ME are made on identical sessions.
- *The same-spout control* is matched like the pseudo-events in the checked version; the first
  version (latency only) made a 0.04 z difference look like 0.08 z.

**The prediction models (question 2)**

- Ridge logistic regression per mouse (penalty 1 on standardised predictors), whole sessions held out (up
  to 5 folds), scored in held-out bits per trial. A mouse needs 30 switches; a window term needs 10 trials
  with and without the lick. Rows need five earlier answered trials and a usable model fit (the 10
  poor-fit sessions drop out). Alternatives (other penalty, baseline without model values) are in the
  sensitivity rows; they do not change the reading.
- A window counted towards a trial only if it ends before that trial's next cue.

**The joint event model and trial-level tests (question 3)** are listed with their own choices in
sections 4.4 to 4.10 (kernel spans, basis, the separation design, the bout-start definition, the floor
measure, the hazard bins), and in full in `briefs/D1_final_report.md` and `briefs/D2_final_report.md` in the output folder.

**Process**

- The criteria in section 0 were written and committed before any neural trace was drawn, and are kept
  as written; where a measure defined there turned out to be a poor reference (the omission-dip
  baseline, the after-reward control for early licks) the report says so instead of changing it.
- Every workstream's headline numbers were recomputed by a second agent with its own code before they
  entered this report (listed in section 6).
