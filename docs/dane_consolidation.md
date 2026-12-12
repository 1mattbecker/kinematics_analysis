# DA/NE movement and coupling: scientific consolidation (proposal)

_Branch `remote/dane-consolidation`, from `remote/dane-movement` at `cdcbeff`. Drafted 2026-12-10. Status: a
proposal for discussion. Nothing in the analysis code has changed. Every number below is copied from an
existing report in `docs/dane_ports/`; none was recomputed for this document._

This document reviews the movement and DA–NE coupling work as a whole and proposes a smaller, ordered set of
analyses. It replaces nothing yet. `docs/dane_movement_plan.md` stays the record of what was built and decided.

Terms used throughout:

- **DA**: dLight in lateral nucleus accumbens (latNAcc). **NE**: calcium in LC axons in prelimbic cortex (PL).
  **ME**: video motion energy, bottom camera unless stated, in SDs above the session floor.
- **Within-outcome RPE slope**: the slope of a response on the behaviour model's RPE, fit separately on rewarded
  and on unrewarded trials. Within one outcome, RPE = outcome − Q_chosen, so this slope is a slope on
  −Q_chosen: it measures how the response depends on what the mouse expected.
- **Pre-cue level**: the mean of a signal over the 1 s before the go cue.
- **Site rule / pair rule**: all sessions of a fiber site (15 DA mice, 9–10 NE mice) / sessions with DA and NE
  recorded together on one side (10 mice).

---

## 1. Bottom line

1. **The twenty modules answer five questions.** They were built in the order the questions came up, so the same
   regression appears in several places with different windows, covariates and trial sets. Section 4 gives the
   five-stage order I propose; section 9 maps every module onto it.
2. **All the movement controls estimate one quantity.** When a movement covariate changes a task coefficient, the
   change equals (how much the signal follows movement) × (how much movement itself follows the task variable).
   The covariate fits, the reward-history regression, the between-trial kernel and matching differ only in how
   they estimate the first factor and which movement measure they use. Section 3 uses this to explain the
   results that look contradictory.
3. **Movement carries every task variable we test in the neural signals**: outcome, expected value before the
   cue, RPE within outcome and reward history. So no regression can say whether a signal is "explained by"
   movement or "shares a cause" with it. What the data can give is the share of a neural effect that movement
   predicts, under a stated assumption about the movement-to-signal mapping.
4. **DA: established.** Its relation to movement is licking. Its reward response is partly lick-related (one
   third to two thirds, depending on the method). Its dependence on expectation survives every movement control.
5. **NE: the central claim is not yet secure.** "NE's RPE on unrewarded trials is explained by movement" holds
   with a baseline-subtracted ME covariate and with the between-trial kernel, fails under matching on
   post-outcome ME, depends on whether RT is a nuisance term, and depended on the session set in one comparison.
   The reports support a simpler reading that has not been tested directly: this effect is mostly a
   *pre-cue* difference (mice move more, and NE is higher, before the cue when value is high) that enters through
   baseline subtraction. One analysis on existing tables would settle it (section 7, E1).
6. **The baseline convention matters more than any movement control.** DA's RPE terms change sign without
   baseline subtraction. Rachel's functions subtract it, Stefano enters it as a regressor, and Rachel's history
   regression has no intercept, which flips NE's history weights. These are not ours to harmonize alone.
7. **DA–NE coupling has two distinct findings, not five.** In continuous time the coupling (r ≈ 0.21) is entirely
   task- and movement-locked, and task and movement cannot be separated as its source. Trial by trial, within an
   outcome, response sizes still co-vary (r 0.11–0.17) and about three quarters of that is not accounted for by
   anything we measured. Timing coupling is weak and near the limit of what the filtered signal can show.
   *Update 2026-12-12 (stage 5, `docs/dane_results/stage5_trial_coupling.md`):* given task and movement the
   within-outcome r is 0.07–0.11 in five of six windows (0–2 s: 0.095 rewarded, 0.079 unrewarded; 10 mice).
   Movement shares 0–30 % at 0.33–1 s, depending on convention and outcome, and none at 0–2 s; RT, RPE and trial
   position share none. Without covariates the 0–2 s change r (0.09) is about two thirds pre-cue-related.
8. **Several open to-dos should be dropped or reframed** (section 7): one proposed analysis is fixed by algebra
   and cannot inform, the timing-detection work runs into the 3 Hz filter, and the decoding score problem is a
   property of the cross-validation, not a finding.

---

## 2. What we currently understand

Strength of evidence: **A** = consistent across methods and mice; **B** = holds under the default but depends on
a named choice; **C** = open or contradictory.

### Question 1. How much of reward, value and RPE coding does movement account for?

| Finding | Evidence | Strength |
|---|---|---|
| NE follows movement in general; DA follows licking. NE–ME zero-lag r 0.53, and 0.45 outside lick bouts. DA–ME 0.31 overall but 0.01–0.03 outside lick bouts; DA–lick rate 0.51. | M-4, M-14 | A |
| NE responds at every movement type, including spontaneous movement without licking (0.37 z) and lick bouts outside trials (0.48 z). DA responds only at rewarded licking; ≈ 0 at lick bouts outside trials. | M-2 | A |
| ME alone explains 40% of NE's variance and task events 17–20%. For DA it is 15% and 42–48%. Beyond events and licks, ME adds 0.24 to NE and 0.02 to DA. | M-3 | A |
| Movement itself depends on the task: ME is 1.05 SD higher after reward; pre-cue ME rises with Q_chosen (r ≈ +0.10, 14–15/15 mice); ME has within-outcome RPE slopes (0.15 rewarded, 0.22 unrewarded) and a reward-history kernel (sum of lags 1–6 −0.24). Licking falls with RPE within outcome, so the RPE-related movement is not licking. | M-1, M-7, M-8 | A |
| DA's reward response is partly lick-related: 0.99 to 0.65 with the between-trial kernel, 1.27 to 0.42 with lick counts in the window. Reward and consumption licking are confounded by design, so this is a range, not an estimate. | M-8, M-9 | B |
| DA's RPE slope on unrewarded trials survives everything (0.36–0.47, 15/15 mice). It exists only relative to the pre-cue level: without baseline subtraction it is ≈ 0 or negative. | M-7, M-9, M-10 | A given subtraction; B overall |
| DA's RPE slope on rewarded trials is not significant across mice in any window (0.13, 10/15; five mice at or below zero, sign stable within mouse). It becomes significant with lick covariates (0.27, 12/15). | M-7, M-8 | C |
| NE's reward term is absorbed by movement (0.17 to −0.02 with the between-trial kernel). ME-only controls over-subtract it and drive it negative (−0.14 to −0.39). | M-8, M-9 | B |
| NE's RPE slope on unrewarded trials (0.16–0.18) goes to ≈ 0 with an ME covariate or kernel, but is unchanged by matching on post-outcome ME (0.23 to 0.23). | M-7, M-8, M-9 vs M-10 | **C** |
| NE's RPE slope on rewarded trials survives at about half (0.33 to 0.17–0.23, 8/9 mice) in the late window; the first 0.5 s is movement. Whether this is an outcome response or a slower decay of the cue response is untested. | M-8, M-9, M-10 | B |
| Over time, DA's dependence on expectation is negative during the cue response and reverses after the outcome. NE's is small at the cue and grows 0.3–1 s after the outcome on rewarded trials; on unrewarded trials the growth depends on RT. | M-10 (d) | A for DA; B for NE |

### Question 2. How do DA and NE co-vary, and what accounts for it?

| Finding | Evidence | Strength |
|---|---|---|
| Continuous DA–NE zero-lag r is 0.21 (10/10 mice), present from 0.5 s to 2 min timescales. | M-4, M-6 | A |
| The task model removes all of it (to 0.01). ME alone removes most of it (to 0.04). Entered first, task takes 0.202 and ME 0.184 of the 0.186 they predict together: it is the same covariance, and it cannot be assigned to one of them. | M-6 | A |
| After task and ME a small positive residual remains (0.04, 9/10 mice), and a negative slow component (2–10 min). | M-6 | B |
| The coupling does not depend on hemisphere: DA from the opposite NAc couples as much (0.216 vs 0.200, 5 mice). | M-17 | B (5 mice) |
| Most large DA transients have an NE partner; most large NE transients have no DA partner (59% solo), and those are commonest in quiet periods. | M-5 | B (threshold- and noise-dependent) |
| Within an outcome, DA and NE response sizes co-vary trial by trial (r 0.17 rewarded, 0.11 unrewarded). Movement removes 20–27%; RT, RPE and slow drift remove almost nothing. *Update 2026-12-12 (stage 5):* those are 0.33–1 s change values. Given task and movement r is 0.07–0.11 in five of six windows; movement shares 0–30 % at 0.33–1 s and none at 0–2 s. | M-7, `fip_15` | A |
| Response timing co-varies weakly on rewarded trials only (ρ 0.09), not explained by movement. | `fip_15` step 2 | C |
| Lags between signals (NE about 0.1 s after DA and after ME) are within what indicator kinetics and the zero-phase 3 Hz filter produce. No statement about precedence is supported. | M-4, M-5, M-16 | A (as a limitation) |

---

## 3. One identity behind all the movement controls

Take any linear model of a response `y` on task terms `T`. Add a movement covariate `m`. The task coefficient
changes by exactly

> change in the coefficient of `T` = − (coefficient of `m` on `y`, given `T`) × (coefficient of `T` on `m`)

In words: the amount a movement control removes is the **movement gain** of the signal times **movement's own
task dependence**. The second factor is something we measured directly (ME's RPE slopes, ME's history kernel).
A rough check on reported numbers (M-8, 0–2 s): NE's ME gain is +0.67 z per ME SD (from the history fit) and ME's
unrewarded RPE slope is 0.21, product 0.14; the reported drop in NE's slope is 0.16 to 0.03.

Three things follow.

**The methods are one family.** They differ in how the gain is estimated and in which movement measure is used:

| Method | Where the gain is estimated | Movement measure | Assumption it adds | Assumption it removes |
|---|---|---|---|---|
| Window covariate (M-7 §6, M-8) | same trials, same window | window ME minus pre-cue ME (the two parts contribute about equally trial to trial; its within-outcome RPE dependence comes only from the pre-cue part, see "Baseline handling"); lick count | linear; one number per trial | — |
| Continuous task regression (M-3) | whole session, lagged | continuous ME, lick events | linear, time-invariant | one number per trial |
| Between-trial kernel (M-9) | between trials only | continuous ME and lick rate | the mapping is the same in and out of the task | the gain cannot have been fit to the outcome period |
| Matching (M-10) | none (no gain) | post-outcome ME level in two windows; lick counts | none on shape | linearity |
| Reward-history regression (M-8) | as window covariate | as window covariate | as window covariate | the behaviour model (uses lagged rewards instead of Q) |

The reward-history kernel and the within-outcome RPE slope are the same quantity in two parametrizations: Q is a
weighted sum of past rewards. M-8's kernel pools both outcomes; M-7's slopes split them.

**"Explained by" versus "shared with" cannot be decided inside this family.** One proposed follow-up (M-8 open
question 3: use ME with its own reward-history kernel removed as the covariate) is fixed by the identity: a
covariate that is orthogonal to the history regressors leaves the history coefficients exactly unchanged. It would
return NE's original kernel whatever the truth is. What can be reported is the *movement-predicted share* under
a fixed-gain assumption, and the between-trial kernel is the cleanest version of that: the gain is measured
where no outcome occurs.

**The apparent contradictions are differences in the movement measure, not in the method.**

| Apparent contradiction | Likely reason (from the reports; untested unless stated) |
|---|---|
| ME covariate and kernel remove NE's unrewarded RPE slope; matching on ME does not. | The covariate is window ME *minus pre-cue ME*; matching used the raw post-outcome level. ME's unrewarded slope is mostly in the pre-cue level (pre-cue slope −0.20 against a baseline-subtracted slope of 0.22–0.33). Matching left pre-cue ME unbalanced by −0.26 SD. NE's pre-cue level follows pre-cue ME (ρ 0.39, M-16). So the covariate mainly removes a pre-cue difference that baseline subtraction had put into both the response and the covariate. **Confirmed by E1 (2026-12-10):** post-outcome ME has no RPE slope within outcome; matching on pre-cue ME gives the covariate result (0.24 → 0.04). |
| NE's reward-history kernel "does not survive" ME + licks, but NE's rewarded RPE slope does. | The kernel pools outcomes: a slope of ≈ 0 on unrewarded trials and half on rewarded trials averages to a small, non-significant kernel (−0.07, p 0.10). Also, the same fit drives NE's current-reward weight negative (0.45 to −0.14), a sign of over-subtraction. |
| The NE unrewarded change with ME was −0.06 (n.s.) on pair sessions and −0.14 (p 0.004) on the site rule. | Not traced (M-7 step 2). Different mice and sessions. It needs tracing before the result is quoted. |
| Continuous residual DA–NE r is ≈ 0 after the task model, but trial response sizes co-vary at r 0.11–0.17. | Different quantities. The continuous residual averages over all time, most of it outside responses, and has a negative slow part. The trial measure is the residual inside outcome windows. A residual r by task epoch would connect them. |
| ME alone removes 57–62% of the trial coupling in late windows; ME + licks removes 6%. | Suppression: DA tracks licks, NE the non-lick part of ME, and ME and licks correlate (0.44). ME + licks is the control to read. |
| Lick covariates raise every RPE slope; ME lowers NE's. | Licking falls with RPE within outcome while ME rises. The RPE-related movement is not licking. |
| The −0.2–0 s pre-outcome baseline flips NE's slopes negative. | Median RT is 0.16 s, so that window is on the cue response. Resolved in M-10 (d); not a contradiction. |

---

### Baseline handling (agreed with Matt 2026-12-10)

The three conventions are one model, post level = task terms + g × pre-cue level, with g fixed at 0 (raw), fixed at
1 (subtracted) or estimated (pre-cue level as a covariate). For NE, g ≈ 0.2 trial to trial. "ME change" makes the
same restriction on the covariate: equal and opposite weights on post-outcome and pre-cue ME.

- **When it matters.** The conventions agree when the predictor is unrelated to the pre-cue level. Q_chosen, RPE
  within outcome and reward history are fixed before the cue and are related to it, so there the conventions
  disagree and statistics alone cannot choose (Lord's paradox). Subtraction is right if the pre-cue difference
  would have persisted through the trial without an outcome; covariate adjustment is right if it would have faded,
  and is biased toward too small a g by noise in the 1 s baseline. The estimated g reflects mostly fast
  fluctuation, so it does not settle how long the slow, Q-related part persists.
- **By case.**

  | Case | Handling |
  |---|---|
  | Describing event-locked responses | subtract a short local baseline, clear of the ~140 ms the zero-phase filter spreads a brief event backwards to 10 % of its peak (stage 1 section 8; corrected 2026-12-12 from "~0.3 s") |
  | Continuous regression (M-3, M-6, M-9 kernels) | no subtraction; drift handled in the model |
  | Outcome (rewarded or not) | conventions mostly agree; report subtracted, note raw |
  | Q_chosen, RPE within outcome, reward history | report pre-cue level, post-outcome level and change; claim an outcome response only if the effect arises after the outcome |
  | ME as a covariate | never as a difference alone: post-outcome level and pre-cue level as two terms |
  | DA–NE trial-by-trial coupling of response size | subtracting two baselines that co-vary adds their covariance to the correlation; report pre-cue, post-outcome and change coupling separately (size of this in our data not yet checked) |

- **Primary display** for anything involving Q, RPE or history: the slope over time on the unsubtracted signal, from
  before the cue through the outcome, DA, NE and ME on the same axes. It works as a pre-trend check: flat until the
  outcome and then moving justifies subtraction; already changing between cue and outcome means the claim has to be
  about levels. Window statistics are reported as the pre / post / change triple.
- **For co-authors.** Rachel's subtraction and Stefano's baseline regressor are the g = 1 and estimated-g versions
  of the same model.
- **Numbers behind this** (`docs/dane_ports/c1_ne_precue_check.md`): pre-cue and post-outcome ME correlate at
  r ≈ 0.10–0.14 within session and outcome; ME change correlates +0.53 to +0.67 with the post-outcome part and −0.63
  to −0.77 with the pre-cue part. Slopes on reward / RPE unrewarded / RPE rewarded: pre-cue ME +0.23 / −0.25 / −0.17,
  post-outcome ME +0.92 / −0.03 / 0.00.

## 4. Proposed progression

Five stages, each a question a newcomer would ask next. Each stage names one canonical analysis. Stage 6 is
supporting material.

### Stage 1. What do DA, NE and movement look like?

- **Canonical:** one example session with DA, NE, ME, licks and task events; then the three signals aligned to
  the go cue and the choice, by outcome; then aligned to movement of four kinds (rewarded and unrewarded
  trial licking, lick bouts outside trials, movement without licking).
- **Shows:** NE moves with any movement; DA with reward and licking; ME carries the outcome.
- **Merges:** M-1 (ME by outcome), M-2, the trace panels of the `fip_15` port, M-16's cue-aligned zoom.
- **Link to co-authors:** Rachel's PSTH module (A-1) owns DA and NE by outcome and RPE bin. Ours adds the ME row
  on the same axes and the movement-aligned view. The `fip_15` port's RPE-group traces duplicate A-1 and can go.
- **Stated here once:** the 3 Hz zero-phase filter (onsets cannot be read; half-rise times within about 15 ms;
  peaks about 30 ms late; a brief event reaches 10 % of its peak about 140 ms early), and the 20 Hz sampling.
  *Update 2026-12-12:* numbers from stage 1 section 8 and `docs/dane_reorg/filter_spread.py` (was "about 10 ms").

### Stage 2. How do the three signals relate, and through which movement?

- **Canonical:** zero-lag correlation and coherence for DA–NE, DA–ME, NE–ME and each signal with lick rate, for
  all time and separately inside and outside lick bouts.
- **Shows:** NE–ME is strong everywhere; DA–ME is licking; the three camera traces are one signal outside
  licking (r 0.93–0.95), so one default ME trace is enough.
- **Merges:** M-4, M-14 §1–2. M-17 (opposite hemisphere) and M-5 (transients) become supporting panels.
- **Simplify:** report zero-lag r, not peak r. Peak r flips sign in sessions with weak coupling (M-4), and peak
  lags are not interpretable.

### Stage 3. How much of each signal, and of their covariance, is task and how much is movement?

- **Canonical:** one continuous-time linear model per session with three blocks (task events, licks, lagged ME).
  From it: variance explained by each block alone and added last; the DA–NE covariance split by block in both
  orders; the residual DA–NE correlation.
- **Shows:** movement is about half of NE's explainable variance and a few percent of DA's; the DA–NE covariance
  is one shared task-and-movement component.
- **Merges:** M-3, M-6, M-14 §3. The same model fit on between-trial samples only is M-9's kernel, so M-9's
  fitting code belongs here and its RPE test in stage 4.
- **Relegate:** M-3's three task-model variants (events; + licks; + RPE) to one default with the others as a
  sensitivity row. M-3's "RPE unique variance" (< 1.5% of variance) is the weakest form of the stage-4 question
  and can leave the main text.

### Stage 4. Does reward, value and RPE coding survive movement?

- **Canonical:** one trial-level model on the S-4 table:
  `response ~ outcome + expectation within outcome + pre-cue terms + movement terms + nuisance`,
  fit per site and session, in fixed windows and at every time lag. Run for DA, NE and ME itself.
- **Order of presentation:**
  1. Movement's own task dependence (ME and licks as the response). This is the second factor of the identity.
  2. The neural terms without movement, with the three baseline conventions side by side.
  3. The same terms with movement: window covariates first (simple), then on the residual of the between-trial
     kernel (stringent), then on matched trials (no linearity).
  4. The time course of the within-outcome slope, with and without RT.
- **Merges:** M-7 (§1, 2, 6 and step 3), M-8, M-9's RPE test, M-10, M-10 (d). M-7 §2 and M-10 (d) are the same
  by-lag fit and become one.
- **M-8 becomes a view, not a module:** the same model with lagged rewards in place of Q, on the co-authors'
  signal and window, so that our control can be laid over Stefano's kernels in his units.
- **M-9 stays distinct** inside this stage. It is the only control whose gain was not fit to the outcome
  period. Its earlier variants (lick-free samples; non-outcome samples) stay as two bounds in one table.
- **M-10 matching shrinks** to one matched comparison whose variables match the covariate definition (pre-cue
  ME, post-outcome ME, licks). Lick-only matching repeats M-7 step 3 and can go.
- **M-11 decoding** is supporting. Its one result not available elsewhere: ME carries within-outcome RPE
  information beyond DA and NE together (+0.047, 10/10 mice).
  *Update 2026-12-12 (port into `outcome_coding_supp.py`):* that +0.047 uses change features (window minus
  pre-cue). On the post-outcome level the rewarded gain is +0.029 (7/10, p .19, not detected); unrewarded +0.050
  (7/10, p .027) and all trials +0.046 (10/10). The rewarded result came mostly through ME's subtracted pre-cue
  level, which falls with RPE, as E1 found for ME's slope.

### Stage 5. Do DA and NE co-vary beyond what task and movement predict?

- **Canonical:** within outcome, the trial-by-trial correlation of DA and NE response size; then the same given
  movement (ME level + licks), RT, RPE and drift, each as the share removed.
- **Shows:** r 0.11–0.17, about three quarters unexplained. These numbers are for the 0.33–1 s window, where the
  coupling is largest (residual r 0.14 against 0.09 for 0–2 s). The window for this stage has to be chosen and
  named before more work, since it changes the size of the headline.
  *Update 2026-12-12 (stage 5 result):* the primary window is 0–2 s. Given task and movement (ME as two terms,
  licks, RPE, trial position) the within-outcome r is 0.095 rewarded and 0.079 unrewarded (10 mice), and 0.07–0.11 in
  five of six windows. Movement shares 30 % (CI 7–48 %) at 0.33–1 s on rewarded trials under the change convention,
  less with CIs including 0 in the other cells there, and none at 0–2 s. The 0.33–1 s raw coupling holds under every
  baseline convention; the 0–2 s raw change r is about two thirds pre-cue-related.
- **Merges:** M-7 §3–5 and both `fip_15` coupling steps. These are one analysis done twice with different
  windows and covariates.
- **Relegate:** timing coupling to one supporting panel with its limits stated. Pre-cue level coupling (trial r
  0.04, n.s.; 20-trial means 0.12) to one sentence.

### Stage 6 (supporting). Pre-cue state

- M-12: pre-cue DA is the sum of decaying outcome tails (τ ≈ 6.6 s plus a ~20 s part), which reproduces the
  value curve over reward streaks and carries pre-cue DA's whole relation to RT. NE has no tail.
  *Update 2026-12-12 (stage 6, `docs/dane_results/stage6_precue_state.md`):* one exponential gives τ ≈ 6.6 s; two
  give 6.0 s and a slow τ that is poorly bounded (median 94 s, IQR 20–128 s), so "a ~20 s part" was the low end of
  that range. The tail takes two thirds of pre-cue DA's relation to RT, not all of it: r −0.126 falls to −0.042
  with the tail removed (still negative in 13/15 mice), and to −0.008 (n.s.) only with response size and the reward
  two trials back added. The held-out tail also takes stage 4's pre-cue RPE slope from −0.52 to −0.08.
- **Why it stays in view:** it is the mechanism behind the baseline problem in stage 4. A pre-cue level that sums
  past rewards, subtracted from a response, produces negative weights on past rewards by construction.
- **Where it belongs in the paper** is a question for the group: it speaks to Rachel and Kenta's value analysis
  more than to movement.

---

## 5. Shared definitions and defaults

"Historical" marks a difference that came from the order of work and that I propose to remove. "Sensitivity"
marks an alternative worth keeping because it can change a conclusion. Nothing here has been changed in code.

| Choice | Proposed default | Kept as sensitivity | Historical, to remove | Differs from co-authors? |
|---|---|---|---|---|
| Signal | our z-scored dF/F | — | — | They use `data_z`. Same within 0.02 on M-8's cells, but 5 channels of `data_z` are mis-scaled (note to Rachel pending). |
| Pre-cue level of the response | **to decide with the group.** Report three conventions for the headline terms: subtracted, entered as a covariate, raw. | all three | the −0.2–0 s pre-outcome baseline | **Yes, and it matters.** Rachel's functions, as we reproduced them, subtract; Stefano (per Matt) uses a regressor. DA's RPE terms flip sign raw vs subtracted. No convention is neutral: subtraction over-corrects if the pre-cue level decays before the window (DA's tail, τ ≈ 6.6 s plus a slow, poorly bounded part; update 2026-12-12, stage 6), and a noisy covariate under-corrects. |
| Intercept in the history regression | with intercept | without, to reproduce Rachel's code | — | **Yes.** No intercept flips NE's history weights positive. |
| Outcome window | full 0–2 s as the one primary window, plus the by-lag curve | early 0–0.5 and late 0.5–2 s (effects differ: DA's unrewarded slope is absent early; NE's early window is movement) | 0.33–1.5 s; the data-driven window (method A) and its held-out control (S-4b): they track the fixed windows and add nothing the by-lag curve does not show | Bayer–Glimcher fits use 0–2 s; Rachel's slides 0.3–1.5 s. Keep 0.33–1 s only where a figure of hers is reproduced. |
| ME trace | bottom camera whole frame, floor ÷ SD | side camera as one check per stage | whisker pad and side reruns in every module | — |
| ME as a trial covariate | **level** in the response window, with pre-cue ME as a second covariate | — | window ME minus pre-cue ME as a single covariate (M-7, M-8) | — |
| Licks | lick rate (continuous); lick count in the window (trial); 40 ms refractory filter | bout length | separate lick rules per module | — |
| Expectation | RPE from the behaviour model, within outcome | lagged rewards (model-free) | — | A-2 uses lagged rewards. |
| RT as nuisance | **to decide.** I would make "without RT" primary and show "with RT" beside it. | both | RT included in M-7/8/9 but not in M-10 (d) | — |
| Position in session | kept (`trial_frac`); it changes slopes by ≤ 0.05 | — | — | — |
| Trials | responded; no auto water; not the trial after auto water; `poor_model_fit` sessions out of RPE fits | — | — | to confirm against A-1 |
| Selection | site rule for one signal; pair rule for coupling | **every comparison between methods on identical rows** | comparisons across different session sets | — |
| Aggregation | session, then site, then mouse; Wilcoxon over mice; mice positive reported | hierarchical bootstrap for intervals | unit varying by section | open upstream (animal vs site) |
| Multiplicity | one primary window and term per question, named in advance; the rest labelled sensitivity | — | every window × term tested and reported alike | — |
| Kernel lags | to check: leads up to 1 s let a movement kernel absorb anticipatory signal | a version with leads limited to the filter's reach (about 0.15 s) | — | — |

Two limits of the data that no default removes: NE with usable ME is 9 mice, so the smallest two-sided p is
0.004 and one mouse moves a result; and DA–NE pairs are 10 mice with 2–22 sessions each.

---

## 6. The meanings of "DA–NE coupling"

| Measure | What it is | Needed? | Relation to the others |
|---|---|---|---|
| Continuous correlation and coherence | co-variation over the whole session | Yes, stage 2: the basic observation | the total that the next row splits |
| Covariance split by task and movement | how much of the total each block predicts | Yes, stage 3: the main answer to question 2 in continuous time | residual r is what is left |
| Residual continuous correlation | co-variation the model does not predict | One number in stage 3 | dominated by time outside responses; not the same as the trial measure |
| Trial response size, within outcome | co-variation of response size around the mean response | Yes, stage 5: the only evidence of coupling beyond task and movement | the residual inside outcome windows |
| Transients, shared and solo | the same coupling as events; adds the asymmetry (NE has events without DA) | Supporting | the asymmetry is also visible in stage 1 (NE responds at movements where DA does not) |
| Response timing | co-variation of peak times | Supporting, with limits | may be a by-product of size coupling; not yet checked |
| Pre-cue level | slow co-drift | One sentence | absent trial by trial |

---

## 7. Remaining work, reassessed

### Essential: each resolves a named ambiguity

- **E1. Where NE's unrewarded RPE slope lives.** On one fixed trial set, fit the stage-4 model for NE (and ME)
  with the response raw, baseline-subtracted and with the pre-cue level as a covariate, and with ME entered as
  post-outcome level and pre-cue level separately. Match on pre-cue ME as well. This decides between "outcome
  movement explains it" and "it is a pre-cue state difference", reconciles the covariate, kernel and matching
  results, and may explain the session-set discrepancy from M-7 step 2 (to be traced either way). Existing
  tables suffice.
  **Done 2026-12-10** (`docs/dane_ports/c1_ne_precue_check.md`): ME after the outcome has no RPE slope within
  outcome; its slope under subtraction is its pre-cue level. Matching on pre-cue ME reproduces the covariate
  result (0.24 → 0.04), so the methods agree. After pre-cue ME, NE's unrewarded change (post − pre) is ≈ 0, while
  its raw level keeps a slope of ~0.10 that is also present before the cue: a level difference, not an outcome
  response. NE's rewarded slope is in the post-outcome level and no ME term changes it. The session-set
  discrepancy is not yet traced.
- **E2. The reward-history kernel by outcome.** Fit M-8's kernel separately on rewarded and unrewarded trials.
  If the pooled "NE loses its history dependence" is the average of "gone when unrewarded, halved when rewarded",
  the to-do marked important reduces to E1 and E3 and needs no separate explanation.
  **Done 2026-12-10** (same report): confirmed. With ME + licks the sum of lags 1–6 goes −0.23 → −0.02 on
  unrewarded trials and −0.34 → −0.14 (8/9 mice) on rewarded trials; pooled −0.27 → −0.07 as in M-8.
- **E3. What NE's surviving rewarded slope is.** Two cheap tests: NE on no-response trials by Q (cue response
  with no outcome), and the late slope given the cue-response peak (the agreed matching to-do). This is the one
  NE expectation effect that survives movement, so what it is matters.
- **E4. The co-authors' conventions.** Run the stage-4 model under Stefano's specification (pre-cue level as a
  regressor, his lags, his intercept choice) once his code or its specification is available. Without it our
  control and his figure are not about the same quantity.

### Necessary validation

- **V1.** Each consolidated entry point reproduces the current tables where the specification is unchanged.
- **V2.** Kernel leads: repeat the between-trial kernel with leads limited to about 0.15 s.
- **V3.** NE's early reward over-subtraction by the lick kernel (predicted −0.20 in 0–0.5 s). It affects one
  term in one window and none of the RPE conclusions. Check with the lick counts per window; add a bout-onset
  term only if the check says the linear kernel is the cause.
- **V4.** Thresholds and QC (X-1), once, at the end, through the entry points' settings.

### Useful, not essential

- Residual DA–NE correlation by task epoch, to connect the continuous and trial measures.
- Timing coupling given both response sizes.
- Mouse 816212's left DA fiber (M-17).
- M-15 (Pavlovian): a real test of generality, but blocked on video.
- The DA rewarded-slope split across mice (5 of 15 at or below zero): belongs with fiber location (A-3, A-4).

### No longer justified

- **ME with its history kernel removed as a covariate** (M-8 open question 3): fixed by algebra (section 3).
- **Better peak, dip-onset and NE-window detection for timing.** Onsets cannot be read from the filtered trace
  (M-16), the dip is a flat floor, and the effect is ρ 0.09. One check (given response size) is enough.
- **A better decoding score for M-11.** The negative pooled R² is the test block's mean differing from the
  training blocks' mean while Q drifts; it is a property of the scoring. The within-block r already reported
  is adequate for a supporting panel.
- **More kernel variants or a free gain for M-9.** The default plus two bounds covers the assumption.
- **Further work on data-driven windows.**
- **M-13** (do value-like DA sites differ in movement coupling): DA's movement coupling is licking, so the prior
  is low. Do it only if the co-authors ask.
- **M-5's within-context extension** and the M-2 censoring variants.

---

## 8. Restructuring plan (after the science is agreed)

### Code: six analysis entry points instead of twenty

| Entry point (`analysis/`) | Stage | Absorbs |
|---|---|---|
| `signals_overview.py` | 1 | `me_task`, `movement_responses`, trace parts of `task_responses`, M-16 scripts |
| `signal_relations.py` | 2 | `signal_correlation`, M-14 and M-17 scripts, `transients` (supporting section) |
| `encoding_model.py` | 3 | `task_regression`, `residual_coupling`, kernel fitting from `iti_kernel_*` |
| `outcome_coding.py` | 4 | `rpe_coding` (§1, 2, 6, step 3), `reward_history_movement`, `lick_matched_outcome*`, `rpe_slope_timecourse`, RPE test of `iti_kernel_*`, `rpe_decoding` (supporting section) |
| `trial_coupling.py` | 5 | `rpe_coding` §3–5, `task_coupling`, `task_coupling_timing` |
| `precue_state.py` | 6 | `precue_state` and the M-12 scripts in `docs/dane_ports/` |

- Each has `run(...)` returning tidy tables, `plot_*(ax=...)`, and a `main` that writes to `<out_dir>/<name>/`.
- **Fix the dependency direction.** Seven analysis files now import other analysis files (for example
  `iti_kernel_step3` → `step2` → `iti_kernel_prediction` → `rpe_coding`). What they share moves to `shared/`:
  - `shared/trial_model.py`: the one trial-level fit (terms, covariate sets, baseline convention, by window or
    by lag) and the session → site → mouse summary. Replaces five copies of that loop.
  - `shared/task_model.py`: gains a sample mask for fitting and the raised-cosine basis, so the between-trial
    kernel is the stage-3 model with a mask.
  - `shared/matching.py`: the coarsened exact matching.
  - `shared/trial_table.py`: unchanged apart from dropping the retired windows after agreement.
- **Explicit defaults:** one settings object per entry point holding the section-5 choices, written to
  `settings.json` with every run.
- Upstream-owned files stay untouched. `fig/fig_<name>.py` stay about 10 lines.

### Figures (proposal only; the split is the group's decision)

| Figure | Content | Stages |
|---|---|---|
| Movement and the two signals | example session; movement-aligned responses; correlations in and out of licking; variance split | 1–3 |
| Does expectation coding survive movement | movement's own task dependence; neural terms without and with movement (covariate, kernel, matched); by-lag slopes | 4 |
| DA–NE coupling | covariance split by task and movement; trial size coupling and what removes it | 3, 5 |
| Supplement | cue zoom and filter limits; effectors and cameras; opposite hemisphere; transients; decoding; pre-cue state; baseline conventions table | all |

### Documentation

- One results document per stage, written from observation to model, replacing the 34 step reports as the thing
  to read. The step reports move to `docs/dane_ports/archive/` unchanged, and each results document lists the
  reports it draws on.
- `docs/dane_movement_plan.md` keeps the decision log; its status tables are replaced by the mapping in section 9.

### Equivalence

- Before any old module is retired, the new entry point reproduces its tables on the same rows (tolerance 1e-10
  where the code path is the same). The comparison script and its table go into the stage's results document.
- Where a default changes (ME level instead of change, RT, baseline convention), both versions are run and the
  difference in each headline number is tabulated, as in M-10 (d).

---

## 9. Mapping from the existing modules

| Module | Finding to keep | Goes to | Lost if removed |
|---|---|---|---|
| M-1 `me_task` | ME by outcome; pre-cue ME rises with Q_chosen | 1; 4 (movement's task dependence) | the pre-cue movement–value link that section 3 rests on |
| M-2 `movement_responses` | NE at all movement types, DA at rewarded licking only | 1 | the clearest raw dissociation of DA and NE |
| M-3 `task_regression` | variance split by task, licks, ME | 3 | the size of movement's share in each signal |
| M-4 `signal_correlation` | pairwise correlation and coherence | 2 | the basic observation |
| M-5 `transients` | NE has many events without DA | 2, supporting | an event view; the asymmetry is also in stage 1 |
| M-6 `residual_coupling` | DA–NE covariance is one task-and-movement component | 3 | the main continuous-time answer to question 2 |
| M-7 `rpe_coding` | outcome and RPE terms; licks oppose RPE; ME's own terms | 4; §3–5 to 5 | the core of question 1 |
| `fip_15` port | check against Rachel's functions | 1 (traces only) | nothing scientific; keep the check in the archive |
| `fip_15` coupling 1–2 | trial size coupling and its movement share | 5 | the only coupling beyond task and movement |
| M-8 `reward_history_movement` | the same control in the co-authors' parametrization; ME's history kernel | 4, as a view | the direct overlay on Stefano's figure |
| M-9 `iti_kernel_*` | movement-predicted share with a gain learned outside the task | 3 (kernel), 4 (test) | the strongest form of the control |
| M-10 `lick_matched_outcome*` | no-linearity check; the by-lag slopes | 4 | the check that exposed the covariate-definition problem; the time course |
| M-11 `rpe_decoding` | ME holds RPE information beyond DA + NE | 4, supporting | that one statement |
| M-12 `precue_state` | pre-cue DA is summed outcome tails | 6; motivates the baseline table in 4 | the mechanism behind the baseline problem |
| M-14 effectors | DA follows licking, NE face and body; cameras agree | 2; 3 (unique shares) | the justification for one ME trace |
| M-16 cue startle | filter limits; NE cue response without a movement step; NE pre-cue level follows pre-cue ME | 1 (limits); 4 (pre-cue link) | the timing caveat; one leg of E1 |
| M-17 opposite hemisphere | coupling is not side-specific | 2, supporting | a control reviewers will ask for |
| S-4, S-4b | the trial table; held-out window check | shared; S-4b archived | nothing, once method-A windows are retired |
| M-13, M-15, X-1 | not started | section 7 | — |

---

## 10. Decisions (Matt, 2026-12-10)

1. **Stage structure and the six entry points:** agreed.
2. **E1, E2:** done (`docs/dane_ports/c1_ne_precue_check.md`).
3. **Baseline:** framework agreed (section 3, "Baseline handling"). Discussion with Rachel and Stefano waits
   until this work is complete.
4. **RT:** agreed. "Without RT" primary, "with RT" beside it, in every stage-4 fit.
5. **ME covariate:** agreed. Post-outcome level and pre-cue level as two terms.
6. **Windows:** all windows are kept. Primary is 0–2 s with the early and late split; 0.33–1 s, 0.33–1.5 s and
   the data-driven window stay as sensitivity. (This replaces "retire" in section 5.)
7. **Supplement and retirements:** agreed, with the rule that interesting results and validations are kept as
   supporting sections (decoding, transients, opposite hemisphere, effectors, cue zoom, held-out windows).
   Dropped to-dos: timing-detection refinements, M-13, further M-9 variants.
8. **M-12 (pre-cue state)** is its own result, not supplementary material. It gets its own entry point and
   results document, written so it can be presented to the group.
9. **Order of work:** the reorganization and the remaining analyses are completed first; discussion with
   co-authors follows.

The reorganization is run from the orchestrating session with parallel agents; rules in `code/dane/README.md`,
status in `docs/dane_movement_plan.md`.
