# DA, NE and movement: results by stage

_2026-12-12; updated 2026-12-17 after the rerun of the six stages (I-5): A-1 to A-4 and the stage 4 and 6 supporting results added. One document per stage of `docs/dane_consolidation.md`, each written from raw observation to model,
with n at every filter, an alternative explanation for each result, equivalence with the old code and "Choices I
made". This page gives each stage's question and answer in a few lines; the numbers are from the documents._

**Data.** Head-fixed mice in a two-spout foraging task (go cue, choice lick, water or not). DANE_bilateral: 296
sessions, 15 mice. **DA**: dopamine release in lateral nucleus accumbens (dLight; 15 mice). **NE**: LC axon calcium in
prelimbic cortex (axonal GCaMP; 9 to 10 mice). **ME**: motion energy of the face and body, bottom camera (15 mice).
Photometry is 20 Hz, z-scored per session and low-pass filtered at 3 Hz forwards and backwards; ME is in SDs above the
session floor. Tests are Wilcoxon over mice (session → site → mouse).

**Inclusion (methods statement; review P-1 and P-2, Matt 2026-12-18).** Two thresholds, both kept. A *site* (one
mouse × one fibre) enters the per-site analyses with at least 5 sessions (`cfg.MIN_SESSIONS`); a mouse enters the
DA–NE *pair* analyses with at least 3 sessions recording DA and NE on the same side (`PAIR_MIN_SESSIONS`; one side per
mouse, ties to the left). The two can disagree: 809491 has 3 pair sessions, so it is in every DA–NE pair analysis,
but its latNAcc(L) DA site (3 sessions) is not in the per-site analyses. For the site rule, an analysis in which ME
enters counts only sessions whose bottom camera passes the ME screen; a signal-only analysis counts every session with
the channel. On DANE_bilateral that gives NE in PL 12 sites / 10 mice for signal-only analyses and 10 / 9 where ME
enters (815334's two PL sites have 6 sessions, 4 with ME).

**Conventions that matter for every result.** A response after the outcome can be read as the window value
(`post`), the window minus the level before the go cue (`change`), or the window with the pre-cue level as a covariate
(`post_adj`); the pre-cue level itself is `pre`. They agree only when the predictor is unrelated to the pre-cue level,
and value, RPE within an outcome and reward history are related to it. So most results below are given as the triple
pre / post / change, and a result is called robust only if it holds under all three.

| Stage | Question | Document |
|---|---|---|
| 1 | What do DA, NE and movement look like? | [stage1_signals_overview.md](stage1_signals_overview.md) |
| 2 | How do they relate over the session, and through which movement? | [stage2_signal_relations.md](stage2_signal_relations.md) |
| 3 | How much of each signal, and of their covariance, is task and how much movement? | [stage3_encoding_model.md](stage3_encoding_model.md) |
| 4 | Do DA and NE code RPE within an outcome, beyond movement? | [stage4_outcome_coding.md](stage4_outcome_coding.md) |
| 5 | Do DA and NE co-vary trial by trial beyond task and movement? | [stage5_trial_coupling.md](stage5_trial_coupling.md) |
| 6 | What sets the level of DA, NE and movement before the go cue? | [stage6_precue_state.md](stage6_precue_state.md) |
| A-1 | Could a fibre motion artefact make the movement results? (isosbestic control) | [iso_control.md](iso_control.md) |

## 1. What the signals look like

- All three rise at the go cue, the same on rewarded and unrewarded trials up to the choice; after the choice
  they split (rewarded − unrewarded, 0–2 s after the choice: DA 1.28 z, 15/15 mice; NE 0.44, 9/9; ME 0.93, 15/15).
- **NE rises with every kind of movement**, also without a cue, reward or lick (about 0.4 z for movement without
  licking, 9/9). **DA rises with the cue and the outcome**: the cue alone (no-response trials) 0.51 z, unrewarded
  0.80, rewarded 2.13 (all from the go cue). Between trials DA does not change over 0–1 s at lick bouts (−0.02,
  n.s.) or ME onsets with licking (−0.05, n.s.) and hardly at ME onsets without licking (0.09 z); at a lick bout
  it rises briefly and then dips, which the window averages away (stage 1 section 3, added 2026-12-14).
  **Against time-matched controls without an ME onset or lick** (stage 1 section 3c, A-2), NE responds to every
  kind of between-trial movement (+0.39 to +0.64 z, 9/9, under both exclusion windows); DA's net response is under
  0.1 z and whether it is significant depends on the control window (lick bout −0.075, p 0.018 against −0.055,
  p 0.055; ME onset without licking +0.039, p 0.083 against +0.056, p 0.015).
- After a reward the mouse keeps licking and moving: highest for 2–3 s, and above the level after no reward for at
  least 10 s (+0.24 licks/s, +0.18 SD ME at 5–10 s, 14/15; stage 6 T5, traces to 10 s, each trial cut at the next go
  cue).
- Timing limits, stated once: onsets cannot be read through the 3 Hz filter; half-rise times hold to within
  15 ms; peaks come about 30 ms late; samples are 50 ms apart.
- Caveat: rewarded trials have more and longer licking, so part of the outcome difference is movement-locked
  (stages 3 and 4 take this apart).

## 2. How they relate over the session

- Zero-lag r over the whole session: DA–NE 0.21 (10/10), NE–ME 0.53 (9/9), DA–ME 0.30, DA–lick rate 0.50.
  **NE goes with ME, DA goes with licking.** The licking DA goes with is licking in the task, mostly after rewards:
  at between-trial lick bouts DA does not change (section 1; stage 1 section 3), so the 0.50 is not a response to
  licking as such.
- **Outside lick bouts DA is not correlated with NE (0.03, n.s.) or ME (0.03, n.s.)**; NE–ME stays (0.46, 9/9).
  The DA–NE correlation is found only in the 13 % of time the mouse licks.
- Caveat: DA varies less outside bouts, which would lower r even with the same coupling; inside bouts both could
  respond to reward rather than to each other.

## 3. Task versus movement in the continuous signals

Cross-validated R², mean over mice:
- **NE is mostly movement**: ME alone 0.40; ME added last 0.24; task events or licks added last < 0.01.
- **DA is mostly task**: events alone 0.40; events added last 0.11, licks 0.04, ME 0.015.
- **The DA–NE covariance (0.21) cannot be assigned to task or to movement**: whichever enters first takes almost
  all of it (task 0.185, ME 0.183; in-sample). After the task model the residual r is 0.008; over 2–10 min the
  residuals are anti-correlated (−0.085, 9/10).
- A movement model learned between trials predicts NE in the task period with no offset; **DA sits 0.3–0.5 z above
  that prediction in every mouse**, with every fit set. How well it predicts (transfer R²) depends on whether
  the fit uses time next to the trials.
- **Reverse model** (stage 3 section 10, A-3; between-trial fit primary, other fit windows supporting): NE predicts
  ME beyond task, licks and DA (added last 0.259, 10/10 mice), DA beyond task, licks and NE only 0.016 (10/10); over
  the whole session 0.183 and 0.0066.
- Caveats: a common driver of both signals and movement (arousal) looks the same as movement. A fibre motion
  artefact would too; for NE the isosbestic control excludes a shared artefact larger than 4.8 % of the rewarded-cue
  response, 8.4 % of the ME-onset response and 2.6 % of the slope on ME (`iso_control.md`, A-1); for DA the 415 nm
  channel is not a clean control (dLight's 415 nm signal is not isosbestic and carries inverted DA; Matt
  2026-12-16).

## 4. RPE coding within an outcome

| | holds under every convention | depends on the convention |
|---|---|---|
| NE, rewarded | positive RPE slope, 9/9 mice, with every movement method (0.18–0.26) | size |
| NE, unrewarded | positive without movement terms | with movement: `post` positive (8–9/9), `change` not detected (n = 9) |
| DA, rewarded and unrewarded | pre-cue level lower before high RPE (−0.51, 0/15 positive) | sign of the slope on unrewarded trials: `change` positive, `post` negative; `post` minus the reward tail (stage 6, gain 1) +0.17 (13/15), but the fitted gain is 0.56 (vs 1 p 1e-4) and with the tail as a covariate the slope is −0.006 (n.s., n = 15): not established either way (−0.13 to +0.09 over plausible gains; stage 4 supporting, omission floor); on rewarded trials `change` not detected (n = 15) |
| ME | pre-cue level lower before high RPE | post-outcome slope not detected (n = 15); minus the tail +0.16 / +0.19 (stage 6, 13/15), with the tail fitted +0.06 / +0.06 (n.s., n = 15) |

- **The slope does not start before the outcome** for DA (not detected on RT > 0.3 s trials, n = 15) or for NE on
  rewarded trials (+0.39 on all trials falls to +0.01: the outcome response reaching back through fast trials
  and the filter). ME's partly does.
- Removing movement: covariates (ME post-outcome and pre-cue level, licks), a between-trial kernel and matching
  agree for NE rewarded. DA's outcome response is not predicted by movement (offset +0.44, 15/15).
- Supporting (RPE decoding): ME adds RPE information beyond DA and NE on unrewarded trials (+0.050) and on all
  trials (+0.046, 10/10); on rewarded trials only when its pre-cue level is subtracted.
- Supporting (omission floor): **the DA omission dip follows the starting level sub-additively, floor-like.** Its
  minimum follows the held-out tail at 0.07–0.16 of a unit (about an eighth of the additive 0.79; trial-level +0.10,
  11/15, p 0.035); the 0–2 s mean at 0.52; the rewarded peak, the positive control, at about 1 (0.70–1.24 by pooling).
  A simulated additive dip is recovered at 0.74–0.78, a hard floor at 0.21. The same holds in dF/F (ratio to the
  level's slope 0.12); the minimum sits near the session's 8th percentile. The minimum is about 2 times less variable
  than the trace at fixed lags. With the tail held, the dip is 0.04–0.07 z deeper after higher Q (13/15, RPE
  direction, small); its timing does not change. This withdraws "the omission response rises with time since reward"
  and makes stage 6's gain-1 subtraction over-correct: DA's unrewarded RPE slope is −0.006 with the tail fitted
  (+0.02 corrected for its noise), −0.13 to +0.09 over plausible gains, +0.18 only at gain 1. What else: the tail
  kernel may decay slower than the real carry-over within a trial (NE and ME gains are below 1 too); biological or
  sensor floor: not separable here.
- Supporting (traces by RPE group): Rachel's recipe groups by outcome first (fe60110; the old RPE-only cut is
  `LEGACY`); panels 6c, 6d and 7c read their tables from it. For rewarded DA the high- minus low-expectation offset
  is +0.35 before the cue and +0.37 at 3–4 s (15/15): the same size, not half.
- Caveats: ME misses tongue and whisker movement; RT > 0.3 s trials are a selected 14 %.

## 5. Trial-by-trial DA–NE coupling

- **Given task and movement, DA and NE response sizes co-vary weakly, r ≈ 0.1, in five of six windows**
  (0–2 s: 0.095 rewarded, 0.079 unrewarded; 10 mice; 104 sessions, 46,398 trials).
- Without covariates the size depends on window and convention: at 0.33–1 s it is 0.10–0.17 under every
  convention; at 0–2 s the change r (0.09) is about two thirds pre-cue-related and the post r is not significant.
- Movement shares 0–30 % at 0.33–1 s depending on convention and outcome, none at 0–2 s; RT, RPE and trial
  position share none.
- This is not the same measure as stage 3's residual r (0.008): stage 3 correlates the 20 Hz samples moment by
  moment after the task model; stage 5 correlates the size of each trial's response across trials within an
  outcome. A small shared trial-to-trial gain can be invisible in sample-level variance.
- Caveats: movement measured poorly (tongue, jaw) could still hide a cause; shared measurement noise (one head,
  one patch cord) was not examined.

## 6. The pre-cue state (M-12)

- **DA's pre-cue level carries the tail of earlier rewards in seconds**: a reward adds +0.43 z at 5 s, decaying with
  τ ≈ 6.6 s plus a slower part; consecutive rewards add up. NE has no tail; ME a short one (τ ≈ 4 s).
- **Stage 4's negative pre-cue RPE slope is mostly this tail**: a held-out tail takes DA's slope from −0.52 to
  −0.08 and ME's from −0.21 to −0.04. It separates recency of reward in seconds from trial-indexed history, not
  reward history from value (the tail and RPE overlap, R² 0.48 for DA).
- Consequence for baseline subtraction: subtracting the pre-cue level adds a positive RPE slope and negative weights
  on past rewards to any response; about a quarter of DA's unrewarded change slope (+0.28) comes from the baseline.
- **After the tail, DA's RPE slope on unrewarded trials is not distinguishable from 0.** The raw post-outcome slope
  is negative (−0.25); with the tail removed at gain 1 it is +0.17 (13/15), but the post level follows the tail with a
  fitted gain of 0.56 (vs 1 p 1e-4), and with the tail fitted the slope is −0.006 (n.s.): between −0.13 and +0.09,
  +0.18 the upper bound. A positive slope is not established, nor a negative one (stage 6 §5(c), T7; stage 4,
  omission floor). On
  rewarded trials post − tail is not detected (−0.14, 5/15, n = 15).
- DA's pre-cue level predicts the next RT (r −0.13, 0/15 mice positive); the tail alone takes it to −0.04, and tail + response
  size + reward two back to −0.01.
- **The tail that carries the value dependence is the reward tail, not a movement tail** (stage 6 section 8, T1). A
  held-out tail of the same form built from licks and ME onsets predicts pre-cue DA as well (R² 0.184 against 0.190)
  but removes 56 % of the Q_chosen slope (0.54 → 0.24), against 82 % for the reward tail (→ 0.10; 15/15 mice). Its
  removal is its lick counts (licks alone 58 %, ME onsets 2 %), i.e. consumption licking after rewards. Held out, Q
  adds nothing beyond the tail (R² +0.001, 8/15).
- What else: a slow drift in DA that follows reward rate over minutes acts like the tail's slow part. The isosbestic
  sign test (A-1) finds DA's Iso opposite to the tail in most bins from 5 to 60 s after the outcome, which favours dopamine over a shared artefact, but
  for dLight the 415 nm channel is not a clean control (`iso_control.md` section 10).

## Across stages

1. **NE follows movement; DA follows licking and reward.** Stages 1, 2 and 3 show it in the traces, the
   correlations and the variance split; stage 4's kernel offset shows DA's outcome response is not a movement
   response.
2. **The pre-cue level is not a neutral baseline.** It carries the tail of earlier rewards in seconds (stage 6) and,
   through it, value and RPE within an outcome (stage 4); subtracting it changes RPE slopes (stage 4), decoding
   (stage 4 supporting) and coupling (stage 5). Neither the raw level nor the subtracted one isolates the response:
   the raw level still holds the tail (DA's post slope is negative), the subtraction adds the pre-cue relation.
   The three conventions bracket DA's unrewarded RPE slope: −0.24 raw, −0.01 with the tail fitted, +0.18 minus the tail at gain 1. Report
   pre / post / change together.
3. **DA and NE share little beyond task and movement.** The session correlation is found in lick bouts (stage 2),
   is shared with task and movement alike (stage 3), and trial by trial it is r ≈ 0.1 once both are accounted for
   (stage 5).

**Limits for every stage.** 9 to 10 mice for NE, so "not detected" is not "absent"; the 3 Hz zero-phase filter
lets a brief event reach 10 % of its peak about 140 ms early (a step's 10 % point 75 ms); the isosbestic channel
(A-1, `iso_control.md`) bounds a shared motion artefact for NE (4.8 % / 8.4 % / 2.6 % of the rewarded-cue response,
the ME-onset response and the slope on ME) but is not a clean control for DA (dLight at 415 nm is not isosbestic);
ME is one number for the whole face and body.

Independent checks of every stage: `docs/dane_reorg/check_stage*.md`. Equivalence with the old modules:
`docs/dane_reorg/equiv_*.csv`.
