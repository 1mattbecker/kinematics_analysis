# Readiness vs vigor: results and decision

_2026-11-28. Plan: `docs/readiness_vigor_plan.md`. Notebooks: `code/kin_09_readiness_vigor.ipynb` (A1, A2 and
follow-ups), `code/eph_10_premovement_readiness.ipynb` (A3). Run locally on the v0.5.3 pooled movements, each
session's `trials.parquet` (copied from Code Ocean with `export_trials_for_local.py`) and the cached
`all_counts_df` (92 LC units, 29 sessions)._

**Data.** 40 sessions, 15 mice, 13,847 included trials. Readiness = log RT of the first movement after the go cue;
vigor = residual of log outbound peak speed on log `amplitude`, per session. Trial types from the task record:
responded = `animal_response`, rewarded = `earned_reward`; extra rewards (auto/manual water) and rewards before the
choice are excluded with the next trial and kept out of differences and reward-history lags. Unit of inference:
mouse (Wilcoxon across mice) unless stated.

## Verdicts

| | Result | Verdict |
|---|---|---|
| A1 separable trial to trial | log RT × vigor r: raw −0.19, detrended −0.17, differenced −0.12 (all p < 0.01 across mice); detrended \|r\| < 0.3 in 11/15 mice | pass |
| A2 different reward timescales | both depend on reward history (reward → faster, more vigorous), with the same time constant: best τ RT 3, vigor 4 trials (vigor longer in 8/15 mice, p = 0.25) | fail |
| A3 pre-cue LC tracks readiness, not vigor | 29/31 RT-coupled units stay significant without movement in the window; vigor \| RT not above chance across mice | pass, with the caveats below |

Decision table (plan §7), A1 pass / A2 fail / A3 pass: **go, narrower — the paper centres on LC readiness; reward
timescales become a DP5 question.**

## What the data show

**1. Reward and value move RT and vigor together, RT more.** After a rewarded trial the next RT is 0.33 SD faster
and vigor 0.12 SD higher (15/15 mice each). Reward history filtered with τ ≈ 2–3 trials explains R² ≈ 0.25 of
log RT and ≈ 0.05 of vigor. Model value tells the same story: `q_sum` β −0.36 on RT, +0.13 on vigor (14/14 mice);
the previous trial's RPE adds nothing once `q_sum` is in (`kin_07`'s rpe_prev → speed effect is this reward-history
effect). The discrete-lag kernels made RT look more lag-1 dominant (15/15 mice), but that summary is biased toward
the stronger kernel; scanning the time constant directly shows none.
Added 2026-12-16 (`kin_09` §6.1): the per-mouse best τ of that scan is unreliable. Each τ was scored on its own trials
(fewer at long τ, since the history is undefined near unusable outcomes), the R² included trial position, and vigor's
curve is nearly flat, so single mice land anywhere up to the top of the scan (64 trials). With every τ up to 16 trials
scored on the same trials (40 sessions, 12,061 trials) as the R² reward history adds to trial position, both mouse-mean
curves peak at τ = 2 trials: RT 95% CI 2–3 (R² added 0.183), vigor 1.5–4 (0.031); ratio of the peaks 1, CI 0.67–2
(mice resampled). A2's verdict is unchanged; the timescales agree to within a factor of 2.

**2. RT also carries the choice process; vigor barely does.** Switch trials (8%) are 0.83 SD slower and 0.18 SD
less vigorous. `q_sum` and `q_chosen` correlate 0.95 on these trials, so value terms cannot be told apart.

**3. Not motor carry-over.** After reward the tongue last moved more recently (3.5 vs 4.9 s before the cue), and
recent movement does speed RT, but the reward effect on RT survives controlling it (−0.33 → −0.28 SD) and holds on
trials with no movement in the 2 s before the cue. Vigor is unaffected by recent movement.

**4. Residual coupling.** After removing reward history, switching, trial position and slow drift, RT and vigor
still correlate at −0.13 (13/15 mice negative): beyond their shared reward input, faster responses tend to be
slightly more vigorous. About a third of the raw coupling is the shared reward drive.

**5. Pre-cue LC firing tracks RT trial to trial, in a subset of units and mice.** On trials without tongue movement
from −1 to 0 s (86% of unit-trials), after removing each series' 50-trial running median and testing against
circular shifts of RT: 26/90 units coupled to RT (4.5 expected; 22 more firing → slower, 4 → faster), 21/90 given
vigor, 27/90 after removing reward history from RT, and unchanged when time since the last movement is controlled.
Each unit's coupling repeats across halves of the session (odd vs even trials ρ = 0.59 across units). The coupled
units sit in 9/15 mice (fraction above chance across mice p = 0.013; given vigor p = 0.084); six mice have none.
Because signs differ between units, the mouse-mean signed r is ≈ 0. Nearly all units are opto-tagged; the sign does
not follow firing rate, depth or CCF position.

**6. LC and vigor.** 13/90 units are coupled to vigor given RT, all but one negative (more pre-cue firing → less
vigorous), none after FDR and not above chance across mice. Consistent in sign, weak in size.

**7. Reward reaches RT without going through pre-cue LC rate.** After a reward the population pre-cue rate is
slightly lower (a = −0.05 SD, p = 0.026), but that path carries ~1% of reward's effect on RT (indirect / total
0.013). LC pre-cue firing and reward history are largely independent inputs to readiness.

## Surprises and things that change earlier work

- **Movement contaminates post-cue windows.** Median RT is ~110 ms, so `eph_03`'s 0–0.2 s and `eph_08`/`eph_09`'s
  0–0.5 s count windows contain the movement on most trials. In 0–0.2 s, units' RT coupling is the mirror image of
  their pre-cue coupling (ρ = −0.59 across units); on trials with RT > 0.2 s, where that window holds no movement,
  the mirror goes away (ρ = −0.20, n.s.) and early post-cue firing, like pre-cue firing, is higher before slower
  responses (18 units +, 4 −). Pre-cue and early post-cue counts are anticorrelated within units trial to trial
  (median r −0.23; −0.22 on trials with RT > 0.2 s). The published response-window RT encoding should be rechecked on movement-free windows.
  The first `eph_11` (local, replaced 2026-11-30 by `eph_11_spike_count_timing_rt`; in git history) did this for `eph_01`'s 0–0.2 s fit (23 positive, 15 negative units, FDR), which `eph_01` §10
  splits into negative units in the early RT range and positive ones in the late range:
  - Negative units: their 0–0.2 s count predicts faster responses in 15/15, and still in 14/15 given whether they
    spiked in the first 40 ms; that early, cue-timed spike (~30 ms after the cue, 86 ms before movement) adds little
    given the count (3/15). On trials whose window ends before the movement the count no longer tracks RT (0/10).
    So the extra spikes on fast trials come later in the window, around the movement; whether before onset
    (preparation) or after it (the movement or its feedback) needs movement-aligned spike times; the new `eph_11`
    (below) finds count before onset − 25 ms predicting onset in 27/92 units. 8 of 15 are 751004's. (A 2026-11-30 version of this note
    called the early spike the source of their RT coding; the joint fit shows it is not.)
  - Positive units keep their coupling without movement (16/21 at p < 0.05, 14 after detrending), but 16 of the 23
    are mouse 782394's, the slowest mouse (median RT 259 ms).
  - So the sign flip across RT ranges (`eph_01` §10) is largely two groups of units from two mice. `eph_08`'s 0–0.5 s window is
    movement-free on 4% of trials; its check needs spike times (`eph_11`, Code Ocean).
- **`kin_04` §6** split vigor by a lick flag that marks the lick before any reward delivery, not the trial outcome;
  its post-reward comparison should be redone with `earned_reward` (the effect is real: +0.12 SD).
- **The lag-1 dominance summary in the plan** favours whichever kernel is stronger; the time-constant scan replaces it.

## Spike count vs spike timing (`eph_11`)

`eph_11_spike_count_timing_rt`, Code Ocean 2026-11-30: 92 units, 15 mice. RT as time-to-event; only spikes before
onset − 25 ms; trial-shift null; units primary, leave-one-mouse-out as sensitivity.

- **Pre-onset spikes predict onset** in 28/92 units (13 FDR; robust to leaving out any mouse); 22 units show
  movement-locked firing before onset − guard. Movement-driven firing alone does not explain it.
- **Count over timing.** Count given timing: 27 units; timing given count: 11, at chance with controls. The count
  model predicts held-out trials better than time since the cue in 21/27 count units, the timing model in 8/27.
  Spikes count over the ~150 ms before the step (lag kernel). Moving spikes by ±10 ms keeps 95% of the count
  and 96% of the timing effect: no timing code finer than ~20 ms.
  Added 2026-12-01: these timing terms are bins of 25 ms and wider from 50 ms after the cue. Inside the cue burst
  (0–40 ms), `eph_12` §3 finds a later first spike before slower responses in 20/85 units on trials with exactly
  one spike, so with the count fixed (`docs/lc_rt_encoding_results.md`).
- **Where in the trial.** The cue-evoked burst (0–50 ms) is the same on fast and slow trials when averaged over
  units (added 2026-12-01: in 21/90 units the burst count relates to RT, 17 with a larger burst before faster
  responses and 14 of those in three mice; `eph_12` §3); the firing that differs in the average comes 50–200 ms
  after the cue. The movement-tied firing before onset (22 units) is mostly that burst
  landing ~80 ms before the movement on fast trials.
- **Against `eph_01`.** Same units, same signs: of `eph_01`'s 0–0.2 s units (reproduced locally, FDR), 12/21
  "more spikes → slower" are `eph_11` later-count units and 6/13 "more spikes → faster" are sooner-count units (none
  with the opposite sign); the T statistics correlate ρ = −0.54. `eph_01`'s baseline encoding matches the pre-cue
  term (11/17, 5/6). With behavioural controls, 4 of the 21 slower units remain and 3 of the 13 faster ones;
  the later-count units fall 14 → 5 (10 of 14 in 782394), the sooner ones 13 → 6. `eph_01` §14's latency
  effect (15 units, later first spike → slower) is a count effect in `eph_11` (6 timing units among them);
  in `eph_12` §3 it holds with the count fixed at one spike.
- **Signs differ by unit** (13 faster, 14 slower; 10 slower in 782394). With reward history, previous RT, drift and
  other units controlled, half remains: count 14 units, median more spikes → earlier (p 0.008); pre-cue firing
  → later (16 units, p 0.002); synchrony → later.
- **Caveat:** count units 30 / 27 / 17 at guards 0 / 25 / 50 ms. Kernel weights peak at 30–50 ms lags, so the
  motor start relative to video onset (jaw, EMG) matters for the closest spikes.

## Fiber photometry (`fip_19`)

97 sessions, 9 animals, 43,411 included trials; readiness = first-lick (contact) RT, median 195 ms; no vigor measure
(no tongue tracking in these mice). Pre-cue window −1–0 s, detrended, circular-shift null, Wilcoxon across animals.

- **Pre-cue DA is higher before faster licks in every animal**: detrended r −0.15 (9/9 animals, p 0.004), 64/97
  sessions coupled (62 negative); unchanged on trials without an ME onset before the cue.
- **Pre-cue NE (LC axons in PL) behaves like the LC units**: coupled in 27/97 sessions, above chance, with either sign
  (14 +, 13 −; the sign tends to follow the animal), animal mean r ≈ 0.
- **Reward reaches RT partly through DA, not NE**: reward history → pre-cue DA +0.27, DA → RT given reward −0.07
  (both 9/9 animals), indirect/total 0.09–0.13; through NE ~0.01, as through the LC population rate (0.013).
- **Early cue response** (0–0.3 s) does not track RT on trials where the window ends before contact (RT > 0.3 s), for
  DA or NE.
- Caveats: pre-cue DA may carry the tail of the previous outcome response (time since outcome not controlled);
  reward history and value (`Q_sum`) not separated; NE rises ~100 ms before the (fixed-delay) cue, unchecked.

Together with A3: reward drives readiness partly through pre-cue DA, while LC/NE carries a readiness signal largely
independent of reward, whose sign differs between units and animals, so it averages out in bulk signal.

## Open

1. A3's heterogeneity: RT coupling sits in 9/15 mice, and in 751004 all 9 units. Whether coupled units differ in
   anatomy or projection (MERFISH / projection axes, `eph_09`) is untested.
2. Rerun the response-window RT encoding (`eph_01`–`eph_03`, `eph_08`) restricted to trials whose window has no
   movement, or with the window ending at movement onset (`eph_11` shows the pre-onset count carries RT
   information in ~¼ of units).
6. `eph_11`: motor onset before video onset (jaw keypoint onset) to settle the 25–50 ms spikes; whether count
   units of either sign differ in anatomy or waveform.
3. Run both notebooks on Code Ocean (the numbers above come from local copies of the same inputs).
4. No-response trials are coded 0 in the reward history, the same as unrewarded choices.
5. `fip_19`: control time since the previous outcome for pre-cue DA; separate reward history from `Q_sum`; check
   the NE rise before the cue.
