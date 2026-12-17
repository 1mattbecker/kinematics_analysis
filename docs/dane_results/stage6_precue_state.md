# Stage 6: what sets the level of DA, NE and movement before the go cue?

> **I-10 (2026-12-17, branch `remote/dane-r-tail-movement`):** new supporting tail section T10 `tail_movement` (is the reward tail movement?); no earlier table changed. Revised the same day after the independent check (matched A primary, R1 adjusted, C with the held-out reward prediction, C2 marked unstable; only rows and tables added). Merged as `6f19b58` and rerun into `scratch/dane/reorg/precue_state/supp_tail/` (`t10_*`; equal to the builder's tables in `scratch/dane/r_tail_movement/`).
>
> **I-9 (2026-12-17, branch `remote/dane-r-figplan-analyses`):** new supporting tail sections T8 (switch before the go cue;
> with pre-cue ME after the check, NE's switch term does not survive) and T9 (laterality; spout against contra added); T5's lick rate per 50 ms bin (numbers marked in T5); panel 4b's view added to T5. All other tail
> tables identical to the stored ones (`docs/dane_reorg/equiv_figplan_analyses.csv`).
>
> **Rerun 2026-12-17 (I-5, branch `remote/dane-r-rerun`)** from the integrated `remote/dane-movement`, default settings: main 1,026 s + supporting (`--part all`) 692 s. All 135 stored tables identical; the 43 tail tables (T1–T7) equal the builders' runs (`docs/dane_reorg/compare_rerun_2026_12_17.csv`). Figures unchanged (byte-identical). The numbers below stand.

Entry point: `code/dane/analysis/precue_state.py` (one `run()` with 7 sections; the fip_19 sections are in
`precue_state_supp.py`, which reads the main tables; figure script `code/dane/fig/fig_precue_state.py`). It
replaces M-12: the old module (now `precue_state_m12.py`) and the scripts `docs/dane_ports/m12_*.py`,
`m12l2_*.py`. Tables, PNGs and `settings.json` go to `scratch/dane/reorg/precue_state/` (supp:
`.../precue_state/supp/`); the PNGs named below are copied to `docs/dane_results/figures/stage6/`.
Run time from an empty output folder, 4 worker processes: `python -m analysis.precue_state` 760 s, then the supp
`main` 61 s (an earlier run with the CPUs shared with two other jobs took 1,384 s). Fix round 2026-12-12
(branch `remote/dane-c-fix-36`, after the check `docs/dane_reorg/check_stage6.md`): rerun 730 s + 59 s; all
135 tables equal the check's rerun (largest difference 0); only the figures changed (n in every panel, `fig4_rt.png`
titles), and the text below.

**The question.** Before the go cue the mouse waits about 5–40 s after the previous outcome. How much of the
DA, NE and movement level in the last second before the cue is set by what happened on earlier trials, and on
what clock (seconds or trials)? And: stage 4 found that the pre-cue level depends on the current trial's
expected value (a negative pre-cue RPE slope). Is that the outcome history in seconds?

## Answer in brief

1. **DA's pre-cue level carries the tail of earlier rewards, in seconds.** A reward adds +0.43 z at 5 s, decaying
   with τ ≈ 6.6 s plus a slower part (+0.04 at 36 s); consecutive rewards add up (held-out R² 0.16; 15 mice, 296
   sessions). NE has no reliable tail (held-out R² 0.010, 10 mice); ME has a short one (+0.27 at 5 s, τ ≈ 4.0 s)
   (sections 2 and 3).
2. **Stage 4's negative pre-cue RPE slope is mostly this tail.** The held-out tail takes DA's unrewarded slope from
   −0.52 to −0.08 (3/15 mice positive) and ME's from −0.21 to −0.04 (110,461 trials, 251 sessions). The test
   separates recency of reward in seconds from trial-indexed history, not reward history from value: the tail and
   RPE overlap (R² 0.48 for DA) (section 5).
3. **Subtracting the pre-cue level adds a positive RPE slope; how much of the tail to remove after the outcome is
   not settled.** DA's unrewarded change slope (+0.28) is positive where the raw post level's is negative (−0.25);
   part of it comes from the baseline. Removing the tail from the post level at gain 1 gives DA's unrewarded RPE
   slope +0.17 (13/15); but the post level follows the tail with a fitted gain of 0.56 (against 1, p 1e-4), and with
   the gain fitted the slope is −0.01 (7/15, n.s.); +0.02 corrected for the tail's noise; with the pre-cue level as
   the covariate −0.13 (2/15). DA's unrewarded slope after tail removal lies between −0.13 and +0.09 and is not
   distinguishable from 0; +0.18 (gain 1) is the upper bound. A positive slope is not established, and neither is a
   negative one. NE and ME stay positive at every gain above 0 (ME +0.001 at gain 0) (section 5(c), T7; stage 4, omission floor).
4. **DA's pre-cue level predicts the next RT** (r −0.126, 0/15 mice positive); the tail alone takes it to −0.042
   (2/15 positive), and tail + response size + reward two back to −0.008 (n.s.) (section 4).

5. **Movement does not carry the value dependence the way the reward tail does** (section 8, T1). A held-out tail of
   equal form built from licks and ME onsets predicts pre-cue DA as well as the reward tail (R² 0.184 against 0.190)
   but takes the Q_chosen slope from 0.54 to 0.24, against 0.10 for the reward tail (15/15 mice); with both, 0.10. The
   movement tail's removal is its lick counts (licks alone 58 %, ME onsets 2 %, lick-bout onsets 7 %), i.e. consumption
   after rewards; movement not tied to consumption removes 2–11 %, but those tails also predict pre-cue DA poorly
   (R² 0.03–0.06), and licking and reward cannot be separated in the first ~15 s. Held out, Q adds nothing to the tail
   (R² +0.001, 8/15).

6. **Movement goes with about a tenth to a quarter of the DA reward tail** (section 8, T10; +0.223 z at 5–20 s, 15 mice),
   by three estimates side by side: matched stillness, 4 % (pre-cue ME matched, tail +0.215, 15/15) to 17 % (also no late
   lick on both sides, +0.186, 15/15); transfer from reward-free movement, 11–15 % with the stage's held-out reward
   prediction (11/15, 13/15) to 22 % in the joint fit (14/15), extrapolated to the 15 s after rewards (reward-free movement
   alone predicts −0.010 to −0.037); unrewarded trials with 6+ licks, adjusted for the previous outcome (and reward-tail
   load, Q_chosen, trial position), +0.082 (+0.061) z at 5–10 s against +0.303 (+0.277) after reward, 27 % (22 %; 14/15,
   13/15). Looser bounds: still trials keep 57 % (selection: matching the same ME loses 4 %); the tail grows +0.071 z per
   SD of post-reward lick count (15/15), which also carries consumption and value. Consumption licking cannot be separated
   from reward in this task.

What else could explain it: a slow drift in DA that follows reward rate over minutes acts like the tail's slow part;
part of the tail is DA after licking bouts that follow rewards (licks as events halve the 5–10 s reward kernel); a
fibre artefact: A-1's sign test finds DA's Iso opposite to the tail in most bins from 5 to 60 s (10–12 of 14–15 mice),
which favours dopamine over a shared artefact, but for dLight the 415 nm channel is not a clean control (it is not
isosbestic and carries inverted DA; `iso_control.md` section 10).

**Terms.**
- *Pre-cue level*: mean z over −1–0 s before the go cue (DA = latNAcc dLight, NE = PL LC-axon Ca, both
  z-scored per session; ME = bottom-camera motion energy on the `floor_sd` scale).
- *Tail*: what an earlier outcome adds to the pre-cue level, as a function of the seconds since it.
- *Impulse model*: per mouse, pre-cue level ~ Σ over past outcomes (reward, no reward, no response, up to
  300 s back) of a kernel of the time since each one, + a trend, within site × session. Kernels are free
  (tent basis, knots 5–300 s) or exponential. Fitted on 4/5 of the sessions, predicted on the held-out fifth
  (5-fold by session). The *held-out tail* of a trial is that prediction.
- *Mice*: per-mouse values (session → site → mouse); tests are Wilcoxon over mice; "15/15" = mice positive,
  everywhere in this document (so a negative effect in every mouse reads "0/15").
- *Licks*: the S-4 trial table's licks (version 2: 40 ms refractory filter, each trial's choice lick kept), for
  licks as events and for licks between trials. *ME onsets* (section 7, fip_19) follow stage 1's rule (z > 2.5 on
  the z-scored 100 Hz ME, ≥ 30 ms above, 0.5 s refractory).
- **Filter limits.** The signals are low-passed at 3 Hz with a zero-phase filter, so a value just before the
  cue carries part of what follows it: a brief event reaches 10 % of its peak about 140 ms early (stage 1
  section 8). The go cue comes ≥ 4.5–5 s after the previous outcome, so **no
  kernel is estimated before a 4.5–5 s lag**: the first knot is 5 s, and nothing here says what happens in the
  first seconds after an outcome.

## Data and n at every filter

| Step | Trials / rows | Sessions | Mice |
|---|---|---|---|
| Sessions in DANE_bilateral | 143,839 trials | 296 | 15 |
| with usable bottom-camera ME | | 258 | 15 |
| sites (mouse × channel) with ≥ 5 sessions, usable ME not required: 38 of 40 (809487 PL R, 809491 latNAcc L dropped) | | 296 | 15 |
| fip_19 inclusion: responded | 134,512 | 296 | 15 |
| outcome usable; previous outcome usable | 133,351; 132,257 | 296 | 15 |
| engaged; RT ≥ 30 ms (= included trials) | 132,139; 131,561 | 296 | 15 |
| DA latNAcc, session × site ≥ 50 trials | 198,873 site-trials, 24 sites | 296 | 15 |
| NE PL | 63,312 site-trials, 12 sites | 132 | 10 |
| ME | 113,991 trials | 258 | 15 |
| Impulse rows (every site-trial with a pre-cue level, no inclusion filter): DA / NE / ME | 217,203 / 69,941 / 124,644 | 454 / 142 / 258 site-sessions | 15 / 10 / 15 |
| Last-outcome tail rows (included, previous trial responded): DA / NE / ME | 192,656 / 60,814 / 110,343 | | 15 / 10 / 15 |
| Section 5: stage 4's trial set | 111,805 trials, 329,162 site-trial rows | 251 | 15 |
| with a held-out tail, lags R1–R6 and elapsed time (comparisons) | 110,461 trials, 325,208 rows | 251 | 15 |
| DA / NE / ME rows there | 165,767 / 48,980 / 110,461 | 251 / 105 / 251 | 15 / 9 / 15 |

**Site rule differs from stages 1 to 4.** Sections 1–4 keep M-12's site rule: a site needs ≥ 5 sessions, but
the sessions need not have usable ME. That gives 38 sites, NE 12 sites, 132 sessions and 10 mice (815334 PL L and R,
6 sessions each, stay). Stages 1 to 4 count only sessions with usable ME: 36 sites, NE 10 sites, 106 sessions, 9 mice.
Section 5 uses stage 4's trial set, so there NE is 105 sessions and 9 mice.

The last-outcome tail rows are counted before binning; `fig1_raw.png` counts only trials 5–60 s after the outcome in
mouse × bin cells of ≥ 20 trials (DA 192,534, NE 60,776, ME 110,254), so its titles are 38 to 122 lower.

The 10 `poor_model_fit` sessions are kept in sections 1–4 (no model latent) and dropped in section 5 (stage
4's rule; 7 of them are in its set). medNAcc (2 mice) is fitted and tabled but not shown. Every count:
`counts.csv`, `log.csv`.

## 1. Raw: the pre-cue level after a reward and after no reward (`fig1_raw.png`; primary)

![raw](figures/stage6/fig1_raw.png)

Mouse means of the pre-cue level, binned by the time since the previous outcome.
- DA: after a reward the pre-cue level is higher by +0.40 z at 5–6 s and still +0.11 at 13–20 s (15/15 mice),
  +0.05 at 20–60 s (12/14). After no reward it is flat and low.
- NE: no reliable difference (+0.12 at 6–7 s, 9/10 mice, p 0.006; every other bin n.s.; negative after 13 s).
- ME: +0.22 at 5–7 s (14/15), gone by 13 s (the pre-cue level; in the post-outcome traces of T5, each trial cut at
  the next go cue, ME stays above the level after no reward for at least 10 s).
- What else: time since the outcome is not random: long gaps follow slow responding and disengagement,
  which lower DA on their own (section 7, elapsed time, separates them).

## 2. The outcome tail (`fig2_kernels.png`, `fig1b_streaks.png`; primary)

![kernels](figures/stage6/fig2_kernels.png)

The impulse model with free kernels.
- DA: a reward adds +0.43 z at 5 s, decaying with τ ≈ 6.6 s (one exponential fitted to the kernel; median over
  mice, IQR 5.4–9.2), plus a slower part that is still +0.04 at 36 s; two exponentials give 6.0 s and a long
  τ (median 94 s, IQR 20–128 s, poorly bounded). No reward and no response add < 0.1. Held-out R² 0.16
  (median over mice; mean 0.19, all 296 sessions, free kernels: this is the 0.16 elsewhere; the 0.17 of the tail deck is two exponentials, 0.183 of section 3 one exponential in seconds, mean; its median is 0.163).
- NE: **no reliable tail** (kernels within ±0.05 after 7 s; held-out R² 0.010; the fitted τ, 9.3 s, is
  noise). This is a null at 10 mice with noisy per-mouse kernels, not shown absence. It is kept.
- ME: a reward adds +0.27 at 5 s, τ ≈ 4.0 s; held-out R² 0.058.
- Consecutive outcomes (`fig1b_streaks.png`): DA climbs with each extra reward up to 5 in a row; NE and ME
  step once (after a reward vs not) and then change little.
- What else: a reward also changes licking and movement after it; section 7 (licks and ME as events) asks
  whether the DA tail is movement. Adding licks halves the 5–10 s reward kernel (0.29 → 0.12), adding ME
  does not (0.26).

## 3. The tail model: streaks, seconds vs trials, kick size, parts (`fig3_streak_prediction.png`; primary)

![streak prediction](figures/stage6/fig3_streak_prediction.png)

- **Streaks are summed tails.** The held-out summed tails reproduce the DA streak curve (observed on
  predicted: slope 1.01, r 0.99, median over mice); the last outcome alone does not (slope 1.31, flat beyond
  ±1). For ME the last outcome alone does about as well as the summed tails (slope 1.11, r 0.90 against 1.00,
  0.93). For NE both fit poorly (last outcome alone: slope 0.93, r 0.54; summed tails: 1.07, 0.74), so this
  test does not say whether the last outcome is enough for NE.
- **Seconds carry most of it; trials add a little to the exponential.** DA pre-cue level: held-out R² 0.183
  with one exponential in seconds vs 0.140 with one in trials (+0.043, 15/15 mice; the two models have the same
  number of parameters). With free kernels: +0.052 (15/15; 48 seconds parameters against 39 for trials, held
  out). The two comparisons of both clocks together differ:
  - free kernels: trials add nothing to the seconds model (−0.0006, 9/15, p 0.93);
  - exponentials: trials add +0.014 to the seconds model (15/15, p 0.0001), while seconds add +0.057 to the
    trials model (15/15).
  For log RT the two clocks tie (+0.005 to +0.006, 10/15, p 0.08 to 0.12).
- What else for the +0.014: one exponential in seconds cannot follow the slow part of the tail (the second
  τ of about 94 s, section 2); a kernel over the last few trials can take some of it up. The free kernel in
  seconds has that slow part and leaves nothing for trials. So the extra trial term may be a shape error of the
  single exponential, not a second clock. The data do not separate the two.
- **Kick scaling.** The reward kick scales with that trial's DA outcome response (baseline-subtracted
  0.33–1 s): fixed kernel + weighted kernel gains +0.026 held-out R² (14/15, p 0.0009); the same weights
  shuffled lose −0.004 (0/15).
- **Tail parts (RT).** Fast (≤ 10 s) and slow (> 10 s) reward tails each predict log RT (both negative;
  0/15 and 2/15 mice positive) and add to each other (+0.022 and +0.032).
- What else: response size and tail size could share a slow session factor; the shuffle keeps the factor
  across trials, so it does not explain the gain.

## 4. Pre-cue level and behaviour (`fig4_rt.png`; primary)

![RT](figures/stage6/fig4_rt.png)

- DA pre-cue level × next log RT (detrended per session, on the last-outcome tail rows): r −0.126 (0/15 mice
  positive). The fitted tail itself: −0.223 (0/15). Removing covariates step by step:

  | removed from the pre-cue level | r with log RT | mice positive | p |
  |---|---|---|---|
  | nothing | −0.126 | 0/15 | 0.0001 |
  | the exponential tail | −0.042 | 2/15 | 0.0006 |
  | tail + response size | −0.027 | 3/15 | 0.02 |
  | tail + response size + reward 2 trials back | −0.008 | 6/15 | 0.42 |

  So the tail alone takes two thirds of the DA–RT relation, and a third is left (−0.042, negative in 13 of 15 mice).
  The rest goes only with two more covariates, one of which (the 2-back reward) is itself reward history.
  The −0.008 at 15 mice is not shown to be zero. The relation is mostly, not wholly, the tail's.
- NE: r +0.002 (n.s.); ME: +0.03 (n.s.), +0.09 after removing ME's tail.
- Tail vs Q (log RT, held out): tail 0.062, Q_chosen 0.076, Q_sum 0.055, the pre-cue DA level 0.014. The tail
  adds to Q_sum (+0.015, 15/15) and Q_chosen adds to the tail (+0.023, 15/15): overlapping, not identical.
- What else: the tail and Q both track recent reward; a mouse could speed up after rewards for a reason that
  is neither (e.g. licking still going on). The model says RT and DA share a reward-driven input; it does not
  say DA causes the speed-up.

## 5. Carry-over: is stage 4's pre-cue dependence on Q the outcome history in seconds? (`fig5_carryover.png`, `fig5b_tail_removed.png`, `fig5c_history.png`; primary, new)

On stage 4's 111,805 trials / 251 sessions, stage 4's model (pre-cue level ~ reward + RPE × rewarded + RPE ×
unrewarded + `trial_frac`; `rt+trial_frac` beside it). Without covariates it reproduces stage 4's pre-cue
slopes exactly (DA unrewarded −0.509, NE −0.105, ME −0.202; max difference 1e-16). On the 110,461 trials with
every covariate (−1.2 %): DA −0.520, NE −0.110, ME −0.205.

![carryover](figures/stage6/fig5_carryover.png)

(a) **Raw.** Q_chosen terciles within the previous outcome: DA high − low Q = +0.23 after a reward, +0.14
after no reward (15/15 both). The held-out tail differs by as much (+0.13, +0.16), and the pre-cue level
minus the tail differs by +0.10 after a reward (13/15) and −0.02 after no reward (n.s.). NE: no tercile
difference within the previous outcome. ME: none after a reward (−0.014, 7/15, p 0.56) or no response, but
+0.043 after no reward (10/15, p 0.048), at the 0.05 edge; with the tail removed it is +0.005 (p 0.72).

(b) **Pre-cue RPE slope with covariates (unrewarded trials, `trial_frac`).**

| | none | held-out tail | lags R1–R6 + elapsed time | tail + lags + elapsed |
|---|---|---|---|---|
| DA latNAcc | −0.520 (0/15) | −0.079 (3/15, p 0.001) | −0.224 (1/15) | −0.138 (3/15) |
| NE PL | −0.110 (3/9, p 0.10) | −0.050 (2/9, p 0.055) | −0.220 (0/9) | −0.174 (0/9) |
| ME | −0.205 (0/15) | −0.037 (5/15, p 0.048) | −0.011 (8/15) | +0.033 (10/15) |

Rewarded trials agree (DA −0.523 → −0.097). The identity (change = Σ covariate gain × covariate slope on RPE)
holds per fit to 1e-12: for DA the tail accounts for +0.44 of the 0.52.

(c) **Tail removed from both levels** (pre − held-out tail at the cue; post − held-out tail at the window
centre). On the 110,461 trials with every covariate, like (b), not on all of stage 4's 111,805; that is why `pre`,
`post` and `change` here differ from stage 4's section 3 by up to 0.033 (DA post −0.245 here, −0.212 there):

The "− tail" columns subtract the held-out tail at gain 1. The last two columns (T7, `t7_gain.csv`) fit the gain
instead: the tail at the window centre as a covariate of the post level (its coefficient is the fitted gain, tested
against 1). They use stage 4's omission-floor model: per site × session × outcome OLS of post on 1 + RPE +
`trial_frac` (+ tail), ≥ 20 rows per fit, on the same trials (DA 165,767 site-trials). Section 5's model fits both
outcomes in one regression. That is why T7's raw unrewarded DA slope is −0.240 and its gain-1 slope +0.177, against
−0.245 and +0.172 here.

| unrewarded RPE slope | pre | pre − tail | post (0–2 s) | post − tail (gain 1) | change | change − tails | post, tail as covariate (T7) | fitted gain (T7) |
|---|---|---|---|---|---|---|---|---|
| DA | −0.520 | −0.029 (n.s.) | −0.245 | +0.172 (13/15) | +0.275 (15/15) | +0.201 (13/15) | −0.006 (7/15, p 0.68) | 0.56 (vs 1 p 1e-4) |
| NE | −0.110 | −0.011 | +0.094 | +0.165 | +0.204 | +0.177 | +0.127 (8/9, p 0.020) | 0.55 (vs 1 p 0.004) |
| ME | −0.205 | −0.000 | +0.004 | +0.158 | +0.209 | +0.158 | +0.061 (10/15, p 0.15) | 0.29 (vs 1 p 1e-4) |

**The gain table** (T7, `t7_gain.csv`, `t7_gain_k0.csv`): the unrewarded RPE slope of `post − k × tail` at fixed gains k.
k = 0 is the raw slope and k = 1 is the "post − tail" column.

| unrewarded RPE slope | k = 0 | 0.25 | 0.5 | 0.56 | 0.79 | 1 | tail as covariate (fitted gain) |
|---|---|---|---|---|---|---|---|
| DA | −0.240 (1/15) | −0.136 (4/15) | −0.032 (6/15, p 0.42) | −0.007 (7/15, p 0.72) | +0.089 (12/15, p 0.018) | +0.177 (13/15, p 4e-4) | −0.006 (0.56) |
| DA, pre-cue level as the start | −0.240 | −0.111 | +0.019 | +0.050 | +0.169 | +0.278 (15/15) | −0.130 (2/15, p 0.002; 0.18) |
| NE | +0.098 (8/9) | +0.116 | +0.134 | +0.138 | +0.154 | +0.170 (8/9) | +0.127 (0.55) |
| ME | +0.001 | +0.039 | +0.078 | +0.087 | +0.123 | +0.156 (13/15, p 0.003) | +0.061 (0.29) |

Rewarded: fitted gains DA 0.79 (vs 1 p 0.23), NE 0.38, ME 0.09. DA's unrewarded slope is linear in k and crosses 0 at
k = 0.60 (median over mice; 13/15 mice below 1). **The tail is a model prediction with noise.** Its split-half reliability
(T7, `t7_reliability_summary.csv`) is 0.877 within site × session, 0.932 after Spearman-Brown. Two kernels fitted on
random halves of each fold's training sessions (3 splits) each predict the held-out sessions' rows at the outcome + 1 s.
Correcting for that noise moves DA's unrewarded slope with the tail as covariate from −0.015 to +0.022 (7/15, n.s.). This
fit pools one tail gain per mouse with site × session fixed effects; the gain goes from 0.49 to 0.57, still below 1
(1/15, p 2e-4).

**Reading.** DA's unrewarded RPE slope after the tail is about 0: −0.006 with the gain fitted, +0.022 corrected for the
tail's noise. It lies between −0.13 (the pre-cue level as the covariate) and +0.09 (k = 0.79, the additive slope), not
distinguishable from 0. The hard bounds are −0.24 (nothing removed) and +0.18 (gain 1, which the fitted gain rejects).
A positive DA slope on unrewarded trials is not established, and neither is a negative one; +0.17 is the value at gain 1,
not an artefact. NE and ME stay at or above 0 at every gain (ME +0.001 at k = 0); ME's falls to +0.06 (n.s.) with the gain fitted.
What else could explain a gain below 1: the tail is a kernel fitted on pre-cue levels and evaluated at the outcome + 1 s,
not a measured carry-over. A carry-over that fades faster within a trial than the kernel says gives a gain below 1
without any floor. NE's and ME's gains are below 1 as well (NE 0.55 / 0.38, ME 0.29 / 0.09, unrewarded / rewarded),
which favours that reading. DA's rewarded gain near 1 (0.79) favours an omission-specific, floor-like sub-additivity
(stage 4, omission floor: the omission minimum follows the tail at 0.07–0.16 of a unit).

**Answer per signal.** What the test separates: recency of reward in seconds from trial-indexed history.
It does not separate reward history from value: the tail is built from reward times and Q from rewards, so a
signal that tracks recent rewards is "explained" by the tail whether or not it codes value.
- **DA: mostly, as recency of reward in seconds.** The held-out outcome tail takes the pre-cue RPE slope from
  −0.52 to −0.08 (85 %; 3/15 mice positive, p 0.001). The tail removed from the level (gain fixed at 1)
  leaves −0.03 (unrewarded, n.s.) and −0.05 (rewarded, 2/15, p 0.003). The 85 % is the tail's gain times its
  collinearity with RPE, and that collinearity is high for DA too: on unrewarded trials, within site ×
  session, the held-out tail alone explains R² 0.48 of RPE for DA (0.27 for ME, 0.15 for NE; mouse means,
  `docs/dane_reorg/check_s6_stats.py`). The tail is less collinear with RPE than lags + elapsed time
  (R² 0.76 to 0.81), not uncollinear. Lags in trials plus elapsed time do less (−0.22). A small Q dependence
  after a reward remains (raw +0.10).
- **NE: there is little to explain.** The pre-cue slope is weak (−0.11, p 0.10) and NE has no reliable tail;
  the tail covariate moves it to −0.05 (2/9, p 0.055). Lags plus elapsed time make it *more* negative (−0.22,
  0/9).
- **Why the lags are a weaker control than the tail, for every signal.** On unrewarded trials RPE = −Q_chosen, and
  Q_chosen is close to a weighted sum of the lags R1–R6, so lags and RPE are strongly collinear for DA, NE and ME
  alike. With collinear covariates the RPE slope can move either way (DA towards zero, NE away from it) without
  saying anything about carry-over. The held-out tail is fitted on other sessions and on time since each outcome,
  so it is less collinear with RPE within a session (R² 0.48 for DA against 0.76 for the lags; see above); it
  is the primary covariate for all three signals, and the lags column is shown for comparison only.
- **ME: yes, as recency of reward.** −0.205 → −0.037 with the tail (p 0.048), 0.000 with the tail removed from
  the level.
- What else: the held-out fit protects against fitting the session's own RPE dependence, not against
  collinearity. Sessions of one mouse share the animal and nearby days, so "held out by session" is not held
  out by day.

## What this means for value and RPE analyses that subtract a pre-cue baseline

The pre-cue level carries the outcome tail, and the tail is larger after recent rewards, i.e. when Q is high
and RPE low. Subtracting it therefore **adds** a positive RPE slope and **negative weights on past rewards**
to any response, by construction:
- DA unrewarded RPE slope: post −0.245 → change +0.275. Removing the tails first gives +0.201: about a quarter
  of the change slope came from the baseline. Removing the tails at gain 1 assumes the post level carries all of
  the tail. It carries 0.56 for DA, 0.55 for NE and 0.29 for ME (fitted, unrewarded; T7). With the gain fitted, DA's
  unrewarded post slope is −0.006 (n.s.), NE's +0.127 (8/9) and ME's +0.061 (n.s.). NE and ME stay positive at
  every gain; DA's changes sign at gain 0.60, so its tail-removed slope (+0.17 at gain 1) is an upper bound, not an
  estimate. Without tail removal ME's post slope is 0.00, so on the raw levels ME's change slope (+0.21) comes from
  the pre-cue baseline (−0.205).
- Reward-history weights (`fig5c_history.png`): the DA pre-cue level weighs past rewards +0.23, +0.11, +0.07
  (trials 1–3 back, 15/15); the change (post − pre) weighs them −0.045, −0.055, −0.041. Those negative weights
  are the baseline's, mirrored. With the tails removed (gain 1), lag 1 goes to +0.006 (n.s.) but lags 2–6 stay
  negative (−0.044, −0.037, …, 1/15 positive): the held-out tail at the window centre does not remove everything.
  These weights are at gain 1; with the gain fitted below 1 the post level keeps more of the tail.
- NE: the change weighs past rewards −0.10, −0.06, −0.04 (R1–R3) and stays so with the tails removed (−0.08,
  −0.06, −0.04): NE's history weights are post-outcome, not baseline. NE's pre-cue weights are n.s. at
  lags 1 to 5; lag 6 is +0.031 (9/9, p 0.004), small and alone.

![tail removed](figures/stage6/fig5b_tail_removed.png)
![history](figures/stage6/fig5c_history.png)

Advice: report `post` and `pre` beside `change`. For DA, NE and ME, when the question is value coding after the
outcome, use the tail as a covariate with a fitted slope, and show the gain table (the slope at fixed gains 0–1)
beside it. `post − tail` at gain 1 is the upper bound for DA, not an estimate. Keep in mind the alternative reading
of a gain below 1: a kernel fitted on pre-cue levels may overstate the carry-over at the outcome + 1 s.

## 6. Sensitivity (`fig6_sensitivity.png`)

![sensitivity](figures/stage6/fig6_sensitivity.png)

- **Tail τ.** One exponential per outcome type as the covariate: τ 3 s leaves −0.36, 6.6 s −0.25, 12 s
  −0.10, 20 s +0.01 (DA, unrewarded). The fixed τ matters; the free held-out tail (−0.08) sits between 12 and
  20 s: the slow part of the tail carries much of the Q dependence.
- **Streak definition.** Rachel's streak vs consecutive responded outcomes (`sens_streak_resp_*`): the same
  curves; the summed tails fit both (DA residuals ≤ 0.06).
- **Pre-cue window.** −0.5–0, −1–0, −2–0 s: DA held-out R² 0.13, 0.16, 0.24; reward τ 6.5, 6.6, 7.2 s. NE
  stays ≤ 0.025 in every window.
- **RT in the nuisance** (`rt+trial_frac`): section 5 changes by < 0.02 (DA tail covariate −0.078 vs −0.079).
- What else: the τ dependence means "the tail explains the Q dependence" is a statement about a tail with a
  slow part. A slow drift in DA that follows reward rate over minutes would act like that slow part without
  being a response to single outcomes.

## 7. Supporting (tables in `precue_state/`, `precue_state/supp/`)

Everything else from M-12, with its finding:
- **fip_19 (supp).** Pre-cue DA × log RT r −0.127 (0/15 mice positive, 261/454 sessions coupled), unchanged without
  ME onsets before the cue; NE +0.003 (n.s.). This is fip_19's measure (rank correlation against a shift null) on
  every included trial; section 4's −0.126 is on the last-outcome tail rows (previous trial responded), so the two
  differ in the third decimal. Reward history (τ 6 trials) → pre-cue DA a = +0.22, pre → RT b
  = −0.06, indirect = 8 % of the total. Pre-cue ME and log time since the outcome as covariates leave DA's r
  at −0.11 to −0.13 (0/15 positive).
- **Elapsed time.** For the DA level, the impulse model beats elapsed-time terms by +0.084 R² (15/15) and
  elapsed time adds nothing to it after the previous outcome (−0.0005, 5/15) but +0.012 after the last lick.
  For log RT, elapsed time and the impulse model tie (+0.005, 6/15).
- **Licks and ME as events.** Licks as events halve DA's 5–10 s reward kernel (0.29 → 0.12); ME as events
  does not (0.26). So part of the "tail" is DA after licking bouts that follow rewards.
- **Response by previous outcome.** After a reward the outcome response baseline-subtracted is lower by
  the pre-cue difference; raw minus the held-out tail removes the previous-outcome difference for ME
  unrewarded (−0.02, n.s.) but not rewarded (−0.13).
- **Seconds vs trials, kick scaling, tail parts, tail vs Q**: sections 3–4.

## 8. Tail sections: movement, value and what the tail is (`precue_state_supp.py` T1–T6; supporting, new 2026-12-16)

The analyses that were written inside the figure scripts of `fig/wip_2026_12_14/` (I-2), moved into
`analysis/precue_state_supp.py` as sections T1–T6 with a frozen `Settings`, a counts table (`tail_counts.csv`) and
`plot_*` functions. They read stage 6's stored tables (section 5's rows, the impulse rows and kernels), M-9's record
cache (z, ME, licks, ME onsets per session) and the asset's `df_trials.parquet`. Run:
`python -m analysis.precue_state_supp --part tail` (about 250 s with 10 workers); outputs in
`<out>/precue_state/supp_tail/`. Every number the WIP scripts produced is reproduced (`docs/dane_reorg/equiv_stage6_wip.csv`,
below). The tail model's primitives (`tent`, `demean`, `lsq`, `folds`) moved to `shared/impulse_basis.py`; stage 6
reran with every one of its 135 tables (main and fip_19 supp) identical to the stored ones (largest difference 0).

**One model for the pre-cue value slope (figure plan, section 2 gap 6).** For a quantity measured before the cue the
outcome split has no meaning, so the pre-cue value slope quoted from here on is **the Q_chosen model**: per site × session
OLS of the pre-cue level on Q_chosen + `trial_frac` (+ covariates), session → site → mouse, Wilcoxon over mice, on all
trials. It gives DA **0.54 → 0.09** with the held-out tail. Section 5's RPE model (unrewarded RPE slope −0.52 → −0.08,
sign reversed) stays where section 5 needs it: the carry-over check against stage 4's model. The two differ in model and
rows (Q_chosen on all trials of 311,928 site-trials with the previous trial's lick history; RPE within outcome on
325,208), not in what they say. NE's value slope is +0.107 (5/9 mice positive, p 0.16) in the Q model; section 5's
−0.110 (3/9) is the RPE model's (figure plan section 8, item 9).

### n at every filter (T1, `t1_counts.csv`)

| Step | Site-trials | Trials | Sessions | Sites | Mice |
|---|---|---|---|---|---|
| section 5 rows (stage 4's trial set, DA, NE, ME) | 329,162 | 111,805 | 251 | 49 | 15 |
| with every section 5 covariate (`s5_ok`) | 325,208 | 110,461 | 251 | 49 | 15 |
| previous trial in the table (its lick history) | 311,928 | 106,014 | 251 | 49 | 15 |
| movement covariates, pre, Q_chosen, tail finite (= the WIP rows) | 311,928 | 106,014 | 251 | 49 | 15 |
| DA and NE rows; with both new held-out tails (comparison rows) | 205,914 | 106,014 | 251 | 34 | 15 |
|   DA / NE | 159,071 / 46,843 | 106,014 / 44,653 | 251 / 105 | 24 / 10 | 15 / 9 |
| site × sessions with ≥ 50 rows (all fitted) | 205,914 | | 251 | 34 | 15 |
| Tail fits: impulse rows of DA and NE (stage 6, all sessions) | 287,144 | 142,968 | 296 | 36 | 15 |
|   sessions with ME onsets in the record cache (fit rows of every T1 tail): DA / NE | 187,680 / 58,547 | | 258 / 111 | 24 / 12 | 15 / 10 |
| events in those sessions: licks (S-4 v2) / ME onsets | 1,036,232 / 72,379 | | 258 | | |

The WIP's drop from 325,208 to 311,928 (−4.1 %) is the first trial of each site × session and trials whose previous
trial is not in stage 4's set (it has no lick history); no row is lost by adding the new tails.

### T1. Value slope with movement covariates, and a movement tail of equal flexibility (`supp_t1_movement_control.png`)

![T1](figures/stage6/supp_t1_movement_control.png)

**The WIP comparison, reproduced.** Movement covariates (pre-cue ME, log time since the last lick, licks between the
previous choice and this cue) take DA's value slope from 0.54 to 0.44 (14/15 mice lower, p 0.0002); the held-out tail to
0.09; tail + movement 0.07. The tail's gain is 0.89, 0.83 with movement added. These covariates are three in-sample
summaries set against a tail with 48 kernel values, so the comparison was unequal.

**The comparison of equal flexibility (new).** A *movement tail*: the same free-shape impulse model as the reward tail
(tent basis, knots 5–300 s, events before the go cue − 1 s, lags to the go cue − 0.5 s, per mouse, demeaned within site ×
session with a trial trend, ridge-stabilised least squares, held out over stage 6's 5 folds by session) but built from
**lick times and ME-onset times only** (2 event types × 16 knots = 32 kernel values; the reward tail has 3 × 16 = 48). For
equal rows and folds the reward tail was refitted on the same sessions (those with ME onsets, 258); it differs from stage
6's stored tail by at most 0.02 in any mouse's slope (0.096 against 0.095). Both tails are then free-gain covariates in
the per site × session OLS.

| Q_chosen slope of the pre-cue level | DA (15 mice) | NE (9 mice) |
|---|---|---|
| none | 0.536 (15/15 positive, p 0.0001) | 0.107 (5/9, p 0.16) |
| movement covariates (WIP) | 0.441 (15/15; 14/15 lower than none, p 0.0002) | −0.051 (1/9, p 0.07) |
| reward tail (held out) | **0.096** (14/15, p 0.0001; 82 % of the slope removed) | 0.050 (9/9, p 0.004) |
| movement tail (held out) | **0.235** (15/15, p 0.0001; 56 % removed) | 0.052 (8/9, p 0.012) |
| both tails | 0.097 (14/15, p 0.0002) | 0.035 (8/9, p 0.008) |
| both tails + movement covariates | 0.104 (13/15) | −0.041 (1/9, p 0.07) |
| reward tail, events > 15 s back only | 0.475 (11 % removed) | 0.103 |
| movement tail, events > 15 s back only | 0.496 (7 % removed) | 0.105 |

Paired per mouse (`t1_compare.csv`), DA: movement tail − reward tail +0.139 (15/15 mice, p 0.0001); both tails −
reward tail +0.001 (8/15, p 0.72); both tails − movement tail −0.138 (0/15, p 0.0001). NE: no pair of tails differs (p ≥ 0.13),
except that the movement *covariates* (which hold the pre-cue ME of the same window) reverse its slope.

Held-out R² of the pre-cue level, same rows and folds (`t1_tail_cv_summary.csv`; mean over mice, median in brackets):

| | trend only | reward tail | movement tail | both tails | reward − movement |
|---|---|---|---|---|---|
| DA (15 mice) | 0.024 | 0.190 (0.161) | 0.184 (0.179) | 0.207 (0.193) | +0.007 (7/15 mice, p 0.36) |
| NE (10 mice) | 0.000 | 0.005 (0.007) | 0.029 (0.020) | 0.015 | −0.024 (0/10, p 0.002) |

Each DA tail adds to the other held out (movement to reward +0.017, 14/15; reward to movement +0.024, 15/15).

How much the two tails share (within site × session Pearson r of the held-out tails on the comparison rows, mouse mean):
DA **0.76** (median 0.77) for the full tails, **0.60** for the parts from events more than 15 s back; NE 0.49 and 0.39.
Each tail against Q_chosen: reward tail 0.63, movement tail 0.49 (DA). Events more than 15 s back carry 22 % of the
reward tail's within-session sum of squares and 12 % of the movement tail's (DA, mouse means).

**Which events carry the movement tail (`t1_variants.csv`, `supp_t1_movement_variants.png`; added after the check of
I-2).** Each variant is fitted like the reward tail (same 205,914 comparison rows, same folds, same guard: events before
go cue − 1 s, lags to go cue − 0.5 s; one kernel set per region × mouse), and its held-out tail is the covariate of the
value slope, alone and next to the reward tail. Events are summed over the 258 fit sessions; "removed" is the mean share of
DA's 0.536; "R² held out" is the mean over mice of the pre-cue level's held-out R² (trend only 0.024). Every row is a
`Settings` field (`move_variants`, `bout_gap_s`, `far_from_reward_s`, `random_frac`, `random_seeds`, `shuffle_seeds`,
`shuffle_range_s`) and reruns with `--sections movement_control`.

| DA (15 mice) | events | slope | removed | mice lower | R² held out | − reward tail (mice above) | with the reward tail |
|---|---|---|---|---|---|---|---|
| reward tail (refit on these rows) | | **0.096** | **82 %** | 15/15 | 0.190 | | |
| every lick + ME onset (the movement tail) | 1.11 M | 0.235 | 56 % | 15/15 | 0.184 | +0.139 (15/15) | 0.097 |
| licks only | 1.04 M | 0.227 | **58 %** | 15/15 | 0.184 | +0.132 (15/15) | 0.096 |
| lick-bout onsets (gap > 0.7 s) + ME onsets | 0.32 M | 0.500 | 7 % | 12/15 | 0.062 | +0.405 (15/15) | 0.112 |
| ME onsets only | 0.07 M | 0.527 | 2 % | 10/15 (p 0.17) | 0.034 | +0.432 (15/15) | 0.100 |
| licks + ME onsets after an unrewarded / no-response outcome | 0.27 M | 0.475 | 11 % | 14/15 | 0.064 | +0.380 (15/15) | 0.097 |
| licks + ME onsets more than 15 s after the last reward | 0.20 M | 0.488 | 9 % | 14/15 | 0.064 | +0.392 (15/15) | 0.106 |
| movement part of the joint fit with the reward tail, used alone | 1.11 M | 0.374 | 30 % | 14/15 | (joint 0.207) | +0.278 (15/15) | 0.118 |
| reward part of the joint fit, used alone | | 0.222 | 59 % | 14/15 | | +0.126 (13/15) | 0.100 |
| control: random 24 % of licks + ME onsets (2 seeds) | 0.27 M | 0.355, 0.353 | 34 % | 15/15 | 0.135 | +0.26 (15/15) | 0.087 |
| control: all licks + ME onsets shifted together by 60–600 s within the session (5 seeds) | 1.11 M | 0.536–0.538 | −0.4 to +0.1 % | 5–11/15 (p ≥ 0.17) | 0.018–0.019 | +0.44 (15/15) | 0.094–0.098 |

Every paired "− reward tail" difference has p ≤ 0.0015 (0.0001 for all but the joint fit's reward part). The share of the 1.11 M
events a variant keeps: bouts + ME 29 %, ME 7 %, licks 93 %, after no reward 24 %, more than 15 s after a reward 18 %.
Within-session r with the reward tail (DA): all licks + ME 0.76, licks 0.77, bouts + ME 0.34, ME 0.15, after no reward 0.51,
more than 15 s after a reward 0.51, random 24 % 0.63, shifted 0.01–0.03. The shifted control has as many events and the same
flexibility and removes nothing; its held-out R² is below the trend alone (0.018 against 0.024), so the real movement tail's
removal is not a flexibility effect. These numbers reproduce the independent check (`docs/dane_reorg/check_stage6_supp.md`,
checks 3 and 4) to the digits shown; the random control draws differ (seeded by session here), 0.353–0.356 there.

NE (9 mice; none 0.107, 5/9, p 0.16): reward tail 0.050, movement tail 0.052, licks 0.038, bouts + ME 0.107, ME 0.115, after no
reward 0.078, more than 15 s after a reward 0.093, shifted 0.105–0.108; no variant differs from the reward tail (p ≥ 0.098).

**Answer.**
(i) **No movement tail removes as much of DA's value slope as the reward tail**: the best removes 58 % against 82 %, and
every variant leaves a higher slope than the reward tail in 15/15 mice (13/15 for the reward part of the joint fit). Adding
any movement tail to the reward tail changes nothing (slope 0.096–0.112 against 0.096 for the reward tail alone).
(ii) **The movement tail's 56 % is lick counts.** Licks alone remove 58 % (held-out R² 0.184, the movement tail's), ME onsets
2 %, lick-bout onsets + ME onsets 7 %. Lick counts after a reward are consumption (4.8 against 1.4 licks/s in the first 2 s, unsmoothed; 4.5 against 1.1 with the
earlier running mean;
T5), so a tail of lick counts is a readout of the reward weighted by how long the mouse licks.
(iii) **Movement not tied to consumption removes little**: lick-bout onsets, ME onsets, licks and ME onsets after unrewarded
outcomes, and those more than 15 s after the last reward remove 2–11 %, less than a random quarter of all events (34 %).
But those tails also predict pre-cue DA poorly (held-out R² 0.03–0.06 against 0.19), so their low removal is partly a weak
covariate, not only an absent effect.
(iv) **Consumption licking and reward cannot be separated in the first ~15 s after an outcome**: licks + reward tail equals the
reward tail alone (0.096), and a joint fit splits the slope between them (30 % movement part, 59 % reward part, each less
than alone).
(v) **What is not shown**: that movement is irrelevant to pre-cue DA. The analysis says that, of the movement measured here,
only the licking that follows rewards removes much of the value slope, and that it does so no better than the reward tail.

For NE there is little to remove (value slope 0.107, p 0.16). NE's pre-cue level has a small held-out R² with the movement
tail (0.029) and less with the reward tail (0.005); the movement tail's R² exceeds the reward tail's in 10/10 mice, but
against the trend alone the movement tail is higher in 8/10 (p 0.037) and the reward tail in 7/10 (p 0.38). Neither fits well.
T8 (switch rows, 9 mice) supports "NE's pre-cue level is movement": the same window's pre-cue ME is NE's strongest pre-cue
term (+0.77, 9/9; trial-level r 0.62 against 0.03 for DA), and with it NE's pre-cue Q slope goes from +0.07 to −0.08 (2/9).

What else could explain it: the movement tail is limited to what the bottom camera's ME onsets (≈ 280 per session) and the
lickometer see; movement they miss (posture, whisking, the side camera) is not in it, so "movement does less" is a
statement about these two measures. Lick counts weight a reward by how long the mouse licks, which tracks the reward and
perhaps value; the low R² of the non-consumption variants leaves room for a movement effect these tails are too weak to
detect.

### T2. Go-cue DA and NE by Q tercile (`supp_t2_psth_by_q.png`)

![T2](figures/stage6/supp_t2_psth_by_q.png)

`s5_ok` rows (DA 24 sites, 251 sessions, 15 mice, 165,767 trials over three terciles; NE 10 sites, 105 sessions, 9 mice,
48,980); Q_chosen terciles within site × session (rank first, equal counts); z as recorded, no baseline subtraction; samples
earlier than the previous outcome + 3 s dropped; site × session means per tercile with ≥ 5 trials (no trace dropped),
site → mouse. DA's pre-cue level (−1–0 s) is −0.34, −0.23, −0.03 z from low to high Q (high − low +0.31, 15/15, p 0.0001)
and the offset rides through the cue response (peaks 2.16, 2.45, 2.80); NE −0.20, −0.21, −0.15 (high − low +0.05, 4/9,
p 0.43). What else: high-Q trials follow recent rewards, so the offset is the tail (T1, T3) as much as value; the cue-peak
difference may be the offset plus a response that scales with value.

### T3. Variance: Q against the tail, in sample and held out (`supp_t3_variance.png`)

![T3](figures/stage6/supp_t3_variance.png)

`s5_ok` rows, every site × session ≥ 50 rows (none dropped): DA 165,767 site-trials (24 sites, 15 mice), NE 48,980 (10, 9),
ME 110,461 (15, 15). R² gains over `trial_frac` alone, mouse means:

| DA | Q alone | tail alone | Q + tail | Q after the tail |
|---|---|---|---|---|
| in sample, free gains per site × session (WIP) | 0.101 | 0.183 | 0.190 | 0.0071 (15/15) |
| in sample, one gain per mouse | 0.091 | 0.177 | 0.179 | 0.0017 (15/15) |
| **held out (5 folds by session), one gain per mouse** | 0.089 | 0.175 | 0.176 | **0.0010 (8/15, p 0.30)** |
| held out, leave one session out, one gain per mouse | 0.089 | 0.175 | 0.176 | 0.0008 (8/15, p 0.45) |
| held out in 5 contiguous time blocks within session, free gains per session | 0.093 | 0.175 | 0.173 | −0.0014 (5/15, p 0.17) |
| held out in 10 contiguous time blocks within session, free gains per session | 0.097 | 0.180 | 0.179 | −0.0005 (5/15, p 0.49) |

NE held out by session folds: Q 0.003 (4/9), tail 0.021, Q after the tail −0.0007 (1/9); within-session blocks −0.0053 (0/9)
and −0.0041 (1/9). ME: Q 0.016, tail 0.057, Q after −0.0005 (5/15); blocks −0.0019 (5/15), −0.0011 (6/15).
The WIP's in-sample "Q adds 0.7 % after the tail" is mostly the free per-session gains; held out, Q adds nothing to the
tail for any signal. Cross-validation by session needs one gain per mouse (a gain per session cannot be held out by
session), so two things change between the first and the third row; the second row separates them (the gain pooling takes
0.0054 of the 0.0061 drop). Holding out contiguous blocks of trials within each session keeps the free per-session gains
and still gives no positive gain for Q after the tail (−0.0014, −0.0005), so the result does not depend on pooling the
gains. What else: the tail is built from rewards, so "Q adds nothing to the tail" says the reward history in
seconds holds everything Q has for this level, not that DA ignores value.

### T4. What the DA tail is (`supp_t4_tail_summary.png`)

![T4](figures/stage6/supp_t4_tail_summary.png)

Free reward kernel (stage 6's `fir`, DA, 15 mice). Time constants, now side by side (figure plan section 8, item 7):

| Fit | fast τ | slow τ |
|---|---|---|
| two exponentials on the mouse-mean kernel (the tail deck's) | 2.6 s | 18 s |
| two exponentials on each mouse's kernel, median [IQR] | 2.9 s [1.9–4.0] | 22 s [18–26] |
| two-exponential impulse model fitted to the data (stage 6 exp2), median [IQR] | 6.0 s [2.5–10.0] | 94 s [20–128]; 20 s is the grid's lower bound |
| **one exponential on each mouse's kernel (stage 6), median [IQR]** | **6.6 s [5.4–9.2]** | |
| one exponential on the mouse-mean kernel | 7.2 s | |
| one-exponential impulse model fitted to the data (stage 6 exp1), median [IQR] | 9.9 s [8.4–13.8] | |

Two exponentials split the kernel differently depending on what they are fitted to; no kernel value exists below 5 s, so
every fast τ below 5 s is an extrapolation. The number to quote is the single exponential on each mouse's kernel, 6.6 s.
Rewards in a row (mean kernels summed, outcomes every 7.75 s): the predicted pre-cue tail is +0.28 z after one reward,
+0.46 after three, +0.55 after five, back below 0 six to seven trials after the last reward. Scale: the held-out tail at the go cue
spans −0.27 to +0.53 z (5–95 %, median +0.06; 165,767 DA site-trials), about a third of the cue response (2.45 z, T2's mid-Q
tercile, max 0–1 s) and of the reward response (2.83 z, T5's rewarded trials, max 0–2 s). The two peaks are now read from
T2 and T5, not hard-coded (`CUE_PEAK` 2.45, `REWARD_PEAK` 2.91; the latter was Rachel's middle rewarded RPE bin, 2.89 recomputed,
a stage 4 output). What else could explain it: the kernel's shape below 5 s is not identified (the first knot is 5 s, so
every τ is set by lags of 5 s and more), and the "rewards in a row" read-out assumes that outcomes add linearly and come
exactly 7.75 s apart; a tail that saturates, or real inter-trial intervals that vary, would change the stacked values.

### T5. Licking, ME, DA and NE after the outcome (`supp_t5_post_outcome.png`)

![T5](figures/stage6/supp_t5_post_outcome.png)

M-9's record cache (258 sessions with usable ME, 15 mice); `kept` responded trials (no auto water, not after it):
54,025 rewarded / 61,098 unrewarded (DA 24 sites; NE 10 sites, 106 sessions, 9 mice: 22,803 / 25,084). Each trial is cut
at the next go cue. The traces are drawn to 10 s (`Settings.post_draw_s`); 10–15 s is shown only in a separate, labelled
long-ITI panel (`supp_t5_post_outcome_long_iti.png`, `post_long_iti_s`), and nothing is drawn to 20 s. Lick rate is S-4 v2
licks (40 ms refractory, choice lick kept) per 50 ms bin, not smoothed (since 2026-12-17, I-9: `lick_smooth_samples = 0`;
`LEGACY_LICK_SMOOTH` and `LEGACY_WIP` keep the earlier 0.5 s centred running mean, which around the outcome shows licks up
to 0.25 s before the choice lick). Session → (site →) mouse. The same section writes paper panel 4b's view of these
trials (to 20 s, window means; `t5_p4b_*`, read by `fig/paper_2026_12/panel_4b.py`; equal to that script's own output).
Lick numbers below are the unsmoothed ones; old values (running mean) in brackets.

![T5 long-ITI](figures/stage6/supp_t5_post_outcome_long_iti.png)

**Coverage** (`t5_coverage_trials.csv`; share of trials whose next go cue comes after the lag, counted over trials, and the
mean over sessions of each session's share, which the previous version quoted):

| uncut at | rewarded, share of trials | rewarded, session mean | rewarded trials per mouse, min / median / max | unrewarded, share of trials | unrewarded, session mean |
|---|---|---|---|---|---|
| 5 s | 100 % | 100 % | 1,039 / 3,515 / 6,390 | 100 % | 100 % |
| 10 s | 28.3 % (15,292) | 30.2 % | 207 / 975 / 1,640 | 23.1 % (14,131) | 24.2 % |
| 15 s (long-ITI panel) | 8.5 % (4,596) | 9.9 % | 39 / 287 / 572 | 6.0 % (3,665) | 6.6 % |
| 20 s (not drawn) | 3.2 % (1,743) | 4.0 % | 9 / 105 / 328 | 2.1 % (1,295) | 2.5 % |

**The trials that last are not a random sample** (`t5_survivor.csv`; first windows after the outcome, trials whose next cue
comes after 15 s against all trials with those windows uncut, gap > 5 s; mouse means over trials, Wilcoxon over mice):

| rewarded | all trials (gap > 5 s) | long-ITI trials (gap > 15 s) | difference | mice higher |
|---|---|---|---|---|
| DA 0–2 s (z) | 1.15 | 1.28 | +0.13 | 15/15, p 0.0001 |
| DA 2–5 s (z) | 0.14 | 0.20 | +0.07 | 15/15, p 0.0001 |
| lick rate 0–2 s (licks/s) | 4.84 [4.55] | 4.80 [4.52] | −0.04 [−0.03] | 9/15 [8/15], p 0.93 |
| lick rate 2–5 s (licks/s) | 0.84 [0.86] | 1.05 [1.06] | +0.21 | 13/15 [12/15], p 0.0006 [0.001] |
| ME 0–2 s / 2–5 s (SD) | 2.11 / 1.16 | 2.08 / 1.20 | −0.03 / +0.03 | 7/15 / 10/15 (p 0.02) |
| NE 0–2 s (z) | 0.69 | 0.67 | −0.02 | 3/9, p 0.57 |

Unrewarded (long-ITI against all): DA 0–2 s −0.05 against −0.12 (14/15 higher, p 0.001), lick rate 2–5 s 0.25 against 0.15 (14/15). The long-ITI trials
have a larger DA outcome response and lick longer at 2–5 s, so beyond 10 s the traces describe those trials, not the average
one. These numbers reproduce the check (`check_stage6_supp.md`, check 7) to ±0.01 (its lick rate was unfiltered licks).

Rewarded − unrewarded, mouse means (`t5_bins.csv`; the 10–15 s bin is long-ITI trials only):

| | 0–2 s | 2–5 s | 5–10 s | 10–15 s (long-ITI only) |
|---|---|---|---|---|
| licks/s | +3.42 [3.37] (15/15) | +0.69 [0.71] (15/15) | +0.24 (14/15) | +0.10 [0.11] (14/15) |
| ME (SD above floor) | +0.93 (15/15) | +0.46 (15/15) | +0.18 (14/15) | +0.04 (11/15, p 0.15) |
| DA (z) | +1.28 (15/15) | +0.45 (15/15) | +0.28 (15/15) | +0.15 (15/15) |
| NE (z) | +0.44 (9/9) | +0.24 (7/9, p 0.04) | +0.08 (n.s.) | −0.02 (n.s.) |

How long the mouse moves after a reward (figure plan section 8, item 4), from the part of the traces that is not a selected
subset (to 10 s, 28 % of rewarded trials still uncut at 10 s): **licking and whole-face/body ME stay higher after a reward
than after no reward for at least 10 s** (+0.24 licks/s and +0.18 SD at 5–10 s, 14/15), and **DA for at least 10 s**
(+0.28 z at 5–10 s, 15/15); NE for about 5 s. Beyond 10 s only long-ITI trials remain; in them licking and DA are still
higher at 10–15 s, but those trials lick longer and respond more at the outcome, so this does not say that the average
trial's licking or DA lasts beyond 10 s. Stage 1 has no equivalent table: its outcome-aligned traces stop at 3 s (`task_traces`,
ME and FIP) and it has no lick-rate trace; this section is the movement side of the tail and stays in stage 6 (the open
question of `REFACTOR_PLAN.md`). What else: trials with long inter-trial intervals may also be disengaged ones; a
mouse-level difference in how often long ITIs occur weights the late bins towards the mice that have them.

### T6. The example session and how the model works (`supp_t6_example.png`, `supp_t6_howto.png`)

The example session is chosen by a rule in `Settings`: DA site × sessions with ≥ 250 section 5 trials and Q_chosen SD ≥ 0.25
(247 candidates), the one at the 75th percentile of the within-session r between the pre-cue level and the held-out
tail: **800886_2025-08-25, latNAcc(L), r 0.51, 516 trials** (the tail deck's). `plot_example_session` (the continuous
trace with the summed kernels, the mouse's all-session kernels plus a display offset of the session mean of pre − tail),
`plot_example_trials` (trial by trial: held-out tail r 0.51, best in-sample line on Q r 0.35) and `plot_howto_*` (h1–h4: one
trial's history, the tent basis and kernels, the summed contributions, the design matrix) read the record cache. No new
numbers.

![T6](figures/stage6/supp_t6_example.png)
![T6 how-to](figures/stage6/supp_t6_howto.png)

### T7. The tail's gain in the post-outcome level, and the tail's reliability (section 5(c); new 2026-12-16)

Section 5(c) removes the held-out tail from the post level at gain 1. T7 adds the tail as a covariate with a fitted slope
and the slope at fixed gains (`tail_gain`), plus the split-half reliability of the tail with the slope corrected for its noise
(`tail_reliability`). It runs with `--sections tail_gain` (about 140 s) and reads stage 6's stored `s5_rows`,
`impulse_preds` and the asset's `df_trials.parquet`. Results are in section 5(c); this part gives n and equivalence.

| Step (`t7_counts.csv`) | Site-trials | Trials | Sessions | Sites | Mice |
|---|---|---|---|---|---|
| section 5 rows of DA, NE, ME | 329,162 | 111,805 | 251 | 49 | 15 |
| `s5_ok` | 325,208 | 110,461 | 251 | 49 | 15 |
| post level, level before the outcome, tail at the outcome + 1 s and pre-cue level finite (none lost) | 325,208 | 110,461 | 251 | 49 | 15 |
| DA unrewarded / rewarded | 87,282 / 78,485 | 58,466 / 51,995 | 251 | 24 | 15 |
| NE unrewarded / rewarded | 25,716 / 23,264 | 24,419 / 22,238 | 105 | 10 | 9 |
| ME unrewarded / rewarded | 58,466 / 51,995 | | 251 | 15 | 15 |

Fits need ≥ 20 rows per site × session × outcome; DA has 380 fits. The reliability uses every DA impulse row of stage 6
(all 296 sessions) for the kernels and predicts the 165,767 `s5_ok` DA rows. Rebuilt on the full training folds, the
tail equals stage 6's stored `tail_win` to 2.9e-14.

**Equivalence** (`docs/dane_reorg/equiv_stage6_gain.py` → `equiv_stage6_gain.csv`):
- `t7_gain`, `t7_gain_mouse` and `t7_gain_k0` equal stage 4's `floor_gain`, `floor_gain_mouse` and `floor_gain_k0`
  (`analysis/outcome_coding_supp.py`, omission floor). Largest difference 0 over 96 test rows and 1,248 mouse rows,
  with no NaN-pattern differences.
- The reliability per mouse and the corrected slopes equal the independent check's
  (`check_stage4_supp_c4a*.csv`) to 1e-11, which ports the check into stage 6.

Choices: stage 4's per-outcome model rather than section 5's joint model, so that the gains match stage 4's tables. The
joint model gives −0.245 / +0.172 at k = 0 / 1, against −0.240 / +0.177; this does not change the reading. The
reliability is computed for DA only (the check's scope); NE's tail is unreliable anyway (section 2).

### T8. Switch against stay before the go cue (`supp_t8_switch_precue.png`; a control, I-9)

Was the pre-cue part of `fig/paper_2026_12/panel_switch.py` (figure plan section 15); the outcome-response part and the
next-switch test are stage 4's supporting section "switch against stay", on the same rows (`shared/switch.py`). Run
`--sections switch_precue` (a few seconds).

**What it controls for.** The pre-cue value slope (Q_chosen, section 8) on all trials includes switch trials, on which
Q_chosen is low by construction (0.07 against 0.42). Is part of the value slope, or of the tail's account of it, a
switch effect, and is a pre-cue switch term anything but the previous outcome?

**n** (`t8_counts.csv`): stage 4's trial set DA 111,805 trials / 167,780 site-trials, 251 sessions, 24 sites, 15 mice;
NE 47,233 / 49,577, 105, 10, 9 → with a switch value DA 111,555 / 167,402, NE 47,128 / 49,467 → site × session cells with
≥ 5 switches (≥ 2 per outcome) DA 103,381 / 155,314, 230 sessions; NE 43,950 / 45,784, 96 sessions (all sites and mice
kept) → `s5_ok` with pre-cue level, Q_chosen and the held-out tail DA 102,370 / 153,801; NE 43,520 / 45,342. Fits need ≥ 50
rows per site × session.

**Result** (per site × session OLS of the pre-cue level on Q_chosen + position + set; session → site → mouse; Wilcoxon over
mice; `t8_switch_precue_summary.csv`, `t8_switch_precue_control_summary.csv`):

| | Q_chosen slope | switch term |
|---|---|---|
| DA, no switch term | 0.53 (15/15) | — |
| DA, + switch | 0.57 (15/15) | +0.093 (15/15, p 6e-5) |
| DA, + switch + previous outcome | 0.46 (15/15) | +0.069 (14/15, p 6e-4) |
| DA, + past-reward tail + switch | 0.105 (14/15) | +0.020 (13/15, p 0.01) |
| DA, + tail + switch + previous outcome | 0.126 (14/15) | +0.025 (13/15, p 0.01) |
| NE, no switch term | 0.10 (5/9, p 0.16) | — |
| NE, + switch | 0.13 (8/9, p 0.008) | +0.082 (8/9, p 0.008) |
| NE, + switch + previous outcome | 0.08 (8/9) | +0.072 (8/9, p 0.008) |
| NE, + tail + switch (+ previous outcome) | 0.071 (9/9) | +0.075 (8/9, p 0.012) |

**With pre-cue ME** (added after the check, `t8_switch_precue_me_summary.csv`, `t8_me_checks.csv`, `t8_me_counts.csv`;
`me_pre` = bottom-camera ME in the pre-cue window, floor-SD scale; every row of the T8 set has it, no loss):

| | Q_chosen slope | switch term | pre-cue ME |
|---|---|---|---|
| NE, + switch | +0.13 (8/9) | +0.082 (8/9, p 0.008) | — |
| NE, + switch + pre-cue ME | −0.06 (2/9, n.s.) | **−0.029 (1/9, p 0.04)** | +0.77 (9/9) |
| NE, + tail + switch | +0.071 (9/9) | +0.075 (8/9, p 0.012) | — |
| NE, + tail + switch + pre-cue ME | **−0.080 (2/9, p 0.10)** | −0.031 (1/9, p 0.03) | +0.77 (9/9) |
| NE, same, ME clipped at the 99th percentile / log(1 + ME) | −0.09 / −0.12 (2/9) | −0.027 / −0.030 (1/9, p 0.03) | +0.81 / +1.46 (9/9) |
| NE, same, ME rank within session / ME > 0.5 | −0.15 / −0.08 (2/9) | −0.013 (4/9, p 0.25) / +0.016 (5/9, p 0.36) | 9/9 |
| NE, + tail + switch + previous outcome + pre-cue ME | −0.01 (4/9) | −0.018 (1/9, p 0.13) | +0.77 (9/9) |
| DA, + switch + pre-cue ME | 0.57 (15/15) | +0.093 (15/15) | +0.005 (8/15, n.s.) |
| DA, + tail + switch + pre-cue ME | 0.107 (13/15) | **+0.023 (14/15, p 0.007)** | −0.04 (4/15, p 0.03) |

Pre-cue ME is a very strong term for NE (+0.77 to +0.81 z per unit, 9/9) and none for DA: trial-level r(pre-cue level,
pre-cue ME) 0.62 for NE against 0.03 for DA. Switch trials do not have more pre-cue ME (NE 0.66 against 0.63; share > 0.5
0.46 against 0.49), so it is not a simple confound, but with ME in the model NE's pre-cue switch term is gone under every
form of ME, and so is NE's pre-cue Q slope (+0.07 → −0.08, 2/9).

**Answer.** DA is higher before a switch at equal expected reward, but that is mostly the reward history: the chosen
side's low value on a switch understates the reward rate the past rewards carry (0.093 → 0.020 with the tail, 13/15;
+0.023, 14/15, with the tail and pre-cue ME). The value slope does not depend on the switch term (DA 0.53 → 0.57; with the
tail 0.093 → 0.105). NE's pre-cue switch term (+0.07–0.08, 8/9) survives the previous outcome and the tail but not
pre-cue movement: with pre-cue ME it is −0.03 (1/9, p 0.04).

What else could explain it: pre-cue ME is a coarse movement measure; the NE term that ME removes could be arousal that
moves with movement rather than movement itself, and the ME-free NE switch term could still differ in a finer measure.
Choices: the panel's cells and model; the control uses the previous responded trial's earned reward; ME enters linearly on
its stored scale (four other forms give the same answer).

![T8](figures/stage6/supp_t8_switch_precue.png)

### T9. Laterality: left against right DA site, contra against ipsi choice (`supp_t9_laterality.png`; a control, I-9)

Was `fig/paper_2026_12/panel_laterality.py` (figure plan section 13). Run `--sections laterality` (about 10 s). It reads
section 5's rows (pre-cue level, response windows, Q, RPE, choice, held-out tail) and the record cache (traces).

**What it controls for.** The paper averages the left and right lateral-NAc sites of a mouse (9 of 15 DA mice have both;
129 of 251 sessions record both), and pools left and right choices. Does pooling sides, or pooling contra and ipsi choices,
hide or create any of the main results (the pre-cue value and tail slopes of this stage, the RPE slopes of stage 4)?

**n** (`t9_counts.csv`): section 5 rows DA 111,805 trials / 167,780 site-trials, 251 sessions, 24 sites, 15 mice; NE 47,233
/ 49,577, 105, 10, 9 → `s5_ok` DA 110,461 / 165,767; NE 46,657 / 48,980 → with a left or right choice: no loss. DA mice
with both sides: 9 (18 sites), 129 sessions with both. Gates: 50 trials per site × session for a fit on all trials, 30 per
choice side, 30 trials with both sides for a left-right correlation, 10 per choice side × outcome for a window mean;
contra and ipsi compared only within sessions that have both.

**Result.**
- A. The two sides carry the same signal (9 mice): left-right r of the whole-session trace 0.93, of the pre-cue level 0.90,
  the response 0–2 s 0.96, the response minus the pre-cue level 0.95 (each 9/9 mice above 0.83).
- B. The main slopes are the same on each side (9 mice, left / right / left − right, p, r across mice): Q slope 0.47 /
  0.51 / −0.04 (p 0.57, r 0.91); tail slope 0.96 / 0.97 / −0.02 (p 0.43; r −0.19, range 0.8–1.1); Q given the tail 0.07 /
  0.11 / −0.04 (p 0.50, r 0.69); RPE rewarded −0.53 / −0.59 / +0.06 (p 0.43, r 0.96); RPE unrewarded −0.24 / −0.28 / +0.03
  (p 0.65, r 0.85).
- C. Choice side (contra − ipsi, site → mouse): no slope differs in any set of mice (DA all 15 mice p ≥ 0.19; NE 9 mice
  p ≥ 0.65). DA, 9 mice with both sides: no window differs (pre-cue 0.00; 0–0.5 s +0.05 / +0.01; 0.5–2 s +0.06 / 0.00,
  rewarded / unrewarded; all p ≥ 0.07). DA, all 15: one nominal difference among 11 measures, the 0.5–2 s response after a
  reward, +0.17 z after a contra choice (11/15, p 0.018, uncorrected); it comes from the 6 one-site mice (+0.35, 5/6,
  p 0.09; left sites +0.36, right sites +0.31) and is +0.06 (6/9, p 0.13) in the mice with both sides. NE (8 of 9 mice one
  site, 9 of 10 sites left): windows −0.01 to +0.04 (p ≥ 0.36).

**Answer.** Pooling sides or choice directions neither hides nor creates any main result: every main slope is the same on
the left and right site (left − right −0.04 to +0.06, all p ≥ 0.43, 9 mice) and none differs between contra and ipsi
choices (all p ≥ 0.19, 15 DA mice; p ≥ 0.65, 9 NE mice); the only side effect, +0.17 z in the late reward response after
contra choices, is carried by the 6 one-site mice and is not a slope.

**Spout against contra** (added after the check, `t9_spout_summary.csv`, `t9_spout_mouse.csv`; 9 DA mice with both sides,
site means): the late (0.5–2 s) reward response's right-spout minus left-spout difference has the same sign at the left and
the right site (r +0.90 across mice, same sign in 7/9; a contra effect predicts −1). Per mouse the spout term (mean of the
two sites) has SD 0.40 across mice (−0.62 to +0.83) against a contra term (half the site difference) of +0.058 (SD 0.09,
6/9 positive). In a one-site mouse contra − ipsi equals ± its spout preference, so under a pure spout preference the
one-site mean of +0.35 has an SE of about 0.16 (0.40 / √6); 6 mice cannot separate the two.

What else could explain it: in a one-site mouse contra is also one spout and one lick direction, so the late reward
response difference cannot be told from an individual spout preference with 6 mice (above). Choices: the panel's gates; the
per-mouse mean over the two sites removes a spout effect in the 9 both-sided mice. Alternative: a per-trial model with a
side × choice interaction; with 9 mice it would not change the answer.

![T9](figures/stage6/supp_t9_laterality.png)

**Equivalence (T8, T9 and panel 4b's view of T5):** every table equals the old panel script's output on the capsule
(largest difference 0; `docs/dane_reorg/equiv_figplan_analyses.csv`), and the laptop's numbers in figure plan sections 13
and 15 reproduce to the digits given.

### T10: is the reward tail movement? (`supp_t10_tail_movement.png`, `supp_t10_supp.png`, `supp_t10_raw.png`; I-10, new 2026-12-17, revised after the check)

![T10](figures/stage6/supp_t10_tail_movement.png)

Supporting panels (B dose, thresholded A, every C variant with C2 marked unstable):

![T10 supporting](figures/stage6/supp_t10_supp.png)

Checked independently (`docs/dane_reorg/check_tail_movement.md`, K1–K6): A, B and the observed tail reproduce; the
revisions below (matched A, R1 adjusted, C with the held-out reward prediction, C2's rule, B's pre-cue ME) follow it.

**Question.** After a reward, DA's pre-cue level stays higher for tens of seconds (section 1), and licking and ME stay
higher too (T5). How much of the DA tail goes with the movement that follows rewards? T1 asked this by removing the
value slope with movement terms and stopped at the collinearity of reward and consumption licking. T10 measures the tail
itself in three places where reward and movement come apart: A, trials on which the mouse is still before the cue; B,
how much the mouse licked and moved after a reward, within rewarded trials; C, the DA that movement predicts
when its weights are fitted without reward, applied to the movement after rewards; R1 adjusted, unrewarded trials with heavy licking.

**The tail here** is stage 6's raw tail (section 1, `fig1_raw.png`): the pre-cue level (z, −1–0 s before the go cue) of
trial t after a rewarded minus after an unrewarded (responded) trial t−1, in bins of the time from t−1's outcome to t's
go cue; stage 6's tail rows (fip_19 inclusion, previous trial responded); trials pooled per mouse (as `fig1_raw`, not
session → site → mouse), each mouse × outcome × bin cell ≥ 20 trials; mean ± SEM over mice, Wilcoxon over mice. Bins
5–8, 8–13, 13–20, 20–60 s, and "5–20 s" = per mouse the mean of the three bins inside it (a mouse needs all three).
Rebuilt on all 296 sessions in stage 6's bins, it equals the stored `tail_raw_rew_minus_unrew` (largest difference 1e-16,
`t10_tail_equivalence.csv`). Run: `python -m analysis.precue_state_supp --part tail --sections tail_movement` (about 50 s
with 12 workers); outputs `scratch/dane/r_tail_movement/precue_state/supp_tail/t10_*`.

**n at every filter (`t10_counts.csv`).**

| Step | Site-trials | Trials | Sessions | Sites | Mice |
|---|---|---|---|---|---|
| stage 6 `site_trials` | 446,095 | 143,839 | 296 | 53 | 15 |
| included (fip_19 rule), DA and NE | 262,185 | 130,971 | 296 | 36 | 15 |
| previous trial responded, finite pre-cue level (stage 6's tail rows) | 253,470 | 126,866 | 296 | 36 | 15 |
| sessions with ME and licks in the record cache | 216,814 | 110,343 | 258 | 36 | 15 |
| previous-trial movement found (none lost) | 216,814 | 110,343 | 258 | 36 | 15 |
| 5–60 s after the previous outcome (analysis rows) | 216,708 | 110,289 | 258 | 36 | 15 |
|   DA after reward / after no reward | 79,620 / 86,361 | 52,714 / 57,575 | 258 | 24 | 15 |
|   NE after reward / after no reward | 24,618 / 26,109 | 23,091 / 24,362 | 111 | 12 | 10 |

NE here is stage 6's site rule (12 PL sites, 10 mice; sections 1–4), not stages 1–4's 10 sites in 9 mice. On these 258
sessions the DA tail at 5–20 s is **+0.223 ± 0.013 z (15/15 mice, p 0.0001)**: 5–8 s +0.351, 8–13 s +0.204, 13–20 s +0.115
(15/15 each), 20–60 s +0.059 (12/14). NE: +0.022 at 5–20 s (5/10, p 0.85); +0.089 at 5–8 s (7/10, p 0.08).

#### R0. Raw: movement after the previous outcome (`t10_r0_dist.csv`, `supp_t10_raw.png`)

![T10 raw](figures/stage6/supp_t10_raw.png)

Unique trials of the analysis rows (52,714 after a reward, 57,575 after no reward, 15 mice; mouse means):

| previous trial | licks 0–5 s after the outcome (choice lick not counted), median [5–95 %] | last lick before the go cue, s after the outcome, median | no lick from 5 s to the go cue | ME 0–5 s (SD) | ME 3 s before the cue (SD) | licks in the pre-cue window |
|---|---|---|---|---|---|---|
| rewarded | 11.2 (10 [5–21]) | 4.7 (2.9) | 68 % | 1.53 | 0.92 | 0.004 |
| unrewarded | 2.2 (2 [0–6]) | 2.4 (0.38) | 83 % | 0.88 | 0.71 | 0.002 |

The share without a lick from 5 s to the cue falls with the gap (rewarded 89 %, 54 %, 39 %, 21 % at 5–8, 8–13, 13–20,
20–60 s; unrewarded 95 %, 74 %, 55 %, 31 %). Licks inside the pre-cue window are nearly absent after either outcome
(0.002–0.004 per trial), so the pre-cue window itself holds ME but almost no licking.

#### R1. Licking without reward (`t10_r1_*`; panels 1–3 of the figure)

`kept` responded trials of the 258 sessions (T5's set), each trial cut at the next go cue; unrewarded trials split by
licks in 0–5 s after the outcome (choice lick not counted), bins chosen from the distribution above (0 licks 9 %, 1–2
licks 61 %, 3–5 licks 24 %, 6+ licks 6 % of unrewarded trials): 0 licks 5,741 trials, 1–2 licks 37,388, 3–5 licks 14,595,
6+ licks 3,374; rewarded 54,025 (DA 24 sites, 15 mice; every group in 15 mice). Session → site → mouse. Window means
(`t10_r1_windows.csv`):

| | lick rate 2–5 s | lick rate 5–10 s | ME 2–5 s | ME 5–10 s | DA 2–5 s | DA 5–10 s |
|---|---|---|---|---|---|---|
| no reward, 1–2 licks | 0.04 | 0.10 | 0.66 | 0.71 | −0.32 | −0.33 |
| no reward, 6+ licks | 0.88 | 0.32 | 1.28 | 0.96 | −0.19 | −0.21 |
| rewarded | 0.86 | 0.38 | 1.17 | 0.91 | +0.15 | −0.03 |

Pooled over previous outcomes, unrewarded trials with 6+ licks lick and move about as much as rewarded trials from 2 to 10 s
(lick rate within 0.06 licks/s, ME within 0.11 SD), and their DA at 5–10 s is +0.118 z above the 1–2-lick trials (15/15
mice, p 0.0001); rewarded trials are +0.299 above them (15/15). DA rises with post-outcome licking without reward in every group step (0 → 1–2 → 3–5 → 6+:
−0.37, −0.33, −0.28, −0.21 z at 5–10 s; each step 15/15 against 1–2 licks, 0/15 for 0 licks). These groups differ in
licking 0–2 s (3.2 against 4.8 licks/s rewarded).

**R1 adjusted (fix round, after the check; `t10_r1_adjusted*.csv`, `t10_r1_composition.csv`, `t10_r1_match.csv`).** The
lick groups differ in what came before them: **62 % of the 6+-lick unrewarded trials follow a rewarded trial, against 37 %
of the 1–2-lick trials** (1,750 of 2,820 against 10,086 of 27,387; 48 % of 3–5-lick, 17 % of 0-lick trials), so the
6+-lick trials sit on the previous reward's tail. Per trial, the DA mean 5–10 s after the outcome (cut at the next go cue,
≥ 1 s of the window: 88,290 of 115,123 kept responded trials, 171,482 DA and NE site-trials, 15 mice), per mouse OLS on the
groups (reference: unrewarded, 1–2 licks) within site × session; DA, mean over mice:

| DA 5–10 s, against unrewarded 1–2 licks (z) | 0 licks | 3–5 licks | 6+ licks | rewarded |
|---|---|---|---|---|
| site × session only (trials 4,172 / 11,251 / 2,820 / 42,660; ref 27,387) | −0.045 (0/15) | +0.043 (15/15) | **+0.126** (15/15) | **+0.327** (15/15) |
| + previous outcome | −0.013 (3/15) | +0.021 (12/15) | **+0.082** (14/15, p 0.0002) | **+0.303** (15/15) |
| + previous outcome + reward-tail load + Q_chosen + trial position | +0.027 (10/15) | +0.002 (8/15) | **+0.061** (13/15, p 0.003) | **+0.277** (15/15) |
| previous trial rewarded only (trials 661 / 5,400 / 1,750 / 23,325; ref 10,086) | −0.037 (3/10) | +0.027 (13/15) | +0.099 (14/15) | +0.343 (15/15) |
| previous trial unrewarded only (3,143 / 5,660 / 989 / 17,641; ref 16,593) | −0.022 (2/15) | +0.024 (13/15) | +0.075 (13/14) | +0.272 (15/15) |

Reward-tail load = the held-out reward-only kernel of C applied to the outcome tent sums at outcome + 7.5 s from the
events before the trial's own outcome (the previous outcomes' predicted tail at that time); about 3 % of trials lack it
(first trials, folds without a fit). Adjusted, unrewarded heavy licking (+0.061 to +0.082) carries **22–27 % of the
rewarded trials' DA** in the same window (+0.277 to +0.303); the checker, with trials ≥ 10 s to the next cue, got +0.079
and +0.065 (14/15). The match in licking and ME holds only for the pooled mix (`t10_r1_match.csv`, 2–10 s, 6+ licks minus
rewarded, mouse means): all trials lick rate +0.03 licks/s (6/15), ME +0.03 SD (4/15); after a rewarded trial −0.03 (6/15)
and ME **−0.105 SD (4/15, p 0.008)**; after an unrewarded trial +0.09 (7/15) and ME +0.21 SD (9/15, p 0.33).
NE (PL, 9 mice): 6+ licks +0.122 (8/9) unadjusted, +0.119 (6/9, p 0.10) with every covariate; rewarded +0.110 (7/9).
What else: the adjusted +0.06–0.08 can still be expectation (Q_chosen covers the model's value, not a trial's guess), and
the covariates are one linear term each; licking 6+ times without reward may also be rarer kinds of trials (a missed
reward the mouse expected).

#### A. Matched stillness (`t10_a_*`; primary form after the check: `t10_a_matched*.csv`)

**Matched (primary).** Per region × mouse × time bin, the after-no-reward rows are weighted to the after-reward rows'
distribution of mean ME over the 3 s before the go cue (5 quantile bins of the after-reward rows); variant 1 keeps both
outcomes' trials with **no lick from 5 s after the previous outcome to the go cue** and then matches ME; variant 2 matches
ME on all rows. **Cell rule: every mouse × outcome × bin cell needs ≥ 20 unique trials** (not site-trial rows; the
thresholded table below counted site-trials). Rows kept (weight > 0): no late lick + matched 167,283 site-trials (84,861
trials, 258 sessions, 15 mice), matched alone 216,708 (110,289, all analysis rows).

| DA tail (z) | 5–8 s | 8–13 s | 13–20 s | 20–60 s | 5–20 s | share at 5–20 s (per-mouse median) |
|---|---|---|---|---|---|---|
| unrestricted (unique-trial cells) | +0.351 (15/15) | +0.204 (15/15) | +0.115 (15/15) | +0.045 (11/13) | **+0.223** (15/15) | |
| **pre-cue ME matched (3 s)** | +0.335 (15/15) | +0.199 (15/15) | +0.112 (15/15) | +0.047 (12/13) | **+0.215** (15/15, p 0.0001) | **96 % (95 %)** |
| pre-cue ME matched (5 s) | +0.330 | +0.196 | +0.110 | +0.051 | +0.212 (15/15) | 95 % (95 %) |
| **ME matched (3 s) + no late lick** | +0.337 (15/15) | +0.157 (15/15) | +0.064 (11/15) | −0.027 (0/3) | **+0.186** (15/15, p 0.0001) | **83 % (87 %)** |
| ME matched (5 s) + no late lick | +0.333 | +0.153 | +0.064 | −0.025 | +0.183 (15/15) | 82 % (84 %) |
| thresholded: no late lick + lowest ME third (3 s), unique-trial cells | +0.212 (15/15) | +0.121 (14/15) | +0.056 (9/15) | — | **+0.131** (13/13, p 0.0002) | **58 % (57 %)** |

Balance (`t10_a_matched_balance.csv`, DA, 5–20 s, after reward minus after no reward): ME over the 3 s before the cue
+0.162 SD unrestricted (14/15), −0.015 matched (0/15 above), −0.011 matched + no late lick; ME in the pre-cue second
−0.046 and −0.034; licks in the pre-cue window 0.0012 and 0.0003 per trial. Post-reward licking stays unmatched (8.3–8.8
more licks in 0–5 s). The match replicates the check (83 %, 81–84 % across variants; 96 % ME alone).
NE (PL): matched −0.095 (0/10), matched + no late lick −0.094 (0/9): NE's tail turns negative once pre-cue ME is equal.

**Thresholded (stricter, selection-prone; the first version).** Both outcomes restricted to trials with (i) no lick from
5 s after the previous outcome to the go cue and (ii) mean ME over the 3 s before the cue in the session's lowest third
(thirds over the session's unique analysis trials). Cells here counted ≥ 20 site-trial rows (`t10_a_summary.csv`,
unchanged); by unique trials the 5–20 s tail is +0.131 (13/13), 58 % (table above).

| DA tail (z) | 5–8 s | 8–13 s | 13–20 s | 5–20 s |
|---|---|---|---|---|
| unrestricted | +0.351 (15/15) | +0.204 (15/15) | +0.115 (15/15) | **+0.223** (15/15, p 0.0001) |
| still: (i) and (ii), ME 3 s | +0.212 (15/15) | +0.121 (14/15) | +0.050 (10/15, p 0.17) | **+0.127** (15/15, p 0.0001) |
| share retained, ratio of means (per-mouse median) | 60 % (65 %) | 59 % (63 %) | 43 % (59 %) | **57 % (57 %)** |
| (i) and (ii), ME 2 s | +0.239 | +0.131 | +0.049 | +0.133 (14/14), 61 % |
| (i) and (ii), ME 5 s | +0.124 | +0.099 | +0.068 | +0.097 (14/15), 43 % |
| (i) alone: no late lick | +0.354 | +0.160 | +0.064 | +0.193 (15/15), 86 % |
| (ii) alone: low pre-cue ME, 3 s | +0.210 | +0.131 | +0.101 | +0.147 (15/15), 66 % |

20–60 s has too few still trials (cells of ≥ 20 trials in 0–1 mice). n (DA site-trials, 5–20 s bins together; `t10_a_n.csv`):
unrestricted 76,997 after reward / 84,534 after no reward; still 11,353 / 33,072 (15 % and 39 % kept). Balance on the still
rows (`t10_a_balance.csv`, DA rows, 5–20 s): licks in the pre-cue window 0.0009 against 0.0001 per trial (3/15, p 0.35);
pre-cue ME (1 s) +0.022 SD after reward (10/15, p 0.21); ME over the 3 s before the cue +0.024 SD (13/15, p 0.0006),
against +0.162 unrestricted. After reward the still trials still licked 9.2 against 1.8 times in 0–5 s and moved more (ME
0–5 s 1.43 against 0.81).
**Reading.** Equalising pre-cue ME keeps 96 % of the DA tail at 5–20 s (15/15), and adding the no-late-lick rule on both
sides keeps 83 % (15/15): **4–17 % of the tail goes with pre-cue movement and late licking**. The thresholded version keeps
57 % (15/15 by site-trial cells; 58 %, 13/13 by unique-trial cells), but it keeps 15 % of the trials after a reward against
39 % after no reward, and matching the same ME removes only 4 %, so most of its 43 % loss is which trials are kept, not
movement. NE: the thresholded tail is −0.047 at 5–20 s (2/9, p 0.13); matched −0.095 (0/10).
What else: matching on 5 quantile bins leaves within-bin differences (balance −0.015 SD, now slightly the other way); the
no-late-lick rule removes long bouts after reward, which may be the trials with the most consumption, so 83 % may understate
a reward-only tail as much as it overstates it.

#### B. Dose within rewarded trials (`t10_b_*`)

Previous trial rewarded (DA 79,620 site-trials, 52,714 trials, 15 mice; NE 24,618, 10 mice). Each dose is z-scored within
session over its unique trials. (1) Per mouse OLS of the pre-cue level on the dose with time-bin and site × session fixed
effects and a trial trend (demeaned within site × session):

| dose (previous trial) | mean (within-session SD) | DA slope, z per SD | mice positive | p | NE slope | NE mice positive, p |
|---|---|---|---|---|---|---|
| licks 0–5 s | 11.2 (3.9) | **+0.071** | 15/15 | 0.0001 | +0.049 | 9/10, 0.004 |
| time of the last lick before the cue, s | 4.7 (3.6) | +0.036 | 13/15 | 0.003 | +0.030 | 5/10, 0.38 |
| mean ME 0–5 s, SD | 1.53 (0.36) | **+0.005** | 7/15 | 0.68 | +0.018 | 7/10, 0.28 |
| mean ME in the 3 s before the cue (concurrent; fix round), SD | 0.92 (0.40) | **+0.033** | 13/15 | 0.0009 | +0.211 | 10/10, 0.002 |

All three together (`t10_b_joint.csv`, same model): DA licks 0–5 s +0.084 (15/15), ME 0–5 s −0.042 (2/15), pre-cue ME
+0.028 (14/15); NE +0.024 (7/10), −0.065 (0/10), +0.230 (10/10).

(2) The DA tail (against the after-no-reward cells of the same bin) by within-session third of the dose, 5–20 s:

| dose | low third | middle | high third | high − low |
|---|---|---|---|---|
| licks 0–5 s (7.4 / 10.9 / 15.4 licks) | +0.151 | +0.225 | +0.293 | **+0.141** (15/15, p 0.0001) |
| ME 0–5 s (1.16 / 1.52 / 1.92 SD) | +0.208 | +0.242 | +0.219 | +0.011 (7/15, p 0.56) |
| last lick (2.0 / 4.2 / 7.0 s) | +0.144 | +0.231 | +0.265 | +0.113 (12/14, p 0.0009) |
| pre-cue ME 3 s (0.54 / 0.86 / 1.34 SD) | +0.154 (15/15) | +0.250 | +0.261 (14/14) | +0.113 (13/14, p 0.0004) |

Every third of every dose keeps a positive tail in every mouse with data (14 or 15) at 5–20 s; the low lick-count third
(7.4 licks, against 2.3 after no reward) keeps +0.151 (15/15), 68 % of the unrestricted +0.223; the low pre-cue-ME third
keeps +0.154, 69 %.
**Reading.** Within rewarded trials the DA pre-cue level rises by +0.071 z per SD of post-reward lick count (15/15) and by
+0.033 z per SD of concurrent pre-cue ME (13/15), and not with post-reward ME (+0.005, 7/15; −0.042 once licks and pre-cue
ME are in the model). These are slopes across rewarded trials of what the mouse did; they are not bounds on movement's
part in either direction: lick count also tracks how much the mouse consumed and valued the reward (raising the slope),
and a noisy dose lowers it. The last-lick measure is set by both the bout length and the time to the next cue, which the
bin fixed effects only partly separate (without them the slope is −0.030, 4/15).
What else: the lick-count slope could be value or consumption; the pre-cue ME slope could be arousal that raises both ME
and DA.

#### C. Transfer from movement without reward (`t10_c_*`)

**Movement inputs.** At each go cue: kept licks (S-4 v2) counted and bottom-camera ME (floor ÷ SD) averaged in lag bins
before the cue, 0–1, 1–2, 2–3, 3–5, 5–8, 8–13, 13–20, 20–30 s; a bin [a, b) covers [cue − b, cue − a), so lag 0 is the go
cue and the 0–1 s bin is the pre-cue window itself (movement in the same second as the measured level is included). One
free weight per bin and kind (16).
**C1 (joint fit).** Per region × mouse, the pre-cue level of every impulse row of stage 6 in the 258 sessions (DA and NE 246,227
site-trials, 124,644 trials, 36 sites, 15 mice) ~ stage 6's outcome tent sums (reward, no reward, no response × 16 knots,
events before cue − 1 s) + the 16 movement weights + trial trend, demeaned within site × session, ridge-stabilised least
squares, held out over stage 6's 5 folds by session. The movement inputs of the fit are **reward-free**: licks and ME
samples with no reward in the 15 s before them (movement less than 15 s after a reward counts as 0; it is absorbed by the
reward terms). Then the held-out movement weights are applied to **all** movement, including the movement in the 15 s after
rewards, and that prediction (demeaned within site × session) is binned like the observed tail. Share = predicted movement
tail / observed tail.
**C1 with the held-out reward prediction (fix round).** As C1, with the reward terms replaced by stage 6's held-out
prediction of the pre-cue level (`impulse_preds.pred_fir`, the fir model), either as one covariate (its coefficient
0.96 for DA, mean over mice and folds) or subtracted (offset); the same 216,708 analysis rows' predictions.
**C2 (unstable).** The movement weights fitted on cues with no reward in the 30 s (or 20 s) before them, all movement as
inputs, no reward terms; "no reward" counted on every reward event (extra and auto-water included: 64,468 / 98,948
site-trials) or, as the checker did, on earned rewards only (65,639 / 100,027).
**Control.** C1 with licks and ME shifted together circularly within the session by one uniform draw in 60–600 s per session
(10 shifts; seeds 200–209), refitted and applied to the shifted movement.

| DA tail (z) | 5–8 s | 8–13 s | 13–20 s | 20–60 s | 5–20 s | share at 5–20 s, ratio of means (per-mouse median) |
|---|---|---|---|---|---|---|
| observed | +0.351 | +0.204 | +0.115 | +0.059 | +0.223 (15/15) | |
| **C1, joint fit with reward terms** | +0.077 (13/15) | +0.048 (13/15) | +0.023 (11/15) | +0.001 (5/14) | **+0.050 (14/15, p 0.0004)** | **22 % (16 %)** |
|   licks part / ME part | +0.053 / +0.024 | +0.043 / +0.006 | +0.026 / −0.002 | | +0.041 / +0.009 | 18 % / 4 % |
|   weights applied to reward-free movement only | −0.031 | −0.035 | −0.046 | −0.026 | **−0.037 (4/15, p 0.008)** | −17 % |
| **C1, held-out reward prediction as covariate** | +0.049 (10/15) | +0.020 (10/15) | +0.006 (8/15) | −0.005 | **+0.025 (11/15, p 0.015)** | **11 % (7 %)** |
|   reward-free movement only | | | | | −0.010 (6/15) | −5 % |
| **C1, held-out reward prediction as offset** | +0.058 (12/15) | +0.029 (12/15) | +0.011 (9/15) | −0.004 | **+0.033 (13/15, p 0.003)** | **15 % (15 %)** |
|   reward-free movement only | | | | | −0.015 (3/15) | −7 % |
| control: C1 with shifted movement (10 shifts, range) | +0.0003 | +0.0002 | −0.0004 | +0.0002 | 0.0000 (−0.0007 to +0.0005) | 0.01 % (−0.3 to +0.2 %) |
| C2, no reward 30 s (unstable) | +0.091 (14/15) | +0.040 (10/15) | −0.007 (7/15) | −0.007 | +0.041 (10/15, p 0.055) | 18 % (8 %) |
| C2, no reward 20 s (unstable) | +0.119 (15/15) | +0.060 (13/15) | +0.034 (13/15) | +0.028 | +0.071 (15/15) | 32 % (25 %) |
| C2, no earned reward 30 s (unstable) | +0.147 (15/15) | +0.089 (15/15) | +0.019 (10/15) | −0.004 | +0.085 (15/15) | 38 % (35 %) |
| C2, no earned reward 20 s (unstable) | +0.150 (15/15) | +0.089 (15/15) | +0.047 (14/15) | +0.029 | +0.095 (15/15) | 43 % (43 %) |

**Why the parts do not add up.** The movement after a reward and the reward terms describe the same seconds: within C1
the reward terms alone give +0.271 (121 %), the reward-only model +0.238 (107 %), and C1's two parts together +0.321
(144 %). Movement shares the 15 s after rewards with the reward terms, so both claim it; the movement tail comes
entirely from movement inside that window (the same weights on reward-free movement alone give −0.037, 4/15), where the
weights were not fitted and are extrapolated. Taking the held-out reward prediction as fixed (covariate or offset) lowers
the movement tail to 11–15 %.
**Why C2 differs from the check (found).** The checker's 38–43 % uses "no reward" = no earned, responded reward outcome;
mine counted every reward event, including extra and auto-water rewards. With the checker's rule (the "no earned reward"
rows above) I get 38 % and 43 %, its numbers. The two rules differ by 1,171 of 64,468 site-trials at 30 s (1.8 %), yet the
share doubles (18 → 38 %): the added cues come shortly after auto-water consumption, whose licking enters the no-reward
fit with nothing to absorb its DA, and the 3–13 s lick weights rise (per lick at 5–8 s +0.014 against +0.007). C2 depends
on which ~2 % of cues enter its fit and on the absent reward term, so it is out of the headline; its held-out R² is
0.025–0.042 (against 0.199 for C1).

Held-out R² of DA's pre-cue level (`t10_c_cv.csv`, mean over mice): reward terms only 0.190, C1 0.199 (+0.009, 12/15, p
0.003), shifted C1 0.190 (−0.0010 to −0.0002; 3–6/15).

**Movement weights without reward** (C1, DA, z per lick and per SD of ME in the bin, mean ± SEM over 15 mice;
`t10_c_weights.csv`):

| lag before the cue | 0–1 s | 1–2 s | 2–3 s | 3–5 s | 5–8 s | 8–13 s | 13–20 s | 20–30 s |
|---|---|---|---|---|---|---|---|---|
| per lick | −0.069 ± 0.041 (4/15) | −0.059 ± 0.011 (1/15) | −0.008 ± 0.009 | +0.009 ± 0.004 (11/15) | +0.005 ± 0.002 (13/15) | +0.004 ± 0.001 (11/15) | +0.001 ± 0.002 | +0.002 ± 0.001 |
| per SD of ME | −0.059 ± 0.019 (2/15) | +0.078 ± 0.015 (14/15) | +0.010 ± 0.006 | +0.020 ± 0.006 (11/15) | −0.004 ± 0.004 | −0.002 ± 0.011 | +0.007 ± 0.007 | −0.005 ± 0.011 |
| per lick, held-out reward prediction as covariate | −0.070 | −0.054 | −0.007 | +0.010 | +0.002 | +0.003 | 0.000 | +0.001 |

The gain of a lick on DA a few seconds later is +0.002 to +0.010 z; licks after a reward differ from licks after no
reward by 3.0–3.5 per bin at 5–13 s lags (`t10_c_inputs.csv`, 5–20 s rows), which is where C1's lick part comes from.
NE: the movement weights carry NE's pre-cue level (held-out R² 0.005 with reward terms, 0.209 with C1's movement, 10/10;
per SD of ME at 0–1 s +0.72, 10/10); the predicted movement tail is +0.055 at 5–20 s (8/10, p 0.11) against an observed
+0.022 (5/10, p 0.85), so a share has no meaning for NE.
**Reading.** Movement weights fitted on reward-free movement, applied to the licking and movement after rewards, predict
+0.025 to +0.050 z of the +0.223 tail at 5–20 s: **11 % (11/15) and 15 % (13/15) with the stage's held-out reward
prediction, 22 % (14/15) in the joint fit**; 0.0 % with the movement shifted. The prediction comes entirely from the 15 s
after rewards, where the weights are extrapolated (reward-free movement alone −0.010 to −0.037), so it is a scale, not an
estimate.
What C assumes: movement acts on DA the same way whether or not it follows a reward, and linearly in lick count (a lick in
a consumption bout is worth what a lick without reward is worth). What C cannot test: whether consumption licking is
necessary for the tail; reward without licking does not occur in this task. What else: if reward-free licks carry less DA
per lick than consumption licks, C understates movement; if the weights on licks partly reflect expectation (licking when
a reward is expected), C overstates it.

**T10 in brief.** Three estimates of the movement share of the DA tail at 5–20 s (+0.223 z, 15 mice) converge:

| estimate | movement share | n |
|---|---|---|
| matched stillness (A): pre-cue ME matched; + no late lick on both sides | **4 %; 17 %** (tail keeps +0.215 and +0.186) | 15/15 mice; 110,289 and 84,861 trials |
| transfer from reward-free movement (C, extrapolated): held-out reward prediction as covariate / offset; joint fit | **11 % / 15 %; 22 %** (+0.025 / +0.033; +0.050) | 11/15, 13/15, 14/15 mice positive |
| unrewarded heavy licking (R1, 6+ licks, DA 5–10 s), adjusted for previous outcome (+ reward-tail load, Q_chosen, position) | **+0.082 (+0.061) against +0.303 (+0.277) after reward: 27 % (22 %)** | 2,820 against 42,660 trials; 14/15 (13/15) |

Looser bounds: thresholded stillness keeps 57 % (43 % loss; 15/15 by site-trial cells, 58 % and 13/13 by unique trials),
but matching the same ME loses 4 %, so most of the loss is selection; the lick-count dose within rewarded trials (+0.071 z
per SD, 15/15; high − low third +0.141) also carries consumption and value. The limit: consumption licking follows every
reward and no reward goes unlicked in this task, so no test separates the part of the tail that goes with consumption
licking from reward itself; the C shares assume a consumption lick acts as a reward-free lick.
What else: for R1, expectation on unrewarded heavy-licking trials; for A, the matched trials after reward may differ in
engagement; for C, the reward terms and the movement after reward share the same seconds (parts sum to 144 %).

**Choices (T10).** Tail as in `fig1_raw` (trials pooled per mouse) rather than session → site → mouse, so the unrestricted
numbers equal stage 6's; "5–20 s" as the mean of three bins; post-outcome licks counted from the choice lick + 20 ms; R1
groups 0, 1–2, 3–5, 6+ licks; A's thirds over the session's unique trials (not per outcome); matched A with 5 quantile bins
of the after-reward ME, cells of ≥ 20 unique trials; R1 adjusted on DA 5–10 s with ≥ 1 s of window before the next cue
(the checker required 10 s), linear covariates, reward-tail load from C's reward-only kernel at outcome + 7.5 s; B's dose z
within session, fixed effects for bin and site × session; C's lag bins include the pre-cue window (0–1 s); reward-free =
no reward event in the preceding 15 s (strict: unrewarded trials within 15 s of a reward are left out of the fit); C's
prediction demeaned within site × session; shares per mouse only where |observed| ≥ 0.05 z.

### Equivalence with the WIP scripts (`docs/dane_reorg/equiv_stage6_wip.py` → `equiv_stage6_wip.csv`)

The WIP functions were rerun in process (reading only) and `movement_control_mouse.csv` read as stored. Same code path,
max |difference|: T1 per mouse slope, tail gain and R² (96 mouse × set rows) 0; T1 summary (mean, SEM, mice positive, p) 0;
rows 325,208 → 311,928, equal; T2 mouse traces (6 × mice × 101 lags) ≤ 9e-16; T3 in-sample per mouse ≤ 1e-16; T4 two-exponential
parameters 2e-16, tail percentiles 7e-17, 165,767 trials; T5 mouse traces (4 × the 341 lags to 15 s the new default computes, of the WIP's 441) ≤ 2e-15, trial counts equal;
T6 example session equal. The rebuilt reward tail equals stage 6's stored `tail_cue` to 6e-14 (205,914 rows) and its
`pred_fir` to 2e-13 (287,144 impulse rows); `event_tent_sums` equals `events()` + `fir_block()` to 2e-15; the moved
`tent`, `demean`, `lsq`, `folds` are bit-identical; stage 6's 135 tables after the move equal the stored ones (largest difference 0; NaN / inf pattern compared cell by cell, 0 cells differ, 54,501,032 cells; rerun after the fix round).

Deliberate changes, old → new:

| Quantity | WIP | New | Why |
|---|---|---|---|
| DA slope with "the reward tail" in the comparison | 0.0946 (stored tail, all 296 sessions) | 0.0957 (refitted on the 258 ME sessions) | same rows and folds as the movement tail; `Settings.reward_tail="stored"` (`LEGACY_WIP`) gives the old |
| DA Q after the tail (R²) | 0.0071 (in sample, free gains) | 0.0010 (held out, one gain per mouse) | the stage's fold rule; the in-sample row is kept, labelled |
| cue peak | 2.45 (hard-coded) | 2.4466 (T2) | read from the output |
| reward peak | 2.91 (hard-coded; Rachel's bin, 2.89 recomputed) | 2.83 (T5, all rewarded kept trials) | read from this module's output, not from a stage 4 WIP file |

### Choices I made (T1–T6)

- **Lick rate (I-9)**: per 50 ms bin, not smoothed, in T5 and panel 4b's view (one rule with stage 4's 6c).
  Alternative: the 0.5 s centred running mean (`LEGACY_LICK_SMOOTH`); it moves T5's lick numbers by ≤ 0.3 licks/s and none
  of the readings, but shows licks before the choice lick.

- **Movement tail events**: every S-4 v2 lick and every ME onset, each one event. Alternatives, now tried (`t1_variants.csv`):
  lick-bout onsets (gap 0.7 s) + ME onsets remove 7 %, ME onsets alone 2 %, licks alone 58 %, events after unrewarded
  outcomes 11 %, events more than 15 s after a reward 9 %. It matters a lot: the removal is the lick count.
- **Variant definitions**: bout gap 0.7 s (`bu.lick_bouts`' gap); "after no reward" = the most recent outcome event before
  the lick / onset is not a reward (no-response events at the go cue); "far from reward" = no reward event in the previous
  15 s; random control keeps 24.27 % of events (the share "after no reward" keeps), seeded by (seed, session); shuffle shifts
  all licks and ME onsets of a session together by one uniform 60–600 s draw, wrapped within the session's span (keeps
  their relation to each other, breaks it to the outcomes). Alternatives: other gaps and horizons; shuffling licks and ME
  separately. Would move the small removals by a few %, not their order against the reward tail.
- **Joint-fit parts**: the kernels of the reward + movement fit, each block used alone on held-out sessions. Alternative:
  sequential fits (movement on the reward tail's residual). Splits the shared part differently; the sum is the same.
- **Two movement event types (32 kernel values) against three outcome types (48).** Alternative: split licks into a third type
  to match the count; any split would bring outcome information in. Small for flexibility.
- **Reward tail refitted on the ME sessions** for the comparison (stage 6's stored tail beside it). Changes DA's slope by 0.001.
- **Folds**: stage 6's fold of each session (per mouse × region, all its sessions), so the refits are held out exactly like the
  stored tail. Alternative: folds over the ME sessions only. Small.
- **"Late" part** = the same fold kernels applied to events more than 15 s back. Alternative: trials whose last outcome was
  more than 15 s back (a different, smaller row set). Changes the late numbers, not the answer.
- **Cross-validated variance** pools one gain per term per mouse (rows demeaned within site × session), folds by session
  (`impulse_basis.folds`). Alternatives, now rows of the table: leave one session out (0.0008) and 5 or 10 contiguous time
  blocks within each session with free per-session gains (−0.0014, −0.0005). Neither raises "Q after the tail"; it does not
  matter.
- **T5 horizon**: traces computed to 15 s, drawn to 10 s (`post_draw_s`); 10–15 s only in the labelled long-ITI panel; never
  20 s. Coverage quoted both as share of trials and as session mean. Survivor comparison: gap > 15 s against gap > 5 s, window
  means per trial, mouse mean over trials (sites pooled). Alternative: session → site → mouse means. Small.
- **Q terciles, guard and example rule** are the WIP's (within site × session, 3 s after the previous outcome, 75th percentile);
  now `Settings` fields.
- **Post-outcome DA and NE** added to T5 (the figure plan's gap 3 asks for them); same trials and cut as licking and ME.
- **Reward peak** for the scale panel from T5 (all rewarded kept trials), not Rachel's middle rewarded RPE bin. 0.08 z lower.

## Equivalence with the old code

`docs/dane_reorg/equiv_precue_state.py` runs everything old **live** (the old module on the same record
cache; the 11 M-12 scripts with their paths patched to that live output; the leftovers npz cache rebuilt) and
the new code with `LEGACY_M12` / `LEGACY_LEFTOVERS` on the same records: **104 of 104 tables pass at 1e-10**
(`equiv_precue_state.csv`; 846,054 rows; largest difference 1.1e-16, in the stage 4 consistency row, every
other table 0). No tolerance was loosened. Layout-only differences, each noted in the csv: reworded step labels
in 6 counts tables (compared on the numbers); the seconds-vs-trials counts' first row (site-trials of every
region) is not recomputed; one table long instead of wide (pivoted); tail parts' summary strings rebuilt from
the new numeric columns (exact string match); `tail_vs_q`'s correlations are rounded to 4 decimals by the old
script before writing (new rounded the same). `reward_history` is no longer a column of `trials` /
`site_trials`: supp computes it (its mediation tables pass).

Two old rules are kept as settings: `event_rule` (an unresponded but rewarded trial — 86 of 143,839, all with
a reward time — is an event at its reward time in m12_impulse, at its go cue in the leftovers cache) and
`me_float32` (the leftovers cache stored ME as float32).

Fix round (2026-12-12): the check found that the committed 104/104 was made minutes before the last commit of
`precue_state.py`. The new side was rerun with the final code (`--only new compare defaults`, 766 s; the old side's
live outputs of 2026-12-11 reused): 104 of 104 pass, largest difference 1.1e-16. The regenerated
`equiv_precue_state.csv` and `equiv_precue_state_defaults.csv` are byte-identical to the committed ones, so git shows
no change in them. `LEGACY_M12` = reward time, float64;
`LEGACY_LEFTOVERS` = go cue, float32.

## Old defaults vs new defaults

`equiv_precue_state_defaults.csv`: 179 headline numbers of the M-12 code (LEGACY runs) beside the new
default. 142 are identical; 37 differ, all from the leftovers rule change (reward time, float64), by at most
1.2e-4:

| Headline | M-12 | New default |
|---|---|---|
| DA held-out R², exponential in seconds | 0.18250 | 0.18262 |
| DA held-out R², exponential in trials | 0.13960 | 0.13960 |
| log RT held-out R², seconds (exp) | 0.09042 | 0.09046 |
| kick scaling, resp_bs fixed + w (gain) | 0.02551 (14/15, p 0.0012) | 0.02551 (14/15, p 0.00085) |
| kick scaling, rpe w only (good-fit sessions) | −0.09109 | −0.09116 |
| DA reward τ, impulse kernel (s) | 6.63 | 6.63 |
| DA pre × log RT r, minus tail + resp + 2-back | −0.0083 | −0.0083 |

New in the default (no old value): ME as a signal in the impulse, streak and tail fits, and all of section 5.

## Notes on the old code (reported, reproduced, not changed)

- `m12_impulse`: the held-out predictions `pred_fir` / `pred_last_only` / `pred_fir_hist` **include the
  within-session trend**, although the comment on the line before says it is left out. Those predictions feed
  the streak comparison and `tail_vs_q`'s "tail". Section 5's held-out tail is the kernel part only (no trend).
- `m12l2_kick_scaling` imported `analysis.rpe_decoding.poor_fit_sessions` (any row flagged, `df_sess_agg.csv`
  skipped); the old module's own `poor_model_fit_sessions` flags the string `"true"`. Two rules for one flag;
  on this asset they give the same 10 sessions (the kick tables pass with stage 4's rule).
- The two M-12 event rules for unresponded rewarded trials and the float32 ME of the leftovers cache (above).
- `m12_tail_vs_q` rounds its correlation table to 4 decimals before writing it.
- The M-12 trial-table check (`m12_trial_table_compare.py`, M-12 vs S-4 per-trial values) and the 3-channel
  fip_19 check (`m12_precue_state_check.py`) are consistency checks of the port, not analyses; they stay in
  `docs/dane_ports/` with their stored csvs and are not rerun here.

## Step reports drawn on

`docs/dane_ports/m12_precue_state.md`, `m12_impulse.md`, `m12_reward_tail.md`, `m12_tail_vs_q.md`,
`m12_leftovers.md`, `m12_leftovers2.md`; stage 4 (`stage4_outcome_coding.md`) for the trial set and model.

## Choices I made

- **The held-out tail as section 5's covariate**, from the impulse model fitted on other sessions of the
  same mouse (5 folds by session). Alternative: a tail fitted within session; it would also absorb the RPE
  dependence it is meant to test. Matters: yes, a within-session fit would overstate the answer.
- **Tail at the response window** = the impulse prediction at the window centre (outcome + 1 s for 0–2 s),
  using only outcomes before the current go cue − 1 s (the start of the pre-cue window; the `events` rule),
  so the current trial's outcome never enters its own tail. Alternative: integrate over the window. Small.
- **"Lags + elapsed"** = R1–R6 plus log seconds since the last response and since the last reward. Collinear with
  RPE for every signal (Q is close to a weighted sum of the lags), so it is shown for comparison, not read as a
  control, for DA, NE and ME alike.
- **Fixed-τ sensitivity** uses one exponential per outcome type (3 regressors) at τ 3, 6.6, 12, 20 s. The
  answer depends on τ (section 6); the free held-out tail is the primary covariate.
- **Rows**: section 5 compares covariate sets on the 110,461 trials (−1.2 %) with every covariate (the first
  trials of a session have no lags R1–R6, and a few rows no held-out tail); the no-covariate fit on all of stage 4's rows is shown beside it.
- **ME** is a fourth region in the impulse, streak and last-outcome tail fits (new default); its pre-cue level
  is `me_pre` on the stored grid (same as S-4's `baseline_precue` to 6e-13).
- **Event rule** for unresponded rewarded trials: reward time (m12_impulse's), not the go cue (the leftovers
  cache's); 86 trials; changes headlines by ≤ 1.2e-4.
- **poor_model_fit**: kept in sections 1–4 (no model latents), dropped in section 5 (stage 4's rule).
- **Sections 1–4 keep M-12's site rule**: ≥ 5 sessions per site without the usable-ME requirement of stages 1 to 4
  (38 sites, NE 12 sites, 132 sessions, 10 mice, against 36, 10, 106 and 9). Alternative: stages 1 to 4's rule; it
  would drop mouse 815334's two PL sites from the NE results and the equivalence with M-12 would no longer hold.
  Likely small for NE, which has no reliable tail.
- **Sections 1–4 keep M-12's trial inclusion** (fip_19's rule: responded, usable outcomes, engaged, RT ≥ 30
  ms, ≥ 50 trials per session × site), not stage 4's set. Alternative: one set throughout; the sections
  replicate M-12 exactly this way.
- **File split**: the fip_19 sections live in `precue_state_supp.py` (reads the main tables). The main file is
  about 3,330 lines, above the ~2,500 guide. The check proposed moving the impulse engine to
  `shared/impulse_tail.py` and the supporting sections (kick scaling, tail parts, licks and ME as events,
  elapsed time, response by previous outcome) to a second supp file. That keeps "supp may not import main",
  but it is not mechanical: those sections run inside the main `run()` on its in-memory records and fold
  kernels, so a second supp file would need its own record loading and run path, and the equivalence script
  (which runs them through `run(LEGACY_*)`) would need a new route. Not done in this round; the engine move
  alone would leave the file near 2,900 lines.
- **Figures**: each panel names its n (mice; trials, or section 5's comparison rows, where they apply).
  `fig4_rt.png`'s titles say what the table says (the tail alone takes two thirds of r).
- **CLI**: `--out-dir` as in the other entry points; `--out` is kept as an alias.
- **One BLAS thread per worker process** (environment variables set at import if not already set), so 4
  workers use 4 cores. Results do not depend on it.
