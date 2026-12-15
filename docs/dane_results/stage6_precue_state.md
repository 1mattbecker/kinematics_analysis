# Stage 6: what sets the level of DA, NE and movement before the go cue?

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
3. **Subtracting the pre-cue level adds a positive RPE slope.** About a quarter of DA's unrewarded change slope
   (+0.28) comes from the baseline (+0.20 with the tails removed); DA's post level minus its tail has a positive
   slope (+0.17, 13/15) where the raw post level has a negative one (−0.25) (section 5).
4. **DA's pre-cue level predicts the next RT** (r −0.126, 0/15 mice positive); the tail alone takes it to −0.042
   (2/15 positive), and tail + response size + reward two back to −0.008 (n.s.) (section 4).

What else could explain it: a slow drift in DA that follows reward rate over minutes acts like the tail's slow part;
part of the tail is DA after licking bouts that follow rewards (licks as events halve the 5–10 s reward kernel).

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
- ME: +0.22 at 5–7 s (14/15), gone by 13 s.
- What else: time since the outcome is not random: long gaps follow slow responding and disengagement,
  which lower DA on their own (section 7, elapsed time, separates them).

## 2. The outcome tail (`fig2_kernels.png`, `fig1b_streaks.png`; primary)

![kernels](figures/stage6/fig2_kernels.png)

The impulse model with free kernels.
- DA: a reward adds +0.43 z at 5 s, decaying with τ ≈ 6.6 s (one exponential fitted to the kernel; median over
  mice, IQR 5.4–9.2), plus a slower part that is still +0.04 at 36 s; two exponentials give 6.0 s and a long
  τ (median 94 s, IQR 20–128 s, poorly bounded). No reward and no response add < 0.1. Held-out R² 0.16
  (median over mice).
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

| unrewarded RPE slope | pre | pre − tail | post (0–2 s) | post − tail | change | change − tails |
|---|---|---|---|---|---|---|
| DA | −0.520 | −0.029 (n.s.) | −0.245 | +0.172 (13/15) | +0.275 (15/15) | +0.201 (13/15) |
| NE | −0.110 | −0.011 | +0.094 | +0.165 | +0.204 | +0.177 |
| ME | −0.205 | −0.000 | +0.004 | +0.158 | +0.209 | +0.158 |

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
  of the change slope came from the baseline. NE and ME change slopes (+0.20, +0.21) are mostly
  post-outcome once the tails are removed (post − tail +0.17, +0.16). Without tail removal ME's post slope is
  0.00, so on the raw levels ME's change slope (+0.21) comes from the pre-cue baseline (−0.205); after tail
  removal it is +0.16, carried by the post level.
- Reward-history weights (`fig5c_history.png`): the DA pre-cue level weighs past rewards +0.23, +0.11, +0.07
  (trials 1–3 back, 15/15); the change (post − pre) weighs them −0.045, −0.055, −0.041. Those negative weights
  are the baseline's, mirrored. With the tails removed, lag 1 goes to +0.006 (n.s.) but lags 2–6 stay negative
  (−0.044, −0.037, …, 1/15 positive): the held-out tail at the window centre does not remove everything.
- NE: the change weighs past rewards −0.10, −0.06, −0.04 (R1–R3) and stays so with the tails removed (−0.08,
  −0.06, −0.04): NE's history weights are post-outcome, not baseline. NE's pre-cue weights are n.s. at
  lags 1 to 5; lag 6 is +0.031 (9/9, p 0.004), small and alone.

![tail removed](figures/stage6/fig5b_tail_removed.png)
![history](figures/stage6/fig5c_history.png)

Advice: report `post` and `pre` beside `change`; for DA use `post − tail` or the tail as a covariate when the
question is value coding after the outcome.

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
