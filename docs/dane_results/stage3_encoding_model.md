# Stage 3. How much of each signal, and of the DA–NE covariance, is task and how much is movement?

_2026-12-12. Entry point `code/dane/analysis/encoding_model.py` (figure script `code/dane/fig/fig_encoding_model.py`),
run with its default settings (`python -m analysis.encoding_model --n-jobs 4`; fix round 2026-12-12: 1,701 s wall
time, 1,684 s inside the run, 4 workers, read records from the cache, CPUs shared with other jobs). Tables and figures: `/root/capsule/scratch/dane/reorg/encoding_model/`. Figures copied to
`docs/dane_results/figures/stage3/`. Equivalence with the old modules: `docs/dane_reorg/equiv_encoding_model.py`,
`equiv_encoding_model.csv`, `encoding_model_old_vs_new.csv`. Branch `remote/dane-c-encoding-model`; fix round on `remote/dane-c-fix-36`
(after the check `docs/dane_reorg/check_stage3.md`)._

The module replaces four old modules: M-3 `task_regression` (variance by block), M-6 `residual_coupling` (DA–NE
covariance and residual r), M-9 `iti_kernel_prediction` steps 1–3 (a movement kernel learned between trials) and
M-14 `movement_effectors` §3 (which movement trace). M-3 and M-6 each built the same design and solved it their own
way; here there is one design and one solver for both.

## What this stage asks, in plain words

Three signals are recorded together at 20 Hz in head-fixed mice doing a foraging task:

- **DA**: dopamine in the lateral nucleus accumbens (latNAcc);
- **NE**: noradrenaline (LC axons) in prelimbic cortex (PL);
- **movement**: motion energy (ME) of face and body from the bottom camera (`floor_sd` scale: SDs above the session's
  floor), plus licks from the lickometer.

Stage 2 showed that DA, NE and movement go up together. This stage asks how much of each signal a linear model can
predict from three blocks of regressors, and how much of the DA–NE covariance those predictions carry:

- **E, task events**: go cue, rewarded outcome, unrewarded outcome. Each event gets its own response shape (a
  "kernel"), one weight per 50 ms lag from −1 to +4 s.
- **L, licks**: each lick (40 ms refractory, each trial's choice lick always kept) gets a kernel, −1 to +4 s.
- **M, movement**: the ME trace itself, lagged from −1 to +4 s. A negative lag lets the signal change before the
  movement ("lead").

One model is fit per session and per fiber (site). The main number is the **cross-validated R²**: the session is cut
into 5 contiguous blocks; each block is predicted from a fit to the other four. "X alone" is the R² of block X by
itself. "X added last" is how much the full model loses when X is taken out. Both are needed because the blocks
overlap in time (a lick bout follows the outcome and moves the face). Sessions are averaged into sites, sites into
mice. Means ± SEM are over mice; p from a Wilcoxon test over mice (with 9–10 mice the smallest p is 0.002–0.004).

Sections are marked **primary** (the question), **sensitivity** (does a choice change the answer) or **supporting**
(nulls and the details behind a primary number).

Two periods are used in sections 5 and 8. The **task period** runs from the go cue to the outcome + 3 s; the
**outcome period** from the outcome to + 2 s. They are not the response windows of stages 4 and 5 (0–2 s after the
choice and its parts). **ME onsets** follow stage 1's rule (z > 2.5 on the z-scored 100 Hz ME, ≥ 30 ms above,
0.5 s refractory).

## Answer in brief

1. **NE is mostly movement.** Cross-validated R²: ME alone 0.40; ME added last 0.24; task events or licks added
   last < 0.01 each (9/9 mice, 111 fits) (section 2).
2. **DA is mostly task.** Events alone 0.40; events added last 0.11, licks 0.044, ME 0.015 (15/15 mice, 392 fits)
   (section 2).
3. **The DA–NE covariance (0.207, 106 sessions, 10 mice) cannot be assigned to task or to movement**: whichever
   enters first takes almost all of it (task events 0.185, ME 0.183; in-sample). After the task model the residual r
   is 0.008 (not detected, n = 10); over 2–10 min the task residuals are anti-correlated (−0.085, 9/10 mice
   negative) (sections 3 and 4).
4. **A movement kernel learned between trials predicts NE in the task period with no offset** (+0.04 to +0.08,
   n.s.); **DA sits 0.3–0.5 z above that prediction in every mouse** (15/15), with every fit set. How well the kernel
   predicts (transfer R²) depends on the fit set (section 5).

What else could explain it: a common driver of the signals and of movement (arousal) looks the same as movement;
a fibre motion artefact that follows body movement would too (no isosbestic channel here).

## Inputs and n at every filter

Data: `DANE_bilateral` (fiber photometry) and `fip_motion_energy_aligned` (ME). Trial table version 2.

**Signal × blocks (site rule):** a site (mouse × fiber) is kept if it has ≥ 5 sessions with usable bottom-camera ME.

| step | sessions | sites | mice | fits |
|---|---|---|---|---|
| session table | 296 | | 15 | |
| usable bottom-camera ME | 258 | 40 candidates | 15 | |
| dropped (< 5 sessions): 809487 PL(R) 1; 809491 latNAcc(L) 2; 815334 PL(L) 4, PL(R) 4 | | −4 | | |
| kept | 258 | 36: PL 10 (9 mice), latNAcc 24 (15), medNAcc 2 (2) | 15 | 557 site × session |
| PL (NE) | 106 | 10 | 9 | 111 |
| latNAcc (DA) | 258 | 24 | 15 | 392 |
| RPE measures only (7 sessions have no model RPE) | 251 | 36 | 15 | 543 |

**DA–NE covariance (pair rule):** same-side latNAcc DA and PL NE in one session, one side per mouse, ≥ 3 sessions.

| step | sessions | mice |
|---|---|---|
| same-side DA + NE pairs (session × side) | 134 | 10 |
| one side per mouse, ≥ 3 sessions | 127 | 10 |
| with usable bottom-camera ME | **106** | 10 |

**Side-camera and effector set:** sessions where bottom camera, side camera and side whisker-pad ROI are all usable
(231 sessions with a usable side camera, 14 mice; 224 with all three), then the site rule: **220 sessions, 13 mice,
31 sites** (5 dropped: 809491 latNAcc(L); 815334 PL(L), PL(R); 818586 PL(L), latNAcc(L)), 470 site × session fits
(PL 7 mice, latNAcc 13 mice).

**Between-trial kernel:** the same 557 site × session fits (258 sessions). The old M-9 fit only the 543 with RPE values
(251 sessions); see "Choices I made". The fit-set comparison (section 5) fits the default and the lead-limited variant
on each of 4 fit sets: 557 fits each, no fit lost.

**ME onsets (section 8; rule above):** 72,379 onsets; 25,046 in the between-trial span, of which 9,737 without a lick or go cue
within −1 to +2 s; 43,848 in the task period, of which 4,005 without a lick within −1 to +2 s.

medNAcc (2 mice) is in every table but not discussed. No session was lost after selection.

**Missing samples.** The 258 sessions hold 22,712,175 samples at 20 Hz (315 h). In the old code (M-3, M-6, M-9) and
here:

- an **empty ME bin** on the photometry grid takes the session's mean ME on the `floor_sd` scale. There are 2,990
  such bins (0.013 % of samples), all at the start of one session (`818580_2025-11-17`, whose ME trace starts
  149.5 s after the photometry grid); no session has an empty bin between its first and last ME sample. 3,070
  samples have a lag that touches one. Stage 2 crops these bins instead (its section "Inputs");
- the **lag edges**: the first 4 s and last 1 s of each session have lags that fall off the grid. Those lag columns are
  set to 0 (= the ME floor, not the mean), and the samples are still fitted and scored. That is 100 samples per
  session, 25,800 in all (0.11 %);
- **signal samples**: none are missing (0 NaN in DA or NE on the stored grid).

So missing data cannot move any number here by more than a fraction of a percent. Counts per session:
`missing_samples.csv`.

## 1. Raw: one session, three blocks (primary)

![example](figures/stage3/example.png)

`example.png`: 30 s of `818586_2026-01-29`, PL (NE). Top: ME. Middle: NE (black) and the full model's prediction
(orange). Bottom: the prediction split into its three blocks.

- At the go cue (2 s) NE rises with a short ME peak; the events part and the ME part both rise.
- Between trials (5–17 s) NE has several peaks of 1–2 z. There are no task events then, and the model follows these
  peaks only through the ME part.
- In the lick bout after the outcome (19–22 s) the ME part is large (~2 z), the events part is small and the lick
  part is negative.

*Else:* this is one session picked for a clear picture (the PL session whose "ME added last" is closest to the median),
not a typical one in every respect.

## 2. Variance by block (primary)

![variance](figures/stage3/variance.png)

`variance.png`; `variance_summary.csv`. Cross-validated R², mean ± SEM over mice:

| block | NE (PL, 9 mice) | DA (latNAcc, 15 mice) |
|---|---|---|
| task events alone | 0.158 ± 0.029 | 0.401 ± 0.022 |
| licks alone | 0.132 ± 0.020 | 0.343 ± 0.014 |
| **ME alone** | **0.397 ± 0.037** | 0.138 ± 0.011 |
| task events added last | 0.009 ± 0.004 | **0.110 ± 0.013** |
| licks added last | 0.008 ± 0.004 | 0.044 ± 0.004 |
| **ME added last** | **0.241 ± 0.028** | 0.015 ± 0.003 |
| licks + ME added last | 0.267 ± 0.028 | 0.069 ± 0.005 |
| all three | 0.425 ± 0.040 | 0.470 ± 0.021 |

Every row is positive in every mouse (9/9, 15/15; p 0.004 and 0.0001).

- **NE is mostly movement.** ME alone predicts 0.40 of NE's variance; the full model 0.42. Taking ME out costs 0.24;
  taking events or licks out costs < 0.01 each. So most of what task events seem to explain in NE (0.16 alone) is also
  explained by the movement that comes with them.
- **DA is mostly task.** Events alone predict 0.40, the full model 0.47. Taking events out costs 0.11; taking ME out
  costs 0.015. Licks add 0.044 beyond events and ME.
- The in-sample R² (the old M-3 measure) is 0.01–0.03 higher for every row (e.g. NE all three 0.440, DA 0.496) and
  gives the same picture (`variance_summary.csv`, rows `R2in:`).

*Else:* a block's unique share depends on what else is in the model. If the task were coded more completely (e.g.
reward size, trial history), some of NE's "ME" share could move to the task. ME is a coarse measure of movement: a
movement it misses but which goes with the task would be credited to the events. A motion artefact of the fibre
(light or tissue movement that tracks body movement) would also be credited to ME, for NE (0.40) and DA (0.14)
alike. These tables have no isosbestic or control channel, so this cannot be tested here.

![kernels](figures/stage3/kernels.png)

**Kernels** (`kernels.png`, mouse means of the full model): NE rises right after the go cue (peak 0.42 z at 0.15 s) and after
the rewarded outcome (0.37 z at 0.5 s); its ME kernel peaks at +0.1 s and is near 0 before the movement; its lick kernel is
negative from 0 to +1.5 s. DA has large go-cue (2.1 z at 0.2 s) and rewarded-outcome (1.6 z at 0.4 s) responses, a dip
after unrewarded outcomes, a lick kernel that rises before the lick (+0.3 z at 0 s) and an ME kernel near zero.

*Else:* licks, ME and outcomes overlap in time, so their kernels share credit. Only their sum is fixed by the data.
The negative NE lick kernel may correct the ME kernel's gain during licking rather than show that licking lowers NE.

## 3. DA–NE covariance: task and movement in both orders (primary)

![covariance](figures/stage3/covariance.png)

`covariance.png`; `covariance_summary.csv`. 106 sessions, 10 mice. DA and NE are z-scored, so their covariance over
the session is their zero-lag r (0.207 ± 0.034, 10/10). This is the value on the 106 pair sessions with usable ME;
stage 2 gives 0.209 on all 127 pair sessions. The covariance of the two predicted traces ("fitted
covariance") is what a block can account for. The covariance terms here, the residual r and the band r of
section 4 come from **in-sample** fits (one fit to the whole session); only the R² of section 2 is
cross-validated. With about 500 columns for about 90,000 samples per session the overfit is small, and the
shifted-ME null (0.0003) bounds it for ME; there is no such null for the task block. Adding blocks one at a time,
in two orders:

| step | task first (E → L → M) | | movement first (M → L → E) | |
|---|---|---|---|---|
| first block | E | 0.185 ± 0.024 (10/10) | M | 0.183 ± 0.027 (10/10) |
| second | L after E | +0.017 ± 0.005 (9/10, p 0.006) | L after M | −0.013 ± 0.009 (2/10, p 0.11) |
| third | M after E + L | **−0.016 ± 0.009 (1/10, p 0.049)** | E after L + M | **+0.016 ± 0.003 (10/10)** |
| all three | | 0.186 ± 0.030 | | 0.186 |
| left over (residual covariance) | | 0.022 | | 0.022 |

With the two-block grouping of M-6 (task = E + L): task first 0.202, ME after task −0.016; ME first 0.183, task after
ME +0.003 (6/10, p 0.63).

- **The order is the result.** Task events alone share 0.185 of the 0.207 covariance; ME alone shares 0.183. Most of
  the DA–NE covariance is shared with both, because the task events and the movement happen at the same time. The data
  cannot say which of the two "explains" it. What they can say is that whichever comes first takes almost all of it.
- **What each adds last is small.** ME added once the task is in is slightly negative (−0.016, 1/10 mice, p
  0.049, at the 0.05 edge); events add +0.016 once
  licks and ME are in. Either way, task plus movement together share 0.186 (90 %) of the covariance, leaving 0.022.
- ME's share is real: ME first is 0.183 against 0.0003 for shifted ME (10/10, every one of the 106 sessions beyond
  all 10 shifts).
- Where ME's share sits: stage 2 (section 3) finds DA unrelated to NE and to ME outside lick bouts (r 0.03 each).
  So the covariance ME shares with DA and NE comes from time inside lick bouts, where task events, licks and
  movement all coincide.

*Else:* "shares variance with" is all a regression can show. A common driver of both signals that also drives
movement (arousal, a motor command) would look the same as movement causing both.

## 4. Residual r and its timescales (primary)

![residual r](figures/stage3/residual_r.png)
![timescales](figures/stage3/timescales.png)

`residual_r.png`, `timescales.png`; `covariance_summary.csv`, `bands.csv`, `xcorr.csv`.

DA–NE r after removing each model's prediction from both signals (10 mice; in-sample fits, see section 3):

| removed | r (mean ± SEM) | mice > 0 | p |
|---|---|---|---|
| nothing (raw) | 0.207 ± 0.034 | 10/10 | 0.002 |
| ME | 0.039 ± 0.018 | 7/10 | 0.084 |
| events | 0.031 ± 0.025 | 7/10 | 0.23 |
| task (events + licks) | **0.008 ± 0.022** | 6/10 | 0.92 |
| licks + ME | 0.067 ± 0.013 | 10/10 | 0.002 |
| task + ME | **0.042 ± 0.014** | 9/10 | 0.004 |

- **Removing the task alone leaves a DA–NE correlation indistinguishable from zero** (0.008 ± 0.022, 6/10,
  p 0.92: not detected, n = 10; a small correlation cannot be excluded). Removing ME alone leaves 0.039.
- **Removing ME as well raises the residual r** to 0.042 (Δr +0.035 ± 0.011, 9/10, p 0.010). The rise splits into
  a covariance part (the numerator: ME's predicted parts covary negatively once the task is in, §3) and a part from
  the smaller residual SDs (the denominator). In the mouse means these are 0.025 and 0.010 (72 % and 28 % of the
  mean change), but the split varies a lot by mouse: the numerator's share runs from 41 % to 221 % (median 93 %;
  one mouse has both parts negative). So "mostly the numerator" holds for the typical mouse; the 72 % is pulled
  down by four mice with small numerators. `supporting.png`, right.

By timescale (band-pass, r against 200 shifts of NE, mean over 10 mice):

| band | raw | task residual | task + ME residual |
|---|---|---|---|
| 2–10 min | 0.069 (5/10, p 0.43) | **−0.085 (1/10, p 0.010)** | −0.090 (1/10, p 0.010) |
| 30 s–2 min | 0.263 (9/10) | −0.033 (3/10, p 0.19) | −0.014 (3/10, p 0.49) |
| 8–30 s | 0.280 (10/10) | 0.022 (6/10, p 0.70) | 0.059 (8/10, p 0.037) |
| 2–8 s | 0.278 (9/10) | 0.025 (7/10, p 0.32) | 0.068 (9/10, p 0.006) |
| 0.5–2 s | 0.126 (10/10) | −0.011 (2/10, p 0.19) | 0.033 (8/10, p 0.020) |

- Raw DA and NE go together at every timescale from 0.5 s to 2 min, not over minutes.
- After the task model, the slow (2–10 min) residuals are **anti-correlated** in 9/10 mice (−0.085): over minutes,
  when NE drifts up DA drifts down. So no shared slow state is seen; the slow residuals move in opposite directions.
- After task + ME, a small positive residual coupling appears at 0.5–30 s (0.03–0.07).

**Why stage 5 finds r ≈ 0.1 beyond task and movement.** The two numbers measure different things. The residual r
here is the zero-lag correlation of the continuous 20 Hz samples after the model is removed, over the whole session.
Most of those samples lie outside outcome windows, so it is dominated by moment-to-moment variance between trials,
and it has a negative slow part. Stage 5 correlates one number per trial, the response size in a window after the
choice, across trials within one outcome. The task model here gives every outcome of a kind the same kernel, so
trial-to-trial differences in response size stay in the residual, but they are a small share of its variance. A
residual r of about 0 over the session and r ≈ 0.1 between response sizes are therefore compatible (stage 5,
"Which coupling this stage is about").

Cross-correlation of the residuals (+ lag = NE later): the task residuals peak at −0.65 s on the mean curve (value
0.025; per-mouse peaks from −0.65 to +0.2 s, 8/10 negative), so what is left after the task has NE slightly before DA.
After task + ME the peak is near 0 (+0.05 s, 0.043). Raw traces peak at +0.1 s (0.215).

*Else:* the slow anti-correlation could be opposite drifts (photobleaching, engagement over the session) rather than
coupling; it is 2–3 cycles per session in the 2–10 min band. The small positive coupling after task + ME could come
from an imperfect ME model (a nonlinear movement response left in both residuals). A fibre motion artefact that
tracks body movement would load on ME in both fibres at once and add to the raw DA–NE r; removing ME would then
remove an artefact, not shared movement. Without an isosbestic channel these tables cannot tell the two apart.

## 5. Between-trial movement kernel: can movement learned outside the task predict the task period? (primary)

![between-trial kernel](figures/stage3/between_trial_kernel.png)
![kernel R2](figures/stage3/kernel_r2.png)
![kernel fit sets](figures/stage3/kernel_fit_sets.png)

`between_trial_kernel.png`, `kernel_r2.png`, `kernel_fit_sets.png`; `kernel_summary.csv`, `kernel_shapes.csv`,
`kernel_fit_sets.csv`, `sensitivity.csv`.

The continuous model fits movement and task together, so the split between them is set by the model. A stricter test:
learn the movement → signal kernel **between trials only**, with ME and lick rate as regressors (12 raised cosines
each, lags −1.35 to +3.35 s), then predict the signal in the **task period** (go cue → outcome + 3 s) and the
**outcome period** (outcome → + 2 s). "Offset" = observed − predicted mean in the period (z). Variant `me_lick_iti`;
557 site × session fits (258 sessions; NE 9 mice, DA 15 mice).

**Two fit sets.** The default fit set (M-9's) is outcome + 3 s → next go cue − 0.5 s, licks kept (about 43 min per
session: mouse means 42.3 NE, 43.7 DA). Its *targets* are never in a trial, but the kernel reads ME and licks from
t − 3.35 s to t + 1.35 s. So for targets in the first 3.35 s of the fit set the inputs lie in the outcome period, and
for the last 0.85 s they lie in the next go-cue period. The **clean** fit set (`Settings(kernel_fit_set="clean")`)
starts 6.4 s after the outcome and ends 1.4 s before the next go cue, so no lag of any target reaches a trial
(13.6 / 15.5 min per session). Two checks sit between them: a 4.5 s gap after the outcome (`gap_4.5`, 30 / 32 min),
and the default's samples in a random 35 % of 60 s chunks (`less_data`, 15.4 / 15.6 min, about the clean set's
amount). Every fit set is scored on the same task and outcome samples.

| between-trial kernel (`me_lick_iti`), mouse mean ± SEM (median) | NE default | NE clean | DA default | DA clean |
|---|---|---|---|---|
| held-out R² between trials | 0.342 ± 0.034 (0.35) | 0.312 ± 0.031 (0.29) | 0.109 ± 0.010 (0.11) | 0.053 ± 0.022 (0.05) |
| **R² in the task period** | **0.384 ± 0.040** (0.39), 9/9 | 0.192 ± 0.103 (0.32), 7/9, p 0.16 | **0.127 ± 0.025** (0.12), 13/15 | 0.018 ± 0.036 (0.06), 11/15, p 0.25 |
| R² in the outcome period | 0.325 ± 0.041 (0.36), 9/9 | 0.078 ± 0.156 (0.28), 6/9, p 0.25 | 0.116 ± 0.029 (0.12), 11/15 | 0.010 ± 0.042 (0.08), 10/15, p 0.39 |
| **offset in the task period** | +0.04 (5/9, p 0.50) | +0.05 (6/9, p 0.16) | **+0.32** (15/15) | **+0.39** (15/15) |
| **offset in the outcome period** | +0.07 (6/9, p 0.25) | +0.08 (6/9, p 0.16) | **+0.44** (15/15) | **+0.52** (15/15) |
| reference: a kernel fit on the outcome period itself | 0.416 | | 0.536 | |

The two checks (mouse means; `kernel_fit_sets.csv`):

| outcome / task R² | NE | DA |
|---|---|---|
| default | 0.325 / 0.384 | 0.116 / 0.127 |
| gap 4.5 s | 0.275 / 0.346 | 0.060 / 0.070 |
| less data (35 % of chunks) | 0.294 / 0.362 | 0.069 / 0.084 |
| clean | 0.078 / 0.192 | 0.010 / 0.018 |

- **What holds in both fit sets.** DA is 0.3 to 0.5 z above the movement prediction in the task and outcome periods
  in every mouse (15/15 in each fit set and each check; clean +0.39 and +0.52). NE's offset stays near zero (+0.04
  to +0.08, never significant). Movement learned between trials predicts NE's level in the task; it under-predicts
  DA's.
- **What depends on the fit set: the transfer R², DA's most of all.** With the clean set the mean transfer R² falls
  from 0.33 / 0.38 to 0.08 / 0.19 (NE, outcome / task) and from 0.12 / 0.13 to 0.01 / 0.02 (DA). The means hide two
  different patterns:
  - In the median mouse the fall is modest (NE outcome 0.36 → 0.28, DA 0.12 → 0.08). In 6 of 9 NE mice the clean
    transfer R² is within 0.08 of the default. The mean falls because the clean kernel fails badly in a few mice
    (one NE mouse −1.05; three NE mice and five DA mice below zero).
  - Less data alone costs NE 0.03 (outcome) and DA 0.05: for DA, about half of the mean fall and nearly all of the
    median fall (DA clean median 0.076, less data 0.080). For NE, the data amount explains little of the mean fall.
- So the old wording "a kernel that never saw a trial predicts NE in the task period as well as between trials" is
  true of the default's targets, not its inputs. With inputs also kept out of trials, NE's transfer holds in most mice
  and fails in a few; DA's transfer is near zero on average and small in the median mouse.

The check cannot separate two readings of the fall:
1. **Leakage of trial-adjacent movement.** In the default set the first seconds after the outcome + 3 s still carry
   the late part of the outcome response and the movement that followed the outcome (licks, face movement). A kernel fit
   there can learn "signal follows outcome-period movement" and then transfer partly because it learned part of
   the outcome response.
2. **The clean set holds different time.** It is far from trials and has a third of the data. Its ME is barely
   smaller than the default's (mean 0.70 vs 0.74 SD above the floor for NE sites, 95th percentile 2.43 vs 2.52; the
   task period: 1.48 and 3.08), and its lick bins are as rare (1.1 % vs 1.3 %). So it is not mainly the movement
   range. But the relation between movement and signal right after a trial may be the one that also holds in the
   trial (same arousal, same engagement), and a kernel learned far from trials may simply describe another state.

Bounds (`kernel_r2.png`, default fit set): fitting ME alone on lick-free between-trial samples (the old step 1–2
choice, `me_lickfree`) gives NE outcome R² 0.208 and offset −0.28 (it over-predicts NE), DA −0.24 and +0.64. Fitting
on every sample except the outcome period (`me_lick_nonout`, which sees the cue → choice licks) gives NE 0.356,
offset 0.00; DA 0.276, +0.29.

*Else:* the between-trial period differs from the task period in more than task (licks there are rarer, 1.3 to 1.6 %
of fit-set bins against 10 % in the task period; movements are smaller, mean ME 0.7 to 0.8 against 1.5). A kernel
that is right between trials can be wrong for the large movements of a trial. DA's offset could be a nonlinear
movement response that a linear kernel learned on small movements cannot extrapolate.

## 6. Do long kernel leads absorb anticipatory signal? (sensitivity; answers the open question)

The default kernels allow the signal to change before the movement: up to 1 s (continuous model) or 1.35 s (the
between-trial cosine basis). With long leads, a kernel can pick up a signal that rises *in anticipation of* a
movement or an outcome and credit it to movement. The test: limit leads to 0.15 s (continuous: drop lags before
−0.15 s from the L and M blocks; between trials: a cosine basis starting at −0.15 s, `me_lick_iti_lead`) and compare.
`sensitivity.png`, `between_trial_kernel.png` (dashed lines), `kernel_fit_sets.png` (right); `sensitivity.csv`.

| measure | default (long leads) | leads ≤ 0.15 s | difference | mice higher with short leads |
|---|---|---|---|---|
| NE, ME added last (continuous) | 0.2407 | 0.2414 | +0.0007 (p 0.43) | 5/9 |
| NE, licks + ME added last | 0.2666 | 0.2660 | −0.0006 (p 0.03) | 2/9 |
| DA, ME added last | 0.0145 | 0.0139 | −0.0007 (p 0.30) | 7/15 |
| **DA, licks + ME added last** | 0.0691 | 0.0603 | **−0.0089 (p 0.0001)** | 0/15 |
| DA–NE covariance shared with ME, ME first | 0.1829 | 0.1821 | −0.0008 (p 0.49) | 4/10 |
| DA–NE covariance, ME after task | −0.0161 | −0.0176 | −0.0015 (p 0.04) | 2/10 |
| variance of the long-lead part over that of the lick + ME part | NE 1.3 %, DA 21 % | | | |
| NE between trials: held-out R² | 0.342 | 0.332 | −0.010 (p 0.004) | 0/9 |
| NE between trials: outcome R² | 0.325 | 0.322 | −0.003 (p 0.13) | 1/9 |
| NE between trials: task R² | 0.384 | 0.372 | −0.012 (p 0.13) | 1/9 |
| **DA between trials: held-out R²** | 0.109 | 0.082 | **−0.027 (p 0.0001)** | 0/15 |
| **DA between trials: outcome R²** | 0.116 | **−0.087** | **−0.203 (p 0.0001)** | 0/15 |
| **DA between trials: task R²** | 0.127 | **−0.063** | **−0.190 (p 0.0001)** | 0/15 |
| DA between trials: outcome offset | +0.44 | +0.55 | +0.11 | 15/15 |

The "variance" row is the variance of the fitted part from lick and ME lags before −0.15 s divided by the variance
of the whole lick + ME fitted part (full model). It is a variance ratio, not a share: the two parts covary, so the
ratios of the parts do not add to 1.

**Does the lead result hold in the clean fit set?** Yes, for DA (`sensitivity.csv`, rows "clean fit set"):

| DA between trials, clean fit set | long leads | leads ≤ 0.15 s | difference |
|---|---|---|---|
| outcome R² | 0.010 | −0.194 | −0.204 (0/15, p 0.0001) |
| task R² | 0.018 | −0.167 | −0.185 (1/15, p 0.0001) |
| outcome offset | +0.52 | +0.64 | +0.12 (15/15) |
| mean lick-kernel weight at lags −1.0 to −0.5 s (z per lick/s) | 0.0028 (14/15 > 0) | | default fit set: 0.0026 (15/15) |

The DA lick kernel's lead (−1.0 to −0.5 s) is the same in every fit set (0.0025 to 0.0028), so the fit set's edges
do not make it. For NE the clean set reverses the small default difference: short leads transfer better (outcome
0.198 vs 0.078, 7/9, p 0.03), because the long-lead clean kernel fails in a few mice (medians 0.28 and 0.28).
NE's lead-weight is near zero in every set.

**Answer.**

- **NE: no.** Its kernels have almost no weight before the movement (the long-lead part's variance is 1.3 % of the
  lick + ME part's), and every NE number of the default fit set moves by ≤ 0.012.
- **Continuous model: barely.** With the task events in the model, long ME leads add nothing for either signal and do
  not change the covariance split. Long *lick* leads add 0.009 to DA's R² (15/15).
- **DA between trials: yes, in both fit sets.** In the default set the long-lead part's variance is a fifth (21 %) of
  the lick + ME part's. The lick-rate kernel rises from about −1.3 s and reaches 0.006 z per lick/s at −0.3 s; with
  short leads it starts at −0.15 s. Without the leads the between-trial kernel predicts nothing in the task or outcome
  period (R² −0.06 and −0.09 in the default set, −0.17 and −0.19 in the clean set), and the outcome offset grows by
  0.11 to 0.12 z. Whatever DA transfer there is rests on the lead weights. The leads also help DA *between trials*
  (held-out 0.109 vs 0.082), so they are not fitting noise.
- **The lead is a regression result, not a timing.** It says that DA is higher in the second before licks than a
  kernel with leads ≤ 0.15 s can explain. It does not say that DA rises first. At least four readings fit:
  (a) a slow state (arousal, engagement, expectation of the cue) that raises DA and the chance of licking together;
  (b) lick-bout autocorrelation: a lick at t + 1 s in a bout is predicted by licks at t, and DA responds to those,
  so a lead weight can stand for the response to the previous licks (the 0.1 s smoothing of the rate does not
  remove this); (c) motor preparation; (d) anticipation of reward from the spout; (e) recency of reward: DA stays
  high for seconds after a reward (stage 6's outcome tail), and licks between trials often come in that time, while
  DA is still high from the last reward (stage 6, section 7: licks as events halve DA's 5–10 s reward kernel). These tables cannot tell them apart.

*Else:* the DA lick kernel also has a second rise at +2.5 to +3.3 s (0.002 z per lick/s, default and clean set, NE
none; from the check's `check_s3_edge_bump.py`). It is not the 3 s gap of the default fit set either; it may be the
slow end of the lick-bout response.

## 7. Other sensitivity checks

![sensitivity](figures/stage3/sensitivity.png)

`sensitivity.png`; `sensitivity.csv`.

| choice | NE (9 mice) | DA (15 mice) |
|---|---|---|
| task model events instead of events + licks: task R² | 0.158 vs 0.184 (0/9 higher) | 0.401 vs 0.455 (0/15) |
| … ME added to it | 0.258 vs 0.241 (7/9 higher, p 0.03) | 0.026 vs 0.015 (14/15, p 0.0003) |
| task model events + RPE: ME added | 0.258 (7/9, p 0.055) | 0.025 (14/15) |
| ME lags −1…+2 s instead of −1…+4 s: ME added last | 0.240 vs 0.241 (0/9, p 0.004) | 0.0143 vs 0.0145 (p 0.25) |
| side camera instead of bottom, side set: ME alone | 0.378 vs 0.367 (7 mice, 5/7, p 0.30) | **0.111 vs 0.137** (13 mice, 1/13, p 0.001) |
| … ME added last | 0.223 vs 0.221 (p 0.58) | 0.015 vs 0.016 (p 0.07) |
| side camera, between-trial kernel: outcome R² | 0.329 vs 0.309 (p 1.0) | 0.092 vs 0.109 (2/13, p 0.001) |
| DA–NE residual r after task + ME, lags −1…+2 s | 0.041 vs 0.042 (1/10, p 0.03) | |

- Without a lick block, ME takes over part of the lick response (DA: ME added doubles from 0.015 to 0.026).
- The ME lag span and the camera change nothing that matters. The side camera tracks DA a little less well than the
  bottom camera (which sees the jaw and tongue).

*Else:* differences of 0.001 reach p < 0.05 because they are consistent across mice, not because they are large.

## 8. Supporting findings

![supporting](figures/stage3/supporting.png)
![ITI onsets](figures/stage3/iti_onsets.png)
![effectors](figures/stage3/effectors.png)

**ME against shifted ME** (10 circular shifts ≥ 60 s): ME added last is 0.241 (NE) and 0.0145 (DA) against a null of
−0.0015 and −0.0010; above null in 9/9 and 15/15 mice.

**RPE.** Adding trial-wise RPE regressors (rewarded and unrewarded outcome × RPE) to events, against 10 shuffles of RPE
across trials:

| | NE (PL) | DA (latNAcc) |
|---|---|---|
| RPE added (CV R²) | −0.0001 (3/9, p 0.82) | 0.0052 (13/15, p 0.002) |
| RPE added vs shuffled | 0.0023 (9/9, p 0.004) | 0.0074 (15/15) |
| RPE added with ME, vs shuffled | 0.0012 (7/9, p 0.02) | 0.0067 (15/15) |

- RPE explains < 1 % of either signal's variance at 20 Hz. For NE the cross-validated gain is zero; it beats the
  shuffles only because shuffled RPE makes the fit worse. ME halves NE's RPE gain and barely changes DA's.

*Else:* a continuous-time R² is dominated by the large event responses and movement; trial-wise RPE coding is better
measured on trial responses (stages 4 and 5).

**ME onsets in and out of the task** (`iti_onsets.png`): 72,379 ME onsets in the 258 sessions. 25,046 lie in the
between-trial span; the 9,737 used here are those with **no lick and no go cue within −1 to +2 s**, so they are
lick-free by construction. 43,848 lie in the task period, and most of those are followed by licks. To compare like
with like, the task-period onsets with no lick within −1 to +2 s are a third group: 4,005 onsets (245 sessions, 15
mice; the go cue may be near).
- NE rises about 1.2 z around all three groups, with the same shape.
- DA rises 0.8 z around task onsets (peak at 0 s), barely moves around between-trial onsets (≤ 0.25 z: a dip at
  +0.3 s, then a slow rise) and also barely moves around lick-free task onsets (no rise at the onset; a slow rise
  of about 0.3 z over the next second, from a level that is still falling after earlier licks).
- So lick-free movement goes with little DA both in and out of the task. The DA rise around task onsets goes with
  the licks that follow them, as the variance section and the effectors (licking carries DA's movement prediction)
  say. It is not a task-versus-ITI difference.

*Else:* the lick-free task onsets are a selected minority (9 % of task onsets), mostly late after the outcome when
licking has stopped; they need not stand for task movement in general.

**Licking between trials** (`iti_licks_mice.csv`): 224,173 licks (22 % of all) fall between trials; 19.9 per minute,
in short bouts; only 1.7 % of 50 ms bins hold a lick. Per mouse 5–46 licks per minute (6–48 % of its licks).

**Which movement** (M-14 §3, effector set, `effectors.png`; cross-validated R², lick rate + whisker pad + side frame +
bottom frame, each with lags −1…+2 s):

| | NE (PL, 7 mice) | DA (latNAcc, 13 mice) |
|---|---|---|
| all four | 0.394 | 0.378 |
| lick rate alone | 0.125 | 0.339 |
| whisker pad / side frame / bottom frame alone | 0.353 / 0.376 / 0.366 | 0.095 / 0.110 / 0.135 |
| unique: lick rate | 0.008 (7/7) | **0.169** (13/13) |
| unique: whisker pad | 0.001 (4/7, p 0.22) | 0.011 (13/13) |
| unique: side frame | 0.012 (7/7) | 0.010 (13/13) |
| unique: bottom frame | 0.006 (7/7) | 0.006 (12/13) |

- NE is predicted equally well by any camera trace and no one of them is needed (each unique share ≤ 0.012). DA's
  movement prediction is licking (0.17 unique); the cameras add ~0.01 each.

*Else:* the three camera traces are highly correlated with each other, so their unique shares are small by
construction; the whisker pad is a small ROI with more noise.

## Equivalence with the old code

`docs/dane_reorg/equiv_encoding_model.csv` (92 comparisons, 92 pass at 1e-10; largest difference 6.9e-12). With the old modules' choices (`LEGACY_M3`, `LEGACY_M6`,
`LEGACY_M9`, `LEGACY_M14`) the new module reproduces every old number to ≤ 7e-12:

- **Part A, against the stored outputs** of `/root/capsule/scratch/dane/{task_regression, residual_coupling, m9, m14}/`
  (all made after trial table version 2): M-3 sessions, numbers and kernels (557 fits; kernels 106,236 values, max
  2.5e-12); M-6 residual r, R², bands, covariance terms, both orders, nulls, Δr split (106 sessions; max 6.9e-12, from
  the band-pass filter); M-9 steps 1–3 fits, kernels, ITI and onset counts (557 / 543 / 458 fits; max 1.2e-13); M-14
  §3 (470 fits, 1e-16).
- **Part B, against the old code run now** on 4 sessions (fixed seeds): M-3 (32,688 kernel values, 6.9e-12), M-6,
  M-9 steps 1–3 and M-14 §3; all ≤ 7e-12.
- One row needed a fix in the check, not in the module: the M-9 step-3 summary compared tables with different row sets
  (the new summary has extra measures `r2_task`, `r2_task_shape`, `offset_task` and extra variants). The check now
  compares only the old rows.

Nothing is above 1e-10.

Fix round (2026-12-12): the new fit-set comparison and the lick-free task onsets are switched off in every `LEGACY_*`
setting, so the old paths are unchanged. Rerun after the code change: part A for M-9 (the kernel code that changed,
whole asset against the stored outputs), parts B, B9 and B14 (old code live on 4 sessions) and part C. All pass; 9
M-9 step-3 "run now" rows that the committed csv lacked are now in it (92 rows in all; the csv's duplicated rows from
running B9 and B14 twice were dropped, their values identical). Parts A for M-3, M-6 and M-14 were not rerun: their
code paths did not change, and the default run's variance, covariance and effector tables equal the check's rerun
to 0.

## Old default vs new default (headline numbers)

`docs/dane_reorg/encoding_model_old_vs_new.csv`. The new defaults differ from the old ones in: cross-validated instead
of in-sample R² (M-3, M-6); a 40 ms lick refractory with the choice lick kept (M-3, M-6, M-14); ME lags −1…+4 s and
the session grid for the covariance (M-6 used −1…+2 s and the pair grid); all sessions for the kernel (M-9: only
those with RPE); new random draws per session.

| measure | signal | old | new |
|---|---|---|---|
| ME alone (R²) | NE | 0.404 | 0.397 |
| events + licks | NE | 0.200 | 0.184 |
| events + licks + ME | NE | 0.440 | 0.425 |
| ME added to events + licks | NE | 0.240 | 0.241 |
| RPE added vs null | NE | 0.0037 (9/9) | 0.0023 (9/9) |
| RPE added with ME vs null | NE | 0.0022 (9/9) | 0.0012 (7/9, p 0.02) |
| ME alone | DA | 0.149 | 0.138 |
| events + licks | DA | 0.477 | 0.455 |
| events + licks + ME | DA | 0.495 | 0.470 |
| ME added to events + licks | DA | 0.0176 | 0.0145 |
| RPE added vs null | DA | 0.0121 | 0.0074 |
| DA–NE r: raw / − ME / − task / − task − ME | | 0.207 / 0.037 / 0.008 / 0.041 | 0.207 / 0.039 / 0.008 / 0.042 |
| covariance: task first / ME after task | | 0.202 / −0.0157 | 0.202 / −0.0161 |
| covariance: ME first / task after ME | | 0.184 / 0.0018 | 0.183 / 0.0027 |
| Δr (− task → − task − ME): total / numerator / denominator | | 0.034 / 0.024 / 0.009 | 0.035 / 0.025 / 0.010 |
| task-residual r, 2–10 min | | −0.086 (2/10) | −0.085 (1/10) |
| between-trial kernel, outcome R² | NE | 0.325 | 0.325 |
| between-trial kernel, outcome offset | NE | +0.068 | +0.068 |
| between-trial kernel, outcome R² | DA | 0.117 (12/15) | 0.116 (11/15) |
| between-trial kernel, outcome offset | DA | +0.435 | +0.438 |
| effectors: unique lick / all four | DA | 0.164 / 0.373 | 0.169 / 0.378 |
| effectors: side alone / unique side | NE | 0.376 / 0.012 | 0.376 / 0.012 |

No conclusion changes. Cross-validation lowers R² by 0.01–0.025 and the RPE gains by about 40 % (in-sample R² rewards
extra regressors); the refractory lick rule raises DA's unique lick share slightly.

## Step reports this draws on

`docs/dane_ports/m3_task_regression.md`, `m6_residual_coupling.md`, `m9_iti_kernel_raw.md`, `m9_iti_kernel_step2.md`,
`m9_iti_kernel_step3.md`, `m14_effectors_raw.md`; stage 2 `docs/dane_results/stage2_signal_relations.md`.

## Choices I made

- **Cross-validated R² as the default** (5 contiguous blocks). In the continuous model the SST is taken around
  the training mean of each fold; in the between-trial kernel (`shared/movement_kernel.cv_r2`) it is taken around
  the mean of the pooled held-out samples. Alternative: in-sample (old M-3, M-6). It lowers every R² by 0.01–0.03
  and the RPE gains by about 40 %; no conclusion changes. Both are in the tables.
- **Covariance terms, residual r and band r are in-sample** (one fit to the whole session), as in M-6; only the
  R² are cross-validated. Alternative: residuals from held-out folds. With about 500 columns for 90,000 samples
  the overfit is small, and the shifted-ME null bounds it for ME, but no null bounds it for the task block.
  Likely small; not tested.
- **One design for variance and covariance** (lags −1…+4 s for E, L and M; ridge 1e-3; session grid). M-6 used ME lags
  −1…+2 s and the pair grid. The −1…+2 s span is kept as a sensitivity row (changes ≤ 0.001).
- **Lick rule**: 40 ms refractory, each trial's choice lick always kept (trial table v2), for the L block, the kernel
  and the effectors. Old M-3/M-6/M-14 used all lickometer events. Small effect (DA unique lick 0.164 → 0.169).
- **Between-trial fit set: the default stays M-9's** (outcome + 3 s → next go cue − 0.5 s); the clean set
  (outcome + 6.4 s → next go cue − 1.4 s) is reported beside it in every section 5 and 6 row, with a 4.5 s gap and a
  less-data control (`Settings.kernel_fit_set`, `kernel_fit_set_checks`). Why not switch: the clean set is not
  clearly the better design. It removes the trial-adjacent inputs, but it also removes the time whose state is
  nearest the task, has a third of the data, and its fall in transfer R² comes from a few mice (median NE 0.36 →
  0.28, DA 0.12 → 0.08); for DA about half of the mean fall is data amount. The findings that hold in both (DA
  offset 15/15, NE offset ≈ 0, DA lick lead weight) are the ones the text leans on; the transfer R² is reported as
  fit-set dependent. Alternative: the clean set as default; it would lower the transfer R² (above) and change no
  offset. No LEGACY setting changes (the old modules had no fit-set comparison; `LEGACY_*` switch it off).
- **Less-data control**: the default's samples in a random 35 % of 60 s chunks, one draw per session
  (`default_rng([seed, crc32(session), 100])`). A different draw from the check's (NE 0.294 vs 0.282, DA 0.069 vs
  0.060, outcome R²). Small.
- **Lick-free task onsets** (section 8): task-period onsets with no lick in −1 to +2 s; the go cue is allowed near
  (the task period starts at it). Alternative: also no go cue; it would leave fewer onsets, mostly after the outcome.
- **Between-trial kernel on all 557 fits** (258 sessions). M-9 steps 2–3 fit only the 543 with RPE values, because its
  RPE part needed them; the kernel does not. Old and new numbers differ by ≤ 0.003.
- **Covariance orders**: three blocks in both orders (E → L → M and M → L → E) plus M-6's two-block orders. Alternative:
  a symmetric (Shapley) split. I kept the orders because the order dependence is the finding.
- **Lead limit 0.15 s** for the lead check (the "about 0.15 s" of the question; it keeps the fast rise of NE and DA
  that starts just before ME onset). I did not scan other limits; 0 s or 0.3 s could move the DA between-trial numbers.
  The lead weight is summarised as the mean lick-kernel weight at lags −1.0 to −0.5 s (the check's range).
- **Random draws per session** (`default_rng([seed, crc32(session), stream])`), so a session's nulls do not depend on
  which other sessions run. The old modules drew from one generator in a fixed order; `LEGACY_*` reproduces those.
  Null values change by draws only (≤ 1e-3).
- **Missing ME bins** filled with the session mean, **lag edges** zero-padded and kept (as the old code). 0.12 % of
  samples; dropping them instead would not change any number visibly.
- **medNAcc** in the tables, not discussed (2 mice).
- **Figures**: DA blue, NE vermillion (`shared/style.py`), ME dark grey; task events light blue, licks green. In
  `kernel_r2.png` and `kernel_fit_sets.png` the periods are greys with marker shapes (held out between trials:
  black circle; task period: grey square; outcome period: light grey triangle), so no period colour reuses DA blue
  or NE vermillion. `sensitivity.png` draws mean ± SEM over mice of each difference, with mice higher and p at
  the right of each row.
- **CLI**: `--kernel-fit-set` picks the between-trial fit set (`default`, `gap_4.5`, `less_data`, `clean`).
