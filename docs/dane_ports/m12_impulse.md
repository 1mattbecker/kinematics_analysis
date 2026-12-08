# M-12 streaks, step 2: impulse response of the pre-cue level, and linear summation over outcomes

Script: `docs/dane_ports/m12_impulse.py`. Outputs: `scratch/dane/m12/impulse/` (CSVs, `fig1_kernels` … `fig5_cv`).
Asked by Matt 2026-12-08: do the outcome responses sum linearly over trials according to the time between them,
does that explain Rachel and Kenta's monotonic pre-cue level by consecutive outcomes (step 1,
`m12_streaks.md`), and what are the time constant and shape of the "impulse response" to reward vs no reward?

## Question and answer in one paragraph

Each outcome leaves a tail on the pre-cue level. If those tails add up (linear superposition), a run of rewards
piles tails on top of each other, and the level climbs with the run length because each new reward arrives
before the last one's tail has gone. In lateral NAc DA that is what happens, almost entirely: the summed
tails, fitted on other sessions, predict Rachel's streak curve with a slope of 1.01 and r 0.99 per mouse, while
the last outcome alone predicts a flat curve beyond ±1. The impulse response to a reward is +0.43 z at 5 s and
halves in about 5 s (one-exponential τ 6.6 s, mouse IQR 5.4–9.2; it is gone by ~60 s); to an unrewarded outcome
it is small (+0.07 z at 5 s, τ ~2.4 s). The one clear departure from linearity: a reward that follows a reward
leaves a larger tail than one that follows a non-reward (+0.08 z over 5–12.5 s, 15/15 mice). NE in PL has no
tail of this kind.

## Data and n

| step | n |
|---|---|
| site-trials in `site_trials.parquet` (M-12) | 320,656 |
| in the three regions, with a pre-cue level | 318,516 |
| matched to the asset's `df_trials` | 318,516 (none lost) |
| DA lateral NAc: site-trials / site-sessions / mice | 217,203 / 454 / 15 |
| NE PL | 69,941 / 142 / 10 |
| DA medial NAc | 31,372 / 62 / 2 |

All trials with a pre-cue level are used (no engagement or RT filter): the model needs every outcome, including
no-response trials, as an event. The trial itself still enters as a row whatever its own outcome.

## Model and its assumptions

`pre_i = b_site-session + c_site-session · trial_i + Σ_past events e  h_type(e)(T_i − t_e) + noise`

- `pre_i`: M-12's pre-cue level, mean z over −1…0 s before go cue i, not detrended.
- `T_i` = go cue − 0.5 s (centre of the window). Events: every earlier trial's outcome that happened before go
  cue − 1 s and within 300 s. `R` rewarded (earned or extra reward), at the outcome time; `U` responded, not
  rewarded, at the outcome time; `N` no response, at that trial's go cue.
- `h_type(lag)`: the impulse response. Estimated as
  - **free shape** (`fir`): piecewise linear between knots at 5, 6, 7, 8.5, 10, 12.5, 15, 20, 27, 36, 50, 70,
    100, 140, 200, 300 s. The most recent outcome is 4.5–651 s back (median 7.4 s); the 11% of lags between
    4.5 and 5 s are counted at the 5 s knot, so nothing is said about the shape before 5 s.
  - **one exponential** (`exp1`): `a_type · exp(−lag/τ)`, τ shared by the three types, grid 1–600 s.
  - **two exponentials** (`exp2`): fast τ1 (1–20 s) and slow τ2 (20–600 s), shared by types, amplitudes per type.
  - **last outcome only** (`last_only`): the free shape, but only the most recent event counts. This is the null
    for summation.
  - **history split** (`fir_hist`): the free shape with R and U each split by the outcome before them
    (R after R, R after not-R, U after R, U after not-R, N). Linear summation predicts the split kernels equal.
- Per mouse, all site-sessions of that mouse in one region pooled; site-session intercepts and trends removed by
  within-site-session demeaning. Least squares with a tiny per-column ridge (1e-4 of each column's sum of
  squares) for numerical stability; results match the unpenalized fit.

Assumptions this makes, and how each is checked:

1. **Linear superposition**: the tails add, independent of what came before. Checked by (a) summed vs
   last-only held-out fit, (b) held-out prediction of the streak curve, which the model was not fitted to,
   (c) the history split.
2. **Time-invariance**: one kernel per type for the whole session. The trend term absorbs slow drift; not
   otherwise tested (a session-half split would).
3. **The event is the outcome time**. Lick bouts, movement and the next trial's anticipation are not in the
   model; whatever follows the outcome at a fixed delay is folded into `h`.
4. **Same kernel across a mouse's sites and sessions**. Per-mouse fits; spread across mice shown.

## Validity of the model

**Held-out fit** (5-fold cross-validation by session within mouse; R² of the within-site-session level;
median over mice; fig5):

| model | DA lateral NAc (15) | NE PL (10) | DA medial NAc (2) |
|---|---|---|---|
| trend only | 0.020 | 0.000 | 0.009 |
| last outcome only | 0.122 | 0.002 | 0.029 |
| one exponential, summed | 0.163 | 0.007 | 0.066 |
| two exponentials, summed | 0.167 | 0.011 | 0.071 |
| free shape, summed | 0.160 | 0.010 | 0.073 |
| free shape by history | 0.156 | 0.008 | 0.073 |

In lateral NAc, summing beats the last outcome alone in 15/15 mice (p 1e-4). The one- and two-exponential
forms do as well as the free shape held out (two exponentials vs free shape: 5/15 mice favour the free shape,
p 0.64), so the kernel is close to exponential. The history split costs held-out R² (more parameters) despite the
significant difference below, so the departure is small in variance terms.

**Held-out prediction of Rachel's streak curve** (fig3). Rachel's `num_reward_past` of the previous trial
(step 1), −6…+6; observed mean level per streak value per mouse vs the held-out model prediction for the same
trials. Per-mouse regression of observed on predicted, median over mice:

| model | DA lateral NAc slope / r | NE PL | DA medial NAc |
|---|---|---|---|
| free shape, summed | 1.007 / 0.987 | 1.074 / 0.744 | 0.997 / 0.986 |
| two exponentials, summed | 1.002 / 0.986 | 0.880 / 0.551 | 0.972 / 0.986 |
| last outcome only | 1.310 / 0.927 | 0.933 / 0.542 | — |

Lateral NAc, mean over 15 mice (z):

| streak | −6 | −5 | −4 | −3 | −2 | −1 | +1 | +2 | +3 | +4 | +5 | +6 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| observed | −0.172 | −0.179 | −0.170 | −0.154 | −0.121 | −0.056 | 0.059 | 0.160 | 0.228 | 0.262 | 0.315 | 0.300 |
| summed (free shape) | −0.216 | −0.206 | −0.187 | −0.160 | −0.116 | −0.038 | 0.090 | 0.169 | 0.210 | 0.237 | 0.257 | 0.271 |
| last outcome only | −0.118 | −0.125 | −0.118 | −0.117 | −0.118 | −0.117 | 0.155 | 0.150 | 0.148 | 0.145 | 0.148 | 0.148 |
| summed, by history | −0.193 | −0.184 | −0.172 | −0.149 | −0.113 | −0.052 | 0.055 | 0.178 | 0.231 | 0.263 | 0.289 | 0.305 |

The last outcome alone gives a step at 0 and nothing else: the climb with run length needs summation. The
summed model gets the climb; its residuals are small but systematic (observed − predicted +0.043 at −6, −0.031
at +1, +0.058 at +5; p < 0.05 at 9 of 12 values): it overshoots the drop over unrewarded runs and the first
reward, and undershoots long reward runs. Splitting by history brings every residual to |0.026| or less.

## Result: the impulse responses (fig1, fig2)

**DA lateral NAc**, free shape, mean over 15 mice (z):

| lag (s) | 5 | 7 | 10 | 15 | 20 | 36 | 50 | 70 | 140 |
|---|---|---|---|---|---|---|---|---|---|
| rewarded | 0.433 | 0.283 | 0.187 | 0.107 | 0.077 | 0.038 | 0.014 | −0.005 | −0.008 |
| unrewarded | 0.069 | 0.036 | −0.003 | −0.007 | −0.013 | −0.005 | −0.011 | −0.018 | −0.009 |
| no response | 0.054 | 0.068 | 0.068 | 0.012 | 0.002 | 0.014 | −0.012 | −0.011 | −0.011 |

Zero is the session mean, so all three sit slightly below zero past ~50 s: the level when no outcome is recent.

Time constants (median over mice; fig2):

- Exponential fitted to each mouse's free-shape kernel, rewarded: τ 6.6 s (IQR 5.4–9.2, range 2.9–14.5).
  Unrewarded: τ 2.4 s (IQR 1.8–5.3), but its amplitude is small enough that τ is poorly defined.
- Two exponentials on the rewarded kernel: fast τ 2.9 s and slow τ 21.9 s (slow amplitude 0.16 z at lag 0).
  The rewarded tail is therefore a fast decay plus a smaller ~20 s component; that component is what makes
  rewards 3–5 trials back still count.
- Fitted on the trials directly with one τ shared by the types: 9.9 s (mouse range 6–19). With two shared τ:
  6.0 s and 94 s, with slow amplitudes ≈ 0 or slightly negative; at the trial level, nothing longer than ~20 s
  is supported. The fast amplitudes extrapolated to lag 0 (fig2, right) are large and variable because nothing
  below 4.5 s is observed; read the kernels at 5 s and later, not at 0.

**History split** (fig4), mean of the kernel over 5–12.5 s:

| | difference (z) | mice | p (Wilcoxon) |
|---|---|---|---|
| R after R − R after not-R, lateral NAc | +0.081 | 15/15 | 1e-4 |
| U after R − U after not-R, lateral NAc | +0.003 | 10/15 | 0.49 |
| R after R − R after not-R, PL | +0.039 | 9/10 | 0.08 |
| R after R − R after not-R, medial NAc | +0.113 | 2/2 | — |

**NE PL**: no tail. Kernels are within ±0.05 z after 7 s; held-out R² ≈ 0.01. The step-1 NE step between −1 and
+1 is captured equally by the last outcome alone and by the summed model, i.e. it is a short effect of the last
outcome (the no-response kernel at 5 s, +0.18, is from a few mice).

**DA medial NAc** (2 mice; read as a case, not a result): reward kernel 0.26 z at 5 s with a slower decay
(one-exponential τ 28.6 s) and a plateau ~0.12 z at 12–20 s; streak curve predicted with slope 1.00, r 0.99.

## What this means

- Rachel and Kenta's monotonic pre-cue DA by consecutive rewards is, to first order, the sum of reward tails:
  each reward adds ~0.4 z that decays with τ ≈ 6–7 s (plus a ~20 s component), and with inter-trial intervals of
  ~7 s, tails of the last 3–5 rewards overlap. Unrewarded outcomes add almost nothing, so a run of unrewarded
  trials is mostly the reward tails decaying away; the curve saturates after ~4 unrewarded trials because
  nothing is left to decay.
- This does not decide between "pre-cue DA encodes value" and "pre-cue DA is the outcome response decaying".
  A leaky sum of rewards with τ of a few trials is a value estimate (an exponentially weighted reward rate), so
  the two descriptions are the same thing at this level. What would separate them: whether the time constant is
  in seconds (decay of a response) or in trials (an update rule). The kernel is defined in seconds here; a
  model with lag in trials, compared held out, would test that.
- The departure from linearity goes in the direction of a value-like update: a reward after a reward leaves a
  bigger tail, so the level climbs faster in a reward run than a fixed kernel allows.

## Alternative explanations

- **Licking after reward.** Rewarded trials have long consummatory lick bouts; their movement or a lick-locked
  signal would appear as a reward kernel with the bout's time course. The ~6 s τ is longer than most bouts, but
  the 5–7 s part could include it. Test: add lick-bout events (or ME) to the model.
- **R after R larger** could be a larger reward response after reward (an RPE-like or adaptation effect at the
  outcome itself), not a slower decay. Test: compare outcome-response size (S-4's `early_0_0.5`) for R after R
  vs R after not-R, and fit the kernel scaled by each trial's response size.
- **Inter-trial interval covaries with the run.** If ITIs shorten in reward runs, tails overlap more;
  the model includes this by construction (lag is measured), but if engagement also changes the baseline, the
  trend term only partly absorbs it.
- **Photobleaching / slow drift** within a session is absorbed by the linear trend, not by anything nonlinear.

## Choices I made

- **Events at the outcome time, no-response at the go cue.** Alternative: the choice lick or the last lick of
  the bout. Likely changes τ by about a bout length (1–3 s), not the summation result.
- **All trials, no engagement filter.** Alternative: M-12's `include` set. Disengaged stretches contribute
  long lags and the below-zero baseline; restricting might raise the kernel at long lags slightly.
- **Lags below 5 s counted at 5 s** (11% of most-recent lags are 4.5–5 s). Nothing is claimed before 5 s; τ is
  fitted on 5–300 s. Alternative: start knots at 4.5 s; would not change the shape.
- **300 s horizon, 80 events.** The kernels are 0 by ~60 s, so the horizon does not matter.
- **Linear trend per site-session** as the only drift term. Alternative: none, or a spline. Without it, slow
  drift could leak into long lags; with a spline, part of the slow reward component might be absorbed.
- **Per mouse, sites and sessions pooled**; mice are the unit for tests (Wilcoxon over mice, as in step 1).
- **Tiny per-column ridge** (1e-4) for stability; one mouse's last-only fit was ill-conditioned without it.
  Results match the unpenalized fit elsewhere.
- **History split only by the immediately previous outcome.** A longer history (R after RR …) would need more
  data per kernel.
- **Rewarded = earned or extra reward**, as in Rachel's `num_reward_past`.
