# M-12 follow-up: the pre-cue level as the tail of the previous outcome response

Script `docs/dane_ports/m12_reward_tail.py`; outputs `scratch/dane/m12/reward_tail/` (CSVs, `fig1_raw` …
`fig4_rt`). 2026-12-07, after Matt's question: pre-cue DA is lower the longer it has been since the last
outcome; isn't that the previous trial's response still decaying?

**Answer.** Yes. Pre-cue DA in lateral NAc follows an exponential tail of the previous outcome response,
τ ≈ 6 s, about six times larger after a reward than after no reward. That tail, together with the reward two trials
back, accounts for almost all of pre-cue DA's relation to the next lick RT: r −0.126 → −0.008 (9/15 mice negative,
p 0.42). NE in PL has no measurable tail.

## Data

| Step | Site-trials |
|---|---|
| `site_trials.parquet` (M-12) | 320,656 |
| included by M-12's rule, DA lateral NAc + NE PL | 262,185 |
| previous trial responded (its outcome is the last one), finite pre-cue level and interval | 253,470 |
| DA lateral NAc | 192,656 (454 site-sessions, 15 mice) |
| NE PL | 60,814 (142 site-sessions, 10 mice) |

- **Pre-cue level:** mean z over −1 to 0 s from the go cue, the same value as M-12 and the S-4 table's `baseline_precue`.
- **dt:** go cue − previous outcome. **dt₂:** go cue − the outcome two trials back.
- **Outcome response size:** mean 0–0.5 s after the outcome minus the mean 0.2 s before it, from S-4 `signals.parquet`.

## 1. Raw (fig1_raw)

Pre-cue DA (z) by the previous outcome and dt; mean over mice. A mouse counts in a bin if it has ≥ 20 trials there.

| dt (s) | 5–6 | 6–7 | 7–8 | 8–10 | 10–13 | 13–20 | 20–60 |
|---|---|---|---|---|---|---|---|
| previous rewarded | +0.14 | +0.05 | −0.02 | −0.11 | −0.19 | −0.26 | −0.33 |
| previous unrewarded | −0.27 | −0.30 | −0.31 | −0.34 | −0.37 | −0.37 | −0.39 |
| difference (per mouse) | 0.40 | 0.35 | 0.29 | 0.23 | 0.17 | 0.11 | 0.05 |
| mice > 0 | 15/15 | 15/15 | 15/15 | 15/15 | 15/15 | 15/15 | 12/14 |

- Every bin has p < 0.001 (Wilcoxon over mice).
- The gap halves between 5.5 s and ~11 s and has not closed by 20–60 s.
- Lick RT by dt (fig1 middle row) cannot test whether the DA level sets RT. **Corrected 2026-12-08:** I first read the flat
  RT after a reward as "RT does not follow DA's decay". It is not evidence either way. The within-session DA–RT slope
  (−0.066 log RT per z, 0/15 mice positive) times the tail's decay from < 6 s to > 20 s after a reward (−0.46 z) predicts
  RT only 2.6% slower (+0.026 log units, 15/15). Observed: +0.066 (12/15, p 0.15), not different from the prediction
  (p 0.42; `m12_tail_rt_power.py`, `5_tail_rt_power.csv`). Within previous-rewarded trials, with log dt in the same
  regression, pre-cue DA still predicts RT (−0.020 log RT per z, 11/15 negative, p 0.026). Longer dt alone slows RT
  (+0.067 per log s, 14/15, p 2e-4).
- **The RT benefit of a reward outlasts the DA tail** (`5_rt_gap_by_bin.csv`). RT after no reward minus after a reward:
  0.10–0.15 log units in every bin (13–15/15 mice, p < 0.001), while the DA gap falls from 0.40 to 0.05 z. At the
  within-session DA–RT slope, the DA gap accounts for 26% of the RT gap at 5–6 s and 3% at 20–60 s. Measurement noise
  flattens that slope, so these shares are lower bounds. But a single slope cannot turn an eightfold-shrinking DA gap into
  a constant RT gap.
- **NE (PL):** rewarded − unrewarded is +0.12 z at 6–7 s (9/10 mice, p 0.006). No other bin is significant, and the sign turns negative beyond 13 s (2/10 mice positive, n.s.).

## 2. Model (fig2_model)

    pre = b(site-session) + exp(−dt/τ) · (a_R·R + a_U·U + g·response size) [+ a₂·R₋₂·exp(−dt₂/τ)]

- R and U are 1 when the previous trial was rewarded or unrewarded.
- Response size is centred within site and outcome, so a_R and a_U stay the mean amplitudes.
- R₋₂ is 1 when the trial two back was rewarded.
- The model is fit per mouse, within site-session (each site-session's mean removed). τ comes from a 60-point grid over 0.5–120 s; given τ, the model is linear.

**Assumptions, and where each is tested**

| # | Assumption | Test | Verdict (DA) |
|---|---|---|---|
| A1 | The pre-cue level is a constant plus the remainder of the last outcome response | residuals flat in dt for both outcomes (3b) | mostly: within ±0.017 z up to 13 s; +0.025 to +0.032 z too high after a reward at 13–60 s (p 0.001, 0.011): a slower component the single exponential misses |
| A2 | One exponential with one τ for both outcomes | separate τ for each outcome (fig2, middle) | τ_R 5.4 s vs τ_U 2.7 s (median), 12/15 mice τ_R > τ_U, p 0.11; shared τ kept |
| A3 | Tail size scales with the outcome response | g (fig2, right) | yes: +1 SD of response → +0.029 z at median dt, 15/15 mice, p 6e-5 |
| A4 | Only the last outcome matters | add the reward two back (fig2, right; 3e) | no: two-back reward adds +0.125 z at median dt₂ (16 s), 15/15, p 6e-5; held-out R² rises in all 15 mice |
| A5 | No slow drift within a session besides the tail | add trial number | a small decline (0/15 mice positive, ≈ −0.25 z over 500 trials); other terms unchanged (a_R 1.06 → 1.10) |
| A6 | The exponential beats the M-12 linear step model (outcome × log dt) | leave-one-session-out R² (3e) | exp 0.121 vs linear 0.116 (12/15 mice better, p 0.002); exp + response + 2-back 0.142 (15/15 better than linear, p 1e-4) |

**Parameters, DA** (median over 15 mice; exp + response + 2-back unless stated):
- τ = 6.1 s (shared τ, exp only; range 2.7–12.9 s).
- Tail at the median dt: after a reward +0.31 z (15/15); after no reward +0.05 z (14/15, p 4e-4).
- The response-size and two-back terms are under A3 and A4 above.

**NE:** τ is not identified (0.5–120 s across mice); held-out R² is 0.007 against 0.006 for the linear model; no term
is significant. NE has no tail beyond the small bump at 6–7 s.

## 3. Validity summary (fig3_validity)

- The model fits DA well in the range where most trials fall (5–13 s; 88% of trials).
- It misses a slower component after a reward: the residual at 13–60 s is positive.
- The two-back reward term captures part of that slower component. Together these point to something slower than a 6 s
  exponential, such as reward history or value. That is consistent with DA's baseline tracking value over longer timescales.
- Held-out R² is about 0.14 of the within-session variance of pre-cue DA.

## 4. Result (fig4_rt)

Pre-cue level vs log lick RT, using M-12's statistic: per site-session detrended Spearman (50-trial running median), then mouse means.

| | DA r | mice < 0 | p | NE r | mice < 0 | p |
|---|---|---|---|---|---|---|
| pre-cue level | −0.126 | 15/15 | 6e-5 | +0.002 | 4/10 | 0.92 |
| − linear step model (M-12) | −0.039 | 12/15 | 0.002 | +0.016 | 4/10 | 0.49 |
| − exponential tail | −0.042 | 13/15 | 6e-4 | +0.015 | 4/10 | 0.49 |
| − exp tail + response size | −0.027 | 12/15 | 0.02 | +0.017 | 4/10 | 0.43 |
| − exp + response + 2-back | −0.008 | 9/15 | 0.42 | +0.018 | 4/10 | 0.43 |
| the fitted tail itself | −0.223 | 15/15 | 6e-5 | −0.068 | 6/10 | 0.28 |

- Once the last two outcomes' tails are removed, pre-cue DA has no remaining relation to RT.
- The fitted tail alone predicts RT better than the raw level does (−0.22).
- **What this means:** the part of pre-cue DA that goes with RT is the part set by recent outcomes. That is what a
  reward/value signal that invigorates would show. It rules out the other reading of M-12, that pre-cue DA predicts RT
  through a fluctuation unrelated to reward (arousal, readiness noise). It does not tell whether DA carries value to
  vigor or reports value that reaches vigor another way (alternatives below).

**Alternatives.**
- (i) Reward history could set both the DA tail and the RT, with no causal role for the DA level. This analysis cannot separate
  "the tail speeds the next response" from "recent rewards do both".
- (ii) The model removes anything correlated with the last two outcomes, including a real DA state that happens to follow
  reward. So "nothing left" is an upper bound on what is left, not proof of absence.
- (iii) The 3 Hz zero-phase filter on `df_fip` (M-16) cannot reach 5 s back, so it does not affect these intervals.

## Choices made here

- **Response size:** 0–0.5 s after the outcome minus 0.2 s before it. Alternative: the 0.33–1 s window or the peak. Likely small for the RT result, which is carried mostly by the outcome and two-back terms.
- **One shared τ** for rewarded and unrewarded. Separate τ fit no better (p 0.11) and are unstable for the unrewarded tail, which is small.
- **Two-back term with the same τ.** A slower second exponential or a reward-history term is the natural next model, given the positive residual after 13 s.
- **Within site-session fit** (session means removed): a tail that differs between sessions in mean is not modelled. Alternative: mixed model.
- **Trials whose previous trial got no response are dropped** (3%), because their last outcome is further back. Alternative: keep them with dt to the last outcome.
- **Bins and the ≥ 20-trial rule** are for the figures only; the fits use every trial.
