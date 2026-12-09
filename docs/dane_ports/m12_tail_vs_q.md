# M-12: does the pre-cue DA tail predict RT beyond the behaviour model's value?

Script `docs/dane_ports/m12_tail_vs_q.py`; outputs `scratch/dane/m12/tail_vs_q/`. Asked by Matt 2026-12-09.

## Question

The impulse-response model (`m12_impulse.md`) gives each trial a held-out prediction of its pre-cue DA level:
the sum of the tails of earlier outcomes, at their actual lags in seconds, with each mouse's kernels fitted on its
other sessions. Call it the **tail**. The Q-learning model gives each trial a value in trials: `Q_sum`,
`max(Q_left, Q_right)` or `Q_chosen`. Both are built from reward history. Does the tail predict the next lick RT,
does it add to Q, and does the measured DA that the tail doesn't explain add anything?

## Data and n

| step | trials | sessions | mice |
|---|---|---|---|
| DA lateral NAc site-trials | 218,506 | 296 | 15 |
| M-12's included set, with a lick RT | 198,873 | 296 | 15 |
| with a held-out tail prediction | 198,873 | 296 | 15 |
| one row per trial (a mouse's lateral NAc sites averaged) | 130,971 | 296 | 15 |
| with finite Q | 126,782 | 286 | 15 |

The 10 sessions lost at the last step have no Q values (the `poor_model_fit` sessions). Every variable has its
session mean and a linear trial trend removed within session, so all results are trial to trial within session.

## Raw (fig1)

- **The tail and Q move together:** ρ 0.68 with `Q_sum`, 0.66 with `Q_max`, 0.64 with `Q_chosen` (15/15 mice).
  Measured pre-cue DA correlates with `Q_sum` at 0.31. The part of measured DA the tail doesn't explain
  (`resid` = pre − tail) is nearly uncorrelated with Q (ρ −0.04).
- **RT and the predictors:**

  | predictor | ρ with log RT | mice negative |
  |---|---|---|
  | tail | −0.27 | 15/15 |
  | `Q_sum` | −0.26 | 15/15 |
  | `Q_max` | −0.26 | 15/15 |
  | measured pre-cue DA | −0.15 | 15/15 |
  | resid (pre − tail) | −0.005 | 8/15 (p 0.56) |

- **Each one still predicts RT within terciles of the other.** In every `Q_sum` tercile, RT falls with the
  tail. In every tail tercile, RT falls with `Q_sum`.

## Models

Fitted per mouse: OLS of log RT on standardized predictors. Held-out R² from 5-fold cross-validation by session.
Wilcoxon over the 15 mice.

| model | held-out R² (mean) | coefficients, log RT per SD (mice negative) |
|---|---|---|
| tail | 0.062 | tail −0.093 (15/15) |
| `Q_sum` | 0.055 | −0.087 (15/15) |
| `Q_max` | 0.059 | −0.090 (15/15) |
| `Q_chosen` | 0.076 | −0.103 (15/15) |
| measured pre-cue DA | 0.014 | −0.042 (15/15) |
| tail + `Q_sum` | 0.070 | tail −0.064 (15/15), `Q_sum` −0.044 (14/15) |
| tail + `Q_chosen` | 0.085 | tail −0.043 (14/15), `Q_chosen` −0.076 (14/15) |
| tail + `Q_sum` + resid | 0.070 | resid −0.001 (7/15, p 0.68) |
| measured pre + `Q_sum` | 0.057 | pre −0.017 (13/15, p 0.002), `Q_sum` −0.082 |

Gain in held-out R² from adding a term:

| added term | gain | mice positive | p |
|---|---|---|---|
| tail, to `Q_sum` | +0.015 | 15/15 | 6e-5 |
| tail, to `Q_max` | +0.013 | 15/15 | 6e-5 |
| tail, to `Q_chosen` | +0.009 | 11/15 | 0.007 |
| `Q_sum`, to tail | +0.008 | 14/15 | 2e-4 |
| `Q_chosen`, to tail | +0.023 | 15/15 | 6e-5 |
| resid, to tail + `Q_sum` | +0.0004 | 7/15 | 0.80 |
| measured pre, to `Q_sum` | +0.002 | 9/15 | 0.19 |

## Result

1. **The tail predicts RT about as well as Q** (held-out R² 0.062 vs 0.055–0.059 for `Q_sum` / `Q_max`), and
   **adds to Q** (15/15 mice). Q also adds to the tail. Reward history weighted by elapsed seconds (the tail)
   and weighted by trials (Q) each carry something the other doesn't.
2. **The part of pre-cue DA that is not the tail predicts nothing about RT** (resid: 7/15 mice, p 0.68). Whatever
   links pre-cue DA to RT goes through the part of DA that reward history predicts.
3. **Measured pre-cue DA is a noisy readout of the tail.** It predicts RT far less (R² 0.014 vs 0.062) and adds
   little to Q (p 0.19). The tail is the same quantity without the measurement noise, since it is a prediction
   from outcome times alone.

## What this means

- **The DA-tail account and the value account explain RT through the same quantity.** The tail is a function of
  past outcome times only. Its prediction of RT therefore says that **reward history, decaying in seconds**,
  predicts RT beyond the model's value. It does not show that DA *causes* the speeding: anything that follows
  rewards with that time course would predict RT equally well, whether or not DA is involved. What the data do
  show is that DA's own trial-to-trial deviations from the tail don't track RT.
- **Partial evidence on seconds vs trials** (`m12_impulse.md`, "What this means"). A real-time decay adds
  beyond Q, which updates per trial. This is not yet a fair head-to-head, because Q was fitted to choices and the
  tail's kernel to DA. The fair test fits RT directly with a reward kernel in seconds vs one in trials, held out.
- **`Q_chosen` is the best single predictor.** It is the value of the side the mouse goes on to choose, so it
  carries a little information about the upcoming choice. `Q_sum` and `Q_max` are the cleaner pre-choice
  comparisons.

## Alternative explanations

- **Engagement.** Engaged stretches have short ITIs (more overlapping tails, higher tail), more rewards (higher Q)
  and faster RTs. The within-session trend removal takes out slow drift only, not drift within a few minutes.
- **The Q fit's learning and forgetting rates.** If they were fitted to choices with a different timescale than
  RT needs, a seconds-based tail could add to Q simply because it has the right timescale, not because seconds
  matter. The kernel-in-seconds vs kernel-in-trials RT fit would separate the two.
- **Measurement noise in DA.** This makes resid mostly noise. A small DA-specific effect on RT could sit under it.

## Choices I made

- **The tail is the free-shape held-out prediction (`pred_fir`).** Alternative: the 2-exponential prediction.
  Their correlation is ~1, so this doesn't matter.
- **Sites averaged within mouse and trial**, so each trial counts once. Alternative: one site per session. Little
  effect expected.
- **M-12's included trials and its lick RT.** Alternative: all responded trials. Not run.
- **Session mean plus a linear trial trend removed from every variable.** Alternative: session mean only. Without
  the trend, slow drift would inflate all correlations alike.
- **Three Q variants**, with `Q_sum` as the main comparison. Alternatives: `Q_max`, `Q_chosen`. Reported side by
  side.
- **Folds are sessions**; tests are Wilcoxon over mice.
