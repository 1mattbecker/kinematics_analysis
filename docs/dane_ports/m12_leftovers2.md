# M-12 leftovers 2: elapsed time vs reward time, which part of the tail goes with RT, kick size

_Branch `remote/dane-m12-leftovers`, 2026-12-09. The three items Matt approved on 2026-12-09, in his order.
Scripts in `docs/dane_ports/`: `m12l2_elapsed_time.py`, `m12l2_tail_parts.py`, `m12l2_kick_scaling.py`. They reuse
`m12_leftovers_common.py` and the per-session cache of `m12_leftovers_cache.py` (events, S-4 v2 licks, bottom ME).
Outputs are in `/root/capsule/scratch/dane/m12/leftovers2/`, one folder per item plus a `*_stdout.txt` for each._

**Short answer.**
1. **The reward-time term survives elapsed time.**
   - **Pre-cue DA:** at a fixed time since the previous trial, DA falls with the time since the last reward
     (−0.21 z per log s, 15/15 mice). At a fixed time since the last reward, the time since the previous trial
     hardly matters (−0.04, 10/15, p 0.08).
   - **DA, held out:** the reward kernel adds +0.09 R² to the three elapsed-time terms (15/15). The elapsed terms
     add only +0.010 to the reward kernel (14/15).
   - **Log RT:** depends on both. At a fixed time since the last reward, RT still slows with the time since the last
     lick (+0.12 per log s, 15/15) and the time since the previous trial (+0.04, 13/15). The reward kernel adds
     +0.05 R² to the elapsed terms (14/15). The elapsed terms add +0.045 to the reward kernel (15/15).
2. **Both parts of the tail relate to RT, and each adds to the other.**
   - The lick-linked part alone gives held-out R² 0.045; the reward part from the same model gives 0.051.
     Together they give 0.069: the reward part adds +0.024 to the lick part (14/15), and the lick part adds +0.018
     to the reward part (12/15).
   - Within the reward kernel, the fast (5–10 s) and slow (≥ 12.5 s) halves also each add (+0.022, 14/15;
     +0.032, 15/15). The slow half is not a lick effect, and it relates to RT.
3. **The kick scales partly with the measured outcome response, and not with RPE.**
   - **Response:** adding a per-event response weight to the fixed kicks raises held-out R² by +0.025 (S-4 `_bs`
     window, 13/15). A shuffled weight lowers it (−0.002). The raw window adds +0.023 beyond the event trial's own
     pre-cue level (15/15).
   - **Raw view:** the next pre-cue level rises +0.07 z per z of the previous reward's response, given its own
     earlier pre-cue level (15/15).
   - **Fixed part remains:** a response-only kick fits no better than a fixed kick (+0.001, 7/15).
   - **RPE:** an RPE weight adds nothing (+0.0007, 9/15), and its per-unit kernel is negative for rewards: rewards
     with a smaller RPE (more expected) leave a larger tail.

---

## Data and n

Asset `DANE_bilateral`, lateral NAc DA, M-12 site rule, S-4 version 2 table (`/scratch/dane/s4/trial_table`).

| item | step | rows | sessions | mice | site-sessions |
|---|---|---|---|---|---|
| all | DA lateral NAc site-trials with a pre-cue level (impulse-model rows) | 217,203 | 296 | 15 | 454 |
| 1 | DA with a previous trial | 217,203 | 296 | 15 | |
| 1 | DA rows with no reward / response / lick in the last 600 s (set to 600 s) | 1,657 / 776 / 668 | | | |
| 1, 2 | M-12 included trials with a lick RT | 131,561 | 296 | 15 | |
| 1 | of these, with a previous trial (trial 0 dropped) | 131,302 | 296 | 15 | |
| 1 | RT rows with no reward / response / lick in the last 600 s (set to 600 s) | 539 / 32 / 7 | | | |
| 2 | DA site-trials that are M-12 included with a lick RT | 198,873 | 296 | 15 | |
| 2 | one row per trial (a mouse's lateral NAc sites averaged) | 130,971 | 296 | 15 | |
| 3 | sessions not flagged `poor_model_fit` (10 flagged, 8 mice) | 209,517 | 286 | 15 | 437 |
| 3 | raw view: previous trial kept and rewarded / unrewarded, all values finite | 94,295 / 105,736 | 296 | 15 | 454 |
| 3 | R / U events in the model rows' histories (good-fit sessions) | 5,856,203 / 6,375,338 | | | |
| 3 | of these, R events with no S-4 response or RPE (auto/extra water; set to the mouse's R mean) | 6,861 (0.1%) | | | |

**Folds and tests.** The DA fits use the impulse model's CV: per mouse, within site-session with a linear trial
trend, 5 folds by session (`cm.folds`). The RT fits in item 1 use the same CV within session. The RT fits in item 2
use `m12_tail_vs_q`'s CV: standardized OLS, 5 folds over sorted sessions (`i % 5`). Tests are Wilcoxon over the 15
mice.

---

## 1. Elapsed time vs disengagement (`elapsed_time/`)

**Question.** Is the reward-time effect on pre-cue DA and log RT really time since the last reward? Or is it time
since the animal last did anything, i.e. disengagement?

**Variables.** All are measured at T = go cue − 0.5 s:
- `s_lastR`: time since the last reward.
- `s_prev`: time since the previous trial's go cue. This is reward-independent.
- `s_resp`: time since the last responded outcome.
- `s_lick`: time since the last lick before go cue − 1 s.

Medians (DA rows) are 15.2, 7.4, 7.4 and 4.8 s. Spearman correlations: `s_lastR` with `s_prev` 0.28, with
`s_lick` 0.41; `s_prev` with `s_resp` 0.96. `s_prev − s_resp` is the previous trial's RT when it was responded.

**Raw** (fig1_raw). Each target is binned by `s_lastR` within bins of `s_prev`, and within bins of `s_lick`. Values
are mouse means, within site-session (DA) or within session (RT).

| pre-cue DA, `s_prev` bin ↓ / `s_lastR` bin → | 4.5–7 | 7–9 | 9–12 | 12–16 | 16–22 | 22–30 | 30–45 | 45–70 |
|---|---|---|---|---|---|---|---|---|
| 4.5–7 | +0.283 | | +0.030 | −0.003 | −0.064 | −0.111 | −0.149 | −0.183 |
| 7–9 | +0.172 | +0.123 | | −0.075 | −0.089 | −0.135 | −0.178 | −0.190 |
| 9–12 | | +0.082 | +0.029 | −0.062 | −0.118 | −0.167 | −0.184 | −0.194 |
| 12–16 | | | −0.019 | −0.026 | −0.140 | −0.147 | −0.182 | −0.184 |
| 16–22 | | | | −0.015 | −0.080 | −0.167 | −0.175 | −0.180 |

Down each column (fixed time since the reward), DA changes little with the time since the previous trial. Along
each row it falls with the time since the reward. RT shows the same row pattern, but at a fixed time since the
reward it also rises with the time since the last lick: in the 22–30 s column, from +0.05 at `s_lick` 4.5–7 to
+0.16 at 16–22.

Per-mouse slopes: dummies for the bin of the fixed variable, plus the log of the other.

| slope | DA | mice < 0 | p | log RT | mice > 0 | p |
|---|---|---|---|---|---|---|
| per log s since reward, at fixed `s_prev` | **−0.207** | 15/15 | 1e-4 | **+0.112** | 15/15 | 1e-4 |
| per log s since the previous trial, at fixed `s_lastR` | −0.044 | 10/15 | 0.08 | +0.037 | 13/15 | 0.03 |
| per log s since reward, at fixed `s_lick` | **−0.120** | 15/15 | 1e-4 | **+0.092** | 15/15 | 1e-4 |
| per log s since the last lick, at fixed `s_lastR` | −0.055 | 13/15 | 0.002 | **+0.119** | 15/15 | 1e-4 |

**Models** (fig2_models). The elapsed-time terms are tent bases in log s, with knots at quantiles of each
variable per mouse.

| held-out R² (mean of 15) | DA | RT |
|---|---|---|
| trend only | 0.024 | 0.003 |
| `Eprev` (`s_prev`) | 0.052 | 0.011 |
| `Elick` (`s_lick`) | 0.101 | 0.055 |
| `E` (`s_prev` + `s_resp` + `s_lick`) | 0.107 | 0.077 |
| `Rlast` (`s_lastR`) | 0.154 | 0.065 |
| `E` + `Rlast` | 0.168 | 0.097 |
| impulse, R kernel only | 0.186 | 0.074 |
| impulse (R / U / N) | 0.191 | 0.082 |
| `Eprev` + impulse | 0.191 | 0.111 |
| `Elick` + impulse | 0.203 | 0.092 |
| `E` + impulse | 0.201 | 0.127 |

| gain | DA | mice > 0 | p | RT | mice > 0 | p |
|---|---|---|---|---|---|---|
| `Rlast` added to `E` | +0.061 | 15/15 | 6e-5 | +0.021 | 15/15 | 6e-5 |
| impulse added to `E` | +0.094 | 15/15 | 6e-5 | +0.051 | 14/15 | 1e-4 |
| impulse added to `Eprev` | +0.138 | 15/15 | 6e-5 | +0.099 | 15/15 | 6e-5 |
| impulse added to `Elick` | +0.103 | 15/15 | 6e-5 | +0.037 | 12/15 | 0.004 |
| `Eprev` added to impulse | −0.001 | 4/15 | 0.21 | +0.029 | 15/15 | 6e-5 |
| `Elick` added to impulse | +0.012 | 15/15 | 6e-5 | +0.010 | 14/15 | 1e-4 |
| `E` added to impulse | +0.010 | 14/15 | 1e-4 | +0.045 | 15/15 | 6e-5 |

In `E + Rlast` (fig2, right), the DA `s_lastR` term falls from +0.31 at 5 s to −0.12 at 60 s. The DA elapsed-time
terms are small, except `s_lick`, which falls from +0.12 at 2 s to −0.05 at 8 s. For RT, `s_prev` and `s_resp`
take large opposite values at short lags, because their difference is the previous trial's RT.

**Result.**
- **DA:** the reward-time term survives. Time since the previous trial adds nothing to the reward kernel. Time
  since the last lick adds a little (+0.012), and only at short lags: a lick 1–4 s before the reference goes with
  higher DA, as the lick kernel in leftover 3 found. Disengagement (long gaps since any trial) does not explain the
  DA reward kernel.
- **RT:** the reward-time term also survives (+0.05 over the elapsed terms, 14/15). But RT carries a separate
  elapsed-time part that pre-cue DA does not have: time since the last lick, and the previous trial's RT through
  `s_prev − s_resp`.

**Alternative explanation.**
- **DA:** time since the last reward and time since the last lick are correlated (0.41), and licking after a reward
  lasts ~1.6 s. The reward kernel could still be partly a long consumption bout. Item 2 and leftover 3 address
  this: licks take the fast part of the kernel, not the slow part.
- **RT:** the `E` gain is partly RT persistence (previous RT → current RT), not disengagement. `Eprev` alone, which
  holds no previous RT, adds +0.029 to the impulse model.

## 2. Which part of the tail relates to RT (`tail_parts/`)

**Question.** The held-out tail predicts log RT about as well as Q (M-12). Is that through the lick-linked fast
part or through the slow reward part?

**Parts.** Each held-out site-trial prediction is split into parts, using the fold's coefficients:
- **Base model** (outcomes only): `R_fast` (reward kernel knots 5–10 s), `R_slow` (knots 12.5–300 s), `U`, `N`.
- **Lick model** (outcomes + lick kernel, leftover 3): `L_lick` (licks before go cue − 1 s), `L_R` (the reward
  kernel, also split `L_R_fast` / `L_R_slow`), `L_U`, `L_N`, `L_win` (licks inside the pre-cue window).

The parts are averaged over sites per trial. Then the session mean and a linear trial trend are removed. DA
held-out R² is 0.191 for the base model and 0.216 for the lick model, as before.

**Raw** (fig1_raw). Spearman with log RT, per session, mouse mean:

| part | ρ | mice < 0 | within-session SD (z) |
|---|---|---|---|
| tail (base) | −0.27 | 15/15 | 0.196 |
| `R_fast` | −0.20 | 15/15 | 0.160 |
| `R_slow` | −0.17 | 14/15 | 0.093 |
| `U` / `N` | −0.05 / +0.01 | 11/15 / 5/15 | 0.06 / 0.03 |
| `L_lick` | −0.23 | 15/15 | 0.130 |
| `L_R` | −0.21 | 14/15 | 0.124 |
| `L_R_fast` / `L_R_slow` | −0.16 / −0.15 | 14/15 / 14/15 | 0.077 / 0.086 |
| measured pre-cue DA | −0.14 | 15/15 | |

The parts are correlated: `L_lick` × `R_fast` 0.60, `L_lick` × `L_R` 0.36, `L_lick` × `L_R_slow` 0.11 (4/15 mice
negative, p 0.08). In terciles, RT falls with the lick part within each slow-reward tercile, and falls with the
slow-reward part within each lick tercile.

**Models** (fig2_models). Log RT on standardized parts; coefficients are log RT per SD (mice negative).

| model | held-out R² (mean) | coefficients |
|---|---|---|
| tail | 0.061 | −0.093 (15/15) |
| `R_fast` | 0.039 | −0.074 (15/15) |
| `R_slow` | 0.030 | −0.061 (14/15) |
| `R_fast` + `R_slow` | 0.061 | −0.067 (15/15), −0.052 (13/15) |
| `L_lick` | 0.045 | −0.078 (15/15) |
| `L_R` | 0.051 | −0.075 (14/15) |
| `L_R_slow` | 0.027 | −0.053 (13/15) |
| `L_lick` + `L_R` | 0.069 | −0.051 (15/15), −0.058 (14/15) |
| `L_lick` + `L_R_fast` + `L_R_slow` | 0.070 | −0.054 (15/15), −0.034 (15/15), −0.042 (13/15) |
| all lick-model parts | 0.075 | `L_U` −0.020 (14/15), `L_N` +0.007, `L_win` +0.003 |

| gain | mean | mice > 0 | p |
|---|---|---|---|
| `R_slow` added to `R_fast` | +0.022 | 14/15 | 6e-4 |
| `R_fast` added to `R_slow` | +0.032 | 15/15 | 6e-5 |
| `L_R` added to `L_lick` | +0.024 | 14/15 | 2e-4 |
| `L_lick` added to `L_R` | +0.018 | 12/15 | 0.003 |
| `L_R` split into fast and slow (beyond `L_lick` + `L_R`) | +0.0006 | 9/15 | 0.11 |
| `L_lick` + `L_R` vs the undivided tail | +0.008 | 11/15 | 0.04 |

**Result.**
- **Neither part carries the DA–RT link alone.** The lick-linked part and the reward part (with licks removed)
  each predict RT, and each adds to the other.
- **The slow reward part relates to RT:** alone it gives R² 0.027–0.030, and it adds to the fast part (14/15). It is
  not a lick effect (`L_R_slow`, 13/15).
- **Splitting the tail helps a little.** Fitted as lick + reward parts, the tail predicts RT slightly better than
  the undivided tail (+0.008, 11/15). So the two parts relate to RT with somewhat different weights per unit of
  predicted DA.

**Alternative explanation.** The lick part is a count of licks in the last ~10 s. Licking just before a trial is
itself a sign of engagement. It could predict a fast RT directly, through behaviour, not through DA. The slow
reward part is close to a reward-rate count, which Q also tracks (M-12: tail ρ 0.68 with `Q_sum`).

## 3. Do the kicks scale with the outcome response or RPE? (`kick_scaling/`)

**Question.** Is each outcome's kick to pre-cue DA a fixed size per outcome type, or does it scale with that
outcome's measured phasic response, or with its RPE?

**Weights.** Each event is weighted by a value from its own trial, at the same site. Every weight comes from the
event trial's window; the target is the pre-cue level of a later trial.
- `resp_bs`: S-4 `rachel_0.33_1_bs` (0.33–1 s after the outcome, minus that trial's pre-cue level; the S-4
  standard).
- `resp_raw`: `rachel_0.33_1`, no baseline subtraction.
- `early_bs`: `early_0_0.5_bs`.
- `rpe`: `RPE_earned`, with `poor_model_fit` sessions dropped.

**Models.** No events are dropped: 0.1% of R events (auto and extra water) have no value and get the mouse's R
mean.
- `w only`: R and U kicks proportional to the weight; N fixed.
- `fixed + w`: the fixed kicks plus kernels on the centred weight.
- `fixed + w shuffled`: the weight permuted within session and outcome type.
- For `resp_raw` only: `fixed + pre_ev` and `fixed + resp_raw + pre_ev`. The event trial's own pre-cue level gets
  its own weighted kernel, because the raw window contains that state.

**Raw** (fig1, left three panels). For trials whose previous trial was kept, the previous trial's raw response
(within site-session) is related to the current pre-cue level. The previous trial's own pre-cue level is a free
covariate, which makes `_bs` and raw identical.

| next pre-cue DA per z of the previous response | prev R | mice > 0 | prev U | mice > 0 |
|---|---|---|---|---|
| alone | +0.094 | 15/15 | +0.144 | 15/15 |
| given the previous pre-cue level | **+0.073** | 15/15 | **+0.110** | 15/15 |
| + gap to the cue and the previous trial's licks to the next cue | +0.064 | 15/15 | +0.100 | 15/15 |
| + the previous trial's pre-outcome level (−0.2–0 s) | +0.073 | 15/15 | +0.107 | 15/15 |
| early window (0–0.5 s) instead, given the previous pre-cue level | +0.059 | 15/15 | +0.051 | 15/15 |

The previous reward's response SD is 1.29 z, so going from the bottom to the top quintile of the response (−1.5 to
+1.9 z) moves the next pre-cue level from −0.10 to +0.12. The previous trial's licking rises with its response
(−2.6 to +2.1 licks across quintiles). Licks per se carry +0.012 z per lick.

**Models** (fig1 right, fig2_kernels; good-fit sessions, 286 sessions, 15 mice; fixed model R² 0.192). Gain in
held-out R² over the fixed-kick model:

| weight | `w only` | `fixed + w` | `fixed + w shuffled` | `fixed + w` vs shuffled |
|---|---|---|---|---|
| `resp_bs` | +0.001 (7/15, p 0.85) | **+0.025** (13/15, p 8e-4) | −0.002 | +0.027 (13/15) |
| `resp_raw` | +0.047 (14/15) | +0.056 (15/15) | −0.004 | +0.060 (15/15) |
| `early_bs` | −0.004 (6/15) | +0.010 (13/15, p 0.01) | −0.003 | +0.013 (13/15) |
| `rpe` | **−0.091** (0/15) | +0.0007 (9/15, p 0.45) | −0.004 | +0.005 (11/15, p 0.007) |
| `pre_ev` (event trial's own pre-cue level) | | +0.055 (15/15) | | |
| `resp_raw` + `pre_ev` | | +0.078 (15/15); **+0.023 over `fixed + pre_ev`** (15/15) | | |

All sessions give the same numbers for the response weights (`resp_bs` +0.026, `resp_raw` +0.057).

Kernels, mean over 5–10 s:
- **Fixed R kick:** 0.29 z per event; at 5 s, 0.43 z.
- **`resp_bs`:** the extra R kick is +0.066 z per z of response (15/15); at 5 s, +0.094. The U kick is +0.013
  (11/15, p 0.06).
- **`resp_raw`, given `pre_ev`:** R +0.075 and U +0.067 per z (15/15 each).
- **RPE:** the extra R kick is −0.15 per unit RPE (0/15 positive).

**Result.**
- **Kick size scales with the measured response, partly.** Trial-to-trial variation in the reward response adds
  to a fixed kick (+0.025, 13/15), beyond a shuffled weight and beyond the event trial's own state.
- **The scaling is shallow.** The mean R response is 2.0 z with a fixed kick of 0.43 at 5 s, so a purely
  proportional kick would be ~0.21 per z. The measured extra kick is 0.094 per z, about 45% of that.
- **A response-only (proportional) model is no better than fixed kicks** (`resp_bs`, +0.001).
- **Reading:** the tonic level is a fixed per-outcome kick plus a part that follows the phasic response. It is not
  a pure running sum (low-pass) of the phasic responses.
- **RPE does not set the kick.** RPE-weighted kicks fit much worse (−0.09). As an added term, RPE goes the wrong
  way for a running sum of RPE: more expected rewards (high Q, low RPE) leave larger tails. This matches the larger
  "R after R" tail (M-12).
- **`resp_raw` should not be read alone.** Its large gain is mostly the event trial's pre-cue state (`pre_ev`
  alone, +0.055). That is slow autocorrelation of the baseline, not the response.

**Alternative explanations.**
- **Response weight:** the 0.33–1 s window still holds part of the baseline at the outcome time, i.e. drift since
  the pre-cue window. Controlling for the previous pre-cue and pre-outcome levels leaves the slope unchanged
  (+0.073). But a slow fluctuation that rises between the outcome and the next cue would show up as "response
  scaling".
- **Licks:** larger responses go with more licking, and licks carry a kernel of their own (leftover 3). Adding
  licks cuts the raw slope only from 0.073 to 0.064.
- **RPE:** the negative RPE weight may come from Q tracking recent reward density. High-Q rewards fall in reward
  streaks, which already leave more tail (more recent rewards, and more licking in them). The R kernel's linear
  sum may under-model streaks, and the RPE weight may absorb that.

---

## Open questions for Matt

1. **RT model.** Item 1 shows log RT has an elapsed-time part (time since the last lick) and a previous-RT part
   that pre-cue DA lacks. Should the RT-side model (M-12 Q4, tail vs Q) include `s_lick` and the previous RT as
   covariates before asking what DA adds?
2. **Item 2.** Both tail parts predict RT. Is it worth testing them against Q separately? For example: does the
   slow reward part still add to `Q_chosen`, and does the lick part?
3. **Item 3.** The baseline-autocorrelation term (`pre_ev`, +0.055 R²) is large. Past pre-cue levels predict the
   current one beyond the outcome kernels. Should the impulse model include an AR term (or a slow random drift) as
   standard? That would also change the held-out tail used in M-12 Q4.
4. **Item 3, RPE sign.** Follow up the negative RPE weight with the kick split by the previous outcome
   (`fir_hist`) plus RPE, to see whether it is the streak effect?

## Choices I made

- **Item 1, `s_prev`** is measured from the previous trial's go cue, not its outcome, so that it does not depend
  on whether or when the animal responded. Alternative: from the previous outcome event (that is `s_resp` when
  responded). Both are in `E`.
- **Item 1, missing times** (no reward / response / lick in 600 s) are set to 600 s, which lands in the top knot.
  1,657 DA rows and 539 RT rows have no reward. Alternative: drop those rows. Few rows, so it is unlikely to
  matter.
- **Item 1, knots at per-mouse quantiles** (10 quantiles, values above the 98th percentile share the last knot).
  The first try used fixed log-spaced knots up to 600 s. Near-empty top knots blew up held-out predictions in 2
  mice (R² −0.6 and −1.0), so I switched. This matters for the means; the medians were similar.
- **Item 1, raw slopes** use the 4.5–70 s range and 8 bins. Cells need ≥ 10 trials per mouse, and ≥ 8 mice in the
  printed tables.
- **Item 2, the fast/slow split is at knot 10 vs 12.5 s** of the free-shape kernel. The tent around 10 s spans
  8.5–12.5 s. Alternative: a two-exponential fit (τ1, τ2) with the parts taken from each exponential. That would
  give cleaner parts, but at more cost.
- **Item 2, the lick part excludes licks inside the pre-cue window** (`L_win`, its own term). Those licks are
  behaviour right before the cue.
- **Item 2, RT CV** follows `m12_tail_vs_q` (fold = sorted session index mod 5), not the impulse model's random
  fold assignment, so the numbers compare with M-12 Q4.
- **Item 3, main response window** is Rachel's 0.33–1 s `_bs`, which has less go-cue response than the early
  window. Early is a variant and gives smaller gains (+0.010).
- **Item 3, missing weights** (0.1% of R events: auto or extra water, or no S-4 value at the site) are set to the
  mouse's R mean, not dropped, so the event still counts as a reward. Alternative: weight 0. That would treat
  auto water as no reward.
- **Item 3, `fixed + w`** uses the weight centred on the mouse's type mean. The fit is the same as with the raw
  weight; centring only makes the kernel read as "extra kick per unit". One shuffle (seed 1) gives the null.
  Alternative: many shuffles. One already sits at −0.002 to −0.004 in all mice.
- **Item 3, raw view** uses consecutive trials only (previous trial kept, i.e. responded and not auto water) and the
  previous pre-cue level as a free covariate, as the control for "the previous tail". Alternative: the model's
  held-out tail as the control. That would remove the noise in the measured level.
- **Item 3, RPE** comes from S-4 `RPE_earned`. The 10 `poor_model_fit` sessions are dropped for every model in the
  "good-fit" subset (209,517 site-trials, 286 sessions, 15 mice). U events get RPE = −Q_chosen as stored.
- **DA lateral NAc only,** as in leftovers 1 and 3. NE has no tail.
