# M-12 `precue_state`: what pre-cue DA carries about value, and how it relates to the next response

_Branch `remote/dane-m12-precue-state`. Reorganized 2026-12-09 (Matt): from the basic observations to the
models that explain them. The analyses that turned out less informative are in the Supplement at the end._

**Short answer.**
- In lateral NAc, the pre-cue DA level is the sum of the decaying tails of recent outcome responses.
- A reward leaves +0.43 z at 5 s, halving in about 5 s (τ ≈ 6.6 s), plus a smaller component of about 20 s.
  An unrewarded outcome leaves almost nothing.
- Added together across trials, these tails reproduce the monotonic "value" curve over consecutive rewards
  (Rachel and Kenta's analysis) on held-out sessions: slope 1.01, r 0.99 per mouse. The one departure from
  linear summation is that a reward after a reward leaves a larger tail.
- The same tail carries pre-cue DA's whole relation to the next lick RT. The DA left over once the tail is removed
  predicts nothing, and the tail predicts RT about as well as the behaviour model's value Q, adding to it.
- NE in PL has no tail and no relation to RT.

**Detail documents** (each organized as raw → model and assumptions → validity → result):

| document | what it covers | figures and tables |
|---|---|---|
| this file | the narrative; the `fip_19` port and first controls (Supplement) | `scratch/dane/m12/precue_state/` |
| `m12_reward_tail.md` | tail of the last outcome: raw by interval; single-exponential model with response size and the reward two back; removing it from the DA–RT relation; RT power | `scratch/dane/m12/reward_tail/` |
| `m12_impulse.md` | impulse response of every past outcome, summed; linear summation tested against the streak curve | `scratch/dane/m12/impulse/` |
| `m12_tail_vs_q.md` | the tail against the behaviour model's Q in predicting RT | `scratch/dane/m12/tail_vs_q/` |
| `m12_streaks.py` (no separate report; numbers in Q2 below) | the streak curve, raw, with Rachel's own `num_reward_past` | `scratch/dane/m12/streaks/` |

**Data throughout.** `DANE_bilateral`, site rule per signal:
- DA lateral NAc: 24 sites, 15 mice, 296 sessions (454 site-sessions).
- NE PL: 12 sites, 10 mice, 132 sessions.
- DA medial NAc: 2 sites, 2 mice. Shown, not interpreted.

The pre-cue level is the mean z-scored dF/F over −1…0 s before the go cue (the same value as the S-4 table's
`baseline_precue`). Lick RT is from the go cue to the first lick. Trial inclusion is `fip_19`'s (responded, usable
outcome and previous outcome, engaged part of the session, RT ≥ 30 ms): 143,839 trials → 131,561. The n at
each step is in the Supplement (S3) and in each detail document.

One caution applies to every section. `df_fip` is low-passed at 3 Hz with a zero-phase filter (found in M-16),
so nothing in it can be timed to better than a few hundred ms before an event. The intervals here are seconds
long, so this does not affect them.

---

## Q1. Does the pre-cue state predict the next response? (port of `fip_19`)

The starting observation, from `fip_19` §4, reproduced exactly on the 3ch mice (101/101 quantities; S2) and
rerun on all of `DANE_bilateral`. Per site-session: Spearman correlation of the pre-cue level with log lick RT,
both detrended with a 50-trial running median, tested against circular shifts of the behaviour. Then site-session
→ site → mouse means, with a Wilcoxon test over mice.

| | DA lateral NAc | NE PL |
|---|---|---|
| pre-cue level × log lick RT, mouse mean r | **−0.127** (0/15 mice positive, p 6e-5) | +0.003 (6/10, p 0.92) |
| site-sessions significant against their shift null | 261/454 (7 positive, 254 negative) | 56/142 (28 positive, 28 negative) |
| same, trials without a movement onset −1…0 s | −0.126 (0/15) | +0.002 |

Figure: `precue_state/precue_vs_rt.png`.

- Higher pre-cue DA goes with a faster response in every mouse.
- NE has no relation. Its significant sessions split evenly by sign, and they mostly follow pre-cue movement
  (S5: half of them stop being significant once pre-cue ME is partialled out).
- `fip_19` also showed that reward history raises pre-cue DA. With an exponentially weighted reward history
  (τ = 6 trials): a = +0.22 (reward history → DA), and the mediated share of reward history's effect on RT is
  8% (S3).

**Question this raises:** what is pre-cue DA made of, such that it predicts RT? Reward history raises it, but
what form does that take?

## Q2. What sets the pre-cue DA level? Three raw observations

**(a) The previous outcome, and the time since it** (`m12_reward_tail.md` §1, fig `reward_tail/fig1_raw.png`).
Pre-cue DA by the previous outcome and the interval from that outcome to this go cue (z, mean over 15 mice):

| interval (s) | 5–6 | 6–7 | 7–8 | 8–10 | 10–13 | 13–20 | 20–60 |
|---|---|---|---|---|---|---|---|
| after a reward | +0.14 | +0.05 | −0.02 | −0.11 | −0.19 | −0.26 | −0.33 |
| after no reward | −0.27 | −0.30 | −0.31 | −0.34 | −0.37 | −0.37 | −0.39 |
| difference (mice > 0) | 0.40 (15/15) | 0.35 (15/15) | 0.29 (15/15) | 0.23 (15/15) | 0.17 (15/15) | 0.11 (15/15) | 0.05 (12/14) |

After a reward, pre-cue DA starts high and falls with time. After no reward it is low and nearly flat. The gap
halves in about 5 s. This looks like the reward response still decaying when the next trial starts.

**(b) Consecutive outcomes** (Rachel and Kenta's analysis; `m12_streaks.py`, fig `streaks/fig1_streaks_raw.png`).
This is the pre-cue level against Rachel's `num_reward_past` of the previous trial, from her own `enrich_df_trials`.
`num_reward_past` is the run of consecutive same outcomes: + for rewards, − otherwise; a no-response trial counts
as unrewarded.

| streak | −6 | −5 | −4 | −3 | −2 | −1 | +1 | +2 | +3 | +4 | +5 | +6 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| DA lateral NAc (z) | −0.37 | −0.38 | −0.37 | −0.35 | −0.32 | −0.26 | −0.14 | −0.04 | +0.02 | +0.06 | +0.11 | +0.10 |
| NE PL (z) | −0.21 | −0.16 | −0.17 | −0.21 | −0.23 | −0.22 | −0.14 | −0.15 | −0.14 | −0.14 | −0.15 | −0.14 |

- **DA is monotonic in nearly every site-session,** not only some. Within-site-session Spearman ρ of streak with
  pre-cue level: median +0.31, significant and positive in 427 of 454 site-sessions (0 negative), 15/15 mice.
  Medial NAc is the same (52/62).
- **The rise continues to +5 rewards, and the fall to about −4.**
- **NE shows only a step between −1 and +1** (≈ 0.08 z), with no trend within runs (mouse-mean ρ +0.05,
  7/10 mice, p 0.19).
- n: lateral NAc 217,203 site-trials with a pre-cue level, of which 193,769 have a streak in −6…+6.
  NE 69,941 → 62,646. Medial NAc 31,372 → 27,947.

**(c) Two features of (a) that a single-trial tail cannot explain.**
- The reward from two trials back still adds +0.13 z at its median interval of 16 s (15/15 mice).
- In (a), the level after a reward is still above the after-no-reward level at 13–60 s, and a single 6 s
  exponential fitted to (a) leaves a positive residual there. Both point to more than the last outcome
  (`m12_reward_tail.md`, A1 and A4).

**Question this raises:** is the streak curve (b) just the tails of (a) adding up over trials? With ~7 s between
outcomes, a run of rewards would pile each new tail onto the remains of the last ones.

## Q3. Model: the pre-cue level as the sum of outcome impulse responses (`m12_impulse.md`)

```
pre_i = b(site-session) + c(site-session)·trial_i + Σ over past outcomes e of h_type(e)(T_i − t_e)
```

`T_i` is go cue − 0.5 s. The events are every earlier outcome within 300 s: rewarded and unrewarded at the outcome
time, no response at its go cue. `h` is the impulse response per outcome type. It is estimated as a free shape
(tent basis, knots at 5–300 s) and as one or two exponentials. The fit is per mouse, within site-session.

**Assumptions:**
1. Linear summation: the tails add regardless of what came before.
2. One kernel per outcome type for the whole session; slow drift is absorbed by the trend term.
3. The event is the outcome time, so licking or movement that follows it at a fixed delay folds into `h`.
4. One kernel per mouse across its sites and sessions.

**Validity:**

| test | result (DA lateral NAc, 15 mice) |
|---|---|
| held-out R² (5-fold by session) | summed 0.16–0.17 vs last outcome only 0.12, summed better in 15/15 mice (p 1e-4); one or two exponentials as good as the free shape |
| **held-out prediction of the streak curve** (the model was never fitted to it) | slope 1.007, r 0.987 per mouse. The last outcome alone predicts a step at 0 and a flat curve beyond ±1 (slope 1.31, r 0.93) |
| residuals of the streak prediction | small but systematic: +0.04 at −6, −0.03 at +1, +0.06 at +5 (9/12 values p < 0.05) |
| linearity: is a tail independent of the outcome before it? | **no for rewards:** a reward after a reward leaves +0.081 z more over 5–12.5 s (15/15 mice, p 1e-4). Unrewarded: no difference (p 0.49). Splitting the kernels by the previous outcome brings every streak residual within 0.026 z |

Figures: `impulse/fig3_streak_prediction.png`, `fig5_cv.png`, `fig4_history_split.png`.

**Result: the impulse responses** (fig `impulse/fig1_kernels.png`, `fig2_tau.png`).

| lag (s) | 5 | 7 | 10 | 15 | 20 | 36 | 50 | 70 |
|---|---|---|---|---|---|---|---|---|
| after a reward (z) | 0.43 | 0.28 | 0.19 | 0.11 | 0.08 | 0.04 | 0.01 | −0.01 |
| after no reward | 0.07 | 0.04 | 0.00 | −0.01 | −0.01 | −0.01 | −0.01 | −0.02 |
| after no response | 0.05 | 0.07 | 0.07 | 0.01 | 0.00 | 0.01 | −0.01 | −0.01 |

- **Reward:** τ 6.6 s (one exponential fitted to each mouse's kernel, IQR 5.4–9.2). With two exponentials, 2.9 s and
  22 s. The 22 s component is why rewards 3–5 trials back still count.
- **Unrewarded:** small, τ ≈ 2.4 s.
- **Nothing before 5 s is estimated.** The shortest outcome-to-window lag in the data is 4.5 s.

The earlier single-tail model (`m12_reward_tail.md` §2: last outcome, its response size, the reward two back) is the
first version of this model. It adds one thing the impulse model doesn't test: **the tail scales with the size of
the outcome response.** +1 SD of response size gives +0.029 z at the median interval (15/15 mice, p 6e-5).

**Answer to Q2/Q3.**
- The pre-cue DA level is, to first order, a leaky sum of recent rewards: each adds ~0.4 z that decays over seconds.
- The monotonic streak curve is what that sum looks like when sorted by run length.
- Unrewarded outcomes add almost nothing, so a run of unrewarded trials is the reward tails decaying away. The
  curve flattens after about 4 unrewarded trials because nothing is left to decay.
- The one nonlinearity, a larger tail for a reward after a reward, makes the level climb faster in a reward run
  than a fixed kernel allows.

## Q4. Is the DA–RT relation the tail? (`m12_reward_tail.md` §4, `m12_tail_vs_q.md`)

**(a) Removing the tail removes the relation.** Q1's statistic, with the fitted tail of the last two outcomes
subtracted from the pre-cue level:

| | DA r with log RT | mice < 0 | p |
|---|---|---|---|
| pre-cue level | −0.126 | 15/15 | 6e-5 |
| minus the single-exponential tail | −0.042 | 13/15 | 6e-4 |
| minus tail, response size and the reward two back | **−0.008** | 9/15 | 0.42 |
| the fitted tail itself | −0.223 | 15/15 | 6e-5 |

**(b) The tail against the behaviour model's value** (`m12_tail_vs_q.md`).
- Setup: the held-out tail from Q3's model (a prediction from outcome times alone, kernels fitted on the mouse's
  other sessions) against Q from the Q-learning model.
- Data: one row per trial, 126,782 trials, 286 sessions, 15 mice.
- Every variable has its session mean and a linear trial trend removed.

| | held-out R² of log RT (mean of 15 mice) | |
|---|---|---|
| tail | 0.062 | tail × Q_sum ρ 0.68 |
| Q_sum / Q_max | 0.055 / 0.059 | |
| measured pre-cue DA | 0.014 | |
| tail + Q_sum | 0.070 | tail adds +0.015 (15/15, p 6e-5); Q_sum adds +0.008 (14/15) |
| + DA not explained by the tail | 0.070 | adds +0.0004 (7/15, p 0.80) |

**(c) RT has limited power to see the DA tail itself** (`m12_reward_tail.md` §1).
- The within-session DA–RT slope (−0.066 log RT per z) times the tail's decay after a reward (−0.46 z) predicts
  RT only 2.6% slower at long intervals.
- RT after a reward stays 0.10–0.15 log units faster than after no reward at every interval, while the DA gap
  shrinks eightfold. At that slope, the DA gap accounts for 26% of the RT gap at 5–6 s and 3% at 20–60 s.

**Answer to Q4.**
- The part of pre-cue DA that predicts RT is the reward-driven tail. What remains of DA after the tail has no
  relation to RT.
- The tail predicts RT as well as the model's value, and adds to it. So does reward history counted in seconds:
  the tail is built from outcome times alone.
- The RT benefit of a reward lasts longer than the DA tail.

## What this means for "pre-cue DA represents value"

- **A leaky sum of rewards with τ of a few trials is a value estimate:** an exponentially weighted reward rate.
  At this level, "pre-cue DA is the reward response decaying" and "pre-cue DA encodes value" describe the same
  quantity. The data fit both; they do not say which is the better description.
- **What would separate them:**
  - whether the decay is set in seconds (a response decaying) or in trials (a value update). The tail adds to
    trial-based Q (Q4b), which favours real time. But Q was fitted to choices, not to RT or DA, so the fair test
    is still to do: fit the DA level and RT with a reward kernel in seconds against one in trials, held out.
  - the history dependence (a reward after a reward leaves a bigger tail), which an update rule could predict
    and a fixed response could not.
- **DA and RT:** the data are consistent with "DA tracks value, and value invigorates". They cannot show that the
  DA level itself sets RT:
  - anything that follows rewards with this time course would predict RT equally well;
  - RT's reward benefit outlasts the DA tail;
  - DA's own deviations from the tail don't predict RT.

**Alternative explanations, across the module:**
- **Licking after reward** would be folded into the reward kernel at 5–7 s. Test: add lick-bout events or ME.
- **The larger tail for a reward after a reward** could be a larger outcome response rather than a slower decay.
  Test: S-4 response size by previous outcome.
- **Engagement:** engaged stretches have short ITIs (more tail overlap), more rewards and faster RTs. Only a
  linear within-session trend is removed.
- **Measurement noise in DA** makes the left-over DA mostly noise, so a small DA-specific RT effect could hide there.

## Open

1. Seconds vs trials: reward kernels in seconds and in trials, fitted to DA and to RT, compared held out.
2. Response size × previous outcome, to separate a larger response from a slower decay (the history-split result).
3. Lick bouts or ME as extra events in the impulse model.
4. The same analysis for medial NAc with more mice, if any (2 mice now: slower kernel, τ ≈ 29 s).

## Choices I made (main line)

Each is listed in full in its detail document. These are the ones that could matter:

- **Event times:** outcome time, and the go cue for no-response trials. Alternative: lick times, which shift τ by
  about a bout length.
- **All trials enter the impulse model as events,** with no engagement filter. Alternative: M-12's included set
  only. That would change mainly the long-lag baseline.
- **Drift:** a linear trend per site-session. A spline could take up part of the ~20 s component.
- **The tail is a held-out prediction,** so it carries no measurement noise. Comparing it with measured DA (Q4b) is
  then partly a comparison of noise-free against noisy. That is the point of the "DA not explained by the tail"
  term.
- **Mice are the unit of every test** (Wilcoxon over mice). Sites are averaged within a mouse.
- **Medial NAc (2 mice) is shown, never interpreted.**

---

# Supplement: the `fip_19` port and the first controls

These sections are the record of the port and of analyses that the tail models superseded or that turned out
less informative: the mediation and τ scan, the cue response on slow trials, and the log-time and pre-cue ME
controls. Their numbers are unchanged.

### Files of the port

- `code/dane/analysis/precue_state.py` (module), `code/dane/fig/fig_precue_state.py`
- `code/dane/shared/signal.py`: added `rank_corr_shift_null` and `running_median_detrend`,
  copied unchanged from the flat `signal_utils` (generic per-trial helpers; no existing function changed)
- `docs/dane_ports/m12_precue_state_check.py` (+ `.csv`): the notebook check
- `docs/dane_ports/m12_trial_table_compare.py` (+ `.csv`): the module's per-trial values against the S-4 table

`readiness_vigor`'s `trial_outcomes`, `engaged_through` and `reward_history` are copied unchanged
into the module, not into `shared/behavior.py`. They carry fip_19/kin_09's inclusion rules
(reward before the choice, the trial after any unusable outcome, the engaged part), which differ from
the S-4 table's flags. Putting a second set of outcome flags in `shared/` would make two definitions
of "kept".

### S1. Section map of the `fip_19` port

| fip_19 | module | averaging unit (as fip_19) and why |
|---|---|---|
| §2 data, trial types (cells 5–7) | `select_pairs` / `select_sites`, `load`, `session_trials`, `build_tables` → `counts`, `trials.parquet`, `site_trials.parquet` | per trial |
| §3 lick RT, ME-onset latency (cell 9) | `readiness_measures` → `readiness`, `readiness_animals`; `plot_rt_hist`, `plot_me_latency_hist`, `plot_rt_me_latency` | RT quantiles pooled over included trials (a description of the trials). The log RT × log ME-latency r is fit per session and averaged per animal, because the question is within-animal, trial to trial |
| §4 pre-cue × readiness (cells 11–12) | `coupling`, `summarize` → `pre_rt`, `pre_rt_summary`, `pre_rt_sign_counts`; `plot_precue_vs_rt` | detrended r per session (the relation is trial to trial within a session, and the shift null is within a session). Then session → site → animal mean, Wilcoxon across animals, so every animal weighs the same. "Coupled" (in the tables below) means a site-session whose detrended correlation is significant against its own shift null (p < 0.05); the count is tested against the 5% expected by chance with a binomial test |
| §5 τ scan (cell 14) | `tau_scan` → `tau_profile`, `best_tau`, `TAU`; `plot_tau` | R² per session, mean per animal, best τ per animal, then the median over animals (one τ per animal, so animals with many sessions do not set it) |
| §5 mediation (cells 15–16) | `mediation`, `mediation_summary`; `plot_mediation` | paths per session (within-session regression), session → site → animal, Wilcoxon on animals; indirect / total = ratio of the animal means |
| §6 cue traces (cell 18) | `cue_traces`; `plot_cue_traces` | session mean (≥ 5 trials per RT bin) → site → animal, mean ± SEM over animals |
| §6 cue response × RT (cell 19) | `cue_rt`, `cue_rt_summary` | as §4 |
| §6 RT ~ pre + cue (cell 20) | `tonic_phasic` | as §5's mediation |
| §7 numbers (cell 22) | `numbers_table` → `numbers.csv` | — |
| (new) step 2 | `control_coupling`, `control_mediation`, `covariate_relations` → `control_*`, `covariate_relations_summary`; `plot_controls` | as §4 / §5 |

Site → animal: under the pair rule each animal has one latNAcc and one PL site, so this is fip_19's
session → animal mean exactly (verified). Under the site rule an animal can have two sites of a region
(latNAcc L and R). Their session means are averaged per site first, then the animal's sites are
averaged, so every animal still weighs the same.

Random draws: one generator (seed 0) in the notebook's order. That is §4's shift nulls, then the
jitter of cell 12's strip plot (the module takes those draws in `run`, without drawing), then §6's
shift nulls. Step 2 uses its own generator (seed 1), so the port's numbers do not depend on it.

### S2. Check on the 3ch mice (800886, 818585, 818586)

A = fip_19's cells run with the flat modules on `DANE_3channels_curated`, the notebook's grid
(−5 s / +10 s around the go cues) and its generator. B = `precue_state` with `select_pairs`,
`NOTEBOOK_WINDOW` and the pair rule's joint signal step.

n: session table 183 sessions / 8 mice → 38 same-side pair sessions / 5 mice. 820688 and 820691
are dropped (1 pair session each), leaving 36 sessions / 3 mice. Of these, 33 have usable bottom-camera ME.
Trials: 17,509 → responded 15,764 → outcome usable 15,624 → previous outcome usable 15,492 →
engaged 15,476 → RT ≥ 30 ms 15,449 → pre-cue DA and NE 15,449 → session ≥ 50 trials 15,449
(36 sessions, 3 mice). A and B agree at every step.

**Result: 101 of 101 compared quantities match** (`m12_precue_state_check.csv`), with no NaN mismatches:

| section | quantities | values compared | max \|diff\| |
|---|---|---|---|
| §2 counts and every per-trial column (outcomes, RT, ME latency, ME before cue, lick before cue, engaged, include, reward history, previous reward; DA/NE pre, peak, latency, cue response) | 37 | 507,777 | 1.5e-13 |
| §3 RT and ME-latency numbers, per-animal r and lead | 11 | 13 | 0 |
| §4 per-session r, p, n and the summary (coupled counts by sign, binomial p, animal mean r, Wilcoxon p) | 11 | 778 | 0 |
| §5 τ profile, best τ, TAU, per-session paths, summary | 21 | 815 | 1.2e-15 |
| §6 cue traces, per-session r, p, n, summary, RT ~ pre + cue table | 21 | 1,770 | 8.9e-16 |

The shift-null p-values match exactly, so the draw order is the notebook's. The largest difference,
1.5e-13, is in the per-trial z-scored values: the dane loader z-scores each trace once and
`trial_measures` z-scores it again (float noise).

3ch numbers (B = A): DA pre × log RT, animal mean r −0.229 (0/3 positive; 33/36 sessions
coupled, all negative). NE −0.004 (9/36 coupled: 1 +, 8 −). Mediation, reward history τ = 4: DA a
+0.33, b −0.086, indirect/total 0.091; NE 0.004.

### S3. Default run of the port: DANE_bilateral, site rule per signal

Command: `python -m analysis.precue_state --data-dir /root/capsule/data/DANE_bilateral/ --me-root
/root/capsule/data/fip_motion_energy_aligned --out-dir /root/capsule/scratch/dane/m12 --n-jobs 5`.
Outputs are in `/root/capsule/scratch/dane/m12/precue_state/`.

n: 296 sessions / 15 mice, 258 of them with usable bottom-camera ME. Sites (≥ 5 sessions, every session
with the channel counts): 40 candidates → 38 kept: latNAcc 24 (15 mice), medNAcc 2, PL 12 (10 mice).
Dropped: 809487 PL(R) (1 session) and 809491 latNAcc(L) (3).
Trials: 143,839 → responded 134,512 → outcome usable 133,351 → previous usable 132,257 →
engaged 132,139 → RT ≥ 30 ms 131,561 (296 sessions; every session has ≥ 50). Per site, with the
pre-cue level and ≥ 50 trials: latNAcc 198,873 trials (454 session × site rows, 296 sessions,
15 mice); medNAcc 29,349 (62, 2 mice); PL 63,312 (142 session × site rows, 132 sessions, 10 mice).
The first trial of each session drops out under the stored grid, because its −1…0 s window starts before the
grid (1 trial per session × site; the notebook's padded grid kept it).
poor_model_fit: 10 flagged sessions (8 mice) are among those read. No section uses model latents, so none is dropped
(see below).

Headline numbers (animal mean, Wilcoxon on animals):

| measure | latNAcc DA | PL NE | medNAcc DA |
|---|---|---|---|
| §4 pre × log lick RT, all trials | r −0.127, 0/15 positive, p 6e-5; 261/454 coupled (7 +, 254 −) | r +0.003, 6/10, p 0.92; 56/142 coupled (28 +, 28 −) | −0.069, 0/2 |
| §4 same, no ME onset −1–0 s | −0.126, 0/15, p 6e-5 | +0.002, 6/10 | −0.070 |
| §4 pre × log ME-onset latency | −0.059, 3/12 positive, p 0.016 | +0.021, 6/9 | −0.074 |
| §5 mediation, reward history τ = 6: total / a / b / indirect/total | −0.184 / +0.224 / −0.061 (14/15 < 0) / 0.081 | −0.215 / +0.027 (p 0.04) / +0.013 (p 0.70) / 0.012 | −0.262 / +0.158 / +0.003 / −0.003 |
| §5 same, previous trial rewarded | −0.173 / +0.258 / −0.059 / 0.099 | −0.191 / +0.043 / +0.015 / 0.024 | — |
| §6 0–0.3 s cue response × log RT, RT > 0.3 s | −0.053, 4/14 positive, p 0.049 | +0.008, 5/8 | −0.047 |
| §6 RT ~ pre + cue, all trials: b_pre / b_cue | −0.123 / −0.097 (0/15 positive) | +0.014 / +0.014 | — |

Readiness: lick RT median 161 ms (IQR 116–249), 14.5% of trials > 0.3 s. In the ME sessions an ME onset
falls within 1 s after the cue on 21% of trials, and from −1 to 0 s before the cue on 2.5%. Log RT × log ME
latency r +0.19 (animal mean, 12 animals). The ME onset comes 149 ms after the first lick (median over animals).
TAU = 6 (best τ per animal: 1.5–32).

Pair rule on DANE_bilateral for comparison (`precue_state_pairs/`; 127 sessions / 10 mice, 56,645
trials): DA −0.135 (0/10), NE −0.005 (5/10), DA indirect/total 0.060. The site rule adds 5 mice
to DA and sessions to both, with the same sign and size.

Figures (`/root/capsule/scratch/dane/m12/precue_state/`): `readiness_measures.png`,
`precue_vs_rt.png`, `reward_mediation.png`, `cue_response_slow_trials.png`, `controls.png` (+ pdf).

Compared with fip_19's saved results (97 sessions, 9 animals): DA r −0.15 → −0.127 here, 9/9 → 0/15
positive. NE ≈ 0 with mixed signs in both. DA indirect/total 9–13% → 8–10%. NE ~1% in both.
"Early cue response does not predict RT on slow trials": NE still does not. DA reaches p 0.049 here
(−0.053, 4/14), weak.

### S4. poor_model_fit (Matt, 2026-12-07)

The option is `drop_poor_model_fit=True` (default) with `poor_fit_scope="model"`. fip_19 uses no model
latent: the reward history is the exponentially weighted *earned reward*, and the other reward term is the
previous outcome. So the default drops nothing, and it logs the 10 flagged sessions (8 mice).
As a sensitivity check, `poor_fit_scope="all"` drops them from every section
(`precue_state_poorfit_dropped_all/`). That leaves 286 sessions / 15 mice and 127,355 trials. Per site:
latNAcc 437 session × site rows, PL 137, medNAcc 61.

| | kept (default) | dropped everywhere |
|---|---|---|
| DA pre × log RT | −0.1266 (0/15), 261/454 coupled | −0.1265 (0/15), 247/437 |
| NE pre × log RT | +0.0026 (6/10), 56/142 | +0.0024 (6/10), 57/137 |
| DA mediation a / b / indirect/total | 0.224 / −0.061 / 0.081 | 0.225 / −0.060 / 0.080 |
| NE indirect/total | 0.012 | 0.012 |
| TAU | 6 | 6 |

Nothing changes beyond the third decimal.

### S5. First controls: pre-cue ME and log time since the last outcome (superseded for DA by the tail models)

Covariates:

- **Pre-cue ME**: bottom camera, `floor_sd` scale, mean −1…0 s before the go cue.
- **Time since the last outcome**: go cue − the outcome of the last responded trial, log s. Median 7.7 s,
  5th–95th percentile 5.2–18.3 s, minimum 5.0 s.

Both covariates are detrended with the same 50-trial running median as the pre-cue level and RT. They
are then partialled out of both series by least squares before the rank correlation and shift null
(new generator, seed 1), or added to all three mediation regressions. Each covariate set is fit on the
same trials, together with a no-covariate fit on that subset. Two subsets: all sessions (time since outcome only),
and sessions with ME (392 latNAcc / 119 PL session × site rows).

How the covariates relate to the pre-cue level and to RT (detrended r per session, animal mean):

| | DA latNAcc pre | NE PL pre | log RT |
|---|---|---|---|
| pre-cue ME | +0.053 (12/15, p 0.026) | **+0.572 (10/10, p 0.002)** | +0.02 to +0.03 (n.s.) |
| log time since last outcome | **−0.179 (0/15, p 6e-5)** | −0.017 (n.s.) | **+0.11 (15/15; 10/10)** |

Pre-cue level × log RT with the covariates partialled out (sessions with ME; animal mean r):

| covariates | DA latNAcc | NE PL |
|---|---|---|
| none (this subset) | −0.129 (0/15); 224/392 coupled | +0.013 (6/10); 50/119 coupled (23 +, 27 −) |
| pre-cue ME | −0.133 (0/15); 233/392 | −0.013 (4/10); **23/119** (9 +, 14 −) |
| time since outcome | −0.106 (0/15); 187/392 | +0.013 (6/10); 51/119 |
| both | −0.109 (0/15, p 6e-5); 200/392 | −0.024 (2/10, p 0.08); 24/119 |

On all sessions, time since outcome moves DA from −0.127 to −0.105 (0/15 positive in both).

Mediation, reward history (sessions with ME): DA indirect/total 0.088 (none) → 0.092 (ME) →
0.066 (time since outcome) → 0.069 (both). b: −0.064 → −0.047 (both; 12/15 < 0, p 0.0009). a stays
+0.22. NE: a goes from +0.023 (p 0.05) to −0.023 (ME) and −0.019 (both). The small positive "reward raises
pre-cue NE" effect follows pre-cue ME. NE indirect stays ~0.

Reading:

- **Superseded 2026-12-07 (`m12_reward_tail.md`): the time-since-outcome control below was too weak.**
  A log-time covariate removes the tail's time course but not its outcome-dependent size. Pre-cue DA is
  mostly an exponential tail of the last outcome response (τ ≈ 6 s, ~6× larger after a reward, scaled
  by the response size) plus the reward two trials back. Removing those leaves no relation to RT
  (r −0.126 → −0.008, 9/15 mice negative, p 0.42). The paragraph below is kept as the record of
  the first control.
- **DA.** Pre-cue DA predicts the next RT beyond both controls: r −0.11 with both partialled out,
  0/15 animals positive. About a sixth of the coupling, and about a quarter of the mediated reward
  effect, goes with time since the last outcome. Longer gaps lower pre-cue DA (r −0.18) and slow
  the response (+0.11). This matches the plan's worry that the pre-cue level carries the previous
  outcome's tail, or a general elapsed-time effect. Pre-cue ME explains none of the DA coupling.
  Alternative explanation: time since outcome is set by the task's ITI draw and by the animal's licking
  after the outcome. Both could change arousal and RT through paths other than DA, and the log-linear
  term may not capture the shape of the tail (a decay with outcome-specific time constants would).
- **NE.** Pre-cue PL NE tracks pre-cue movement closely (r 0.57 within session). About half of the
  sessions where NE was coupled to RT stop being coupled once pre-cue ME is partialled out (50 → 23 of
  119; still ~4× the 5% chance rate). Across animals, NE pre × RT stays ≈ 0. So NE's session-level
  coupling to RT is largely movement-linked. Alternative explanation: ME and LC-axon calcium may share a common
  arousal source, and the camera ME may be a noisy proxy for it. Partialling ME then removes arousal
  variance, not a movement artefact.

### S6. Can the S-4 trial table replace the per-trial computation?

`m12_trial_table_compare.py` compares the default run's per-trial values with
`/root/capsule/scratch/dane/s4/trial_table` (its `rt_me` is not used):

| quantity | trials compared | max \|diff\| | where they differ |
|---|---|---|---|
| pre-cue level per site (`baseline_precue`) | 318,516 | 6e-13 | 734 trials where the table has a value and the module NaN: the first trial of a session, whose window runs past the grid start. The table averages the part inside, the module returns NaN. None is an included trial |
| pre-cue ME (`ME_bottom` `baseline_precue`) | 124,644 | 5e-12 | same first-trial case (288) |
| go cue, RT (`response_time` vs choice − go cue), time since last outcome | 143,839 / 134,512 / 143,112 | 0 | — |
| responded; fip_19's usable & previous usable & responded vs the table's `kept` | 143,839 | identical sets | on this asset, reward before choice and the trial after it never occur outside the table's auto-water flags |

So the table could supply the pre-cue levels, pre-cue ME, RT and time since outcome; only the first
trial of each session would differ, by being kept with a partial window. The module still computes
these itself, because it also needs pieces the table lacks: the peak and latency in 0–1.5 s, the 0–0.3 s
cue response, the notebook-grid check, the engaged-part flag and ME-onset latency. Switching would change no
reported number beyond float noise.

### S7. Not ported, or changed

- Nothing of fip_19 is left out. The notebook's markdown result text is not reproduced. Its printed
  per-animal sign-count table is `pre_rt_sign_counts.csv`.
- The ME-onset latency (§3, §4's second readiness measure and the "no ME onset" trial set) uses the
  shared ME-onset detection, which is under investigation by another agent. The port reproduces the
  notebook's onsets exactly, but if the onset rule changes, these numbers change.
- `numbers.csv` keeps fip_19's §7 lines as columns (value, p, detail), not as printed sentences.

### S8. Choices I made in the port and first controls

- **Site rule per signal (default)**: every session with the channel counts toward a site (ME not
  required). Each site's own pre-cue level is the signal step, not "DA and NE both present"
  (that is the pair rule's, kept for the check). Alternative: count only sessions with ME, as M-3 does.
  This mainly matters for the ME-latency rows, which are restricted to ME sessions anyway.
- **medNAcc included** as its own region (2 mice, 62 session × site rows). It is shown but not
  interpretable across animals (Wilcoxon minimum p 0.5).
- **Site → animal averaging** when an animal has two sites of a region. The alternative is pooling
  sessions within animal across sites, which would weight hemispheres by session count. 9 of the 15 mice
  have both latNAcc sides, so the choice changes the weights; the two were not compared.
- **`MIN_TRIALS` = 50 per session × site** under the site rule; fip_19 applies it per session. The same
  under the pair rule.
- **τ scan and §3** use the behaviour-only inclusion under the site rule. fip_19 also required both
  pre-cue levels. Under the stored grid the difference is the trials without a pre-cue level (the
  first trial of a session).
- **Time since the last outcome** = from the last *responded* trial's outcome, log seconds. Alternatives:
  only the previous trial (NaN after a no-response trial), raw seconds, or an exponential tail per
  outcome type. The log form is a guess at a decaying tail, and it could matter for how much of DA's
  coupling it absorbs.
- **Covariates detrended** like the pre-cue level and RT, then partialled linearly. Alternative: partial on
  ranks. This is probably minor.
- **Step-2 null** from a separate generator (seed 1), so the port's p-values stay the notebook's.
- **poor_model_fit**: the default scope only applies to model-latent sections. There are none here, so
  nothing is dropped; the "all" scope is reported as a sensitivity check (no change).
- **Stored grid** (default) instead of the notebook's padded grid. It loses the first trial of each
  session (its pre-cue window starts before the data) instead of filling it with the first sample.
