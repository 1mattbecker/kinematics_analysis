# Stage 5: do DA and NE co-vary trial by trial, beyond what task and movement predict?

> **Rerun 2026-12-17 (I-5, branch `remote/dane-r-rerun`)** from the integrated `remote/dane-movement`, default settings: 108 s. All 52 stored tables identical (`docs/dane_reorg/compare_rerun_2026_12_17.csv`). Figures unchanged (byte-identical). The numbers below stand.

_2026-12-11. Entry point `code/dane/analysis/trial_coupling.py`; figure script `code/dane/fig/fig_trial_coupling.py`.
Outputs in `/root/capsule/scratch/dane/reorg/trial_coupling/`; figures also in
`docs/dane_results/figures/stage5/`. Equivalence script `docs/dane_reorg/equiv_trial_coupling.py`._

## Which coupling this stage is about

"DA–NE coupling" has several meanings (`docs/dane_consolidation.md`, section 6). This stage covers one of them as
its main question: **trial response size, within outcome**. On each trial we measure how large the DA and the NE
response to the outcome is, and ask whether a trial with a larger DA response than usual (for that outcome) also
has a larger NE response than usual. This is the only test of coupling *beyond* what the task predicts, because
comparing within outcome removes the shared reward response. Three other meanings appear here as supporting
results: **response timing** (do the peaks move together?), **pre-cue level** (slow co-drift before the cue), and
**tuning** (do sessions with a stronger DA RPE response also have a stronger NE one?). Continuous correlation and
coherence over the whole session belong to **stage 2**; the split of that continuous covariance into task and
movement parts, and the residual continuous correlation, belong to **stage 3**. Transients are a supporting section
of stage 2 (section 6 there) and are not repeated here.

## Answer in brief

1. **Given task and movement, DA and NE response sizes co-vary weakly, r ≈ 0.1, in five of six windows.**
   With movement (ME, two terms, and licks), RPE and trial position partialled out, the within-outcome r is
   0.07–0.11 in every window except `data_A` rewarded (0.046) (0–2 s: 0.095 rewarded, p .002; 0.079 unrewarded,
   p .014; 10 mice). Under the three baseline conventions it is 0.08–0.13 at 0–2 s and 0.10–0.14 at 0.33–1 s
   (p ≤ .014): the size moves by up to a third with the convention, the conclusion does not (sections 3 and 4).
   "Given" is not "after removing a confound": with post levels the covariates *raise* the 0–2 s r (0.037 →
   0.122), a suppression.
2. **Without covariates the number depends on the window and the baseline convention.** At 0.33–1 s it is
   0.13–0.17 rewarded and 0.10–0.13 unrewarded under every convention, in 8 to 10 of 10 mice. At 0–2 s the change r
   is 0.093 / 0.096, about two thirds of which involves the pre-cue levels, and the r of post-outcome levels is
   0.04 / 0.06, not significant (section 2). So the 0–2 s raw coupling is weak and convention-dependent; the
   0.33–1 s coupling is not.
3. **Movement shares 0 to 30 % of the coupling at 0.33–1 s, depending on convention and outcome, and none at
   0–2 s.** The 30 % (CI 7–48 %) is one cell (change convention, rewarded); in the other five cells at 0.33–1 s
   (post, post_adj; unrewarded) the interval includes 0. RT, RPE
   and trial position share none. ME on its own appears to remove most of it only because ME stands in for licking
   (section 3).
4. Supporting (section 6): on rewarded trials the DA and NE peak times co-vary (ρ 0.09, 10 of 10 mice, with every
   covariate set), which may be the size coupling seen through the 3 Hz filter; no timing coupling detected on unrewarded trials
   (ρ −0.03, p .63, 10 mice).
   Pre-cue levels do not co-vary trial by trial (r 0.04, n.s.) and co-drift over 20-trial means (r 0.12).
   Sessions with a larger DA coefficient do not have a larger NE coefficient, except weakly for RPE on rewarded
   trials.

**Why stage 3 finds r 0.008 after the task model.** Stage 3's residual r (0.008, not detected, 10 mice) is the
zero-lag correlation of the continuous 20 Hz samples after a task model, over the whole session. Most of those
samples lie between trials, so it is dominated by moment-to-moment variance there, and it has a negative slow part
(−0.085 over 2–10 min). This stage correlates one number per trial, the response size after the choice, across
trials within an outcome. Stage 3's model gives every outcome of a kind the same response, so the trial-to-trial
size differences measured here are a small part of its residual variance. The two numbers measure different
things and do not contradict each other (stage 3, section 4).

What r ≈ 0.1 could be instead of a DA–NE link: a movement these covariates measure poorly (tongue and jaw are not
in the set); a shared measurement term (both fibres in one head, one patch cord; the isosbestic channel was not
examined); a task variable the model RPE does not capture.

## Terms

- **DA**: dopamine release in lateral nucleus accumbens (dLight). **NE**: LC axon activity in prelimbic cortex
  (axonal GCaMP). Both 20 Hz, z-scored per session, low-pass filtered at 3 Hz (forwards and backwards) before we see
  them. **ME**: bottom-camera motion energy, in SDs above the session floor (the 1st percentile; stage 1).
  **Licks**: lick counts from the S-4 trial table (version 2: 40 ms refractory filter, each trial's choice lick
  kept).
- **Window**: the time after the choice lick over which a response is averaged. Primary 0–2 s, split into 0–0.5 s
  and 0.5–2 s. Sensitivity: 0.33–1 s and 0.33–1.5 s (Rachel's windows) and `data_A` (chosen per region from the
  data, stage 4's trial table; chosen on these data, so its p values are given but it is not an independent test,
  review T-2).
- **Pre-cue level**: mean over −1 to 0 s before the go cue (the S-4 table's `baseline_precue`), as in stages 4
  and 6.
- **Conventions** for "response size":
  - *change* = window mean − pre-cue level (the old M-7 and fip_15 measure);
  - *post* = window mean, no baseline;
  - *post_adj* = window mean with the signal's **own** pre-cue level partialled out (regressed out of DA and of NE
    separately). Stage 4's `post_adj` has the same idea but another estimator: there the pre-cue level is a
    covariate in the RPE model; here it is regressed out of each signal before the correlation.
- **Coupling r**: within one session and one outcome, the Pearson r of DA and NE response sizes across trials
  (partial r when covariates are given; Spearman for timing). Sessions with fewer than 11 + k trials (k = largest
  covariate count in the group) give no r. Summary: session → mouse mean → Wilcoxon signed-rank over the 10 mice.
- **Covariate sets** (the same trials for every set in a group):
  ME = ME window level and ME pre-cue level (two terms); licks = lick count in the window; ME + licks ("movement");
  RT = response time; RPE = model RPE of the trial; position = trial position in the session (slow drift);
  all = movement + RPE + position, without RT; all + RT.
- **Share removed** = 1 − mean partial r / mean raw r over mice, 95 % bootstrap over the 10 mouse means (2000 draws; not hierarchical: sessions are not resampled within mice). "Removed"
  means "shares variance with": a covariate that removes coupling may be a cause, a consequence or a correlate.

## n at every filter

| Step | Sessions | Mice | Trials |
|---|---|---|---|
| DANE_bilateral session table | 296 | 15 | |
| same-side DA + NE pairs (session × side) | 134 | 10 | |
| pair rule: one side per mouse, ≥ 3 sessions | 127 | 10 | |
| S-4 trials of the pair sessions | 127 | 10 | 62,907 |
| kept (responded, no auto water, not the trial after it) | 127 | 10 | 57,173 |
| `poor_model_fit` sessions out (4) | 123 | 10 | 55,196 |
| RPE present; no flat-RPE session | 123 | 10 | 55,196 |
| DA and NE pre-cue and every window value finite | 123 | 10 | 54,998 |
| bottom-camera ME usable, ME values finite; RT and licks finite = **analysis set** | 104 | 10 | 46,398 |
| rewarded / unrewarded | 104 | 10 | 22,342 / 24,056 |
| side-camera sensitivity (side ME usable) | 75 | 9 | 16,280 / 18,036 |
| pre-cue level coupling (kept, poor fit out, both pre-cue levels and Q_sum) | 123 | 10 | 55,008 |
| timing, rewarded: kept / DA reward peak valid / NE peak valid / both | 127 | 10 | 27,438 / 20,880 / 23,177 / 17,932 |
| timing, unrewarded: kept / DA dip valid / NE peak valid / both | 127 | 10 | 29,735 / 11,917 / 22,422 / 9,258 |
| timing coupling in the analysis set, rewarded / unrewarded (dip vs NE) | 103 / 95 | 10 | 14,907 / 7,336 |

Stage 4's decoding section reaches the same 46,398 trials with the ME filter applied before the trial filters
(127 → 106 → 104 sessions); here the trial filters come first (127 → 123 → 104), so the middle rows differ.

Every size measure gives an r in all 104 sessions (median 224 rewarded, 244 unrewarded trials per session).
Full tables: `counts.csv` in the output folder.

## 1. Raw: the scatter and the per-session r (primary) — `fig_raw.png`

![raw](figures/stage5/fig_raw.png)

Within one outcome, DA and NE response sizes form a round cloud in each session; the coupling is weak and visible only
in the distribution of r over sessions. Per-session r, 0–2 s (104 sessions):

| Convention | Rewarded: median r, share > 0 | Unrewarded: median r, share > 0 |
|---|---|---|
| change | 0.096, 68 % | 0.093, 63 % |
| post | −0.009, 49 % | 0.035, 58 % |
| post_adj | 0.063, 60 % | 0.081, 64 % |
| pre-cue level | 0.006, 52 % | −0.006, 48 % |

At 0.33–1 s the change r is larger (median 0.165 rewarded, 87 % of sessions > 0; 0.116 unrewarded, 79 %).

*Alternative:* each session's r has a standard error of ~0.07 at n ≈ 230, so most of the spread across sessions is
sampling noise, not differences between sessions.

## 2. Pre-cue, post, change: how much of the coupling is pre-cue level coupling? (primary) — `fig_triple.png`

![triple](figures/stage5/fig_triple.png)

Mouse-mean r (Wilcoxon p, mice > 0 of 10), analysis set:

| | 0–2 s rewarded | 0–2 s unrewarded | 0.33–1 s rewarded | 0.33–1 s unrewarded |
|---|---|---|---|---|
| r of pre-cue levels | 0.031 (.38, 6) | 0.051 (.32, 7) | same | same |
| r of post levels | 0.037 (.43, 5) | 0.062 (.13, 7) | 0.131 (.002, 10) | 0.102 (.014, 8) |
| r of changes | **0.093 (.014, 8)** | 0.096 (.16, 8) | **0.170 (.002, 10)** | 0.119 (.014, 8) |
| r of post, own pre-cue partialled | 0.079 (.11, 6) | 0.088 (.084, 8) | 0.170 (.002, 10) | 0.126 (.014, 8) |

The change r splits exactly into four terms, each a covariance scaled by the SDs of the two changes:
r_change = (DA post × NE post) − (DA post × NE pre) − (DA pre × NE post) + (DA pre × NE pre).

| Term (contribution to r_change) | 0–2 s rew | 0–2 s unrew | 0.33–1 s rew | 0.33–1 s unrew |
|---|---|---|---|---|
| post × post | 0.030 | 0.038 | 0.111 | 0.071 |
| − DA post × NE pre | +0.018 | −0.027 | +0.032 | −0.008 |
| − DA pre × NE post | +0.030 | +0.050 | +0.018 | +0.029 |
| pre × pre | 0.015 | 0.036 | 0.008 | 0.028 |
| = r_change | 0.093 | 0.096 | 0.170 | 0.119 |

(Mouse means of each term; their sum matches r_change to rounding.)

**Answer.** Pre-cue level coupling itself is small and not significant (r 0.03 / 0.05). Its direct share of the
change coupling is the pre × pre term: **16 % (rewarded) and 38 % (unrewarded) at 0–2 s; 5 % and 24 % at
0.33–1 s.** But the change measure takes a further share from the two cross terms: a trial with a high DA pre-cue
level tends to have a lower NE post level (and, on rewarded trials, a high NE pre-cue level a lower DA post level),
which the subtraction turns into positive coupling. At 0–2 s rewarded the cross terms give 0.048 of 0.093 (52 %),
more than the post × post term (0.030); unrewarded they give 0.023 (24 %).
Removing each signal's own pre-cue level properly (post_adj) leaves 0.079 / 0.088 at 0–2 s, not significant over
mice (p .11 / .084), and 0.170 / 0.126 at 0.33–1 s (p .002 / .014). So at 0–2 s, about two thirds of the headline
change coupling (pre × pre plus the cross terms: 68 % rewarded, 62 % unrewarded) involves the pre-cue levels rather
than co-variation of the post-outcome levels; at 0.33–1 s the post × post term carries 65 % (rewarded) and 60 %
(unrewarded), and post_adj equals or exceeds the change r, so the coupling is in the responses themselves.

*Alternative:* the negative cross terms may come from value: high value raises DA's pre-cue level (section 6) and
lowers the outcome response (RPE), so the cross terms could be a task effect, not a DA–NE link. Stage 6 (section 5)
shows that DA's pre-cue dependence on value is mostly the tail of recent rewards in seconds; its test cannot separate
that recency from value. The RPE covariate (section 3) removes little of the change r, which argues against a task
effect only partly, because RPE is the model's estimate, not the true value.

## 3. What removes it (primary) — `fig_removal.png`, `fig_removal_033_1.png`

![removal](figures/stage5/fig_removal.png)

Change convention, 0–2 s, the same trials for every set (partial r, p, share removed with 95 % CI):

| Set | Rewarded | Unrewarded |
|---|---|---|
| none | 0.093 (.014) | 0.096 (.16) |
| ME (two terms) | 0.018 (.63), 81 % [38, 147] | 0.070 (.037), 27 % [−116, 105] |
| licks | 0.073 (.037), 21 % [−8, 49] | 0.063 (.32), 34 % [21, 109] |
| ME + licks | 0.106 (.002), −14 % [−141, 22] | 0.080 (.020), 17 % [−150, 63] |
| RT | 0.106 (.014), −14 % | 0.098 (.084), −2 % |
| RPE | 0.095 (.020), −2 % | 0.087 (.13), 9 % |
| position | 0.114 (.010), −23 % | 0.108 (.13), −13 % |
| all, no RT | 0.095 (.002), −3 % [−113, 37] | 0.079 (.014), 17 % [−169, 68] |
| all + RT | 0.097 (.004), −5 % | 0.077 (.020), 20 % |

![removal 0.33–1 s](figures/stage5/fig_removal_033_1.png)

Change convention, 0.33–1 s:

| Set | Rewarded | Unrewarded |
|---|---|---|
| none | 0.170 (.002) | 0.119 (.014) |
| ME (two terms) | 0.086, 49 % [30, 68] | 0.092, 23 % [−34, 54] |
| licks | 0.124, 27 % [9, 40] | 0.088, 27 % [22, 42] |
| ME + licks | 0.119 (.002), 30 % [7, 48] | 0.100 (.002), 16 % [−49, 48] |
| RT / RPE / position | 0.177 / 0.169 / 0.186: −4 % / 0 % / −10 % | 0.116 / 0.115 / 0.131: 3 % / 3 % / −10 % |
| all, no RT | 0.114 (.002), 33 % [13, 52] | 0.105 (.004), 12 % [−66, 45] |
| all + RT | 0.117 (.002), 31 % | 0.098 (.004), 18 % |

**Result.** No set removes the coupling. In the primary window, movement, RT, RPE and position together share
almost none of its variance (rewarded −3 %, unrewarded 17 %, both CIs spanning 0); the partial r stays 0.095 and
0.079, now significant over mice in both outcomes (p .002, .014). The partial r rises when movement is partialled
out (0.093 → 0.106 with ME + licks, rewarded); that fits covariates removing noise and also fits suppression
(movement relates to DA and NE with opposite signs, section 6e); these tables do not separate the two. At 0.33–1 s,
movement shares 30 % of the rewarded coupling under the change convention (CI 7–48 %), and 0–25 % with CIs
including 0 under post and post_adj and on unrewarded trials; the rest (r 0.114–0.119) remains in 10 of 10 mice. RT, RPE and position share none of it in either window.

**ME alone vs ME + licks (a suppression effect).** ME alone removes 81 % of the rewarded coupling at 0–2 s, but
adding licks brings it back (−14 %). Section 6 shows why: DA shares variance mostly with licks (median within-session
r 0.42, rewarded, 0–2 s) and NE mostly with ME (0.25 rewarded, 0.45 unrewarded), and ME and licks are correlated
(0.47). Partialling ME alone takes out of DA the part of licking that ME carries, which looks like removal; partialling
both separates the two paths. ME alone therefore overstates what movement explains; we read ME + licks.

**Post convention.** With post levels the covariates *raise* the coupling at 0–2 s (rewarded 0.037 → 0.122 with
all, p .004), another suppression: the raw post r is held down by movement and drift terms of opposite sign in
DA and NE. The share removed is then meaningless (CIs of ± 20 in `fig_removal.png`, middle column, bottom); read
the top row.

*Alternative:* ME and lick counts are noisy measures of movement, so a covariate that removes little may still hide a
movement cause that they measure poorly (for example tongue or jaw kinematics, which this set does not have).

## 4. By window (primary) — `fig_windows.png`

![windows](figures/stage5/fig_windows.png)

Mouse-mean r, no covariate → given all (no RT), change convention:

| Window | Rewarded | Unrewarded |
|---|---|---|
| **0–2 s (primary)** | 0.093 → 0.095 | 0.096 → 0.079 |
| 0–0.5 s | 0.114 → 0.091 | 0.078 → 0.098 |
| 0.5–2 s | 0.097 → 0.091 | 0.108 → 0.070 |
| 0.33–1 s | 0.170 → 0.114 | 0.119 → 0.105 |
| 0.33–1.5 s | 0.132 → 0.100 | 0.110 → 0.083 |
| data_A | 0.099 → 0.046 | 0.114 → 0.069 |

**How the headline depends on the window.** The coupling given task and movement is 0.07–0.11 in every window
except `data_A` rewarded (0.046), so "DA and NE co-vary beyond task and movement, r ≈ 0.1" does not depend on the
window. What does depend on it is the **raw** size and therefore the share movement explains: 0.33–1 s gives the
largest raw r (0.170) and the largest movement share (a third); 0–2 s gives a raw r about half as large that
movement does not reduce. With post levels the dependence is stronger: rewarded post r is 0.037 (n.s.) at 0–2 s and
0.131 (10/10 mice) at 0.33–1 s. Any single number should name its window and convention.

*Alternative:* 0.33–1 s was chosen by Rachel on these data for the reward response; a window chosen where the
responses are largest also gives the largest r by construction (more signal relative to noise).

## 5. Sensitivity — `fig_sensitivity.png`

![sensitivity](figures/stage5/fig_sensitivity.png)

Change convention, 0–2 s:

| Check | Rewarded | Unrewarded |
|---|---|---|
| RT added to all (RT as nuisance) | 0.097, −5 % | 0.077, 20 % |
| ME change as one covariate (legacy M-7 style) | alone 0.008 (92 %); with licks 0.104 (−11 %) | 0.071 (26 %); 0.086 (11 %) |
| ME post level + licks (legacy fip_15) | 0.087, 7 % | 0.068, 29 % |
| slow drift removed (50-trial running median), no covariate | 0.112 (.010) | 0.103 (.13) |
| slow drift removed, ME + licks / all | 0.091 (18 %) / 0.084 (25 %) | 0.074 (28 %) / 0.073 (29 %) |
| side camera instead of bottom (75 sessions, 9 mice): none → ME + licks | 0.098 → 0.112 | 0.099 → 0.087 |

None of these changes the conclusion of section 3. Removing slow drift raises the raw coupling slightly, so it is not a
by-product of the two signals drifting together over the session. The legacy single-ME covariates show the same
suppression as section 3 (alone: large removal; with licks: little).

*Alternative:* the side camera sees the face and the bottom camera the body; the agreement says the result does not
depend on which camera, not that either camera measures all relevant movement.

## 6. Supporting

### 6a. Timing coupling — `fig_timing.png`

![timing](figures/stage5/fig_timing.png)

Peak times from the choice lick (medians: DA reward peak 0.40 s, NE peak 0.45 s rewarded, 0.30 s unrewarded; DA dip
0.75 s). After a reward NE peaks later than DA; at the go cue NE reaches half its peak before DA (65 vs 85 ms,
stage 1 section 8), and around large transients NE comes after DA (stage 2 section 6). Different events give
different orders, and none of them is a statement about which signal leads. Within outcome, Spearman ρ of DA and NE peak times:

| Measure | No covariate | ME + licks | RT | RPE | all, no RT | all + RT |
|---|---|---|---|---|---|---|
| rewarded: DA reward peak vs NE peak (103 sessions, 14,907 trials) | **0.090 (.002, 10/10)** | 0.091 | 0.075 | 0.084 | 0.081 | 0.073 |
| unrewarded: DA dip vs NE peak (95, 7,336) | −0.029 (.63) | −0.048 | −0.033 | −0.027 | −0.039 | −0.043 |
| unrewarded: DA dip onset vs NE peak (104, 16,094) | 0.002 (.56) | −0.014 | 0.008 | 0.004 | −0.012 | −0.009 |

On rewarded trials, when the DA peak is late the NE peak tends to be late too, and this survives every covariate
set (p .002 throughout). No timing coupling was detected on unrewarded trials (10 mice cannot exclude a weak one). **Limits of the measure:** both signals are low-pass filtered
at 3 Hz and sampled at 20 Hz, so peak times are quantized to 50 ms and a brief event reaches 10 % of its peak about
140 ms early (stage 1 section 8); a timing
correlation of two smoothed signals can arise from correlated response *shapes* or *sizes*, not only from correlated
onset times. Measured from the go cue, both peaks move about one-for-one with RT (slope 1.16 DA, 1.28 NE), which is
why times are taken from the choice lick.

*Alternative:* a larger, longer response has a later peak after smoothing, so the timing coupling may be the size
coupling seen through the filter (consolidation doc: "may be a by-product of size coupling; not yet checked").

### 6b. Pre-cue level coupling — `fig_precue.png`

![precue](figures/stage5/fig_precue.png)

| Measure (123 sessions, 10 mice) | Mouse mean | p | mice > 0 |
|---|---|---|---|
| DA–NE pre-cue level r, trial by trial | 0.040 | .23 | 6 |
| the same given Q_sum and trial position | 0.033 | .32 | 6 |
| r of 20-trial means | **0.118** | .002 | 10 |
| DA pre-cue level vs Q_sum | 0.306 | .002 | 10 |
| NE pre-cue level vs Q_sum | 0.042 | .037 | 7 |

Pre-cue levels do not co-vary trial by trial; they co-drift slowly (20-trial means). DA's pre-cue level rises with
value; NE's barely. Stage 6 (section 5) shows that most of DA's pre-cue dependence on value is the tail of recent
rewards in seconds (it takes the pre-cue RPE slope from −0.52 to −0.08); its test does not separate reward
recency from value.

*Alternative:* the slow co-drift may be shared photobleaching or motion artefact rather than shared state; the
isosbestic channel was not examined here.

### 6c. Tuning: do DA and NE respond to the same task variables? — `fig_tuning.png`

![tuning](figures/stage5/fig_tuning.png)

Trial level: the outcome + RPE fits of DA and NE are correlated across trials (mouse mean r 0.81 at 0–2 s, 0.60 at
0–0.5 s), i.e. both respond to outcome in the same direction. Session level (104 sessions, centred within mouse): the
size of a session's DA coefficient does not predict its NE coefficient for reward (ρ 0.01) or for RPE on unrewarded
trials (−0.04); for RPE on rewarded trials weakly (0.19, p .057 at 0–2 s; 0.29, p .003 at 0.33–1 s). Animal level
(10 mice): no relation detected (all |ρ| ≤ 0.44, p ≥ 0.2; 10 mice cannot exclude ρ ≈ 0.4).

*Alternative:* session coefficients are estimated with error in both signals, which biases session-level ρ toward 0.

### 6d. All trials vs within outcome — `fig_all_trials.png`

![all trials](figures/stage5/fig_all_trials.png)

Pooling both outcomes, DA–NE change r is 0.257 (0–2 s; 10/10 mice). Outcome as a covariate leaves 0.091 (p .027):
about two thirds of the all-trial coupling is that both respond to reward. Adding RPE (0.089), movement (0.090) or
both (0.083) changes little. At 0.33–1 s: 0.305 → 0.141 (outcome) → 0.102 (outcome + RPE + movement).

*Alternative:* the outcome split is binary; any graded response to reward not captured by RPE stays in the 0.09.

### 6e. How the covariates relate to DA and NE — `fig_covariates.png`

![covariates](figures/stage5/fig_covariates.png)

Median within-session r, change convention, 0–2 s, rewarded / unrewarded: DA–licks 0.42 / 0.14, NE–licks 0.05 /
0.18, DA–ME 0.16 / 0.08, NE–ME 0.25 / 0.45, ME–licks 0.47 / 0.46, DA–NE 0.10 / 0.09. DA follows licking on rewarded
trials; NE follows ME. This is the basis of the suppression in section 3.

*Alternative:* lick count in the window is partly a consequence of reward size or consumption, so the DA–lick r may be
reward driving licking rather than licking driving DA.

## Equivalence with the old modules

`docs/dane_reorg/equiv_trial_coupling.py` runs the old modules (`rpe_coding` §3–5, `task_coupling` steps 1 and 2)
and the new entry point with `LEGACY_M7`, `LEGACY_FIP15` and `LEGACY_FIP15_STEP2` settings on the same data, and
compares every column. **210 of 210 columns pass at 1e-10** (`docs/dane_reorg/equiv_trial_coupling.csv`); the
largest difference is 2.1e-14 (the bootstrap share removed), the rest ≤ 4.4e-15. Compared: M-7 response trials
(54,998), §4 coupling per session / mouse / summary, §4b controls, §3 tuning (trial, session, animal level),
§5 pre-cue level coupling and pre-cue level by Q_sum; fip_15 step 1 coupling per session (16,002 rows), per mouse,
summary, latency vs RT; fip_15 step 2 per-trial timing (57,173 trials), coupling (30,734 rows; detrend 0/50/20),
per mouse, summary, share removed, covariate correlations. Run time 329 s (old modules live, no cache).

## Old default vs new default

The old modules each made their own choices; the new default is `Settings()`. Differences:

| Choice | M-7 (`rpe_coding` §3–5) | fip_15 (`task_coupling`, steps 1–2) | New default |
|---|---|---|---|
| trials | pair rows, all with RPE, poor fit kept | kept trials | kept, poor fit out, every value finite incl. ME (analysis set) |
| rows across covariate sets | same | ME sets on fewer rows than non-ME sets | identical trials in every set of a group |
| session threshold | n ≥ 11 | n ≥ 11 + k | n ≥ 11 + k_max of the group |
| response size | change | change | change, post and post_adj, all reported |
| movement covariate | — (RPE, RT, position, baselines) | ME post level + licks | ME post + ME pre-cue + licks |
| summary | mouse mean, Wilcoxon | the same | the same |

Headline numbers under each (`docs/dane_reorg/equiv_trial_coupling_defaults.csv`, full table):

| Number (mouse mean r, Wilcoxon p) | M-7 | fip_15 step 2 | new: change | new: post | new: post_adj |
|---|---|---|---|---|---|
| 0–2 s, rewarded: r, no covariate | 0.099 (0.014) | 0.097 (0.020) | 0.093 (0.014) | 0.037 (0.432) | 0.079 (0.105) |
| 0–2 s, rewarded: r given RPE |  | 0.101 (0.014) | 0.095 (0.020) | 0.067 (0.105) | 0.095 (0.049) |
| 0–2 s, rewarded: r given movement |  | 0.085 (0.020) | 0.106 (0.002) | 0.092 (0.020) | 0.116 (0.010) |
| 0–2 s, rewarded: share removed by movement |  | 0.057 | -0.141 | -1.515 | -0.460 |
| 0–2 s, rewarded: r given all |  | 0.078 (0.027) | 0.095 (0.002) | 0.122 (0.004) | 0.130 (0.002) |
| 0–2 s, rewarded: r detrended (50 trials), no covariate |  | 0.111 (0.014) | 0.112 (0.010) | 0.062 (0.492) | 0.102 (0.105) |
| 0–2 s, unrewarded: r, no covariate | 0.087 (0.232) | 0.088 (0.193) | 0.096 (0.160) | 0.062 (0.131) | 0.088 (0.084) |
| 0–2 s, unrewarded: r given RPE |  | 0.078 (0.193) | 0.087 (0.131) | 0.077 (0.064) | 0.096 (0.037) |
| 0–2 s, unrewarded: r given movement |  | 0.066 (0.232) | 0.080 (0.020) | 0.064 (0.006) | 0.085 (0.002) |
| 0–2 s, unrewarded: share removed by movement |  | 0.297 | 0.168 | -0.029 | 0.034 |
| 0–2 s, unrewarded: r given all |  | 0.052 (0.232) | 0.079 (0.014) | 0.089 (0.002) | 0.100 (0.002) |
| 0–2 s, unrewarded: r detrended (50 trials), no covariate |  | 0.093 (0.131) | 0.103 (0.131) | 0.086 (0.064) | 0.111 (0.049) |
| 0–2 s, all trials: r after outcome + RPE | 0.089 (0.037) |  | 0.089 (0.037) | 0.065 (0.064) | 0.087 (0.037) |
| 0.33–1 s, rewarded: r, no covariate | 0.172 (0.004) | 0.171 (0.004) | 0.170 (0.002) | 0.131 (0.002) | 0.170 (0.002) |
| 0.33–1 s, rewarded: r given RPE |  | 0.172 (0.004) | 0.169 (0.002) | 0.142 (0.002) | 0.172 (0.002) |
| 0.33–1 s, rewarded: r given movement |  | 0.121 (0.002) | 0.119 (0.002) | 0.110 (0.002) | 0.128 (0.002) |
| 0.33–1 s, rewarded: share removed by movement |  | 0.275 | 0.300 | 0.162 | 0.248 |
| 0.33–1 s, rewarded: r given all |  | 0.121 (0.002) | 0.114 (0.002) | 0.131 (0.002) | 0.137 (0.002) |
| 0.33–1 s, rewarded: r detrended (50 trials), no covariate |  | 0.181 (0.002) | 0.185 (0.002) | 0.148 (0.002) | 0.184 (0.002) |
| 0.33–1 s, unrewarded: r, no covariate | 0.113 (0.014) | 0.114 (0.010) | 0.119 (0.014) | 0.102 (0.014) | 0.126 (0.014) |
| 0.33–1 s, unrewarded: r given RPE |  | 0.108 (0.014) | 0.115 (0.020) | 0.111 (0.014) | 0.130 (0.014) |
| 0.33–1 s, unrewarded: r given movement |  | 0.096 (0.020) | 0.100 (0.002) | 0.102 (0.004) | 0.118 (0.002) |
| 0.33–1 s, unrewarded: share removed by movement |  | 0.199 | 0.161 | 0.004 | 0.063 |
| 0.33–1 s, unrewarded: r given all |  | 0.083 (0.027) | 0.105 (0.004) | 0.111 (0.002) | 0.124 (0.002) |
| 0.33–1 s, unrewarded: r detrended (50 trials), no covariate |  | 0.117 (0.027) | 0.125 (0.027) | 0.121 (0.014) | 0.145 (0.014) |
| 0.33–1 s, all trials: r after outcome + RPE | 0.139 (0.006) |  | 0.139 (0.006) | 0.116 (0.004) | 0.139 (0.004) |
| timing rho (DA reward peak / dip vs NE peak), rewarded, no covariate |  | 0.093 (0.002) | 0.090 (0.002) |  |  |
| timing rho (DA reward peak / dip vs NE peak), unrewarded, no covariate |  | -0.024 (0.922) | -0.029 (0.625) |  |  |
| pre-cue level r: r_raw | 0.040 (0.232) |  | 0.040 (0.232) |  |  |
| pre-cue level r: r_resid | 0.033 (0.322) |  | 0.033 (0.322) |  |  |
| pre-cue level r: r_slow | 0.118 (0.002) |  | 0.118 (0.002) |  |  |

Movement: old fip_15 = ME post level + licks; new = ME post + ME pre-cue + licks. "All": old = movement + RT + RPE;
new = movement + RPE + position, no RT. Shares removed have no p. Empty: not computed by that module. The 0–0.5 s
and 0.5–2 s rows are in the CSV.

Reading it: the raw within-outcome change r is the same under every default (0.093–0.099 rewarded, 0–2 s;
0.170–0.172 at 0.33–1 s). What changes is the movement result at 0–2 s: the old fip_15 set (ME post level + licks,
on its own rows) removed 6 % (rewarded) and 30 % (unrewarded) and left the unrewarded r not significant; the new set
(ME as two terms, identical trials) removes −14 % and 17 % and leaves both significant. At 0.33–1 s old and new agree
(27 % vs 30 % rewarded). The pre-cue level numbers are identical (same rule).

## Step reports this draws on

- `docs/dane_ports/m7_rpe_coding.md`, `m7_rpe_coding_step2.md` (M-7: coupling within outcome, controls, pre-cue level)
- `docs/dane_ports/m7_fip15_coupling.md`, `m7_fip15_coupling2.md`, `m7_fip15_port.md` (fip_15: coupling by window,
  movement and RT, timing coupling, latency vs RT)
- `docs/dane_ports/c1_ne_precue_check.md` (NE pre-cue level)
- `docs/dane_consolidation.md`, section 6 (the meanings of coupling)

## Choices I made

- **Analysis set = trials with every measure finite, ME included** (104 of 123 sessions). Alternative: each set on
  its own rows (the old fip_15), which compares sets on different trials. Matters for the share removed (small
  changes in raw r change it a lot); the r themselves move by < 0.01.
- **Session threshold 11 + the group's largest k for every set**, so a session enters all sets or none.
  Alternative: per set (old fip_15). No session is lost at this n.
- **ME as two terms (window level + pre-cue level)**, licks separate. Alternative: ME change alone (M-7 style) or ME
  level alone (fip_15); both in section 5. Matters a lot when used without licks (suppression).
- **Headline = the partial r given task and movement** ("Answer in brief"), with the change convention kept in the
  tables because the old reports used it, and post and post_adj beside it. Alternative: the raw 0–2 s change r as
  headline (the old reports), which is about two thirds pre-cue-related and falls below significance under
  post_adj. Matters; section 2 says so.
- **Drift = trial position (linear)**; the 50-trial running median as sensitivity. Alternative: session block terms.
  Small.
- **RPE covariate within outcome = the model RPE**, with the 4 `poor_model_fit` sessions dropped from the whole
  analysis set (not only the RPE sets). Alternative: keep them for non-RPE sets. 4 sessions; small.
- **Share removed CIs** by bootstrap over mice of the ratio of means. Alternative: per-mouse ratios (unstable when raw
  r ≈ 0). Matters only for the post convention, where the ratio is meaningless anyway.
- **Timing measures and thresholds** as fip_15 step 2 (DA reward peak 0.2–1.0 s, peak − pre ≥ 1; dip 0.2–1.2 s,
  ≤ −0.5; NE peak 0–1.5 s from the choice lick). Alternative: thresholds relative to each session's noise. Untested.
- **Tuning nuisance = trial position only** (old: RT + position). Small (RT shares no coupling, section 3).
- **Figures**: the 0.33–1 s removal figure added beside the primary one, since the movement share differs most there.
