# M-7 / fip_15 step 2: how much of the DA–NE trial coupling is shared movement encoding?

_2026-12-10, branch `remote/dane-m7-fip15-step2`. Code: `code/dane/analysis/task_coupling_timing.py`
(builds on `task_coupling.py` and `task_responses.py`; no shared file changed). Outputs:
`/root/capsule/scratch/dane/m7/fip15/coupling2/`._

**Question (Matt).** Do the amplitude and timing of DA and NE responses correlate trial by trial
(behaviour explaining it is fine either way)? Now: how much of the coupling is shared movement encoding?

**Decisions applied (Matt, 2026-12-10).** (1) DA timing on rewarded trials = the reward peak only, in a
window after the choice lick that excludes the cue response. (2) Unrewarded trials: DA's dip time (minimum
after the choice lick); NE keeps its peak from the choice lick. (3) Slow-drift control: running-median
detrend within session, raw vs detrended. (4) Movement control (revised the same day): the window ME
**level** only (bottom camera, floor_sd), and window ME + window lick count = "all movement"; pre-cue ME
is not a control (one footnote below). (5) `poor_model_fit` sessions dropped from the RPE control.

```
cd code/dane && OMP_NUM_THREADS=2 python -m analysis.task_coupling_timing \
    --data-dir /root/capsule/data/DANE_bilateral --out-dir /root/capsule/scratch/dane/m7/fip15/coupling2   # ~90 s
```

Inputs: `task_coupling`'s per-trial cache (`coupling/pair_trials.parquet`: S-4 table v2, pair rule, kept
trials, window values minus the pre-cue baseline) and DA/NE z-scored dF/F around the choice lick on the
stored-rows grid (20 Hz; cached as `peri_choice.npz`).

## n at every filter (`counts.csv`)

| step | trials | sessions | mice |
|---|---|---|---|
| kept trials of the pair sessions | 57,173 | 127 | 10 |
| **rewarded** kept | 27,438 | 127 | 10 |
| DA max in 0.2–1.0 s after the choice lick finite (next cue not inside) | 27,339 | 127 | 10 |
| ... not on the window edge (15.8 % sit at 0.2 s: still the falling cue response) | 21,999 | 127 | 10 |
| ... peak − pre-cue ≥ 1 z (**DA reward peak valid**) | 20,880 | 127 | 10 |
| NE peak from the choice lick valid (0–1.5 s, peak − pre-cue ≥ 1, not on the edge) | 23,177 | 127 | 10 |
| timing pair valid (DA reward peak and NE peak) | 17,932 | 127 | 10 |
| ... with bottom-camera ME (movement sets) | 15,215 | 106 | 10 |
| size, bottom ME usable (movement sets) | 22,781 | 106 | 10 |
| **unrewarded** kept | 29,735 | 127 | 10 |
| DA min in 0.2–1.2 s finite | 29,632 | 127 | 10 |
| ... not on the window edge | 20,346 | 127 | 10 |
| ... min − pre-cue ≤ −0.5 z (**DA dip valid**) | 11,917 | 127 | 10 |
| DA dip onset (sensitivity) valid | 25,973 | 127 | 10 |
| NE peak from the choice lick valid | 22,422 | 127 | 10 |
| timing pair valid (DA dip and NE peak) | 9,258 | 127 | 10 |
| ... with bottom-camera ME | 7,582 | 106 | 10 |
| size, bottom ME usable | 24,603 | 106 | 10 |
| RPE control: kept trials with `RPE_earned` | 55,196 | 123 | 10 |
| ... of the kept trials, in `poor_model_fit` sessions | 1,977 | 4 | 4 |
| RPE control after dropping `poor_model_fit` | 55,196 | 123 | 10 |

The 4 `poor_model_fit` pair sessions have no `RPE_earned` (all NaN), so the drop changes nothing:
123 sessions before and after. A session enters a coefficient with ≥ 11 + (number of covariates) complete trials.

## 1. Raw first: the new timing measures (`timing_distributions.png`)

- **DA reward peak (rewarded).** Over 0–1.5 s after the choice lick the DA maximum is bimodal: a mode at
  0–0.1 s (the cue response still falling; 22 % of rewarded trials at 0–0.1 s) and the reward peak at
  0.3–0.45 s, with the trough at 0.15–0.2 s. The search window 0.2–1.0 s starts at the trough; trials whose
  maximum is on 0.2 s (still falling) are dropped by the edge rule. The kept peaks are unimodal
  (10/25/50/75/90th percentiles 0.30/0.35/0.40/0.50/0.65 s) and locked to the choice lick: slope of
  peak time from the go cue on RT 1.16 ± 0.03 (10 mice; 1 = choice-locked), against 0.32 for step 1's
  overall maximum. **It no longer switches between the cue and reward responses.**
- **DA dip (unrewarded).** The mean trace falls from the cue response through the pre-cue level at
  ~0.4 s to a broad minimum (−0.6 z) at 0.8–1.0 s and stays near −0.5 to 2 s. The time of the minimum is
  therefore poorly defined: over 0–1.5 s, 17 % of minima sit on the last sample, and the median moves later
  as the window lengthens (0.70 s for 0.2–1.0, 0.80 for 0.2–1.2, 0.95 for 0.2–1.5). I used 0.2–1.2 s
  (covers the mean minimum with 0.2 s to spare; 31 % on the edge, dropped). Depth threshold: minimum ≥ 0.5 z
  below the pre-cue baseline (mirror of the peak rule's 1 z; with the trace at the choice lick as reference
  nearly every trial passes, since the cue response is still high there). Among non-edge minima 59 % of
  unrewarded and 23 % of rewarded trials pass (rewarded = a false-positive reference). Kept dips:
  percentiles 0.50/0.60/0.75/0.95/1.05 s. Slope of dip time from the go cue on RT 0.57 ± 0.08: the dip is
  only partly locked to the choice lick (on slow trials the cue response has decayed before the lick, so
  the dip comes sooner after it).
- **NE peak from the choice lick** (unchanged rule): rewarded median 0.45 s, unrewarded 0.30 s, with many
  peaks at 0.05–0.15 s on unrewarded trials (the response that started before the lick); slope from the go
  cue on RT 1.28 (rewarded) and 1.32 (unrewarded). **Pairing with the dip:** on unrewarded trials the DA dip
  time is paired with the NE peak time of the same trial (both valid), Spearman ρ. NE has no dip.

## 2. Coupling and the movement-shared fraction (within outcome)

Per session coefficient → mouse mean → Wilcoxon over 10 mice. Size = Pearson r of the window values
(minus the pre-cue baseline); timing = Spearman ρ. Each partial is compared with the raw coefficient on the
same trials (ME sets: 106 sessions). Movement-shared fraction = 1 − mean partial / mean raw over mice, 95 %
bootstrap over mice in brackets. Detrended = every column minus its 50-trial running median over the
session's trials of that outcome (`shared.signal.running_median_detrend`), covariates included. Full table:
`coupling_summary.csv`, `shared_fraction.csv`; figures `coupling_movement.png` (Rachel, late, timing),
`coupling_movement_windows.png` (early, full), `movement_shared_fraction.png`.

**Answer table, Rachel window 0.33–1 s (headline) and timing.**

| measure, outcome | raw (p; mice > 0) | detrended | ME window: raw → partial (shared) | all movement (ME + licks) | all movement, detrended | given RPE | movement + RT + RPE |
|---|---|---|---|---|---|---|---|
| size r, rewarded | 0.171 (0.004; 9/10) | 0.181 (0.002; 10/10) | 0.166 → 0.107 (35 % [21, 47]) | 0.166 → 0.121 (27 % [5, 43]); p 0.002, 10/10 | 0.182 → 0.122 (33 % [13, 44]) | 0.172 → 0.172 (0 %) | 0.170 → 0.121 (29 %); p 0.002 |
| size r, unrewarded | 0.114 (0.010; 8/10) | 0.117 (0.027; 8/10) | 0.120 → 0.091 (24 % [−2, 46]) | 0.120 → 0.096 (20 % [−11, 44]); p 0.020, 8/10 | 0.125 → 0.093 (26 % [7, 49]) | 0.113 → 0.108 (4 %) | 0.119 → 0.083 (31 %); p 0.027 |
| timing ρ, rewarded (DA reward peak vs NE peak) | 0.093 (0.002; 10/10) | 0.087 (0.002; 10/10) | 0.084 → 0.085 (−1 % [−8, 8]) | 0.084 → 0.090 (−7 % [−17, 7]); p 0.006, 9/10 | 0.078 → 0.079 (−1 %) | 0.095 → 0.090 (5 %) | 0.090 → 0.078 (12 %); p 0.004 |
| timing ρ, unrewarded (DA dip vs NE peak) | −0.024 (0.92; 6/10) | −0.020 (1.0; 6/10) | −0.023 → −0.051 | −0.023 → −0.049 (p 0.56) | −0.020 → −0.044 | −0.025 → −0.021 | −0.026 → −0.054 |

Licks alone (Rachel): rewarded 0.171 → 0.125 (27 % [11, 38]), unrewarded 0.114 → 0.082 (29 % [23, 51]).
RT alone: size ≈ 0 % (−5 % / 2 %); reward-peak timing 0.093 → 0.080 (13 % [3, 29]).

**Other windows (size r, within outcome; raw → all movement, shared fraction; detrended in brackets).**

| window | rewarded | unrewarded |
|---|---|---|
| early 0–0.5 s | 0.110 → 0.078, 29 % (detr. 27 %); p 0.010 | 0.076 → 0.058, 24 % (23 %); p 0.11 (raw p 0.11) |
| late 0.5–2 s | 0.092 → 0.087, 6 % [−61, 26] (detr. 27 % [−4, 42]); p 0.014 | 0.106 → 0.072, 32 % (38 %); p 0.084 |
| full 0–2 s | 0.090 → 0.085, 6 % [−37, 24] (detr. 25 %); p 0.020 | 0.094 → 0.066, 30 % (37 %); p 0.23 |

ME window alone in late/full rewarded: 0.092 → 0.035 (62 % [38, 107]) and 0.090 → 0.039 (57 %); adding
licks brings the partial back up (6 %).

**Why ME alone removes more than ME + licks in the late windows** (`covariate_correlations.csv`, median
within-session r, rewarded, late window): DA–licks 0.35, DA–ME 0.15, NE–ME 0.32, NE–licks 0.03,
ME–licks 0.44. DA follows licking, NE follows the non-lick part of ME. With ME alone, the lick part of ME
is removed from NE where NE does not carry it, which leaves NE residuals negatively related to licks and
DA residuals positively related to them; the DA–NE partial drops through that path (a suppression
effect). With licks also in the model the path closes. So the ME-alone fraction overstates what movement
shares; "all movement" is the better control.

**Summary.**
- *Size.* Within outcome, all movement (window ME level + licks) takes **about a quarter to a third** of
  the DA–NE size coupling in Rachel's window (27 % rewarded, 20 % unrewarded raw; 33 % / 26 % detrended),
  and the partial stays positive in 10/10 and 8/10 mice (p 0.002 / 0.020). Across windows the
  movement-shared fraction is 6–38 %, with wide intervals; the rest is not movement as measured here.
- *Slow drift does not make the coupling.* Detrending changes the raw r by ≤ 0.02 (it raises the size r
  slightly), and the movement fractions by up to 0.21 (they rise in the late/full rewarded windows).
- *Timing.* The DA reward-peak vs NE peak coupling on rewarded trials (ρ 0.093, 10/10 mice) is not
  movement: 0 % shared with ME, licks or both; RT takes 13 %, movement + RT + RPE 12–16 %, and 0.078 remains
  (p 0.004). On unrewarded trials DA's dip time and NE's peak time are not coupled (ρ −0.024, p 0.92;
  two mice at −0.15 and −0.29, most near 0), so no fraction is defined. Sensitivity with the dip onset (first
  time DA falls to its pre-cue level, 0.1–1.5 s): ρ 0.026 (p 0.084; detrended 0.027, p 0.049), and licks take
  most of it (→ 0.002).
- *RPE* explains nothing of the size coupling (0–4 %) and ≤ 5 % of the timing coupling.

*Footnote (not a primary control).* Pre-cue ME level alone removes 7–9 % (rewarded) and −3 to −37 %
(unrewarded, i.e. the partial rises) of the size coupling; window ME + pre-cue ME removes 51 % (rewarded
Rachel) and 77–86 % (rewarded late/full, partial n.s.), with the same suppression pattern as ME alone.

## Other explanations, one per result

- **Size coupling ~70 % left after all movement.** Bottom-camera ME and a lick count are coarse; face,
  whisker, pupil or tongue kinematics could carry more shared variance; ME noise makes the partial undercorrect.
- **Movement takes a quarter.** The direction is not known: DA/NE could drive the movement, or both share a
  cause (arousal) that also moves the animal; "shared movement encoding" is an upper bound on movement
  causing the coupling only if the covariates are measured well.
- **ME alone > all movement in late windows.** A statistical suppression (licks track DA, non-lick ME
  tracks NE), not more shared movement; the number depends on which covariates enter together.
- **Detrending changes little.** A 50-trial median removes drift over tens of minutes only; a shared state
  that changes over a few trials (e.g. after a reward run) stays in.
- **Reward-peak timing coupling, not movement.** Indicator kinetics and a shared peak shape: a larger
  reward response peaks later in both sensors (size–latency coupling), so the ρ may partly be shared size;
  RT takes 13 %, meaning slow trials delay both.
- **No dip–peak timing coupling.** The dip minimum sits on a flat floor, so its time is mostly noise; the
  NE peak on unrewarded trials is often the pre-lick response (0.05–0.15 s). A real coupling of outcome
  timing would be hard to see with these measures.

## Open questions for Matt

1. The DA dip has no sharp minimum (flat floor 0.8–2 s). Keep the minimum (as asked), or use the dip
   onset (time DA falls to its pre-cue level; defined on 87 % of unrewarded trials vs 40 % for the minimum)
   as the main unrewarded timing?
2. NE's peak on unrewarded trials is often within 0.15 s of the choice lick (the response before the
   lick). Should NE get a window that starts later (e.g. 0.2 s), as DA's reward peak does?
3. ME and licks act on different signals (DA ↔ licks, NE ↔ non-lick ME). Is "all movement" the number you
   want, or also a lick-free ME measure (ME residualised on licks), or side-camera / whisker-pad ME?
4. Reward-peak timing coupling survives movement. Test whether it is size-driven (partial out both
   amplitudes)?

## Choices I made

- **New module `analysis/task_coupling_timing.py`**, reading `task_coupling`'s cached per-trial table and
  adding a peri-choice trace cache. Alternative: extend `task_coupling`. Does not matter for numbers.
- **Reward-peak window 0.2–1.0 s** (trough of the bimodal max-time histogram at 0.15–0.2 s; mean peak
  0.35–0.4 s; reward peak back to ~1 z by 1.0 s). Alternative 0.15 or 0.25 s start. Matters little: edge
  rule drops trials still falling at 0.2 s (15.8 %).
- **Dip window 0.2–1.2 s, threshold min − pre-cue ≤ −0.5 z, edge minima dropped.** Alternative: longer
  window (the minimum moves later), the trace at the choice lick as reference, or no threshold. It matters
  for which trials enter (40 % pass) and for the median dip time; other windows not run through the coupling.
- **NE pairing on unrewarded trials:** DA dip time vs NE peak time on the same trial, Spearman. Alternative:
  NE peak in a later window. Could matter (question 2).
- **Detrending within outcome**, 50-trial running median of each outcome's trials in session order, all
  columns incl. covariates, before ranks (timing); 20-trial window as a check (Rachel rewarded raw 0.178,
  all movement 37 %; similar). Alternative: detrend over all trials. Over all trials the median would follow
  the local reward rate, so I did not use it.
- **Movement-shared fraction = 1 − mean partial / mean raw over mice**, bootstrap over mice. Alternative:
  per-mouse ratios (unstable when raw ≈ 0) or a mixed model. Ratio is undefined when raw ≈ 0 (unrewarded timing).
- **Timing covariates in the full 0–2 s window** (ME level and lick count), as step 1. Alternative: the
  window around each peak. Could matter for timing partials.
- **Only within-outcome splits** this step (Matt's question); the all-trials numbers are in step 1.
- **ME: bottom camera, S-4 floor_sd window mean (raw, not minus pre-cue)**, sessions with usable ME
  (127 → 106). Alternative: side camera / whisker pad. Not tested.
- **RPE sets drop `poor_model_fit`**; it drops nothing because those sessions have no RPE.
