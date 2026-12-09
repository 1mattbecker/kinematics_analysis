# M-7 / fip_15: trial-by-trial DA–NE coupling of response amplitude and timing, and how much behaviour explains

_2026-12-09, branch `remote/dane-m7-fip15`. Code: `code/dane/analysis/task_coupling.py` (builds on
`task_responses.py`; no shared file changed). Outputs: `/root/capsule/scratch/dane/m7/fip15/coupling/`._

**Question (Matt, 2026-12-09).** "Do the amplitude and timing of DA and NE responses correlate on a
trial-by-trial basis? If explained by behavior great, if not also fine." So: describe the coupling, then
say how much behaviour accounts for.

```
cd code/dane && python -m analysis.task_coupling --data-dir /root/capsule/data/DANE_bilateral \
    --out-dir /root/capsule/scratch/dane/m7/fip15/coupling        # ~70 s (cache: pair_trials.parquet)
```

Inputs: S-4 table `scratch/dane/s4/trial_table/` (version 2: `refractory_s` 0.04, `window_licks` true),
pair rule (`task_responses.select_pairs`), z-scored dF/F on the stored-rows grid (20 Hz). Window
values are S-4's `<window>_bs` (window mean minus the pre-cue baseline −1–0 s). The raw coupling numbers
reproduce `task_responses` exactly (size r 0.296 / 0.171 / 0.114; latency ρ 0.174 / 0.089 / 0.050).

## n at every filter

| step | trials | sessions | mice |
|---|---|---|---|
| session table (DANE_bilateral) | | 296 | 15 |
| same-side DA + NE pairs (session × side) | | 134 | 10 |
| pair rule: one side per mouse, ≥ 3 sessions | | 127 | 10 |
| S-4 trials of the pair sessions | 62,907 | 127 | 10 |
| kept (responded, no auto water, not the trial after it) | 57,173 (rew 27,438 / unrew 29,735) | 127 | 10 |
| DA go-cue latency valid (peak − pre-cue ≥ 1, not on the window edge) | 51,639 | 127 | 10 |
| NE go-cue latency valid | 51,055 | 127 | 10 |
| both go-cue latencies valid (latency coupling) | 46,507 | 127 | 10 |
| DA / NE choice-lick latency valid | 38,114 / 45,599 | 127 | 10 |
| both choice-lick latencies valid | 31,617 | 127 | 10 |
| RT ≥ 0.5 s / ≥ 1 s | 3,035 / 0 | 116 / 0 | 10 / 0 |
| bottom-camera ME usable (ME covariate sets) | 47,384 | 106 | 10 |
| RPE_earned present (RPE sets) | 55,196 | 123 | 10 |

Each partial is compared with the raw coefficient on the same trials, so the ME sets (106 sessions)
and RPE sets (123 sessions) have their own raw value. A session enters a split if it has ≥ 11 + (number of
covariates) complete trials. RT never reaches 1 s (max 0.998 s; response window), so the slope fits'
RT < 1 s filter drops nothing.

## 1. What the go-cue latency measures

Latency = time of the maximum 0–1.5 s after the go cue (unchanged from `task_responses`). Per session,
OLS slope of latency on RT, then mean per mouse (`latency_vs_rt_summary.csv`; figure `latency_vs_rt.png`):

| signal, outcome | slope (mean ± SEM, 10 mice) | p vs 0 / vs 1 | max before the choice lick | peak − choice < 0.15 s ("cue mode") | median latency from go cue | median from choice lick (choice-lick search) |
|---|---|---|---|---|---|---|
| DA, rewarded | 0.32 ± 0.11 | 0.027 / 0.002 | 16 % | 30 % | 0.51 s | 0.38 s |
| DA, unrewarded | 0.16 ± 0.05 | 0.002 / 0.002 | 37 % | 93 % | 0.22 s | 0.10 s |
| NE, rewarded | 0.43 ± 0.08 | 0.002 / 0.002 | 12 % | 26 % | 0.57 s | 0.47 s |
| NE, unrewarded | 0.28 ± 0.04 | 0.002 / 0.002 | 18 % | 43 % | 0.42 s | 0.32 s |

Median RT is 0.20 s (mean of mouse medians) on these trials.

- **DA, rewarded: the latency switches between two responses.** The 2-D histogram has two bands: a
  cue-locked band at ~0.2–0.3 s after the go cue whatever the RT (the cue response), and a choice-locked
  band at RT + ~0.3–0.4 s (the reward response). About 30 % of rewarded trials take their maximum from
  the cue band. The per-session slope (0.32) is a mix of the two, not an intermediate locking.
- **DA, unrewarded: the latency is the cue response.** It sits at ~0.22 s after the go cue at every RT
  (slope 0.16; 93 % of maxima within 0.15 s of the choice lick or before it). The outcome response after an
  omission is a dip, so it never wins the max.
- **NE: one broad response, partly choice-locked.** No clear second band; the peak is later and spread
  (0.4–0.6 s after the cue), slope 0.43 rewarded, 0.28 unrewarded.
- **Latency from the choice lick** (max 0–1.5 s after the choice lick, end excluded, same threshold and
  edge rules). DA rewarded is still bimodal: a small early mode at 0.05–0.1 s (the tail of the cue
  response) and the reward peak at ~0.35–0.4 s. DA unrewarded passes on only 51 % of trials, and those
  peaks are at 0.05–0.15 s: again the decaying cue response. NE is unimodal, ~0.2–0.4 s.

So for DA the "latency" is mostly *which* response is the largest (cue vs reward), and after omissions
it is the cue response's timing. The choice-lick latency does not fix this for DA.

## 2. Raw coupling (per session → mouse mean → Wilcoxon over 10 mice)

| measure | all trials | within rewarded | within unrewarded |
|---|---|---|---|
| size r, Rachel 0.33–1 s | 0.296 (p 0.002; 10/10) | 0.171 (0.004; 9/10) | 0.114 (0.010; 8/10) |
| size r, early 0–0.5 s | 0.121 (0.006; 9/10) | 0.104 (0.010; 9/10) | 0.068 (0.11; 8/10) |
| size r, late 0.5–2 s | 0.270 (0.004; 9/10) | 0.104 (0.020; 8/10) | 0.099 (0.084; 8/10) |
| size r, full 0–2 s | 0.253 (0.002; 10/10) | 0.097 (0.020; 8/10) | 0.089 (0.19; 8/10) |
| latency ρ, from go cue | 0.174 (0.002; 10/10) | 0.089 (0.002; 10/10) | 0.050 (0.004; 9/10) |
| latency ρ, from choice lick | 0.185 (0.002; 10/10) | 0.099 (0.002; 10/10) | 0.045 (0.037; 8/10) |

The two mice with negative within-unrewarded size r (Rachel window) are 816212 (−0.105) and 818585 (−0.073);
816212 is also ≈ 0 within rewarded.

## 3. Given behaviour: partial correlations

Covariates per session and split (OLS residuals; ranks for the latencies): RT; the window's lick count
(S-4 `licks_<window>`; for the latencies `licks_full_0_2`); bottom-camera ME in the same window (S-4
`ME_bottom` `<window>`, raw; for the latencies `full_0_2`); the three together; RPE_earned (within outcome
only, where it is −Q_chosen + const); all four. For all trials, also outcome alone and outcome + the three.
Values: raw on the same trials → partial (share remaining; Wilcoxon p of the partial; mice > 0). Full table:
`coupling_summary.csv`; figures `coupling_raw_vs_partial.png` (Rachel window and both latencies) and
`coupling_raw_vs_partial_windows.png` (early, late, full).

**Within outcome (the trial-by-trial test).**

| measure, split | RT | licks | ME | RT+licks+ME | RPE | all four |
|---|---|---|---|---|---|---|
| size r Rachel, rewarded | 0.171→0.179 (105 %) | 0.171→0.125 (73 %; 9/10) | 0.166→0.107 (65 %; p 0.002; 10/10) | 0.166→0.129 (78 %; 10/10) | 0.172→0.172 (100 %) | 0.170→0.121 (71 %; p 0.002; 10/10) |
| size r Rachel, unrewarded | 0.114→0.112 (98 %) | 0.114→0.082 (71 %) | 0.120→0.091 (76 %) | 0.120→0.092 (77 %; p 0.020; 8/10) | 0.113→0.108 (96 %) | 0.119→0.083 (69 %; p 0.027; 8/10) |
| latency ρ cue, rewarded | 0.089→0.071 (80 %) | 0.089→0.087 (99 %) | 0.083→0.070 (84 %) | 0.083→0.064 (77 %) | 0.092→0.082 (90 %) | 0.086→0.060 (70 %; p 0.006; 9/10) |
| latency ρ cue, unrewarded | 0.050→0.043 (87 %) | 0.050→0.039 (79 %) | 0.043→0.030 (70 %) | 0.043→0.026 (61 %; p 0.28) | 0.050→0.049 (99 %) | 0.041→0.022 (55 %; p 0.28; 7/10) |
| latency ρ choice, rewarded | 0.099→0.081 (82 %) | 0.099→0.101 (103 %) | 0.094→0.088 (94 %) | 0.094→0.086 (92 %) | 0.100→0.093 (93 %) | 0.095→0.081 (85 %; p 0.006; 9/10) |
| latency ρ choice, unrewarded | 0.045→0.044 (99 %) | 0.045→0.030 (66 %) | 0.040→0.021 (52 %) | 0.040→0.019 (47 %; p 0.28) | 0.047→0.052 (112 %) | 0.040→0.022 (54 %; p 0.28; 6/10) |

Other windows, within outcome, "all four": early 0.114→0.069 rewarded (61 %, p 0.010), 0.078→0.048
unrewarded (62 %, p 0.23); late 0.097→0.080 (82 %, p 0.014) / 0.108→0.055 (51 %, p 0.10); full 0.093→0.079
(84 %, p 0.027) / 0.096→0.052 (54 %, p 0.23). ME alone takes the most from rewarded late/full (late
0.093→0.035, 38 %; full 0.090→0.039, 43 %; both n.s. after).

**All trials.** RT changes nothing (≈ 100 %). Outcome alone leaves 47 % of the Rachel-window r
(0.296→0.140, p 0.006, 9/10) and 35 % of the go-cue latency ρ (0.174→0.061). Licks or ME alone remove about as
much as outcome (they carry the outcome: more licking and movement after reward). Outcome + RT + licks + ME
leaves 0.107 (35 %, p 0.002, 10/10) for size (Rachel) and 0.030 (17 %, p 0.037, 9/10) for go-cue latency.
In the late and full windows ME alone takes the all-trials r to ≈ 0 (late 0.268→0.008, p 0.77; full
0.256→0.023, p 0.43).

**Summary.**
- *Amplitude.* Within outcome, behaviour (RT + licks + ME) explains about a quarter of the DA–NE r in Rachel's
  window, and RPE explains nothing beyond it; ~70 % remains with all four controls, still positive in
  10/10 (rewarded) and 8/10 (unrewarded) mice. RT explains nothing. ME and licks are the controls that
  matter, more so in the later windows.
- *Timing.* Within rewarded trials, 70–85 % of the latency ρ remains after all controls (p 0.006, 9/10).
  Within unrewarded trials the latency ρ is small (0.04–0.05) and after controls about half remains and
  it is no longer significant (p 0.28).
- *All trials.* Most of the coupling is the shared outcome effect plus movement; about a third of the
  amplitude r and a sixth of the latency ρ remain once outcome and behaviour are controlled.

## Other explanations, one per result

- **DA latency is bimodal (cue vs reward response).** The maximum depends on the relative sizes of the
  two responses, so a trial-by-trial "latency" for DA mixes response *size* (which wins) with timing. A
  latency ρ can then come from shared amplitude variation rather than shared timing.
- **DA latency after omission = cue response.** The DA–NE latency ρ within unrewarded trials then pairs
  a DA cue-response time with an NE response that is partly choice-locked; a weak ρ there may be cue
  processing speed or RT-related, not outcome timing.
- **Raw within-outcome size r (0.10–0.17).** Shared slow state within a session (arousal, satiety,
  engagement) not captured by per-trial RT, licks or ME could drive both; the per-session r does not
  remove within-session drift.
- **Partial size r ~70 % remains.** The covariates are coarse (one lick count, one ME mean per window);
  finer behaviour (lick timing, tongue kinematics, face or pupil) could explain more. ME and licks are
  also measured with noise, so their partials under-correct.
- **ME removes most all-trials r in late/full windows.** ME after the outcome differs strongly by outcome
  (consumption), so ME acts partly as an outcome regressor; with outcome in the model, ME adds little.
  It may also be that the signals drive movement or share a cause with it, not the other way round.
- **RPE explains none of the within-outcome r.** RPE varies little within outcome on many trials and the
  value signal may be carried by the pre-cue baseline, which `_bs` removes.
- **NE later than DA, latencies partly choice-locked.** Indicator kinetics (GCaMP in LC axons vs
  dLight) shape peak timing; latency differences are not timing claims about the neurons.

## Open questions for Matt

1. DA latency is a cue-vs-reward switch. Should DA timing be measured per response instead (cue peak in
   a fixed window after the go cue; reward peak in a window after the choice lick on rewarded trials,
   e.g. 0.2–1.0 s so the cue tail is excluded), or with an onset/half-rise time rather than the maximum?
2. For omissions, DA has no positive outcome response; should the unrewarded latency coupling use the
   dip time (minimum) for DA instead?
3. ME covariate: raw window ME (used here) or ME minus its pre-cue baseline (as the signals are)?
4. Should the within-session slow state be removed (e.g. running-median detrend of each signal across
   trials, as `kin_09`/`eph_10` do) before the within-outcome r, to separate trial-by-trial from
   slow co-drift?
5. The 4 `poor_model_fit` pair sessions are kept (as in `task_responses` §2); the RPE sets keep them too.
   Drop them from the RPE sets only?

## Choices I made

- **New module `analysis/task_coupling.py`** reusing `task_responses` (pair selection, grid loader,
  peak rule) instead of extending `task_responses.run`. Alternative: add sections there. Does not
  matter for the numbers.
- **Choice-lick latency window 0–1.5 s after the choice lick** (end excluded, first and last sample
  excluded as edges, peak − pre-cue baseline ≥ 1). Alternative: start later (e.g. 0.2 s) to skip the
  cue-response tail. It matters for DA (the early mode at 0.05–0.1 s is the cue response).
- **Slope of latency on RT by per-session OLS**, RT < 1 s (drops nothing), on trials whose latency is
  valid for that signal (not both). Alternative: robust (Theil–Sen) slope, or fitting each mode. With a
  bimodal DA latency any single slope is a mixture; the 2-D histogram is the main evidence.
- **"Cue mode" cut 0.15 s after the choice lick** (the trough of DA's rewarded peak − choice histogram).
  Alternative: a mixture fit. It matters only for the 30 % figure.
- **Partials as OLS residualisation per session and split, ranks for latencies** (partial Spearman), with
  the raw coefficient recomputed on the same complete-case trials. Alternative: one mixed model across
  sessions. Likely small differences.
- **Covariate windows.** Lick count and ME in the same outcome window as the amplitude; for latencies
  the full 0–2 s window (covers the go-cue search window, which is about −0.2 to 1.3 s from the choice
  lick). Alternative: licks/ME in the go-cue window itself. Could matter for the latency partials.
- **ME raw window mean** (not minus its pre-cue baseline), bottom camera only, sessions with usable ME
  (127 → 106 sessions, 10 mice). Alternative: `ME_bottom` `_bs`, or side camera / whisker pad. Not tested.
- **RPE control within outcome only** (RPE_earned; within an outcome it is −Q_chosen plus a constant, so
  one covariate covers both). For all trials I added outcome and outcome + behaviour instead, so that
  "licks/ME" are not read as behaviour when they mostly encode the outcome.
- **Windows: the four fixed ones** (Rachel 0.33–1 headline, early, late, full); Rachel 0.33–1.5 and
  `data_A` left out of this step (data_A is circular until S-4b; its lick counts are per region).
- **Session inclusion per split: ≥ 11 + number of covariates complete trials**, pooled session → mouse
  mean → Wilcoxon over mice (as `task_responses`). Alternative: trial-weighted. Likely small.
- **`poor_model_fit` pair sessions kept** throughout, as in `task_responses` §2 (it moved §2 numbers by
  ≤ 0.001 there).
