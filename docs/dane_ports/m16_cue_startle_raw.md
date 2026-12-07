# M-16 `cue_startle`, step 1: raw look

Question (plan row M-16, H.1): is the cue-aligned NE response (LC axons in PL) tied to the cue-evoked movement that
`s4_rtme_why` found (bottom-camera ME steps up 10-14 ms after the go cue, also without a response), i.e. a
startle/orienting response? And is DA's (lateral NAc)?

Scripts (no shared code changed): `m16_cue_startle_extract.py` (run from `code/dane`; per-session cache of cue-aligned
FIP and ME, ~5 min on 4 workers), `m16_cue_startle_raw.py` (numbers + figures, ~2 min). Output in
`/root/capsule/scratch/dane/m16/`: printed numbers `m16_cue_startle_raw_output.txt`, tables
`step_vs_response_rho.csv`, `pre_me_vs_baseline_rho.csv`, `response_by_step_group.csv`, `latencies_per_animal.csv`,
`trial_scalars.parquet`; figures below.

## Before anything: what the FIP trace can and cannot show about timing

- **Native FIP rate is 20 Hz** (`df_fip` sample spacing 50.016 ms, all sessions checked); the grid in
  `fip_sessions` is the same rate. Higher-rate FIP is not in the asset.
- Go cues fall at a uniform phase of the FIP frame clock (first sample after the cue: quartiles 12.3 / 24.9 / 37.7 ms,
  uniform would be 12.5 / 25 / 37.5), so interpolating each trial's native samples onto a 10 ms grid by their exact time from the cue gives a
  finer *average* than 50 ms. Figure `fig1b_native_vs_grid.png`: that average passes through the 20 Hz grid points.
- **Corrected 2026-12-07 (Matt): the first version put the native samples in 10 ms bins.** Each trial then lands in
  every fifth bin, so each bin averages a different fifth of the trials and the trace carries a sawtooth that repeats
  every 50 ms (largest in the small groups, e.g. still trials without a step). Each trial is now interpolated to the 10 ms
  grid first. Window responses (means of native samples) are unchanged; peaks of the averages were inflated by the
  sawtooth and are 3-20% lower now; half-max and peak times moved by 0-30 ms. All numbers below are from the rerun.
- **`df_fip['data']` is low-passed zero-phase.** Its `preprocessing` is `dff-bright_mc-iso-IRLS`, which ends with the
  pipeline's noise filter (2nd-order Butterworth, 3 Hz, `filtfilt`; `fip_utils.NOISE_LOWPASS_HZ`). That is why NE and DA
  start to rise ~50-80 ms *before* the cue in every figure, although ME is flat to the cue and cues are unpredictable.
  For this filter a step's 10% point moves 74 ms earlier, its 50% point stays within ~7 ms, and a fast peak moves
  ~30 ms later (simulated). So **onsets cannot be read from this trace at all; half-max times are roughly preserved
  (±~10 ms); peak times are late.** Ordering NE against a 12 ms ME step is out of reach with this signal.

## n at every filter

| step | sessions | mice | sites | trials |
|---|---|---|---|---|
| DANE_bilateral session table | 296 | 15 | | 143,839 (S-4 table) |
| with usable bottom-camera ME | 258 | 15 | | 125,439 |
| site rule with ME (`select_sites_with_me`, need_me, >= 5 sessions): 40 candidate sites -> 36 (dropped 809487 PL(R) 1 session, 809491 latNAcc(L) 2, 815334 PL(L) 4, PL(R) 4) | 258 | 15 | 36 | 125,439 |
| NE = PL sites | 106 | 9 | 10 | kept 47,887; no response 4,039 |
| DA = latNAcc sites | 258 | 15 | 24 | kept 115,123; no response 8,328 |
| medNAcc (2 sites) | not used | | | |
| side camera whole frame / whisker pad ROI (side camera passes screen) | 224 | 14 | | |
| trials: kept (responded, no auto water, not after it) / no response / responded not kept (dropped) | | | | 115,123 / 8,328 / 1,988 |
| "still before cue" (pre-cue ME <= session median, all trials) | | | | kept 57,331; no response 4,483 |
| per-session correlations: >= 20 trials (kept), >= 15 (RT > 0.3 s), >= 10 (no response), >= 8-10 (still subsets) | NE 77-111, DA 178-392 site-sessions (table) | | | |

No-response trials per session: median 17 (IQR 4-46); 150 sessions have >= 10.

## Per-trial measures

- ME step (bottom, 500 Hz, `floor_sd`): `me_pre` = mean -0.5..0 s, `me_post` = mean 10-40 ms, `step` = post - pre,
  `ratio` = post / pre. Kept: pre 0.72, post 2.03, step 1.03 (IQR 0.38-1.79), ratio 2.32 (> 1.5 on 72%, <= 1.1 on
  13.5%). No response: pre 0.62, post 1.68, step 0.69, ratio 2.00 (> 1.5 on 64%, <= 1.1 on 20%). Reproduces
  `s4_rtme_why` (70%, 2.4x). ME onset latency (s4's R0, searched to +0.2 s): found on 80% of kept trials, median
  20 ms; within-session terciles 12 / 20 / 50 ms.
- **Step size is mostly set by pre-cue movement**: within session, `me_pre` vs `step` Spearman median -0.48. Small-step
  trials are trials where the mouse was already moving (whiskers, body) before the cue (fig 1 col 2 and 4).
- FIP response: mean of native samples in a window after the cue minus the mean of -1..0 s (the S-4 baseline).
- RT (lick): kept median 0.161 s (quartiles 0.117 / 0.249); 86% < 0.3 s. Within-session terciles: fast median 0.114 s,
  slow 0.270 s.

**Window.** NE rises from the cue to a plateau at 0.25-0.35 s on kept trials and peaks at ~0.2 s without a response; DA
peaks at 0.21-0.23 s in both (fig 1). I used **0-0.3 s** as the primary window (covers the rise and the no-response
peak; also 0-0.1, 0.1-0.3, 0.3-0.6, 0-0.5, 0.5-1 s in the CSV). No window is before the lick on most kept trials (median
RT 0.16 s), so the lick-free tests are (a) no-response trials and (b) kept trials with RT > 0.3 s (the 3 Hz filter
still leaks ~0.1 s of the lick response backwards into the window's end). Chosen by eye from the same averages, but not
from the correlations.

## 1. Cue-aligned traces (`fig1_cue_aligned_zoom.png`, `fig1_cue_aligned_full.png`; mean ± SEM over animals)

- **ME**: all three traces step at the cue on responded and no-response trials (half-max 14-16 ms bottom/side, 18-22 ms
  whisker pad). Without a response the step is smaller and decays by ~0.5 s; with a response it plateaus to the lick
  and beyond. Fast vs slow RT: same step.
- **NE**: responded and no-response trials share the same rise up to ~0.12 s (to ~0.8 z), then diverge (kept
  plateau ~1.35 z at ~0.33 s, no response peak ~0.9 z at ~0.2 s, decaying). **Fast and slow RT give the same NE trace**
  up to ~0.4 s (half-max difference -10 ms, p = 0.06, 9 mice), although their licks are 160 ms apart. 0-0.3 s response:
  kept step terciles 0.88 / 1.03 / 1.05 z, no response 0.76 z.
- **DA**: diverges from the start: no response 1.07 z vs kept ~1.95 z (0-0.3 s); peak at ~0.21-0.23 s in both; fast RT
  a slightly higher peak (2.7 vs 2.4) that comes 10 ms later (p = 0.004, 15 mice), and faster decay. Same trace in every ME-step tercile.
- Alternative: the shared early NE rise on responded and no-response trials is what a cue (auditory) response would
  give as well as a movement-locked one: both are present on all trials.

## 2. Trial by trial: ME step vs NE / DA response (`fig2_step_vs_response_rho.png`, `fig2b_response_by_step_group.png`)

Spearman within session -> site -> animal; Wilcoxon over animals (NE 9 mice, DA 15). 0-0.3 s window:

| | NE rho vs step | NE vs `me_pre` | NE vs `me_post` | DA vs step |
|---|---|---|---|---|
| kept (111 site-sessions, 50,048 trials) | 0.11 (p = 0.039) | -0.12 (0.039) | 0.02 (0.50) | 0.03 (0.33) |
| kept, RT > 0.3 s (9,169) | 0.15 (0.020) | -0.14 (0.020) | 0.03 (0.36) | 0.01 (0.89) |
| no response (4,038) | 0.19 (0.012) | -0.16 (0.020) | 0.08 (0.004) | 0.03 (0.72) |
| kept, still before cue (24,647) | 0.04 (0.098) | -0.06 (0.16) | 0.03 (0.25) | 0.05 (0.026) |
| kept, still, RT > 0.3 s (4,814) | 0.07 (0.078) | -0.09 (0.023) | 0.05 (0.078) | 0.03 (0.46) |
| no response, still (2,372) | -0.01 (0.95) | -0.07 (0.46) | -0.03 (1.0) | 0.06 (0.36) |

(0-0.5 s: NE vs step 0.16 / 0.21 / 0.26, all p = 0.004; still subsets 0.01-0.06, n.s.)

- **The NE-step correlation is carried by pre-cue movement, not by the size of the evoked movement.** NE's pre-cue
  baseline (-1..0 s) follows pre-cue ME (rho 0.39 kept, 0.41 no response, p = 0.004); a trial that starts while the
  mouse is moving has a high NE baseline, a small ME step and a small baseline-subtracted NE response. The post-cue ME
  level alone barely predicts NE (0.02-0.08), and among trials where the mouse was still before the cue the step
  predicts NE weakly (0.04-0.07) or not at all (no response, -0.01).
- Group means (0-0.3 s, z): NE kept step T3 - T1 = 0.17 ± 0.06 (p = 0.039); no response large - small step 0.22 ± 0.07
  (p = 0.039). DA: 0.05 ± 0.07 (p = 0.39) and 0.08 ± 0.09 (p = 0.56).
- **NE when the ME step is absent** (ratio <= 1.1): kept 0.64 z (6,129 trials, 9 mice, p = 0.004 vs 0), vs ~1.0 with a
  step; no response 0.29 z (679 trials, p = 0.020; 0-0.5 s: 0.14, n.s.). These trials mostly started with movement
  (ME at -0.2 s ~1.9 vs 0.6) and the NE trace was already raised before the cue (fig 1, col 4). Restricted to trials
  still before the cue: kept, no step 0.74 z (1,089 trials, 8 mice) vs step > 2x 1.09 z (19,878), difference
  0.37 ± 0.14 (p = 0.078); no response, no step 0.40 z (251 trials, only 4 mice) vs 1.04 z. So **NE has a cue response
  without a visible ME step**, of perhaps two-thirds the size, on few trials.
- DA has no relation to the ME step, except a small positive rho among kept trials still before the cue (0.05-0.06,
  p = 0.001-0.03 in windows from 0 to 0.6 s), which is absent with RT > 0.3 s and on no-response trials, so it may be
  lick-related.
- Alternatives: (i) the NE baseline-ME coupling may be NE driving movement (arousal) rather than movement driving NE;
  (ii) a ceiling or the baseline subtraction itself (high baseline -> smaller increase) would make the same
  step-NE correlation with no causal link; (iii) "no step" in whole-frame ME may still hide a small movement (whole
  frame dominated by whiskers; ratio <= 1.1 is a crude cut).

## 3. Timing (`fig3_timing_normalized.png`, `latencies_per_animal.csv`)

Half-max of the animal-mean trace (peak in 0-1 s), median over animals:

| | bottom ME | whisker pad | NE | DA |
|---|---|---|---|---|
| kept | 16 ms (peak 56 ms) | 22 ms | 65 ms (peak 345 ms) | 85 ms (peak 225 ms) |
| no response | 16 ms | 20 ms | 45 ms (peak 165 ms) | 85 ms (peak 205 ms) |

- NE and DA reach half-max 30-70 ms after ME. With a 3 Hz zero-phase filter and an unknown indicator rise time
  (axonal GCaMP, tens of ms or more), an NE response that started *at* the cue, before the movement, would look the
  same. **Whether NE starts before or after the ME step cannot be decided from this trace.**
- **NE does not follow the ME onset's trial-to-trial timing**: trials split by ME onset latency (terciles 12 / 20 /
  50 ms) have the same NE half-max (difference 0 ms, p = 0.63, 9 mice) and peak time (+10 ms, p = 0.56); DA half-max likewise
  (0 ms; peak 10 ms earlier on early-onset trials, p = 0.04). Nor does NE follow the lick (RT terciles: half-max -10 ms, p = 0.06). A response locked to the movement with a fixed delay would
  shift by ~40 ms; at ±10 ms half-max precision of these averages that is detectable but small, so this weakly favours a
  cue-locked over a movement-locked NE (and DA) response.
- Alternative: cue-locked and movement-locked are nearly the same event here (ME follows the cue by 12-50 ms in 80% of
  trials), so the latency split has little leverage; the late-onset tercile also has a smaller step.

## What a step 2 could be

1. **Unfiltered FIP for timing.** Read the NWB's `dff-bright` stage (bleach-corrected, before motion correction and the
   3 Hz filter; `fu.load_nwb_stages` exists in the flat code) or the raw G channel, at 20 Hz, and repeat Q3 with the
   phase-binned averages; deconvolve with an indicator kernel if one is known for the axonal sensor.
2. **Trial-level model** (per site, then animal): NE response (or raw post-cue level) ~ NE baseline + `me_pre` +
   `me_post` (or step) + RT + outcome history, mixed effects by session/animal; the question is whether `me_post`
   (evoked movement) explains NE beyond baseline and pre-cue movement. On no-response trials alone as the lick-free
   test.
3. **Continuous regression** (as M-3 `task_regression`): cue event kernel + lagged ME kernel (bottom / whisker pad) on
   the 20 Hz trace; does the cue kernel of NE shrink when the ME kernel is added? The cue-locked vs movement-locked
   comparison like `eph_11`'s cue- vs movement-locked GLM.
4. Pavlovian or cue-only sessions, if any exist in the assets, would separate cue from orienting movement directly.

## Choices I made

- **FIP signal = `df_fip['data']` z-scored as the grid**, baseline -1..0 s (S-4 standard). Alternative: -0.5..0 s or
  no subtraction; baseline choice matters here, because the pre-cue NE level follows pre-cue movement (reported both ways).
- **Native samples interpolated to 10 ms** for the averages (was 10 ms bins until 2026-12-07; see section 1); the 20 Hz
  grid agrees (fig 1b). Alternative: average the 20 Hz grid only; same curves, coarser.
- **Step = mean ME 10-40 ms minus mean -0.5..0 s** (difference; ratio and `me_post` alone also reported); terciles
  within session over kept trials; no-response trials split at their session median (too few for terciles). Alternative:
  peak instead of mean, other windows; likely small.
- **"Still before cue" = pre-cue ME <= the session median over all trials**; "no step" = ratio <= 1.1. Both untuned
  cut-offs; the still/no-step cells are small (251-1,089 trials).
- **Window 0-0.3 s** chosen from the averages (not from the correlations); others in the CSVs, same pattern.
- **Lick-free tests** = no-response trials and kept RT > 0.3 s; not lick-aligned analysis. The filter leaks ~0.1 s
  backwards, so RT > 0.3 s is only partly lick-free.
- **Kept trials only** for the responded condition (1,988 responded-but-not-kept dropped); no value columns used, so
  no `poor_model_fit` filter.
- **Pooling** session -> site -> animal; Wilcoxon on animals; no multiple-comparison correction (many windows x subsets
  tested; read p ~ 0.02-0.05 as weak).
- **medNAcc** (2 sites) left out; DA = lateral NAc only, as asked. ME pooled over all sessions of an animal (not only
  its NE sessions).
- **Half-max latency** on animal-mean traces (pre-cue ME subtracted for ME; FIP already baseline-subtracted), peak
  searched in 0-1 s. Times are on the 10 ms grid; per-animal values in the CSV.
