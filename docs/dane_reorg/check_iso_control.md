# Check of A-1 (isosbestic control), branch `remote/dane-r-iso-control`

_2026-12-16, independent checker. Own code (scripts and tables in `/root/capsule/scratch/dane/r_check_iso/`: `c1.py`
cache vs NWB, `c2*.py` beta and bands, `c3*.py` events / ME / injection, `c5.py`, `c6*.py`, `c7.py`, `c8*.py`).
`analysis.iso_control` was not imported; `shared/` loaders (sessions, ME, site selection, `label_context`) were used.
The builder's code, cache and outputs were not touched._

## Verdicts

| # | Check | Verdict |
|---|---|---|
| 1 | Cache integrity | PASS |
| 2 | beta 1.3 with r 0.04; "injects noise" | PASS on the numbers, CONCERN on the wording |
| 3 | Event responses recomputed | PASS |
| 4 | Power of the control, bounds, injection | PASS with CONCERNS (bounds are looser than "at most 6 %"; see below) |
| 5 | Scaling and filter order | PASS |
| 6 | Document vs tables | PASS on numbers (about 45 checked), FAIL on two sentences, CONCERN on summary claim 1 |
| 7 | Code rules | PASS, two minor CONCERNS |
| 8 | Broken channel | PASS (confirmed), CONCERN on a stated exclusion rule |

## 1. Cache integrity: PASS

12 sessions drawn with seed 7, one per mouse for 12 of the 15 mice (7 of them NE sessions): 27 site channels, 7 NE.
I re-read `G_f_dff-bright`, `Iso_f_dff-bright` and `G_f_dff-bright_mc-iso-IRLS` of every fibre from the public NWB (S3),
filled nothing (no NaNs), applied my own 3 Hz zero-phase 2nd-order Butterworth over the full recording, and took
the nearest NWB sample to each asset row's `raw_timestamps`.

- Cached `iso`, `g_unc`, `g_cor` equal mine: max |difference| 0.0 for all 27 channels. Cached `g_cor` equals the asset
  `data`: 0.0.
- Fibre-to-channel mapping: I correlated every NWB fibre's corrected stage with every asset channel of the session
  (all 4 fibres x all channels, 108 pairs). For all 27 channels the best fibre is the cached one, with r = 1.000000
  (min 0.9999999999999998); the best other fibre has r up to 0.987 (below).
- Index of all 662 channels: status ok 662, no NaNs in G or Iso (bleach stage), `max_dt_match_s` 0, `cor_maxabs` 0,
  reconstruction (filtered G − beta x filtered Iso − constant) 99.9th percentile |difference| 0.004–0.09 % of the
  SD (max 0.0009 of SD).
- CONCERN (not for A-1): the two DA fibres of one session sometimes carry nearly the same corrected signal
  (r of the corrected stages: 808054_2025-09-26 0.987, 818580_2025-11-17 0.972, 809487_2025-09-25 0.921,
  816212_2025-12-01 0.917). The mapping is unambiguous (the other fibre never reaches 1.0), but bilateral DA that is
  this similar is either real or optical crosstalk; it matters for anything that treats the two DA fibres as independent
  sites (stage 1 counts DA per fibre, 392 site-sessions).

## 2. beta ~ 1.3 and r ~ 0.04: PASS (numbers), CONCERN (wording)

From the cache, 662 channels (DA latNAcc 457, NE PL 143, medNAcc 62), median and IQR over site-sessions:

| | beta | var(corrected) / var(uncorrected) | r(Iso, uncorrected) | r(Iso, corrected) | SD Iso / SD corrected |
|---|---|---|---|---|---|
| NE PL (143) | 1.30 (0.99–1.76) | 1.41 (1.20–1.61) | +0.036 | −0.54 | 0.40 |
| DA latNAcc (457) | 0 (0–0.31); 0 in 66.5 % | 1.000 | −0.26 | −0.26 | 0.063 |
| medNAcc (62) | 0.27; 0 in 27 % | 1.000 | −0.003 | −0.08 | 0.13 |

Per mouse (median of the mouse's sessions), NE: beta 0.70–1.98, var ratio 1.01–1.82 (8 of 10 mice above 1.2),
r(Iso, uncorrected) −0.03 to +0.10, r(Iso, corrected) −0.15 to −0.67. The builder's numbers (1.30, 0.04, −0.53, 1.4x,
DA 67 % zero) reproduce.

**Why beta 1.3 with r 0.04.** The pipeline fits beta only on the slow part of the traces (G and Iso low-passed
at 0.05 Hz, robust asymmetric-Tukey regression, clipped at 0; `fip_utils.iso_beta_steps`: the fit equals the band slopes
below 0.01 Hz and 0.01–0.05 Hz weighted by Iso's power) and then applies that one number at all frequencies. I split
the NE traces (143 site-sessions) into bands:

| band | r(G, Iso) median | OLS slope of G on Iso | share of G variance | share of Iso variance | implied var(G − 1.3 Iso) / var(G) |
|---|---|---|---|---|---|
| < 0.01 Hz | 0.69 | 1.34 | 0.09 | 0.08 | 0.55 |
| 0.01–0.05 Hz | 0.18 | 0.76 | 0.08 | 0.02 | 1.00 |
| 0.05–0.5 Hz | −0.06 | −0.26 | 0.40 | 0.15 | 1.20 |
| 0.5–3 Hz | −0.03 | −0.04 | 0.27 | 0.58 | 2.02 |

So beta 1.3 is the slope of the slow shared drift (bleaching and slow light changes: r 0.69 below 0.01 Hz, slope
1.34 = the median beta). That band holds about 8 % of both signals' variance; 90 % of Iso's variance is above 0.05 Hz,
where it is uncorrelated with the sensor (r about 0). Whole-trace r is dominated by that fast part, hence 0.04. Both numbers
are right and consistent: var(corrected) / var(uncorrected) = 1 − 2 beta r (sI/sG) + beta^2 (sI/sG)^2, which with
beta 1.3, r 0 and sI/sG 0.47 gives 1.37 (observed 1.41).

**"Injects noise": right above 0.05 Hz, incomplete overall.** Above 0.05 Hz the correction adds 1.3 x Iso, which is
uncorrelated with G, and doubles the 0.5–3 Hz variance. Below 0.01 Hz it removes shared drift (variance x 0.55). The
net is +40 % variance because 0.5–3 Hz carries most of the power. Suggested wording: "applies a beta fitted on the slow
drift (< 0.05 Hz) to the whole 0–3 Hz trace; above 0.05 Hz Iso is unrelated to the sensor, so subtracting it adds Iso
noise".

**DA beta = 0 (67 %).** Not "Iso is small": in 98 % of the 304 DA site-sessions with beta 0 the slow-band slope of G on
Iso is negative (median r −0.34), and the pipeline clips at 0. Where it is positive beta is 0.58 (median) and the
slow-band slope is 0.32. DA's Iso is slowly anticorrelated with the sensor (median whole-trace r −0.26), so the
correction is switched off, not small.

**NE's r with ME, corrected vs uncorrected, per mouse** (session -> site -> mouse mean, lag 0, ME span):

| mouse | 800886 | 809487 | 809491 | 816212 | 816214 | 818585 | 818586 | 820688 | 820691 | mean |
|---|---|---|---|---|---|---|---|---|---|---|
| corrected | 0.452 | 0.466 | 0.573 | 0.543 | 0.628 | 0.438 | 0.688 | 0.496 | 0.472 | 0.529 |
| uncorrected | 0.454 | 0.526 | 0.644 | 0.662 | 0.670 | 0.566 | 0.746 | 0.608 | 0.532 | 0.601 |
| difference | +0.002 | +0.059 | +0.071 | +0.118 | +0.042 | +0.127 | +0.058 | +0.112 | +0.060 | +0.072 |

Uncorrected is higher in 9 of 9 mice (by 0.002 to 0.127), matching the builder's means (0.529, 0.601). As a slope on the
stage axis the two are equal (0.529 vs 0.516), so the correction lowers r by adding variance, not by removing
movement-locked signal.

## 3. Events recomputed: PASS

My own window means (half-open [a, b), samples rounded as `su.grid_index`), events from the trial table (rewarded =
responded, earned reward, no extra reward, in the span) and ME onsets not within (−0.5, 1.0) s of a lick and
`label_context == "quiet"`, 503 site-sessions (DA 392, NE 111), session -> site -> mouse. Mouse means in signal SDs:

| event | signal | corrected | uncorrected | Iso | mice + | Wilcoxon p | builder Iso |
|---|---|---|---|---|---|---|---|
| go cue, rewarded | DA (15 mice) | 2.133 | 2.163 | 0.031 | 8 | 0.21 | 0.031 |
| ME onset, no licking | DA | 0.092 | 0.092 | 0.0002 | 7 | 0.93 | 0.0002 |
| go cue, rewarded | NE (9 mice) | 1.132 | 1.091 | −0.031 | 2 | 0.020 | −0.031 |
| ME onset, no licking | NE | 0.394 | 0.368 | −0.023 | 1 | 0.008 | −0.023 |

- Rewarded go cue: identical to the builder's session values at every one of the 503 site-sessions (max |difference|
  0.0) and to stage 1's stored session values (4e-9).
- ME onset without licking (489 site-sessions with at least 3 events): mouse means identical to 4 digits; session
  values differ by up to 0.125 (corrected) and 0.010 (Iso), r 0.9997 and 0.9998 with the builder's. The source is the
  lick set used for "no lick" (I used unfiltered licks, stage 1 the 40 ms refractory-filtered ones); not a concern.

## 4. Power of the control: PASS with CONCERNS

**4a. 95 % CI over mice of the Iso response**, and as a fraction of the corrected response (bootstrap over mice of
mean(Iso) / mean(corrected), 5000 resamples; t-interval on the per-mouse ratio in the last column):

| event | signal | Iso response, 95 % CI (signal SDs) | Iso / corrected, 95 % CI | per-mouse ratio, t 95 % CI |
|---|---|---|---|---|
| go cue, rewarded | DA | 0.031 (−0.009, +0.071) | +1.4 % (−0.0 %, +3.3 %) | (−0.3 %, +3.6 %) |
| ME onset, no licking | DA | 0.0002 (−0.006, +0.006) | +0.2 % (−6.5 %, +5.9 %) | (−11 %, +9 %) |
| go cue, rewarded | NE | −0.031 (−0.059, −0.003) | −2.7 % (−4.8 %, −1.1 %) | (−5.0 %, −0.3 %) |
| ME onset, no licking | NE | −0.023 (−0.034, −0.011) | −5.8 % (−8.5 %, −3.9 %) | (−13.8 %, −0.6 %) |
| slope on ME, all time | DA | 0.015 (0.0003, 0.030) in the checker's slope | 5 % (upper CI 10 %) | |
| slope on ME, all time | NE | −0.011 (−0.015, −0.007) | −2.1 % (upper CI of |.| 5.1 %) | |

Exclusion statements, if Iso is a gain-1 copy of the artefact in the sensor (the premise of the correction):
"an artefact shared with Iso larger than X % of the effect is excluded", X = 3.3 % (DA, rewarded cue), 6.5 % (DA, ME
onset without licking), 10 % (DA, ME slope), 4.8 % (NE, rewarded cue; the Iso response is negative, so no
same-sign artefact at all), 8.5 % (NE, ME onset without licking; 14 % with the per-mouse t-interval), 5 % (NE, ME slope).
For NE the sensor's artefact gain relative to Iso is probably above 1 (beta 1.3): multiply the NE bounds by about 1.3.

CONCERNS:
- The headline "at most about 6 %" is the mean-over-mice value of the strongest event. The CI bounds above are up to
  8.5 % (14 % per-mouse t), and single mice are higher: DA rewarded cue, mouse 800886 Iso +0.233 = +11 % of its 2.04
  (11 of the 25 DA site-sessions with Iso > 0.2; the others are 816212, 809487, 818580); NE 809491 −0.115 = −9.4 %;
  NE ME onsets, 816212 −26 % (corrected response 0.089), 818586 −11 %, 809491 −10.5 %.
- The NE Iso dip is real (Iso moves by −0.023, 8 of 9 mice negative at ME onsets, 7 of 9 at rewarded cues) and opposite in sign. The bound above is a bound
  on |Iso response|, not on a same-sign artefact hidden behind an Iso-specific negative component: if Iso has its own
  negative movement response, a positive shared artefact of up to (that size + the bound) could exist. State it.
- The same-axis bound is only on events and ME coupling. The reward tail is not 1 to 3 %: DA tail Iso (mean over mice
  of the difference, reward minus no reward, pre-cue) is −0.010 / corrected 0.403 at 5–6 s (−2.4 %), but −0.026 /
  0.053 (−50 %) at 20–60 s, 1 of 14 mice positive, Wilcoxon p < 0.001; NE tail Iso −0.007 / 0.069 (−10 %) over 5–13 s and
  −0.011 / 0.088 at 5–6 s (−13 %).

**4b. Positive-control injection (NE).** 20 NE site-sessions, 9 mice (2 per mouse, seed 11, plus 2 more). Artefact =
k x (ME on the stage grid, floor/SD) convolved with a causal 0.1 s gamma kernel (sum 1), added in signal SDs to BOTH
the uncorrected sensor and Iso (gain 1). k per session so that the artefact's response at ME onsets without licking
(stage 1 window) is 10 %, 25 % or 50 % of that session's corrected response there (mean over these sessions 0.402).
The corrected trace is rebuilt as uncorrected − beta x Iso with the session's cached beta (not refitted).

| artefact (share of the ME-onset response) | 0 % (real data, same 20) | 10 % | 25 % | 50 % |
|---|---|---|---|---|
| Iso response at ME onsets, mice mean (CI) | −0.031 | +0.009 (−0.016, +0.034) | +0.070 (+0.025, +0.115) | +0.170 (+0.078, +0.262) |
| mice with Iso response > 0, Wilcoxon p vs 0 | 2 of 9 (negative, p 0.02) | 6, p 0.36 | 8, p 0.020 | 8, p 0.008 |
| Iso response at rewarded cues | | +0.051 | +0.174 | +0.380 |
| Iso r with ME (mean over mice, p) | −0.028 (0.039, negative) | +0.082 (0.074) | +0.195 (0.039) | +0.323 (0.027) |
| Iso slope on ME (signal SDs per ME SD) | −0.011 | +0.034 | +0.100 | +0.210 |
| uncorrected response at ME onsets | 0.37 | 0.408 | 0.468 | 0.569 |
| corrected response at ME onsets | 0.402 | 0.395 | 0.384 | 0.366 |
| uncorrected r with ME / corrected r | 0.60 / 0.53 | 0.61 / 0.52 | 0.62 / 0.51 | 0.62 / 0.49 |

Reading: Iso detects the artefact. Against zero, a shared artefact of 25 % and 50 % is detected (response p 0.02 and
0.008; r p 0.04 and 0.03); at 10 % it is not (p 0.36, 0.07) because the real NE Iso dip of −0.03 offsets the injected
+0.04, and with only 20 site-sessions the CI is +-0.025. With all 111 NE site-sessions the observed CI half-width is
0.011, so a 10 % artefact (+0.039) added to the real dip would sit near +0.01 to +0.02 above zero; the observed value
−0.023 (CI −0.034 to −0.011) is below that. In practice the control detects shared artefacts of 25 % of the effect at
this sample size, and shared artefacts of about 10 % only in combination with the all-site CI of 4a. A null in Iso at Iso's noise
level is therefore informative down to about 10 % (4a) and clearly down to 25 % (4b).

Second finding of the injection: with beta 1.3 the correction **over-subtracts** a gain-1 shared artefact, (1 − beta)
x artefact = −0.3 x artefact, so the corrected response falls (0.402 to 0.366 at 50 %) while the uncorrected rises
(0.37 to 0.57) and Iso rises. If a shared motion artefact existed, the corrected NE would hide most of it, and the
uncorrected NE and Iso would show it. Neither does (uncorrected 0.368 vs corrected 0.394 at this event, Iso −0.023).
Worth a sentence in the results.

## 5. Scaling: PASS

- `signal_sds` divides each trace (minus its own grid mean) by the SD (ddof 1) of that session's corrected trace on the
  grid; my recomputation with `rec["z"]` reproduces the cached corrected trace to 0.0 and the stage 1 session responses
  to 4e-9, so the unit is the stage's z. Same fixed divisor for corrected, uncorrected and Iso within a channel.
- The 3 Hz filter is applied by `build_session` to the full NWB series (`lowpass(gb, fs)` before indexing
  `[j]`), not to the cropped rows. The asset rows are a stretch inside a longer recording: NWB samples minus asset rows
  = 12,027 at minimum (median 12,302; 662 channels), about 10 minutes on both sides together, so no filter edge reaches
  the grid. The corrected stage is not filtered again (NWB stage already 3 Hz low-passed; equals the asset exactly).
  On the grid, `np.interp` from the asset's own timestamps is the stage's interpolation (max difference 0.0).
- Nearest-sample matching of asset rows to NWB samples: max time offset 0.0 s in all channels.

## 6. Document vs tables: PASS on numbers, two sentences to fix

About 45 numbers checked against `/root/capsule/scratch/dane/r_iso_control/` and against my recomputation, all
matching to the printed digits: events table (all 4 corrected / uncorrected / Iso / mice+ / p rows I recomputed, 12 more
in `events_summary.csv`), movement table (r and slope, all, in, out; DA and NE; 18 values, `movement_summary.csv`,
`movement_slope_summary.csv`), model table (NE and DA, 28 values; the "without the broken channel" values 0.0003 and
14/15, and −0.0012 and 13/15, re-derived from `model_sessions.csv`), tail table (DA 5–6 s 0.403 / 0.408 / −0.010, 3/15,
p 0.018; 13–20 s; NE), summary fractions (1.4 %, −1.3 %, 0.2 %, −2.7 %, −4.6 %, −3.6 %, −5.8 %, 3.6 %), counts (503 =
392 + 111 fits), cache numbers (beta 1.30, IQR, 67 %, Iso SD 0.064 / 0.40, r +0.04 / −0.26, uncorrected NE SD 0.85,
broken channel 10.1, 25 of 392 DA site-sessions with Iso > 0.2 from 4 mice). One small rounding: "IQR 0.99–1.74"
for NE beta is 0.99–1.76 on all 143 NE channels (the builder's 596 site-sessions without the non-ME ones).

n before and after every filter: given (site rule, 5-session rule, >= 3 events, tail filters), with mice. Missing: the
step "ME onset without licking: 251 of 258 DA site-sessions" is there, the sessions dropped by the broken-channel
statement are not (see 8). Every section 1–5 has an "Else" line; section 6 (summary) has none and "Answer in brief"
points 1 to 4 carry none of their own.

FAIL (sentences):
1. Section 5: "(≤ 0.01 signal SDs, slightly negative, from 5 to 60 s)". At 20–60 s DA Iso is −0.026 (1 of 14 mice
   positive, p < 0.001) against a corrected 0.053; the bin is in `tail_diff_mouse.csv`.
2. "Iso carries at most ~6 % of any corrected movement/task effect" (Answer in brief, 1 and the summary): see 4a. True for
   the stage 1 event means and the ME slope, not for the NE tail (−10 to −13 %), the DA 20–60 s tail (−50 %) or single
   mice (DA +11 %, NE −9 % to −26 %).

CONCERN: "Iso is at most 1.4 % of the corrected response for DA" is a point estimate; the CI reaches 3.3 %.

## 7. Code rules: PASS

- `analysis/iso_control.py` imports only `shared.*` (behavior, config, coupling, fip_sessions, iso, motion_energy,
  signal, stats, style, task_model, trial_table, selection, sites) and external libraries; no other analysis file.
- Copied functions diffed against the originals (AST source, signals_overview.py and encoding_model.py):
  `_lags`, `_since_last` identical (docstring dropped); `_eta` identical (argument renamed); `_response` identical
  with the `anchor` argument dropped (default anchor = event, as used); `apply_refractory` identical except the
  early return for `refractory_s` of 0 or None (not used: setting 0.040); `context_events` identical except the
  timing table not built and `settings.instructed_drop_auto_water` renamed `drop_auto_water`; `model_licks`
  = `filtered_licks` with the lick-keep-choice option fixed to on and the pre-filter licks taken from
  `licks_all`; the Gram-matrix cross-validated R² block equals `Fitter.r2_cv` line for line. The equality checks in the
  document (4e-16, 2.4e-15, 0.0) support it.
- Nothing writes under `scratch/dane/reorg/`: `STAGE_DIR` is read with `pd.read_parquet` once; `main` writes only into
  `--out-dir` (default `r_iso_control`) and the cache into `iso_cache`.
- CONCERN (minor): two analytic choices live outside `Settings` and so outside `settings.json`: the 3 Hz low-pass and the
  bleach-only stage (`NOISE_LOWPASS_HZ`, `BLEACH` in `shared/iso.py`, fixed into the cache), and the tail bins
  that the summary table averages are matched by label strings (`"(5, 6]"`, ...) in `summary_table`, not by
  `tail_summary_bins`.
- CONCERN (minor): `shared/iso.py` is a port of `code/fip_utils.py` (README rule: shared code in `shared/`); the
  copy of `iso_beta_steps` was not ported, so the beta explanation in the results document rests on `fip_utils`,
  which `code/dane` may not import. Not a rule break; mention where the explanation comes from.

## 8. The broken channel: PASS (confirmed), CONCERN (exclusion rule)

- `818580_2025-11-26` latNAcc(R): Iso SD 1.38 dF/F (typical 0.0078, 170 x), 10.06 signal SDs, beta 0.0004, r(Iso,
  uncorrected) −0.07; the other fibre of the session (latNAcc(L)) is normal (SD 0.0068). No other channel of 662 has Iso
  SD above 1 signal SD (next: `816212_2025-12-11` latNAcc(L) 0.90, beta 0.028; `820691_2026-01-13` PL(L) 0.88,
  beta 0.60, both within the range of NE-sized values); none is flat (smallest Iso SD 0.0022 dF/F, 0.028 signal SDs,
  `808054_2025-09-04`). Highest log-ratio to the region median after the broken one: `816212_2025-12-11` (x 14 of
  DA's median).
- Effect of excluding it: DA event responses and ME r do not change in the third digit (rewarded cue 0.0309 to 0.0304,
  ME onset 0.0002 to 0.0000, r 0.094 to 0.095), because its corrected trace is untouched (beta 0) and the response
  is in signal SDs (rewarded cue +0.37 there). The stage 3 signal SD² means do change (ME added last −0.0012 to
  +0.0003, 13/15 to 14/15 mice positive; all three −0.0021 to +0.0021): the model rows for DA Iso should be reported
  without it.
- Required: a stated rule rather than a one-off ("Iso SD above 3 signal SDs", which flags only this channel; the
  next is 0.9), applied in `iso_control.py` as a `Settings` field (`iso_sd_max_sig`), with the count in `counts`
  (n before 596 site-channels, n after 595) and both versions of the DA model means kept.

## Required fixes (before the document is final)

1. Replace "Iso carries at most ~6 % of any effect" by the CI bounds of 4a (3.3 %, 6.5 %, 4.8 %, 8.5 %), state the
   equal-gain assumption and that NE's gain is probably about 1.3, and say that single mice and the tail are larger
   (DA mouse 800886 +11 %; NE tail −10 to −13 %; DA 20–60 s tail −50 %).
2. Fix the sentence in section 5 ("≤ 0.01 ... from 5 to 60 s"): the 20–60 s DA bin is −0.026.
3. Add a stated exclusion rule for broken Iso channels to `Settings` and report the DA model rows with it (8).
4. Add the injection result (4b) and the over-subtraction remark; record the injection as a section of the entry point
   (`Settings`: artefact kernel, fractions, seed, number of site-sessions) so it reruns, or say it is a checker's test.
5. Add "Else" lines to the summary and to Answer in brief 1 to 4 (or a pointer to the sections' lines).

## Wording changes for the results document

- Beta: "beta is fitted on the slow drift (< 0.05 Hz, where Iso and the NE sensor correlate at 0.7 below 0.01 Hz) and
  applied to the whole trace; above 0.05 Hz Iso is uncorrelated with the NE sensor (r about 0) and carries 90 % of its
  variance, so the correction adds Iso noise there and removes drift below 0.01 Hz (net variance +41 %)."
- DA beta: "beta is 0 in 67 % of DA site-sessions because the slow-band fit gives a negative slope (98 % of those) and
  the pipeline clips at 0", not "because Iso is small".
- "A shared artefact larger than X % of the effect is excluded (Iso response 95 % CI over mice)", with the X above, "if
  Iso carries the artefact with the sensor's gain and has no movement response of its own".
- NE: "the corrected NE trace under-represents a gain-1 shared artefact (beta > 1 over-subtracts it); the uncorrected NE
  and Iso would show it, and they do not".
- Section 2 / 3: "Iso responds with small, negative deflections (−0.02 to −0.03 signal SDs, 7 to 9 of 9 mice) at all NE events:
  in size 2 to 6 % of the response, opposite in sign".
- Mention that the two DA fibres of some sessions correlate at 0.92 to 0.99.

## What I could not verify

- Whether 415 nm excitation is ligand-independent for dLight; the DA Iso pattern (positive r with ME 0.09, lag about
  1 s, rewarded-cue rise in mouse 800886) is compatible with a small DA dependence or a slow haemodynamic response,
  and I cannot distinguish them from these data.
- The stage 2 shift null and the stage 3 cross-validated R² were checked only through the builder's equality
  with the stored stage outputs and my agreement on the corrected / Iso means, not recomputed from scratch.
- The tail section's rows are stage 6's stored table; I spot-checked its tables, not the construction.
- The injection tested only NE, only equal-gain artefacts and a fixed beta; a refitted beta would change the corrected
  rows slightly (the artefact has little slow-band power).
