# A-1: isosbestic (Iso) control for motion artefact

_2026-12-15. Entry point `code/dane/analysis/iso_control.py`; cache `code/dane/shared/iso.py`. Outputs in
`/root/capsule/scratch/dane/r_iso_control/` (tables, figures, `run.log`); cache in `/root/capsule/scratch/dane/iso_cache/`
(one `.npz` per session and `index.csv`). Figures also in `docs/dane_results/figures/iso_control/`._

## The question

Stages 1 to 6 say "no isosbestic channel here". Is the relation between the signals and movement neural, or could a
fibre or tissue motion artefact produce it? The trace every stage reads (`df_fip['data']`) is already corrected:
the pipeline fits `beta` (robust regression, below 0.05 Hz) of the bleach-corrected sensor (G) on the bleach-corrected
Iso, subtracts `beta` x Iso and low-passes the result at 3 Hz. Nobody had looked at Iso itself or at what the
correction changed. Here three traces of every DA and NE site go through the stage views that link the signals to
movement:

- **corrected**: the stage trace (z-scored per session).
- **uncorrected**: G at the bleach-only stage (`dff-bright`), 3 Hz filtered: the sensor before the iso regression.
- **Iso**: Iso at the bleach-only stage, 3 Hz filtered.

Units: **signal SDs** = a trace minus its session mean, divided by the SD of that session's corrected trace. So the
corrected trace is the stage's z, and an Iso deflection reads on the axis of the stage figures. Iso is not z-scored
by its own SD for the headline numbers (its SD is mostly noise, which would inflate it); that version is a secondary
figure (`fig3b`).

Because the correction is linear, **corrected = uncorrected − beta x Iso** (plus a constant), so every linear measure
below decomposes the same way: an Iso effect of size e changes the corrected trace by −beta x e.

## Answer in brief

1. **Iso does not carry the movement responses.** At every stage 1 event, Iso moves by at most 0.03 signal SDs
   (DA 0.0002 to 0.031; NE −0.020 to −0.031), against corrected responses of 0.39 to 2.13. Iso is at most 1.4 % of
   the corrected response for DA and at most 6 % (and of the opposite sign) for NE, for every event where the
   corrected response is clearly non-zero (section 2).
2. **NE's coupling to movement is in the uncorrected sensor, not in Iso.** r with ME at lag 0: corrected 0.53,
   uncorrected 0.60, Iso −0.03 (0/9 mice positive). As a slope on the stage axis (r x SD): corrected 0.53,
   uncorrected 0.52, Iso −0.010 signal SDs per ME SD, 2 % of corrected and of opposite sign (section 3).
3. **Stage 3's model on Iso explains almost nothing on the signal's scale.** In signal SD² (R² x the trace's
   variance), Iso's "ME alone" is 0.0009 for DA and NE (corrected: 0.138 and 0.397); "ME added last" 0.0003
   (DA, one broken session out) and 0.0006 (NE) against 0.0145 and 0.241 (section 4).
4. **DA's reward tail is not in Iso.** Pre-cue level after a reward minus after no reward, 5–6 s after the
   outcome: corrected 0.403, uncorrected 0.408, Iso −0.010 signal SDs (3/15 mice positive); mean over 5–13 s:
   0.288 / 0.293 / −0.001 (section 5).
5. **What the correction does.** For DA it changes almost nothing: beta is 0 in 67 % of DA site-sessions and Iso is
   small (median SD 0.064 signal SDs); every DA number is the same within ~2 % for corrected and uncorrected. For NE
   beta is ~1.3 (median) and Iso is large relative to the GCaMP signal (median SD 0.40 signal SDs) but nearly
   uncorrelated with it (median r 0.04). So **the correction adds Iso noise to NE**: the corrected NE has ~1.4x the
   variance of the uncorrected sensor and correlates −0.53 with Iso. That lowers NE's r with ME (0.60 → 0.53) and its
   R² (ME alone 0.49 → 0.40), while its movement-locked part in signal units is unchanged or slightly larger
   (+0.02–0.03 SDs at events, because Iso dips slightly with movement and is subtracted) (sections 1, 3, 4).

**Limits.** Iso controls only for artefacts common to both excitation wavelengths (light coupling, fibre and tissue
movement, part of the haemodynamic change). A wavelength-specific artefact (for example haemoglobin absorption that
differs between 415 and 470 nm, or autofluorescence) is not excluded by a null in Iso. Whether 415 nm excitation is
ligand-independent for dLight is **unverified** here: I could not cite dLight's isosbestic point reliably, and a
415 nm channel that is slightly DA-dependent would carry a small copy of the DA signal (the small positive Iso rises
in some DA sessions after rewards, below, could be that). Iso has a lower SNR than the sensor, so a small artefact can
hide in its noise; the comparison is therefore made on the signal's axis, where the bound is what matters.

## n at every filter

| Step | Sessions | Sites | Mice | n |
|---|---|---|---|---|
| DANE_bilateral sessions; processed NWB found on public S3 | 296 | | 15 | |
| Iso cache: read ok / missing / failed | 296 / 0 / 0 | | 15 | 662 session x fibre channels |
| site rule (stages 1–3): with usable bottom-camera ME | 258 | 40 candidates | 15 | |
| dropped (< 5 sessions): 809487 PL(R) 1; 809491 latNAcc(L) 2; 815334 PL(L) 4, PL(R) 4 | | −4 | | |
| kept: DA latNAcc / NE PL (medNAcc, 2 sites, 2 mice, left out of A-1) | 258 / 106 | 24 / 10 | 15 / 9 | |
| site channels read from the cache / not cached | 296 | | | 596 / 0 |
| events (site-sessions with >= 3 events; site-events, bilateral DA counted per fibre): DA rewarded / unrewarded / no response | 258 / 258 / 202 | 24 | 15 | 82,375 / 91,974 / 11,941 |
| DA between trials: lick bout / ME onset with licking / without | 258 / 255 / 251 | 24 | 15 | 188,064 / 13,405 / 28,143 |
| NE rewarded / unrewarded / no response | 106 / 106 / 91 | 10 | 9 | 23,949 / 26,466 / 4,102 |
| NE between trials: lick bout / ME onset with licking / without | 106 / 105 / 105 | 10 | 9 | 31,076 / 3,778 / 8,049 |
| movement: site-sessions (DA / NE), samples on the ME span, all / in bouts / out | 258 / 106 | 24 / 10 | 15 / 9 | DA 34.6M / 4.7M / 22.9M; NE 9.6M / 1.3M / 6.7M |
| model: site x session fits (DA / NE) | 258 / 106 | 24 / 10 | 15 / 9 | 392 / 111 |
| tail: stage 6's stored `site_trials` rows | 296 | | 15 | 446,095 |
| — DA latNAcc and NE PL (stage 6 site rule, usable ME not required: NE 12 sites, 10 mice) | 296 | 36 | 15 | 288,997 |
| — included (fip_19 rule, >= 50 trials per session x site) | 296 | 36 | 15 | 262,185 |
| — previous trial responded, finite pre-cue level and time since outcome | 296 | 36 | 15 | 253,470 |
| — trials 5–60 s after the outcome in mouse x bin x outcome cells of >= 20 trials (346 of 350 cells): DA / NE | | | 15 / 10 | 192,534 / 60,776 |

No session or channel was lost to the cache. Full table: `counts.csv`.

**Equality checks.** The NWB's corrected G equals the asset's `data` exactly at every sample of all 662 channels
(r = 1, max |difference| = 0); bleach-only G − beta x bleach-only Iso, after the 3 Hz filter and minus a constant (the
fit's intercept), reproduces it to at most 0.09 % of the trace's SD (99.9th percentile of |difference|, worst
channel). On the 20 Hz stage grid the corrected trace from the cache equals the stage `z` exactly (max |difference|
0.0). Re-computed corrected numbers against the stored stage outputs: stage 1 responses (2,891 site-session values)
max |difference| 4e-16; stage 3 cross-validated R² (503 fits, five models) ≤ 2.4e-15; stage 6 pre-cue levels 0.0;
stage 2 r with ME (1,509 values) ≤ 2.1e-5 (stage 2 bins ME through its own reader).

## 0. Step 0: feasibility (3 sessions, one per mouse and sensor mix)

`800886_2025-08-18` (DA L, R), `818586_2026-01-05` (NE L, DA L), `816212_2025-11-18` (NE L, DA L, R). The asset's
`patch_cord` `G_k` is fibre `k` of the NWB (`G_k_dff-bright_mc-iso-IRLS`). The NWB's corrected stage is already
3 Hz filtered: it equals the asset exactly (r 1.0, max difference 0 on 89,562–90,106 samples per channel). Filtering it
again would change it (r 0.990–0.9995), so only the bleach-only stages get the filter here. Reconstructing
corrected = filter(G bleach-only) − beta x filter(Iso bleach-only) gave r ≥ 0.99999998; the remaining difference was
a constant (up to 0.13 signal SDs, the intercept), and after removing it ≤ 0.07 % of the SD. The check passed, so the
cache was built on it.

## 1. Raw: one session, and what the correction is (`fig1_example.png`, `fig2_check.png`; supporting)

![example](figures/iso_control/fig1_example.png)

60 s of `818586_2026-01-20` (stage 1's example session). DA: corrected and uncorrected lie on top of each other (beta
is 0 for this fibre); Iso is flat at this scale. NE: Iso fluctuates by about ±0.5 signal SDs at 1–2 Hz with no
relation to the go cues or to ME; the corrected and uncorrected NE differ by that noise (beta x Iso), and both rise
with each bout of movement.

![check](figures/iso_control/fig2_check.png)

Across sessions (596 site-sessions):
- **beta** (`quality_control.json`): DA median 0, 0 in 67 % of site-sessions, IQR 0–0.28 (13 of 15 mice have at least
  one session with beta > 0). NE median 1.30, IQR 0.99–1.74, 0 in 2 %.
- **Iso SD in signal SDs**: DA median 0.064 (IQR 0.047–0.089); NE median 0.40 (IQR 0.32–0.51). One DA channel is
  broken: `818580_2025-11-26` latNAcc(R), Iso SD 10.1 signal SDs (beta 0.0004, so the corrected trace is untouched);
  it is kept and its effect is reported where it matters (section 4).
- **r(Iso, uncorrected sensor)** over the whole session: DA median −0.26; NE median +0.04. The uncorrected NE has a
  median SD of 0.85 corrected SDs: the correction raises NE's variance.

*Else:* beta is fitted below 0.05 Hz, so it reflects slow co-variation (bleaching residue, slow light changes), not
the fast movement-locked part; a fibre where Iso has a different artefact gain than G would be mis-corrected either
way.

## 2. Stage 1 events (`fig3_events.png`; primary)

![events](figures/iso_control/fig3_events.png)

Response = mean 0–1 s minus mean −1 to −0.2 s; session → site → mouse; mean over mice (mice positive, Wilcoxon p).

| Event | DA corrected | DA uncorrected | DA Iso | NE corrected | NE uncorrected | NE Iso |
|---|---|---|---|---|---|---|
| go cue, rewarded | 2.133 (15/15) | 2.163 (15/15) | 0.031 (8/15, p 0.21) | 1.132 (9/9) | 1.091 (9/9) | −0.031 (2/9, p 0.020) |
| go cue, unrewarded | 0.802 (15/15) | 0.819 | 0.023 (10/15, p 0.055) | 0.935 (9/9) | 0.909 | −0.020 (1/9, p 0.027) |
| go cue, no response | 0.508 (15/15) | 0.510 | −0.007 (3/15, p 0.064) | 0.509 (9/9) | 0.476 | −0.028 (0/9, p 0.004) |
| between trials: lick bout | −0.022 (7/15) | −0.019 | 0.006 (10/15, p 0.055) | 0.444 (9/9) | 0.418 | −0.021 (1/9, p 0.008) |
| between trials: ME onset with licking | −0.047 (6/15) | −0.042 | 0.011 (13/15, p 0.002) | 0.559 (9/9) | 0.532 | −0.020 (2/9, p 0.055) |
| between trials: ME onset without licking | 0.092 (14/15) | 0.092 | 0.0002 (7/15, p 0.93) | 0.394 (9/9) | 0.368 | −0.023 (1/9, p 0.008) |

The corrected values equal stage 1's section 3 table.

- **NE**: Iso dips slightly at every event (−0.02 to −0.03, 0–2 of 9 mice positive), about 2–6 % of the corrected
  response and of the opposite sign. Because the correction subtracts beta x Iso (beta ≈ 1.3), the corrected NE response
  is ~0.025–0.04 larger than the uncorrected one. NE's rise with movement without a cue or a lick (0.39) is 0.37 in the
  uncorrected sensor and −0.02 in Iso.
- **DA**: Iso is near zero everywhere. The rewarded-cue mean (0.031) is carried by a few sessions: median site-session
  0.0003; 25 of 392 site-sessions above 0.2, from 4 mice (800886, 809487, 816212, 818580). The one significant Iso
  response (ME onset with licking, +0.011, 13/15) is the opposite sign to the corrected DA (−0.047).
- Secondary (`fig3b_events_iso_selfz.png`): with Iso z-scored by its own SD, the Iso responses are at most 0.16 own-SDs
  (DA no response −0.16, 2/15; NE −0.05 to −0.09), still far below the corrected responses.

*Else:* a negative Iso deflection with movement in NE could be haemodynamic (more blood absorbs more 415 nm light) and
would then also lower G, so the corrected NE could still under- or over-correct a haemodynamic part; the DA Iso rises
after rewards in a few sessions could be a small DA dependence of 415 nm excitation (unverified) rather than artefact.

## 3. Whole-session relation to ME (`fig4_movement.png`; primary)

![movement](figures/iso_control/fig4_movement.png)

Stage 2's measure: r of the trace with bottom-camera ME at lag 0, on the ME span; inside lick bouts and outside
(> 0.5 s from any bout); circular shifts ≥ 60 s as the null. Because r is scale-free, the slope on z-scored ME
(r x the trace's SD, in signal SDs per ME SD) is beside it.

| | DA corrected | DA uncorrected | DA Iso | NE corrected | NE uncorrected | NE Iso |
|---|---|---|---|---|---|---|
| r, all time | 0.297 (15/15) | 0.305 | 0.094 (12/15, p 0.010) | 0.529 (9/9) | 0.601 | −0.029 (0/9, p 0.004) |
| r, inside bouts | 0.112 (14/15) | 0.116 | 0.055 (11/15, p 0.026) | 0.286 (9/9) | 0.329 | −0.024 (0/9) |
| r, outside bouts | 0.031 (12/15) | 0.035 | 0.052 (10/15, p 0.064) | 0.459 (9/9) | 0.524 | −0.042 (0/9) |
| slope, all time | 0.297 | 0.305 | 0.011 (12/15) | 0.529 | 0.516 | −0.010 (0/9) |
| slope, inside bouts | 0.187 | 0.192 | 0.010 | 0.258 | 0.247 | −0.009 |
| slope, outside bouts | 0.019 | 0.021 | 0.003 | 0.425 | 0.405 | −0.015 |

- NE: the cross-correlation of the uncorrected sensor with ME has the same shape as the corrected one (peak at
  +0.1–0.2 s) and a higher peak; Iso has a small negative dip at +0.1 s. The correction lowers NE's r because it adds
  Iso noise, not because it removes a movement artefact.
- DA: Iso correlates positively with ME (r 0.09), with two peaks, at 0 and at about +1.2 s (and inside bouts a
  sustained +1–3 s rise). On the signal axis this is 4 % of the corrected slope (0.011 vs 0.297), and with beta mostly
  0 it does not enter the corrected trace.

*Else:* the DA Iso coupling, small as it is, has the time course of a slow haemodynamic or a small ligand-dependent
response (lagging the movement by ~1 s), not of a motion artefact (which would be at lag 0 and follow ME's shape); a
motion artefact that is equal at both wavelengths and cancelled by the correction would show in the uncorrected trace
as a larger coupling, and it does not for DA.

## 4. Stage 3's forward model (`fig5_model.png`, `fig5b_kernels.png`; primary)

![model](figures/iso_control/fig5_model.png)

The same design as stage 3 (task events, licks, ME; FIR −1…+4 s, ridge 1e-3, 5 contiguous folds), fitted to each
trace. Cross-validated R² is relative to each trace's own variance; "[signal SD²]" multiplies it by the trace's
variance in signal SDs, i.e. the variance explained on the stage's scale. Mouse means:

| | DA corrected | DA uncorrected | DA Iso | NE corrected | NE uncorrected | NE Iso |
|---|---|---|---|---|---|---|
| R², ME alone | 0.138 | 0.143 | 0.065 (15/15) | 0.397 | 0.491 | 0.007 (7/9, p 0.020) |
| R², ME added last | 0.0145 | 0.0145 | 0.027 (15/15) | 0.241 | 0.283 | 0.005 (7/9) |
| R², licks added last | 0.0435 | 0.0442 | 0.021 (15/15) | 0.0084 | 0.0081 | −0.001 (1/9) |
| R², events added last | 0.110 | 0.109 | 0.036 (15/15) | 0.0093 | 0.0123 | −0.0007 (4/9) |
| R², all three | 0.470 | 0.478 | 0.152 (15/15) | 0.425 | 0.521 | 0.008 (7/9) |
| ME alone [signal SD²] | 0.138 | 0.144 | 0.0009 (15/15) | 0.397 | 0.370 | 0.0009 (7/9) |
| ME added last [signal SD²] | 0.0145 | 0.0146 | −0.0012 (13/15); 0.0003 without the broken channel (14/15) | 0.241 | 0.213 | 0.0006 (7/9) |
| licks added last [signal SD²] | 0.0435 | 0.0443 | −0.0002; 0.0003 without it | 0.0084 | 0.0062 | −0.0002 (0/9) |
| all three [signal SD²] | 0.470 | 0.480 | −0.0021; 0.0021 without it (14/15) | 0.425 | 0.394 | 0.0009 (7/9) |

Corrected values equal stage 3's section 2 table. The DA Iso means in signal SD² are pulled negative by the broken
channel (`818580_2025-11-26` latNAcc(R), Iso variance 103 signal SD², negative cross-validated R²); without it they are
positive and tiny (values after the semicolon; mouse medians 0.0001–0.0006 either way).

- **DA Iso is predictable (R² 0.15 of its own variance), but its variance is ~0.4 % of DA's**, so on DA's scale the
  model explains 0.002 of Iso against 0.47 of DA. Its kernels (`fig5b`) are flat on DA's axis: ME kernel ≤ 0.002, lick
  kernel peaks at +0.03 at 0 s (DA's: +0.31).
- **NE Iso is unpredictable** (all three 0.008 of its own variance). The uncorrected NE has a larger R² (0.49 vs 0.40
  for ME alone) because it lacks the added Iso noise; on the signal scale it explains slightly less (0.37 vs 0.40)
  because its movement-locked part is slightly smaller (Iso's dip is not added back). Its ME, lick, go-cue and
  rewarded-outcome kernels have the corrected kernels' shapes.

*Else:* a block's share in a trace that is mostly noise (NE Iso) cannot be large; the right bound is the signal-scale
row, which caps an Iso-borne ME share of NE at ~0.001 of 0.24.

## 5. Stage 6's reward tail (`fig6_tail.png`; primary)

![tail](figures/iso_control/fig6_tail.png)

Stage 6 section 1 on its stored trial rows: pre-cue level (−1…0 s before the go cue), binned by time since the last
outcome, after a reward minus after no reward, mouse means (trials pooled per mouse, cells ≥ 20 trials).

| Time since outcome | DA corrected | DA uncorrected | DA Iso | NE corrected | NE uncorrected | NE Iso |
|---|---|---|---|---|---|---|
| 5–6 s | 0.403 (15/15) | 0.408 (15/15) | −0.010 (3/15, p 0.018) | 0.088 (7/10) | 0.075 (7/10) | −0.011 (3/10, p 0.19) |
| 8–10 s | 0.232 (15/15) | 0.236 | −0.003 (4/15, p 0.21) | 0.050 (7/10) | 0.045 | −0.004 (3/10) |
| 13–20 s | 0.113 (15/15) | 0.115 | −0.010 (3/15, p 0.015) | −0.040 (2/10) | −0.064 | −0.017 (4/10) |
| mean of the 5–13 s bins | 0.288 (15/15) | 0.293 | −0.001 (4/15, p 0.28) | 0.069 (8/10) | 0.058 | −0.007 (2/10) |

The corrected DA row equals stage 6's `tail_raw_rew_minus_unrew` (0.403 at 5–6 s). The seconds-long DA tail is in the
uncorrected sensor at the same size and not in Iso (≤ 0.01 signal SDs, slightly negative, from 5 to 60 s).

*Else:* a slow artefact specific to 470 nm (for example a slow haemodynamic change after rewards that absorbs more at
470 than at 415 nm) would not appear in Iso; the tail's dependence on reward history in seconds and its build-up over
consecutive rewards (stage 6) make such an artefact unlikely but this check cannot exclude it.

## 6. Summary (`summary.csv`, `fig7_summary.png`)

![summary](figures/iso_control/fig7_summary.png)

Iso as a fraction of the corrected effect (mouse means; full table with mice positive and p in `summary.csv`):

| Headline | Signal | Corrected | Uncorrected | Iso | Iso / corrected |
|---|---|---|---|---|---|
| go cue, rewarded (stage 1) | DA | 2.133 | 2.163 | 0.031 | 1.4 % |
| go cue, no response | DA | 0.508 | 0.510 | −0.007 | −1.3 % |
| ME onset without licking | DA | 0.092 | 0.092 | 0.0002 | 0.2 % |
| go cue, rewarded | NE | 1.132 | 1.091 | −0.031 | −2.7 % |
| between-trial lick bout | NE | 0.444 | 0.418 | −0.021 | −4.6 % |
| ME onset with licking | NE | 0.559 | 0.532 | −0.020 | −3.6 % |
| ME onset without licking | NE | 0.394 | 0.368 | −0.023 | −5.8 % |
| slope on ME, all time (stage 2) | DA | 0.297 | 0.305 | 0.011 | 3.6 % |
| slope on ME, all time | NE | 0.529 | 0.516 | −0.010 | −1.9 % |
| slope on ME, outside lick bouts | NE | 0.425 | 0.405 | −0.015 | −3.6 % |
| ME alone, signal SD² (stage 3) | DA | 0.138 | 0.144 | 0.0009 | 0.7 % |
| ME added last, signal SD² | NE | 0.241 | 0.213 | 0.0006 | 0.25 % |
| ME alone, signal SD² | NE | 0.397 | 0.370 | 0.0009 | 0.2 % |
| reward − no reward pre-cue, 5–6 s (stage 6) | DA | 0.403 | 0.408 | −0.010 | −2.4 % |
| reward − no reward pre-cue, 5–13 s | DA | 0.288 | 0.293 | −0.001 | −0.3 % |

Where the corrected effect is near zero (DA at between-trial lick bouts and ME onsets with licking, DA r outside bouts,
NE's late tail bins) the fraction is not meaningful; `summary.csv` lists it anyway.

## Choices I made

- **Bleach-only stage as "uncorrected"** (`dff-bright`), with the pipeline's 3 Hz filter applied by me over the whole
  NWB recording before cropping to the asset's rows. Alternative: the raw fluorescence (`acquisition`), which still
  holds bleaching; would add slow drift, not change event responses. Likely does not matter.
- **Units: signal SDs** (each trace's own mean removed, divided by the corrected trace's SD, ddof 1). Iso z-scored by
  its own SD only as `fig3b`. Alternative: dF/F; same ratios, harder to read beside the stage figures.
- **Movement measure on the stage's axis** (r x SD, "slope") added beside stage 2's r, and **explained variance in
  signal SD²** beside stage 3's R²: r and R² are relative to each trace's own variance, which makes a small, noisy Iso
  look large (DA Iso R² 0.15) or a noisier corrected trace look less coupled. Alternative: report r and R² alone;
  that would misstate the size of the Iso effect. Matters for interpretation.
- **DA latNAcc and NE PL only**; medNAcc (2 sites, 2 mice) left out. Unlikely to matter.
- **Selection and every window, baseline, lick rule and aggregation are the stages' own** (stages 1–3: site rule with
  usable ME; stage 6: its stored `site_trials` with its inclusion). Event counts are site-events (bilateral DA counted
  per fibre).
- **The broken DA Iso channel** (`818580_2025-11-26` latNAcc(R)) is kept in every table; the stage 3 signal-scale means
  are also given without it. Alternative: an Iso-SD threshold for exclusion; would change only those DA means.
- **Stage 2 null**: circular shifts ≥ 60 s from the same FFT (all shifts in range, not 200 random ones); p per session
  is in `movement_sessions.csv`, not used for the headline.
- **Copied from analysis files** (README rule): `context_events`, `_since_last`, `_response`, `_eta`,
  `apply_refractory` (stage 1); the Gram-matrix cross-validated R² and lick rule (stage 3). Each reproduces the stored
  stage numbers (equality checks above). The cache ports the NWB readers of `code/fip_utils.py` into `shared/iso.py`
  so `code/dane` stays free of the flat modules.
- **The tail section reads stage 6's stored per-trial table** (`/root/capsule/scratch/dane/reorg/precue_state/site_trials.parquet`)
  rather than rebuilding it, so its rows are exactly stage 6's. If stage 6 is rerun (I-5), rerun this section.
- **Not done:** Iso-only artefact model (regress G on Iso at high frequencies with movement-specific gain); the
  correction-method question stays in `fip-controls` per the plan.
