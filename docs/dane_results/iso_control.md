# A-1: isosbestic (Iso) control for motion artefact

> **Rerun 2026-12-17 (I-5, branch `remote/dane-r-rerun`)** from the integrated `remote/dane-movement`, default settings: 356 s, written to `/root/capsule/scratch/dane/reorg/iso_control/` from the rerun's stage 6 `site_trials`. All 39 tables identical to the stored run in `r_iso_control/` (`docs/dane_reorg/compare_rerun_2026_12_17.csv`). Figures unchanged (byte-identical). The numbers below stand.

_2026-12-15; revised 2026-12-16 after the independent check (`docs/dane_reorg/check_iso_control.md`): exclusion
bounds with CIs instead of "at most ~6 %", the tail by lag, what the correction does by frequency band, a broken-Iso
rule, a positive control and uncorrected NE as a sensitivity. Revised again the same day for a fact from Matt:
**dLight's isosbestic point is not exactly the 415 nm excitation used, and DA Iso shows inverted responses**; so for DA
the Iso channel is ligand-dependent with the opposite sign (Iso_DA = −a x dopamine + shared artefact + noise, a > 0) and
is not a clean artefact control (section 10). Entry point `code/dane/analysis/iso_control.py`; cache `code/dane/shared/iso.py`. Outputs in
`/root/capsule/scratch/dane/r_iso_control/` (tables, figures, `run.log`); cache in `/root/capsule/scratch/dane/iso_cache/`
(one `.npz` per session and `index.csv`). Figures also in `docs/dane_results/figures/iso_control/`._

## The question

Stages 1 to 6 said "no isosbestic channel here" (they cite this control since the I-5 rerun, 2026-12-17). Is the relation between the signals and movement neural, or could a
fibre or tissue motion artefact produce it? The trace every stage reads (`df_fip['data']`) is already corrected:
the pipeline fits `beta` (robust regression, clipped at 0) of the bleach-corrected sensor (G) on the bleach-corrected
Iso, both low-passed at 0.05 Hz, then subtracts `beta` x Iso at all frequencies and low-passes the result at 3 Hz. Nobody had looked at Iso itself or at what the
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

**Premise for DA (Matt, 2026-12-16):** dLight's isosbestic point is not exactly the 415 nm excitation used, and DA's
Iso channel shows inverted responses. So for DA, Iso = −a x dopamine + shared artefact + noise (a > 0). For NE (GCaMP)
Iso is taken as ligand-independent, as before.

**NE: Iso is a valid control, and a shared artefact is excluded down to the bounds below.** Assumptions: Iso carries
a shared artefact with the sensor's gain (fitted gain about 1.3, so the NE bounds scale by about 1.3), and Iso has no
movement response of its own (NE's Iso dips slightly with movement; a same-sign artefact up to that dip plus the bound
could hide behind it).

1. **NE events.** A shared artefact larger than **4.8 %** of NE's rewarded-cue response and **8.4 %** of its
   ME-onset (no licking) response is excluded (95 % bootstrap over mice of mean Iso / mean corrected; × 1.3: 6.3 % and
   11 %). Iso: −0.031 (95 % CI −0.059, −0.003) and −0.023 (−0.034, −0.011) signal SDs, negative in 7–8 of 9 mice.
   Single mice reach −26 % (816212, on a corrected ME-onset response of only 0.09) (section 6).
   *Else:* an artefact specific to 470 nm (not shared with 415 nm) is not tested by Iso; NE's small negative Iso dip
   could be haemodynamic and could hide a same-sign shared artefact of about its size (0.02–0.03 signal SDs).
2. **NE's coupling to movement is in the sensor, not in Iso.** r with ME at lag 0: corrected 0.53, uncorrected 0.60,
   Iso −0.03 (0/9 mice positive). A shared artefact above **2.6 %** of the corrected slope on ME (4.9 % inside lick
   bouts; × 1.3: 3.3 % and 6.4 %) is excluded. The positive control shows Iso would see one: a synthetic shared
   artefact of 10 % of the ME-onset response is detected in NE's Iso (8/9 mice, p 0.012; section 8).
   *Else:* ME could track a non-optical correlate of movement (arousal) that drives NE; the control speaks to optical
   artefacts only.
3. **NE in stage 3.** Iso's "ME alone" and "ME added last" explain 0.0009 and 0.0006 signal SD² against 0.397 and
   0.241 for corrected NE (section 4).
   *Else:* R² on a noise-dominated trace is near zero whatever its content; the bound is the signal-scale row.

**DA: Iso is not a clean control. The sign test favours dopamine for the reward tail; the fast responses are
undetermined by Iso.**

4. **Sign test** (section 10). A shared motion or haemodynamic artefact moves sensor and Iso the same way; dopamine
   moves them in opposite directions. The DA reward tail is **opposite** at 5–6, 6–7, 8–10, 13–20 and 20–60 s after the
   outcome (Iso x sign(corrected) negative, 10–12 of 14–15 mice, Wilcoxon p 0.007–0.048); at 20–60 s Iso is −0.018
   (−0.027, −0.009; 1/14 mice positive) against corrected +0.053 (−0.026 with the broken Iso channel kept, as the check
   had it). That is evidence the slow tail is dopamine and not a shared artefact, with the caveat that the slow
   inversion is not matched at fast timescales (item 5). The go-cue and between-trial event responses are
   **indistinguishable from zero** in Iso (p 0.06–0.76). DA's slope on ME over the whole session is **same-sign**
   (Iso +0.011, 12/15 mice, p 0.008; 3.8 % of corrected); inside and outside lick bouts it is indistinguishable from
   zero.
   *Else:* a slow negative Iso–DA relation also arises from a bleaching-fit residue of opposite sign in the two
   channels or from haemodynamics after reward; neither is excluded here.
5. **The inversion is slow, and not seen at the events.** The inversion gain a (−slope of Iso on corrected DA below
   0.05 Hz) is small: 0.026 (mouse mean; range 0.000–0.053; split-half r across 24 sites 0.53). Iso on corrected DA is
   negative in every band (r −0.36 below 0.01 Hz, −0.30 at 0.05–0.5 Hz, −0.28 at 0.5–3 Hz), but around the go cue
   Iso is **not** inverted: it has a same-sign transient at the cue (+0.03 at 0–1 s, 7/15 mice, p 0.21; a few mice
   +5 to +11 %), a second rise at 1–3 s, and no inverted copy of the reward response out to 10 s (`fig10`). This is odd
   for a pure spectral (ligand-dependence) effect, which would invert the fast response too. With the slow-band a, the
   artefact-sensitive combination Iso + a x corrected is positive at the rewarded cue (+0.086, 14/15 mice) and on ME
   (+0.019, 15/15; 6 % of corrected): a small same-sign component, but a is too noisy (split-half r 0.53) and too
   timescale-dependent to read that as an artefact estimate. Fast DA responses are therefore undetermined by Iso.
   *Else:* the same-sign transient at the cue and the bump at 1–3 s (consumption licking) could be a shared artefact of
   1–2 % of the response, or a fast ligand-dependent component of the other sign than the slow one.
6. **The pipeline's correction for DA.** Beta is 0 in 67 % of DA site-sessions because the slow-band slope of sensor on
   Iso is negative in 98 % of those and is clipped at 0. Given the premise, **clipping is the right behaviour**: a
   negative beta would add inverted dopamine back as if it were artefact. In the 33 % with beta > 0 (median 0.58) the
   correction subtracts a channel that contains inverted dopamine; there it changes the event responses by −1.8 %
   (rewarded cue) and −3.3 % (unrewarded) of the uncorrected response, not significantly (p 0.19, 0.07; 13 mice), so
   the expected enlargement is not seen at the events (section 10).
   *Else:* where beta > 0, Iso and sensor co-vary positively in the slow band (sites with negative a), so the
   inverted-dopamine premise may not hold equally at every fibre.

**What the correction does to NE** (section 7): beta (median 1.30) is fitted on the < 0.05 Hz band, where sensor and
Iso share a drift (r 0.60 below 0.01 Hz, slope 1.35) holding ~9 % of the variance, and applied at all frequencies,
where r is about 0. It removes drift below 0.01 Hz (variance × 0.60) and roughly doubles the 0.5–3 Hz variance
(× 2.09): net **+40 %** variance, which lowers NE's r with ME (0.60 → 0.53) and R² (0.49 → 0.40).

**Two DA fibres are not two samples.** In 134 sessions with two DA site fibres (bilateral lateral NAc, 9 mice) the
corrected traces correlate at median r 0.94 (114 sessions ≥ 0.9). Every stage averages session → site → mouse and tests
over mice, so the two fibres count once (within their mouse); event counts given per fibre are site-events.

**Uncorrected NE as a sensitivity row** (section 9): on the uncorrected sensor NE's headline numbers are the same
size or larger in every stage view, by 6–14 % for event responses (each trace z-scored by its own SD), 14 % for r with
ME and 18–24 % for stage 3's ME R², paired over 9 mice (p 0.004–0.012 for most). None changes sign or conclusion.
The stage rerun could carry uncorrected NE as a sensitivity row: it is the more conservative trace for "NE does not
couple to movement" and the less noisy one for the coupling itself.

**Limits.** Iso controls only for artefacts common to both excitation wavelengths (light coupling, fibre and tissue
movement, part of the haemodynamic change). A wavelength-specific artefact (for example haemoglobin absorption that
differs between 415 and 470 nm, or autofluorescence) is not excluded by a null in Iso. For DA, 415 nm is ligand-dependent with an inverted sign (Matt), so
Iso is a mixture and not a clean control; for NE, GCaMP's 415 nm channel is taken as ligand-independent. Iso has a lower SNR than the sensor, so the
bounds are on the signal's axis, with CIs over mice; the positive control (section 8) shows the detection level.

## n at every filter

| Step | Sessions | Sites | Mice | n |
|---|---|---|---|---|
| DANE_bilateral sessions; processed NWB found on public S3 | 296 | | 15 | |
| Iso cache: read ok / missing / failed | 296 / 0 / 0 | | 15 | 662 session x fibre channels |
| site rule (stages 1–3): with usable bottom-camera ME | 258 | 40 candidates | 15 | |
| dropped (< 5 sessions): 809487 PL(R) 1; 809491 latNAcc(L) 2; 815334 PL(L) 4, PL(R) 4 | | −4 | | |
| kept: DA latNAcc / NE PL (medNAcc, 2 sites, 2 mice, left out of A-1) | 258 / 106 | 24 / 10 | 15 / 9 | |
| site channels read from the cache / not cached | 296 | | | 596 / 0 |
| broken-Iso rule (Iso SD > 3 signal SDs): Iso channels before / after, out of every Iso analysis (`818580_2025-11-26` latNAcc(R)) | 296 | | | 596 / 595 |
| positive control: site-sessions with >= 3 ME onsets without licking and a positive artefact response (DA / NE) | 237 / 101 | 24 / 10 | 15 / 9 | 358 / 106 |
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
  broken: `818580_2025-11-26` latNAcc(R), Iso SD 10.1 signal SDs (beta 0.0004, so the corrected trace is untouched;
  next highest Iso SD 0.90). **Rule** (`Settings.iso_sd_max_sig = 3`): an Iso SD above 3 signal SDs takes that
  channel's Iso out of every Iso analysis (596 → 595 Iso channels); its corrected and uncorrected traces stay. It
  matters only for the DA stage 3 signal-scale means (section 4) and the DA tail (section 5).
- **r(Iso, uncorrected sensor)** over the whole session: DA median −0.26; NE median +0.04. The uncorrected NE has a
  median SD of 0.85 corrected SDs: the correction raises NE's variance.

*Else:* beta is fitted below 0.05 Hz, so it reflects slow co-variation (bleaching residue, slow light changes), not
the fast movement-locked part (section 7); a fibre where Iso has a different artefact gain than G would be
mis-corrected either way.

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
after rewards in a few mice (800886, 809487, 816212) are same-sign, the opposite of dLight's inverted 415 nm response
(Matt), so they are either a shared artefact or a fast ligand-dependent component of the other sign (section 10).

## 3. Whole-session relation to ME (`fig4_movement.png`; primary)

![movement](figures/iso_control/fig4_movement.png)

Stage 2's measure: r of the trace with bottom-camera ME at lag 0, on the ME span; inside lick bouts and outside
(> 0.5 s from any bout); circular shifts ≥ 60 s as the null. Because r is scale-free, the slope on z-scored ME
(r x the trace's SD, in signal SDs per ME SD) is beside it.

| | DA corrected | DA uncorrected | DA Iso | NE corrected | NE uncorrected | NE Iso |
|---|---|---|---|---|---|---|
| r, all time | 0.297 (15/15) | 0.305 | 0.095 (12/15, p 0.010) | 0.529 (9/9) | 0.601 | −0.029 (0/9, p 0.004) |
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

*Else:* the DA Iso coupling is same-sign (section 10's sign test) and has two peaks, at 0 and ~1.2 s; the lagged
peak looks haemodynamic rather than like a motion artefact (which would be at lag 0 and follow ME's shape); a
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
| ME added last [signal SD²] | 0.0145 | 0.0146 | 0.0003 (14/15; CI −0.0000, 0.0006); −0.0012 with the broken channel kept | 0.241 | 0.213 | 0.0006 (7/9) |
| licks added last [signal SD²] | 0.0435 | 0.0443 | 0.0003 (14/15); −0.0002 with it | 0.0084 | 0.0062 | −0.0002 (0/9) |
| all three [signal SD²] | 0.470 | 0.480 | 0.0021 (14/15; CI −0.0001, 0.0044); −0.0021 with it (13/15) | 0.425 | 0.394 | 0.0009 (7/9) |

Corrected values equal stage 3's section 2 table. With the broken-Iso rule the DA Iso means in signal SD² are positive
and tiny; with the broken channel kept (`818580_2025-11-26` latNAcc(R), Iso variance 103 signal SD², negative
cross-validated R²) they are pulled negative (`model_summary_broken_kept.csv`). "ME alone" is 0.0009 either way.

- **DA Iso is predictable (R² 0.15 of its own variance), but its variance is ~0.4 % of DA's**, so on DA's scale the
  model explains 0.002 of Iso against 0.47 of DA. Its kernels (`fig5b`) are flat on DA's axis: ME kernel ≤ 0.002, lick
  kernel peaks at +0.03 at 0 s (DA's: +0.31).
- **NE Iso is unpredictable** (all three 0.008 of its own variance). The uncorrected NE has a larger R² (0.49 vs 0.40
  for ME alone) because it lacks the added Iso noise; on the signal scale it explains slightly less (0.37 vs 0.40)
  because its movement-locked part is slightly smaller (Iso's dip is not added back). Its ME, lick, go-cue and
  rewarded-outcome kernels have the corrected kernels' shapes.

*Else:* a block's share in a trace that is mostly noise (NE Iso) cannot be large; the right bound is the signal-scale
row, which caps an Iso-borne ME share of NE at ~0.001 of 0.24.

## 5. Stage 6's reward tail by lag (`fig6_tail.png`; primary)

![tail](figures/iso_control/fig6_tail.png)

Stage 6 section 1 on its stored trial rows: pre-cue level (−1…0 s before the go cue), binned by time since the last
outcome, after a reward minus after no reward, mouse means (trials pooled per mouse, cells ≥ 20 trials); mean over mice
with its 95 % t-interval, mice positive, Wilcoxon p. Broken Iso channel out (`tail_diff.csv`).

| Since outcome | DA corrected | DA uncorrected | DA Iso | NE corrected | NE uncorrected | NE Iso |
|---|---|---|---|---|---|---|
| 5–6 s | 0.403 (0.358, 0.449) 15/15 | 0.408 | −0.006 (−0.013, +0.001) 4/15, p 0.041 | 0.088 (−0.022, 0.197) 7/10 | 0.075 | −0.011 (−0.031, +0.008) 3/10, p 0.19 |
| 6–7 s | 0.346 (0.306, 0.385) | 0.350 | −0.006 (−0.014, +0.001) 3/15, p 0.048 | 0.117 (0.034, 0.200) 9/10 | 0.108 | −0.005 (−0.030, +0.020) 3/10 |
| 7–8 s | 0.289 (0.242, 0.336) | 0.294 | −0.003 (−0.010, +0.005) 5/15, p 0.28 | 0.080 (0.003, 0.158) 8/10 | 0.071 | −0.006 (−0.030, +0.019) 2/10 |
| 8–10 s | 0.232 (0.201, 0.264) | 0.236 | −0.007 (−0.013, −0.000) 3/15, p 0.041 | 0.051 (−0.016, 0.117) 7/10 | 0.045 | −0.004 (−0.024, +0.017) 3/10 |
| 10–13 s | 0.172 (0.143, 0.202) | 0.176 | −0.007 (−0.014, −0.000) 4/15, p 0.055 | 0.008 (−0.048, 0.063) 5/10 | −0.009 | −0.010 (−0.026, +0.006) 4/10 |
| 13–20 s | 0.113 (0.089, 0.136) | 0.115 | −0.009 (−0.016, −0.003) 3/15, p 0.015 | −0.040 (−0.090, 0.010) 2/10 | −0.064 | −0.017 (−0.041, +0.006) 4/10 |
| 20–60 s | 0.053 (0.022, 0.083) 12/14 | 0.051 | **−0.018 (−0.027, −0.009) 1/14, p < 0.001** | −0.047 (−0.155, 0.062) 2/8 | −0.071 | −0.011 (−0.073, +0.051) 2/8 |
| mean of 5–13 s bins | 0.288 (0.254, 0.323) | 0.293 | −0.006 (−0.013, +0.001) 3/15, p 0.073 | 0.069 (−0.004, 0.141) 8/10 | 0.058 | −0.007 (−0.026, +0.012) 2/10 |

The corrected DA row equals stage 6's `tail_raw_rew_minus_unrew` (0.403 at 5–6 s). The DA tail is in the uncorrected
sensor at the same size at every lag. Iso is **not flat**: it is slightly negative after rewards at every lag (3–5 of
15 mice positive), growing from about −0.006 at 5–8 s to −0.018 at 20–60 s, where it is about a third of the corrected
tail and opposite in sign (−0.026, about half, with the broken channel kept). What this does and does not mean: a
shared artefact moves Iso in the direction of the sensor, dopamine (through dLight's inverted 415 nm response, Matt)
in the opposite direction; so **an artefact shared with Iso cannot produce the positive DA tail, and the opposite sign
is what dopamine gives** (sign test, section 10). Iso is not flat: a correction with a positive beta would *add* this
inverted signal to the corrected tail; with beta 0 in most DA sessions it barely enters the stage trace (corrected
0.053 vs uncorrected 0.051 at 20–60 s). Caveat: the inversion is not seen in the fast event responses (section 10). NE's tail is small
and noisy; Iso / corrected is −10 % over 5–13 s and −13 % at 5–6 s, with CIs that include zero.

*Else:* the opposite-sign Iso tail could also be a slow haemodynamic change after rewards or a bleaching-fit
residue of opposite sign in the two channels; a slow artefact specific to 470 nm would not appear in Iso at all, and the tail's
build-up over consecutive rewards (stage 6) makes such an artefact unlikely but this check cannot exclude it.

## 6. Exclusion bounds (`bounds.csv`, `summary.csv`, `fig7_summary.png`; primary)

![summary](figures/iso_control/fig7_summary.png)

**For DA these are not exclusion bounds.** The reading assumes Iso has no response of its own; DA's Iso contains
inverted dopamine (Matt), so a same-sign artefact could be hidden behind it. The DA rows keep Iso's numbers and CIs
(`bounds.csv`, `bound_valid` False); section 10 replaces the bound with a sign test. The bound reading holds for NE.

For each headline effect: Iso's mean over mice with its 95 % t-interval (signal SDs), mean Iso / mean corrected with a
95 % percentile bootstrap over mice (5000 resamples, seed 0, `Settings.n_boot`, `seed`), and the bound = the larger
|end| of that interval: **a shared artefact larger than the bound x the effect is excluded.** Assumptions: Iso carries
the artefact with the sensor's gain (for NE the fitted gain is about 1.3: the "× beta" column scales the NE bounds by
the median beta 1.30), and Iso has no movement response of its own. The last column is the single mouse with the
largest |Iso / corrected|.

| Effect | Signal | Mice | Corrected | Iso (95 % CI) | Iso mice + | Iso / corrected (95 % CI) | Bound (NE only) | × beta | Most extreme mouse |
|---|---|---|---|---|---|---|---|---|---|
| go cue, rewarded (stage 1) | DA | 15 | 2.133 | +0.030 (−0.009, +0.070) | 8/15 | +1.4 % (−0.0, +3.3) | (3.3 %, not a bound) | | 800886 +11 % |
| ME onset without licking | DA | 15 | 0.092 | +0.0001 (−0.006, +0.006) | 7/15 | +0.1 % (−6.5, +5.8) | (6.5 %, not a bound) | | 818586 −46 % (of 0.011) |
| slope on ME, all time (stage 2) | DA | 15 | 0.297 | +0.011 (+0.004, +0.019) | 12/15 | +3.8 % (+1.7, +6.4) | (6.4 %, not a bound) | | 818585 +14 % |
| slope on ME, inside lick bouts | DA | 15 | 0.187 | +0.009 (+0.000, +0.018) | 10/15 | +4.9 % (+1.2, +12.2) | (12 %) | | |
| tail, 5–6 s (stage 6) | DA | 15 | 0.403 | −0.006 (−0.013, +0.001) | 4/15 | −1.6 % (−3.0, +0.0) | (3.0 %, not a bound) | | 800886 +4.9 % |
| tail, mean of 5–13 s | DA | 15 | 0.288 | −0.006 (−0.013, +0.001) | 3/15 | −2.0 % (−4.0, +0.2) | (4.0 %) | | |
| tail, 20–60 s | DA | 14 | 0.053 | −0.018 (−0.027, −0.009) | 1/14 | −34 % (−61, −20) | opposite sign | | |
| go cue, rewarded | NE | 9 | 1.132 | −0.031 (−0.059, −0.003) | 2/9 | −2.7 % (−4.8, −1.1) | **4.8 %** | 6.3 % | 809491 −9.4 % |
| ME onset without licking | NE | 9 | 0.394 | −0.023 (−0.034, −0.011) | 1/9 | −5.8 % (−8.4, −3.9) | **8.4 %** | 11 % | 816212 −26 % (of 0.091) |
| slope on ME, all time | NE | 9 | 0.529 | −0.010 (−0.014, −0.006) | 0/9 | −1.9 % (−2.6, −1.4) | **2.6 %** | 3.3 % | 809487 −3.6 % |
| slope on ME, inside lick bouts | NE | 9 | 0.258 | −0.009 (−0.014, −0.004) | 1/9 | −3.5 % (−4.9, −2.2) | 4.9 % | 6.4 % | |
| tail, mean of 5–13 s | NE | 10 | 0.069 | −0.007 (−0.026, +0.012) | 2/10 | −10 % (−55, +28) | 55 % | | |

The checker's values (`check_iso_control.md` 4a) are reproduced as numbers: 3.3 % (DA rewarded cue), 6.5 % (DA ME onset),
4.8 % (NE rewarded cue), 8.5 % → 8.4 % here (NE ME onset; bootstrap seed). For the ME slopes the checker had 10 % (DA)
and 5 % (NE) with its own slope (r x SD over all finite samples, broken channel kept); on stage 2's ME span the bounds
are 6.4 % and 2.6 % (12 % and 4.9 % inside lick bouts). Every other event and lag is in `bounds.csv`; where the
corrected effect is near zero (DA at between-trial lick bouts and ME onsets with licking, DA slope outside bouts,
NE's late tail) the ratio has no meaning and its bound is wide.

For NE every event and slope interval of Iso is negative: there is no same-sign shared artefact at all if Iso has no
movement response of its own; if it has one (a negative haemodynamic dip), a positive shared artefact of up to that dip
plus the bound (about 0.02–0.03 signal SDs, 5–14 % of the ME-onset response) could hide behind it.

*Else:* the bounds are on artefacts shared with 415 nm; an artefact specific to 470 nm is untested. A sensor gain on
the artefact far above 1 (for NE, above the fitted 1.3) would loosen the bounds in proportion.

## 7. What the correction does, by frequency band (`bands_summary.csv`, `fig9_bands.png`; supporting)

![bands](figures/iso_control/fig9_bands.png)

r and slope of the uncorrected sensor on Iso (both in signal SDs) in each band (zero-phase 2nd-order Butterworth;
`Settings.bands`), per site-session → site → mouse, then mean over mice (range over mice). The share columns are each
band's share of the trace's variance; the last column is var(corrected) / var(uncorrected) in the band.

| Band | NE r | NE slope | NE share of sensor / Iso variance | NE var cor / unc | DA r | DA slope | DA share sensor / Iso | DA var cor / unc |
|---|---|---|---|---|---|---|---|---|
| < 0.01 Hz | 0.60 (0.29, 0.75) | 1.35 (0.68, 1.97) | 0.09 / 0.14 | 0.60 | −0.32 (−0.59, +0.06) | −2.7 | 0.11 / 0.40 | 1.00 |
| 0.01–0.05 Hz | 0.18 (0.03, 0.36) | 0.86 | 0.09 / 0.02 | 1.00 | +0.03 (−0.29, +0.36) | −0.7 | 0.08 / 0.07 | 0.98 |
| 0.05–0.5 Hz | −0.10 (−0.30, −0.00) | −0.53 | 0.41 / 0.15 | 1.23 | −0.28 (−0.71, +0.12) | −9.7 | 0.43 / 0.20 | 0.99 |
| 0.5–3 Hz | −0.04 (−0.11, −0.00) | −0.09 | 0.26 / 0.53 | 2.09 | −0.25 (−0.63, +0.12) | −6.0 | 0.24 / 0.22 | 1.00 |
| < 0.05 Hz (beta's fit band) | 0.46 | 1.28 | | | −0.21 | −2.4 | | |
| whole trace | | | | **1.40** (net +40 %) | | | | 1.00 |

- **NE**: the pipeline's beta (median 1.30) is the slope of a slow shared drift (r 0.60 below 0.01 Hz, slope 1.35),
  which holds about 9 % of the sensor's variance. Above 0.05 Hz the sensor and Iso are nearly uncorrelated (r −0.04
  to −0.10), yet the same beta is applied there, so the correction removes the drift below 0.01 Hz (variance × 0.60)
  and adds Iso noise above 0.05 Hz (0.5–3 Hz variance × 2.09). Net: +40 % variance. The checker's per-site-session
  medians are the same (r 0.69, slope 1.34; +41 %).
- **DA**: the sensor and Iso are anticorrelated below 0.01 Hz (r −0.32) and above 0.05 Hz (−0.25 to −0.28). The
  robust fit on < 0.05 Hz gives a negative slope in **98 % of the 264 of 392 DA site-sessions with beta 0** (100 % of
  NE's 3); the pipeline clips it at 0. So for DA the correction is switched off by the clip; it is not that Iso is
  small (DA Iso is small in signal SDs, which is why the slopes are large numbers: they are sensor SDs per Iso SD
  unit on the signal's scale). The corrected and uncorrected DA have the same variance in every band.
- The **negative** relation between dLight and its 415 nm channel is the premise (Matt): dLight's isosbestic point is
  not exactly 415 nm, so dopamine lowers 415 nm emission. Clipping beta at 0 then keeps inverted dopamine out of the
  corrected trace (section 10).

*Else:* part of the DA anticorrelation could be haemodynamic or a bleaching-fit residue; and the NE fast-band variance
increase assumes beta is applied unchanged at high frequencies, which is what the pipeline does.

## 8. Positive control: a synthetic shared artefact (`injection_summary.csv`, `fig8_injection.png`; supporting)

![injection](figures/iso_control/fig8_injection.png)

Starting from the checker's script (`scratch/dane/r_check_iso/c3.py`), on **all** NE and DA site-sessions: an artefact
= ME (stage grid, floor/SD) convolved with a causal gamma kernel t·exp(−t/0.1 s) (0.8 s, sum 1;
`Settings.inj_kernel_tau_s`, `inj_kernel_len_s`) is added in signal SDs to both the uncorrected sensor and Iso (gain 1),
and the corrected trace is rebuilt with the session's beta (corrected + (1 − beta) x artefact). Its size per
site-session is set so that its response at ME onsets without licking is 10, 25 or 50 % (`Settings.inj_levels`) of the
region's corrected response there (DA 0.092, NE 0.394, `inj_target_sig`). Deterministic (no random selection). n: DA
358 site-sessions, 24 sites, 15 mice; NE 106, 10, 9 (site-sessions with ≥ 3 ME onsets without licking; broken Iso out).

| Artefact level | NE Iso response (95 % CI), mice +, p | NE Iso r with ME | NE uncorrected / corrected response | DA Iso response, mice +, p | DA Iso r with ME | DA uncorrected / corrected |
|---|---|---|---|---|---|---|
| 0 (real data) | −0.023 (−0.035, −0.012), 1/9, p 0.008 | −0.029 | 0.374 / 0.400 | +0.0004 (−0.005, +0.006), 7/15, p 0.93 | 0.094 | 0.090 / 0.090 |
| 10 % | **+0.016 (+0.005, +0.028), 8/9, p 0.012** | +0.158 (p 0.004) | 0.413 / 0.388 | **+0.010 (+0.004, +0.015), 12/15, p 0.002** | 0.291 | 0.099 / 0.096 |
| 25 % | +0.076 (+0.064, +0.087), 9/9, p 0.004 | +0.316 | 0.472 / 0.369 | +0.023 (+0.018, +0.029), 15/15, p < 0.001 | 0.446 | 0.113 / 0.107 |
| 50 % | +0.174 (+0.163, +0.185), 9/9, p 0.004 | +0.478 | 0.571 / 0.338 | +0.046 (+0.041, +0.052), 15/15, p < 0.001 | 0.583 | 0.136 / 0.124 |

**Smallest level detected against zero: 10 %**, for NE and DA, in both the Iso response and Iso's r with ME
(`injection_detection.csv`). With all 106 NE site-sessions the 10 % level is detected even though the real NE Iso dip
(−0.023) offsets most of it; the checker's 20-site-session version detected 25 % but not 10 %. So the observed Iso nulls
are informative down to about 10 % of the ME-onset response, in line with the bounds of section 6.

**Over-subtraction.** With NE's beta about 1.3, a gain-1 shared artefact enters the corrected trace as (1 − 1.3) x
artefact: corrected NE *falls* (response 0.400 → 0.338, r with ME 0.53 → 0.36 at 50 %) while uncorrected NE and Iso
rise. In the real data neither signature is seen: Iso does not rise with movement (it dips), and corrected NE is not
below uncorrected NE in the movement response (0.394 vs 0.368).

*Else:* the control assumes the artefact has ME's time course through a short kernel; an artefact with another shape
(for example a slow drift after movement) would be detected at a different level.

## 9. Sensitivity: uncorrected NE in the stage views (`uncorrected_ne.csv`; sensitivity)

NE's headline stage numbers on the uncorrected sensor beside the corrected trace, per mouse (9 mice), paired Wilcoxon.
Event responses here use each trace z-scored by its own SD (as a stage would z-score it); stage code unchanged.

| Stage view | Corrected | Uncorrected | Uncorrected − corrected | Mice uncorrected higher | p |
|---|---|---|---|---|---|
| go cue, rewarded (own SD) | 1.132 | 1.263 | +0.131 | 8/9 | 0.008 |
| go cue, unrewarded | 0.935 | 1.054 | +0.120 | 8/9 | 0.008 |
| go cue, no response | 0.509 | 0.546 | +0.037 | 6/9 | 0.055 |
| between trials: lick bout | 0.444 | 0.485 | +0.042 | 9/9 | 0.004 |
| between trials: ME onset with licking | 0.559 | 0.613 | +0.055 | 8/9 | 0.012 |
| between trials: ME onset without licking | 0.394 | 0.417 | +0.024 | 5/9 | 0.20 |
| r with ME, all time | 0.529 | 0.601 | +0.072 | 9/9 | 0.004 |
| r with ME, inside lick bouts | 0.286 | 0.329 | +0.043 | 8/9 | 0.008 |
| r with ME, outside lick bouts | 0.459 | 0.524 | +0.065 | 9/9 | 0.004 |
| stage 3 cv R², ME alone | 0.397 | 0.491 | +0.094 | 8/9 | 0.008 |
| stage 3 cv R², ME added last | 0.241 | 0.283 | +0.042 | 8/9 | 0.012 |

Uncorrected NE gives the same answers with slightly larger numbers in every view, because it lacks the Iso noise the
correction adds above 0.05 Hz (section 7). Recommendation for the stage rerun: carry uncorrected NE as a sensitivity
row (it changes no conclusion; it is the cleaner trace for NE's fast coupling, and the corrected trace stays the
primary one because it removes NE's slow drift). DA needs none (corrected and uncorrected within ~2 %).

*Else:* the uncorrected sensor keeps any shared artefact that the correction would have removed; sections 6 and 8 bound
that at a few % of the effect, smaller than the 6–24 % difference here.

## 10. DA: Iso carries inverted dopamine; sign test, inversion gain, combination (`da_*.csv`, `fig10_da_eta_long.png`; primary)

Premise (Matt, 2026-12-16): dLight's isosbestic point is not exactly the 415 nm used, and DA Iso shows inverted
responses: Iso_DA = −a x dopamine + shared artefact + noise, a > 0. No literature claim is made here.

**Sign test** (`da_sign_test.csv`). Per mouse, Iso x sign(that mouse's corrected effect): negative = opposite (as
dopamine would give), positive = same (as a shared artefact would give); Wilcoxon over mice, p < 0.05 to label.

| DA headline | Corrected | Iso | Mice opposite | p | Iso / corrected | Label |
|---|---|---|---|---|---|---|
| go cue, rewarded | 2.133 | +0.030 | 7/15 | 0.21 | +1.4 % | indistinguishable from zero |
| go cue, unrewarded | 0.802 | +0.023 | 5/15 | 0.064 | +2.8 % | indistinguishable from zero |
| go cue, no response | 0.508 | −0.007 | 12/15 | 0.064 | −1.3 % | indistinguishable from zero |
| between trials: lick bout | −0.022 | +0.006 | 9/15 | 0.23 | | indistinguishable from zero |
| ME onset with licking | −0.047 | +0.011 | 9/15 | 0.64 | | indistinguishable from zero |
| ME onset without licking | 0.092 | +0.0001 | 7/15 | 0.76 | +0.1 % | indistinguishable from zero |
| slope on ME, all time | 0.297 | +0.011 | 3/15 | 0.008 | +3.8 % | **same** (as an artefact would give) |
| slope on ME, inside lick bouts | 0.187 | +0.009 | 6/15 | 0.17 | +4.9 % | indistinguishable from zero |
| slope on ME, outside lick bouts | 0.019 | +0.004 | 8/15 | 0.80 | | indistinguishable from zero |
| tail 5–6 s | 0.403 | −0.006 | 11/15 | 0.041 | −1.6 % | **opposite** (as dopamine would give) |
| tail 6–7 s | 0.346 | −0.006 | 12/15 | 0.048 | −1.8 % | **opposite** |
| tail 7–8 s | 0.289 | −0.003 | 10/15 | 0.28 | −0.9 % | indistinguishable from zero |
| tail 8–10 s | 0.232 | −0.007 | 12/15 | 0.041 | −2.9 % | **opposite** |
| tail 10–13 s | 0.172 | −0.007 | 11/15 | 0.055 | −4.2 % | indistinguishable from zero |
| tail 13–20 s | 0.113 | −0.009 | 12/15 | 0.015 | −8.4 % | **opposite** |
| tail 20–60 s | 0.053 | −0.018 | 11/14 | 0.007 | −34 % | **opposite** |

The reward tail is opposite-signed throughout, as dopamine would give; a shared artefact would give the same sign. The
whole-session coupling to ME is same-signed (small, 3.8 %), which a shared artefact would give.

**Inversion gain a** (`da_iso_on_cor_bands.csv`, `da_a_sites.csv`). Raw first: slope and r of Iso on corrected DA by
band, per site-session → site → mouse, mean over 15 mice (range).

| Band | r(Iso, corrected DA) | slope of Iso on corrected DA (Iso signal SDs per DA signal SD) |
|---|---|---|
| < 0.01 Hz | −0.36 (−0.59, +0.05) | −0.054 (−0.099, +0.002) |
| 0.01–0.05 Hz | +0.00 (−0.29, +0.30) | +0.007 (−0.017, +0.061) |
| 0.05–0.5 Hz | −0.30 (−0.71, +0.06) | −0.008 (−0.022, +0.024) |
| 0.5–3 Hz | −0.28 (−0.63, −0.01) | −0.017 (−0.059, −0.003) |
| a = −slope below 0.05 Hz | | **0.026** (0.000, 0.053) |

Per site (24 sites): a from −0.019 to 0.080; three sites have a < 0 (800886, 809487 and 818580 latNAcc(R)), and all
three have beta > 0 in every session (as does 816212 latNAcc(L), with a +0.039). Split-half
(alternate sessions) r of a across sites 0.53: a differs by fibre and is only moderately stable.

**Around the go cue, out to 10 s** (`fig10_da_eta_long.png`, `da_eta_windows.csv`):

![da eta long](figures/iso_control/fig10_da_eta_long.png)

| Rewarded go cue | Corrected | Iso | Iso / corrected per mouse, median | Mice inverted | p |
|---|---|---|---|---|---|
| fast, 0–1 s | 2.137 | +0.030 | +0.0005 | 7/15 | 0.21 |
| slow, 3–10 s | 0.364 | +0.006 | +0.007 | 7/15 | 0.39 |
| trace on trace, 0–10 s (slope of Iso on corrected) | | | +0.003 | 7/15 | 0.19 |

(Unrewarded go cue: fast +0.023 vs 0.809, slow +0.003 vs 0.071, no inversion.) Iso has a same-sign transient at the
cue, a second rise at 1–3 s (the consumption licking), a dip at ~4 s and a rise from 6 s (the next trial). Mice differ:
800886 +11 %, 809487 +6 %, 816212 +5 % (same sign); 813929, 816883, 809491 −1.5 to −2 % (inverted). The inversion seen
in the slow band and in the reward tail is **not** seen in the event-locked response, at either the fast or the slow
window. That is odd for a pure spectral effect, which would invert the fast response with the same gain. What else gives
a slow negative relation: a bleaching-fit residue of opposite sign in the two channels (each is bleach-corrected
separately), haemodynamics after reward (blood volume changes absorb differently at 415 and 470 nm), or a slow
ligand-dependent component while a fast same-sign artefact (licking at reward) masks the fast inversion.

**Combination Iso + a x corrected** (`da_combo.csv`): a per site from the other half of its sessions; this removes
the inverted dopamine at the slow-band gain and leaves the shared artefact plus noise. Warning: noise in a and in the
sensor leaks dopamine into it, and a was estimated on the slow band, where the events show no inversion.

| DA | Corrected | Iso | Iso + a x corrected (95 % CI) | Mice + | p | / corrected |
|---|---|---|---|---|---|---|
| go cue, rewarded | 2.133 | +0.030 | +0.086 (+0.045, +0.126) | 14/15 | < 0.001 | 4.0 % |
| go cue, unrewarded | 0.802 | +0.023 | +0.043 (+0.023, +0.064) | 15/15 | < 0.001 | 5.4 % |
| go cue, no response | 0.508 | −0.007 | +0.006 (−0.003, +0.015) | 10/15 | 0.23 | 1.2 % |
| ME onset without licking | 0.092 | +0.0001 | +0.002 (−0.004, +0.008) | 10/15 | 0.49 | 2.6 % |
| slope on ME, all time | 0.297 | +0.011 | +0.019 (+0.012, +0.026) | 15/15 | < 0.001 | 6.4 % |
| slope on ME, inside lick bouts | 0.187 | +0.009 | +0.014 (+0.006, +0.023) | 13/15 | < 0.001 | 7.7 % |

With a this unstable (split-half r 0.53) and timescale-dependent, the combination is **not reported as a result**: its
positive values at the rewarded cue and on ME are mostly a x the corrected response (the term added), i.e. dopamine
leaking in by construction. It says only that if the slow-band inversion also held at the events, a same-sign
component of about 4–6 % would remain.

**Beta = 0 vs beta > 0** (`da_beta_split.csv`): corrected − uncorrected event response, per mouse.

| Event | beta = 0: site-sessions, mice | beta > 0: site-sessions, mice (median beta) | corrected − uncorrected where beta > 0 | / uncorrected | Mice + | p |
|---|---|---|---|---|---|---|
| go cue, rewarded | 264, 15 | 128, 13 (0.58) | −0.038 | −1.8 % | 6/13 | 0.19 |
| go cue, unrewarded | 264, 15 | 128, 13 | −0.025 | −3.3 % | 4/13 | 0.068 |
| go cue, no response | 209, 15 | 90, 12 | −0.003 | −0.7 % | 7/12 | 0.91 |
| ME onset without licking | 255, 15 | 124, 13 | +0.001 | +0.9 % | 5/13 | 0.89 |

Where beta = 0 the correction changes nothing (0.0000). Where beta > 0 it slightly *shrinks* the go-cue responses, not
enlarges them: subtracting beta x Iso there removes a same-sign Iso component at the cue, consistent with the
same-sign event-locked Iso above, not with inverted dopamine at the events.

*Else:* the beta > 0 sessions are partly a different set of fibres (including the three sites with a < 0), so the split is confounded with
fibre.

## Choices I made

- **Bleach-only stage as "uncorrected"** (`dff-bright`, `Settings.bleach_stage`), with the pipeline's 3 Hz filter
  (`Settings.lowpass_hz`) applied by me over the whole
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
- **Broken-Iso rule: Iso SD > 3 signal SDs** (`Settings.iso_sd_max_sig`) takes that channel's Iso out of every Iso
  analysis; it flags only `818580_2025-11-26` latNAcc(R) (10.1; next highest 0.90). Alternative: keep it; changes
  the DA stage 3 signal-scale means (both versions in section 4) and the DA 20–60 s tail Iso (−0.018 vs −0.026).
- **Bounds: bootstrap over mice of mean(Iso) / mean(corrected)**, 5000 resamples, seed 0, percentile interval, bound =
  larger |end|. Alternative: t-interval on per-mouse ratios; wider where a mouse's corrected response is small (NE ME
  onset 14 % in the check). Matters for the size of the stated bound, not its order.
- **Frequency bands** < 0.01, 0.01–0.05, 0.05–0.5, 0.5–3 Hz (the checker's), plus < 0.05 Hz as beta's fit band;
  OLS slope, not the pipeline's robust fit. Alternative: the robust fit; same sign (the check compared them).
- **Positive control**: gamma kernel tau 0.1 s, levels 10/25/50 % of the region's mean corrected ME-onset response,
  all site-sessions with a positive artefact response. Alternative: the checker's per-session scaling on 20
  site-sessions; less power (25 % detected, not 10 %).
- **Uncorrected NE events z-scored by their own SD** (as a stage would), the other views as the stages compute them.
- **DA premise from Matt** (inverted 415 nm response) taken as given, no literature check. **Sign test** label at
  Wilcoxon p < 0.05 on Iso x sign(corrected) per mouse. Alternative: a one-sided test; would label a few more tail bins.
- **Inversion gain a** from the < 0.05 Hz band (the band where the pipeline fits beta), per site, split by alternate
  sessions. Alternative: a from the fast band (about 0.017) or from event ETAs (≈ 0); the combination changes with it,
  which is why it is not reported as a result.
- **Long ETAs at the go cue** −2…10 s, windows 0–1 s and 3–10 s; the 3–10 s window contains the next trial's cue on
  short ITIs. Alternative: align on the reward time; similar (reward follows the cue within ~1 s).
- **3 Hz filter and bleach-only stage** are `Settings.lowpass_hz` / `bleach_stage` (written to `settings.json`) and
  recorded per channel in the cache index; `run()` refuses a cache built with other values.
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
