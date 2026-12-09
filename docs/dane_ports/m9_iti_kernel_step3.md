# M-9 `iti_kernel_prediction`, step 3: default kernel, ME + lick fit on the ITI with ITI licks kept

_2026-12-09, branch `remote/dane-m9-iti-kernel`. Steps 1 and 2: `m9_iti_kernel_raw.md`, `m9_iti_kernel_step2.md`. Code:
`code/dane/analysis/iti_kernel_step3.py`, `code/dane/fig/fig_iti_kernel_step3.py` (and two additive options in
`analysis/iti_kernel_step2.py`: `LICK_KEEP_CHOICE`, the `iti_span` fit set). Outputs: `/root/capsule/scratch/dane/m9/step3/`
(tables, `run.log`, `counts.csv`, `compare.csv`, `compare_fit.csv`), figures in `.../step3/figures/`. Run time 4 min on 8
workers (fits + 100-shift fixed-kernel null for 3 variants), figures < 1 min. Reuses step 2's records cache
(`scratch/dane/m9/cache/records.pkl`) and reads step 2's tables for the comparison. S-4 table: `scratch/dane/s4/trial_table/`
(version 2); only trial flags, `RPE_earned`, `rt` and window values are read._

**Question.** Is NE's / DA's RPE coding explained by movement, using a movement → signal mapping learned without any task or
outcome period? Matt's default (2026-12-09): fit on the ITI only (outcome + 3 s → next go cue − 0.5 s, as before) but do
not exclude ITI licks; fit bottom-camera ME (`floor_sd`) and lick-rate kernels together on those samples; 12 linear raised
cosines (step 2's basis); side camera whole frame as a check; null = step 2's fixed-kernel shifted null with ME and licks
shifted together.

## Variants

| name | regressors | fit samples |
|---|---|---|
| **`cos_bottom_lick_iti`** (default) | bottom ME + lick rate, 12 raised cosines each (−1…+3 s centres) | ITI span, licks kept |
| `cos_bottom_iti` (control) | bottom ME alone | same samples |
| `cos_side_lick_iti` (check) | side camera whole frame + lick rate | same, sessions with both cameras; compared with the default on identical rows (`@side_set`) |

Lick rate: licks/s in 50 ms bins, both spouts, S-4 v2's rule (40 ms refractory, each trial's choice lick always kept).
S-4 v2's `refractory_mask` / `choice_licks` are in `shared/trial_table.py` on `remote/dane-movement` but not in this branch's
`shared`, so the rule is copied into step 2's `lick_rate` (option `LICK_KEEP_CHOICE`, on in step 3). Step 2's lick variant
used the same refractory without the choice-lick exception. Both rules keep 1,036,232 of 1,054,541 licks in the 258
sessions (same total; not compared lick by lick).

Compared with: **s1** = step 1 (`raw_bottom`: bottom ME, 81 raw lags, lick-free ITI), **s2 cos** = step 2 `cos_bottom`
(cosines, lick-free ITI), **s2 non-out** = step 2 `cos_bottom_lick_nonout` (ME + lick, every sample except outcome → + 3 s).

## n at every filter

| step | sessions | mice | sites | other |
|---|---|---|---|---|
| session table (DANE_bilateral) | 296 | 15 | | |
| usable bottom ME, site rule (≥ 5 ME sessions per site) | 258 | 15 | 36 (PL 10 / 9 mice, latNAcc 24 / 15, medNAcc 2 / 2) | 4 sites dropped (as step 1) |
| records read (step 1 cache) | 258 | 15 | | used for the raw lick counts below |
| RPE part: site × session × trial rows | 258 → 251 | 15 | 36 | 271,706 → responded 253,541 → kept 249,282 (−2,196 auto water, −2,063 trial after) → −7 `poor_model_fit` sessions (−6,034) → 243,248 → finite windows **242,511** (as steps 1–2) |
| kernel fits (only where RPE rows exist) | 251 | 15 | 36 | 543 site × sessions: PL 110 (10 sites, 9 mice), latNAcc 380 (24, 15), medNAcc 53 (2, 2) |
| ITI span, cosine-valid lags (fit set now) | 258 | | | **11,246.5 min** (median 42.9 per session) |
| lick-free ITI (fit set of steps 1–2) | 258 | | | 7,189.7 min |
| added back by keeping ITI licks | 258 | | | 4,056.8 min (36 % of the span; per mouse 14–71 %) |
| licks, raw → S-4 v2 rule | 258 | | | 1,054,541 → 1,036,232; in the ITI span 224,173 (21.6 %) |
| **side check:** usable bottom **and** side camera | 224 | 14 | | |
| side check: site rule | 220 | 13 | 31 (PL 8 / 7 mice, latNAcc 21 / 13, medNAcc 2 / 2) | 5 sites dropped (as step 2) |
| side check: with RPE rows (`@side_set`) | 214 | 13 | 31 | 458 site × sessions: PL 77, latNAcc 329, medNAcc 52; side-camera fit minutes 9,712.6 |

NE = PL (LC axons, 9 mice), DA = lateral NAc (15 mice). medNAcc (2 mice) is in the tables, not discussed.

## 1. Raw: licking in the ITI (`m9s3_1_iti_licks.png`, `iti_licks_mice.csv`)

Per mouse, over all its sessions (ITI span = outcome + 3 s → next go cue − 0.5 s; bouts split at gaps > 0.7 s):

| mouse | sessions | ITI span, min | lick-free ITI (before), min | added now, min (% of span) | ITI licks | licks / ITI min | bout starts / ITI min | 50-ms bins with a lick | % of session's licks in ITI |
|---|---|---|---|---|---|---|---|---|---|
| 800886 | 14 | 590 | 494 | 96 (16 %) | 3,036 | 5.1 | 2.0 | 3,033 (0.4 %) | 6 |
| 808054 | 18 | 739 | 636 | 103 (14 %) | 3,571 | 4.8 | 2.1 | 3,566 (0.4 %) | 6 |
| 808057 | 16 | 766 | 314 | 452 (59 %) | 26,077 | 34.0 | 18.6 | 26,075 (2.8 %) | 41 |
| 809487 | 13 | 535 | 357 | 178 (33 %) | 11,060 | 20.7 | 6.3 | 11,059 (1.7 %) | 22 |
| 809491 | 21 | 902 | 680 | 222 (25 %) | 9,696 | 10.7 | 5.8 | 9,691 (0.9 %) | 15 |
| 813929 | 13 | 593 | 366 | 227 (38 %) | 12,446 | 21.0 | 9.9 | 12,440 (1.7 %) | 22 |
| 815334 | 19 | 874 | 481 | 393 (45 %) | 18,201 | 20.8 | 11.9 | 18,200 (1.7 %) | 24 |
| 816212 | 11 | 480 | 288 | 192 (40 %) | 11,486 | 23.9 | 9.9 | 11,485 (2.0 %) | 28 |
| 816214 | 5 | 210 | 174 | 35 (17 %) | 1,220 | 5.8 | 2.6 | 1,220 (0.5 %) | 8 |
| 816883 | 18 | 816 | 433 | 384 (47 %) | 24,563 | 30.1 | 12.1 | 24,556 (2.5 %) | 26 |
| 818580 | 15 | 769 | 226 | 544 (71 %) | 35,650 | 46.3 | 22.8 | 35,643 (3.9 %) | 47 |
| 818585 | 29 | 1201 | 902 | 299 (25 %) | 16,787 | 14.0 | 4.2 | 16,780 (1.2 %) | 15 |
| 818586 | 21 | 807 | 666 | 141 (18 %) | 6,037 | 7.5 | 2.4 | 6,030 (0.6 %) | 10 |
| 820688 | 25 | 1067 | 687 | 380 (36 %) | 21,869 | 20.5 | 7.5 | 21,867 (1.7 %) | 20 |
| 820691 | 20 | 896 | 485 | 411 (46 %) | 22,474 | 25.1 | 10.2 | 22,469 (2.1 %) | 24 |
| **all** | 258 | 11247 | 7190 | 4057 (36 %) | 224,173 | 19.9 | 8.8 | 224,114 (1.7 %) | 22 |

- **36 % of the ITI span was excluded before** (4,057 of 11,247 min); now it is in the fit. Per mouse the share ranges from
  14 % (808054) to 71 % (818580).
- **ITI licking is sparse and comes in short bouts.** 224,173 licks (22 % of all licks) fall in the ITI span, 19.9 per ITI
  minute and 8.8 bout starts per ITI minute, about 2.3 licks per bout. Only 1.7 % of the 50-ms ITI bins hold a lick (per mouse
  0.4–3.9 %).
- **It differs a lot between mice.** 800886, 808054 and 816214 lick ~5 times per ITI minute (6–8 % of their licks); 808057
  and 818580 lick 34–46 times (41–48 % of their licks).

*Alternative:* the ITI span starts 3 s after the outcome, so part of what is counted as ITI licking may be the tail of
consumption bouts that last > 3 s (not separated here: bouts are counted by their first lick inside the span, so a bout that
started before the span is not counted as a bout start but its licks are counted).

## 2. Kernels (`m9s3_2_kernels.png`)

Mouse mean, 50-ms lag grid (units: z per unit of the regressor per lag):

- **NE ME kernel** is the same in every fit: peak ~0.10 at +0.1 s, small dip at −0.3 s, small undershoot 0.8–1.3 s. Adding ITI
  licks or the lick regressor changes its peak by < 10 %.
- **NE lick kernel (default)** is negative from 0 to +0.7 s (minimum −0.0065 at about +0.05 s), close to 0 before the lick.
  The non-outcome lick kernel of step 2 had a positive lobe at −0.3 s (+0.003) and its minimum at +0.45 s; the ITI kernel has no
  positive lead.
- **DA ME kernel** keeps its biphasic ITI shape (dip −0.013 at +0.05 s, peak +0.019 at +0.8 s, bump +0.009 at −0.3 s); the
  non-outcome fit had no −0.3 s bump and a deeper dip at +0.45 s.
- **DA lick kernel (default)** has the same shape as step 2's non-outcome one but is about 2/3 its size: rising from
  −0.5 s, peak +0.013 at +0.1 s (non-outcome +0.020), dip −0.005 at +0.5 s (non-outcome −0.009). So about a third of the
  non-outcome lick kernel came from the cue → outcome period, as step 2 suspected.

*Alternatives:*

- ME and lick rate are correlated (licking moves the jaw in the bottom camera), so the split of a lick-related response
  between the two kernels is not unique. Only their sum is constrained. The NE lick kernel's negative lobe may be a correction
  of the ME kernel's gain during licking rather than an effect of licking on NE.
- The DA lick kernel's lead (rising from −0.5 s) may be DA before a spontaneous lick bout (a preparatory or self-initiated
  signal) rather than a response to licking.

## 3. Transfer to the outcome period (`m9s3_3_transfer.png`, `fit_summary.csv`, `compare_fit.csv`)

Mean over mice (outcome period = outcome to + 2 s, kept trials, cut at the next go cue):

| | s1 | s2 cos | s2 non-out ME+lick | s3 ITI ME alone | **s3 ITI ME+lick** |
|---|---|---|---|---|---|
| **NE (9 mice)** | | | | | |
| R² on fit samples, held out | 0.305 | 0.303 | 0.357 | 0.333 | **0.342** |
| R² on the lick-free ITI, in sample | 0.319 | 0.316 | 0.312 | 0.305 | 0.312 |
| transfer R² | 0.207 | 0.208 | 0.356 | 0.326 | **0.325** (9/9 > 0) |
| transfer shape r² | 0.370 | 0.370 | 0.390 | 0.375 | 0.366 |
| offset, observed − predicted (z) | −0.276 | −0.276 | −0.001 | −0.115 | **+0.068** (p 0.25; 6/9 > 0) |
| reference: kernel fit on the outcome period, held out | 0.386 | 0.386 | 0.417 | 0.386 | 0.417 |
| **DA (15 mice)** | | | | | |
| R² on fit samples, held out | 0.063 | 0.052 | 0.142 | 0.054 | **0.109** |
| R² on the lick-free ITI, in sample | 0.098 | 0.087 | 0.073 | 0.039 | 0.083 |
| transfer R² | −0.241 | −0.239 | 0.277 | −0.168 | **0.117** (12/15 > 0, p 0.002) |
| transfer shape r² | 0.068 | 0.076 | 0.420 | 0.074 | 0.338 |
| offset (z) | +0.639 | +0.640 | +0.291 | +0.595 | **+0.435** (15/15 > 0) |
| reference: outcome-fit kernel, held out | 0.352 | 0.349 | 0.535 | 0.349 | 0.535 |

**NE.** The over-prediction is gone: offset −0.28 → +0.07 z (n.s.). Most of it goes by keeping ITI licks in the fit
(ME alone on the same samples: −0.12); the lick kernel takes the rest. Transfer R² rises from 0.21 to 0.33, 78 % of the
outcome-fit reference (0.42), and almost as high as the non-outcome fit (0.36) without seeing any task period. Shape r² is
unchanged (0.37): what changes is the level.

**DA.** With ITI licks and a lick kernel the transfer R² becomes positive (0.12; shape r² 0.34), but DA in the outcome
period is still 0.44 z above the prediction in every mouse. The non-outcome fit (0.28, offset +0.29) did better because it saw
the cue → choice licks.

**Side camera (side set, identical rows).** NE: offset +0.05 (bottom) vs −0.01 (side), transfer R² 0.31 vs 0.33, 7 mice. DA:
offset +0.45 vs +0.46, transfer R² 0.11 vs 0.09, 13 mice. With a lick regressor the camera no longer matters for the offset
(in step 2, without licks, the side camera halved it).

*Alternative:* the NE offset could vanish because ITI licks raise the kernel's intercept / lower the ME gain to fit periods
of licking-related ME, which happen to resemble consumption, not because the mapping learned is the same as in the outcome
period. Shape r² (unchanged at 0.37) says the within-period time course is predicted no better than before.

## 4. RPE terms on raw / residual / prediction (`m9s3_4_rpe_{full,early,late,Rachel}.png`, `m9s3_5_null.png`, `compare.csv`)

Within-outcome RPE slopes (M-7 step 2 trial set, nuisance `rt` and `trial_frac`), site × session → site → mouse; each cell:
mouse mean (Wilcoxon p over mice; mice > 0), bold if p < 0.05. "resid" = term on signal − prediction; "pred" = term of the
prediction (= raw − resid exactly). Last column: the default's change against the fixed-kernel null (each site × session's own
ME and lick kernels applied to ME and licks circularly shifted together, 100 offsets in [30 s, length − 30 s], the same offsets
as step 2); interval = pooled mouse-mean null 2.5–97.5 %; mice whose change is above their own null's 95th / below its 5th
percentile. Two-sided pooled p = 0.02 (the floor for 100 shifts) for every cell except DA RPE | rewarded late (0.30), DA
RPE | unrewarded full (0.04) and Rachel (0.34).


**NE, PL (9 mice).**

| term, window | raw | resid s1 | resid s2 cos | resid s2 ME+lick non-out | resid s3 ITI ME | **resid s3 ITI ME+lick** | pred s3 | s3 change vs null [2.5, 97.5]; mice >95 / <5 |
|---|---|---|---|---|---|---|---|---|
| reward, early | -0.07 (0.250; 3) | 0.02 (1.000; 5) | 0.02 (0.910; 4) | -0.02 (0.910; 4) | 0.03 (0.910; 4) | 0.14 (0.098; 7) | **-0.20 (0.020; 1)** | -0.20 [-0.036, 0.039]; 0 / 6 |
| reward, late | **0.24 (0.008; 8)** | **-0.53 (0.008; 1)** | **-0.53 (0.008; 1)** | -0.19 (0.129; 2) | **-0.41 (0.008; 1)** | -0.08 (0.496; 3) | **0.32 (0.020; 7)** | 0.32 [-0.033, 0.043]; 7 / 1 |
| reward, full | **0.17 (0.012; 8)** | **-0.39 (0.008; 1)** | **-0.39 (0.008; 1)** | -0.14 (0.203; 2) | **-0.30 (0.008; 1)** | -0.02 (0.910; 4) | 0.19 (0.098; 7) | 0.19 [-0.032, 0.038]; 7 / 2 |
| reward, Rachel | **0.25 (0.020; 7)** | **-0.27 (0.012; 1)** | **-0.27 (0.020; 1)** | -0.09 (0.496; 2) | **-0.18 (0.039; 1)** | 0.10 (0.496; 5) | 0.15 (0.250; 6) | 0.15 [-0.032, 0.043]; 5 / 1 |
| RPE \| rew, early | **0.25 (0.008; 8)** | 0.04 (0.359; 6) | 0.04 (0.426; 5) | 0.06 (0.164; 6) | 0.07 (0.098; 7) | 0.05 (0.250; 6) | **0.20 (0.004; 9)** | 0.20 [-0.049, 0.040]; 7 / 0 |
| RPE \| rew, late | **0.36 (0.004; 9)** | **0.27 (0.008; 8)** | **0.27 (0.008; 8)** | **0.23 (0.008; 8)** | **0.28 (0.004; 9)** | **0.22 (0.008; 8)** | **0.14 (0.020; 8)** | 0.14 [-0.049, 0.040]; 6 / 0 |
| RPE \| rew, full | **0.33 (0.004; 9)** | **0.21 (0.008; 8)** | **0.21 (0.008; 8)** | **0.19 (0.008; 8)** | **0.23 (0.004; 9)** | **0.17 (0.008; 8)** | **0.16 (0.008; 8)** | 0.16 [-0.043, 0.037]; 7 / 0 |
| RPE \| rew, Rachel | **0.32 (0.004; 9)** | **0.16 (0.012; 8)** | **0.16 (0.020; 8)** | **0.17 (0.027; 7)** | **0.18 (0.008; 8)** | **0.14 (0.039; 7)** | **0.17 (0.012; 8)** | 0.17 [-0.048, 0.041]; 7 / 0 |
| RPE \| unrew, early | 0.13 (0.074; 7) | -0.03 (0.129; 1) | -0.02 (0.129; 1) | -0.01 (0.129; 1) | 0.001 (0.164; 2) | -0.02 (0.129; 1) | **0.15 (0.012; 8)** | 0.15 [-0.035, 0.037]; 6 / 0 |
| RPE \| unrew, late | **0.19 (0.020; 7)** | 0.05 (0.301; 5) | 0.05 (0.359; 5) | 0.05 (0.129; 6) | **0.07 (0.039; 7)** | 0.05 (0.098; 7) | **0.14 (0.012; 8)** | 0.14 [-0.042, 0.033]; 5 / 0 |
| RPE \| unrew, full | **0.18 (0.012; 8)** | 0.03 (0.426; 5) | 0.03 (0.426; 5) | 0.03 (0.359; 6) | 0.06 (0.129; 7) | 0.03 (0.301; 6) | **0.14 (0.008; 8)** | 0.14 [-0.037, 0.026]; 5 / 0 |
| RPE \| unrew, Rachel | **0.13 (0.027; 7)** | 0.03 (0.820; 4) | 0.03 (0.910; 4) | 0.01 (0.496; 3) | 0.05 (0.652; 4) | 0.01 (0.496; 3) | 0.12 (0.055; 6) | 0.12 [-0.045, 0.042]; 6 / 0 |

**DA, lateral NAc (15 mice).**

| term, window | raw | resid s1 | resid s2 cos | resid s2 ME+lick non-out | resid s3 ITI ME | **resid s3 ITI ME+lick** | pred s3 | s3 change vs null [2.5, 97.5]; mice >95 / <5 |
|---|---|---|---|---|---|---|---|---|
| reward, early | **1.17 (6e-05; 15)** | **1.11 (6e-05; 15)** | **1.11 (6e-05; 15)** | **0.44 (9e-04; 13)** | **1.10 (6e-05; 15)** | **0.68 (2e-04; 14)** | **0.49 (6e-05; 15)** | 0.49 [-0.014, 0.012]; 15 / 0 |
| reward, late | **0.94 (6e-05; 15)** | **0.92 (6e-05; 15)** | **0.92 (6e-05; 15)** | **0.43 (0.022; 10)** | **0.91 (6e-05; 15)** | **0.64 (6e-05; 15)** | **0.30 (3e-04; 14)** | 0.30 [-0.013, 0.010]; 13 / 1 |
| reward, full | **0.99 (6e-05; 15)** | **0.97 (6e-05; 15)** | **0.97 (6e-05; 15)** | **0.43 (6e-04; 13)** | **0.96 (6e-05; 15)** | **0.65 (6e-05; 15)** | **0.35 (1e-04; 14)** | 0.35 [-0.012, 0.010]; 14 / 1 |
| reward, Rachel | **1.79 (6e-05; 15)** | **1.80 (6e-05; 15)** | **1.80 (6e-05; 15)** | **0.84 (6e-05; 15)** | **1.76 (6e-05; 15)** | **1.21 (6e-05; 15)** | **0.59 (6e-05; 15)** | 0.59 [-0.014, 0.012]; 15 / 0 |
| RPE \| rew, early | 0.20 (0.064; 12) | **0.21 (0.048; 12)** | **0.21 (0.048; 12)** | **0.29 (0.018; 13)** | 0.20 (0.064; 12) | **0.27 (0.035; 12)** | **-0.07 (0.007; 4)** | -0.07 [-0.016, 0.015]; 0 / 7 |
| RPE \| rew, late | 0.11 (0.303; 9) | 0.07 (0.454; 9) | 0.07 (0.454; 9) | 0.15 (0.083; 10) | 0.07 (0.489; 9) | 0.12 (0.188; 10) | -0.01 (0.720; 9) | -0.01 [-0.014, 0.016]; 7 / 3 |
| RPE \| rew, full | 0.13 (0.169; 10) | 0.10 (0.252; 9) | 0.10 (0.252; 9) | 0.18 (0.055; 10) | 0.10 (0.229; 9) | 0.16 (0.095; 10) | -0.02 (0.639; 7) | -0.02 [-0.012, 0.015]; 5 / 4 |
| RPE \| rew, Rachel | 0.24 (0.121; 10) | 0.22 (0.135; 11) | 0.22 (0.135; 11) | **0.36 (0.048; 11)** | 0.22 (0.135; 11) | 0.31 (0.073; 11) | **-0.07 (0.026; 3)** | -0.07 [-0.014, 0.018]; 1 / 6 |
| RPE \| unrew, early | 0.10 (0.252; 10) | 0.11 (0.095; 11) | 0.11 (0.107; 11) | **0.25 (0.003; 13)** | 0.11 (0.121; 10) | **0.19 (0.010; 12)** | **-0.09 (3e-04; 2)** | -0.09 [-0.010, 0.014]; 0 / 9 |
| RPE \| unrew, late | **0.47 (6e-05; 15)** | **0.42 (6e-05; 15)** | **0.43 (6e-05; 15)** | **0.40 (6e-05; 15)** | **0.43 (6e-05; 15)** | **0.41 (6e-05; 15)** | **0.06 (0.004; 12)** | 0.06 [-0.013, 0.016]; 10 / 0 |
| RPE \| unrew, full | **0.38 (6e-05; 15)** | **0.35 (6e-05; 15)** | **0.35 (6e-05; 15)** | **0.36 (6e-05; 15)** | **0.35 (6e-05; 15)** | **0.36 (6e-05; 15)** | 0.02 (0.208; 11) | 0.02 [-0.012, 0.014]; 6 / 2 |
| RPE \| unrew, Rachel | **0.47 (6e-05; 15)** | **0.44 (6e-05; 15)** | **0.44 (6e-05; 15)** | **0.47 (6e-05; 15)** | **0.45 (6e-05; 15)** | **0.46 (6e-05; 15)** | 0.01 (0.359; 10) | 0.01 [-0.012, 0.016]; 5 / 2 |

**NE.**

- **RPE | unrewarded** is gone on the default's residual in every window (full 0.03, p 0.30; late 0.05, p 0.10; early −0.02;
  Rachel 0.01), as with every earlier kernel. The prediction carries 0.14 (full, p 0.008, 8/9 mice). Against the fixed-kernel
  null the pooled change is outside chance (0.14 vs [−0.04, 0.03]); per mouse, 8 of 9 changes are positive and 5 exceed their
  own null's 95th percentile (800886, 818585, 820688, 820691, and 816212 at the 96th); 809491 is at −0.01. Per Matt, this is to
  be described as a **population result across mice**, not a per-mouse one.
- **RPE | rewarded** late / full survives on the residual: 0.22 (late) and 0.17 (full), p 0.008, 8/9 mice, about half of raw
  (0.36, 0.33) and slightly below every earlier kernel (0.19–0.23 full). The early window is taken by the prediction (raw 0.25 →
  resid 0.05; prediction 0.20, 9/9).
- **Reward term.** The step-1 sign flip is gone: residual reward late −0.08 (p 0.50; s1 −0.53, s2 non-out −0.19), full −0.02
  (p 0.91). In the early window the default over-subtracts: the prediction's reward term is −0.20 (p 0.02, 1/9 > 0) and the
  residual rises to +0.14 (p 0.10, 7/9): the lick kernel is negative right after a lick, and rewarded trials presumably have more
  licks in the first 0.5 s (not checked here; S-4's per-window lick counts would show it).
- **ME alone on the same ITI samples** (`cos_bottom_iti`) gives the same RPE answers but keeps the negative residual reward
  term (−0.41 late, p 0.008): the lick kernel is what removes the over-prediction from the reward term.

**DA.**

- **RPE | unrewarded** late / full / Rachel is untouched (residual 0.41 / 0.36 / 0.46, 15/15 mice; prediction ≤ 0.06).
- **Reward term** is cut by a third (full 0.99 → 0.65, 15/15; prediction 0.35). The non-outcome lick kernel of step 2 cut it by
  more than half (0.43); the ITI kernel, which never saw cue → choice licking, removes less.
- **Early RPE slopes rise** on the residual, as in step 2 but less: RPE | unrewarded early 0.10 → 0.19 (p 0.010, 12/15),
  RPE | rewarded early 0.20 → 0.27 (p 0.035). The prediction has negative early RPE slopes (−0.09 and −0.07, p ≤ 0.007): it
  predicts more early DA on low-RPE trials from their licking.

**Side set (7 NE mice, 13 DA mice; identical rows), full window, residual: bottom ME + lick vs side ME + lick.**

| | raw | bottom | side |
|---|---|---|---|
| NE reward | 0.16 | −0.08 (0.38) | −0.14 (0.16) |
| NE RPE \| rewarded | 0.32 | **0.19 (0.031; 6/7)** | **0.19 (0.031; 6/7)** |
| NE RPE \| unrewarded | 0.19 | 0.04 (0.47; 5/7) | 0.08 (0.078; 5/7) |
| DA reward | 0.98 | **0.65** | **0.65** |
| DA RPE \| unrewarded | 0.37 | **0.36** | **0.35** |

The side camera leaves a little more NE RPE | unrewarded (0.08, n.s.), as in step 2 (0.07). Everything else agrees.

*Alternatives:*

- NE RPE | unrewarded drop: the shifted null breaks only ME/lick-to-signal timing. It cannot tell "movement drives NE" from "a
  common cause (arousal after an unrewarded choice) drives both NE and movement". The kernel learned in the ITI does not change
  this; it only removes the possibility that the mapping was tuned to the outcome period.
- NE RPE | rewarded survival: the kernel may under-fit movement specific to consumption (e.g. licks whose ME scale differs from
  ITI licks), so the surviving slope is an upper bound on non-movement RPE coding only if the kernel is linear and context-free.
- DA early RPE slopes rising on the residual: they rise because the prediction's early slopes are negative, which could be the
  lick kernel's lead (−0.5 s) assigning pre-lick DA to licks, not a real increase in DA RPE coding.
- DA reward term cut by a third: the lick kernel learned from sparse ITI licks (2.3 per bout) is extrapolated to longer consumption
  bouts (their length not measured here); if DA's lick response saturates within a bout, a linear kernel over-predicts and this cut is an
  upper bound on what licking explains.

## Comparison across steps (full window; residual, mouse mean, Wilcoxon p)

| | raw | s1 ITI ME | s2 cosines | s2 non-out ME+lick | s3 ITI ME alone | **s3 ITI ME+lick** |
|---|---|---|---|---|---|---|
| NE reward | 0.17 | −0.39 (0.008) | −0.39 (0.008) | −0.14 (0.20) | −0.30 (0.008) | **−0.02 (0.91)** |
| NE RPE \| rewarded | 0.33 | 0.21 (0.008) | 0.21 (0.008) | 0.19 (0.008) | 0.23 (0.004) | **0.17 (0.008)** |
| NE RPE \| unrewarded | 0.18 | 0.03 (0.43) | 0.03 (0.43) | 0.03 (0.36) | 0.06 (0.13) | **0.03 (0.30)** |
| NE offset (z) | | −0.28 | −0.28 | 0.00 | −0.12 | **+0.07** |
| NE transfer R² | | 0.21 | 0.21 | 0.36 | 0.33 | **0.33** |
| DA reward | 0.99 | 0.97 | 0.97 | 0.43 | 0.96 | **0.65** |
| DA RPE \| rewarded | 0.13 (0.17) | 0.10 (0.25) | 0.10 (0.25) | 0.18 (0.055) | 0.10 (0.23) | **0.16 (0.095)** |
| DA RPE \| unrewarded | 0.38 | 0.35 | 0.35 | 0.36 | 0.35 | **0.36** (all 6e-5, 15/15) |
| DA offset (z) | | +0.64 | +0.64 | +0.29 | +0.60 | **+0.44** |
| DA transfer R² | | −0.24 | −0.24 | 0.28 | −0.17 | **0.12** |

## Summary

- With the default kernel (bottom ME + lick rate, learned on the ITI with its licks, no task or outcome period), NE's
  outcome-period level is predicted without bias (offset +0.07 z, n.s.) and 33 % of its variance is explained.
- **NE RPE | unrewarded** is removed (0.18 → 0.03), as by every kernel tried; the change is outside the shifted null pooled over
  mice, and it is a population result (8/9 mice positive, 5/9 beyond their own null).
- **NE RPE | rewarded** late / full survives at about half of raw (0.17–0.22, 8/9 mice); its early window is movement.
- **NE reward term** is fully absorbed (−0.02), with no sign flip.
- **DA RPE | unrewarded** is untouched (0.36, 15/15); the DA reward term loses a third; DA early RPE slopes rise a little.

## Open questions for Matt

1. **Early-window NE reward over-subtraction.** The default predicts −0.20 for NE reward early (residual +0.14, n.s.). Accept
   as the price of a linear lick kernel, or add a nonlinearity (e.g. lick-bout onset as its own regressor, or a lick-rate
   saturation) so the kernel does not scale linearly to consumption bouts?
2. **Report.** For the paper, is the default's table (column "s3 ITI ME+lick") the one to show, with s1 and s2 non-outcome as
   bounds (lick-free ITI = no lick kernel; non-outcome = lick kernel that has seen task licking)?
3. **Common-cause question.** All shifted nulls leave "movement drives NE" vs "shared arousal drives NE and movement" open. Is
   that to be stated as a limitation, or is there an analysis you want (e.g. NE RPE | unrewarded on trials matched for
   post-outcome ME, as M-10 step 2 plans)?
4. **S-4 v2 lick rule.** Copied into `iti_kernel_step2.lick_rate` because this branch's `shared` predates S-4 v2. After the merge
   into `remote/dane-movement`, switch the import to `shared.trial_table.refractory_mask` / `choice_licks`?

## Choices I made

- **Fit samples:** step 1's ITI span (outcome + 3 s, go cue + 3 s without a response, → next go cue − 0.5 s), restricted to
  samples whose cosine lags (−1.35…+3.35 s) stay on the grid. Alternative: also drop samples whose lag window reaches back into
  the outcome period (outcome + 3 s minus the 3.35 s support overlaps the last 0.35 s before the ITI). Small: the kernel is ~0
  beyond +1.5 s.
- **Lick rule:** S-4 v2 (40 ms refractory, choice lick kept), copied because S-4 v2's `shared` is not on this branch; same
  kept-lick total as step 2's rule. Doesn't matter.
- **Lick regressor:** lick rate in 50-ms bins (licks/s), both spouts together, the same 12 cosines as ME. Alternative: separate
  spouts or a bout-onset regressor; might matter for the early-window reward term (open question 1).
- **ME-alone control on the same ITI samples** (`cos_bottom_iti`), not asked for. It separates "more samples" from "lick
  kernel". No alternative needed.
- **Side check** only for the ME + lick variant (side whole frame), on step 2's side set (sessions with both cameras, site rule
  re-applied, 214 sessions with RPE rows), compared on identical rows. Whisker pad not rerun (step 2 showed it matches the side
  whole frame). Unlikely to matter.
- **Null:** step 2's fixed-kernel null only (no refit null, no trial-shuffle null, as decided), 100 shifts, ME and licks shifted
  by the same offset; pooled two-sided p with a floor of 0.02. More shifts would only lower the floor.
- **Raw lick counts** are over all 258 sessions read (including the 7 without RPE rows); bouts split at gaps > 0.7 s (S-4's
  `BOUT_GAP_S`), counted by their first lick in the span; licks per bout = ITI licks / ITI bout starts (approximate, see the
  alternative in section 1). Doesn't affect the fits.
- **Ridge 1e-3, 5 contiguous blocks for held-out R², transfer on outcome 0–2 s** of kept trials: as steps 1–2. Doesn't matter.
- **Kernels fit only where RPE rows exist** (251 sessions), as step 2. Doesn't matter.
