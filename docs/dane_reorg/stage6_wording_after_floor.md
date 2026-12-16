# Stage 6 wording after the omission-floor check (proposed, not applied)

2026-12-16. Stage 6's document (`docs/dane_results/stage6_precue_state.md`) is not edited on this branch. This file
lists the sentences that the stage 4 omission-floor results (`docs/dane_results/stage4_outcome_coding.md`, section
"Supporting: omission floor (I-4)") and the independent check (`docs/dane_reorg/check_stage4_supp.md`) change. Each
row gives the old sentence, the proposed one, and where every number comes from. Tables are in
`scratch/dane/r_stage4_supp/outcome_coding/supp/` (this branch's run; the stored stage folder
`scratch/dane/reorg/outcome_coding/supp/` after promotion), produced by `analysis/outcome_coding_supp.py`, section
`omission_floor`. README lines 120 and 137 (formerly ~106–108 and ~121) are already changed on this branch; they are
listed at the end for the record.

## Sources

| Short name | Table, column / rows |
|---|---|
| G | `floor_gain.csv`: `signal`, `outcome`, `start` (`tail` / `precue`), `term` (`k=0` … `k=1`, `covariate`, `fitted gain`); columns `mean`, `mice_above`, `p` (p against 0; for `fitted gain` against 1) |
| K0 | `floor_gain_k0.csv`: `k_zero_median` (gain at which the slope crosses 0), `mice_below_1` |
| M | `floor_method_tests.csv`: `method` (`bins_trial_pooled`, `bins_session_site_mouse`, `trial_level`), `measure`, `against`, `mean`, `p` |
| R | `docs/dane_reorg/check_stage4_supp_c4a_reliability.csv` (split-half reliability 0.877, Spearman-Brown 0.932) and `check_stage4_supp_c4a2_disattenuated.csv` (+0.022) |
| S6 | stage 6's own `scratch/dane/reorg/precue_state/` tables, unchanged |

## Proposed changes

| Where (stage 6 document) | Old | New | Numbers from |
|---|---|---|---|
| Answer in brief, 3 (lines 29–31) | "DA's post level minus its tail has a positive slope (+0.17, 13/15) where the raw post level has a negative one (−0.25) (section 5)." | "Removing the tail at gain 1 gives +0.17 (13/15); with the gain fitted (0.56, vs 1 p 1e-4) −0.01 (7/15, n.s.); corrected for kernel noise +0.02; with the pre-cue level as covariate −0.13. DA's unrewarded slope after tail removal is between −0.13 and +0.09 and not distinguishable from 0; +0.18 is the upper bound (section 5; stage 4, omission floor)." | +0.17: G DA unrewarded tail `k=1` (+0.177, 13/15); 0.56: G `fitted gain` (0.556, p 1e-4); −0.01: G `covariate` (−0.006, 7/15, p 0.68); +0.02: R; −0.13: G precue `covariate` (−0.130, 2/15, p 0.002); +0.09: G tail `k=0.79` (+0.089, 12/15, p 0.018); +0.18: G tail `k=1`; −0.25: S6 |
| Section 5(c) table (line 201–205) | columns pre, pre − tail, post, post − tail, change, change − tails | add two columns: "post, tail as covariate" and "fitted gain"; DA −0.006 (7/15, p 0.68), 0.56 (vs 1 p 1e-4); NE +0.127 (8/9, p 0.020), 0.55; ME +0.061 (10/15, p 0.15), 0.29. Below the table, the gain table for DA unrewarded: k = 0 / 0.25 / 0.5 / 0.56 / 0.79 / 1 → −0.240 / −0.136 / −0.032 / −0.007 / +0.089 / +0.177; zero crossing at k = 0.60 (13/15 mice below 1). Note: these are on stage 4's s5_ok rows (DA 165,767 site-trials), the same 110,461 trials as the table | G (`covariate`, `fitted gain`, `k=*`, tail), K0 |
| "What this means…", lines 238–242 | "DA unrewarded RPE slope: post −0.245 → change +0.275. Removing the tails first gives +0.201: about a quarter of the change slope came from the baseline. NE and ME change slopes (+0.20, +0.21) are mostly post-outcome once the tails are removed (post − tail +0.17, +0.16)." | Keep the first two sentences; add: "Removing the tails at gain 1 assumes the post level carries all of the tail; it carries 0.56 for DA, 0.55 for NE and 0.29 for ME (fitted). With the gain fitted, DA's unrewarded post slope is −0.006 (n.s.), NE's +0.127 (8/9) and ME's +0.061 (n.s.); NE and ME stay positive at every gain, DA's changes sign at gain 0.60." | G (DA/NE/ME unrewarded, tail, `covariate`, `fitted gain`, `k=*`), K0 |
| Advice, line 254 | "for DA use `post − tail` or the tail as a covariate when the question is value coding after the outcome." | "for DA, NE and ME use the tail as a covariate with a fitted slope, and show the gain table (slope at fixed gains 0–1) beside it; `post − tail` at gain 1 is the upper bound for DA, not an estimate." | G |

## Why

- The DA omission minimum follows the tail at 0.07–0.16 of a unit (M: unrewarded `minimum` on the tail, +0.071 bins
  session → site → mouse, +0.104 trial level, p 0.035), the 0–2 s mean at 0.52 (M `mean_0_2`, bins), the rewarded
  response at about 1 (M rewarded `maximum`, 0.70–1.24 by pooling): sub-additive, floor-like. A simulated additive dip
  is recovered at 0.74–0.78 (`floor_sim.csv`), so the small slope is not the method.
- Two readings, not separable here: the omission response is sub-additive (DA's rewarded gain near 1, 0.79–1.0, argues
  for this), or the tail kernel, fitted on pre-cue levels and evaluated at outcome + 1 s, overstates the carry-over
  within a trial (NE 0.55 / 0.38 and ME 0.29 / 0.09 gains below 1 argue for this).
- A positive DA RPE slope on unrewarded trials is not established, and neither is a negative one. +0.17 is not called
  an artefact: it is the value at gain 1, which the fitted gain rejects (p 1e-4).

## README (already changed on this branch)

| Line | Old | New |
|---|---|---|
| 120–124 (stage 6 block, was ~106–108) | "With the tail removed from the post-outcome level, DA's RPE slope on unrewarded trials is positive (+0.17, 13/15) …" | "With the tail removed from the post-outcome level at gain 1, DA's RPE slope on unrewarded trials is +0.17 (13/15) … The post level follows the tail with a fitted gain of 0.56 (vs 1 p 1e-4), and with the tail fitted the slope is −0.006 (n.s.): a positive slope is not established, nor a negative one (stage 4, omission floor)." |
| 137 (Across stages 2, was ~121) | "Removing a held-out tail is the cleanest of the three and gives DA a positive RPE slope on unrewarded trials (not detected on rewarded)." | "The three conventions bracket DA's unrewarded RPE slope: −0.24 raw, −0.01 with the tail fitted, +0.18 minus the tail at gain 1." |
