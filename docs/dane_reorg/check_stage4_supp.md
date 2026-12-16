# Independent check: stage 4 supporting sections I-3 (traces by RPE group) and I-4 (omission floor)

Branch checked: `remote/dane-r-stage4-supp` at f65ba06. Checker branch: `remote/dane-r-check-stage4-supp`.
Own code: `docs/dane_reorg/check_stage4_supp_*.py` (inputs: the asset, stage 6's stored `s5_rows.parquet`, the S-4 table;
none of the builder's section functions except `rpe_group`, which check 8 tests). Scratch: `scratch/dane/r_check_stage4_supp/`.
Per-trial traces were cut from the asset by `check_stage4_supp_extract.py` (z and dF/F, 0-2 s after the outcome, cut at
the next go cue, 20 Hz, all 251 DA / 105 NE sessions).

Rows: DA + NE 217,357 -> `s5_ok` 214,747 (2,610 dropped = 2,013 DA + 597 NE, as in the document). DA 165,767 rows (15 mice, 24 sites,
251 sessions; unrewarded 87,282, rewarded 78,485); NE 48,980 (9 mice, 10 sites, 105 sessions; 25,716 / 23,264); ME 110,461 (58,466 /
51,995). No row lacks a post-outcome sample or a level before / tail / pre-cue level (0 dropped).

## Verdict per check

| # | Check | Verdict |
|---|---|---|
| 1 | F1 on all mice, bin means and trial level | PASS, with a CONCERN on wording (the minimum follows the tail weakly but not at zero) |
| 2 | Is the minimum a biased statistic (simulation) | PASS: an additive dip gives slope 0.78 |
| 3 | z-score / dF/F artefact; percentile; brightness | PASS for dF/F; CONCERN on "same level from any baseline" and on session SD |
| 4 | F2 attenuation: reliability, fixed slopes, pre-cue in place of tail | CONCERN: the +0.177 is the top of the range; best estimate about 0 |
| 5 | RPE dependence of the dip, no baseline | PASS with qualification (a small depth effect appears once the tail is held) |
| 6 | NE and ME controls for F2 | PASS (all numbers reproduce) |
| 7 | F4 gap table | PASS (reproduced to the third decimal; the stated rule for cells is imprecise) |
| 8 | I-3 equivalence, rpe_group, changed numbers | PASS on numbers; FAIL on one stated cause (the "20 rows, RPE exactly -1") |
| 9 | Document vs tables, caveats, code rules | PASS on 47 numbers; five text fixes required; code rules met |
| 10 | Wording changes for stage 6 and the README | see the last section |

## 1. F1 from scratch (`check_stage4_supp_c1.py`, `_c1_slopes.csv`)

Per-trial DA minimum 0-2 s after the outcome (cut at the next go cue) and mean 0.7-1.2 s, quintiles of the held-out tail (`tail_win`)
within mouse x outcome. 15 mice, 251 sessions, 380 site x session fits with >= 20 trials per outcome. Slopes on the tail:

| unrewarded DA | builder's way (session -> site -> mouse bin means) | trial-pooled bin means per mouse | trial-level regression within site x session (+ trial_frac) |
|---|---|---|---|
| level before (-0.2-0 s) | 0.789 (15/15) | 0.819 | 0.793 (15/15) |
| minimum | **+0.071** (9/15, p 0.12; vs 1 p 6e-5) | -0.007 (8/15, p 0.76) | **+0.104** (11/15, p 0.035) |
| dip mean | +0.106 (11/15, p 0.19) | -0.000 | +0.161 (11/15, p 0.022) |
| mean 0-2 s | +0.516 | +0.394 | +0.561 |

| rewarded DA | builder's way | trial-pooled bins | trial-level |
|---|---|---|---|
| level before | 0.460 | 0.448 | 0.411 |
| maximum (peak) | **+1.245** (13/15; vs 1 p 0.23) | 0.702 (12/15; vs 1 p 0.36) | 1.200 (14/15; vs 1 p 0.45) |
| mean 0-2 s | +1.004 (14/15; vs 1 p 0.93) | 0.801 (vs 1 p 0.33) | 0.975 (vs 1 p 0.72) |
| dip mean 0.7-1.2 s | 0.842 (vs 1 p 0.72) | 0.731 | 0.819 |

The builder's numbers (F1) reproduce exactly (+0.07 9/15 p 0.12; +0.11; peak +1.24; mean +1.00). Quintile means (mouse mean of session
means): tail -0.223 ... +0.217, level before 0.616 ... 0.960, minimum -0.875, -0.892, -0.894, -0.881, -0.835.
Where it holds: a trial-level regression within site x session gives the minimum +0.10 (p 0.035 against 0) against the 0.79 expected
from the level before (p < 1e-4). So "the minimum follows the tail at about 0.1, an eighth of the additive prediction", not "at 0".
The rewarded peak is a control with a wide error: its point estimate is 0.70 to 1.24 depending on how the bins are pooled, not different
from 1 in any of them. Alternative explanation: the tail estimates carry-over at the outcome + 1 s centre; if the minimum is set by a
process that does not see that carry-over (a ceiling on how fast DA release can fall), the data look like this too (that is the floor claim).

## 2. Is the minimum a biased statistic? (`check_stage4_supp_c2.py`, `_c2b.py`, `_c2_sim.csv`)

Simulation on DA rewarded trials (78,485 rows, no dip): each trial plus the per-mouse mean (unrewarded - rewarded) trace (mean over
mice: -0.05 at 0 s, -2.58 at 0.5 s, -1.41 at 1 s, -0.72 at 1.5 s, -0.54 at 1.95 s), then the same procedure.

| trace | minimum slope on tail, bins | minimum, trial-level | dip mean, bins / trial |
|---|---|---|---|
| real unrewarded | 0.071 | 0.104 | 0.106 / 0.161 |
| **SIM A: rewarded + fixed additive dip** | **0.783** (13/15 > 0, p 1e-4) | **0.742** | 0.842 / 0.819 |
| real rewarded (no dip) | 0.588 | 0.603 | 0.842 / 0.819 |
| SIM B: real unrewarded + 0.79 x tail (translation) | 0.861 | 0.894 | 0.896 / 0.951 |
| SIM C: A clipped at the real mean minimum (-0.90) | 0.207 | 0.205 | 0.564 / 0.542 |

The tail slope of the simulated trace itself at 0.7-1.2 s is 0.82, so the additive prediction is about 0.8 and the procedure returns 0.74-0.78:
the minimum does not hide an additive tail dependence (it is translation-equivariant: SIM B returns 0.86 = 0.07 + 0.79 exactly), and it
does see a clipped floor (SIM C, 0.21). The recovered slope for an additive dip is **0.78 (bins) / 0.74 (trial level)**, against 0.07 / 0.10
in the data. PASS. Note: the rewarded traces add much more trial variance than a real omission (SD of the trace at 1.2 s 0.95 against 0.39),
which does not bias a slope.

Variance (F3, same file `_c2b.py` and `_c3b.py`): within-session SD of the minimum is 0.162, 0.166, 0.170, 0.177, 0.201 over the tail
quintiles (builder 0.16-0.20, reproduced); level before 0.840-1.017; rewarded peak 1.48-1.71; time of the minimum 1.21-1.23 s in every
quintile. But the unrewarded trace at fixed lags 0.75-1.9 s already has an SD of only 0.37-0.44, and the dip-window mean 0.34. So the
minimum is about 2 times less variable than a sample of the same trace, and 5 times less than the level before only because the level
before is a different, slow signal. F3 holds as stated for the numbers; "about a fifth of its starting level" should not be read as a
property of the minimum alone.

## 3. z-score or dF/F artefact? (`check_stage4_supp_c3.py`, `_c3_pct_per_mouse.csv`)

(a) dF/F, no z-scoring (asset `data`; z = (dF/F - mean)/SD recovered to 4e-5). Within site x session (380 fits), slopes on the tail in dF/F
per unit of tail: level before 0.114, minimum 0.013 (11/15 > 0, p 0.035): ratio 0.12 (per-session median 0.10); pooled bins in dF/F
across sessions with no z at all: minimum -0.001, level 0.134, ratio -0.01. So the result is the same in dF/F. PASS.

Percentile of each omission minimum in the session's own distribution of that signal (all samples of the session; identical in z and dF/F):

| tail quintile | 0 | 1 | 2 | 3 | 4 |
|---|---|---|---|---|---|
| mean over mice of the mean percentile | 8.1 | 7.5 | 7.4 | 8.3 | **11.0** |

Median over all 87,282 omission trials: 3.9th percentile. 20% of omission minima lie below the session's own 1st percentile, 57% below the
5th, 75% below the 10th (z at p1 -1.04, at p5 -0.87; the mean minimum is -0.87). Per mouse the percentile spans 2.6 to 28 (mouse 808057:
17-28); in the top tail quintile it rises in most mice (800886 7 -> 13, 809487 6 -> 17, 818586 7 -> 10.5). Rewarded trials: median 33.7th.
So the omission trough sits at the session's lowest few per cent in every bin (a floor of the measurement or of release looks like this), but
"1st-5th percentile in every bin" is too tight: mean 7.4-11, and the top quintile is shallower. The rise in the top quintile is the small
positive slope already seen.

(b) Brightness and SD, across 380 site-sessions (unrewarded mean minimum): vs session mean dF/F rho -0.20 (z; p 1e-4) and -0.12 (dF/F)
across sessions, but within mouse +0.03 and -0.01 (n.s.): a between-mouse difference, not a brightness effect. vs session SD: within mouse
rho +0.26 (z minimum, p 3e-7), +0.10 (dF/F minimum, p 0.04): sessions with a larger SD have a shallower z-minimum, as for a trough of fixed
dF/F depth (a fixed amount of release, not a fixed z). SD of the minimum across sessions: 0.19 z, 0.020 dF/F (against a spread of 0.050 in
session mean dF/F and a mean session SD of 0.14 dF/F). CONCERN (mild): the floor is not a fixed z across sessions; it moves with the
session's SD. This favours a depth set in dF/F (sensor or release), not a z-scoring effect.

## 4. F2 attenuation (`check_stage4_supp_c4a.py`, `_c4a2.py`, `_c4b.py`; csv `_c4a_reliability`, `_c4a2_disattenuated`, `_c4b_fixed_k`)

(a) Split-half reliability. I re-implemented stage 6's impulse model for DA (events R/U/N from `df_trials`, 16 knots, per site x session
demeaning, trend, ridge lsq, 5 folds by session with `default_rng(0)`). My held-out tail at outcome + 1 s reproduces the stored `tail_win`
to 1.7e-16 on all 165,767 DA rows (r = 1.0). Then the training sessions of each fold were split at random into two disjoint halves (3
splits), a kernel was fitted on each and both predicted the held-out sessions:

| reliability of the tail | half vs half r | Spearman-Brown to full length |
|---|---|---|
| within site x session (what the RPE slope uses) | 0.877 (0.71-0.95 over mice) | **0.932** (0.81-0.97) |
| raw (includes between-session differences) | 0.679 (0.37-0.89) | 0.797 (0.54-0.94) |

Errors-in-variables correction (pooled fixed-effects fit per mouse; tail within-variance reduced by 1 - reliability; reliability per mouse):

| DA unrewarded | uncorrected pooled FE | disattenuated at measured reliability (mean 0.93) | at 0.8 | at 0.7 |
|---|---|---|---|---|
| RPE slope | -0.015 (7/15, p 0.56) | **+0.022** (7/15, p 0.93) | +0.178 (11/15, p 0.015) | unstable (-0.43) |
| tail slope | 0.486 | 0.568 (vs 1 p 2e-4) | 0.892 | n/a |

DA rewarded: -0.175 -> -0.134 (5/15, p 0.07) at the measured reliability; +0.057 at 0.8. Conclusion: estimation noise of the kernel
costs about 7% of the tail's within-session variance, so the fitted slope of 0.56 becomes 0.57-0.60. This bounds the noise of fitting the kernel,
not a wrong model of what carries over at 1 s (the kernel is fitted on the pre-cue level; whether the same kernel describes the level at the
outcome + 1 s is the open point). The RPE slope is steeply sensitive to the tail's gain (collinearity of RPE and tail): +0.42 per unit k.

(b) The RPE slope of the post-outcome level (0-2 s) with the tail subtracted at a FIXED slope k, per site x session (380 fits), session ->
site -> mouse; mean (mice > 0 of 15, p):

| k | 0 (raw) | 0.25 | 0.5 | 0.56 (fitted) | 0.79 | 1.0 (stage 6) |
|---|---|---|---|---|---|---|
| DA unrewarded, tail | -0.240 (1, 1e-4) | -0.136 (4, 0.004) | -0.032 (6, 0.42) | -0.007 (7, 0.72) | +0.089 (12, 0.018) | +0.177 (13, 4e-4) |
| DA rewarded, tail | -0.533 (1) | -0.433 (3) | -0.334 (4, 0.007) | -0.310 (5, 0.008) | -0.218 (5, 0.064) | -0.135 (5, 0.33) |
| NE unrewarded, tail (9 mice) | +0.098 (8) | +0.116 | +0.134 | +0.138 | +0.154 | +0.170 (8, 0.012) |
| NE rewarded, tail | +0.277 (9) | +0.293 | +0.309 | +0.313 | +0.328 | +0.342 (9) |
| ME unrewarded, tail | +0.001 | +0.039 | +0.078 | +0.087 | +0.123 (13, 0.010) | +0.155 (13, 0.003) |

The slope crosses zero at k = 0.60 (median over mice; range -0.17 to 1.07; 13 of 15 mice cross below 1).

(c) The measured pre-cue level in place of the tail (DA unrewarded; start `pre`):

| k | 0 | 0.25 | 0.5 | 0.64 (additive: slope of the level before on pre-cue) | 0.79 | 1.0 | covariate (fitted slope) |
|---|---|---|---|---|---|---|---|
| RPE slope | -0.240 | -0.111 (4, 0.015) | +0.019 (8, 0.76) | about +0.10 | +0.169 (13) | +0.278 (15/15) | **-0.130** (2/15, p 0.002; fitted pre slope 0.179) |

The window mean follows the pre-cue level at 0.22 (bins; check 1 table in the builder's document) and the tail at 0.52; both are far from 1.

**Range the data support for DA's unrewarded RPE slope.** Bounds: -0.24 (no starting level removed) to +0.18 (the tail removed at gain 1).
The post level follows the tail at 0.52-0.56 (fitted), 0.57-0.60 after disattenuation for kernel noise, and the minimum at 0.1; at
those gains the slope is -0.03 to +0.02. With the measured pre-cue level as the covariate it is -0.13. The best estimate is **about 0
(-0.01 fitted; +0.02 disattenuated)**, a plausible range -0.13 to +0.09 (k up to the additive 0.79), and +0.18 only if the post window
followed the tail at slope 1, which the data reject (p 1e-4). A positive DA RPE slope after omissions is therefore not established; nor is a
negative one once the tail is allowed to act.

## 5. RPE dependence of the dip without any baseline (`check_stage4_supp_c5.py`, `_c5_rpe_dependence.csv`)

DA unrewarded (87,282 rows; 251 sessions; 380 site x session fits, trial_frac; Q_chosen 5th-95th percentile 0-0.86): slope on RPE (= -Q),
session -> site -> mouse, Wilcoxon over 15 mice:

| measure | raw | + tail | + pre-cue |
|---|---|---|---|
| minimum | -0.016 (8/15, p 0.93) | +0.081 (13/15, p 0.001) | +0.040 (13/15, p 0.03) |
| dip mean 0.7-1.2 s | -0.016 (p 0.98) | +0.142 (13/15, p 0.002) | +0.059 (10/15, p 0.048) |
| time of the minimum | -0.002 (p 0.93) | -0.005 (p 0.89) | +0.005 (p 0.68) |
| time below 0 z | +0.169 (14/15, p 3e-4) | +0.003 (p 0.85) | +0.097 (14/15, p 0.002) |
| width below half depth | +0.024 (p 0.42) | -0.006 (p 1.0) | +0.083 (p 0.013) |
| depth (minimum - level before) | +0.204 (p 0.048) | +0.015 (p 0.80) | -0.045 (p 0.60) |
| maximum (first 2 s), for contrast | -1.03 (0/15, p 1e-4) | -0.51 (p 2e-4) | -0.78 |

Confirmed: raw, the minimum, its time and its width have no RPE dependence. Once the tail is held, the minimum and the dip mean are slightly
**deeper after higher Q** (0.081 per unit Q: 0.039 z across a 0.48 Q difference; dip mean 0.14 per unit: 0.068 z); the builder's -0.022
(minimum) and -0.032 (dip) are the same sign, smaller because terciles were averaged. These are 4-8% of the omission response (about 0.9 z)
and 13/15 mice. Time and width are flat in the tail-controlled form; time below 0 z follows the level (raw), not RPE once the tail is held.
Compare the rewarded peak, which falls 1.03 per unit of RPE raw. NE minimum on RPE +0.13 (p 0.02) raw, i.e. NE's trough does track RPE.
So "expectation does not appear in the dip's depth beyond 0.02 z" should read "beyond 0.04-0.07 z across the Q range, deeper after higher
Q once the tail is held".

## 6. NE and ME (`check_stage4_supp_c4b.py`)

All reproduce, including those the builder reported only in the covariate file: DA unrewarded A -0.240 / B +0.177 / C -0.006 (7/15, p 0.68),
fitted tail slope 0.556; DA rewarded -0.533 / -0.135 / -0.198 (p 0.018), tail 0.786 (vs 1 p 0.23); NE unrewarded +0.098 / +0.170 / **+0.127**
(8/9, p 0.020), tail 0.551; NE rewarded +0.277 / +0.342 / **+0.290** (9/9, p 0.004), tail 0.375; ME unrewarded +0.001 / +0.155 / **+0.061**
(10/15, p 0.15), tail 0.293; ME rewarded +0.047 / +0.195 / +0.056 (11/15, p 0.064), tail 0.091. Rows: DA 165,767, NE 48,980, ME 110,461
(`s5_ok` and finite). PASS. Note the NE and ME fitted tail slopes (0.55, 0.38, 0.29, 0.09) are also far below 1, so "tail subtracted at
gain 1" over-corrects ME and NE too; NE's positive slopes survive every k.

## 7. F4 gap groups (`check_stage4_supp_c7.py`)

Gap = go cue - outcome of the most recent earlier earned reward (S-4 table `rewarded`; auto water not a reward); DA rows 165,767 -> 156 with no
earlier earned reward (0 longer than 600 s) -> 165,611 in four groups (unrewarded 20,012 / 30,023 / 21,566 / 15,564; rewarded 24,848 / 31,424 /
15,436 / 6,738). Mean of 15 mice; the 30-trial rule per mouse x group, session -> site -> mouse:

| DA unrewarded | 4.5-8.5 s | 8.5-21 | 21-44 | 44-600 | longest - shortest |
|---|---|---|---|---|---|
| dip 0.7-1.2 s | -0.524 | -0.606 | -0.621 | -0.565 | -0.042 (6/15, p 0.28) |
| level -0.2-0 s | 0.933 | 0.745 | 0.702 | 0.604 | -0.328 (1/15, p 2e-4) |
| dip minus tail | | | | | +0.326 (15/15, p 6e-5) |
| rewarded dip | 1.194 | 0.948 | 0.844 | 0.825 | -0.370 (4/15, p 0.018); minus tail +0.020 (p 0.89) |

Identical to F4. PASS. Two details: the "cells >= 30 trials" rule of the document is per mouse x group (summed trials), not per site x
session cell; with a 30-trial minimum on site x session cells the means shift (dip -0.554 / -0.608 / -0.622 / -0.541, level 0.937 -> 0.539,
longest - shortest dip +0.012) with the same conclusion. Stage 6's stored `s_lastR` differs from this gap by up to 287 s (a different
definition of "reward"); not used here. The rewarded dip minus tail is flat (+0.02), i.e. the rewarded response follows the tail at about
slope 1 and the omission dip does not: the contrast is internally consistent.

## 8. I-3 equivalence (`check_stage4_supp_c8.py`, `_equiv_rerun.csv`)

- `equiv_stage4_wip.py` rerun to my folder (comparison of the builder's stored outputs; CSV written to scratch, not over the builder's):
  181 rows = 158 comparisons (max abs difference 3.1e-15, 0 NaN mismatches, 0 rows on one side only) + 23 `DELIBERATE` rows. Same as the committed CSV.
- Stage 4 rerun vs `reorg/outcome_coding`: my own comparison of all 43 tables (csv and parquet) for shape, columns, every numeric column (max
  abs difference exactly 0, NaN pattern identical) and string columns: 43 of 43 identical. The rerun also has `methods_mouse.csv` (new, expected).
- `rpe_group` (outcome first) is the single rule in stage 4: all of `rachel_psth`, `rpe_panels` go through `group_rows`; the legacy cut is
  `Settings(rpe_grouping="legacy_rpe_cut")`. My own cut (unrewarded thirds of RPE in [-1, 0], rewarded in [0, 1], right-closed, lowest included)
  agrees with the new rule everywhere and with the legacy rule except 2,083 rows (1,565 DA, 518 NE), all unrewarded with RPE in [-2.2e-16, 0],
  all moving legacy group 3 -> new group 2. The legacy edge at 0 is -2.2e-16. Other rules remain outside stage 4: `analysis/psth_by_subject_and_group.py`
  (Rachel's stored `RPE-binned3`, upstream-owned) and `analysis/task_responses.py` (`by_rpe_group`): "single rule" holds for stage 4 only.
- **Wrong cause in the document**: "The legacy cut also drops 20 DA site-trial rows (RPE exactly -1)" (stage 4 document, I-3 section, line 455) and
  the `rpe_group` docstring ("leaves out unrewarded trials with RPE exactly -1"). The legacy run's own counts show 0 rows lost at the grouping
  step; the minimum unrewarded RPE is -0.99999999997548 and no row has RPE == -1. The 20 is the difference in the >= 5-trial cell rule's drops
  (88 DA rows legacy vs 68 new).
- Changed numbers: 7c DA rewarded 5 - 3 pre-cue / tail: **-0.353 / -0.313** (outcome first) vs **-0.327 / -0.287** (legacy), 0/15, p 6e-5: reproduced
  from `s5_rows` with my cut, as are NE (-0.049 / -0.065 vs -0.042 / -0.063) and the unrewarded contrasts (-0.379 vs -0.382). 6c rewarded lick contrast
  -0.435 (0/9, p 0.004) vs -0.175 (2/9, p 0.25): the stored tables say so; my check with trial licks 0-2 s on NE sites gives the same pattern
  (-0.906, 0/9, p 0.004 vs -0.375, 2/9, p 0.25) (the lick-rate trace itself was not recomputed). The direction is right: legacy group 3
  absorbs omissions with Q = 0 (no licks), shrinking the rewarded contrast.

## 9. Document against tables; caveats; code rules

Numbers spot-checked against `floor_tests.csv`, `rachel_offset.csv`, `p7c_tests.csv`, `rpe_counts.csv` and my own recomputation (47 in all):
DA minimum on level before +0.03 (13/15, p 0.004), on tail +0.07 (9/15, p 0.12; vs 0.79 p 3e-4), on pre-cue +0.07 (14/15, p 8e-4; vs 0.64 p 6e-5);
dip mean +0.05 / +0.11 / +0.09 with their counts; mean 0-2 s +0.10 / +0.52 (vs 0.79 p 0.073) / +0.22; rewarded peak +0.31 / +1.24 (p 0.23) / +0.82 (p 0.19);
rewarded mean +0.17 / +1.00 (p 0.93) / +0.53 (vs 0.58 p 0.56); NE unrewarded +0.17 / +0.13, +0.34 / +0.44 (vs 0.32 p 0.82, 0.91), +0.17 / +0.20; NE rewarded
+0.15 / +0.14, +0.14 / +0.12 (4/9, 6/9), +0.19 / +0.19; ME +0.12, +0.27 (12/15, p 0.01), +0.13; additive predictions 0.79 and 0.64; quintile
levels and minima; SD ranges (0.16-0.20, 0.84-1.02, 1.48-1.71); time of minimum 1.21 s; rachel offsets (+0.353 15/15, +0.472, +0.232 p 0.064, +0.300 p 0.001,
+0.374; old +0.327, +0.379, +0.094 p 0.64, ...); row counts (167,780 / 49,577 / 111,805; 2,013 / 597 / 1,344 dropped by `s5_ok`; 156 and 31 in the gap
view; DA group 2 47,131 -> 48,696). All agree.

Fixes needed in the text:
1. "the legacy cut also drops 20 DA rows (RPE exactly -1)": wrong (check 8). Replace by "the >= 5-trial cell rule drops 88 DA rows under the
   legacy cut and 68 under the new one"; same in the `rpe_group` docstring.
2. Table note "every slope differs from 1 at p <= 0.004 except the bold rewarded DA cells, the DA rewarded mean on the tail and the DA rewarded peak
   on the pre-cue level" is not true as written: DA rewarded dip mean on the tail p 0.72, DA unrewarded peak on pre-cue 0.0043, DA rewarded dip mean on
   pre-cue 0.0054, level-before slopes 0.04-0.08. List the exceptions from `floor_tests.csv` or say "p < 0.01 except ...".
3. "The minimum is about 5 times less variable than its starting level": add that the unrewarded trace at fixed lags 0.75-1.9 s has an SD of
   0.37-0.44 (about 2 times the minimum's), so most of the contrast is the slow level before, not the minimum.
4. "expectation does not appear in the dip's depth (beyond 0.02 z)": replace by the tail-controlled regression: 0.039 z (minimum) to 0.068 z (dip mean)
   across Q 0-0.48, 13/15 mice, deeper after higher Q (raw: none).
5. Gap section: "cells >= 30 trials" is per mouse x group; and the two statements "does not follow the tail" / "same level from any starting level" must carry
   the 0.07-0.16 slope: trial-level within-session, minimum +0.10 (p 0.035), dip +0.16 (p 0.022).
Also add one "What else" line to the first floor bullet (the tail is a pre-cue-fitted kernel evaluated at the outcome + 1 s, not a measured
carry-over).

Floor caveat present and right (biological vs sensor floor not separable; Iso not a valid control for dLight under Matt's premise). The new
sections give n at every step (`rpe_counts.csv`, 0 dropped where stated), the choices list covers the floor, the gap view and the covariate
check. Not verified: the Choices statement that "with RT or movement terms the numbers would move a little, not the sign" (no RT or movement terms
were run in the covariate check).

Code rules: `outcome_coding_supp.py` (1,991 lines) and `shared/stage4_trials.py` import only `shared/*` and external libraries (numpy, pandas,
scipy, sklearn, threadpoolctl, matplotlib); `Settings` is a frozen dataclass; `run` returns tables, plotting separate, `main` writes. Panels 6c, 6d, 7c read
only stored tables (`common.supp_table`); `panel_floor.py` still computes (reads `s5_rows`, writes its own tables), duplicating `omission_floor`:
convert it or retire it in I-5. Nothing I found writes under `scratch/dane/reorg/` (no file there is newer than the builder's branch point; the
builder's outputs are in `scratch/dane/r_stage4_supp/`); the module defaults point to `reorg` as for every stage. Small hard-coded choices outside
`Settings`: half depth = 0.5, the (-0.2, 0) level window and `gap_tail_col="tail_win"` in `run_rpe`, `LEGACY_EDGES`, `P6D_PICK`.

## 10. Proposed wording for stage 6 and the README

I was not given the builder's exact replacement sentences, only the places. The current text and my verdict, with my own wording:

- **Stage 6, "Answer in brief" 3 / the table near line 203 / lines 238-242 / 254**, and **README lines 106-108 and 121** currently say that with the tail removed
  DA's unrewarded RPE slope is positive (+0.17, 13/15), "the cleanest of the three conventions", "report post minus tail". Supported by my checks: that
  the +0.17 assumes the post level follows the tail at slope 1; it is the end of the range. Too strong: any wording that says the sign is positive, or
  that the positive slope is an artefact of over-subtraction (that would claim the true value is 0 or negative; the data give -0.13 to +0.09).
  Too strong too: "the omission dip reaches the same level from any starting level" (the minimum follows at 0.07-0.16, 8-20% of additivity; the
  mean over 0-2 s follows at 0.52; the dip window 0.11-0.16). Too weak: nothing that says the tail's gain on the post level is below 1 for NE and ME as well
  (fitted 0.55, 0.38, 0.29, 0.09).
- Stage 6 answer 3 / table: "Removing the tail at gain 1 gives +0.17 (13/15) for DA unrewarded; with the tail's gain fitted (0.56, vs 1 p 1e-4)
  it is -0.01 (7/15, n.s.), with the gain corrected for kernel noise (reliability 0.93) +0.02, and with the pre-cue level as a covariate -0.13. DA's
  unrewarded RPE slope after the tail is removed is therefore between -0.13 and +0.09 and not distinguishable from 0; +0.18 is the upper bound."
- Stage 6 lines 238-242 (ME and NE): "ME: +0.16 at gain 1, +0.06 (n.s.) with the tail fitted; NE: +0.17 / +0.13 (8/9, p 0.02), unchanged in sign at every
  gain between 0 and 1."
- Stage 6 line 254 (Advice): replace "use post - tail" by "use the tail as a covariate with a fitted slope, and report the slope for k between 0 and 1
  beside it; do not describe post - tail as the cleanest convention."
- README line 121 ("cleanest of the three"): delete "cleanest"; write "post minus the tail assumes the response follows the tail at gain 1; DA's does
  not (0.52-0.56), so the three conventions bracket the answer (-0.24 raw, +0.18 minus the tail, -0.01 with the tail fitted) and the sign of DA's
  unrewarded slope is not established."
- README lines 106-108: "With the tail removed from the post-outcome level DA's unrewarded RPE slope is +0.17 only if the response follows the tail
  at gain 1; fitted, it is -0.006 (7/15, n.s.). The negative raw slope (-0.25) is largely the tail (it reaches -0.03 to +0.02 at the gains the data support)."
- Floor sentence for the README stage 4 bullet: "The DA omission minimum follows the held-out tail at +0.07 to +0.10 (against 0.79-0.82 for an additive dip, which
  the same procedure recovers in a simulation: 0.78); the rewarded peak follows at 1.2 (not different from 1). The data do not separate a biological floor from a
  sensor floor."

## Required fixes (summary)

1. Correct the "20 rows, RPE exactly -1" statement (document and docstring).
2. Reword the "p <= 0.004 except" note, the "5 times" variance sentence, the "beyond 0.02 z" sentence, the gap cell rule (section 9).
3. Say "follows at 0.07-0.16, an eighth of additive" instead of "does not follow" / "same level from any starting level"; give the trial-level result.
4. Present the RPE-slope range (-0.13 to +0.09, best about 0; +0.18 upper bound) in stage 4 and stage 6, with the fixed-k table, and apply the wording above.
5. Convert or retire `panel_floor.py` (still computes the same section).
6. Add the "What else" line to the first floor result (tail = pre-cue kernel at outcome + 1 s).

## Could not verify

- The builder's exact proposed wording (not in the repository or in the task text); verdicts above are on the current text and the claims in the task.
- The 6c lick-rate trace contrast itself (checked with trial licks, same pattern) and the 6d numbers; Rachel's-pipeline equivalence (`rachel_3ch`) not rerun.
- Whether the pre-cue-fitted kernel describes the carry-over at the outcome + 1 s window: no independent measure of the post-outcome carry-over exists here.
- A biological vs sensor floor (not separable with these data; Iso not valid for dLight per Matt).
