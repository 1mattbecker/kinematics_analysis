# Review fixes, rerun 1: what moved (2026-12-19)

Branch `remote/dane-r-review-fixes` (review group 1: C-1, G-1, F-1, F-3, M-1, SW-1, IMP-1 to IMP-5). Every stage and
paper panel was rerun into `scratch/dane/review_fixes/rerun1/` (`DANE_SCRATCH`; Iso cache read from the stored
`DANE_ISO_CACHE`) and compared table by table with the stored outputs. Table:
`docs/dane_reorg/compare_review_fixes_rerun1.csv` (tolerance 1e-9 absolute or relative; rows aligned on their key
columns). Tools and logs: `scratch/dane/review_fixes/{tools,rerun1/logs}/`.

Stored outputs: checksums of 16,568 files under `scratch/dane/` (md5 for 3,305 files in `reorg`, `m9`, `s4`, `s4b`,
`cache`, `iso_cache`, `paper_panels`, `r_iso_control`; size and mtime for the other 13,263) taken before and after the
reruns are identical (`scratch/dane/review_fixes/checksums_{before,after}.txt`, and again after the last stage 4 rerun and the base-code panel runs, `rerun1/checksums_final.txt`; `diff` empty).

Heavy nulls: every stage ran with its default settings, which are the stored runs' settings (`settings.json` equal
apart from the cache paths; `rev_n_shift_last` 0, `n_shifts` 100). No stored table comes from an on-request null, so
none lacks a counterpart for that reason.

## Counts by status (1,417 table comparisons)

| root | identical | changed | new | missing |
|---|---|---|---|---|
| `reorg` (stages) | 178 | 488 | 0 | 624 |
| `trial_table` (`s4/trial_table`) | 3 | 2 | 0 | 0 |
| `paper_panels` (stored copy) | 5 | 23 | 33 | 0 |
| `paper_panels_base_code` (base commit's panel code on the stored inputs) | 11 | 50 | 0 | 0 |

"new" = the five panels with no stored copy (joint 4, laterality 5, ne_partition 3, su_compare 13, switch 8); they
are compared under `paper_panels_base_code`. "missing" = development folders only (see "Not compared").

## Baselines

- Stages (`reorg/`): the stored outputs. They were written after the last code change that moves a number on
  `remote/dane-movement` (stage outputs 2026-12-16 to 12-17; later commits are docstrings, the S-1 guard and the
  ledger). Checked for stage 3: the new code with IMP-1 undone (`lagged_columns(fill=0.0)`) reproduces the stored
  `reverse_fairness_sessions` of 800886_2025-08-22 exactly.
- Paper panels: the stored `paper_panels/` is older than the panel code. `fig6c`, `fig6d` and `fig7c` were stored
  2026-12-14, before 8b92b55 (lick rate per 50 ms bin) and the 7c count column. The base commit's panel code
  (428f0d8) run on the stored inputs gives the panels' own baseline (`scratch/dane/review_fixes/tmp/panels_oldcode/`,
  root `paper_panels_base_code` in the CSV). Fig 6c's lick-rate change (unrewarded 0–2 s, +0.23 to +0.32 licks/s in
  every mouse) is entirely that staleness: base code = rerun 1 exactly, stored ≠ base code. Five panels (joint,
  laterality, ne_partition, su_compare, switch) have no stored copy and are compared with the base-code run only.

## What each fix removes (n before → after)

| Fix | Where | n before → after |
|---|---|---|
| F-1 (FIP gaps > 1 s missing) | m9 records | 808057_2025-09-17: 9,048 samples (2 DA channels); 809491_2025-10-20: 1,486; 818585_2026-02-04 is not in m9. Finite values of those sessions shift by up to 0.24 z and 0.09 z (z-score over the samples present) |
| F-1, M-1 | trial table `signals.parquet` | 117 values become NaN: 9 F-1 trials, 10 trials × 3 ME traces (M-1); only the 4 affected sessions change |
| M-1 (ME bins without video missing) | m9 records | 818580_2025-11-17: 2,990 bins (150 s) |
| IMP-1 (lags off the grid missing) | stage 3, iso_control, stage 4 kernels | 100 samples per session (60 for the effector design); stage 3 `n_samples_missing` = 100 except 9,148 / 1,586 / 3,090 in the three sessions above |
| IMP-1 | stage 4 `kernel_fits` | n − 1 in 50,760 of 58,800 fits (the session's first kept trial); n − 2 in 120, all in 809491_2025-10-20 (the first trial and the F-1 gap trial); unchanged in 7,920 (32 sessions whose first trial is far enough from the grid start) |
| IMP-1 | stage 4 kernel / methods set | 217,357 → 216,932 site-trial rows: 424 dropped site-trials, every one a session's FIRST kept trial (219 sessions), none a last trial, + 1 F-1 trial. Cause: the first go cue is 0.95 s after the grid start in all 258 records, and the cosine kernel needs 3.35 s of ME before it has a prediction, so the first trial's pre-cue baseline is all missing (corrected 2026-12-19 after the checker; the earlier text said first in 225 and last in 199 sessions) |
| IMP-1 / M-1 | stage 4 other sets | DA rows 167,780 → 167,779; no-response ME 7,598 → 7,588 trials; side-camera set 185,787 → 185,786 |
| IMP-4 | stage 6 last-outcome tail rows | 3 trials dropped (stored: 0 set to the outcome mean); 363,809 present |
| IMP-2 | stage 6 impulse rows | 443,160 → 443,142 (DA latNAcc 217,203 → 217,196; ME 124,644 → 124,635) |
| IMP-2 | stage 6 ME event kernels | 1,404 of 187,674 site-trials with an ME lag bin without samples removed |
| IMP-2 | stage 6 T10 C | 932 rows (472 trials, 249 sessions) with a movement lag bin without ME samples removed; C1 fit rows 246,221 → 245,289 |
| SW-1 | stage 4 supp switch rows | DA trials with a switch history 103,381 → 102,970; NE 43,950 → 43,776 (the 2nd–3rd responses of a session, whose history is unknown) |
| IMP-2 | stage 2 supp transients | detection per finite run: only 808057_2025-09-17 changes (NE large peaks +1,718) |
| IMP-2 | stage 5 trial coupling | one session (affected) changes; timing counts +1 to +34 trials |
| IMP-2 | panel ne_partition | NE trials 47,233 → 47,173 (site-trials 49,577 → 49,516) |
| C-1, G-1, F-3 | — | no number moves (code removal, a guard, cache keys) |

Every count table's changed rows are listed in `scratch/dane/review_fixes/rerun1/counts_diff.md`.

## Changes larger than the affected samples explain (investigated)

1. **Stage 3 covariance by band, 2–10 min band (Fig 3 supporting, not a paper panel).** Band r of the E+L residual
   changes by median 0.20 (max 0.95) in unaffected sessions; E+L+M median 0.16. 30 s–2 min band: median 0.03–0.04.
   Raw r is unchanged. Cause: IMP-1 removes the residuals' edge samples, 80 at the start and 20 at the end (ME lags
   −1…+4 s; corrected 2026-12-19, the earlier text said 50 at each edge), and the band filter (`sosfiltfilt` with its
   default padding) pivots on the single edge sample, so its start-up transient (1–3.5 z for minutes in the 2–10 min
   band, against a mid-session band SD of 0.07–0.3) changes with whichever sample is first (band-edge investigation,
   `scratch/dane/review_fixes/band_edges/`). My test on the raw DA and NE of 21 pair sessions trimmed 50 samples at
   each edge: the 2–10 min r moved by median 0.070 (max 0.43), the 30 s–2 min r by median 0.012; the NaN path equals
   trimming the same samples (2.8e-16). The measure is fragile to its edges, not a bug in the fix; group 2 replaces
   the estimator by a multitaper one (BAND-1). The per-session value
   is not stable: over the 106 pair sessions, old and new 2–10 min r agree only at r = 0.12 (E+L) and 0.23 (E+L+M)
   (30 s–2 min: 0.83 and 0.69; raw r: 1.0). Mouse-level test (`bands.csv`, 10 mice, Wilcoxon on mouse means):
   2–10 min E+L r −0.085 (p 0.010, 1/10 positive) → −0.071 (p 0.020, 1/10); E+L+M −0.090 (p 0.010, 1/10) →
   +0.014 (p 0.32, 8/10); 30 s–2 min E+L −0.033 (p 0.19, 3/10) → −0.032 (p 0.13, 2/10); E+L+M −0.014 (p 0.49,
   3/10) → +0.008 (p 0.32, 4/10). (`covariance_mice.csv` is per mouse: its p columns are one mouse's mean of its
   sessions' shift p, not a test across mice; four of those cross 0.05.)
2. **Stage 3 reverse fairness, NE degraded with noise (A-3 supporting).** "NE added to E+L" at reliability 0.1:
   0.009 (p 0.19, 6/10 mice) → 0.031 (p 0.002, 10/10); sessions with NE > DA 54 → 88 (0.2: 83 → 106). In-sample R²
   is unchanged (0.0450 vs 0.0451 in 800886_2025-08-22); the held-out R² of one edge fold carries the difference
   (test SSE 20,373 vs 16,662): the first fold in 800886_2025-08-22, the last fold in 820691_2026-01-12. The edge
   rows are the first 20 and the last 80 samples (lags −4…+1 s). The old zero-filled lag rows at either grid edge break the cancellation between the
   large, alternating lag weights that heavy noise produces, so the predictions on those rows were wild. The new
   value is the cleaner one; the stored low values for noisy NE were partly an artefact of zero-filling.
3. **Stage 4 methods (Fig 6e).** Every method's slope moves, including "covariates: none", because the methods are
   fitted on identical rows and that set lost each session's first kept trial in 219 sessions (above). Example: DA
   rpe_unrew, post, no covariates −0.119 (p 0.022) → −0.137 (p 0.005). Removing 0.2 % of the trials moves slopes by
   up to 0.02 because the first trial of a session has unusual values (start of the session, first RPE).
4. **Stage 4 fixed-kernel null (`kernel_null`).** In the first rerun the null was NaN for every shift (the linear
   window operator turned the missing edge samples into missing trial values). Fixed in 364f2f6 and 873352f (window
   means over samples present; the design refitted on the trials present). After the fix the null matches the stored one: the 2.5 / 97.5 % bounds move by at most 0.002, `mice_above_null95`
is unchanged in 17 of 18 rows (NE late rpe_unrew 7 → 6), and `p_two_sided` is unchanged (0.0198) except DA
rpe_rew 0–2 s, 0.218 → 0.099 (still above 0.05).

Everything else that changed outside the affected sessions is the IMP-1 edge rule (every stage 3 session table,
`iso_control` model sessions, stage 4 `kernel_fits`), SW-1 (`switch_history_fits`), the pooled p99 clip of T8's
ME (differences < 1e-5), animal-level rows with no session column, and `cue_trials` ME latency (≤ 2 ms in 562 trials,
IMP-5 smoothing without zero-fill). Session-level changes elsewhere stay inside the affected mice.

## Paper panels: headline numbers

Before = stored stages / base-code panels; after = rerun 1. "Crossing" = p moving across 0.05; mice = mice
positive of the mice in the test. Full row-level lists: `scratch/dane/review_fixes/rerun1/headlines.md` (regenerated
2026-12-19: count columns `n_pos`, `n_positive`, `mice_above*` are now flagged; `tools/crossings.py` takes the
checker's regex, 151 more count changes, 913 rows in `crossings.csv`).

| Fig | Headline (table) | Before → after | Sign / significance |
|---|---|---|---|
| 2d | DA–NE zero-lag r, mouse mean (`corr_summary`) | all 0.209 → 0.208; inside bouts 0.199 → 0.199; outside bouts 0.033 (p 0.28, 7/10, 95 of 127 pairs) → 0.032 (p 0.32, 7/10, 94 of 127) | none |
| 3b | variance parts (`variance_summary`) | means move by ≤ 0.003 (e.g. NE "ME added last vs null" 0.2422 → 0.2420) | none |
| 3c,e | fit sets (`kernel_fit_sets`, DA ITI ME + licks) | r2 fit cv 0.0529 (p 0.026) → 0.0541 (p 0.022); transfer 0.0101 (p 0.39) → 0.0107 (p 0.36) | none |
| 3d | recorded − predicted, mouse mean (`fig3d/tests`) | DA −2–0 s −0.040 (p 0.00043) → −0.041 (p 0.00061); DA rewarded 0–2 s 0.998 → 0.994; all 18 tests move ≤ 0.010 | none |
| 4b | outcome-aligned traces (`fig4b/tests`) | ≤ 0.0002 | none |
| 4c–f | `precue_state/headline` (417 numbers) | 270 move, all small (e.g. kick-scaling gain 0.02551 → 0.02549, p 0.00085 → 0.0012) | one mice count: DA pre-cue rpe_rew slope with tail + lags + elapsed −0.141 (3/15 positive, p 0.00085) → −0.141 (2/15, p 0.00061) |
| 5c | `ev_cv_summary`, `ev_kernels_per_mouse` | held-out R² ≤ 0.003; per-mouse ME-session kernels up to 0.017 (1,404 site-trials removed) | sign flips only in kernel values < 0.017 |
| 6c | licks, ME by RPE group | identical to the base code (the stored copy is stale, see Baselines) | none |
| 6d | NE recorded / predicted / remainder (`fig6d/tests`) | ≤ 0.0016 | none (one summary remainder flips near zero: 0.0023 → −0.0005) |
| 6e | RPE slopes under controls (`methods_summary`, rt + trial_frac) | DA rpe_unrew post, no covariates −0.119 (p 0.022, 4/15) → −0.137 (p 0.005, 4/15); NE rpe_unrew post, no covariates 0.089 (p 0.020, 8/9) → 0.080 (p 0.055, 7/9); NE rpe_rew change, kernel default 0.175 → 0.172 (p 0.008 both); DA rpe_unrew change, kernel default 0.358 → 0.340 (p 0.0001 both) | NE rpe_unrew post (no covariates) crosses 0.05; with trial_frac only, DA rpe_unrew post with ME post + pre + licks p 0.064 → 0.022; DA matched slope post rpe_unrew mice 3/15 → 1/15 (p 0.002 → 0.0001); DA unmatched change rpe_rew 0.013 → −0.004 (p 0.72 → 0.93) |
| 6e | fixed-kernel null (`kernel_null`) | see item 4 above | DA rpe_rew 0–2 s p 0.218 → 0.099 |
| 6e | `methods_summary`, mice-positive counts (`n_pos`) | 17 rows change by one mouse, e.g. DA unmatched slope post rpe_unrew 2/15 → 1/15 (p 0.0006 → 0.0003); DA kernel default change rpe_rew mean 0.0001 → −0.016 (p 0.93 → 0.85) and covariates none (trial_frac) 0.0107 → −0.0049 (p 0.72 → 0.89): sign flips of n.s. near-zero slopes | none crosses 0.05 except the NE row above |
| 6f | slope by time (`lag_clusters`, `lag_summary`) | 76 of 306 cluster rows move; the NE clusters are identical; `lag_summary`: 2,756 of 9,696 rows move, 6 change mice positive by one | no cluster crosses 0.05 |
| 7c | pre-cue level vs prediction (`fig7c/tests`) | ≤ 0.00024 | none (summary means flip only below 0.011) |
| 7d | RPE slope post / post − prediction / change (`s5_tc_summary`) | means ≤ 0.0005, p ≤ 0.059 | no p crosses 0.05; one mice-positive count moves by 1 |
| 7e | omission floor (`floor/tests`) | DA tail quintile 4 − 0, response − before −0.304 → −0.303 | mice positive 0/15 → 1/15, p 6.1e-5 → 1.2e-4 |
| S | laterality, Su comparison, switch, joint, NE partition (tests) | ≤ 0.047 in p, ≤ 0.04 in values | no p crosses 0.05 |

Other tests across mice with a crossing (not paper panels): stage 3 `bands` (item 1: E+L+M 2–10 min) and
`reverse_fairness` (item 2), `sensitivity` (2 p: 0.055 → 0.039, 0.068 → 0.048); stage 4 `kernel_summary` (10 p, all
variants of the kernel residual), `switch_history_summary` (5 p, SW-1); stage 6 supp T10 C (`t10_c_summary` 8 p,
`t10_c_weights` 6 p; 932 rows removed); `iso_control` 2 p; `signals_overview` `nomove_sens_numbers` 1 p
(0.055 → 0.048). Most are one step of an exact Wilcoxon p with 9–15 mice.

Per-mouse rows (one mouse's own shift p, not a test across mice) with a crossing: `covariance_mice` (4, item 1);
stage 2 `corr_animals` (mouse 808057, an F-1 mouse, DA–ME in bouts, p_peak 0.052 → 0.049) and `signal_movement_animals` (the same
mouse, DA whisker pad in bouts, p_peak 0.050 → 0.040). The crossings in per-session and per-fit tables (`*_sessions`,
`*_fits`, `*_mouse`) are listed in `scratch/dane/review_fixes/rerun1/crossings.csv` and are not tests across mice.

## Not compared

624 stored tables have no rerun counterpart, all in development or equivalence folders that no stage writes
(`precue_state/equiv` 281, `signal_relations/equiv` 103, `signals_overview_dev` 79, `equiv_outcome_live` 102,
`encoding_model_test` 28, `fix36_test` 14, `equiv_outcome_supp_live` 11, `signals_overview/equiv` 5,
`signals_overview/contexts` 1, a 2026-12-13 dev table).

## Alternative explanations

- Panel changes could come from code commits between the stored panel run and the base commit rather than from the
  fixes; the base-code baseline separates the two (only 6c, 6d counts and 7c counts are stale).
- The slow-band and fairness shifts could hide a real bug in the masked fits; against that, the NaN path equals
  trimming exactly, and the old rule reproduces the stored table exactly.
- Wilcoxon p values with 9–15 mice move in steps (e.g. 0.048 ↔ 0.055 at n = 15); most crossings are one step.
