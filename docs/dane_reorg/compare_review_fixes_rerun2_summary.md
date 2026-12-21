# Review fixes, rerun 2: what moved (2026-12-19)

> **Rerun 3 (2026-12-21):** Fig 6e option (iii), Decision 1 (Fig 2d), Decision 3 and the slow band are in
> `compare_review_fixes_rerun3_summary.md` (panel table `panel_table_rerun3.md`).

Branch `remote/dane-r-review-fixes`. Rerun 2 covers review group 2 (H-1, TM-1, L-1, P-1, P-2 stage 1, T-2,
FIG3-1), the group-1 checker follow-ups (IMP-7, the window coverage rule CHK-3, NaN-safe p values, the iso cache
check, F-3 key checks), BAND-1, CHK-5 and checker 2's items CHK2-1 to CHK2-11. Every stage and paper panel was rerun
into `scratch/dane/review_fixes/rerun2/` (`DANE_SCRATCH`; the Iso cache read from the stored `DANE_ISO_CACHE`). The
outputs were compared table by table with rerun 1 and with the stored outputs. Comparison table:
`docs/dane_reorg/compare_review_fixes_rerun2.csv`, with roots `reorg`, `trial_table`, `paper_panels`,
`paper_panels_base_code` (rerun 2 against the stored outputs) and `r1:*` (rerun 2 against rerun 1); tolerance 1e-9.
Tools: `scratch/dane/review_fixes/tools/`. Logs, with the commit of each run: `rerun2/logs/`.

## Which commit produced each output

| Output | Commit | Run (UTC) |
|---|---|---|
| m9 records | 1022f20 | 05:52 |
| trial table (rebuilt after CHK2-2) | 4c16fed | 06:06 |
| stages 1, 2, 2 supp, 4, 4 supp, 5, 6, iso_control | fbee05b | 06:08–07:00 |
| paper panels (11 scripts) | fbee05b | 07:05–07:10 |
| stage 3 `encoding_model` (first attempt failed, NameError in `iti_licks`) | dcb8cbf | 06:58–08:01 |
| stage 6 supp `precue_state_supp`, panels `panel_4b`, `panel_switch` | 95ea346 | 17:51–18:07 |

Is anything stale? I checked each output against the commits that came after it:

- **m9 records (1022f20).** The records come from `fip_sessions.load_sessions`, which uses only `su.in_gaps` and
  `su.zscore`. The later commits change `signal.py` only in `band_corr_multitaper` (CHK2-6) and
  `sosfiltfilt_even_runs` (CHK2-7). They also change `behavior.py` and `trial_table.py`, which the record builder
  does not call. The record key (fingerprint, `TRIAL_COLS`) is unchanged.
- **Trial table (4c16fed).** Between 4c16fed and the head, only `encoding_model`, `precue_state`,
  `precue_state_supp`, `fig4`, `panel_joint`, and docstrings in `movement_kernel` and `trial_model` changed.
- **dcb8cbf** changes one line, in `encoding_model.iti_licks`.
- **Which scripts read stage 3 outputs.** No panel, stage or `iso_control` reads them:
  - `fig/paper_2026_12/common.py` points to `m9/cache/records.pkl`, `reorg/precue_state`,
    `reorg/outcome_coding/supp` and `reorg/precue_state/supp_tail`.
  - `panel_3d` fits its own kernel (`common.kernel_prediction` → `movement_kernel`).
  - `iso_control` copies stage 3's functions and reads only `precue_state/site_trials.parquet`.
  - Only `fig3.py` and `fig_encoding_model.py` read `encoding_model` tables, and neither is in the panel phase.

  So nothing needed rerunning after stage 3 finished.
- **95ea346** (below) changes only `precue_state_supp`. I reran it, plus the two panels that read its `supp_tail`
  folder (`panel_4b`: `t5_p4b_*`; `panel_switch`: `t8_*`). Their tables are identical to the 07:10 run.

The rerun-2 tree matches head 95ea346.

Stored outputs: before and after the rerun, I took checksums of the 16,568 files under `scratch/dane/` (md5 for the
key folders) (`scratch/dane/review_fixes/checksums_{before,after}_rerun2.txt`). They are identical, apart from 958
new files under `scratch/dane/regret_licks/`. Those come from the other agent's branch `remote/dane-r-regret-licks`,
not from this rerun.

Heavy nulls: default settings throughout (`n_shifts` 100, `rev_n_shift_last` 0).

## Counts by status

| Root | Identical | Changed | New | Missing |
|---|---|---|---|---|
| `r1:reorg` (stages, rerun 1 → rerun 2) | 297 | 369 | 5 | 0 |
| `r1:trial_table` | 2 | 3 | 0 | 0 |
| `r1:paper_panels` | 39 | 22 | 0 | 0 |
| `reorg` (stored → rerun 2) | 126 | 540 | 5 | 624 |
| `trial_table` (stored → rerun 2) | 1 | 4 | 0 | 0 |
| `paper_panels` (stored copy → rerun 2) | 5 | 23 | 33 | 0 |
| `paper_panels_base_code` (base-code panels → rerun 2) | 11 | 50 | 0 | 0 |

The 5 new stage tables are `kick_rows_dropped` (CHK2-8), `task_trace_n` (.csv, .parquet; CHK2-4) and `task_sites`
(.csv, .parquet; P-2 stage 1). `crossings.csv` (corrected regex, count columns included):
- rerun 1 → rerun 2: 812 p crossings, 980 sign flips and 1,285 mice-count changes in stage tables, and 1 / 3 in
  panels;
- stored → rerun 2: 839 / 1,264 / 1,514.

Most are in per-session, per-site and per-mouse tables (one unit's own shift p, not a test across mice).

Tests across mice, rerun 1 → rerun 2:
- **H-1 (R_k redefined).** Stage 4 `history_summary`: 127 of 7,344 rows cross 0.05, mostly one step of an exact
  Wilcoxon on reward-lag coefficients (e.g. ME early, R4 unrewarded change p 0.064 → 0.041).
- **L-1.** Stage 2 `corr_summary`: 4 crossings and 5 sign flips (Fig 2d). Stage 2 `effector_summary`: 3 and 5.
- **FIG3-1.** Stage 3 `kernel_fit_sets`: 6 crossings.
- **CHK-3 / H-1.** Stage 6 supp T10 C: 8 crossings across `t10_c_summary` / `t10_c_weights` / `t10_r1_adjusted`.
- **H-1 or CHK-3 rows, one step each.** Stage 6 `s5_identity_summary` 6, `s5_history_summary` 2,
  `s5_slope_summary` 1, `s5_slope_change` 1, `impulse_cv_summary` 1, `kick_cv_vs_shuffle` 1,
  `kick_kernel_bands_summary` 1.
- **CHK2-2.** Stage 4 `e3_noresp_summary`: 2 crossings and 6 sign flips (held no-response trials).
- **Other.** Stage 3 `sensitivity` 2, `reverse_window_clean_vs_default` 1, `covariance_mice` 5 (per mouse, bands);
  `signals_overview` `nomove_sens_numbers` 1; stage 4 supp floor tables 1 crossing and 18 sign flips of near-zero
  slopes (H-1: time since the last reward).

## Commits since rerun 1, and what each removes or changes (n before → after, rerun 1 → rerun 2)

| Item | Where | n before → after |
|---|---|---|
| H-1 / TM-1 (water delivered = reward) | trial table | 578 trials relabelled rewarded (492 responded in 202 sessions, 15 mice; 86 not responded in 54 sessions, 14 mice); 669 more auto-water trials were already earned (220 sessions, 15 mice). Kept trials: 132,257 (unchanged) |
| H-1 | stage 4 supp ME screen | rewarded site-trials 23,310 → 23,495; S-4 rewarded trials 27,937 → 28,155 |
| H-1 | stage 4 supp omission floor | trials without an earlier reward ≤ 600 s 110,349 → 110,363 |
| H-1 | stage 6 kept reward lags | 2,355 of 132,257 kept trials change a lag 1–6 value; at lags 1–2 (stage 6 `rew1`, `rew2`): 475 (204 sessions, 15 mice) |
| H-1 follow-up (95ea346) | stage 6 supp T10 C2 "no earned reward" | at fbee05b, responded auto water counted as earned: 30 s rows 65,131 → 63,993; after the fix 64,948 (−183, the CHK-3 rows below) |
| CHK2-2 (unresponded auto water out of no-response sets) | stage 4 E3 | no-response trials 8,137, of which without auto water 8,064 (new row); held 7,739 → 7,666; site rows 22,800 → 22,575 (NE 3,975 → 3,935; DA 11,237 → 11,124; ME 7,588 → 7,516) |
| CHK2-2 | stage 3 sample accounting | kernel_window "in_noresponse" samples 485,796 → 481,476 (4,320 → "in_other") |
| CHK2-3 (own context label) | iso_control ITI ME onsets | DA with licking 13,405 → 13,402, without 28,143 → 28,149; NE 3,778 → 3,777 and 8,049 → 8,050 |
| CHK-5 (mask, not weight 0) | stage 3 variance section | 1,067 auto-water outcome events in 221 of 251 RPE sessions (15 mice; 0–20 per session); 104,800 of 22,053,875 samples (0.475 %; 0–2.23 % per session) out of every model of the section |
| IMP-7 + CHK2-8 (kick weights not filled) | stage 6 kick scaling, DA latNAcc 217,195 rows, 15 mice | rows dropped: `pre_ev` 125 (auto water 93, trial after 93, other 30); `resp_raw` 3,279 (auto 3,275); `resp_bs` / `early_bs` / pre_ev + resp_raw 3,310 (auto 3,306); per mouse 0–818 rows (0–6.0 %); good-fit sessions: `rpe` 3,149 (all auto water), `resp_raw` 3,155, `resp_bs` 3,186 |
| CHK-3 (window ≥ 90 % covered) | stage 6 impulse rows | DA 217,196 → 217,195, PL 69,940 → 69,939, medNAcc 31,371 → 31,370; previous-trial rows (prev_counts) −41 DA, −15 NE, −23 ME |
| CHK-3 | stage 6 ME lag bins | site-trials with a bin under 90 % covered 1,404 → 1,951; T10 C rows without ME samples 932 → 1,445 (trials 472 → 730, sessions 249 → 257); C1 fit rows 245,289 → 244,776 |
| CHK-3 | stage 5 trial coupling | pre-cue kept trials 55,008 → 54,998 |
| CHK-3 | panel ne_partition | NE trials 47,173 → 47,144 (site-trials 49,516 → 49,486) |
| CHK-3 | stage 4 kernel windows | 0 extra: of 217,356 FIP rows of the trial set, 424 have no kernel value in any of 36 variant × kind × window columns, all of them the session's first kept trial (219 sessions, 15 mice); no window is missing while its baseline is present (`rerun2/d_coverage/kernel_window_nan.csv`) |
| P-2 stage 1 (task traces on every session with the channel) | stage 1 task traces | NE sites 10 → 12 (809487 PL(R) dropped, < 5 sessions), NE mice 9 → 10 (815334); sessions 258 → 296 |
| L-1 (one lick rate) | stage 2, stage 3 effectors | lick rate per 50 ms bin, 40 ms refractory, no smoothing (258 m9 sessions; over the 296 sessions the refractory removes 19,969 of 1,213,122 licks) |
| FIG3-1 (session median per site) | stage 3 fit sets | session values identical to rerun 1 (`kernel_fit_sets_sessions`, 4,456 rows, max diff 0); only the summary statistic changes |
| BAND-1 / CHK2-6 | stage 3 bands | multitaper; 45 of 63,600 null draws rejected (E+L 22, E+L+M 23, raw 0; 39 of 106 sessions) |
| CHK2-7 | `sosfiltfilt_even_runs` | 0 runs affected (560 DA/NE and 1,680 iso runs, all ≥ 2,400 samples) |
| CHK2-1, CHK2-4, CHK2-5, CHK2-9, CHK2-10, T-2, P-1 | — | no number moves (default, guard, n table, docstrings) |

Every changed row of every counts table, rerun 1 → rerun 2: `scratch/dane/review_fixes/rerun2/counts_diff_r1_r2.md`.

## Changes larger than their item explains (investigated)

1. **Stage 2 lick correlations inside lick bouts (Fig 2d, L-1).** DA × lick zero-lag r inside bouts, mouse mean:
   0.311 (p 6e-5, 15/15) → 0.011 (p 0.055, 11/15). NE × lick: 0.077 (p 0.039, 7/9) → 0.005 (p 0.65, 4/9). Over
   all time the values halve but stay significant (DA 0.505 → 0.254, 15/15). The peak-lag measures inside bouts flip
   sign (DA peak r 0.331 → −0.037, peak lag +0.019 → −0.44 s).

   Targeted test (`rerun2/l1_inbout_test.csv`; 258 records, 15 mice, plain r without the null), on the same
   samples:
   - the new rate as is gives 0.011 inside bouts (stage table 0.011) and 0.254 over all time;
   - the same rate Gaussian-smoothed (SD 0.1 s, the pre-L-1 smoothing, acausal) gives 0.334 and 0.508 (rerun 1:
     0.311 and 0.505);
   - causal running means of 4 and 10 bins give 0.193 / 0.113 inside bouts and 0.437 / 0.389 over all time.

   So the drop is the smoothing alone. Inside a bout the unsmoothed per-bin rate follows the ~7 Hz lick rhythm,
   which a 20 Hz DA trace does not follow sample by sample.

   Whether Fig 2d should use a causal smoothing is a decision for Matt.
2. **Stage 3 fit sets, NE clean set (Fig 3c,e; FIG3-1).** Transfer R² 0.078 (p 0.25, 6/9) → 0.277 (p 0.004, 9/9);
   task R² 0.192 (p 0.16, 7/9) → 0.326 (p 0.004, 9/9). The session values are identical to rerun 1. The summary now
   takes the session median per site, which removes mouse 818586's two runaway sessions: 818586_2026-02-04
   (transfer R² −13.51, task R² −8.24) and 818586_2026-01-29 (transfer −9.63, task −7.01); the next lowest session is
   800886_2025-09-08 (−1.87 / −1.46). (Corrected after checker 3: the earlier text paired −13.5 and −8.2 as the two
   sessions; they are one session's transfer and task R².) This is what FIG3-1 decided. Four other fit-set rows cross 0.05, by one step of an exact Wilcoxon with 9 mice:
   - default ME-lead offset_outcome p 0.039 → 0.055;
   - gap_4.5 me_lead_weight p 0.055 → 0.027;
   - gap_4.5 offset_task p 0.020 → 0.055;
   - less_data offset_task p 0.055 → 0.027.
3. **Stage 6 supp T10 C2 "no earned reward" (H-1 regression, fixed in 95ea346).** The rows labelled "extra /
   auto-water rewards not counted" lost 1,138 rows (30 s). The code built earned reward times as
   `responded & rewarded`, and `rewarded` means water delivered since H-1. It now uses the `earned` column, and the
   remaining −183 rows are the CHK-3 rows of C1.

   Labels and docstrings that said "earned" where the number is water delivered were corrected (text only, 1384ad3;
   checker 3 CHK3-4): `outcome_coding_supp.reward_gaps` / `s_lastR` (omission-floor time since the last reward,
   +14 trials; docstring, Settings comment, counts label, figure legend and title), `outcome_coding.raw_history`,
   `signals_overview` `since_reward`, `fig3.example_events`, `shared/switch.switch_table`.
   `precue_state_supp.reward_history` is NOT a delivered number (corrected after checker 3, CHK3-5): auto-water
   trials are `outcome_unusable` there, so they add 0 and make the history NaN within reach. On all 296 sessions
   (143,839 trials; 492 trials where delivered ≠ earned, all `outcome_unusable`) 0 trials' history value differs
   between `rewarded` = delivered and `rewarded` = earned, at every tau (0.5–32). Its docstring now says so.
4. **Stage 3 variance (Fig 3b).** A targeted test separates CHK-5 from the other group-2 items: the variance section
   rerun with `rpe_missing="zero"` (`rerun2/chk5_zero_test/`). For DA latNAcc, rerun 1 → zero-weight → rerun 2:
   - E added last 0.1099 → 0.1118 → 0.1154;
   - E alone 0.402 → 0.406 → 0.408;
   - L added last 0.0437 → 0.0420 → 0.0405;
   - L alone 0.3446 → 0.3446 → 0.3419;
   - all three 0.4718 → 0.4737 → 0.4752.

   The first step is H-1 / TM-1 (auto water as rewarded outcome events). The second is CHK-5: masking removes reward
   responses, which raises the share E explains and lowers L's. L alone does not change in the first step, so L-1 does
   not reach this section. No p crosses 0.05 in either step (138 rows, 15 and 9 mice).

## Paper panels (deliverable B)

Table: `docs/dane_reorg/panel_table_rerun2.md` (98 headline rows); every test row:
`docs/dane_reorg/panel_table_rerun2_all_rows.csv` (2,600 rows). Each cell is estimate / p / mice positive / mice.
The stored value is given, plus the base-code value for the panel scripts whose stored copy predates the panel code.
The flags mark a sign change or p crossing 0.05: stored (or base code) → rerun 1, and rerun 1 → rerun 2.

Fig 3 statistic per panel (CHK2-10):
- Fig 3e fit sets (`fitset_mouse`, `kernel_fit_sets`): the session MEDIAN per site (FIG3-1).
- Fig 3b–d (`variance_mouse`, `variance_summary`, kernels): the session MEAN per site.
- In both: site → mouse mean, then a Wilcoxon over mice.

Every r1 → r2 crossing in a paper panel, and what causes it:

| Panel | Row | Rerun 1 → rerun 2 | Item | How shown |
|---|---|---|---|---|
| 2d | DA (latNAcc) × lick r0, inside bouts | 0.311 / p 6e-5 / 15/15 → 0.011 / p 0.055 / 11/15 | L-1 | targeted test (item 1 above) |
| 2d | NE (PL) × lick r0, inside bouts | 0.077 / p 0.039 / 7/9 → 0.005 / p 0.65 / 4/9 | L-1 | targeted test |
| 2d | ME × lick peak r, inside bouts | 0.235 / p 2e-4 / 14/15 → −0.060 / p 0.095 / 6/15 | L-1 | reach (only L-1 touches stage 2's lick) |
| 2d | DA, ME, NE × lick peak r / peak lag inside bouts; ME × lick peak lag all time | 15 rows, sign or p | L-1 | reach |
| 2d | DA medNAcc × lick inside bouts (2 mice) | sign of r0, peak r, peak lag | L-1 | reach |
| 3c,e | NE clean set transfer / task R²; 4 offset / lead-weight rows | above | FIG3-1 | session values identical (item 2) |
| 4c–f | ME pre-cue RPE_unrew slope with tail + lags + elapsed | −0.0032 / p 0.98 → +0.0016 / p 0.85 | H-1 (reward lags in the covariates) | reach; near zero |

Mice-positive changes without a crossing:
- **Fig 1** NE rows 9/9 → 10/10 (P-2 stage 1: 815334's site joins); DA unrewarded go-cue response 9/15 → 8/15
  (H-1: responded auto water is no longer "unrewarded").
- **Fig 4c–f** kick-scaling gains, latNAcc, ±1 mouse (IMP-7 / CHK2-8); pre-cue RPE slopes with reward lags (H-1).
- **Fig 7d** PL pre_tc reward 6/9 → 7/9.
- **NE partition** unrewarded shared 6/9 → 7/9 (CHK-3 rows, H-1).

Fig 6e is identical between rerun 1 and rerun 2. Its stored → rerun 1 changes are IMP-1 (first trial; deliverable E).

Panel scripts rerun 1 → rerun 2 (corrected after checker 3, which recomputed every panel table; the earlier text
called the switch, Su, joint and laterality supplements and Fig 7c identical). Identical: Fig 6c, 6d, 4b, 3d, and
the stage 4 methods, kernel and match tables. Changed, no p crossing 0.05 in any of them (largest difference per
panel, `scratch/dane/review_fixes/check3/panel_diff.csv`):

| Panel | Largest difference r1 → r2 | Sign or mice-positive change | Cause (input that changed) |
|---|---|---|---|
| Supp switch | `next_mouse` response_coef 0.015; `precue_summary` mean 0.00074 | DA late_0.5_2 rewarded, task + movement: mice positive 4 → 3 (one mouse changes sign) | H-1: `prev_rewarded` and the R1, R2 covariates count auto water. With earned history both reproduce rerun 1 exactly (CHK3-1 below) |
| Supp Su compare | `delta_l_curves` 0.33; `delta_l` slopes 0.12 (one sign); summary n_pos 1; `precue_switch` 0.0031 | DA all trials 13/15 → 12/15 | H-1: the ΔL history model used delivered reward (now earned by default, CHK3-1); `precue_switch`: stage 6 tail columns (below) |
| Fig 7c | summary `tail` 0.051; tests mean 0.00023 | none | stage 6 `s5_rows` tail columns (`tail_cue`, `tail_win`, `*_tc`: impulse kernels `h` change in 384 of 5,376 rows, IMP-7 / CHK2-8 kick weights and H-1 R events) and R2–R6 (H-1) |
| Supp joint | slopes 0.0075; tests mean 0.00011 | none | same stage 6 inputs |
| Supp laterality | site value 0.024; tests contra 0.0030 | none | same stage 6 inputs |
| Supp floor | `summary_tail_by_q` before 0.019; tests p_wilcoxon 0.016; slopes 0.0021 | none | same stage 6 inputs; omission floor +14 trials (H-1, time since the last reward) |
| NE partition | counts site_trials 30 | unrewarded shared mice positive 6/9 → 7/9 | CHK-3 rows, H-1 |

The causes are the inputs whose columns changed between the two runs (`compare_review_fixes_rerun2.csv`,
`precue_state/s5_rows.parquet`); I did not separate IMP-7 / CHK2-8 from H-1 inside the stage 6 tail columns.

### L-1 per mouse (stage 2 lick pairs, stage 3 lick terms)

`docs/dane_reorg/l1_per_mouse_rerun2.csv` (per mouse) and `_summary.csv`. Rerun 1 → rerun 2, mouse mean (mice
positive):

| Measure | Rerun 1 | Rerun 2 | Mouse-by-mouse r between runs |
|---|---|---|---|
| stage 2 DA × lick r0, all time (15) | 0.505 (15) | 0.254 (15) | 0.96 |
| stage 2 DA × lick r0, inside bouts (15) | 0.311 (15) | 0.011 (11), p 0.055 | −0.28 |
| stage 2 NE × lick r0, all time (9) | 0.318 (9) | 0.157 (9) | 1.00 |
| stage 2 NE × lick r0, inside bouts (9) | 0.077 (7) | 0.005 (4), p 0.65 | 0.51 |
| stage 2 ME × lick r0, all / inside (15) | 0.548 / 0.249 | 0.281 / 0.072 (14), p 0.0009 | 0.88 / −0.14 |
| stage 3 effectors, DA R²(lick) (13) | 0.340 | 0.338 | 1.00 |
| stage 3 effectors, DA unique lick (13) | 0.170 | 0.169 | 1.00 |
| stage 3 effectors, NE R²(lick) (7) | 0.125 | 0.125 | 1.00 |
| stage 3 variance, DA L added last (15) | 0.0437 | 0.0405 (CHK-5, item 4; L-1 does not reach it) | 0.98 |
| stage 3 variance, NE L added last (9) | 0.0084 | 0.0086 | 1.00 |

Stage 3's effector lick terms barely move: its lag design spreads each lick over the kernel, so the smoothing makes
little difference.

## Deliverable C: stage 3 bands three ways, and the iso bands

`bands.csv`: mouse mean r, Wilcoxon p across 10 mice, mice positive, and sessions whose own shift p < 0.05 (of 106).
Stored = `sosfiltfilt` default padding; rerun 1 = the same filter after IMP-1 removed the edge samples; rerun 2 =
multitaper (BAND-1).

| Trace | Band | Stored | Rerun 1 | Rerun 2 |
|---|---|---|---|---|
| E+L | 2–10 min | −0.085, p 0.010, 1/10, 30 | −0.071, p 0.020, 1/10, 48 | −0.091, p 0.037, 2/10, 27 |
| E+L | 30 s–2 min | −0.033, p 0.19, 3/10, 45 | −0.032, p 0.13, 2/10, 51 | −0.037, p 0.16, 2/10, 40 |
| E+L | 8–30 s | 0.022, p 0.70, 6/10, 63 | 0.019, p 0.70, 6/10, 62 | 0.016, p 0.77, 5/10, 64 |
| E+L | 2–8 s | 0.025, p 0.32, 7/10, 71 | 0.025, p 0.32, 7/10, 72 | 0.023, p 0.38, 7/10, 70 |
| E+L | 0.5–2 s | −0.011, p 0.19, 2/10, 79 | −0.012, p 0.19, 2/10, 77 | −0.012, p 0.16, 2/10, 73 |
| E+L+M | 2–10 min | −0.090, p 0.010, 1/10, 36 | +0.014, p 0.32, 8/10, 46 | −0.020, p 0.70, 4/10, 14 |
| E+L+M | 30 s–2 min | −0.014, p 0.49, 3/10, 29 | +0.008, p 0.32, 4/10, 33 | +0.004, p 0.28, 3/10, 26 |
| E+L+M | 8–30 s | 0.059, p 0.037, 8/10, 49 | 0.061, p 0.014, 8/10, 49 | 0.054, p 0.064, 7/10, 43 |
| E+L+M | 2–8 s | 0.068, p 0.006, 9/10, 74 | 0.068, p 0.006, 9/10, 73 | 0.065, p 0.006, 9/10, 74 |
| E+L+M | 0.5–2 s | 0.033, p 0.020, 8/10, 60 | 0.032, p 0.020, 8/10, 61 | 0.033, p 0.020, 8/10, 61 |
| raw | 2–10 min | 0.069, p 0.43, 5/10, 49 | 0.069, p 0.43, 5/10, 49 | 0.105, p 0.28, 6/10, 43 |
| raw | 30 s–2 min | 0.263, p 0.004, 9/10, 86 | same | 0.277, p 0.004, 9/10, 84 |
| raw | 8–30 s, 2–8 s, 0.5–2 s | 0.280 / 0.278 / 0.126 | same | 0.282 / 0.283 / 0.130 |

The multitaper on the group-1 residuals gave E+L 2–10 min −0.088 (p 0.037, 2/10) and E+L+M −0.019 (p 0.70, 4/10).
Rerun 2 gives −0.091 (p 0.037, 2/10) and −0.020 (p 0.695, 4/10): the same p and mice. The residual differences
(0.003, 0.001) are the group-2 changes to the E and L regressors that feed the residuals (H-1 / TM-1 outcome events,
L-1 lick rate). The CHK2-6 rejection of 45 null draws affects only the null.

One E+L+M row crosses 0.05: 8–30 s, p 0.014 (rerun 1) → 0.064, 8/10 → 7/10. This band is not a paper headline.

Iso bands (`iso_control/bands_summary.csv`, mouse means; NE 9 mice, DA 15). Rerun 2 filters on a mirrored extension
(BAND-1). Bands ≥ 0.05 Hz change by ≤ 0.006; the slow bands move:

| Region | Measure | Stored | Rerun 1 | Rerun 2 |
|---|---|---|---|---|
| PL | iso_on_cor_r < 0.01 Hz | 0.017 | 0.017 | 0.049 |
| PL | iso_on_cor_r 0.01–0.05 Hz | −0.124 | −0.124 | −0.105 |
| PL | r < 0.01 Hz | 0.601 | 0.601 | 0.617 |
| PL | slope < 0.01 Hz | 1.354 | 1.354 | 1.420 |
| PL | slope 0.01–0.05 Hz | 0.857 | 0.857 | 0.915 |
| latNAcc | slope 0.01–0.05 Hz | −0.695 | −0.742 | −0.622 |
| latNAcc | r 0.01–0.05 Hz | 0.032 | 0.029 | 0.036 |
| latNAcc | slope < 0.01 Hz | −2.746 | −2.809 | −2.851 |

`bands_summary` has no p column; full table: `docs/dane_reorg/iso_bands_rerun2.csv`.

## Deliverable D: counts the pre-rerun pass could not give

- **Window-coverage NaNs on the stage 4 kernel-prediction windows.** On the 217,356 FIP rows of the trial set:
  424 in every one of the 36 variant × kind × window columns, all of them the session's first kept trial (219 sessions,
  15 mice), from the pre-cue baseline. The window itself (e.g. `full_0_2`) adds 0. Closed as not reproducible
  (checker 3): neither I nor checker 3 reproduce checker 2's 55 `full_0_2` NaNs. Checker 3's counts: 0 beyond the 424
  in the trial set; in rerun 1, 141 responded rows of stage 4 `signals.parquet` had a NaN window and a finite
  baseline, all the last trial of 30 sessions, and under the 90 % coverage rule these are now NaN in the baseline
  too. Checker 2's folder (`scratch/dane/review_fixes/check2/`) holds no script or table with the 55.
  Script: `scratch/dane/review_fixes/rerun2/d_coverage/` (`n_shifts` 0; values only).
- **IMP-7 / CHK2-8 kick rows**, by weight and cause: see the table above. Per mouse 0–818 rows (0–6.0 %); the table
  is per mouse, not per session (`precue_state/kick_rows_dropped.csv`).
- **CHK-5.** 0–20 events and 0–2,000 samples per session (0–2.23 %); 221 of 251 RPE sessions have at least one
  event (`scratch/dane/review_fixes/chk5_counts.csv`).

## Deliverable E: Fig 6e first trial

Stage 4 methods, rt + trial_frac, post, rpe_unrew; mouse mean / Wilcoxon p / mice positive (DA 15 mice, NE 9):

| | Stored | (i) rerun 2 as is (rows dropped by the rule) | (ii) "no covariates" on all rows | (iii) grid from first cue − 30 s |
|---|---|---|---|---|
| rows | 217,356 | 216,932 | 217,356 (424 first trials, 219 sessions, added back) | 217,356 |
| DA, no covariates | −0.1185, p 0.022, 4/15 | −0.1371, p 0.0054, 4/15 | −0.1186, p 0.022, 4/15 | −0.1186, p 0.022, 4/15 |
| DA, kernel (default) | −0.0481, p 0.56, 6/15 | −0.0656, p 0.28, 5/15 | −0.0656 (kernel rows unchanged) | −0.0482, p 0.52, 6/15 |
| NE, no covariates | 0.0890, p 0.020, 8/9 | 0.0801, p 0.055, 7/9 | 0.0890, p 0.020, 8/9 | 0.0890, p 0.020, 8/9 |
| NE, kernel (default) | 0.0742, p 0.027, 7/9 | 0.0704, p 0.039, 7/9 | 0.0704 | 0.0744, p 0.027, 7/9 |

Rerun 1 equals (i). In (ii) the kernel methods still lack the first trial (no kernel value), so "no covariates" and
the kernel methods are no longer on identical rows. (iii) gives the kernel its 3.35 s of ME before the first cue: FIP
is missing before its first row, ME is present from the table's start. All 258 records were rebuilt into
`rerun2/fig6e_first_trial/extgrid/`, and every number returns to the stored one within 0.0002. Only NE no-covariates
crosses 0.05 between options: (i) p 0.055, (ii) and (iii) p 0.020.

## Deliverable F: auto-water trials, analysis by analysis

All 296 sessions hold 1,247 auto-water trials: 492 responded and relabelled by H-1 (202 sessions, 15 mice), 86 not
responded and relabelled (54 sessions, 14 mice), and 669 already earned, so not relabelled (220 sessions, 15 mice).
"Before" means before H-1 (rerun 1 and stored). H-1 changes nothing for the 669 already-earned trials, so the
"before" column describes the 578 relabelled ones. "Moved r1 → r2" names the headline change this trial type can
explain, from the panel table and the targeted tests above.

| Analysis | The trial itself (now) | The trial after it | In later trials' history | Before H-1 | n affected | Moved r1 → r2 because of it? | Switch |
|---|---|---|---|---|---|---|---|
| Stage 1 task traces (Fig 1 c–d) | excluded (kept = responded, no auto water, not after it) | excluded | — | same | 1,247 + the trials after them | no | hard-wired (`trial_table.kept`) |
| Stage 1 go-cue contexts (rewarded / unrewarded / no response; iso_control events) | excluded by default; an unresponded one is also out of "no response" (CHK2-2) | ordinary | — | same by default; with the Setting off, responded unearned → "unrewarded", unresponded → "no response" | 578 relabelled | yes, small: DA unrewarded go-cue response mice positive 9/15 → 8/15 (p 0.49 → 0.56) | Setting (`signals_overview.instructed_drop_auto_water`, `iso_control.drop_auto_water`); the no-response exclusion is hard-wired |
| Stage 1 instructed / uninstructed lick bouts (Fig 1 d) | bouts on auto-water trials dropped | ordinary | — | same | 1,247 | no | Setting (`instructed_drop_auto_water`) |
| Stage 1 ITI event contexts and quiet periods (`label_context`; nomove controls; iso_control movement) | responded: "rewarded" for 1.5 s after the outcome; unresponded: own label "auto water, no response" (CHK2-3) | ordinary | — | responded unearned "unrewarded"; unresponded "cue, no response" | 578 | no (iso_control ITI onsets ±1 to ±6 events) | hard-wired (`behavior.label_context`) |
| Stage 1 nomove matching on the last trial type (`_last_trial_type`) | responded: "rewarded"; unresponded: code 4 (CHK2-3) | ordinary | — | "unrewarded" / "no response" | 578 | no | hard-wired |
| Stage 1 supp cue traces, responded vs no response | unresponded: out of "no response" (CHK2-2); responded: not kept | excluded from kept | — | unresponded counted "no response" | 86 | no | hard-wired |
| Stage 2 supp transients by context | context from `label_context` (as above) | ordinary | — | as `label_context` before | 578 | no | hard-wired |
| Stage 3 task-model outcome events (variance, covariance, kernels; Fig 3 a–b) | rewarded outcome event (responded: outcome time; unresponded: water time) | ordinary | — (FIR kernels per event) | responded unearned: unrewarded event; unresponded: no outcome event | 578 relabelled (1,247 are rewarded events) | small: DA E added last 0.1099 → 0.1118 (this step), no crossing | hard-wired (`task_model.task_events` uses `reward_delivered`) |
| Stage 3 RPE regressor (events + RPE; variance section) | no model RPE: the samples its "rewarded × RPE" kernel reaches leave every model of the variance section (CHK-5) | ordinary | — | weight 0 (TM-1 at the H-1 commit); before TM-1, responded unearned trials were unrewarded RPE events | 1,067 events in 221 of 251 RPE sessions; 104,800 samples | small: DA E added last 0.1118 → 0.1154, L added last 0.0420 → 0.0405; no crossing | Setting (`encoding_model.Settings.rpe_missing` = "mask" / "zero") |
| Stage 4 trial sets (kept; methods, kernels, matching, time course; Fig 6 e–f) | excluded | excluded | counts as reward (1) in R1–R6 | excluded / excluded / counted 0 (earned only) | 1,247 + the trials after them; lags differ in 2,355 of 132,257 kept trials | no (Fig 6e identical r1 → r2) | kept hard-wired; lags hard-wired (`add_reward_lags(outcome="rewarded")` default, not a Setting) |
| Stage 4 reward-history fits and kernels | excluded | excluded | R_k = 1 for an auto-water trial k back | R_k = 0 | 2,355 kept trials | no crossing | hard-wired |
| Stage 4 E3 no-response trials (Fig 6 supporting) | unresponded: excluded (CHK2-2) | — | — (value held from the next responded trial) | included | 86 (73 in the trial-set sessions: held 7,739 → 7,666) | no | hard-wired |
| Stage 4 supp switch rows (`shared/switch.trial_outcomes`) | responded: rewarded outcome; unresponded: skipped as no response | ordinary | rewarded in the previous-outcome history | responded unearned: unrewarded | 492 (site-trials whose R1 or R2 differ: 1,178 of 216,868; `prev_rewarded` differs: 29) | small: DA late_0.5_2 rewarded task + movement mice positive 3/15 with delivered, 4/15 with earned (= rerun 1); no p crosses 0.05 (CHK3-1) | `switch_table(reward=)` (default "delivered") |
| Stage 4 supp PSTHs, panels 6b–d, 7a–c (kept trials) | excluded | excluded | — | same | 1,247 | no | hard-wired |
| Stage 4 supp ME screen / omission floor (time since the last reward) | counted as a reward | ordinary | last reward includes auto water | earned only | rewarded site-trials 23,310 → 23,495; omission floor +14 trials | no | hard-wired (label corrected, 1384ad3) |
| Stage 5 trial coupling | excluded (kept) | excluded | — | same | 1,247 | no | hard-wired (`row_rule="analysis"`) |
| Stage 6 impulse / tail model events (R / U / N kernels; Fig 4 c–f, 5, 7 d–e) | R event (responded: outcome time; unresponded: water time, `event_rule`) | ordinary | the R kernel's tail reaches later trials | same (stage 6 already summed earned + extra) | 1,247 | no | event time: Setting (`precue_state.event_rule`); R type hard-wired |
| Stage 6 `rew{k}` / previous-outcome covariates (`tail_raw`, carry-over) | row excluded (kept) | row excluded | `rew1` / `rew2` = 1 after an auto-water trial | 0 (earned only) | 475 kept trials differ at lags 1–2 (204 sessions, 15 mice) | small: DA pre-cue RPE_rew slope with lags −0.141 → −0.125 (2/15 → 3/15), ME RPE_unrew sign flip near zero (p 0.98 → 0.85) | hard-wired (trial table `rewarded`) |
| Stage 6 kick scaling (IMP-7, CHK2-8) | its kick event has no weight (not kept): the rows it reaches leave the weighted fits | trial after: no weight, rows dropped | — | weight set to the type mean | 3,306 of 217,195 DA rows (resp_bs), 15 mice | small: kick gains ±1 mouse positive, no crossing | hard-wired |
| Stage 6 supp previous-trial category | responded: rewarded; unresponded: "auto water, no response" (CHK2-3) | — | — | responded unearned: unrewarded; unresponded: no response | 578 | no | hard-wired |
| Stage 6 supp T10 C2 "no earned reward" | not counted as earned (95ea346) | — | — | same (not counted) | — | no (fixed back) | hard-wired |
| iso_control (events, contexts) | as the stage 1 contexts and `label_context` | ordinary | — | as stage 1 | 578 | no | Setting (`drop_auto_water`) + hard-wired label |
| Panels 4a / 4d / joint (`fig4.example`, `panel_joint.session_events`) | R event | ordinary | R in the past-reward level | same (earned + extra by hand) | 1,247 | no (the joint events have the same values as before; joint changes r1 → r2 by ≤ 0.0075 through the stage 6 tail columns) | hard-wired |
| Supp Su compare ΔL history model (`panel_su_compare.delta_l`) | responded: in the 10-trial reward × choice history | — | rewarded in the history | earned only | history differs on NE 1,017 of 47,212 trials (9 mice, 30–258 per mouse), DA 2,820 of 110,900 (15 mice, 30–363 per mouse) | small: DA all trials 0.264 (13/15) earned vs 0.211 (12/15) delivered; no crossing | `delta_l(reward=)`, default "earned" pending Matt (CHK3-1) |
| Stage 1 ITI timing `since_reward` (`signals_overview.context_events`) | responded: a reward at its outcome time; unresponded: not counted (no outcome time) | — | time since the last reward includes it | earned only | 492 | no (ITI event timing description) | hard-wired |
| Stage 6 supp `reward_history` (pre-cue τ scan, mediation) | `outcome_unusable`: adds 0 | history NaN within reach | — | same | 0 of 143,839 trials differ | no | hard-wired (earned in effect) |

## Open points found in rerun 2

- ΔL history reward (Su compare): earned by default pending Matt's decision on auto water by situation; the
  delivered version is written beside it (CHK3-1).
- Legacy modules not verified for the meaning of `rewarded` (not run by any stage): `reward_history_movement.py`
  (docstring line 24 says earned, lags at 185–187 use the trial table's delivered `rewarded`),
  `lick_matched_outcome_step2`, `rpe_slope_timecourse`, `task_coupling_timing`, `iti_kernel_step2`.
- Fig 2d lick pairs inside bouts: keep the unsmoothed rate or choose a causal smoothing (item 1). This is Matt's
  decision.
- CHK2-11 (stated): the reward lags count auto water, Q and RPE do not; 475 kept trials differ at lags 1–2
  (stage 6 `rew1` / `rew2`), 2,355 within lags 1–6.

## Checker 3 follow-ups (2026-12-19)

**CHK3-1, Supp Su ΔL (b9ebb59).** `delta_l(recs, reward=)`; the panel now writes the earned version as its default
tables and the delivered version beside it (`delta_l_*_delivered.csv`), with `delta_l_history_diff.csv` per mouse.
Earned is a default pending Matt's decision on auto water by situation. Rerun (`rerun2.sh one panel_su_compare`,
commit b9ebb59): the earned tables equal rerun 1 exactly (max difference 0, same trial counts).

| ΔL slope, mouse mean (p, mice positive) | Earned (default; = rerun 1) | Delivered (rerun 2 before) |
|---|---|---|
| NE PL, all trials | 0.414 (p 0.0039, 9/9) | 0.386 (9/9) |
| NE, rewarded | 0.304 (9/9) | 0.306 (9/9) |
| NE, unrewarded | 0.084 (p 0.0078, 8/9) | 0.085 (8/9) |
| DA latNAcc, all trials | 0.264 (p 0.0003, 13/15) | 0.211 (p 0.00085, 12/15) |
| DA, rewarded | −0.234 (1/15) | −0.246 (1/15) |
| DA, unrewarded | −0.255 (p 0.015, 3/15) | −0.256 (p 0.0084, 3/15) |

Trials whose 10-trial history differs: NE 1,017 of 47,212 (9 mice, 30–258 per mouse; e.g. 820688 258 of 7,032),
DA 2,820 of 110,900 (15 mice, 30–363 per mouse; e.g. 820688 363 of 12,382).

**CHK3-1, switch.** Default unchanged (delivered). The next-switch fits with R1, R2 and `prev_rewarded` on earned
reward (`rerun2/switch_earned/`; scratch script, stage 4 supp functions unchanged): 1,178 of 216,868 site-trials
change R1 or R2 and 29 change `prev_rewarded`. The earned version equals rerun 1 exactly (24 summary rows). Flagged
row, DA latNAcc late_0.5_2 rewarded, task + movement: delivered −0.312, p 0.0043, 3/15 positive; earned −0.312,
p 0.0067, 4/15. No other row changes mice positive; no p crosses 0.05.

**Item 7, Fig 2d lick-rate versions for DA, NE and ME** (`rerun2/l1_lick_versions.csv` per session and channel,
`_summary.csv`): zero-lag Pearson r, same samples for the four versions, mouse mean (p, mice positive). Sessions:
DA 258 (15 mice), NE 106 (9), ME 258 (15). Outside bouts the lick rate is 0, so r is undefined there.

| Pair, mask | L-1 rate (50 ms bins) | causal mean 4 bins | causal mean 10 bins | Gaussian SD 0.1 s (acausal) |
|---|---|---|---|---|
| DA × lick, all | 0.254 (6e-5, 15/15) | 0.437 (6e-5, 15/15) | 0.389 (6e-5, 15/15) | 0.508 (6e-5, 15/15) |
| DA × lick, inside bouts | 0.011 (0.055, 11/15) | 0.193 (6e-5, 15/15) | 0.113 (0.012, 12/15) | 0.334 (6e-5, 15/15) |
| NE × lick, all | 0.157 (0.0039, 9/9) | 0.293 (0.0039, 9/9) | 0.300 (0.0039, 9/9) | 0.319 (0.0039, 9/9) |
| NE × lick, inside bouts | 0.005 (0.65, 4/9) | 0.051 (0.039, 7/9) | −0.065 (0.30, 3/9) | 0.076 (0.039, 7/9) |
| ME × lick, all | 0.281 (6e-5, 15/15) | 0.484 (6e-5, 15/15) | 0.460 (6e-5, 15/15) | 0.547 (6e-5, 15/15) |
| ME × lick, inside bouts | 0.072 (0.00085, 14/15) | 0.159 (6e-5, 15/15) | −0.025 (0.52, 8/15) | 0.216 (6e-5, 15/15) |

**Extra a, Fig 2d with the Gaussian lick rate** (8ef22b3): Setting `corr_lick_sigma_s` (default 0, no change) on
stage 2's correlation section only; run with 0.1 s into `rerun2/fig2d_gauss/` (`correlation.png`, tables; log
`rerun2/logs/fig2d_gauss.log`). Non-lick pairs are identical to rerun 2. Zero-lag r0, rerun 2 → Gaussian: DA × lick
all 0.254 → 0.509, inside 0.011 (p 0.055, 11/15) → 0.334 (p 6e-5, 15/15); NE × lick all 0.157 → 0.319, inside 0.005
(p 0.65, 4/9) → 0.076 (p 0.039, 7/9); ME × lick all 0.281 → 0.547, inside 0.072 → 0.216. The inside values match the
item 7 table. The Setting also changes that section's cross-correlation and coherence for the lick pairs; read only
r0 there.

**Extra b, stage 4 history without auto water in lags 1–6** (`rerun2/history_no_autowater_lags/`, history section
only, by a scratch wrapper on `history_fits`; log `rerun2/logs/history_no_autowater_lags.log`). 3,271 trials have a
relabelled auto-water trial in lags 1–6, 2,355 of them kept; in the history fits' rows this removes 5,778 of 329,161
site-rows (1,948 trials, 175 sessions, 15 mice). The "as is" run equals rerun 2 exactly. Primary window full_0_2,
trial_frac nuisance, change, no covariates, mouse mean (p, mice positive), as is → without:
- DA latNAcc pooled: R1 −0.045 (p 0.048, 4/15) → −0.042 (p 0.064, 4/15), the one headline crossing; R2 −0.057 →
  −0.054 (p 1e-4 both); hist_sum −0.219 (p 0.0004) → −0.214 (p 0.0006).
- DA unrewarded R1 −0.080 (p 0.0012, 2/15) → −0.079 (p 0.0020, 3/15); rewarded R3 p 0.018 → 0.030.
- NE PL pooled: R1 −0.103 → −0.102, hist_sum −0.261 → −0.260 (p 0.0078 both); unrewarded R2 0/9 → 1/9 positive.

Over all 6,048 FIP rows of the history summary (every window, nuisance, covariate set, convention), 148 cross 0.05
and 50 change sign; the largest change of a mean is 0.022.

## Not compared

624 stored tables in development or equivalence folders have no rerun counterpart (as in rerun 1).

## Alternative explanations

- The lick-pair drop could hide a lick alignment error; against that, the smoothed new rate reproduces rerun 1
  (0.334 vs 0.311 inside bouts, 0.508 vs 0.505 overall).
- The NE fit-set gain could be a change in the fits; the session values are identical, so it is the statistic.
- Exact Wilcoxon p values with 9–15 mice move in steps; most crossings outside Fig 2d and 3c,e are one step.
