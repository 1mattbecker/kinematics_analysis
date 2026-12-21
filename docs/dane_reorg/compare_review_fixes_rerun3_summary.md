# Rerun 3: Fig 6e option (iii), Decision 1, the slow band (2026-12-21)

Branch `remote/dane-r-review-fixes`. Outputs: `scratch/dane/review_fixes/rerun3/` (logs, `panel_headlines.csv`,
`panel_table_all_rows.csv`, `counts_diff_r2_r3.md`, `compare_r2_r3.csv`, `crossings_r2_r3.csv`, `checks/`).
Script: `scratch/dane/review_fixes/tools/rerun3.sh` (rerun 2's, other output folder). Stages ran at 037a410; three
small fixes found while checking (2223613, e0f4021, adea16a) touch only display / count columns and were applied
to the rerun-3 tables after the run from the run's own records (`rerun3/logs/posthoc.txt`). All 11 stages, both prep
steps and all 11 panel scripts exited 0.

Three causes, kept apart below:

1. **Option (iii)** (Matt 2026-12-21): the session grid starts 30 s before the first go cue
   (`fip_sessions.GRID_LEAD_S`); photometry is missing before its first stored row; ME and licks are present.
2. **Decision 1** (Fig 2d): zero-lag r with licking uses a Gaussian (SD 0.1 s, unit area) at the kept lick times.
3. **Slow band**: main stage 3 bands 30 s–2 min … 0.5–2 s with the filter; 2–10 min only as a mouse-level supplement.

Decision 3 (auto water): nothing changes (below).

## Option (iii)

### What the loader does

`shared/fip_sessions._read_one` builds the stored grid exactly as before (photometry z over the stored samples), then
prepends `n_lead` samples so the grid starts on a sample 30 s before the first go cue. `n_lead` = 581 in every
session (the stored photometry starts 0.95 s before the first cue, so 29.05 s are added). The record carries
`n_lead`; `stored_slice`, `stored_mask`, `crop_to_stored` and `roll_stored` serve the consumers. ME is binned on the
whole grid but scaled (floor and SD) on the stored span only (`motion_energy.normalise_me(ref=)`,
`me_on_grid(n_lead=)`); ME onsets are detected on the stored span only. `cache_fingerprint` includes
`GRID_LEAD_S` and the scale span, so every settings-keyed cache (m9 records, stage 3 records) has a new key.

### Requirement 1: photometry z

Identical. Over the 258 m9 records (557 channels): max |z(rerun 3, stored span) − z(rerun 2)| = **0**, NaN pattern
identical, the lead all NaN. Over every session of the asset (296 sessions, 662 channels, loader with GRID_LEAD_S 0
and 30): max |Δz| = 0, dF/F identical, lead all NaN (`rerun3/checks/records_r2_r3.csv`, `z_all_sessions.csv`).
Grid times of the stored span differ by 6.7e-16 s.

### Requirement 2: ME scale, onsets, other grid quantities

- ME on the stored span: max |Δ| = 0 (258 records), same NaN pattern; ME onsets identical; lick rate identical;
  trial tables identical.
- ME in the lead: present in 578.7 of 581 samples on average (one session has no video there).
- The wrapper's 0.0002 (rerun 2, deliverable E): the wrapper (`rerun2/fig6e_first_trial/extgrid/`) scaled ME
  over the extended grid and detected onsets on it. Its ME differs from rerun 2's by median 0.0097, up to 0.34 per
  session; it added a median of 3 onsets per session (−14 to +12). Rerun 3 keeps both on the stored span. Rerun 3 vs
  the wrapper, all 160 rows of `outcome_coding/methods_summary`: max |Δ mean| 0.00047 (matching), 0.00009
  (covariates), ≤ 0.000008 (kernels), 0 (no covariates); every p and mice-positive identical. The remaining
  stored → rerun 3 differences (≤ 0.0014 for the default kernel, 0.0033 for the non-outcome kernel) are the review
  fixes between the stored outputs and rerun 2, as the "no covariates" column already showed (stored vs (ii) 0.0001).
- **What does change on the stored side (report, not fixed).** A window that starts just before the stored start
  now reaches measured ME in the lead. The first trial's pre-cue window (it starts 0.05 s before the stored start)
  had a value before from its in-grid part and now includes that ME sample: trial table `signals.parquet`
  `baseline_precue` of trial 0 for ME, 717 rows (bottom 257, side 230, whisker pad 230; median |Δ| 0.010, max 0.23);
  stage 5 `me_pre` of trial 0, 88 trials. These had a value in rerun 2, so strictly they did not lose their first
  trial. The alternative is to mask ME to the stored span for window measures and keep the lead only for the
  kernel's lags. Photometry windows are unaffected, because photometry is missing in the lead.

### Requirement 3: lick rate, trials, bouts, clocks, caches

- Lick times, kept licks, trial tables and bout masks are unchanged (they are times, not grid samples). Grid lick
  rates match on the stored span (max |Δ| 0). The lead holds 636 licks (135 of 258 sessions, up to 26 in one).
- The lead never enters a correlation, coherence or spectrum: stage 2 crops to the stored span (non-lick pairs
  identical to rerun 2 in every column); stage 2 supp uses `crop_to_stored`; stage 3 band and xcorr traces are
  cut to the stored span; shift nulls draw on the stored length and roll within it (`roll_stored`), so every draw
  equals rerun 2's. In fits, a lead row can enter only if all its regressors and its target are present.
  Photometry targets are missing there. The reverse model's lagged DA / NE always reach a missing lead sample
  (checked: 0 lead rows with every lag present in 106 pair sessions).
- Session lengths, onsets per minute, missing-sample counts and window-set seconds are counted over the stored span.
  Two counts that missed this (`kernel_iti_counts.grid_s` +29.05 s; the reverse-fairness "lick-free" n_samples +44 to
  +501 per session, fits unaffected) were fixed (e0f4021, adea16a) and patched in the rerun-3 tables.
  `encoding_model.slow_example` is now cropped (2223613); its example session changed from 818586_2025-12-22 to
  818585_2026-01-06, because the median "ME after task" moved by 3e-5.
- Clock: the stored grid keeps `t0 + i/fs` with the first go cue on a sample; the lead extends it backwards on the
  same samples.

### Requirement 4: rows regained (n before → after)

`rerun3/counts_diff_r2_r3.md` has every counts table; the main lines:

| Stage / section | Before (rerun 2) | After (rerun 3) | Regained |
|---|---|---|---|
| Stage 4 kernel / methods rows (Fig 6e) | 216,932 rows, 111,585 trials | 217,356 rows, 111,804 trials | the first kept trial: 424 rows, 219 sessions, 15 mice |
| Stage 6 pre-cue level, DA latNAcc | 217,195 | 217,649 | 454 site-trials (one per site-session), 15 mice |
| Stage 6 pre-cue level, NE PL / DA medNAcc / ME | 69,939 / 31,370 / 124,635 | 70,081 / 31,432 / 124,892 | 142 (10 mice) / 62 (2) / 257 (258 sessions) |
| Stage 6 fip_19 inclusion, latNAcc / PL / medNAcc / ME | 198,872 / 63,312 / 29,349 / 113,991 | 199,269 / 63,434 / 29,408 / 114,215 | first trials |
| Stage 6 ME lag bins without video (removed) | 1,951 site-trials | 1,067 | 884 |
| Stage 6 supp T10 C movement lag bins without ME (removed) | 1,445 rows, 257 sessions, 15 mice | 86 rows, 1 session | lag bins up to 60 s back reach the lead |
| Stage 6 supp T10 C1 fit rows | 244,776 (123,910 trials) | 246,646 (124,855) | 1,870 rows |
| Stage 6 supp T1 tails | 287,134 | 287,730 | 596 |
| Stage 3 lag-edge rows dropped (all fits) | 100 per session (25,800) | 20 per session (5,160) | 80 rows (4 s) at the start of each of 258 sessions |
| Stage 3 kernel-window "invalid" samples | 24,252 | 6,966 | in trial +14,960; "neither" 0 → 2,322 |
| Stage 3 reverse window, in-trial test samples | 3.849 M | 3.856 M | ~7,500 |
| Stage 1 first trial's instructed / context event | baseline window 0.05 s off the grid (missing) | has a value | ~1 event per session (12 sessions checked); counts identical |
| iso_control tail rows | 262,184 | 262,703 | stage 6's |
| Stages 2, 5, trial table, panels | — | identical counts | — |

Panel 3d fits its own kernel and its counts are identical (its values move ≤ 0.004).

### Fig 6e

Rerun 3 returns Fig 6e to the stored values (deliverable E's (iii) column), e.g. PL no covariates 0.0801 / p 0.055 /
7/9 → 0.089 / p 0.020 / 8/9 (stored 0.0890 / p 0.020 / 8/9); latNAcc default kernel −0.0656 / p 0.28 → −0.0482 /
p 0.52 (stored −0.0481 / p 0.56).

## Decision 1 (Fig 2d)

- a. `signal_relations.lick_gauss`: a unit-area Gaussian (SD `corr_lick_sd_s` 0.1 s) at each kept lick
  (`trial_table.kept_licks`, 40 ms refractory, choice lick kept), summed at the grid times. It is truncated at ±5 SD
  (±0.5 s, `corr_lick_truncate_sd`), and the truncated tails are dropped without renormalising (mass lost < 6e-7).
  It replaces the L-1 rate only in the four zero-lag measures of a lick pair (`r0`, `r0_null_sd`, `r0_effect`,
  `p_r0`), with the same shifts and masks. `corr_lick_sigma_s` was removed. The L-1 r0 is kept as `r0_binrate`
  (equal to rerun 2's r0). Peak r, lags and coherence of the lick pairs still use the L-1 rate.
- c. The Fig 2d example (`signal_relations.plot_example`) draws licks as ticks at the kept lick times, with no rate line.
- d. Lick peak-lag rows: not in the headline or panel table (`panel_table_rerun3.md`); they stay in
  `panel_table_rerun3_all_rows.csv`.
- e. Inventory below (no code change).
- f. Against the bin-then-Gaussian reference (`rerun2/l1_lick_versions_summary.csv`, Gaussian SD 0.1 s on the binned
  rate), mouse means:

| Pair | Mask | Rerun 2 (L-1) | Rerun 3 (Gaussian at lick times) | Bin-then-Gaussian | Rerun 3 − reference |
|---|---|---|---|---|---|
| DA latNAcc × lick | all | 0.254 | 0.510 (15/15) | 0.508 | +0.002 |
| DA latNAcc × lick | in bouts | 0.011, p 0.055, 11/15 | 0.346, p 6e-5, 15/15 | 0.334 | +0.012 |
| NE PL × lick | all | 0.157 | 0.320 (9/9) | 0.319 | +0.001 |
| NE PL × lick | in bouts | 0.005, p 0.65, 4/9 | 0.078, p 0.039, 7/9 | 0.076 | +0.003 |
| ME × lick | all | 0.281 | 0.548 (15/15) | 0.547 | +0.002 |
| ME × lick | in bouts | 0.072, 14/15 | 0.223, p 6e-5, 15/15 | 0.216 | +0.007 |

Only the stage 2 lick-pair rows move: 16 of 164 rows of `corr_summary` (r0, r0_effect, p and mice positive of the
8 lick-pair × mask rows), plus the per-session and per-mouse lick rows. No other stage 2 row changes.

### Event-aligned lick-rate curves drawn from the grid trace (inventory, no change)

Matt's rule (2026-12-21): an event-aligned lick-rate curve is a histogram of lick times relative to the event, with a
bin edge on the event and no smoothing. Each place below instead averages the 50 ms grid trace
(`movement_kernel.lick_rate`, nearest-bin counts × fs) around an event:

| File:line | Event | What | Where it appears |
|---|---|---|---|
| `analysis/outcome_coding_supp.py:843` (`_p6c_session`; trace `_lick_rate_smoothed`, :834) | choice | lick rate by RPE group, 0–2 s mean per mouse | Fig 6c (`fig/paper_2026_12/panel_6c.py:49`, `fig6.py:201`) |
| `analysis/precue_state_supp.py:1834` (`post_outcome`, T5; trace `_lick_series`, :1916) | outcome, cut at next go cue | rewarded vs unrewarded | stage 6 supp T5 |
| `analysis/precue_state_supp.py:1960` (`panel_4b_tables`) | outcome, cut at next go cue | rewarded vs unrewarded, window means and tests | Fig 4b (`panel_4b.py:49`, `fig4.py:174`) |
| `analysis/precue_state_supp.py:2714` (`_t10_session_job`, R1) | outcome | unrewarded by post-outcome lick count, rewarded | stage 6 supp T10 R1 |
| `fig/wip_2026_12_14/fig_tail_deck.py:460` | outcome | centred 0.5 s running mean | WIP deck only |
| `fig/paper_2026_12/common.py:84`, `:89` (`lick_rate`, `lick_rate_smoothed`) | — | helpers for such curves; no paper panel calls them | — |

Not listed: fits that take the grid trace as a regressor (stage 3, stage 4 kernels, `common.kernel_prediction`,
`fig3.py:221`; fits keep the L-1 rate), lick counts in windows counted from lick times
(`precue_state_supp.py:2745`), stage 2's zero-lag r (item a). Paper Fig 2a (`fig2.py:68`) still draws the grid
lick rate as a session trace.

## Decision 3 (auto water)

Matt 2026-12-21: "this is all handled appropriately. i don't think we can penalize our analysis simply because the
model didnt use the autowater in model fitting." Nothing changes. The Su ΔL default stays earned; the panel table's
Supp Su rows show earned with the delivered value in brackets (DA 0.264 / p 0.00031 / 13/15 [delivered 0.211 /
p 0.00085 / 12/15]; NE 0.414 / p 0.0039 / 9/9 [0.386]). Identical to rerun 2.

## Slow band (stage 3)

### a. Main bands with the filter

`encoding_model.Settings.band_estimator` = "filter" (default; `signal.band_corr_with_null`, edge samples removed as
rerun 1) or "multitaper". Main bands: 30 s–2 min, 8–30 s, 2–8 s, 0.5–2 s, for raw, E+L and E+L+M, with the session
shift null. Mouse mean r / p / mice positive / sessions with p < 0.05 (of 106), against deliverable C's "Rerun 1"
column. Two scratch runs of the covariance section separate the causes (`rerun3/checks/bands/`):
"rerun 2 grid" = filter with GRID_LEAD_S 0 (current code), and "multitaper" = rerun 3's grid with the multitaper.

| Trace | Band | Rerun 1 | Rerun 3 | Rerun 3 − rerun 1 | Filter, rerun 2 grid | Multitaper (rerun 3 grid) |
|---|---|---|---|---|---|---|
| raw | 30 s–2 min | 0.263, p 0.004, 9/10, 86 | 0.263, p 0.004, 9/10, 86 | 0 | 0.263 | 0.277 |
| raw | 8–30 s / 2–8 s / 0.5–2 s | 0.280 / 0.278 / 0.126 | same | 0 | same | 0.282 / 0.283 / 0.130 |
| E+L | 30 s–2 min | −0.032, p 0.13, 2/10, 51 | −0.036, p 0.19, 3/10, 46 | −0.004 | −0.034, p 0.13, 2/10 | −0.036, p 0.16 |
| E+L | 8–30 s | 0.019, p 0.70, 6/10, 62 | 0.021, p 0.70, 6/10, 64 | +0.002 | 0.018 | 0.016 |
| E+L | 2–8 s | 0.025, p 0.32, 7/10, 72 | 0.025, p 0.32, 7/10, 71 | 0.000 | 0.025 | 0.023 |
| E+L | 0.5–2 s | −0.012, p 0.19, 2/10, 77 | −0.011, p 0.19, 2/10, 79 | +0.001 | −0.012 | −0.012 |
| E+L+M | 30 s–2 min | +0.008, p 0.32, 4/10, 33 | −0.005, p 0.56, 3/10, 29 | −0.012 | +0.006, p 0.32, 4/10 | +0.005, p 0.32 |
| E+L+M | 8–30 s | 0.061, p 0.014, 8/10, 49 | 0.060, p 0.037, 8/10, 48 | −0.001 | 0.060, p 0.020 | 0.055, p 0.049 |
| E+L+M | 2–8 s | 0.068, p 0.006, 9/10, 73 | 0.068, p 0.006, 9/10, 75 | 0.000 | 0.067 | 0.065 |
| E+L+M | 0.5–2 s | 0.032, p 0.020, 8/10, 61 | 0.033, p 0.020, 8/10, 60 | +0.001 | 0.032 | 0.033 |

- Raw is identical to rerun 1.
- With rerun 2's grid, the filter gives rerun 1 within 0.0025. That residual is the group-2 E/L changes (H-1 / TM-1,
  L-1, CHK-5).
- Rerun 3's own grid moves the mouse means by up to 0.012 (E+L+M 30 s–2 min, +0.008 → −0.005, a sign change near
  zero, p 0.32 → 0.56). No p crosses 0.05.
- **Per session the filter is edge-dependent.** Regaining the 4 s of residual at the start of each session (the
  lag-edge rows) moves the 30 s–2 min r by median 0.03 (E+L) and 0.04 (E+L+M), 90th percentile 0.12 / 0.15, max
  0.43 / 0.49. It moves by > 0.05 in 39 and 44 of 106 sessions. In one session E+L moves 0.165 → 0.350, and
  restoring rerun 2's missing first 100 samples returns it to 0.165. Faster bands move ≤ 0.056.
- The multitaper on the same traces moves ≤ 0.02 per session in every band, including 2–10 min
  (`rerun3/checks/bands/session_edge_dependence.csv`).
- The mouse means survive because these per-session jumps have no consistent sign.

### b. 2–10 min supplement

The 2–10 min band left every main table and figure. Stage 3 writes `bands_slow_supp.csv` (mouse level: r, p,
mice positive, mice with |r| ≥ 0.1, both estimators), `bands_slow_supp_mice.csv` and `timescales_slow_supp.png`
(per-mouse values, three traces, dotted |r| = 0.1, filter and multitaper side by side). The multitaper is
described there as a control for the filter's edge dependence. Values:

| Trace | Filter | Multitaper |
|---|---|---|
| raw | 0.069, p 0.43, 5/10; 7/10 mice with \|r\| ≥ 0.1 | 0.105, p 0.28, 6/10; 7/10 |
| E+L | −0.087, p 0.010, 1/10; 3/10 | −0.089, p 0.037, 2/10; 5/10 |
| E+L+M | −0.056, p 0.084, 3/10; 4/10 | −0.019, p 0.70, 4/10; 5/10 |

Per session the filter's 2–10 min r moves by median 0.17–0.20 between rerun 2's grid and rerun 3's (max ~1.0). The
multitaper's moves by ≤ 0.02.

### c. Other bands or timescales slower than 2 min (inventory, no change)

| File:line | Band / timescale | Estimator | Where it appears |
|---|---|---|---|
| `analysis/iso_control.py:158–159` (used at :558) | "<0.01 Hz" (> 100 s) | zero-phase 2nd-order Butterworth low-pass per finite run, mirrored extension (BAND-1) | `iso_control/bands_*` (supporting; iso bands tables) |
| `analysis/iso_control.py:160, 551–557` | "< 0.05 Hz (beta fit band)" | same | `iso_control/bands_*`, beta-clip counts |
| `analysis/iso_control.py:172, 553–555` | < 0.05 Hz | same | DA inversion gain |
| `analysis/encoding_model.py:1722` (`slow_example`) | < 1/120 Hz | same, 120 s mirror | `slow_example.csv` (no figure reads it) |
| `analysis/encoding_model.py:166, 254` (`SLOW_BAND`) | 2–10 min | filter and multitaper | the supplement above |
| `analysis/precue_state.py:149–150, 160–161, 168, 177` | reward-history τ up to 600 s; tail τ to 120 s | exponential kernels over events (not a band) | stage 6 τ scans (Fig 4–5, 7) |
| `analysis/precue_state.py:991–1003` | `exp+resp+2back+drift` | linear drift term | stage 6 tail-model variant |
| `analysis/trial_coupling.py:658` | 50-trial running median removed | running median over trials | stage 5 detrended coupling |
| `analysis/trial_coupling.py:147` | `drift` (position in session) | linear covariate | stage 5 covariate sets |
| `analysis/residual_coupling.py:112` (legacy) | 2–10 min | `band_corr_with_null` | not run by any stage |

Stage 2's coherence bands start at 1/51.2 Hz (51 s), so none is slower than 2 min. Iso bands are identical to rerun 2
(max |Δ| 5e-12).

## Comparison rerun 2 → rerun 3

### The 98 headline rows

`rerun3/panel_headlines.csv` (rerun 2's format plus `r3`, `r2_to_r3`, `cause_r2_to_r3`); `panel_table_rerun3.md`.
60 of 98 rows change. Unchanged: Fig 1, Fig 4b, Fig 6c, Fig 6f, Fig 7c, Fig 7d, Supp Su, Supp laterality, Supp
switch, two of Fig 4c–f and Fig 5d each. Flagged rows (sign change, p crossing 0.05 or mice positive):

| Panel | Row | Rerun 2 | Rerun 3 | Flag | Cause |
|---|---|---|---|---|---|
| Fig 2d | DA latNAcc × lick r0, inside bouts | 0.0109 / p 0.055 / 11/15 | 0.346 / p 6.1e-5 / 15/15 | p crosses 0.05 | Decision 1 |
| Fig 2d | ME × lick r0, inside bouts | 0.0716 / p 0.00085 / 14/15 | 0.223 / p 6.1e-5 / 15/15 | mice positive | Decision 1 |
| Fig 2d | NE PL × lick r0, inside bouts | 0.0049 / p 0.65 / 4/9 | 0.0784 / p 0.039 / 7/9 | p crosses 0.05 | Decision 1 |
| Fig 6e | PL no covariates, post, RPE unrew | 0.0801 / p 0.055 / 7/9 | 0.089 / p 0.020 / 8/9 | p crosses 0.05 (back to stored) | option (iii) |
| Fig 6e | latNAcc default kernel, post, RPE unrew | −0.0656 / p 0.28 / 5/15 | −0.0482 / p 0.52 / 6/15 | mice positive (back to stored) | option (iii) |
| Supp NE partition | unrewarded, shared | 0.00565 / p 0.074 / 7/9 | 0.00613 / p 0.098 / 6/9 | mice positive | option (iii) |

The other 54 changed rows move by small amounts: Fig 3b ≤ 0.002, Fig 3c,e ≤ 0.002, Fig 3d ≤ 0.004, Fig 4c–f
≤ 0.003, Fig 5c/5d ≤ 0.001, Fig 6d ≤ 0.002, Fig 6e (to the stored values) ≤ 0.018, Fig 7e ≤ 0.0005, Supp joint
≤ 0.003, NE partition ≤ 0.0005. The three Fig 2d "all time" lick rows roughly double, as expected under Decision 1.

### Every panel-table row (2,600)

1,215 change. Flags beyond the headline rows (`panel_table_rerun3_all_rows.csv`):

- Decision 1: lick r0 / r0_effect inside bouts, DA latNAcc and NE PL (p crosses 0.05) and DA medNAcc (2 mice; sign
  change −0.004 → 0.274).
- Option (iii), p crossings:
  - Fig 3e supporting: gap_4.5 lead-limited PL offset_task, p 0.055 → 0.039.
  - Fig 6e: latNAcc "ME post + pre + licks", trial_frac, post, RPE unrew, p 0.022 → 0.064.
- Option (iii), sign changes near zero (|r| < 0.02, p > 0.7): three stage 4 latNAcc change / RPE rew rows.
- Lag clusters: matched on start and end (the table numbers clusters by position, and one-sample clusters
  appearing or disappearing renumber the rest). The 96 significant clusters are identical in both runs. Four
  small non-significant ME cue clusters (p 0.40–0.75) are gone and three new ones appear (p 0.64–0.76).

### Every stage table (non-panel rows)

`rerun3/compare_r2_r3.csv`: reorg tables changed 361, identical 310, new 2 (the slow supplement); panels changed 27 /
identical 38; trial table: `signals.parquet` (the 717 trial-0 ME baselines above). `rerun3/crossings_r2_r3.csv`: 540 p
crossings, 1,198 sign flips and 542 mice-count changes across all tables. Most are per-session or per-mouse rows.

- 253 of the p crossings are per-session or per-mouse stage 2 lick-pair rows (Decision 1).
- 95 are per-session stage 3 band rows (the filter replaces rerun 2's multitaper, plus the edge dependence above).
- 120 are per-session and per-mouse stage 6 supp cue / pre-cue RT rows.
- 47 are in summary tables. They have p near 0.05 on either side:
  - stage 4 `kernel_summary` (10 rows, kernel-predicted / residual slopes) and `methods_summary` (2);
  - stage 4 supp `floor_q_tests` (3) and `floor_tests` (1, ME unrewarded tail p_vs_1 0.042 → 0.13);
  - stage 6 supp `t10_c_summary` (16, mostly the shift-control realisations, whose fit rows changed);
  - stage 6 `sens_streak_resp_summary` / `streak_obs_vs_pred_summary` (4);
  - stage 6 supp `cue_rt_summary` (2) and `tonic_phasic_summary` (1, latNAcc RT ~ cue response, RT > 0.3 s,
    p 0.025 → 0.058);
  - stage 3 `reverse_window_clean_vs_default` (2), `sensitivity` (1), `kernel_fit_sets` (1);
  - `kick_kernel_bands_summary` (1), stage 4 supp `summary` (2), `switch_check_summary` (1).

  All of these come from option (iii): the first trial, and early trials whose lag windows reach before the stored
  start. Decision 1 and the slow band do not reach them.
- One summary statistic moves a lot: the stage 6 two-exponential "exp2_tau2, median over mice". latNAcc 93.9 → 37.1 s;
  medNAcc 174 → 97 s. The second component's amplitude is near 0 in most mice (|a2| < 0.03), so τ2 sits on grid
  values. Three mice changed grid value (816212 69 → 37 s, 818580 600 → 20 s, 816214 128 → 174 s), and that moves
  the median of 15. The reward-kernel single-exponential τs move ≤ 1.4 s.

### Non-panel rows tracked in rerun 2

- Deliverable C bands: above (slow band a).
- Iso bands: identical (≤ 5e-12).
- L-1 per mouse:
  - stage 2 lick r0: Decision 1 table above;
  - stage 3 effectors (`R2_lick`, `unique_lick`, DA 13 / NE 7 mice): identical;
  - stage 3 variance "L added last": DA 0.0405 → 0.0401, NE 0.00858 → 0.00858.
- Deliverable E (Fig 6e): above.
- Deliverable F (auto water): no change (Decision 3).

## Alternative explanations

- The Fig 2d inside-bout lick correlations now look strong, but they depend on the lick trace's shape. The
  Gaussian spreads each lick over ±0.5 s, so it correlates with any slow signal that rises during bouts. The L-1
  rate (kept as `r0_binrate`) gives ~0.
- Fig 6e's return to significance for PL "no covariates" is the first kept trial of 219 sessions (424 rows) entering
  the fit. Its p sits near 0.05 (0.020 vs 0.055), so it depends on a few hundred rows.
- The E+L+M 30 s–2 min sign change is a per-session edge effect of the filter averaging out, not a change in the data.

## Independent check A: loader and code (2026-12-21)

A second agent rechecked the option (iii) claims with its own code (`scratch/dane/review_fixes/rerun3_check_a/`).
Checks B (reported numbers) and the band-filter edge diagnostic (`scratch/dane/review_fixes/band_edge2/`) were still
running when this was written.

Confirmed:

- Stored span, 258 sessions (15 mice, 568 channels): z, dF/F, ME, raw ME, ME onsets and lick rate identical to the
  grid without a lead (max |Δ| 0, same NaN pattern); `n_lead` 581 everywhere; first stored sample 0.95 s before the
  first go cue.
- The lead holds measured ME on the right clock: 33 sessions (all 15 mice), best lag 0 in the 32 with video in the
  lead (r ≥ 0.9997 at lag 0), no held or interpolated values; 818580_2025-11-17 has no video there and is NaN.
- First-trial ME windows: 717 `baseline_precue` rows change, trial 0 only, ME only (bottom 257, side 230, whisker pad
  230; median |Δ| 0.0099, max 0.234); the window had 19 of its 20 samples before and has 20 now (by hand on 7
  sessions). No photometry value changes in any column of `signals.parquet` (672,173 rows). Stage 5: 88 trial-0 rows,
  `me_*` columns only.
- Post-run patches: `git diff 037a410..f89d7af -- code/dane` can change only the three patched tables; the patched
  values equal the head code's (`grid_s` in all 258 sessions, "lick-free" `n_samples` in 8 of 106, `slow_example`).
- Stage 2 non-lick pairs identical in every column; lick pairs change only `r0`, `r0_null_sd`, `r0_effect`, `p_r0`.
- Every changed default belongs to option (iii), Decision 1 or the band decision; none for auto water.

Not in the builder's report:

- The six `<window>_bs` ME columns of trial 0 also change (641 rows, max 0.143): they subtract `baseline_precue`.
- Stage 1 values change, not only counts: the first trial's event has its baseline window on the grid now (19 of 20
  photometry samples), so that event enters the DA and NE averages. Session values move by up to 0.033
  (`movement_values`) and 0.207 z (`context_values`), mouse values by up to 0.0098 and 0.069, `headline.csv` means by
  up to 0.0167.
- Stage 5 `coupling_summary`: `p_change` moves in 10 rows (up to 0.078) and `partial_p` in 1, from the 88 first trials.
- Stage 6 lag bins reach ME in the lead for trials other than the first: non-first trials whose go cue is within
  10 / 20 / 30 / 50 / 60 s of the stored start: 153 / 431 / 724 / 1,295 / 1,583 (258 ME sessions). Nothing within 5 s
  except trial 0.
- Lead sample 0 is a half bin (ME is cut at exactly −30.0 s, so it averages 12–13 frames instead of 25); it matters
  only to windows that reach 30 s back.

To fix before the merge (none changes a fit or a headline):

- `kernel_fits.csv` `missing_fit` for `me_nonout` / `me_lick_nonout` counts the lead (`encoding_model.py:1079`; the
  "nonout" fit set is `valid & ~post`, index-based): 0 → 514–581 in all 1,114 rows. The fits drop those rows.
- `n_grid` in stage 2 `effector_sessions.csv` and stage 3 `effectors_sessions.csv` includes the lead (+581).
- Legacy modules that no stage runs (`signal_correlation`, `residual_coupling`, `task_regression`, `transients`,
  `movement_responses`, `iti_kernel_prediction`) call `load_sessions(window="stored")` and would receive the lead
  unguarded: shift nulls would wrap it in and durations would be 29.05 s too long.
- `band_samples_<trace>` changed meaning (longest common run → present samples; `band_longest_run_<trace>` is new,
  `band_left_out_<trace>` is gone). To be noted in the ledger.

Not checked by A: a full rerun of stage 3 against the patched tables; the 38 sessions outside the 258 ME records.

## Independent check B: reported numbers (2026-12-21)

A third agent recomputed the reported numbers from the stage outputs and, for Fig 2d, from the records with its own
Gaussian lick trace (`scratch/dane/review_fixes/rerun3_check_b/`).

Confirmed:

- Fig 2d zero-lag r with licking, own Gaussian on kept licks (258 sessions, 815 session × channel rows): all time
  DA 0.5100, NE 0.3199, ME 0.5485 (15/15, 9/9, 15/15); inside bouts DA 0.3456 (p 6.1e-5, 15/15), NE 0.0784
  (p 0.039, 7/9), ME 0.2231 (p 6.1e-5, 15/15). Inside bouts the per-session values equal the stage's to 3e-14.
  `r0_binrate` equals rerun 2's r0 in all 1,630 rows. Of the 164 `corr_summary` rows only the 16 lick rows move.
- The 98 headline rows: 60 change. The three non-lick flagged rows recomputed from the per-mouse tables: Fig 6e PL
  "no covariates" RPE unrew 0.0801 / p 0.055 / 7/9 → 0.0890 / p 0.020 / 8/9 (stored 0.0890 / p 0.020 / 8/9); Fig 6e
  latNAcc default kernel −0.0656 / p 0.28 / 5/15 → −0.0482 / p 0.52 / 6/15 (stored −0.0481 / p 0.56 / 6/15); NE
  partition unrewarded shared 0.00565 / p 0.074 / 7/9 → 0.00613 / p 0.098 / 6/9.
- Row counts of stages 3, 4, 6 and 6 supp as reported; stage 5 and the panel counts identical.
- Slow-band supplement: the mouse-level table recomputed from `bands_slow_supp_mice.csv` equals `bands_slow_supp.csv`;
  `bands.csv` has the four main bands only and equals `checks/bands/bands_four_way.csv`; both figures show what they
  should (`timescales.png` has no x-axis title).
- Panel table: 1,215 of 2,600 rows change; 7 p crossings (4 Fig 2d lick rows, Fig 6e PL "no covariates", Fig 3e
  lead-limited gap_4.5 PL, stage 4 latNAcc "ME post + pre + licks"); 5 sign changes (DA medNAcc lick in-bout r0 and
  r0_effect, three near-zero stage 4 latNAcc rows).

Not in the builder's report, or different from it:

- Stage 2 supp counts are not identical: transients solo 148,022 → 148,023, with partner 98,990 → 98,989; `tr_numbers`
  moves in 24 of 34 rows (max |Δ| 3e-4). Cause not found yet.
- Four panel rows exist in rerun 2 and not in rerun 3, all in `outcome_coding/lag_clusters.csv` for ME around the cue
  (p 0.40–0.75): these are the non-significant clusters the comparison lists as "disappeared" (no row appears).
- Fig 2d "all time" r standardises each trace on its own finite samples; with NaN in z this differs from a pairwise
  Pearson r in three sessions (808057_2025-09-17 by up to 0.029). A convention, not an error; mouse means agree to
  4 decimals.
- Stage 6 two-exponential fits: τ2 changed in 5 site-mice and τ1 in 8; medians latNAcc τ2 93.9 → 37.1 s and τ1
  6.03 → 4.94 s, medNAcc (2 mice) τ2 174.2 → 97.1 s and τ1 16.7 → 10.5 s. The second amplitude is near 0 in rerun 2
  for most of these mice but not in rerun 3 for 818580 (a2 0.18 against a1 0.42) and 818585, so "amplitude about 0"
  does not explain all of it. The single-exponential τ moved in one mouse and its median did not. No headline row
  uses τ1 or τ2.

Not checked by B: the Fig 3e gap_4.5 and stage 4 covariate crossings from per-mouse tables; any stage rerun.

## Band-filter edge diagnostic (2026-12-21; decision open with Matt)

`scratch/dane/review_fixes/band_edge2/` (figures in `fig/`, tables `table_i` … `table_iv`, scripts in `tools/`).
Stage 3's covariance section was rerun on both grids with the exact inputs of the main-band call saved; method A on
the saved traces reproduces the stage's per-session r and p exactly.

Mechanism (E+L, 30 s–2 min). `sosfiltfilt` with default padding starts the filter as if the signal had always sat at
the edge sample's value; the 30 s–2 min band-pass turns that offset into a transient that peaks about 15 s in and
lasts 2–3 min. In three sessions with large changes the first 2 min (2.7 % of samples) carry 8–121 % of the sum of
products; with the first and last 2 min dropped the two grids agree (0.160 / 0.161, 0.083 / 0.086, −0.001 / 0.001
against 0.165 → 0.350, −0.224 → 0.205, 0.409 → 0.030). The 4 regained seconds also hold large real residuals (DA
5.4–8.6 z about 1.5 s after the stored start in those sessions, i.e. about 0.5 s after the first go cue), so the
start of the session is itself unusual; the mirror pad alone still shows 6–11 SD at the start in 2 of 6 traces.

Methods compared on all 106 sessions: A current; B = A, then drop one period of the band's low cutoff at each end of
each filtered run (120 s for 30 s–2 min); C = mirror pad (`sosfiltfilt_even_runs`); D = C + trim; MT = multitaper.

| 30 s–2 min | A | B | C | D | MT |
|---|---|---|---|---|---|
| per-session \|Δr\| between grids, E+L: median / max / sessions > 0.05 | 0.029 / 0.429 / 39 | 0.001 / 0.010 / 0 | 0.006 / 0.058 / 1 | 0.001 / 0.005 / 0 | 0.001 / 0.007 / 0 |
| same, E+L+M | 0.037 / 0.490 / 44 | 0.001 / 0.007 / 0 | 0.004 / 0.056 / 1 | 0.001 / 0.006 / 0 | 0.001 / 0.008 / 0 |
| agreement with MT across sessions (correlation), E+L / E+L+M | 0.916 / 0.858 | 0.987 / 0.981 | 0.974 / 0.969 | 0.987 / 0.982 | – |
| mouse level, raw | 0.263, p 0.004, 9/10 | 0.270, p 0.004, 9/10 | 0.272, p 0.004, 9/10 | 0.270 | 0.277 |
| mouse level, E+L | −0.036, p 0.19, 3/10 | −0.041, p 0.105, 2/10 | −0.031, p 0.16, 2/10 | −0.041, p 0.105 | −0.036, p 0.16 |
| mouse level, E+L+M | −0.005, p 0.56, 3/10 | 0.000, p 0.23, 3/10 | 0.010, p 0.56, 4/10 | 0.000, p 0.23 | 0.005, p 0.32 |
| data dropped per session | 0 | 240 s (5.3 %) | 0 | 240 s | 0 |

Faster bands: under B every band moves ≤ 0.004 at mouse level against A and no p crosses 0.05 (E+L+M 8–30 s stays
p 0.037); B drops 60 / 16 / 4 s per session in the 8–30 s / 2–8 s / 0.5–2 s bands. 2–10 min for reference: A moves by
median 0.20 per session between grids (98 of 106 sessions > 0.05); B with a 600 s trim ≤ 0.04 but keeps only 2–4
periods.

The agent's recommendation is B. Not verified: other shift draws (one seed); `residual_coupling.py`'s use of the
same function; whether the large residuals in the first seconds are a photometry onset artefact or a first-cue
response the task model misses.
