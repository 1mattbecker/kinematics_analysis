# M-1 `me_task`: port of `men_00` and `men_02` (ME against the task)

_2026-12-05, branch `remote/dane-m1-me-task` (off `origin/remote/dane-movement` `fec27e4`)._

**Short version.**

- **Exact match on the 3 mice whose input is attached.** On the 3ch mice (800886, 818585, 818586;
  36 sessions), the module's output equals the notebooks' own code run on the same input: every ME
  trace, clock lag, session trace, trial table, r, null and number. The maximum difference is 0.0, or
  ≤ 4.4e-16 from summation order.
- **Saved 9-mouse numbers reproduced (labelled extra).** I ran a second input, "hybrid": the 3ch asset
  plus `DANE_bilateral` for the trial and lick tables of the 6 four-channel mice. It reproduces every
  printed number of the notebooks in scope at the printed precision. The number checks are possible
  because ME analyses read no photometry, and the trial and lick tables are identical between the
  assets (checked on one session).
- **Default run.** It runs on `DANE_bilateral` plus the full ME table: 294 sessions and 15 mice; 258
  sessions with a usable bottom camera, 231 with a usable side camera.

## 1. What was ported, input, run

`code/dane/analysis/me_task.py`. It follows the structure of `movement_responses` / `transients`:
constants; compute functions; `run(sessions)`, which returns tidy tables and does no plotting;
`plot_*(ax, res, ...)` panels and four figure assemblers; and `main(data_dir, me_root, out_dir, ...)`,
which writes tables, then PDF + PNG at dpi 150. `code/dane/fig/fig_me_task.py` calls `main`.

**Ported, by the spec's outputs:**

| Spec output | Notebook source | In the module |
|---|---|---|
| Selection: sessions with usable ME, no photometry | men_00 cells 5–6 (`mu.inventory_sessions`, `mu.load_session(s)`, `mu.normalise`) | `inventory_sessions`, `load_session(s)` (ME-only reader, 100 Hz bin-averaged grid, first cue − 30 s to last cue + 30 s), `prepare_sessions`, `coverage` |
| Lick-triggered clock check | men_00 cells 8–9 (`mu.lick_clock_check`) | `lick_clock_check`, `fig_clock` |
| ME aligned to go cue and choice by outcome | men_00 §2 (cells 11, 15) and §8 row "rewarded − unrewarded" | `outcome_conditions`, `trial_records` (cut at the next go cue), `outcome_window`, `outcome_animals`, `fig_outcome` |
| ME panel for Fig 1 | men_00 §9 panels a, c, d (cells 29–30) | `fig_summary` (bottom camera): a go cue, b choice, c per mouse |
| Pre-cue ME vs Q_chosen with the session-permutation null | men_02 §0 (`trial_table`) and §2 (`permuted`, `pearson`, `per_animal`), §4 rows r / r_null / r_excess | `q_trial_table`, `q_tables`, `permuted`, `q_correlations`, `per_animal`, `fig_q_corr` |
| Numbers table | men_00 §8 (rows above), §9 print, cell 8 print; men_02 §4 (r rows) | `numbers_table` → `numbers.csv` |

**Left out, and why.** None of these are in the spec's output list. Each could be added on the same
loaded sessions.

- men_00 §1 (all-trial averages): §2 shows the same alignment split by outcome.
- men_00 §3 (responded vs no response): not listed. Its numbers row is also left out.
- men_00 §4 (instructed and uninstructed lick bouts): ported in M-2 for the FIP pairs.
- men_00 §5 (ME events with and without licking, against a shifted-lick chance): M-2 covers ME onsets.
- men_00 §6 (ME across the session) and §7 (reward history): not listed.
- men_00 §9 panel b (the first 150 ms after the go cue at 500 Hz, onset 12 ms): it is the cue-startle
  question (M-16, `men_04`). It also needs a second full-rate read per session. If Matt wants it in the
  Fig 1 panel, it is about 30 lines.
- men_02 §1 (Q_chosen terciles) and §3 (cross-validated R² with the same permutation null): the spec
  names the correlation with the null. §3 is the natural next addition. Its saved r2_excess is
  positive in 9/9 mice for every predictor set, so it supports the same claim.

**Helpers.**

- Ported into the module from the flat code:
  - from `men_utils`: `inventory_sessions`, `load_session(s)` (ME-only, no ROI) and `lick_clock_check`;
  - from men_00 and men_02 cells: `trial_records`, `trial_table`, `permuted`, `per_animal`, the
    strip and mean ± SEM plotters.
- Used from `shared/` (checked equal to the flat originals by AST after stripping docstrings and
  annotations): `signal.zscore`, `floor_scale`, `bin_to_grid`, `peri_event_grid`, `window_mean_grid`,
  `threshold_onsets`; `stats.mean_sem`, `group_means`, `animal_means`, `wilcoxon_animals`, `stars`.
- Also used from `shared/`: `motion_energy.load_me_index` (with the video screen),
  `motion_energy_to_session` and `normalise_me(…, "floor_sd")`. I did not compare these by source
  (the flat versions also handle ROIs), but the output equality below covers them: the ME traces
  are identical.

**Input assets.**

- The notebooks' saved outputs come from the 3ch asset (a278f830) plus the 4-channel rebuild ddcccb0f.
  The rebuild is not attached.
- The notebooks' 97 sessions are the `used_in_fip05_07` rows of `inputs/me_sessions_fip_curated.csv`.
  These were the sessions of the old ME table e542022e. Copies:
  - `/root/capsule/scratch/dane/me_task/_inputs/men_sessions_97.csv`;
  - `men_sessions_3ch.csv` in the same folder (36 sessions).
- ME table: `fa56230e` at `/root/capsule/data/fip_motion_energy_aligned`. The module and the flat
  replica both read it. The video screen CSV in `shared/inputs` is byte-identical to the one the
  flat code reads.

**Runs** (from `code/dane/`, OMP/MKL/OPENBLAS threads 6, `--n-jobs 6` reader processes):

| Run | Command | Wall time |
|---|---|---|
| 3ch check | `python -m analysis.me_task --data-dir /root/capsule/data/DANE_3channels_curated --me-root /root/capsule/data/fip_motion_energy_aligned --out-dir /root/capsule/scratch/dane/me_task --sessions-file /root/capsule/scratch/dane/me_task/_inputs/men_sessions_3ch.csv --fig-name men_3ch --n-jobs 6` | 14 s |
| Hybrid (extra) | the same with `--data-dir …/DANE_3channels_curated …/DANE_bilateral --sessions-file …/men_sessions_97.csv --fig-name men_97_hybrid` (the first root that holds a session wins, so the 3ch mice come from 3ch) | 30 s |
| **Default** | `python -m analysis.me_task --data-dir /root/capsule/data/DANE_bilateral/ --me-root /root/capsule/data/fip_motion_energy_aligned --out-dir /root/capsule/scratch/dane --n-jobs 6` | 84 s (reading about 60 s) |

**Notebook code on the same input.** `/root/capsule/scratch/dane/me_task/_scripts/nb_replica.py` runs the
cells of men_00 (5, 6, 8, 11, 15, 29d, 32) and men_02 (5, 9, 13, r rows) with the flat modules on a
given input and session list, then compares the result with the module element by element. The
comparison tables are in `/root/capsule/scratch/dane/me_task/_replica/equivalence_*.csv`. The script
replaces `fu.fip_asset_roots` with the given roots and restricts the inventory to the session list.
`_scripts/cmp_saved.py` compares a run's `numbers.csv` with men_02's saved table.

## 2. n at every filter

Full logs are in `counts.csv` in each run folder. Notebook values come from men_00 cells 5–6 and
men_02 cell 5 (9 mice).

| Step | Notebook (saved) | Module, 3ch (36 sessions) | Module, hybrid (97) | Module, default `DANE_bilateral` |
|---|---|---|---|---|
| ME table | 97 sessions (old table) | 300 sessions, 15 mice | 300, 15 | 300, 15 |
| Restricted to the session list | – | 36, 3 | 97, 9 | – |
| Asset sessions (trial tables) | – | 36 | 97 | 296, 15. Not in the ME table: 816883_2026-01-08, 820688_2026-01-27 |
| ME sessions with trial and event tables | 97, 9 | 36, 3 | 97, 9 | 294, 15. 6 ME sessions have no trial tables: 808057 (08-28, 09-02, 09-25), 816883_2025-11-18, 818585_2026-02-05, 818586_2026-01-30 |
| Bottom camera usable | 88, 9 | 33, 3 (3 refused) | 88, 9 (9 refused) | 258, 15 (35 refused by the build, 1 excluded by the video screen: 816212_2025-12-23, "similarity p5 < 0.998") |
| Side camera usable | 64, 8 | 15, 3 (18 screen-excluded, 3 refused) | 64, 8 (26 excluded, 7 refused) | 231, 14 (32 excluded, 31 refused; 809487 has none) |
| Per mouse, sessions / bottom / side | 800886 5/4/4, 818585 8/7/7, 818586 23/22/4 (+ 6 4ch mice) | same 3 rows: **match** | all 9 rows equal the notebook's cell 5 table: **match** | `coverage_by_mouse.csv` |
| Clock check: session-cameras (licks) | bottom 88, side 64 | 33 (106,417), 15 (53,841) | 88 (294,479), 64 (218,392) | 258 (1,054,541), 231 (957,593) |
| Outcome, bottom: trials in sessions with ME → responded → minus auto water → rewarded / unrewarded | n/p | 15,959 → 14,227 → −137 → 6,953 / 7,137 | 44,260 → 40,237 → −379 → 18,722 / 21,136 | 125,439 → 117,111 → −1,026 → 54,550 / 61,535 |
| Outcome, side: the same | n/p | 7,095 → 6,833 → −34 → 3,250 / 3,549 | 32,335 → 30,252 → −223 → 13,778 / 16,251 | 112,184 → 105,825 → −844 → 49,037 / 55,944 |
| Outcome traces, sessions with ≥ 3 trials per condition | bottom 9 mice, side 8 (legend n) | every session with ME | every session with ME | every session with ME (258 / 231) |
| Q_chosen, bottom: sessions ≥ 100 complete responded trials (trials) | 88, 9; median 477 trials | 33, 3 (14,224 of 14,227) | 88, 9 (40,230 of 40,237); median 477 | 251, 15 (113,994); 7 sessions dropped |
| Q_chosen, side: the same | 64, 8; median 488 | 15, 3 (6,830 of 6,833) | 64, 8 (30,246 of 30,252); median 488 | 225, 14 (103,206); 6 sessions dropped |

(n/p = not printed. "Complete" = Q_chosen, log RT (RT > 0) and the three ME windows all finite.)

## 3. Numbers

**(a) 3ch mice, module against the notebooks' code on identical input** (`equivalence_men_sessions_3ch_DANE_3channels_curated.csv`).

| Item | n compared | Max \|diff\| | Result |
|---|---|---|---|
| Session list, ME traces per camera (`me_n`), lick times | 36 sessions | 0.0 | Match |
| Clock: n licks, peak lag, peak per session-camera | 48 | 0.0 | Match |
| Session traces, go cue and choice by outcome (n trials and traces) | 96 records, 67,296 / 48,096 values | 0.0 | Match |
| §2/§8 per-animal outcome ME (both cameras), §9 d per-animal | 6 + 6 + 6 | ≤ 4.4e-16 | Match |
| Q_chosen trial tables | 48 session-cameras, 105,270 values | 0.0 | Match |
| r, r_null, r_excess per session × predictor | 192 each | 0.0 | Match |
| men_02 numbers rows: mean, p, animals and sessions above 0 | 24 | 0.0 | Match |
| §8 rows rewarded − unrewarded: mean, SEM, p | 2 cameras | ≤ 1.1e-16 | Match |

The module's 3ch values (3 mice; the smallest Wilcoxon p is 0.25):

- Clock lag: bottom mean −0.018 s (range −0.04 to 0.00); side mean −0.012 s (range −0.07 to 0.14);
  0 sessions beyond ±0.15 s.
- Rewarded − unrewarded: bottom +1.007 ± 0.103, side +0.666 ± 0.131 (3/3 mice each).
- r with Q_chosen:
  - bottom: ME −2…−1 s +0.184, ME −1…0 s +0.162, pre-lick −0.170, log RT −0.399;
  - side: +0.211, +0.154, −0.145, −0.380.
- r_excess: bottom +0.182, +0.155, −0.171, −0.389; side +0.196, +0.138, −0.154, −0.377.

The saved notebook outputs print no per-mouse values for these measures (only the coverage table,
which matches). So for the 3ch mice the check is code against code on identical input.

**(b) Hybrid run (extra: the 4ch mice's trial and lick tables from `DANE_bilateral`) against the saved
9-mouse numbers.** The notebooks' code on the same hybrid input also equals the module everywhere
(`equivalence_men_sessions_97_…csv`, max 4.4e-16).

| Number (notebook print) | Notebook | Module, hybrid | Result |
|---|---|---|---|
| Clock peak lag, bottom: count, mean, min, median, max | 88, −0.021, −0.07, −0.02, 0.07 | 88, −0.0207, −0.07, −0.02, 0.07 | Match |
| Clock peak lag, side | 64, −0.037, −0.12, −0.04, 0.14 | 64, −0.0375, −0.12, −0.04, 0.14 | Match |
| Session-cameras with \|lag\| > 0.15 s | 0 | 0 | Match |
| §8 bottom rewarded − unrewarded, 0.5–2 s after choice | +1.057 ± 0.073 (p = 0.00391, n = 9) | +1.057 ± 0.0727 (p = 0.003906, 9/9) | Match |
| §8 side, the same | +0.784 ± 0.091 (p = 0.00781, n = 8) | +0.7836 ± 0.0906 (p = 0.007812, 8/8) | Match |
| §9 print, bottom | +1.06 (p = 0.00391, n = 9) | +1.057 (p = 0.003906) | Match |
| men_02 §4: r, r_null, r_excess × 4 predictors × 2 cameras (24 rows: mean to 3 decimals, p to 4, animals and sessions above 0) | saved table | identical in all 24 rows (`cmp_saved.py`) | Match (24/24) |
| men_02 r2, r2_null, r2_excess (36 rows) | saved table | not ported (§3) | – |

There are no random nulls: the session-permutation null is exhaustive over partner sessions. The
only random numbers are the strip-plot jitter (seed 0), which does not touch any number.

**(c) Default run (`DANE_bilateral` + full ME table; n only, no comparison).** Mean over mice,
Wilcoxon p, mice above 0. The values are in `numbers.csv`.

- Clock:
  - bottom: 258 sessions, lag mean −0.017 s, range −0.10 to 0.08, 0 beyond ±0.15 s;
  - side: 231 sessions, mean −0.035 s, range −0.21 to 0.14, **2 beyond ±0.15 s** (§6).
- Rewarded − unrewarded:
  - bottom +1.050 ± 0.065 (p = 6.1e-5, 15/15 mice);
  - side +0.803 ± 0.077 (p = 1.2e-4, 14/14).
- r with Q_chosen, bottom (251 sessions, 15 mice):
  - ME −2…−1 s +0.125 (15/15, p = 6.1e-5);
  - ME −1…0 s +0.095 (14/15, p = 3.1e-4);
  - pre-lick −0.078 (1/15);
  - log RT −0.240 (0/15).
- r_excess, bottom: +0.123 (15/15), +0.096 (14/15), −0.072, −0.230. Side (225 sessions, 14 mice):
  +0.112, +0.081, −0.072, −0.232.

## 4. Figures

All have PDF and PNG files. The default run is in `/root/capsule/scratch/dane/me_task/`. The checks
are in `…/me_task/men_3ch/` and `…/me_task/men_97_hybrid/`.

- `clock_check.png`: lick-triggered ME per camera, with mouse traces and mean ± SEM, plus the
  histogram of per-session peak lags. The hybrid version is identical to men_00's `men00_clock_check`
  (same traces, same histogram bars); only the fonts differ.
- `outcome.png`: rows are cameras; ME by outcome at the go cue and at the choice, and the per-mouse
  ME 0.5–2 s after the choice. The hybrid version has the same curves and points as men_00's
  `men00_2_reward`. The layout is transposed (rows = camera, not alignment), and the p is in the
  panel title.
- `summary_bottom.png`: **the Fig 1 ME panel**. a: go cue; b: choice; c: per mouse. The hybrid
  version equals men_00 §9 panels a, c, d (curves, shading and the per-mouse points). Differences:
  - panel b (500 Hz zoom) is left out (§1);
  - the y label reads "SD above p1" where the notebook said "z" (§6);
  - mean ± SEM is added to c.
- `q_chosen_corr.png`: per-mouse r with Q_chosen, and r minus the permuted null, per predictor and
  camera. It matches men_02's `men_02_2_corr`, with the same means and stars; the point jitter differs.

Colors are the notebooks' (Okabe-Ito orange / grey for rewarded / unrewarded). ME has no entry in
`shared.style` yet (plan S-8).

## 5. Choices I made

| Choice | Main alternative | Likely matters? |
|---|---|---|
| **Both cameras**, as the notebooks; Fig 1 panel bottom only | Bottom camera only, as the M-2 / M-5 modules | No for the bottom-camera numbers; the side camera adds rows |
| Selection = every ME-table session with trial tables, each camera that passes the screen (`status == ok` + video screen), no `EXCLUDE_ACTIONS` | Restrict to sessions in a FIP selection (site or pair rule) | Yes for n: the default has 258 bottom sessions against 88 in the notebook. The spec says "no photometry", so I did not tie it to FIP rules |
| Grid as men_00: 100 Hz bin average, first cue − 30 s to last cue + 30 s; `floor_sd` over that grid | `shared.fip_sessions` (20 Hz FIP grid, stored rows) | Yes for exact equality (the floor and SD are taken over this span); small otherwise |
| Reader in the module, not in `shared/` (ME-only sessions; `fip_sessions` requires FIP channels) | Add an ME-only path to `shared/fip_sessions` | No for results; promote if M-14/M-16 need it |
| Outcome trials: responded, `extra_reward` (auto water) excluded, rewarded = `earned_reward > 0`; traces cut at the next go cue; ≥ 3 trials per session and condition | Keep auto-water trials; no cut | Small (auto water is under 1% of responded trials) |
| Both outcome comparisons reported: §8 (a session counts with any trial) and §9 d (≥ 3 trials) | One of them | No: identical in all three runs |
| Q_chosen: notebook windows (−2…−1, −1…0 s from cue; −0.5…0 s before the first lick), ≥ 100 complete responded trials, Pearson r, all four predictors | Only the two pre-cue windows (the spec's wording) | No; the trial filter needs all four anyway, and the extra rows give context |
| Null: partners = other sessions of the same mouse and camera, both truncated to the shorter session from the start (men_02) | Circular shift within session | Defines the null; kept as is |
| Clock flag at \|lag\| > 0.15 s (men_00); flagged sessions are kept | Drop flagged session-cameras | Matters for the default run only (2 side-camera sessions; §6) |
| Hybrid extra run takes the 4ch mice from `DANE_bilateral` | Not running it | Reporting only; it is labelled extra |
| `fig_me_task.py` points at `/data/DANE_bilateral/`, out `/results`, `n_jobs=6` | Pin the 97-session list | Yes for the paper figure; Matt's call |

## 6. Noticed / open questions

- **Side-camera clock outliers in the default run:** 816212_2025-12-23 and 816212_2025-12-24, peak lag
  −0.21 s; every other session falls within −0.12 to +0.14 s. Both sessions are new (not in the
  notebooks). 816212_2025-12-23's bottom camera is the one the video screen excluded. They are kept,
  as the notebooks would keep them; worth a look before the side camera is used.
- **Plan count:** the plan says 259 sessions with a usable bottom camera; with the video screen I
  get 258. The difference is 816212_2025-12-23, which is excluded for image quality but passes the
  build. The plan's figure probably did not apply the screen.
- **Unit label:** men_00 §9 labels ME "z" (axis and print, "+1.06 z"), but the traces are `floor_sd`
  (SD above p1). The module labels them "SD above p1".
- **Effect size on the full data:** r of pre-cue ME with Q_chosen is smaller on 15 mice than on 9
  (bottom −2…−1 s: +0.125 vs +0.150), and more consistent (15/15 mice). Other explanation: the
  session-permutation null removes trends shared across a mouse's sessions in trial order, but not a
  within-session coupling of value and arousal or engagement that is specific to each session.
  Q_chosen and pre-cue movement could both follow engagement trial by trial. The RT row
  (r ≈ −0.24) points the same way.
- **The 4ch rebuild is not needed for M-1.** ME analyses read only trials and licks, which match
  between assets on the session checked. So the hybrid run reproduces the notebooks in full, and a
  `DANE_bilateral`-only run on the 97 sessions should also match, apart from 818586_2026-01-30
  (absent from `DANE_bilateral`). I did not run that variant.
- **Cache:** none left. A first-run cache (81 MB) was deleted. Scratch use under
  `/root/capsule/scratch/dane/me_task/` is about 5 MB: figures, tables, replica tables and logs.

## 7. Addendum 2026-12-05: men_02 §3 (cross-validated R²) ported

Matt asked for the R² rows to be kept. Branch `remote/dane-m1b-me-task-cv`.

**What was added to `analysis/me_task.py`.** Section 3b: `SETS` (each ME window, the three ME windows
together, log RT, ME windows + RT), `N_FOLDS = 5`, `cv_r2` (least squares with intercept, trained on 4
contiguous blocks of trials and tested on the fifth, each block in turn; R² = 1 − SSE / SS around the
session mean), `q_cv` (per session × camera × set: R², the same session-permutation null as §3, and the
excess). The numbers table gains `r2`, `r2_null` and `r2_excess` rows; `plot_q_strip` draws R² values
too; new figure `q_chosen_cv` and table `q_cv_by_session.csv`. Same trial tables and same sessions as
§3 (≥ 100 complete responded trials), so no new filter.

**Check.** On the hybrid input (the 3ch asset for its 3 mice, `DANE_bilateral` for the other 6),
`m1_cmp_saved_men02.py` compares every row of men_02's saved numbers table at the notebook's rounding:
**60/60 match** (the 24 r rows and the 36 new R² rows: mean, p, animals and sessions above 0).

**Default run (`DANE_bilateral` + fa56230e; 251 bottom / 225 side sessions, as §3).** `r2_excess`, mean
over mice (Wilcoxon p; mice above 0):

| Set | Bottom (15 mice) | Side (14 mice) | Notebook, bottom (9 mice) |
|---|---|---|---|
| ME −2…−1 s | +0.024 (4e-4; 14/15) | +0.023 (1e-4; 14/14) | +0.031 (9/9) |
| ME −1…0 s | +0.019 (0.001; 14/15) | +0.017 (1e-4; 14/14) | +0.022 (8/9) |
| ME −0.5…0 s before lick | +0.016 (1e-4; 14/15) | +0.015 (1e-4; 14/14) | +0.020 (8/9) |
| ME windows | +0.062 (6e-5; 15/15) | +0.059 (1e-4; 14/14) | +0.078 (9/9) |
| log RT | +0.078 (6e-5; 15/15) | +0.078 (1e-4; 14/14) | +0.089 (9/9) |
| ME windows + RT | +0.106 (6e-5; 15/15) | +0.108 (1e-4; 14/14) | +0.121 (9/9) |

Raw R² is negative for single windows (bottom −0.05 to −0.06) and near 0 for the combined sets; the null
is −0.08 to −0.10 (0/251 sessions above 0), so the excess is the number to read (§3 of men_02).

**Noticed.** The spread across mice is wide: 818585 (+0.23 for the ME windows), 818586 (+0.15) and
809491 (+0.13) are well above the rest (median about +0.04). All 15 are above 0, so the sign does not
rest on them, but the mean does lean on them. Other explanation, as for §3: engagement could drive
both ME and Q_chosen within a session; the permutation null does not remove that.

**Choices.** As men_02: 5 contiguous blocks (alternative: interleaved or random folds, which would
leak value from neighbouring trials; matters), plain least squares (alternative: ridge; small with 1–4
predictors), the same exhaustive session-permutation null as §3.
