# M-7 `rpe_coding`, step 1: port of `fip_16_rpe_coding`

_2026-12-07, branch `remote/dane-m7-rpe-coding`._

**What this is.** All of `fip_16` (sections 0 to 7) moved into `code/dane/analysis/rpe_coding.py`,
with `code/dane/fig/fig_rpe_coding.py` (about 10 lines). The module follows the pattern of M-3 and M-6:
constants at the top, then compute functions, then `run(recs, roles)` returning tidy tables, then
`plot_*(ax, res, ...)`, then `main(data_dir, me_root, out_dir)`. It imports only `shared.*`: `fip_sessions`,
`signal`, `stats`, `style`, `task_model` (S-3's `trial_measures`, `fit_rpe_terms`, `residualize`,
`as_pair`), `pairs` and `selection`. No shared file was changed.

**Check.** On the 3 mice of `DANE_3channels_curated`, fip_16's own cells and the module give the
same numbers: **201 of 201 compared quantities match**. The largest difference is 9e-14, which is
float noise (z-scoring an already z-scored trace). The check is `m7_rpe_coding_check.py`, with its
output in `m7_rpe_coding_check.csv`.

**Not ported:** `fip_15` (Rachel's pipeline, to be ported later on our own code), and the switch to
the S-4 trial table (step 2; see "Where S-4 plugs in").

## Section map

| fip_16 | module | output tables (`<out>/rpe_coding/`) | figure |
|---|---|---|---|
| §0 setup, data (cells 3, 5) | constants; `select_pairs`, `load`, `make_pairs` | `counts.csv`, `pair_rule.csv` | |
| §0 per-trial table (cell 8) | `trial_table`, `response_trials` | `trials.csv` (response trials), `rpe_sd.csv` | |
| §1 traces (cell 10) | `outcome_traces` | `outcome_traces.csv` | `1_rpe_coding` a–c, e–g |
| §1 RPE terms (cell 11) | `rpe_terms` | `rpe_sessions.csv`, `rpe_animals.csv`, `rpe_summary.csv` | `1_rpe_coding` d, h |
| §2 coefficients over time (cell 14) | `coef_timecourse` | `tc_coef.csv`, `tc_summary.csv` | `2_rpe_timecourse` |
| §3 DA vs NE coefficients (cell 17) | `tuning` | `tuning_trial_*.csv`, `coef_sessions.csv`, `tuning_summary.csv` | `3_tuning_similarity` |
| §4 trial coupling (cell 20) | `trial_coupling` | `coupling_*.csv` | `4_trial_coupling` |
| §4b controls (cell 23) | `coupling_controls` | `controls_*.csv` | `4b_residual_controls` |
| §5 baselines (cell 26) | `baselines` | `baseline_*.csv` | `5_baselines` |
| §6 ME covariate (cell 29) | `me_terms` | `me_sessions.csv`, `me_animals.csv`, `me_summary.csv`, `me_traces.csv` | `6_rpe_movement` |
| §7 numbers (cell 32) | `numbers_table` | `numbers.csv` (not rounded; adds SEM and n) | |

## Selection

The selection is fip_16's, rebuilt on the dane loading in the same way as M-6:

- **Sections 0–5:** the pair rule (`shared.pairs.pair_filter`). This is the same as `fu.inventory_pairs`
  plus `fu.choose_side`: same-side latNAcc DA and PL NE, one hemisphere per animal, at least 3 sessions.
- **Section 6:** the pair sessions whose bottom camera passes the ME screen.

There is one module addition, `DROP_POOR_FIT` (below). `run(..., poor_fit=())` keeps the
notebook's behaviour, and the check runs that way.

## n at every filter

The table shows sessions or trials, with the number of mice in brackets. In the 3ch columns, "check"
is the notebook's behaviour (flagged sessions kept) and "drop" leaves the `poor_model_fit` sessions
out. The DANE_bilateral column is the default run (flagged sessions dropped).

| step | 3ch (check) | 3ch (drop) | DANE_bilateral (default) |
|---|---|---|---|
| session table | 183 (8) | 183 (8) | 296 (15) |
| same-side pairs (session × side) | 38 (5) | 38 (5) | 134 (10) |
| dropped animals (< 3 pair sessions) | 820688, 820691 | same | none |
| pair rule (one side, ≥ 3) = sessions read | 36 (3): 5 / 8 / 23 | 36 (3) | 127 (10) |
| no usable bottom-camera ME | 3 (refused) | 3 | 21 (20 refused, 1 no row) |
| sessions with ME (§6 input) | 33 (3) | 33 (3) | 106 (10) |
| trials, all | 17,509 | 17,509 | 62,907 |
| responded | 15,764 | 15,764 | 58,046 |
| − extra (unearned) water | 140 | 140 | 448 |
| − missing RPE / da_full / ne_full | 0 | 0 | 2,313 (4 sessions without a model fit) |
| − `poor_model_fit` | not applied | 2 sessions, 954 trials | 0 (see below) |
| − flat RPE (SD < 0.05) | 1 session (818586_2026-01-05, SD 0.009), 482 trials | 0 (that session is flagged) | 0 |
| **response trials, §1–4** | **15,142; 35 sessions (3)** | 34 sessions (3) | **55,285; 123 sessions (10)** |
| §2 sessions with ≥ 30 response trials | 35 | 34 | 123 |
| §4b trials with every control | 15,142 | | 55,285 |
| §5 trials with both baselines and Q_sum | 15,764; 36 sessions | 34 sessions | 55,700; 123 sessions |
| §6 sessions in the fits | 32 (1 flat RPE out) | 31 | 104 (2 without RPE out) |

### The `poor_model_fit` flag (Matt, 2026-12-07)

**Where the flag comes from.** It is in `df_sess_<subject>.csv`. The files have 592 rows with
duplicates, and 10 sessions are flagged. A session counts as flagged if any of its rows is True.
`DANE_3channels_curated` does not have the column, so `poor_fit_sessions` falls back to
DANE_bilateral's `df_sess_*.csv` and matches on `ses_idx` (option `POOR_FIT_FALLBACK` /
`--poor-fit-fallback`).

**What a flagged session is left out of.** Everything that uses the model's RPE or Q_sum: the §1
RPE terciles and terms, §2, §3, §4, §4b, §5 (Q_sum), and §6's fits. The outcome-only traces (§1
rewarded / unrewarded / ignored, §6 ME by outcome) keep it. To keep flagged sessions, use
`--keep-poor-fit` or `drop_poor_fit=False`.

**On DANE_bilateral the drop is a no-op.** The pair rule keeps 4 flagged sessions: 815334_2025-10-31,
816212_2025-12-10, 818586_2026-01-05 and 820691_2026-01-23. They are exactly the 4 pair sessions
whose df_trials have no `RPE_earned` / `Q_sum`, so the asset has already removed their model outputs
and the missing-RPE filter drops them. The keep and drop runs give identical `numbers.csv`.

**On the 3ch asset it is not a no-op**, because that asset still carries the model outputs. It drops
818585_2025-12-05 and 818586_2026-01-05; the second is the session fip_16 already removed as flat RPE.

Headline numbers on the 3ch mice: mean over the 3 mice, with notebook behaviour (keep) and flagged
sessions dropped (drop). With 3 mice the smallest Wilcoxon p is 0.25.

| measure | keep | drop |
|---|---|---|
| DA reward, 0–2 s | 1.090 | 1.070 |
| DA RPE \| rewarded | 0.214 | 0.235 |
| DA RPE \| unrewarded | 0.467 | 0.475 |
| NE reward | 0.306 | 0.310 |
| NE RPE \| rewarded | 0.249 | 0.249 |
| NE RPE \| unrewarded | 0.135 | 0.144 |
| residual DA–NE r, 0–2 s | 0.067 | 0.059 |
| DA baseline vs Q_sum ρ | 0.404 | 0.420 |
| NE reward: change with ME | −0.375 | −0.379 |
| NE RPE \| rewarded: change with ME | −0.176 | −0.175 |

Every row of §7 moves by 0.027 or less.

## Match table (3ch mice, fip_16's grid (5, 10))

**What was compared.** A runs fip_16's code cells, executed from the `.ipynb` itself with the flat
`fip_utils` / `signal_utils` / `stats_utils`. Only inputs and output were edited:

- the asset root is the 3ch asset only, because `fu.fip_asset_roots` would pick DANE_bilateral;
- the pairs cache and figure saving are turned off;
- §7's display rounding is removed.

B runs `select_pairs`, then `load(window=NOTEBOOK_WINDOW)`, then `run`. Session names are mapped
from the flat folder names to the dane `ses_idx`.

| quantity (groups of rows in the CSV) | values | max \|diff\| |
|---|---|---|
| §0 every trial: `{da,ne}_{pre,early,late,full,lat,peak}`, `trial_frac`, `rewarded`, `responded` | 17,509 × 15 | 9.1e-14 |
| §0 response trials (n, `rpe_x_*`, `da/ne_full`), flat-RPE session list | 15,142 × 4 | 4.6e-14 |
| §1 18 per-mouse traces (outcome, ignored, 6 RPE terciles × DA/NE); trace keys | 363 each | 1.3e-15 |
| §1 RPE terms per session (7 columns), per mouse, summary (mean, p, n, n positive) | 210 / 18 | 4.0e-15 |
| §2 16 per-mouse coefficient traces, summary (mean, p, n positive) | 213 each / 16 | 1.7e-15 |
| §3 coefficients per session (wide), trial-level r per mouse, summary (r, p, n) | 105 / 3 / 21 | 4.0e-15 |
| §4 r per session (12 columns), per mouse, summary | 35 / 3 / 12 | 1.0e-15 |
| §4b r per session (12 columns), per mouse, summary (with change and p_change) | 35 / 3 / 12 | 6.4e-16 |
| §5 per session (5 columns), per mouse, baseline by Q_sum quintile | 36 / 3 / 15 | 1.1e-15 |
| §6 per session (17 columns), per mouse (23 columns), ME traces by outcome | 32 / 3 / 303 | 1.3e-15 |
| §7 numbers: rows, mean, p, animals positive; example session | 36 | 3.3e-16 |

All 201 rows match. p values and counts are identical. All differences are float noise, so there is
no loading or code difference to explain.

`m7_rpe_coding_check.csv` has the full list.

## DANE_bilateral, default run

The run used the pair rule, the stored-rows grid, the ME asset `fa56230e`, and dropped the
`poor_model_fit` sessions. It covered 127 pair sessions from 10 mice: 123 in sections 1–5 and 104 in
section 6. Mean over the 10 mice, Wilcoxon p on mice (smallest possible 0.002), and the number of mice
with a positive value:

| measure | mean | p | positive |
|---|---|---|---|
| DA reward, 0–2 s | 1.09 | 0.002 | 10/10 |
| DA RPE \| rewarded | 0.081 | 0.43 | 6/10 |
| DA RPE \| unrewarded | 0.360 | 0.004 | 9/10 |
| NE reward | 0.161 | 0.014 | 8/10 |
| NE RPE \| rewarded | 0.309 | 0.002 | 10/10 |
| NE RPE \| unrewarded | 0.142 | 0.065 | 8/10 |
| trial-level DA–NE r of outcome + RPE predictions, full | 0.832 | 0.002 | 10/10 |
| DA–NE r of 0–2 s responses: total / within rewarded / within unrewarded / residual | 0.251 / 0.096 / 0.080 / 0.085 | 0.002 / 0.014 / 0.23 / 0.037 | 10, 8, 8, 8 |
| residual r with controls: + RT / + trial position / + both baselines | 0.090 / 0.096 / 0.086 | 0.049 / 0.037 / 0.049 | 8/10 each |
| DA baseline vs Q_sum ρ / NE | 0.303 / 0.040 | 0.002 / 0.049 | 10, 7 |
| DA–NE baseline r: trial / after value and position / 20-trial mean | 0.042 / 0.036 / 0.114 | 0.23 / 0.32 / 0.004 | 6, 6, 9 |
| §6 ME reward / RPE \| rew / RPE \| unrew (SD above p1) | 0.738 / 0.139 / 0.084 | 0.002 / 0.065 / 0.38 | 10, 8, 8 |
| §6 change with ME: NE reward / NE RPE \| rew / NE RPE \| unrew | −0.483 / −0.082 / −0.058 | 0.002 / 0.11 / 0.32 | 0, 2, 2 |
| §6 change with ME: DA reward / DA RPE \| rew / DA RPE \| unrew | −0.137 / 0.001 / 0.010 | 0.010 / 1 / 1 | 2, 5, 4 |

**Figures** are in `/root/capsule/scratch/dane/m7/rpe_coding/`: `1_rpe_coding`, `2_rpe_timecourse`,
`3_tuning_similarity`, `4_trial_coupling`, `4b_residual_controls`, `5_baselines`, `6_rpe_movement`
(`.png` and `.pdf`). Sibling folders hold the other runs:

- `rpe_coding_keep_poor_fit/`: DANE_bilateral, flagged sessions kept;
- `rpe_coding_3ch_notebook_window/`: 3ch, flagged sessions kept;
- `rpe_coding_3ch_notebook_window_drop_poor_fit/`: 3ch, flagged sessions dropped.

**Other explanations.**

- *NE's RPE \| rewarded term, after adding ME.* The term falls from 0.29 to 0.21 when ME is a
  covariate, and the reward term turns negative. One reading is that part of NE's outcome response
  follows movement after the outcome (licking and consumption). But ME after a reward also tracks
  drinking itself, which a larger, less expected reward may prolong. The covariate can therefore
  remove reward-related variance that is not a movement effect. The lick-covariate analysis
  (M-7 add-on, M-10) is what separates the two.
- *DA's RPE \| unrewarded term.* It is unchanged with ME, so DA's dip on omission is not explained by
  ME in this window.
- *Residual DA–NE coupling.* It is small (r 0.085) and holds with every control. It could be a shared
  arousal or attention state, or another movement or lick variable that is not in the model.

## Averaging unit, per section (Matt, 2026-12-07: keep fip_16's unit, state it and why)

| section | unit of the test | why |
|---|---|---|
| §1 traces | trials → session mean → mean over sessions within animal → mean ± SEM over animals | each mouse counts once, whatever its number of sessions |
| §1 terms, §2, §6 | one OLS per session (the RPE model is fit per session and z is per session) → animal mean → Wilcoxon over animals | the regression must be within session; animals are the independent unit |
| §3 trial level | Pearson r per session → animal mean → Wilcoxon over animals | as above |
| §3 session level | Spearman over sessions of the coefficients centred within animal (n = sessions) | asks whether sessions where DA codes more also have NE coding more, within mouse. Sessions are not independent, so its p is optimistic |
| §3 animal level | Spearman over animal means (n = animals) | between-mouse question; few points |
| §4, §4b | r per session → animal mean → Wilcoxon over animals | residualised within session |
| §5 | Spearman / r per session → animal mean → Wilcoxon; quintile curve: session → animal → mean ± SEM | as above |

The plan's spec asks for the **site rule per signal** (sites rather than animals) for the single-signal
parts. That is step 2 together with S-4. It is still open decision 5.

## Where S-4 plugs in (step 2)

`trial_table` is the only function that computes per-trial values. With `shared/trial_table.py`, its
columns map as follows:

| this module's column | S-4 trial table |
|---|---|
| `{sig}_pre` | `baseline_precue` |
| `{sig}_early` / `{sig}_late` / `{sig}_full` | `early_0_0.5_bs` / `late_0.5_2_bs` / `full_0_2_bs` |
| §6 `{sig}_out` and `me_out` | `full_0_2_bs` of the signal and of `ME_bottom` |
| `rewarded`, `responded`, extra-water exclusion | the trials table's flags; `kept` also drops the trial after auto water, which fip_16 does not |

Two things would change at that point. `RESP_WINS` would become a list of window names, so the
additional `rachel_0.33_1`, `rachel_0.33_1.5` and `data_A` windows come for free. The §6 loop would
read from the table instead of the grid. Sections 1–2 (traces, and coefficients at every lag) still
need the grid records.

`response_time` and `trial_frac`, the RPE nuisance terms, are not in the S-4 table today. That table
has `rt` (go cue to first lick), which is not the same as df_trials' `response_time`.

## Choices I made

- **Selection on DANE_bilateral: the pair rule for every section**, as fip_16 does (127 sessions,
  10 mice). The plan's spec says site rule per signal and pair rule only for the DA–NE comparisons
  (§3, §4, §5's coupling). That would add the mice without a same-side pair to the single-signal
  sections, so it likely matters for n. I left it for step 2 with S-4.
- **Grid: the stored rows by default** (as M-3 to M-6). `NOTEBOOK_WINDOW = (5, 10)` is kept for the
  check. The alternative, the padded notebook grid, changes the z-score window slightly; this
  probably matters little.
- **`poor_model_fit` scope.** Flagged sessions leave every analysis that uses RPE or Q_sum, §5
  included, because Q_sum comes from the same fit. They stay in the outcome-only traces. The
  alternative is to drop them everywhere. On DANE_bilateral it makes no difference (no-op, above); on
  the 3ch asset it changes the trace means slightly.
- **Flag source for the 3ch asset:** DANE_bilateral's `df_sess`, by `ses_idx`. A session is flagged
  if any of its duplicated rows is True. All duplicates agreed, so this does not matter.
- **One guard added in §6:** a session with no finite `RPE_earned` is left out and logged. fip_16
  would have fit it on zero rows: `lstsq` returns 0 coefficients, which then enter the animal mean.
  This never happens on the 3ch mice, but it affects 2 DANE_bilateral sessions (815334_2025-10-31,
  818586_2026-01-05), both flagged `poor_model_fit` anyway. Without the guard, §6 would average zeros
  into two mice.
- **No in-place change of the trials frame in §1.** fip_16's `rpe = tr[RPE_COL].to_numpy()` then
  `rpe[extra] = nan` can write through to `p["trials"]` under pandas 2. I copy instead. Any
  difference would show up only if a responded trial had `extra_reward` NaN; the check shows none.
- **§7 numbers are not rounded**, and SEM and n are added. The notebook rounds for display only.
- **Colours** follow the other ports: DA and NE use their `shared.style` region colours, ME is
  reddish purple (S-8 pending), rewarded is orange. fip_16 used vermillion, blue and dark grey.
- **The plan file was not edited** (M-7 status row). That avoids conflicts with the parallel port
  branches; update it on merge.
