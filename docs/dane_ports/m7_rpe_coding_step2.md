# M-7 `rpe_coding`, step 2: S-4 table, window sets, site rule per signal

_2026-12-07, branch `remote/dane-m7-step2`. Step 1 (the fip_16 port) is `m7_rpe_coding.md`._

## What changed in the module

`code/dane/analysis/rpe_coding.py` now has two sources:

- **`source="table"`** is the new default. It uses `run_table` and `write_table_outputs`, and produces figures w1–w5 and `headline.csv`.
- **`source="notebook"`** is step 1, unchanged: fip_16's windows, the pair rule everywhere, figures 1–6 and `numbers.csv`. Use `--source notebook`.

Step-1 functions (`rpe_terms`, `tuning`, `trial_coupling`, `coupling_controls`) gained optional arguments:

- `windows`, `nuisance` and `controls`. Their defaults are fip_16's.
- One bug-proof change: `trial_coupling` now splits column names on the first `_` instead of the last. Table window names contain `_`; the kind names do not, so step-1 output is unchanged.

**No shared file was changed.** The module reads `shared.trial_table` (`load`, `load_windows`, `LAGS`) and calls `shared.sites.select_sites_with_me` as M-2/M-3 do.

**Table path, per section:**

| section | per-trial values | selection (rule) | unit |
|---|---|---|---|
| 1 RPE terms | `<window>_bs` (and `<window>` raw, as `kind="raw"`) | site rule per signal, FIP only (`need_me=False`, ≥ 5 sessions) | fit per site × session → site mean → animal mean → Wilcoxon over animals |
| 1 traces, 2 coefficients by lag | session grid (stored rows, **every recorded channel**, as S-4 read them), on the table's trials; baseline = table's `baseline_precue` | site rule, FIP only | as above (traces: session → site → animal) |
| 3 DA vs NE, 4 coupling, 4b controls | `<window>_bs` of the pair's DA and NE | pair rule (127 sessions, 10 mice) | as step 1 (session → animal) |
| 5 baseline vs Q_sum | `baseline_precue`, kept trials | site rule per signal | site × session ρ → site → animal |
| 5 DA–NE baseline coupling | `baseline_precue` of DA and NE, kept trials | pair rule | as step 1 |
| 6 DA/NE with ME covariate | `<window>_bs` of the signal; covariate = `ME_bottom` `<window>_bs` of the same trial (data_A: ME's own data_A window) | site rule with ME (`need_me=True`) | site × session → site → animal |
| 6 ME's own terms | `ME_bottom` `<window>_bs` | ME as a site (`me_channel`, ≥ 5 sessions with usable ME) | session → animal |
| 6 ME trace by outcome | `traces.pkl` of the table (kept trials) | ME sites | session → animal |

**Choices that apply to every section:**

- Trials are `kept`: responded, minus auto water, minus the trial after auto water.
- `RPE_earned` must be present. `poor_model_fit` sessions are dropped (default on), and so are flat-RPE sessions.
- The baseline and **every** window value must be finite, so all six windows use the same trials.
- Nuisance terms are `rt` and `trial_frac`. `trial_frac` is the position over every trial of the session, as `trial_measures` computes it.
- ME trace: `--me-trace ME_side` / `ME_whiskerpad` is an option (not run here).
- **Window sets:** `early_0_0.5`, `late_0.5_2`, `full_0_2`, `rachel_0.33_1`, `rachel_0.33_1.5` and `data_A`.
- **`data_A` windows:** latNAcc 0.25–1.10 s, PL 0.40–3.00 s, medNAcc 0.30–1.45 s, ME bottom 0.35–2.70 s.
- `data_A` is method A, chosen on all the data, so it is **circular**.

**`response_time` vs `rt`.** On every responded trial of all 296 sessions (134,512 trials), df_trials' `response_time` equals the table's `rt` exactly (max diff 0, no NaN mismatch). The module therefore uses `rt` and nothing had to be added.

## Checks

1. **Step 1 still reproduces fip_16.** Rerunning `m7_rpe_coding_check.py` gives 201 / 201 match, with a largest diff of 9.2e-14 (unchanged). `--source notebook` on DANE_bilateral rewrites step 1's `numbers.csv` exactly (36 rows; max diff 0; animals positive identical).
2. **Table vs step 1, per trial** (`m7_rpe_coding_step2_check.py` → `.csv`). The comparison uses the 127 pair sessions, fip_16's windows, and `poor_model_fit` dropped.
   - **Response trials:** step 1 has 55,285, the table has 54,998, and 54,892 are in both.
     - Only in step 1: **393 trials after auto water**, which the table's `kept` drops and fip_16 does not.
     - Only in the table: **106 first trials of a session**. Their pre-cue baseline window starts before the stored grid (which begins about 1 s before the first go cue). Step 1's `window_mean_grid` returns NaN when a window runs off the grid, so step 1 dropped them. The table's baseline is the mean over the part that is on the grid.
   - **Values on the 54,892 common trials:** DA and NE pre-cue baselines and the early / late / full baseline-subtracted values agree to ≤ 8.9e-13 (median ~1e-14). `response_time` = `rt` and `trial_frac` are identical.
   - **Grid:** reading every recorded channel instead of only DA + NE changes the grid in 0 of 127 sessions.
   - **Censoring:** the table cuts windows at the next go cue, but no common trial is affected.

## n at every filter (default run, DANE_bilateral + `fa56230e`)

Counts are rows (site × session × trial); sessions and mice are in brackets. Full log: `counts.csv`.

| step | site rule, FIP only | site rule with ME | ME as a site | pair rule |
|---|---|---|---|---|
| sites (≥ 5 sessions) | 38: PL 12 (10 mice), latNAcc 24 (15), medNAcc 2 (2); dropped 809487 PL(R) (1 session), 809491 latNAcc(L) (3) | 36: PL 10 (9), latNAcc 24 (15), medNAcc 2; also dropped 815334 PL(L), PL(R) (4 ME sessions each) | 15 (15) | 127 sessions, 10 mice, 20 site channels |
| trials | 320,656 (296 sessions, 15 mice) | 271,706 (258) | 125,439 (258) | 125,814 (127) |
| responded | 299,386 | 253,541 | 117,111 | 116,092 |
| − auto water / − trial after | 2,568 / 2,415 | 2,196 / 2,063 | 1,026 / 962 | 896 / 850 |
| kept | 294,403 | 249,282 | 115,123 | 114,346 |
| − `poor_model_fit` (10 flagged; all 10 have no RPE in this asset) | −9,949 → 284,454 (286 sessions) | −6,034 → 243,248 (251) | −3,017 → 112,106 (251) | −3,954 → 110,392 (123) |
| − missing RPE / − flat RPE | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 |
| − baseline or any window not finite | → 283,638 | → 242,511 | → 111,805 | → 109,996 rows = 54,998 trials |
| **in the fits** | latNAcc 437 site-sessions (286 sessions); PL 137 (128); medNAcc 61 | latNAcc 380 site-sessions (251 sessions, 15 mice); PL 110 (105 sessions, 9 mice) | 251 sessions, 15 mice | 123 sessions, 10 mice |

Other n:

- The section-5 pair input is 55,008 kept trials (123 sessions).
- Section 2 needs ≥ 30 response trials per site × session: all 15 DA mice and all 10 NE mice enter.

## Headline per window set

Mean over animals (Wilcoxon p; animals positive). Coefficients are in z per unit, baseline-subtracted.

**Section 1: site rule, FIP only.** DA latNAcc is 15 mice / 24 sites / 286 sessions. NE PL is 10 mice / 12 sites / 128 sessions.

| measure | early 0–0.5 | late 0.5–2 | full 0–2 | Rachel 0.33–1 | Rachel 0.33–1.5 | data A |
|---|---|---|---|---|---|---|
| DA reward | 1.16 (6e-5; 15/15) | 0.94 (6e-5; 15/15) | 1.00 (6e-5; 15/15) | 1.79 (6e-5; 15/15) | 1.35 (6e-5; 15/15) | 1.68 (6e-5; 15/15) |
| DA RPE \| rewarded | 0.195 (0.064; 12/15) | 0.111 (0.25; 9/15) | 0.132 (0.17; 10/15) | 0.248 (0.12; 10/15) | 0.172 (0.19; 10/15) | 0.234 (0.12; 10/15) |
| DA RPE \| unrewarded | 0.081 (0.36; 9/15) | 0.484 (6e-5; 15/15) | 0.383 (6e-5; 15/15) | 0.475 (6e-5; 15/15) | 0.488 (6e-5; 15/15) | 0.445 (6e-5; 15/15) |
| NE reward | −0.075 (0.19; 4/10) | 0.224 (0.004; 9/10) | 0.149 (0.010; 9/10) | 0.232 (0.010; 8/10) | 0.230 (0.004; 9/10) | 0.161 (0.084; 8/10) |
| NE RPE \| rewarded | 0.251 (0.004; 9/10) | 0.359 (0.002; 10/10) | 0.332 (0.002; 10/10) | 0.305 (0.002; 10/10) | 0.336 (0.002; 10/10) | 0.367 (0.002; 10/10) |
| NE RPE \| unrewarded | 0.131 (0.020; 8/10) | 0.173 (0.020; 8/10) | 0.162 (0.014; 8/10) | 0.105 (0.084; 8/10) | 0.137 (0.020; 8/10) | 0.182 (0.014; 8/10) |

medNAcc has 2 mice, so its smallest possible p is 0.5. Its values are in `headline.csv`.

**Section 6.** The ME columns use the ME site rule (15 mice, 251 sessions). The changes with ME use the site rule with ME: DA has 15 mice / 251 sessions, NE has 9 mice / 105 sessions.

| measure | early | late | full | Rachel 0.33–1 | Rachel 0.33–1.5 | data A |
|---|---|---|---|---|---|---|
| ME reward | 0.165 (0.030; 12/15) | 0.914 (6e-5) | 0.727 (6e-5) | 0.864 (1e-4) | 0.922 (6e-5) | 0.763 (6e-5) |
| ME RPE \| rewarded | 0.203 (3e-4; 13/15) | 0.136 (0.026) | 0.153 (0.008) | 0.128 (0.041) | 0.115 (0.064) | 0.196 (0.003) |
| ME RPE \| unrewarded | 0.130 (0.041) | 0.251 (3e-4) | 0.220 (3e-4) | 0.170 (0.018) | 0.218 (0.002) | 0.227 (2e-4) |
| NE reward: change with ME | −0.076 (0.30; 3/9) | −0.595 (0.004; 0/9) | −0.470 (0.004; 0/9) | −0.464 (0.008) | −0.555 (0.004) | −0.524 (0.004) |
| NE RPE \| rew: change with ME | −0.131 (0.012; 1/9) | −0.089 (0.13) | −0.102 (0.074) | −0.078 (0.16) | −0.072 (0.13) | −0.132 (0.074) |
| NE RPE \| unrew: change with ME | −0.087 (0.098) | −0.153 (0.004; 0/9) | −0.139 (0.004; 0/9) | −0.094 (0.098) | −0.126 (0.012) | −0.158 (0.004) |
| DA reward: change with ME | −0.087 (6e-5) | −0.138 (6e-4) | −0.138 (1e-4) | −0.243 (6e-5) | −0.201 (2e-4) | −0.199 (6e-5) |
| DA RPE \| rew: change with ME | −0.028 (0.095) | 0.001 (0.98) | −0.005 (0.64) | −0.001 (0.72) | 0.004 (0.93) | −0.025 (0.048) |
| DA RPE \| unrew: change with ME | −0.006 (0.68) | −0.027 (0.030) | −0.024 (0.055) | −0.023 (0.23) | −0.030 (0.055) | −0.047 (0.002) |

**With ME as a covariate** (`me_summary.csv`, `*_withME`):

- NE's RPE | rewarded term stays positive: 0.23–0.27 (p 0.008, 8/9) in every window except early (0.12, p 0.074).
- **NE's RPE | unrewarded term disappears in every window**: ≈ 0.04, p ≥ 0.43 (it was 0.13–0.19 without ME on these 9 mice).

**Sections 3 and 4: pair rule** (10 mice, 123 sessions).

| measure | early | late | full | Rachel 0.33–1 | Rachel 0.33–1.5 | data A |
|---|---|---|---|---|---|---|
| trial-level r of outcome + RPE predictions | 0.572 (0.002) | 0.836 (0.002) | 0.835 (0.002) | 0.825 (0.002) | 0.845 (0.002) | 0.850 (0.002) |
| DA–NE r, total | 0.122 (0.006) | 0.270 (0.004) | 0.253 (0.002) | 0.296 (0.002) | 0.294 (0.002) | 0.286 (0.002) |
| DA–NE r, residual | 0.091 (0.020; 8/10) | 0.092 (0.049) | 0.089 (0.037) | 0.139 (0.006; 9/10) | 0.111 (0.020) | 0.093 (0.010; 9/10) |
| residual r, + both baselines | 0.098 (0.006) | 0.093 (0.13) | 0.092 (0.049) | 0.144 (0.006) | 0.113 (0.014) | 0.082 (0.010) |

**Section 5: pre-cue baselines** (window-independent).

- Site rule, baseline vs Q_sum ρ: DA latNAcc 0.302 (6e-5; 15/15); NE PL 0.039 (0.064; 7/10).
- Pair rule, DA–NE baseline r: trial-by-trial 0.040 (0.23); given value and position 0.033 (0.32); 20-trial mean 0.118 (0.002; 10/10).

### DA's RPE | rewarded term

**DA's RPE | rewarded term is not significant in any window**, including the early, Rachel and data_A windows:

| window | mean | p | positive |
|---|---|---|---|
| early 0–0.5 | 0.195 | 0.064 | 12/15 |
| Rachel 0.33–1 | 0.248 | 0.12 | 10/15 |
| data A (0.25–1.1) | 0.234 | 0.12 | |

Two things explain this:

- **The time course does show the transient.** The coefficient by lag peaks at 0.35 at ~0.5 s. Across mice it reaches p < 0.05 only at 0.25–0.30 s, plus a negative stretch at 2.5–3 s (w2). Windows centred on the peak therefore raise the mean (0.13 → 0.25) but not the consistency across mice.
- **The mice split** (w1). Ten are positive in the Rachel window (up to 1.08). Five are at or below zero, three of them clearly negative: 808057 −0.85, 809487 −0.76, 800886 −0.35. The sign is stable across windows within a mouse. 808057 enters only under the site rule. That spread, not the window, is what keeps the term from reaching significance.

DA's RPE | unrewarded term is the reverse. It is **absent in the early window** (0.08, p 0.36) and strong from 0.33 s on (≈ 0.45–0.49, 15/15): the dip on omission comes later than the reward transient.

**Raw vs baseline-subtracted** (`kind="raw"`, full window). DA's RPE terms turn **negative** without baseline subtraction:

- RPE | rewarded −0.36 (p 0.010).
- RPE | unrewarded −0.12 (p 0.015).

The DA pre-cue baseline rises with value (ρ 0.30), and RPE within an outcome falls with Q_chosen. Without subtraction, the baseline's value signal therefore enters the window. NE (baseline ρ 0.04) keeps its sign raw: RPE | rewarded 0.27, p 0.002. The subtracted value is the standard, but this shows that DA's RPE terms depend on that choice.

## What changed from step 1 and why

Step 1 is pair rule, full window, DANE_bilateral default. Step 2 is the site rule, full window.

| measure | step 1 (10 mice, pair) | step 2 (site rule) | why |
|---|---|---|---|
| DA reward | 1.09 (0.002) | 1.00 (6e-5; 15 mice) | 5 more DA mice (808054, 808057, 813929, 816883, 818580); both hemispheres where recorded |
| DA RPE \| rewarded | 0.081 (0.43; 6/10) | 0.132 (0.17; 10/15) | more mice; still split |
| DA RPE \| unrewarded | 0.360 (0.004) | 0.383 (6e-5; 15/15) | |
| NE reward | 0.161 (0.014) | 0.149 (0.010) | 12 PL sites incl. 2 not in a pair session |
| NE RPE \| rewarded | 0.309 (0.002) | 0.332 (0.002) | |
| NE RPE \| unrewarded | 0.142 (0.065) | 0.162 (0.014) | |
| NE RPE \| unrew: change with ME | −0.058 (0.32) | −0.139 (0.004; 0/9) | different set: site rule with ME (9 mice, 105 sessions; 815334's PL sites drop, < 5 ME sessions) vs step 1's pair sessions with ME (10 mice, 104 sessions); not traced further |
| NE RPE \| rew: change with ME | −0.082 (0.11) | −0.102 (0.074) | |
| DA baseline vs Q_sum ρ | 0.303 | 0.302 (15 mice) | |
| residual DA–NE r, 0–2 s (pair rule both times) | 0.085 (0.037) | 0.089 (0.037) | trial set only (−393 after auto water, +106 first trials) |

On the pair rule with the table, DA RPE | rewarded is 0.089 (p 0.43) against step 1's 0.081. The difference comes from the trial set alone.

## Alternative explanations

- **DA RPE | rewarded split across mice.** It could reflect fibre placement within latNAcc (value-like vs RPE-like sites, A-3/A-4) or behavioural strategy. It could also be a Q-model mismatch in those mice: RPE | rewarded = 1 − Q_chosen, so a model whose Q tracks something else gives a wrong-signed slope. A further candidate is a baseline/value confound that subtraction does not fully remove.
- **NE RPE terms shrinking with ME.** Post-outcome ME is larger after less expected rewards (ME RPE | rewarded > 0). Movement may drive NE, but a shared arousal or consumption signal could drive both. ME as a covariate cannot tell these apart; the lick covariates (step 3) and M-10 are needed.
- **`data_A` looks good by construction.** It is chosen on the same data (circular) on the outcome difference, not on RPE. It is unbiased for the RPE terms only to the extent that the two are independent. S-4b fixes this.
- **Rachel 0.33–1 residual DA–NE r (0.139) is the largest.** That window sits on DA's transient and NE's peak. It could be shared fast noise (motion, hemodynamics) rather than shared information.

## Outputs

`/root/capsule/scratch/dane/m7/rpe_coding_step2/` contains:

- `headline.csv` (every row with n_animals, n_sites, n_sessions, n_site_sessions);
- `counts.csv`;
- per-session, per-site and per-animal tables for every section (`rpe_*`, `tc_*`, `outcome_traces`, `pair_rpe_*`, `tuning_*`, `coupling_*`, `controls_*`, `baseline_*`, `site_baseline_*`, `me_fip_*`, `me_own_*`, `me_traces`);
- the selections (`sites`, `sites_me`, `me_sites`, `pair_rule`, `windows`).

Figures (png + pdf):

- `w1_terms_by_window`: DA / NE / ME × three terms × six windows;
- `w2_traces_timecourse`: traces, RPE terciles and coefficients by lag, with the windows marked;
- `w3_pair_by_window`;
- `w4_me_by_window`;
- `w5_baselines`.

Log: `/root/capsule/scratch/dane/m7/run_step2_default.log`. Run time is about 2 min (grid read on 5 workers).

## Choices I made

- **Unit with the site rule:** session → site → animal. Each site counts once within its mouse, and the test is across mice, as in step 1. The alternative is sites as the unit (24 DA sites), which gives more power but treats hemispheres of one mouse as independent. It would likely make DA RPE | rewarded look stronger; decision 5 left it per question.
- **Same trials across windows:** I dropped trials where any of the six windows or the baseline is not finite (816 site-trial rows of 284,454 under the site rule). Per-window dropping is the alternative; it hardly matters.
- **Baseline-vs-value and the DA–NE baseline coupling use kept trials.** Step 1 used every trial with Q_sum, including trials without a response (55,700 vs 55,008 pair trials). Small effect expected.
- **Section 6 covariate:** the trial's ME in the same window as the response. For data_A I used ME's own data_A window (0.35–2.7 s), not the signal's. The alternative, ME in each signal's window, needs the grid. It could change DA's data_A row, because DA's window is 0.25–1.1 s.
- **ME's own terms use ME as a site** (≥ 5 sessions with usable bottom-camera ME; all 15 mice), not tied to a FIP site. The alternative is ME only on the sessions of the FIP sites with ME, which is almost the same set.
- **medNAcc** is reported as its own region (2 mice) and left out of the figures except baselines. The alternative is to pool it with latNAcc as "DA".
- **Grid parts (traces, lags) are not censored at the next go cue** (as in step 1), while the table's window values are. No common trial was affected at 0–2 s; the lags out to 3–4 s may include a few next-trial samples.
- **The first trial's baseline** is the partial on-grid mean (the table's behaviour). This adds 106 trials over step 1.
- **`poor_model_fit` drop:** on by default (decision 6). On DANE_bilateral all 10 flagged sessions lack RPE, so the drop and the missing-RPE filter remove the same sessions.

## Open questions for Matt

1. **DA RPE | rewarded:** is the mouse split (5 of 15 mice at or below zero) worth a look by fibre location or Q-model fit quality before step 3, or does it belong to A-3/A-4?
2. **Section 6 data_A covariate:** should it be ME in the signal's window (needs the grid) instead of ME's own window?
3. **Unit:** keep animal, or also report sites as the unit for the single-signal sections?
4. **Raw vs subtracted for DA:** the sign flip of the raw DA RPE terms argues for showing the subtracted values and saying why. Is that agreed?
5. The table default `TABLE_DIR` is the capsule scratch path. Upstream (`da-ne-paper-figures`) needs a path to a built table, or a frozen S-4 asset (S-7).
