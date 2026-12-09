# M-7 step 3b: refractory filter on S-4's lick times, lick counts per window, step 3a rerun

_2026-12-09, branch `remote/dane-m7-step3` (step 3a + `remote/dane-movement` merged in). Decided by Matt 2026-12-09:
(1) S-4's lick measures get a refractory filter, "30 ms or 40 is probably legitimate (can see from ILI
distribution)"; (2) lick counts per outcome window, so each RPE-slope window has its own lick covariate._

**Code:**
- `code/dane/shared/trial_table.py`: options `refractory_s` and `window_licks` (both off by default), with
  `refractory_mask`, `choice_licks`, `window_lick_counts`, `TABLE_DIR_V2`, `REFRACTORY_V2_S` (commit "S-4: ...").
- `code/dane/analysis/rpe_coding.py`, step 3a section: `site_lick_rpe_terms(..., window_counts=False)` and
  `run_licks(..., window_counts=False)` add the set `win_count` and `lick_beta_win`; `window_count_col`.
- Drivers: `docs/dane_ports/m7_step3b_ili.py` (ILI distribution), `m7_step3b_table_compare.py` (table v1 vs v2),
  `m7_step3b_licks.py` (step 3a rerun and comparison). Run each from `code/dane`; each takes about 1 min.
- **Table version 2** is in `/root/capsule/scratch/dane/s4/trial_table_v2/`. The shared cache
  `scratch/dane/s4/trial_table/` was not touched.

**Outputs:** `/root/capsule/scratch/dane/m7/step3b/` (figures `g1`–`g3`, `f1`–`f6`, and CSVs).

## Short answer

- **The ILI distribution has a separate cluster of short intervals.** It peaks at 15–25 ms and has a trough at
  75–80 ms. Real licking starts at about 80 ms (median ILI 164 ms). Every mouse shows it.
  - There is also a spike of switch pairs about 0.1 ms apart: one lick registered on both spouts at once.
  - **Threshold chosen: 40 ms, both spouts together.** It removes 81% of the short cluster (< 80 ms), against 69% at
    30 ms. Nothing below about 70 ms looks like a real lick in any mouse, so 40 ms removes no real licks.
- **The filter removes 19,969 of 1,213,122 licks (1.65%).** Per mouse, 0.5–4.3%.
  - Counts and bout lengths hardly change: mean licks in 0–2 s go from 6.17 to 6.07.
  - **`bout_rate` is fixed.** Kept trials above 15 licks/s fall from 419 to 20, and the maximum falls from 15,624 to
    24.7 licks/s.
- **Step 3a's conclusions stand.** With filtered licks, every RPE slope without lick covariates is unchanged (the
  signals are identical). With licks in 0–2 s, the slopes are within 0.01 of step 3a.
- **Licks counted inside each window give about the same slopes as licks in 0–2 s.**
  - In most cells the two are within ±0.03.
  - For ME on unrewarded trials, the window count raises the early slope more (0.30 vs 0.24). It raises the late and
    Rachel slopes less (0.25–0.29 vs 0.32–0.37).
  - Every RPE slope with the window count is still positive and significant, in every window, for NE, DA latNAcc
    and ME.
- **Bout rate is now usable.** Within outcome, mice lick slightly slower when RPE is high:
  - Rewarded trials: −0.15 licks/s per unit RPE (3/15 mice positive, p 0.0009).
  - Unrewarded trials: −0.25 licks/s per unit RPE (4/15 mice positive, p 0.003).
  - With a bout rate of about 6 licks/s, that is about 2–4%. Step 3a's bout-rate slopes were noise (p 0.8–1).

## 1. ILI distribution (raw)

**What was measured.** The ILIs come from the lick times S-4 uses: `df_events` `left_lick_time` /
`right_lick_time`, every lick of the session. That is 296 sessions, 15 mice and 1,213,122 licks (left 554,332,
right 658,790).

**Figures:**
- `g1_ili_pooled.png`: pooled ILIs, log x and 0–200 ms, per spout, switch pairs, and both spouts merged.
- `g2_ili_per_mouse_log.png`, `g3_ili_per_mouse_zoom.png`: the same per mouse.

**Fraction of ILIs below each threshold** (`ili_fractions.csv`):

| ILIs | n | < 20 ms | < 30 ms | < 40 ms | < 50 ms |
|---|---|---|---|---|---|
| same spout (each spout's own stream) | 1,212,530 | 0.75% | 1.20% | 1.43% | 1.58% |
| both spouts merged, any pair | 1,212,826 | 0.97% | 1.44% | 1.69% | 1.85% |
| merged, same-spout pairs | 1,143,425 | 0.79% | 1.26% | 1.50% | 1.66% |
| merged, switch pairs | 69,401 | 4.01% | 4.46% | 4.76% | 5.03% |

**Merged ILIs per 5 ms bin** (`ili_counts_5ms.csv`):

| 0–5 | 5–10 | 10–15 | 15–20 | 20–25 | 25–30 | 30–35 | 35–40 | 40–45 | 45–50 | 50–60 | 60–70 | 70–80 | 80–90 | 90–100 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 3,659 | 1,714 | 2,721 | 3,669 | 3,346 | 2,389 | 1,702 | 1,292 | 1,075 | 865 | 1,379 | 875 | 644 | 864 | 2,154 |

- **Same-spout pairs.** There is a hump at 15–25 ms, which is double detection of one contact. It decays to a trough
  at 75–80 ms. The lick rhythm then rises from about 80 ms.
- **Switch pairs.** 2,105 of them are under 5 ms, most about 0.1 ms apart: one contact registered on both spouts.
  Above 5 ms the switch ILIs are flat until the real switch ILIs (≥ 100 ms).
- **Per mouse,** merged ILIs < 40 ms range from 0.56% (800886) to 4.33% (809491). The < 40 ms share of switch pairs
  ranges from 0% to 15.5% (818585). The trough sits between 50 and 90 ms in every mouse (`g3`;
  `ili_fractions_per_mouse.csv`).

**Choice: 40 ms, applied to both spouts merged.**
- 40 ms rather than 30: the artefact cluster runs to about 75 ms. 40 ms removes 20.5k of the 25.3k merged ILIs
  under 80 ms; 30 ms removes 17.5k.
- Neither threshold comes near the real ILIs (≥ 80 ms in every mouse).
- Merged rather than per spout: this also removes the 0.1 ms two-spout coincidences. A tongue cannot touch one spout
  and then the other within 40 ms.

**Alternative explanation:** some ILIs of 40–75 ms may be real, e.g. a fast re-contact after a partial lick, or a
second contact during one long lick. A threshold at the trough (~75 ms) would also remove those. 40 ms stays inside
Matt's range and loses no part of the main ILI distribution.

## 2. The filter in S-4 (table version 2)

**The rule.** Licks are sorted, both spouts together. A lick is dropped when it is < 40 ms after the last *kept*
lick. A trial's choice lick (the one nearest lick within 1 ms of `choice_time`) is always kept. That rule never
fired: no choice lick had a kept lick < 40 ms before it.
- When two licks are about 0.1 ms apart, the earlier one is kept, with its spout. So for those, the spout of the kept
  lick is arbitrary.

**Licks removed** (`licks_removed.csv`, `scratch/dane/s4/trial_table_v2/licks.csv`). 16,818 of the removed licks
followed a kept lick on the same spout; 3,151 followed one on the other spout. Every one of the 296 sessions lost
some.

| mouse | sessions | licks | removed | % |
|---|---|---|---|---|
| all | 296 | 1,213,122 | 19,969 | 1.65 |
| 800886 | 15 | 57,103 | 304 | 0.53 |
| 808054 | 19 | 68,446 | 1,875 | 2.74 |
| 808057 | 17 | 68,115 | 489 | 0.72 |
| 809487 | 14 | 56,393 | 339 | 0.60 |
| 809491 | 22 | 68,978 | 2,974 | 4.31 |
| 813929 | 16 | 72,423 | 1,000 | 1.38 |
| 815334 | 23 | 96,214 | 1,452 | 1.51 |
| 816212 | 19 | 68,161 | 515 | 0.76 |
| 816214 | 5 | 16,210 | 110 | 0.68 |
| 816883 | 20 | 105,130 | 2,492 | 2.37 |
| 818580 | 19 | 97,183 | 1,449 | 1.49 |
| 818585 | 31 | 123,480 | 3,132 | 2.54 |
| 818586 | 22 | 68,185 | 1,465 | 2.15 |
| 820688 | 31 | 137,906 | 1,138 | 0.83 |
| 820691 | 23 | 109,195 | 1,235 | 1.13 |

**Every lick measure, before and after, on the 132,257 kept trials** (`lick_measures_before_after.csv`).
Trials, flags, RT, value columns and `signals.parquet` are identical to version 1 (checked).

| measure | trials with a value, before → after | mean before → after | median | 99th pct | max | trials changed |
|---|---|---|---|---|---|---|
| licks_0_2s | 132,257 → 132,257 | 6.17 → 6.07 | 5 → 4 | 14 → 14 | 26 → 18 | 10,322 (7.8%) |
| licks_to_next_cue | 132,257 | 8.72 → 8.58 | 7 → 6 | 35 → 35 | 146 → 145 | 13,163 (10.0%) |
| bout_licks | 132,257 | 6.74 → 6.64 | 4 → 4 | 26 → 25 | 96 → 91 | 10,737 (8.1%) |
| bout_duration (s) | 132,257 | 0.998 → 0.997 | 0.637 → 0.636 | 4.27 → 4.27 | 17.6 → 17.6 | 2,741 (2.1%) |
| bout_rate (licks/s) | 122,744 → 122,545 | 7.01 → 5.80 | 5.95 → 5.88 | 11.3 → 8.5 | 15,624 → 24.7 | 10,737 (8.1%) |
| bout_median_ili (s) | 122,744 → 122,545 | 0.173 → 0.175 | 0.164 → 0.166 | 0.395 → 0.399 | 0.700 → 0.700 | 10,728 (8.1%) |
| licks_other_spout | 132,257 | 0.469 → 0.444 | 0 → 0 | 8 → 8 | 103 → 103 | 1,944 (1.5%) |
| last_lick_after_choice (s) | 132,257 | 3.419 → 3.419 | 1.717 | 21.9 | 1235 | 2,569 (1.9%) |
| time_to_next_cue (s) | 132,027 | unchanged | | | | 0 |

Notes on the table:
- 199 more trials have a 1-lick bout after filtering. Their `bout_rate` and `bout_median_ili` are NaN.
- 20 kept trials still exceed 15 licks/s: 18 two-lick and 2 three-lick bouts with median ILIs of 41–66 ms, from the
  tail of the artefact cluster.
- After filtering, no trial has `bout_median_ili` < 40 ms.

**Per-window lick counts** (kept trials; `window_lick_counts.csv`). `licks_full_0_2` equals `licks_0_2s` on every
kept trial, which is a check.

| column | unrewarded mean (median) | rewarded mean (median) | r with licks 0–2 s, unrew. / rew. |
|---|---|---|---|
| licks_early_0_0.5 | 2.30 (2) | 3.62 (4) | 0.70 / 0.43 |
| licks_late_0.5_2 | 0.47 (0) | 6.18 (6) | 0.87 / 0.97 |
| licks_full_0_2 | 2.78 (2) | 9.80 (10) | 1 / 1 |
| licks_rachel_0.33_1 | 0.59 (0) | 3.75 (4) | 0.82 / 0.69 |
| licks_rachel_0.33_1.5 | 0.69 (0) | 5.91 (6) | 0.89 / 0.90 |
| licks_data_A_PL (0.40–3.00) | 0.73 (0) | 8.09 (8) | 0.84 / 0.87 |
| licks_data_A_latNAcc (0.25–1.10) | 0.80 (0) | 4.90 (5) | 0.89 / 0.75 |
| licks_data_A_ME_bottom (0.35–2.70) | 0.80 (0) | 8.02 (8) | 0.88 / 0.91 |

(Also `licks_data_A_medNAcc`, `_ME_side` and `_ME_whiskerpad`.) On unrewarded trials, most windows after 0.33 s hold
no lick on most trials.

**Alternative explanation:** the filter could merge two real fast contacts into one lick. Since the cluster sits
well apart from the lick rhythm, that would be rare. It would bias counts down by at most the 1.65% removed.

## 3. Step 3a rerun on version 2

**Same selection, trials and model as step 3a:**
- The model is `window_bs ~ 1 + RPE + rt + trial_frac [+ licks]`, one fit per site × session × outcome. Fits go site
  → mouse, with Wilcoxon over mice.
- n at every filter is identical to step 3a (`counts.csv`; `counts_3a_vs_3b.csv` differs only in the order of
  repeated row names):
  - FIP site rule: 283,638 rows, 38 sites, 286 sessions, 15 mice.
  - ME bottom as a site: 111,805 rows, 15 sites, 251 sessions, 15 mice.
  - (i): 127,704 trials (60,046 rewarded, 67,658 unrewarded).
- No row lacked a window count, and no cell had < 20 trials. Mice: NE 10, DA latNAcc 15, ME 15; medNAcc (2 mice) is
  in the CSV, not interpreted.

**The new covariate set** is `win_count`: the licks inside the window being fit. For `data_A`, that is the region's
own window (ME: the `ME_bottom` window).

**Figures:**
- `f4_rpe_slope_3a_vs_3b.png`: every window, 3a vs 3b, without licks, with licks in 0–2 s, and with licks in the
  window.
- `f5_rpe_slope_window_count_per_mouse.png`: per mouse, early, Rachel 0.33–1 and full 0–2.
- `f1`–`f3`, `f6`: step 3a's figures on the filtered licks.

### (i) Lick measures vs RPE within outcome, after the filter

ρ and slopes barely change, except bout rate (`lick_summary_3a_vs_3b.csv`). Values are mean of mouse means, with
mice > 0 of 15 and Wilcoxon p.

| measure | outcome | ρ 3a → 3b | slope (+ rt, trial pos.) 3a | slope 3b |
|---|---|---|---|---|
| bout_rate | rewarded | −0.061 (4/15) → −0.069 (3/15, p 0.003) | +0.19 licks/s (7/15, p 1) | **−0.15 licks/s (3/15, p 0.0009)** |
| bout_rate | unrewarded | −0.095 (1/15) → −0.099 (1/15, p 2e-4) | +2.84 (7/15, p 0.8) | **−0.25 licks/s (4/15, p 0.003)** |
| bout_median_ili | rewarded | +0.024 (9/15) → +0.027 (9/15, p 0.28) | +2.8 ms (11/15, p 0.008) | +3.6 ms (14/15, p 3e-4) |
| bout_median_ili | unrewarded | +0.101 → +0.108 (14/15, p 1e-4) | +12.7 ms (15/15) | +13.5 ms (14/15, p 1e-4) |
| licks_0_2s | rewarded / unrewarded | −0.108 / −0.174 → −0.112 / −0.175 | −1.05 / −0.73 | −1.07 / −0.71 (0/15, 1/15) |
| licks_other_spout | rewarded / unrewarded | +0.112 / +0.125 → +0.110 / +0.125 (15/15) | +0.36 / +0.50 | +0.33 / +0.48 |

- **Bout rate.** A bout of 6 licks/s runs about 0.15–0.25 licks/s slower per unit RPE. The per-mouse slopes now agree
  with ρ.
- **Alternative explanation:** a slower rate at high RPE (low Q_chosen) is less vigorous licking when less was
  expected, the same value effect as the counts. It is not evidence that lick rate tracks surprise.

### (ii) RPE slope of DA, NE and ME: without licks, with licks in 0–2 s, with licks in the window

Each cell is the mean over mice (mice > 0 / mice, Wilcoxon p). The 3b columns use the filtered licks (CSV:
`rpe_slope_3a_vs_3b.csv`).
- "No licks" is the same in 3a and 3b. "3b + 0–2 s" differs from 3a's by ≤ 0.01 everywhere.
- For `full_0_2`, the window count *is* licks 0–2 s.

| signal | outcome | window | no licks | 3a + licks 0–2 s | 3b + licks 0–2 s | **3b + licks in window** | slope on window count (per lick) |
|---|---|---|---|---|---|---|---|
| NE PL | rew | early 0–0.5 | 0.24 (10/10, .002) | 0.27 (10/10) | 0.28 (10/10, .002) | 0.27 (10/10, .002) | 0.09 (9/10, .004) |
| NE PL | rew | late 0.5–2 | 0.37 (10/10, .002) | 0.44 | 0.44 (10/10) | 0.43 (10/10, .002) | 0.04 (9/10, .006) |
| NE PL | rew | full 0–2 | 0.34 (10/10, .002) | 0.40 | 0.40 (10/10) | 0.40 (10/10, .002) | 0.03 (8/10, .01) |
| NE PL | rew | Rachel 0.33–1 | 0.29 (10/10, .002) | 0.38 | 0.38 (10/10) | 0.36 (10/10, .002) | 0.10 (10/10, .002) |
| NE PL | rew | Rachel 0.33–1.5 | 0.34 (10/10, .002) | 0.41 | 0.41 (10/10) | 0.41 (10/10, .002) | 0.05 (9/10, .006) |
| NE PL | rew | data A | 0.37 (10/10, .002) | 0.44 | 0.44 (10/10) | 0.42 (10/10, .002) | 0.03 (9/10, .004) |
| NE PL | unrew | early 0–0.5 | 0.15 (9/10, .01) | 0.19 (10/10) | 0.19 (10/10, .002) | 0.19 (10/10, .002) | 0.07 (9/10, .004) |
| NE PL | unrew | late 0.5–2 | 0.17 (7/10, .03) | 0.28 (10/10) | 0.29 (10/10, .002) | 0.23 (10/10, .002) | 0.18 (10/10, .002) |
| NE PL | unrew | full 0–2 | 0.17 (8/10, .01) | 0.26 (10/10) | 0.26 (10/10, .002) | 0.26 (10/10, .002) | 0.11 (10/10, .002) |
| NE PL | unrew | Rachel 0.33–1 | 0.12 (8/10, .04) | 0.20 (9/10) | 0.21 (9/10, .004) | 0.17 (9/10, .006) | 0.17 (10/10, .002) |
| NE PL | unrew | Rachel 0.33–1.5 | 0.14 (8/10, .02) | 0.24 (10/10) | 0.25 (10/10, .002) | 0.21 (10/10, .002) | 0.16 (10/10, .002) |
| NE PL | unrew | data A | 0.18 (9/10, .01) | 0.27 (10/10) | 0.28 (10/10, .002) | 0.24 (10/10, .002) | 0.12 (10/10, .002) |
| DA latNAcc | rew | early 0–0.5 | 0.26 (12/15, .05) | 0.40 (13/15) | 0.41 (13/15, .007) | 0.41 (13/15, .003) | 0.59 (15/15, 6e-5) |
| DA latNAcc | rew | late 0.5–2 | 0.16 (9/15, .11) | 0.31 (12/15) | 0.31 (12/15, .002) | 0.30 (12/15, .003) | 0.13 (15/15, 6e-5) |
| DA latNAcc | rew | full 0–2 | 0.19 (10/15, .07) | 0.33 (13/15) | 0.34 (13/15, .002) | 0.34 (13/15, .002) | 0.12 (15/15, 6e-5) |
| DA latNAcc | rew | Rachel 0.33–1 | 0.35 (10/15, .07) | 0.57 (13/15) | 0.58 (13/15, .002) | 0.55 (13/15, .002) | 0.43 (15/15, 6e-5) |
| DA latNAcc | rew | Rachel 0.33–1.5 | 0.24 (10/15, .10) | 0.43 (13/15) | 0.44 (13/15, .002) | 0.43 (13/15, .002) | 0.22 (15/15, 6e-5) |
| DA latNAcc | rew | data A | 0.33 (10/15, .08) | 0.54 (13/15) | 0.55 (13/15, .002) | 0.56 (13/15, .002) | 0.38 (15/15, 6e-5) |
| DA latNAcc | unrew | early 0–0.5 | 0.06 (8/15, .49) | 0.18 (11/15) | 0.18 (11/15, .01) | 0.19 (12/15, .01) | 0.28 (15/15, 6e-5) |
| DA latNAcc | unrew | late 0.5–2 | 0.46 (15/15, 6e-5) | 0.51 | 0.51 (15/15) | 0.48 (15/15, 6e-5) | 0.07 (13/15, .001) |
| DA latNAcc | unrew | full 0–2 | 0.36 (15/15, 6e-5) | 0.42 | 0.42 (15/15) | 0.42 (15/15, 6e-5) | 0.07 (15/15, 6e-5) |
| DA latNAcc | unrew | Rachel 0.33–1 | 0.43 (15/15, 6e-5) | 0.53 | 0.53 (15/15) | 0.48 (15/15, 6e-5) | 0.15 (15/15, 6e-5) |
| DA latNAcc | unrew | Rachel 0.33–1.5 | 0.45 (15/15, 6e-5) | 0.52 | 0.53 (15/15) | 0.49 (15/15, 6e-5) | 0.09 (14/15, 2e-4) |
| DA latNAcc | unrew | data A | 0.40 (15/15, 6e-5) | 0.50 | 0.50 (15/15) | 0.48 (15/15, 6e-5) | 0.13 (15/15, 6e-5) |
| ME bottom | rew | early 0–0.5 | 0.19 (13/15, .001) | 0.27 (15/15) | 0.27 (15/15) | 0.26 (15/15, 6e-5) | 0.29 (15/15, 6e-5) |
| ME bottom | rew | late 0.5–2 | 0.18 (12/15, .008) | 0.31 | 0.32 (15/15) | 0.29 (15/15, 6e-5) | 0.12 (15/15, 6e-5) |
| ME bottom | rew | full 0–2 | 0.18 (13/15, .003) | 0.30 | 0.31 (15/15) | 0.31 (15/15, 6e-5) | 0.10 (15/15, 6e-5) |
| ME bottom | rew | Rachel 0.33–1 | 0.16 (13/15, .02) | 0.29 (14/15) | 0.29 (14/15) | 0.29 (15/15, 6e-5) | 0.25 (15/15, 6e-5) |
| ME bottom | rew | Rachel 0.33–1.5 | 0.16 (13/15, .02) | 0.29 | 0.29 (15/15) | 0.29 (15/15, 6e-5) | 0.16 (15/15, 6e-5) |
| ME bottom | rew | data A | 0.23 (13/15, .002) | 0.35 | 0.36 (15/15) | 0.32 (15/15, 6e-5) | 0.09 (15/15, 6e-5) |
| ME bottom | unrew | early 0–0.5 | 0.15 (11/15, .02) | 0.24 (15/15) | 0.24 (15/15) | **0.30** (15/15, 6e-5) | 0.32 (15/15, 6e-5) |
| ME bottom | unrew | late 0.5–2 | 0.22 (13/15, .001) | 0.37 | 0.37 (15/15) | 0.29 (15/15, 6e-5) | 0.28 (15/15, 6e-5) |
| ME bottom | unrew | full 0–2 | 0.20 (14/15, 4e-4) | 0.34 | 0.34 (15/15) | 0.34 (15/15, 6e-5) | 0.18 (15/15, 6e-5) |
| ME bottom | unrew | Rachel 0.33–1 | 0.15 (11/15, .03) | 0.31 (14/15) | 0.32 (14/15) | 0.25 (14/15, 3e-4) | 0.40 (15/15, 6e-5) |
| ME bottom | unrew | Rachel 0.33–1.5 | 0.19 (12/15, .005) | 0.35 | 0.35 (15/15) | 0.29 (15/15, 6e-5) | 0.29 (15/15, 6e-5) |
| ME bottom | unrew | data A | 0.21 (13/15, 4e-4) | 0.33 | 0.33 (15/15) | 0.28 (15/15, 6e-5) | 0.18 (15/15, 6e-5) |

(Where p is omitted in a "+ licks" column, p ≤ 0.002 for NE and ≤ 6e-5 for ME.)

**Reading:**
- **The refractory filter changes nothing in (ii).** Licks in 0–2 s move by ≤ 0.01 and their covariation with RPE is
  intact.
- **Licks in the window vs licks in 0–2 s.**
  - Early window: the window count does at least as well (DA unrewarded 0.19, 12/15, p 0.01; ME unrewarded 0.30 vs
    0.24).
  - Windows after 0.33–0.5 s, unrewarded trials: the window count raises the RPE slope *less* than licks in 0–2 s.
    NE late 0.23 vs 0.29; NE Rachel 0.33–1 0.17 vs 0.21; DA Rachel 0.33–1 0.48 vs 0.53; ME late 0.29 vs 0.37.
    On most unrewarded trials there are no licks in those windows (median 0). So the lick count most tied to RPE
    is the one before the window (the early licks after a no-reward choice).
  - Rewarded trials: the two counts agree within ±0.03.
- **Every RPE slope stays positive and significant with the window's own lick count.**
  - NE PL: 10/10 mice in every window and outcome, except Rachel 0.33–1 unrewarded (9/10, p 0.006).
  - DA latNAcc: 12–15/15, p ≤ 0.01. That includes rewarded trials, which are n.s. without licks.
  - ME: 14–15/15.
- **Each signal's slope on licks inside the window** is positive in nearly every mouse.
  - It is largest in the early window: DA rewarded 0.59 z per lick, against 0.12 for licks in 0–2 s.
  - The step 3a direction holds: signals rise with licks, licks fall with RPE, so controlling for licks raises the
    RPE slope.

**Alternative explanations:**
- Licks before a window can drive the signal inside it, through sensor or motion artefact, or through a slow
  indicator such as GCaMP in LC axons. A count limited to the window then misses part of the lick effect. That fits
  the late-window unrewarded slopes being raised less by the window count than by licks in 0–2 s.
- As in step 3a, lick counts stand in for expected value (within outcome, RPE = −Q_chosen + const). So "+ licks"
  slopes are RPE given licking, not a cleaner RPE. M-10's matching is the covariate-free check.

## Open

- **Switching the shared cache** (lead, at merge): point `analysis/rpe_coding.TABLE_DIR` (and every module with its own copy of the path: `analysis/lick_matched_outcome.TABLE_DIR`, the S-4 check
  drivers) to
  `trial_table.TABLE_DIR_V2`. Or rebuild version 2 into the old folder with
  `python -m shared.trial_table /root/capsule/scratch/dane/s4/trial_table 10 --refractory 0.04 --window-licks`.
  Only the lick columns change, and the new `licks_*` columns are added; signals are identical.
  - If the default should become version 2 without flags, set `build(refractory_s=REFRACTORY_V2_S,
    window_licks=True)` as the defaults. That is a one-line change, left for Matt and the lead.
- **Lick covariates from before the window** (licks from the choice to the window's end) would test the slow-indicator
  explanation above. Not done.
- **`bout_rate` as a covariate** (now clean) was not added to the sets. It is NaN on 1-lick bouts (7% of kept
  trials), so it would change the trial set.
- **20 trials still above 15 licks/s** (2–3-lick bouts with ILIs of 41–66 ms). A 75 ms threshold would remove them; left at
  40 ms per Matt's range.
- Step 3a's open items stand: time-resolved version, ME + licks together, rewarded trials with ≤ 2 licks, and (iii).

## Choices I made

| choice | main alternative | likely matters? |
|---|---|---|
| **40 ms threshold** (not 30) | 30 ms; or the trough at ~75 ms | Little: 30 ms removes ~3k fewer licks, 75 ms ~4.8k more. Neither touches the lick rhythm (≥ 80 ms). The (ii) slopes moved ≤ 0.01 even from no filter |
| **Refractory on both spouts merged**, earlier lick kept | per spout only (left and right separately) | Small: it adds 3,151 removed switch licks, mostly 0.1 ms two-spout coincidences. Per spout would leave those as extra `licks_other_spout` |
| **Choice licks always kept** (nearest lick within 1 ms of `choice_time`) | no protection | No: the rule never fired |
| **Filter applied to every lick of the session**, before cutting per trial | filter only licks after the choice | No for post-choice measures (the earliest post-choice lick is the choice lick, which is kept) |
| **Window counts from the choice lick** (as `licks_0_2s`), start inclusive, end exclusive, cut at the next go cue | from `outcome` (the signal windows' zero; within 1 ms of the choice) | No: same within 1 ms; `licks_full_0_2 == licks_0_2s` |
| **`data_A` window count per region** (ME: the `ME_bottom` window) | one data window for all | No for FIP; it is the window being fit |
| **`win_count` alone as the per-window set** (no bout measures) | window count + bout duration | Small: in 3a, bout measures added nothing beyond the count |
| **Old 0–2 s sets kept in 3b** (on filtered licks), for the comparison | drop them | No |
| **New table in `trial_table_v2/`, options off by default** | change the default now | Not for results; needs the switch above |
| **Step 3a's cached results** (`step3/res.pkl`) used for the 3a columns | rerun 3a | No: "no licks" is identical in both |
| **Selection, nuisance, unit, minimum 20 trials, ME bottom**: as step 3a | | See step 3a's table |
