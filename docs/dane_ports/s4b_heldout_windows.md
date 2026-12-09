# S-4b: data-driven outcome windows chosen on held-out data (method B)

_2026-12-09, branch `remote/dane-s4b-heldout-windows` (from `remote/dane-movement`). Plan row S-4b._

**Answer in one line:** method A's windows barely move when they are chosen on half the data, so its
effect sizes are not inflated by choosing on the same data. Method B (chosen on the other half) gives
the same values to within about 1% for every signal and term. That holds for the session split, the
trial split and leave-one-mouse-out. The one exception is DA medNAcc, which has only 2 mice.

## What was built

- **`code/dane/shared/heldout_windows.py`** (new file; no existing signature changed, `trial_table.py` untouched):
  - `build_trial_traces` / `load_trial_traces` build the cache of each trial's trace around the outcome, for every trial × signal. They use S-4's own session reader (`trial_table._session`), unchanged. The cache is 672,173 × 121 lags, float32, 325 MB, and takes 49 s to build on 12 workers. The S-4 cache keeps only session means, so it cannot give held-out trial values.
  - `split_halves(trials, unit, seed)` assigns each trial to half 0 or 1:
    - `unit="session"` splits each mouse's sessions in date order.
    - `unit="trial"` splits the trials within each session.
    - `seed=None` alternates (0, 1, 0, …). A seed shuffles which items go to which half before alternating.
  - `half_traces` gives the session mean trace by outcome on a mask of trials. It is the same table as S-4's `traces.pkl`.
  - `choose_windows` is S-4's `data_driven_windows`, using S-4's grouping: region for FIP, trace for ME.
  - `window_values` takes the mean of each trial's trace over its group's window.
  - `heldout_windows` does two-fold cross-fitting. It chooses windows on half 0 and gives values for half-1 trials, then does the reverse. So every trial gets a value from a window not chosen on it.
  - `leave_one_mouse_out_windows` chooses the window on all other mice, for each mouse.
  - `write_default` / `load_default` write and read the default split: `windows_B.csv` and `data_B.parquet` (`ses_idx, trial, signal, half, data_B, data_B_bs`).
  - Build everything with `python -m shared.heldout_windows` from `code/dane`.
- **`docs/dane_ports/s4b_check_cache.py`** checks that the cache reproduces S-4:
  - Every fixed window and `data_A` value in `signals.parquet` matches to ≤ 3.4e-7 (float32 precision), with 0 NaN mismatches over 672,173 rows.
  - All 2,764 non-empty traces in `traces.pkl` match to ≤ 3.3e-8, with equal n.
  - Method A rerun on the cache gives S-4's six windows exactly.
- **`docs/dane_ports/s4b_heldout_windows.py`**: step 1 (raw look, split stability) and step 3 (held-out check).

Outputs are in `/root/capsule/scratch/dane/s4b/`. The S-4 cache was read only.

| file | contents |
|---|---|
| `trial_traces*.{npy,parquet}` | per-trial trace cache |
| `windows_by_split.csv`, `values_by_split.parquet` | windows and values for 42 splits |
| `window_stability.csv` | window table per split |
| `windows_lomo.csv` | leave-one-mouse-out windows |
| `heldout_summary_all.csv`, `heldout_animals_all.csv`, `heldout_comparison.csv` | held-out check |
| `counts_*.csv` | n at every filter |
| `windows_B.csv`, `data_B.parquet` | the default split |
| `fig/` | figures |

Copies of the figures and the two main tables are in `docs/dane_ports/s4b/`.

## n at every filter

**Choosing windows (S-4's rule for method A).** These are kept trials of every site in the table, with no session minimum and nothing else dropped. Kept = responded, minus auto water, minus the trial after auto water.

| step | sessions | mice | sites | rows |
|---|---|---|---|---|
| table | 296 | 15 | | 143,839 trials |
| kept trials | 296 | 15 | | 132,257 trials |
| DA latNAcc (kept trial × site) | 296 | 15 | 25 | 202,040 |
| DA medNAcc | 62 | 2 | 2 | 29,617 |
| NE PL | 132 | 10 | 13 | 64,168 |
| ME bottom / side / whisker pad | 258 / 231 / 231 | 15 / 14 / 14 | 1 per mouse | 115,123 / 104,194 / 104,194 |

**Halves of the alternate splits (kept trials):**

| split | half 0 | half 1 |
|---|---|---|
| by session | 153 sessions, 15 mice, 68,465 trials | 143 sessions, 15 mice, 63,792 trials |
| by trial | 296 sessions, 15 mice, 66,159 trials | 296 sessions, 15 mice, 66,098 trials |

**Held-out check (M-7 step 2's selection).**
- FIP signals use the site rule with ≥ 5 sessions per site, counting every session (`need_me=False`).
- Each ME trace is its own site, with ≥ 5 sessions of usable ME.
- Then: kept trials; `poor_model_fit` sessions dropped (10 flagged); RPE present and not flat; baseline and every window finite.
- Full log: `counts_heldout.csv`.

| group | candidate rows | − poor fit | in the fits: rows (sessions, mice, sites) |
|---|---|---|---|
| FIP, site rule (38 sites; dropped 809487 PL(R) with 1 session, 809491 latNAcc(L) with 3) | 320,656 → kept 294,403 | 284,454 (286 sessions) | 283,638 |
| of which DA latNAcc | | | 193,417 (286, 15, 24) |
| of which DA medNAcc | | | 29,031 (61, 2, 2) |
| of which NE PL | | | 61,190 (128, 10, 12) |
| ME bottom | 125,439 → kept 115,123 | 112,106 (251) | 111,805 (251, 15, 15) |
| ME side | 110,608 → kept 102,794 | 100,249 (221) | 99,969 (221, 13, 13); 818586 dropped (4 sessions) |
| ME whisker pad | 110,608 → kept 102,794 | 100,249 (221) | 99,969 (221, 13, 13); 818586 dropped (4 sessions) |

These counts and the method-A results match M-7 step 2 exactly. For example: DA reward 1.684, DA RPE | rewarded 0.234 (p 0.12), NE RPE | rewarded 0.367, ME reward 0.763.

## Step 1: raw look and how stable the windows are

**Method-A traces** (`s4b/s4b_1_methodA_traces.png`). Each panel shows the per-mouse rewarded − unrewarded trace in grey, the animal mean in colour, the half-peak line dotted, and the window shaded.
- **DA:** sharp and consistent across mice. latNAcc peaks at 0.45 s; every mouse rises and falls together.
- **NE PL:** a broad plateau from ~0.4 to ~2.5 s that varies a lot between mice; two mice go negative after 3 s.
- **ME:** all three traces have a broad hump from 0.3 to 3 s. Side-camera ME also has a fast step at ~0.3 s.

**Windows on split halves** (`s4b/s4b_2_split_windows.png`, `window_stability.csv`). For each split type: the alternate split, plus 20 seeded splits × 2 halves = 40 windows.

| signal | A (all data) | session alt: half 0 \| half 1 | session, 20 random: start / end, median [min, max] | trial alt: half 0 \| half 1 | trial, 20 random: start / end, median [min, max] |
|---|---|---|---|---|---|
| DA latNAcc | 0.25–1.10 | 0.25–1.10 \| 0.25–1.10 | 0.25 [0.25, 0.25] / 1.10 [1.05, 1.10] | 0.25–1.10 \| 0.25–1.10 | 0.25 [0.25, 0.25] / 1.10 [1.10, 1.10] |
| DA medNAcc | 0.30–1.45 | 0.30–1.45 \| 0.30–1.45 | 0.30 [0.30, 0.30] / 1.45 [1.40, 1.50] | 0.30–1.45 \| 0.30–1.45 | 0.30 [0.30, 0.30] / 1.45 [1.45, 1.45] |
| NE PL | 0.40–3.00 | 0.35–3.00 \| 0.40–2.95 | 0.40 [0.35, 0.40] / 2.95 [2.80, 3.15] | 0.40–3.00 \| 0.35–2.95 | 0.40 [0.35, 0.40] / 3.00 [2.90, 3.05] |
| ME bottom | 0.35–2.70 | 0.35–2.70 \| 0.35–2.75 | 0.35 [0.35, 0.35] / 2.70 [2.60, 2.80] | 0.35–2.70 \| 0.35–2.70 | 0.35 [0.35, 0.35] / 2.70 [2.65, 2.75] |
| ME side | 0.25–3.10 | 0.25–3.00 \| 0.25–3.25 | 0.25 [0.25, 0.30] / 3.08 [2.85, 3.25] | 0.25–3.10 \| 0.25–3.05 | 0.25 [0.25, 0.30] / 3.05 [3.00, 3.15] |
| ME whisker pad | 0.40–3.00 | 0.40–2.95 \| 0.40–3.15 | 0.40 [0.40, 0.45] / 3.00 [2.70, 3.20] | 0.40–3.00 \| 0.40–2.95 | 0.40 [0.40, 0.40] / 3.00 [2.95, 3.05] |

How much the window edges move across the 40 random halves:

| | session split | trial split |
|---|---|---|
| SD of start | ≤ 0.025 s for every signal | ≤ 0.025 s for every signal |
| SD of end | 0.02 s (DA) to 0.10 s (ME whisker pad, ME side) | ≤ 0.03 s |
| halves giving exactly A's window | 75% (DA latNAcc); 18–38% (NE, ME) | 100% (DA latNAcc); 30–95% (NE, ME) |

- **The window start never moves more than one 50-ms bin.**
- **The end is less certain**, by up to ±0.3 s for NE and ME. Their difference decays slowly, so the half-peak crossing is shallow.
- **The peak itself is unstable** for NE PL (0.75–1.85 s) and ME side (0.95–1.70 s), because the difference is a plateau. The half-peak span is robust; the peak time is not, and should not be read as a result.
- **The session split moves the end about 3× more than the trial split.** The trial split's halves share every session, so they are not independent.
- *What else could explain the stability:* the window is chosen on a 15-mouse mean of large, consistent differences. It would move more with fewer mice or a weaker contrast, as medNAcc's leave-one-mouse-out below shows.

## Step 3: held-out check (how much of method A was circular)

**Method.** The terms are M-7 step 2's, per site × session, then site mean, then mouse mean, then Wilcoxon over mice. All values are baseline-subtracted (`*_bs`).
- **rewarded − unrewarded:** the raw difference of means, on the same trials as the fits.
- **reward, RPE | rewarded, RPE | unrewarded:** OLS `y ~ 1 + rewarded + RPE·rew + RPE·unrew + rt + trial_frac` (`fit_rpe_terms` with the table's nuisance terms).

**Windows compared on the same trials:**
- A: chosen on all data.
- B by session and B by trial: cross-fitted, so every trial's window was chosen on the other half. Each is the median over 20 seeded splits.
- LOMO: each mouse's window chosen on the other mice.
- Two fixed windows: Rachel's 0.33–1 s and full 0–2 s.

Figure: `s4b/s4b_3_heldout_terms.png` (per mouse in grey, mean in colour, Wilcoxon p above). Full table: `heldout_comparison.csv`, which also has the alternate splits and the range over splits.

Values are mean over mice (Wilcoxon p, mice positive). "≈ A" means the same to the third decimal, with the same p and the same count positive.

| signal, term | A | B session (20 splits) | B trial | LOMO | Rachel 0.33–1 | full 0–2 | (A − B session)/A, median [range over splits] |
|---|---|---|---|---|---|---|---|
| DA latNAcc (15), rew − unrew | 1.971 (6e-5; 15/15) | 1.981 [1.971, 1.994] | ≈ A | 1.975 | 2.093 | 1.205 | −0.5% [−1.2, 0] |
| DA latNAcc, reward | 1.684 (6e-5) | 1.693 | ≈ A | 1.688 | 1.789 | 0.996 | −0.5% [−1.3, 0] |
| DA latNAcc, RPE \| rew | 0.234 (0.12; 10/15) | 0.236 (p ≤ 0.12) | ≈ A | 0.237 | 0.248 (0.12) | 0.132 (0.17) | −0.9% [−2.6, 0] |
| DA latNAcc, RPE \| unrew | 0.445 (6e-5; 15/15) | 0.443 | ≈ A | 0.440 | 0.475 | 0.383 | +0.3% [0, +0.9] |
| DA medNAcc (2), rew − unrew | 1.491 (0.5) | 1.491 | ≈ A | 1.479 | 1.719 | 1.071 | 0% |
| DA medNAcc, RPE \| rew | 0.056 (1; 1/2) | 0.056 | ≈ A | **0.069 (2/2)** | 0.054 | 0.026 | 0% [−3, +4]; LOMO −23% |
| DA medNAcc, RPE \| unrew | 0.139 (0.5) | 0.139 | ≈ A | **0.122** | 0.138 | 0.064 | 0% [−1, +1]; LOMO +12% |
| NE PL (10), rew − unrew | 0.444 (0.002; 10/10) | 0.444 [0.439, 0.451] | 0.444 | 0.433 | 0.442 | 0.400 | 0% [−1.6, +1.2] |
| NE PL, reward | 0.161 (0.084; 8/10) | 0.162 (p 0.06–0.084) | 0.162 | 0.154 | 0.232 (0.010) | 0.149 (0.010) | −0.9% [−4.6, +1.0] |
| NE PL, RPE \| rew | 0.367 (0.002; 10/10) | 0.366 | 0.366 | 0.361 | 0.305 | 0.332 | +0.2% [−0.3, +1.5] |
| NE PL, RPE \| unrew | 0.182 (0.014; 8/10) | 0.181 (p ≤ 0.027) | 0.182 (p ≤ 0.020) | 0.178 (0.014) | 0.105 (0.084) | 0.162 (0.014) | +0.5% [−0.2, +1.0] |
| ME bottom (15), rew − unrew | 0.949 (6e-5; 15/15) | 0.948 | ≈ A | 0.943 | 0.987 | 0.882 | 0% [−0.4, +0.6] |
| ME bottom, reward | 0.763 (6e-5) | 0.763 | ≈ A | 0.758 | 0.864 | 0.727 | +0.1% |
| ME bottom, RPE \| rew | 0.196 (0.003; 13/15) | 0.196 (p ≤ 0.004) | ≈ A | 0.195 | 0.128 (0.041) | 0.153 (0.008) | −0.1% [−1.2, +1.0] |
| ME bottom, RPE \| unrew | 0.227 (2e-4; 14/15) | 0.227 | ≈ A | 0.226 | 0.170 (0.018) | 0.220 | +0.1% |
| ME side (13), rew − unrew | 0.706 (2e-4; 13/13) | 0.712 | 0.709 | 0.703 | 0.816 | 0.709 | −0.8% [−2.5, +0.4] |
| ME side, reward | 0.485 (2e-4) | 0.491 | 0.489 | 0.483 | 0.634 | 0.525 | −1.1% [−3.8, +0.6] |
| ME side, RPE \| rew | 0.263 (0.001; 11/13) | 0.262 | 0.262 | 0.262 | 0.221 (0.021) | 0.209 | 0% [−0.5, +0.9] |
| ME side, RPE \| unrew | 0.216 (7e-4; 12/13) | 0.217 | 0.216 | 0.215 | 0.179 | 0.207 | −0.7% [−1.4, +0.3] |
| ME whisker pad (13), rew − unrew | 0.778 (2e-4; 13/13) | 0.779 | 0.778 | 0.771 | 0.757 | 0.713 | −0.1% [−1.6, +0.8] |
| ME whisker pad, reward | 0.570 (2e-4) | 0.571 | 0.570 | 0.562 | 0.584 | 0.515 | −0.2% [−2.9, +1.1] |
| ME whisker pad, RPE \| rew | 0.241 (0.001; 11/13) | 0.240 | 0.241 | 0.240 | 0.206 | 0.216 | +0.4% [−0.6, +2.8] |
| ME whisker pad, RPE \| unrew | 0.209 (7e-4; 12/13) | 0.210 | 0.209 | 0.210 | 0.190 | 0.236 | −0.1% [−0.8, +1.5] |

### Results

1. **Method A's circularity is negligible here.**
   - Choosing the window on the other half of the sessions changes the effect by a median of −1.1% to +0.5% for every signal and term, and by −4.6% to +2.8% in the worst single split.
   - Across all 20 splits, no p-value crosses 0.05 in either direction. NE RPE | unrewarded is p 0.014 under A and at most 0.027 under B.
   - Leave-one-mouse-out changes effects by ≤ 4% (NE PL reward term +4.0%, rew − unrew +2.5%).
   - Where B is larger than A, as it often is, the difference is noise. A's half-peak rule does not maximise the difference; Rachel's 0.33–1 s gives a larger DA difference (2.09) than A (1.97).
   - *Alternative explanation:* the test is weak for circularity in which mice are included. Window choice and tests use the same 10–15 mice. LOMO addresses this and agrees, except for medNAcc.
2. **DA medNAcc (2 mice) is the one place the window depends on which mice choose it.**
   - Under LOMO, each mouse's window comes from the other single mouse (end 1.30 vs 1.60 s). Its RPE terms then move by 12–23%.
   - No test is possible with 2 mice (smallest p 0.5), so this changes no conclusion.
   - *Alternative explanation:* with one mouse choosing, "circularity" and "between-mouse difference in time course" cannot be told apart.
3. **The window set matters far more than circularity does.** For example:
   - NE PL reward term: 0.16 (p 0.08) under A/B, but 0.23 (p 0.010) under Rachel's 0.33–1 s.
   - NE PL RPE | unrewarded: 0.18 (p 0.014) under A/B vs 0.105 (p 0.084) under Rachel's 0.33–1 s.
   - ME RPE | rewarded is smaller under Rachel's window (0.13 vs 0.20 bottom camera).

   This is M-7 step 2's window-dependence, unchanged. The data-driven span for NE and ME (to ~3 s) is about 4× longer than Rachel's.
   - *Alternative explanation:* windows that run to 3 s are cut at the next go cue more often, so late windows average fewer samples on short ITIs. The trials are the same across windows, but the samples inside them are not.

## Recommendation

- **Default split: by session, alternating sessions within each mouse in date order (`seed=None`), with two-fold cross-fitting.**
  - Sessions are the unit that is close to independent. Trial halves share each session's drift, ME floor and fiber, so the trial split is optimistic: its window end moves about 3× less.
  - The alternate split is deterministic and needs no seed. In this data its windows lie inside the 20-seed range.
  - The 20 seeded splits are a robustness check, not a default.
- **Report B and say A was within ~1%.** Because circularity is ≤ 1% (median) everywhere, the two are interchangeable for every current conclusion. Switching to `data_B` costs nothing and removes the objection, so it should replace `data_A` as planned (S-4b row). Keep `data_A` in the S-4 table as a reference.
- **How M-7, M-10 and M-11 should use it (not changed here):**
  1. Read `shared.heldout_windows.load_default()` (`scratch/dane/s4b/`).
  2. Merge `data_B` / `data_B_bs` onto the S-4 `signals` on `ses_idx, trial, signal`.
  3. Use the merged column as one more window name in their window list, e.g. M-7's `WINDOW_SETS` and `site_trials(windows=...)`, which already take arbitrary columns (step 3 here ran through that path).
  4. Quote the two halves' windows from `windows_B.csv`.
  5. Never use the fold windows to pick which trials enter. The cross-fitting gives every trial a value, so selection stays as it is.

  M-8, if it uses data-driven windows, should do the same. A module that changes the contrast (e.g. RPE within outcome rather than rewarded − unrewarded) is still choosing on a different statistic from the one it tests, so B is safe there too.
- **Do not interpret the method-A/B peak time** for NE or ME; it is unstable (plateau).

## Open items

- `data_B` is built against the S-4 cache in `s4/trial_table/`. When `trial_table_v2/` replaces it, rerun `python -m shared.heldout_windows` against it. That means passing `s4_dir`; the trace cache must also be rebuilt if v2 changes how sessions are read.
- The trace cache is 325 MB in scratch. Modules need only `data_B.parquet`.
- medNAcc has 2 mice, so its window is not checkable by mouse.
- The pair rule (M-7 sections 3–4, DA–NE coupling) was not rerun with B. With windows this stable it should change by < 1% like the rest, but that is not checked.

## Choices I made

| choice | main alternative | likely matters? |
|---|---|---|
| Per-trial trace cache rebuilt with S-4's reader (checked identical), stored in `scratch/dane/s4b/` | Add the per-trial traces to the S-4 build (changes `trial_table.py` and the S-4 cache, which I was told not to touch) | No (identical values) |
| Two-fold cross-fitting, so every trial gets a held-out value | Train on half 0, test only on half 1 (half the trials) | No for bias; cross-fitting keeps full n |
| Session split: alternate within mouse in date order; random splits shuffle and then alternate (halves differ by ≤ 1 session per mouse) | Random half per mouse without balancing; split by date blocks (first vs second half of each mouse's sessions) | A date-block split would test drift across days; not run. Likely small given these results |
| Trial split: alternate trials; random splits shuffle within session | Blocks of trials (e.g. odd/even 20-trial blocks) to reduce autocorrelation | Small; the trial split is already the optimistic one |
| 20 seeded splits per unit (seeds 0–19) plus the deterministic alternate split | 100 splits | No; ranges are already narrow |
| Window rule unchanged from S-4 (half-peak of the animal-mean difference, every site with no session minimum, kept trials, raw traces not baseline-subtracted) | Choose on the M-7 selection (≥ 5 sessions, poor fit out) or on baseline-subtracted traces | Small; A's selection is the definition being tested |
| Grouping unchanged: region for FIP (medNAcc separate from latNAcc), trace for ME | One DA window for both NAc regions | Only for medNAcc |
| Added leave-one-mouse-out as a third split (not asked) | Leave it out | It is the stronger test for across-mouse statistics; it agrees except medNAcc |
| Held-out check on M-7 step 2's selection and terms (site rule FIP only, ME as a site, poor fit out, `rt` + `trial_frac` nuisance) | Pair rule; no nuisance | No for the A vs B comparison (same trials for all windows) |
| "rewarded − unrewarded" = raw difference of mean `*_bs` per site × session, alongside the regression's reward term | Only the reward term | No |
| Circularity measured as (A − B)/A of the mouse-mean effect, median over splits | Paired per-mouse test of A − B | No; differences are ≤ 1% and inside split-to-split noise |
| Default recommended: session split, alternate, `seed=None` | Trial split (more data per half, but halves not independent) | Not for current results; matters in principle for weaker contrasts |
