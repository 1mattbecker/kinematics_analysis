# Independent check of I-2 (stage 6 tail sections T1-T6, builder head d5ca4ae)

Checker branch `remote/dane-r-check-stage6-supp`, 2026-12-16. Own code (not the builder's fitting functions) is in
`/root/capsule/scratch/dane/r_check_stage6_supp/` (`chk.py`-style scripts are in the session scratchpad; every table
below is a CSV in that folder: `c1_slopes_mine.csv`, `c3_*`, `c4_*`, `c5_variance.csv`, `c6_compare.csv`,
`c7_survivor_bias.csv`). Shared inputs used: `s5_rows`, `impulse_preds` (session list and rows), `site_trials` (pre),
M-9's record cache, `df_trials.parquet`, and `shared.trial_table` for the S-4 v2 lick rule only. The builder's
fitting and tail functions were not used; `shared.impulse_basis.event_tent_sums` was called once, for the guard test.

## Verdicts

| # | Check | Verdict |
|---|---|---|
| 1 | Rebuild both tails and the value slopes from scratch | PASS |
| 2 | Held out really is held out; same folds; movement events guarded like reward events | PASS |
| 3 | Is the movement tail's 56 % movement, or reward carried by licking? | CONCERN (wording; see below) |
| 4 | Shuffle control: removal only because of many events? | PASS |
| 5 | Variance table, cross-validated | PASS (one wording fix) |
| 6 | Equivalence, 135 stage 6 tables | PASS (135/135 identical, max difference 0, same NaN patterns) |
| 7 | T5, post-outcome traces beyond 10 s | CONCERN |
| 8 | Document vs tables, rules | PASS with fixes |

## 1. Rebuild (PASS)

Tent design from event times (hat weights of lag, lags below 5 s counted at the first knot, events before go cue - 1 s,
lags measured to go cue - 0.5 s, up to 300 s), per mouse and region least squares on the pre-cue level demeaned within
site x session with a demeaned trial trend and the documented ridge, held out by the stage's 5 session folds
(`default_rng(0)` permutation of the sorted sessions of each region x mouse), written from the stage's description
and the `df_trials.parquet` / record cache, not from the builder's functions.

* All 25 region x mouse fits, 205,914 comparison rows (the builder's number; my own filter of `s5_rows`
  gives 329,162 -> 325,208 (`s5_ok`) -> 311,928 (previous trial in the table, covariates finite), the builder's counts,
  then the 205,914 DA and NE rows).
* My reward tail on the ME sessions equals the builder's `rtail` to 2.7e-14 and my movement tail equals `mtail` to
  2.6e-14 (max over all rows; r = 1.00000000 in each of the four mice shown: latNAcc 800886, 808054, 808057 and PL 800886,
  max differences 1e-14 to 2e-14).
* My reward tail fitted on ALL sessions equals the stage's stored `tail_cue` to 3.5e-14 (205,914 rows). So the fold rule,
  the ridge and the design are the stage's own.
* Per-mouse Q slopes (none / reward tail / movement tail / both): max |mine - builder's `t1_mouse.csv`| 1.1e-16, 1.5e-15,
  6.7e-16, 1.4e-15. Means: DA 0.536 / 0.096 / 0.235 / 0.097 (15/15, 14/15, 15/15, 14/15), NE 0.107 / 0.050 / 0.052 / 0.035.
* Without the ridge (plain `lstsq`) the held-out tails move by at most 3.2e-4 (reward) and 1.8e-4 (movement): the ridge does
  not matter.

## 2. Held out is held out (PASS)

* **Leak test (own code).** For three region x mouse fits (DA 800886, DA 808054, NE 800886) I replaced `pre` of every
  fold-0 session by noise (SD 5 z), refitted both tails and recomputed the held-out tails. The tails of the fold-0 sessions
  changed by exactly 0.0 (n = 2,978 / 3,682 / 1,590 rows), the tails of the other sessions by up to 0.9-2.2 z, for the reward
  tail and the movement tail alike. No trial's tail uses kernels fitted on its own session.
* **Same folds.** Both tails (and every variant of check 3) use one fold dictionary per region x mouse (the builder's
  `_fold_map`: sessions of the impulse rows, sorted, `default_rng(0)` permutation mod 5); the reward tail rebuilt this way
  reproduces the stage's stored `tail_cue` to 3.5e-14, so the folds are the stage's. In the builder's `tail_fits`,
  `fold_of` is read once per mouse and shared by all models.
* **Guard.** `_design_job` builds `R` and `M` with the same `ref = cue - 0.5`, `cut = cue - 1.0`. Tested on the
  builder's `ib.event_tent_sums` with a fake reward event 0.99 s before go cue 5: trial 5's row is unchanged (the event
  enters trials 6 and later); at 1.01 s it enters trial 5 (change 1.0). Brute-force sum over the licks and ME onsets of
  one session for trials 10, 50, 120 equals the stored design to 6e-17, 6e-14, 3e-14. The pre-cue window's own licks and
  ME onsets (go cue - 1 s to the cue) cannot enter. Licks more than 1 s before the cue still enter through the pre-cue
  window's own DA decay, which is the same for the reward tail (a reward 1.2 s before the cue also enters).

## 3. Movement or reward carried by licking? (CONCERN: the wording, not the numbers)

Own variants, all fitted like the reward tail (ME sessions, 258; same rows 205,914, same folds, one kernel per region x
mouse), the value slope with each held-out tail as covariate (Q_chosen + trial_frac), per mouse then Wilcoxon over mice.
DA (15 mice; none = 0.536, 15/15 positive); "R +" = the separately fitted reward tail (0.096) plus the variant.
Held-out R² of the pre-cue level (mouse mean, same rows and folds; trend only 0.024, reward tail 0.190):

| Variant (events in the tail) | events | DA slope | removed | mice lower | R² held out | R + variant: slope |
|---|---|---|---|---|---|---|
| builder: every lick + ME onset | 1.11 M | 0.235 | 56 % | 15/15 | 0.184 | 0.097 |
| (a) lick-bout onsets (gap 0.7 s) + ME onsets | 0.32 M | 0.500 | 7 % | 12/15 | 0.062 | 0.112 |
| (b) ME onsets only | 0.07 M | 0.527 | 2 % | 10/15 (p 0.17) | 0.034 | 0.100 |
| (c) licks only | 1.04 M | 0.227 | 58 % | 15/15 | 0.184 | 0.096 |
| (d) licks + ME onsets after an unrewarded / no-response outcome only | 0.27 M | 0.475 | 11 % | 14/15 | 0.064 | 0.097 |
| (d2) licks + ME onsets more than 15 s after the last reward | 0.20 M | 0.488 | 9 % | 14/15 | 0.064 | 0.106 |
| (e) movement part of a joint fit with the reward tail (kernels estimated together), used alone | 1.11 M | 0.374 | 30 % | 14/15 | (joint 0.207) | |
| (e') reward part of that joint fit, used alone | | 0.222 | 59 % | 14/15 | | |
| control: random 24 % of the lick + ME events (the share (d) keeps), 2 draws | 0.27 M | 0.353, 0.356 | 34 % | 15/15 | | |
| reward tail (stage 6, refit on these rows) | | 0.096 | 82 % | 15/15 | 0.190 | |

Paired per mouse, DA: every variant removes less than the reward tail (movement tail - reward tail +0.139, bouts +0.405,
ME +0.432, licks +0.132, (d) +0.380, (d2) +0.392, all 15/15, p 0.0001). Adding any variant to the reward tail leaves the
slope at 0.096-0.112 (reward tail alone 0.096). Overlap with the reward tail (within-session r, DA): all licks + ME 0.76,
licks 0.77, bouts + ME 0.34, ME 0.15, (d) 0.51, (d2) 0.51.
NE (9 mice, none 0.107, 5/9, p 0.16, so little to remove): movement 0.052, reward 0.050, bouts 0.107, ME 0.115, licks 0.038,
(d) 0.078, (d2) 0.093. NE tails predict the pre-cue level poorly (R² 0.002-0.03).

**What the data support.**

1. "An equally flexible movement model removes less of the value slope than the reward tail": true, for every variant tried
   (best 58 % against 82 %, 15/15 mice). But the sentence is only informative about movement if the movement tail is
   movement. Of the 56 %, nothing comes from the ME onsets (2 %) and almost nothing from lick-bout onsets (7 %, one event per
   bout; their R² is 0.06). All of it comes from the lick count (58 % with licks alone, R² 0.184 = the movement tail's), and
   lick counts after a reward are consumption (4.5 against 1.1 licks/s in the first 2 s, T5; correlation of the lick tail
   with the reward tail 0.77). The movement tail is therefore best read as a reward tail weighted by how long the mouse
   licked.
2. "Movement cannot be separated from reward in the first 15 s": supported. Licks + reward = reward alone (0.096), the two
   estimated jointly share the slope (30 % + 59 %, each less than alone), and licks + ME restricted to times when a reward
   does not dominate (after an unrewarded outcome, or more than 15 s after the last reward) remove only 9-11 %. That is less
   than a random 24 % subsample of all events (34 %), so it is not just that fewer events were used: the part of the lick
   history that carries the slope is the post-reward consumption.
3. What it does NOT show is that movement is irrelevant to DA: the (d), (d2), bout and ME variants predict pre-cue DA poorly
   (R² 0.03-0.06 against 0.19), so a low removal there is also a weaker tail. And the ME measure is the bottom camera's
   onset count only.

**Wording change for section 8, T1 "Answer".** Replace "So the part of pre-cue DA that moves with Q is carried by the outcome
history, not by the history of licks and ME onsets as such" by: "The movement tail removes less than the reward tail, but its
56 % comes from lick counts, which carry the reward (licking after a reward lasts 10-15 s); ME onsets alone remove 2 %,
lick-bout onsets 7 %, and licks and ME onsets after unrewarded outcomes or more than 15 s after a reward 9-11 % (less than a
random 24 % of all events, 34 %). The data do not separate movement from reward in the first 15 s after an outcome; they show
that movement not tied to consumption does not carry the slope." The "Choices I made" line "Alternative: lick-bout onsets
only ... not tried" is now tried: 7 %.

## 4. Shuffle control (PASS)

Movement-tail events (every lick and ME onset, 1.1 M) circularly shifted within each session by one uniform random
60-600 s (licks and ME onsets together, so their relation is kept; 5 seeds), same fit and folds:

| | DA slope (removed) | held-out R² |
|---|---|---|
| none / trend only | 0.536 | 0.024 |
| shuffled tail, seeds 0-4 | 0.5357, 0.5382, 0.5372, 0.5361, 0.5376 (removed +0.1 to -0.4 %; mean -0.2 %, range -0.4 to +0.06 %) | 0.0177, 0.0189, 0.0176, 0.0183, 0.0178 |
| movement tail | 0.235 (56 %) | 0.184 |
| NE: none 0.107; shuffled | 0.105-0.108 (removed -1 to +1.5 %) | -0.012 to -0.013 |

The shuffled tail has as many events and the same flexibility and removes nothing; its held-out R² is below the trend
alone (0.018 against 0.024: it overfits). The real tail's removal is not a flexibility effect.

## 5. Variance table (PASS)

Own code, `s5_ok` rows (DA 165,767; NE 48,980; ME 110,461; every site x session has at least 50 rows), R² gains over
`trial_frac` alone, mouse means; the tail is the stage's `tail_cue`:

| DA | Q alone | tail alone | both | Q after the tail |
|---|---|---|---|---|
| in sample, free gains per site x session | 0.1005 | 0.1825 | 0.1896 | 0.0071 (15/15) |
| in sample, one gain per mouse | 0.0910 | 0.1771 | 0.1788 | 0.0017 (15/15) |
| held out by the stage's session folds, one gain per mouse | 0.0888 | 0.1749 | 0.1758 | 0.0010 (8/15, p 0.30) |
| held out, leave-one-session-out, one gain per mouse | 0.0889 | 0.1750 | 0.1757 | 0.0008 (8/15, p 0.45) |
| held out in 5 contiguous time blocks within session, free gains per session | 0.0931 | 0.1746 | 0.1732 | -0.0014 (5/15, p 0.17) |
| held out in 10 time blocks, free gains per session | 0.0969 | 0.1796 | 0.1790 | -0.0005 (5/15, p 0.49) |

All three of the builder's rows are reproduced. 0.0071 -> 0.0017 (free -> one gain, same data) is 0.0054 of the 0.0061 drop
to 0.0010: the in-sample figure is mostly the free per-session gains. Held out within session, with free per-session gains,
Q after the tail is not positive (-0.0014, -0.0005), so the builder's alternative ("could raise Q after the tail a little")
does not hold; add this row. NE and ME: Q after the tail is -0.0007 (1/9, p 0.02) and -0.0005 (5/15) held out, as stated.
The wording stays as written ("not that DA ignores value"): what the numbers say is that Q adds nothing beyond a reward
history kernel that was itself fitted to the pre-cue level on other sessions; Q_chosen is a fitted agent's latent that is a
smooth function of the same reward history.

## 6. Equivalence (PASS)

* **Stage 6 before and after the move.** I reran `analysis.precue_state` (`--n-jobs 4`) and `analysis.precue_state_supp
  --part fip19` into `/root/capsule/scratch/dane/r_check_stage6_supp/rerun/precue_state/` and compared every CSV and parquet
  of `/root/capsule/scratch/dane/reorg/precue_state/` (115 main, 20 supp = 135 tables, 54,501,032 cells) with my own
  comparison (`c6_compare.csv`): shapes and column lists equal, NaN pattern equal in every table (0 cells differ), non-numeric
  columns equal, infinities equal, max absolute numeric difference 0.0 in all 135. Nothing under `scratch/dane/reorg/`
  was written.
* **WIP equivalence.** I reran the tail sections (`--part tail`, 99 s) into my folder (31 tables equal the builder's output
  to 1.2e-13, the BLAS level, NaN patterns equal) and a copy of `equiv_stage6_wip.py` with its CSV redirected to my folder
  (`equiv_stage6_wip_rerun.csv`): 50 rows, kinds identical to the builder's CSV (42 same, 5 deliberate, 3 check), the
  `max_abs_diff` column differs from the stored one by at most 3.7e-14; worst "same" row 1.8e-15; the three "check" rows are the
  builder's own (rebuilt reward tail against the stored one 2.6e-14 and 1.7e-13 on `pred_fir`; the hard-coded reward peak
  2.91 against 2.89 recomputed, documented).
* Weakness of the builder's script: it takes `np.nanmax` of the difference, so a table that has a NaN where the other has
  a number would pass; my comparison counts those cells and finds none.

## 7. T5, post-outcome traces beyond 10 s (CONCERN)

* **Cut rule.** `post_outcome` keeps `kept` responded trials (no auto water, not after it) and cuts each trace at the next
  go cue (`s4.peri(..., stops=next_cue)`); the last trial of a session is not cut. That is the rule stated.
* **Coverage numbers.** The 30 % / 24 % at 10 s, 10 % / 6 % at 15 s and 4 % / 2 % at 20 s (rewarded / unrewarded) are
  `t5_coverage.csv` (lick, rewarded: 0.300, 0.097, 0.039; unrewarded 0.240, 0.065, 0.024), the mean over sessions of each
  session's share. Counting trials instead (my count, 54,025 rewarded / 61,098 unrewarded): 28.3 % / 23.1 % at 10 s, 8.5 % /
  6.0 % at 15 s, 3.2 % / 2.1 % at 20 s (15,292 / 4,596 / 1,743 rewarded trials; unrewarded 14,131 / 3,665 / 1,295). Same
  picture; say "session mean" or use the trial counts.
* **Few trials per mouse.** Rewarded trials uncut at 15 s per mouse: min 39 (mouse 816214), median 287, max 572; at 20 s:
  min 9, median 105, max 328. The mouse-mean trace beyond 15 s has one mouse on 9-39 trials and a few on 100-200.
* **Biased subset.** Compared per mouse (Wilcoxon over mice), the first 5 s after the outcome of trials whose next cue comes
  after 15 s against all trials with the first 5 s uncut (gap > 5 s):

| rewarded trials | all, gap > 5 s | gap > 15 s | difference | mice higher |
|---|---|---|---|---|
| DA 0-2 s (z) | 1.149 | 1.282 | +0.133 | 15/15, p 0.0001 |
| DA 2-5 s (z) | 0.139 | 0.204 | +0.065 | 15/15, p 0.0001 |
| lick rate 2-5 s (licks/s) | 0.855 | 1.068 | +0.214 | 12/15, p 0.001 |
| lick rate 0-2 s | 4.585 | 4.558 | -0.027 | 8/15, p 0.85 |
| ME 0-2 s (SD) | 2.110 | 2.082 | -0.028 | 7/15 |
| ME 2-5 s | 1.164 | 1.195 | +0.031 | 10/15, p 0.018 |
| NE 0-2 s (z) | 0.685 | 0.665 | -0.020 | 3/9 |

  Unrewarded: DA 0-2 s -0.119 against -0.048 (14/15, p 0.001), lick rate 2-5 s 0.155 against 0.253 (14/15). The trials that
  survive have a larger DA outcome response and more licking at 2-5 s, so the late bins are not a random sample of the
  early ones: the mean DA reward-minus-unrewarded difference at 10-15 s (+0.15, 15/15) describes mice that lick longer
  and respond more at the outcome, and the "DA stays higher through 20 s" statement would be partly a selection effect. ME and
  NE show little selection.
* **Recommendation.** Draw the traces to 10 s (about 28 % of rewarded trials, at least 207 per mouse); show 10-15 s with the
  coverage curve and n per mouse, labelled as the subset of long inter-trial intervals; do not draw to 20 s (9-328 trials
  per mouse, one mouse under 10). In the text say "licking stays higher for 10-15 s, DA at least 10 s; later bins describe
  long-ITI trials".

## 8. Document against tables, rules (PASS with fixes)

Spot-checked 41 numbers of section 8 against the builder's tables (`t1_summary`, `t1_compare`, `t1_tail_cv_summary`,
`t1_overlap_summary`, `t1_late_share`, `t1_counts`, `t2_*`, `t3_variance_summary`, `t4_fits`, `t4_stack`, `t4_spread`,
`t5_bins`, `t5_counts`, `t5_coverage`) and against stage 6's `s5_slope_summary`; all match to the rounding shown: DA slopes
0.536 / 0.441 / 0.096 / 0.235 / 0.097 / 0.104 / 0.475 / 0.496 and removed shares 82 / 56 / 11 / 7 %, NE 0.107 / -0.051 /
0.050 / 0.052 / 0.035 / 0.103 / 0.105, paired differences +0.139, +0.001, -0.138, tail R² 0.190 / 0.184 / 0.207, +0.007 (7/15,
p 0.36), +0.017 (14/15), +0.024 (15/15), NE R² 0.005 / 0.029 / 0.015 and -0.024 (0/10, p 0.002), overlap 0.76 / 0.60 / 0.49 /
0.39, 0.63 and 0.49 against Q, late shares 22 % / 12 %, counts 329,162 / 325,208 / 311,928 / 205,914 (159,071 / 46,843),
T2 terciles and peaks, T3's rows (0.101 / 0.183 / 0.190 / 0.0071; 0.0017; 0.0010 (8/15, p 0.30)), T4's τ 6.6 s [5.4-9.2],
the stack (+0.28 / +0.46 / +0.55; below 0 six to seven trials later), the tail range -0.27 to +0.53 (a third of the cue
peak 2.45), T5's bins (3.37, 0.71, 0.24, 0.11, 0.05; ME 0.93 ... -0.02; DA 1.28 ... 0.09; NE 0.44, 0.24 (7/9, p 0.04)),
section 5's -0.52 -> -0.08 and NE -0.110 (3/9).

* **n at every filter:** present (T1 counts, T2, T3, T5; `tail_counts.csv`). PASS.
* **Alternative explanation:** present for T1, T2, T3, T5. **Missing for T4** (the τ table and the stack have none): add one
  line, e.g. "the kernel's shape below 5 s is not identified (knots start at 5 s) and the stack assumes additive effects of
  outcomes spaced exactly 7.75 s apart".
* **"DA ignores value" or equivalent:** none found. The T3 sentence "says the reward history in seconds holds everything Q
  has for this level, not that DA ignores value" is fine. Not fine: see check 3's wording change for T1.
* **Wording CONCERN, NE.** "its pre-cue level follows the movement tail, not the reward tail (held-out R² 0.029 against
  0.005, 10/10 mice)": 10/10 is the mice whose movement R² exceeds the reward R² (0 of 10 the other way); against trend,
  the movement tail is above in 8/10 (p 0.037) and the reward tail in 7/10 (p 0.38). R² 0.03 is small, and the NE slope it
  would explain is not significant (p 0.16). Say "has a small held-out R² (0.029) with the movement tail, 0.005 with the
  reward tail (movement higher in 10/10)". Also "NE: no pair of tails differs (p >= 0.13)": the smallest p among those pairs
  is 0.13 (tail vs reward tail), the three tail-vs-tail pairs are 0.36-0.91; fine.
* **Rules.** Imports: `precue_state_supp.py` imports only `shared/*`, numpy/pandas/scipy/matplotlib and the standard library
  (function-level: `pickle`, `concurrent.futures`, `scipy.optimize`, `json`, `traceback`, `shared.movement_kernel`); no
  analysis file imports another (`precue_state.py` imports only the shared primitives). **`shared/impulse_basis.py`:**
  `tent`, `demean`, `lsq`, `folds` compared with their definitions at the parent commit 7bd1046 by AST (docstrings
  included): identical. `precue_state.py` diff against 7bd1046 is the import line plus the four deleted definitions.
  **Choices in `Settings`:** almost all; a few constants sit in code, none of which changes a result: the one-exponential
  fit's start `[2*mR[0], 8]` and bounds `[-20, 0.5], [20, 1000]` (`tail_summary`), the `TAIL_MODELS` set, `SLOPE_SHOW`,
  `MIN_TRIALS = 50`-style module constants of the fip_19 part. Move the exp1 start and bounds to `Settings` next to
  `exp2_*`. **Writes under `scratch/dane/reorg/`:** only as the default `--out-dir` of the CLI (`OUT_DIR`, the convention
  of `precue_state.py`), reading `<out>/precue_state` as `stage_dir`; nothing else writes there, and the equivalence
  script writes to its own folder (`--new`). `--part all` is the default, so a call without `--out-dir` rewrites the stored
  stage 6 supp tables; consider requiring `--out-dir` (a one-line change) so a check cannot overwrite the stored outputs
  by accident.
* **Equivalence script.** `equiv_stage6_wip.py` compares tables with `np.nanmax(|a - b|)`, so a NaN in one table and a
  number in the other is not counted as a difference; my own comparison (check 6) includes the NaN pattern.

## Required fixes and wording changes

1. T1 "Answer" and the "Choices I made" line on bout onsets: rewrite as in check 3 (the movement tail's 56 % is its lick
   count; ME onsets 2 %, bout onsets 7 %, events after unrewarded outcomes 11 %). Add the variants (a)-(e) and the random
   24 % control as a short table (or a supp CSV) and the shuffle result (check 4), since the document says the control is
   missing ("not tried") and claims the answer about movement.
2. T5: draw to 10 s (15 s with n per mouse and the coverage curve); say that coverage is a session mean (or give trial
   shares); add the survivor comparison (DA outcome response +0.13 z higher in trials that last 15 s); drop "DA stays higher
   through 20 s" or label it as long-ITI trials.
3. T4: add the alternative-explanation line.
4. NE wording in T1 (10/10 mice; R² 0.029).
5. T3 "Choices": the within-session-block alternative does not raise Q after the tail (it is -0.0014 / -0.0005); add it as a row.
6. Settings: exp1 start and bounds; default `--out-dir` (see above). Neither changes a number.

## Not verified

* The figures (PNG) were not inspected pixel by pixel; the numbers they print come from the tables checked above.
* T6 (example session, how-to) has no new numbers; the example choice (800886_2025-08-25, latNAcc(L), r 0.51) was not
  recomputed.
* The record cache (M-9) and the S-4 v2 lick rule were taken as given; my events come from the same cache, so an error in
  the cache's ME onsets or lick times would appear in both.
