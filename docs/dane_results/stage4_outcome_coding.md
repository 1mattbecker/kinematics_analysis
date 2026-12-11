# Stage 4: outcome coding in DA and NE, with and without movement

Entry point: `code/dane/analysis/outcome_coding.py` (one `run()` with 11 sections; figure script
`code/dane/fig/fig_outcome_coding.py`). It replaces the outcome-coding parts of c1, M-7, M-8, M-9 and M-10
(steps 1, 2 and (d)). Tables, PNGs and `settings.json` go to `scratch/dane/reorg/outcome_coding/`; the PNGs
named below are copied to `docs/dane_results/figures/stage4/`.

**The question.** After the outcome (choice time, the reward or its absence), do NE (LC axons in PL) and DA
(latNAcc) responses scale with the reward-prediction error (RPE) within each outcome? And how much of that
is movement: the mouse moves (camera motion energy, ME) and licks differently after better or worse outcomes.

**Terms.**
- *Response windows*, seconds after the choice: full 0–2 (headline), early 0–0.5, late 0.5–2.
- *Pre-cue level*: the signal before the go cue. Four baseline conventions for the response:
  `post` (the window value itself, pre-cue level not used), `change` (window minus pre-cue), `pre` (the
  pre-cue level as the response), `post_adj` (window with the pre-cue level as a covariate).
- *Trial model*: per site × session, response ~ reward + RPE×rewarded + RPE×unrewarded + nuisance
  (`trial_frac`, the trial's position in the session; `rt+trial_frac` adds log RT) [+ movement covariates].
  Slopes are averaged per mouse; tests are Wilcoxon over mice; "9/9" = mice with a positive slope.
- *Movement covariates*: ME post-outcome and pre-cue (two terms, new default); the legacy single term is the
  ME change; "+ licks" adds the lick counts.
- *Signals are low-passed at 3 Hz with a zero-phase filter* (the S-4 table). Zero-phase filtering spreads a
  response about 150 ms backwards in time, so values just before the outcome or cue carry some of what
  happens after it (relevant to section 5).

## Data and n at every filter

| Step | Trials / rows | Sessions | Mice |
|---|---|---|---|
| S-4 trial table, every trial | 143,839 | 296 | 15 |
| sessions with a kept ME site (≥ 5 sessions with usable bottom-camera ME) | 125,439 | 258 | 15 |
| responded, no auto water, not after auto water | 115,123 | 258 | 15 |
| `poor_model_fit` sessions out (10 flagged in the asset; 7 of them in this set) | 112,106 | 251 | 15 |
| RPE not flat; cells ≥ 20 trials (no loss) | 112,106 | 251 | 15 |
| with ME window values = **trial set** | 111,805 (59,181 unrewarded, 52,624 rewarded) | 251 | 15 |
| site × session × trial rows | 329,162 | 251 | 15 |
| NE (PL), 10 sites | 49,577 rows, 47,233 trials | 105 | 9 |
| DA (latNAcc), 24 sites | 167,780 | 251 | 15 |
| ME (bottom camera) | 111,805 | 251 | 15 |

Site rule: a site needs ≥ 5 sessions with usable ME; 4 sites dropped (809487 PL R; 809491 latNAcc L;
815334 PL L and R). Two medNAcc sites are in the rows but not reported. Other sets: no-response trials 8,137
→ 7,739 with Q held (section 8); pair set 104 sessions / 10 mice / 46,398 rows (section 9); side-camera set
185,787 rows / 218 sessions / 14 mice (section 10). Matching keeps 89,879 of 111,805 trials (80%).
Counts per step: `counts.csv`, `selection_log.csv`.

## 1. Raw: high minus low RPE tercile (`fig1_raw.png`)

Before any model: per mouse, the mean response in the top minus the bottom within-outcome RPE tercile.
- NE post-outcome: +0.19 rewarded, +0.10 unrewarded (9/9 mice both). NE pre-cue: no difference.
- DA pre-cue: −0.27 rewarded, −0.32 unrewarded: high-RPE trials start from a lower DA level.
- What else: RPE is correlated with Q and with trial position; terciles do not hold those fixed.

## 2. Movement depends on the task too (`fig2_movement.png`)

- ME post-outcome has no RPE slope (+0.03 rewarded, +0.02 unrewarded, n.s.); ME pre-cue does (−0.12, −0.20;
  2/15 and 0/15 mice positive). So the ME *change* slope (+0.15, +0.22) comes from the pre-cue level.
- Licks 0–2 s fall with RPE: −1.57 rewarded (0/15 mice positive), −0.79 unrewarded (1/15).
- log RT rises with RPE: +0.12 rewarded, +0.08 unrewarded.
- What else: ME pre-cue and RPE both follow recent reward rate (engagement), not one the other.

## 3. Neural RPE slopes without movement terms (`fig3_neural.png`)

Full window, nuisance `trial_frac`:

| Signal, term | pre | post | change | post_adj |
|---|---|---|---|---|
| NE RPE \| rewarded | −0.084 (2/9, n.s.) | 0.291 (9/9) | 0.375 (9/9) | 0.309 (9/9) |
| NE RPE \| unrewarded | −0.105 (3/9, n.s.) | 0.112 (8/9, p .02) | 0.217 (8/9) | 0.135 (8/9) |
| DA RPE \| rewarded | −0.511 (0/15) | −0.500 (2/15) | 0.011 (n.s.) | −0.323 (3/15) |
| DA RPE \| unrewarded | −0.509 (0/15) | −0.212 (1/15) | 0.297 (15/15) | −0.035 (n.s.) |
| ME RPE \| rewarded | −0.116 (2/15) | 0.032 (n.s.) | 0.148 (13/15) | 0.040 (n.s.) |
| ME RPE \| unrewarded | −0.202 (0/15) | 0.021 (n.s.) | 0.222 (13/15) | 0.038 (n.s.) |

- **NE holds under every post-outcome convention** (post, change, post_adj): positive in both outcomes.
  The pre-cue slope is negative but not significant, so `change` is larger than `post`.
- **DA depends on the convention.** DA's pre-cue level falls with RPE (−0.51, 15/15 mice negative). The
  post-outcome level also falls with RPE, less, so `change` is positive for unrewarded trials (+0.30, 15/15)
  and zero for rewarded; `post` is negative for both. "DA codes RPE positively" is only true of the change
  from pre-cue, i.e. of a pre-cue level that sits lower before high-RPE outcomes.
- What else: high RPE follows low Q; lower pre-cue DA on low-Q trials could be a value or arousal state.

## 4. With movement: covariates, kernel and matching on identical rows (`fig4_methods.png`, `fig11_matching.png`)

Three ways to remove movement, all on the same rows:
- **(a) Covariates** in the trial model. The change in a task coefficient when covariates are added equals
  −Σ (gain × covariate's own task slope) exactly (max residual 9.5e-14 over 158,760 fits;
  `identity_summary.csv`). This separates "shares variance with movement" (the slope moves) from
  "explained by movement" (it would move to zero).
- **(b) Kernel residual.** A movement → signal kernel (ME + lick rate) is fitted on inter-trial samples, then
  its prediction is subtracted from the outcome window. Default: ITI samples, ME (cos basis) + licks. Two
  bounds: lick-free ITI, ME only; all non-outcome samples, ME + licks.
- **(c) Matching**: coarsened exact matching within session × outcome on ME pre, ME post and licks, then the
  trial model on matched trials.

NE (full window, `trial_frac`; change / post):

| Method | RPE \| rewarded | RPE \| unrewarded |
|---|---|---|
| none | 0.375 / 0.291 | 0.217 / 0.112 |
| covariates ME post + pre | 0.259 / 0.287 | 0.048 (n.s.) / 0.131 (9/9) |
| covariates ME post + pre + licks | 0.204 / 0.226 | 0.018 (n.s.) / 0.098 (9/9, p .004) |
| kernel default | 0.181 / 0.187 | 0.037 (n.s.) / 0.064 (p .012) |
| kernel bound: lick-free, ME only | 0.225 / 0.249 | 0.041 (n.s.) / 0.091 |
| kernel bound: non-outcome samples | 0.195 / 0.208 | 0.037 (n.s.) / 0.069 |
| matching (unmatched → matched) | 0.386 → 0.226 / 0.307 → 0.258 | 0.235 → 0.093 (n.s.) / 0.138 → 0.169 |

- **NE RPE | rewarded survives every method and convention** (0.18–0.26, 9/9 mice). It shares some variance
  with movement (it drops by a third) but is not explained by it.
- **NE RPE | unrewarded depends on the convention.** With `change` it goes to zero under every method; with
  `post` it stays (0.06–0.17, 8–9/9 mice). The part that goes is the pre-cue level: ME pre-cue and NE pre-cue
  both fall with RPE, so the change slope shares that pre-cue variance.
- **DA**: with ME + licks, change RPE | rewarded goes from 0.01 to +0.22 (12/15), unrewarded 0.30 → 0.39;
  post stays negative (−0.27, −0.11). The kernel leaves DA nearly as it was (change 0.00 / 0.25). Adding
  licks *raises* DA slopes because licks fall with RPE and DA rises with licks (suppression, not
  confounding).
- Kernel transfer (does the ITI kernel predict the outcome window?): NE R² 0.33, outcome offset 0.07 (n.s.);
  DA R² 0.12, offset +0.44 (15/15): DA's outcome response is not a movement response. Lick-free bound:
  NE offset −0.28, DA R² −0.24 (the kernel does not transfer). `kernel_transfer_summary.csv`.
- Fixed-kernel null (100 circular shifts ≥ 30 s): NE slopes after the kernel are above the null for all
  terms (7/9 mice above the 95th percentile); DA RPE | rewarded is not (p .22). `kernel_null.csv`.
- Matching balances ME (ME's RPE slopes go to ~0) but not licks fully: lick slopes −1.60 → −1.02 rewarded,
  −0.83 → −0.36 unrewarded after matching. Other matching variants (the c1 and M-10 ones) are in
  `match_summary.csv`.
- Matching variants (`fig11_matching.png`, the c1 and M-10 ones): NE unrewarded *change* falls only when the
  variant matches on ME pre-cue (default 0.09, c1 pre-cue q5 0.04, pre × early × late 0.06); variants on
  ME post or on licks alone leave or raise it (0.23–0.29). The post convention stays 0.11–0.18 under every
  variant. The pre-cue level is what the change slope shares with movement.
- What else: ME is one number for the whole face/body; movements it misses (e.g. tongue, whisking) remain.

## 5. Time course: does the slope start before the outcome? (`fig5_timecourse_raw.png`, `fig5b_timecourse_subtracted.png`, `fig5c_timecourse_rt03.png`)

RPE slopes at each 50 ms lag from −2 to +3 s around cue and choice (post convention), and window means
minus the pre-cue level (`tc_window_summary.csv`).
- Pre-cue offset is flat (DA −0.55, NE −0.15, ME −0.25), then slopes change after the cue.
- Window (−0.2–0 s before the outcome) minus pre-cue, `trial_frac`: NE +0.48 rewarded (p .004), +0.34
  unrewarded (p .012); DA +0.41 / +0.20; ME +0.23 / +0.23. Cue 0–0.2 s: NE +0.11, DA −0.13 / −0.18.
- With log RT in the model, NE pre-outcome stays (+0.20, +0.14; p < .04); DA's goes (+0.07, −0.01, n.s.).
- So no signal is flat between cue and outcome. DA's pre-outcome change goes with RT (fast trials have high
  RPE and an earlier DA rise); NE's does not. Part of the −0.2–0 s value is the 3 Hz zero-phase filter
  spreading the outcome response backwards.

## 6. Reward history (`fig6_history.png`)

Lags R1..R6 within outcome; `hist_sum` = R1..R6 (change convention).
- NE `hist_sum`: −0.26 (none), −0.33 (+ licks), −0.05 (ME + licks, n.s.); legacy ME change + licks −0.07.
  By outcome with ME + licks: rewarded −0.12 (p .004), unrewarded −0.00.
- DA `hist_sum`: −0.22, and −0.35 with ME + licks. ME's own history kernel: −0.24 change, −0.05 post (n.s.).
- History and RPE slopes are anti-correlated across mice (ρ −0.73 to −0.97): they share Q.
- What else: history enters through the pre-cue level, which movement and arousal also set.

## 7. Licks (`fig7_licks.png`)

- Spearman ρ of licks 0–2 s with RPE: −0.11 rewarded, −0.18 unrewarded (1/15 mice positive each).
- Adding licks raises the slopes: NE unrewarded change 0.217 → 0.271; DA rewarded change 0.01 → 0.22.
- What else: lick count after reward also tracks reward volume and consumption time.

## 8. E3: cue-locked value and carry-over (`fig8_e3.png`)

(i) No-response trials (7,739 with Q held; NE 3,975 rows / 9 mice, 3,696 trials; DA 11,237 rows / 15 mice;
ME 7,598 / 15): NE cue windows show no slope against held Q_sum or Q_max (all n.s.). ME pre-cue rises with
Q_max (+0.019, p .015). On responded trials NE cue windows vs Q_sum are also n.s.; DA cue early +0.92 (post).
(ii) Is NE's rewarded slope carried over from the cue response? NE late (0.5–2 s) RPE | rewarded: 0.425
change / 0.341 post; with the cue peak as covariate 0.415 / 0.274; with cue peak + ME + licks 0.248 / 0.242.
Matched on cue-peak quintile: change 0.434 → 0.448, post 0.356 → 0.315 (the peak's own RPE slope 0.50 →
0.13). It is not carried over. What else: the cue peak is one number; a slower cue component could remain.

## 9. Pair set vs site rule (`fig9_pair_vs_site.png`)

M-8 reported NE RPE | unrewarded on the pair set (B, DA–NE pair sessions) and c1 on the site rule (A), and
they disagreed on how much movement removes. Numbers are the drop in the slope when movement is added
(change convention, `rt+trial_frac`; `pair_vs_site_change.csv`):
- ME change covariate: A 0.177 → 0.039, a drop of −0.139 (p .004, 9 mice); B 0.141 → 0.073, −0.068 (p .32,
  10 mice); A ∩ B rows −0.099 (p .13, 9 mice; identical to "A, pair side only" and "B, mice of A").
- ME post + pre + licks: A −0.179 (p .004); B −0.113 (p .105); A ∩ B −0.142 (p .074).
- The slopes after movement are small and n.s. in every set (0.00–0.07); the sets differ in how large the
  slope was before.
- The difference comes from rows, not the covariate (per-mouse slopes, `pair_vs_site_mouse.csv`): mouse
  815334 is only in B, and its slope *rises* with ME (+0.017 → +0.225); mouse 809491's pair side is the other
  hemisphere, where the slope goes −0.303 → +0.051 with ME (its site-rule side: −0.084 → −0.089); 816214 and
  800886 differ by a few sessions.

## 10. Sensitivity (`fig10_sensitivity.png`)

- Windows (Rachel 0.33–1, 0.33–1.5, data-driven A): NE RPE | rewarded 0.21–0.42 (8–9/9) under every
  covariate set and convention; NE RPE | unrewarded post 0.07–0.15 with movement terms, change ≤ 0.07 n.s.
  DA as in section 3: change positive for unrewarded (0.28–0.47, 15/15), post negative or n.s.
- Side camera instead of bottom (identical rows): same signs; NE unrewarded post with ME + licks 0.148
  (side) vs 0.114 (bottom), change n.s. on both.
- `rt+trial_frac` vs `trial_frac`: NE unrewarded post with ME + licks 0.096 vs 0.098.

## 11. Supporting tables

Per-mouse fits (`window_mouse.csv`), covariate task slopes (`covariate_change.csv`), match balance and
survival, lag clusters (cluster sign-flip test), sites.

## Summary per signal and outcome

| | holds under every baseline convention | depends on the convention |
|---|---|---|
| NE, rewarded | positive RPE slope, 9/9 mice, with every movement method | size (0.18–0.38) |
| NE, unrewarded | positive without movement terms | with movement: `post` positive (9/9), `change` zero |
| DA, rewarded | pre-cue level lower before high RPE | sign: `post` negative, `change` zero (positive with licks) |
| DA, unrewarded | pre-cue level lower before high RPE | sign: `change` positive (15/15), `post` negative |
| ME | pre-cue level lower before high RPE | post-outcome slope zero; `change` positive only through pre-cue |

## Equivalence and old vs new defaults

`docs/dane_reorg/equiv_outcome_coding.py` reruns the old code (c1, M-7, M-8, M-9, M-10 steps 1–2 and (d))
and compares with the entry point under `LEGACY_*` settings; `docs/dane_reorg/equiv_outcome_coding.csv`.
28 of 30 comparisons pass at 1e-10 (largest difference 6.7e-14, the identity check; all others ≤ 1.3e-14).
They cover the trial set and long frame, c1 (fits, identity, history kernels, matching, raw terciles),
M-7 and M-8 fits, M-9's three kernels and its shifted null, M-10 step 2 and step 1 matching (run live), and
M-10 (d) lag slopes, clusters and session grid. The 2 failures are reference rows, old code against old
code: the stored M-10 step-1 `fine_sessions.csv` / `coarse_sessions.csv` were written before the S-4 v2
trial table (35 rows only in the live run; max 0.73), so the old code was rerun live and compared with that.
The stored M-10 step-2 outputs are stale for the same reason. Run time of the script: 30 min (4 workers).

Old default (c1/M-7: `rt+trial_frac`, change, ME change as one covariate) vs new (`trial_frac`, all
conventions, ME post + pre); full table `docs/dane_reorg/equiv_outcome_coding_defaults.csv`:

| Signal, term | old: none / ME / ME + licks | new post: none / ME / ME + licks | new change: none / ME / ME + licks |
|---|---|---|---|
| NE RPE \| rew | 0.332 / 0.230 / 0.194 | 0.291 / 0.287 / 0.226 | 0.375 / 0.259 / 0.204 |
| NE RPE \| unrew | 0.177 / 0.039 (n.s.) / 0.017 (n.s.) | 0.112 / 0.131 / 0.098 | 0.217 / 0.048 (n.s.) / 0.018 (n.s.) |
| DA RPE \| rew | 0.134 (n.s.) / 0.129 (n.s.) / 0.295 | −0.500 / −0.489 / −0.266 | 0.011 / 0.021 / 0.224 |
| DA RPE \| unrew | 0.377 / 0.353 / 0.444 | −0.212 / −0.223 / −0.107 | 0.297 / 0.285 / 0.394 |
| ME RPE \| rew / unrew | 0.153 / 0.220 | 0.032 / 0.021 (n.s.) | 0.148 / 0.222 |

The old "NE unrewarded RPE goes away with movement" is a property of the change convention; on the
post-outcome level it stays. Dropping RT from the nuisance changes little for NE and moves DA change slopes
down (0.13 → 0.01 rewarded) because DA's pre-outcome rise goes with RT (section 5).

## Choices I made

- Primary nuisance `trial_frac`, `rt+trial_frac` beside it: RT is affected by RPE (section 2), so it is
  partly a mediator. Matters for DA change slopes, not for NE.
- Movement covariates as two terms (ME post, ME pre) rather than the ME change: the change ties the two with
  equal and opposite weight. Matters for NE unrewarded under `post`.
- Kernel default ITI samples with licks, cos basis; two bounds shown. The bounds bracket the default for NE.
- Matching bins: 3 per variable, cells ≥ 20 trials. Coarser bins keep more trials but balance licks less.
- `poor_model_fit` sessions excluded (7 sessions in this set); site rule ≥ 5 sessions with usable ME.
- Window minus pre-cue for the pre-trend check (section 5) rather than a formal pre-trend model.
- medNAcc rows are fitted (as in M-9) but not reported.
