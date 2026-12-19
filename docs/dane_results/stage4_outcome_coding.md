# Stage 4: outcome coding in DA and NE, with and without movement

> **I-9 (2026-12-17, branch `remote/dane-r-figplan-analyses`):** new supporting section "switch against stay" (with the checks of `docs/dane_reorg/check_figplan_analyses.md`: movement, Q matching, trials since the switch, the four rewarded-slope models); 6c's lick rate per 50 ms bin (numbers in "traces by RPE group"). All other supporting tables identical to the stored ones (`docs/dane_reorg/equiv_figplan_analyses.csv`).
>
> **Rerun 2026-12-17 (I-5, branch `remote/dane-r-rerun`)** from the integrated `remote/dane-movement`, default settings: main 709 s + supporting 361 s. All 53 stored tables identical; 54 new tables (I-3, I-4 sections), equal to the builder's run (`docs/dane_reorg/compare_rerun_2026_12_17.csv`). Figures unchanged (byte-identical). The numbers below stand.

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
  response backwards in time: a brief event reaches 10 % of its peak about 140 ms early (stage 1 section 8), so
  values just before the outcome or cue carry some of what happens after it (relevant to section 5).
- *Licks*: lick counts come from the S-4 trial table (version 2: 40 ms refractory filter, each trial's choice lick
  kept); the movement kernel's lick rate uses the same filter.

## Answer in brief

1. **NE scales with RPE on rewarded trials, beyond movement.** Without movement terms the slope is 0.291 (`post`) and
   0.375 (`change`), 9/9 mice; with every movement method (covariates, between-trial kernel, matching) it stays at
   0.18–0.26, 9/9 (9 mice, 105 sessions, 47,233 trials) (sections 3 and 4).
2. **NE on unrewarded trials depends on the convention.** With movement terms `post` stays positive (0.06–0.17,
   8–9/9 mice) and `change` is not detected (0.02–0.09, n = 9): the part that goes is the pre-cue level (section 4).
3. **DA's sign depends on the convention; on unrewarded trials after the tail it is not established either way.**
   Its pre-cue level falls with RPE (−0.51, 0/15 mice positive); its post level falls less (unrewarded −0.21, 1/15), so
   `change` is positive (+0.30, 15/15). Subtracting stage 6's outcome tail at gain 1 makes the unrewarded slope +0.17
   (13/15), but the post level follows the tail with a fitted gain of 0.52–0.56 (vs 1, p 1e-4). After an omission the
   response is sub-additive, floor-like: the dip's minimum follows the tail at 0.07–0.16 of a unit (about an eighth of
   the additive 0.79; trial-level p 0.035), the 0–2 s mean at 0.52, the rewarded response at about 1 (section
   "omission floor"). With the tail as a covariate the unrewarded slope is −0.006 (7/15, n.s., n = 15), +0.02 corrected
   for the tail's noise; plausible range −0.13 to +0.09, hard bounds −0.24 (no tail removed) and +0.18 (gain 1, which
   the data reject). A positive DA RPE slope on unrewarded trials is not established, and neither is a negative one.
   DA's outcome response is not a movement response: the between-trial kernel under-predicts it by +0.44 z (15/15)
   (sections 3 and 4).
4. **The slope does not start before the outcome** for DA (not detected on RT > 0.3 s trials, n = 15) or for NE on
   rewarded trials (+0.39 on all trials, +0.01 on RT > 0.3 s). ME's partly does. ME's post-outcome slope is not
   detected (n = 15). Stage 6's tail subtraction makes it +0.16, but with the tail fitted it is +0.06 (n.s.) (sections
   2 and 5, "omission floor").

Trial set: 111,805 trials, 251 sessions, 15 mice. What else could explain it: ME is one number for the face and
body, so tongue and whisker movement can remain in every "beyond movement" result; RT > 0.3 s trials are a selected
14 %.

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
815334 PL L and R). medNAcc is not in the long frame: `signal_frame` keeps PL, latNAcc and ME only, so the
49 sites are 10 NE + 24 DA + 15 ME (one ME site per mouse). Other sets: no-response trials 8,137
→ 7,739 with Q held (section 8); pair set 104 sessions / 10 mice / 46,398 rows (section 9); side-camera set
185,787 rows / 218 sessions / 14 mice (section 10). Matching keeps 89,879 of 111,805 trials (80%).
Counts per step: `counts.csv`, `selection_log.csv`.

## 1. Raw: high minus low RPE tercile (`fig1_raw.png`)

![raw](figures/stage4/fig1_raw.png)

Before any model: per mouse, the mean response in the top minus the bottom within-outcome RPE tercile.
- NE post-outcome: +0.19 rewarded, +0.10 unrewarded (9/9 mice both). NE pre-cue: −0.03 rewarded,
  −0.04 unrewarded; a difference is not detected (p .25, .43; n = 9 mice).
- DA pre-cue: −0.32 rewarded, −0.27 unrewarded (0/15 mice positive both): high-RPE trials start from a lower
  DA level.
- What else: RPE is correlated with Q and with trial position; terciles do not hold those fixed.

## 2. Movement depends on the task too (`fig2_movement.png`)

![movement](figures/stage4/fig2_movement.png)

- ME post-outcome has no RPE slope (+0.03 rewarded, +0.02 unrewarded, n.s.); ME pre-cue does (−0.12, −0.20;
  2/15 and 0/15 mice positive). So the ME *change* slope (+0.15, +0.22) comes from the pre-cue level. With the
  held-out outcome tail subtracted from both levels (stage 6, section 5(c)), ME's post slope is +0.16 unrewarded
  (13/15) and +0.19 rewarded (13/15). ME's post level follows the tail with slope 0.29 and 0.09, not 1. With the tail
  as a fitted covariate the post slopes are +0.06 (10/15, p 0.15) and +0.06 (11/15, p 0.064), so the subtraction
  over-corrects. Not detected (n = 15) (section "omission floor").
- Licks 0–2 s fall with RPE: −1.57 rewarded (0/15 mice positive), −0.79 unrewarded (1/15).
- log RT rises with RPE: +0.12 rewarded, +0.08 unrewarded.
- What else: ME pre-cue and RPE both follow recent reward rate (engagement), not one the other.

## 3. Neural RPE slopes without movement terms (`fig3_neural.png`)

![neural](figures/stage4/fig3_neural.png)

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
  and zero for rewarded; `post` is negative for both. On these raw levels, "DA codes RPE positively" is only
  true of the change from pre-cue, i.e. of a pre-cue level that sits lower before high-RPE outcomes.
- **The tail explains the negative `post` slope, not a positive one.** DA's post-outcome level carries the tail
  of earlier rewards, which is larger when Q is high and RPE low. Subtracting the held-out tail (stage 6, section
  5(c)) gives a positive unrewarded slope (+0.172, 13/15, p 0.001; change +0.201, 13/15). That assumes the post level
  follows the tail with slope 1. It follows with 0.52–0.56 (vs 1 p 1e-4), and after an omission the dip's minimum
  follows it at 0.07–0.16 of a unit, sub-additive and floor-like (section "omission floor"). With the tail as a
  covariate with a fitted slope, the unrewarded RPE slope is −0.006 (7/15, p 0.68) and the rewarded one −0.198
  (5/15, p 0.018). So the tail removes the negative slope; whether a positive one is left depends on the gain
  (−0.13 to +0.09 over plausible gains; +0.18 only at gain 1). Not established either way. Stage 6 fits on its
  110,461 covariate rows, so its values differ from this table by up to 0.033.
- What else: high RPE follows low Q; lower pre-cue DA on low-Q trials could be a value or arousal state.

## 4. With movement: covariates, kernel and matching on identical rows (`fig4_methods.png`, `fig11_matching.png`)

![methods](figures/stage4/fig4_methods.png)
![matching](figures/stage4/fig11_matching.png)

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
- **NE RPE | unrewarded depends on the convention.** With `change` it falls to 0.02–0.09 and is not detected
  under any method (n = 9 mice; a slope of that size cannot be excluded); with `post` it stays (0.06–0.17,
  8–9/9 mice). The part that goes is the pre-cue level: ME pre-cue and NE pre-cue
  both fall with RPE, so the change slope shares that pre-cue variance.
- **DA**: with ME + licks, change RPE | rewarded goes from 0.01 to +0.22 (12/15), unrewarded 0.30 → 0.39;
  post stays negative (−0.27, −0.11). The kernel leaves DA nearly as it was (change 0.00 / 0.25). Adding
  licks *raises* DA slopes because licks fall with RPE and DA rises with licks (suppression, not
  confounding).
- Kernel transfer (does the ITI kernel predict the outcome window?): NE R² 0.33, outcome offset 0.07 (n.s.);
  DA R² 0.12, offset +0.44 (15/15): DA's outcome response is not a movement response. Lick-free bound:
  NE offset −0.28, DA R² −0.24 (the kernel does not transfer). `kernel_transfer_summary.csv`. These are the
  default fit set's values. Stage 3 (sections 5 and 6) shows that the transfer R² depends on the fit set (DA
  0.12 → 0.01 with a fit set whose inputs never reach a trial) and that DA's transfer rests on lead weights; the
  offsets hold in every fit set (DA +0.44 to +0.52, 15/15).
- Fixed-kernel null (100 circular shifts ≥ 30 s; the change the default kernel makes to each term):
  for NE every term and window lies outside the null (p 0.0198, the smallest p 100 shifts can give). The RPE
  terms are above it (7/9 mice above their own 95th percentile, full window: RPE | rewarded +0.19, RPE |
  unrewarded +0.18). `reward` is above it in the late and full windows (7/9) and below it in the early
  window (−0.25, 1/9 above). DA RPE | rewarded in the full window is inside the null (p .22).
  `kernel_null.csv`.
- Matching balances ME (ME's RPE slopes go to ~0) but not licks fully: lick slopes −1.60 → −1.02 rewarded,
  −0.82 → −0.36 unrewarded after matching. Other matching variants (the c1 and M-10 ones) are in
  `match_summary.csv`.
- Matching variants (`fig11_matching.png`, the c1 and M-10 ones): NE unrewarded *change* falls only when the
  variant matches on ME pre-cue (default 0.09, c1 pre-cue q5 0.04, pre × early × late 0.06); variants on
  ME post or on licks alone leave or raise it (0.23–0.29). The post convention stays 0.11–0.18 under every
  variant. The pre-cue level is what the change slope shares with movement.
- What else: ME is one number for the whole face/body; movements it misses (e.g. tongue, whisking) remain.

## 5. Time course: does the slope start before the outcome? (`fig5_timecourse_raw.png`, `fig5b_timecourse_subtracted.png`, `fig5c_timecourse_rt03.png`)

![time course](figures/stage4/fig5_timecourse_raw.png)
![time course, subtracted](figures/stage4/fig5b_timecourse_subtracted.png)
![time course, RT > 0.3 s](figures/stage4/fig5c_timecourse_rt03.png)

RPE slopes at each 50 ms lag from −2 to +3 s around the go cue and the outcome (first lick), on the raw level
(post convention, not baselined); session → site → mouse curves, per-lag Wilcoxon over mice (uncorrected) and
a cluster sign-flip test (`lag_summary.csv`, `lag_clusters.csv`). The same model in fixed windows, and each
window minus the pre-cue window per mouse (`tc_window_summary.csv`, `tc_window_contrasts.csv`). Nuisance
`trial_frac` unless stated. Units: z (ME floor-SD) per unit RPE.

**RT subset.** The median RT is 0.16 s, and 95,907 of 111,805 trials (86 %) have RT ≤ 0.3 s (62 % to 98 % by
mouse). So on most trials the cue 0–0.2 s window already contains the outcome. RT > 0.3 s keeps 15,898 trials
(14 %; 7,966 rewarded, 7,932 unrewarded), 246 of 251 sessions, 15 mice (NE 9). It is now applied to both
alignments (`fig5c`). Its fits use the lag fits' rule (≥ 10 trials per outcome in a site × session, no
50-trial minimum); 121 session × outcome cells have fewer than 10 trials. Site × session window fits: NE 110 →
81, DA 380 → 235, ME 251 → 168.

**(a) Before the cue** (cue-aligned, all trials, the 40 lags from −2 to −0.05 s):

| | slope range | lags p < .05 | at −1 s → at −0.05 s |
|---|---|---|---|
| DA rewarded | −0.56 to −0.48 | 40/40 | −0.54 → −0.48 |
| DA unrewarded | −0.58 to −0.49 | 40/40 | −0.52 → −0.49 |
| NE rewarded | −0.16 to −0.01 | 10/40 (min p .004) | −0.13 → −0.01 |
| NE unrewarded | −0.20 to −0.07 | 19/40 (min p .004) | −0.19 → −0.08 |
| ME rewarded | −0.26 to −0.06 | 34/40 | −0.21 → −0.07 |
| ME unrewarded | −0.32 to −0.17 | 40/40 | −0.29 → −0.19 |

DA's pre-cue slope is a near-constant, nonzero offset. Stage 6 section 5 shows what it is: the tail of earlier
outcomes (the held-out tail takes DA's pre-cue slope from −0.52 to −0.08). NE and ME are not flat: their
slopes rise by 0.10 to 0.15 over the last second before the cue.

**(b) Between cue and outcome: all trials → RT > 0.3 s** (window slope on the raw level; p; mice positive):

| window | DA rewarded | DA unrewarded | NE rewarded | NE unrewarded | ME rewarded | ME unrewarded |
|---|---|---|---|---|---|---|
| pre-cue −1–0 | −0.51 → −0.36 (0/15 both) | −0.51 → −0.44 (0/15 both) | −0.08 → +0.07 (n.s.) | −0.11 → 0.00 (n.s.) | −0.12 (p .004) → +0.04 (n.s.) | −0.20 (0/15) → −0.22 (p .008) |
| cue 0–0.3 | −0.72 (0/15) → −0.27 (p .095, 4/15) | −0.75 (0/15) → −0.38 (p .012, 2/15) | +0.03 (p .055) → −0.13 (p 1.0) | +0.00 → +0.11 (p .57) | −0.06 (p .010) → +0.00 | −0.09 (p .001) → −0.07 (p .30) |
| pre-outcome −0.2–0 | −0.11 → −0.12 (n.s.) | −0.31 (p .004, 3/15) → −0.00 (p .095) | +0.39 (p .004, 9/9) → +0.01 (p .13, 8/9) | +0.23 (p .039, 8/9) → +0.26 (p .13, 7/9) | +0.12 (p .11) → +0.22 (p .022, 11/15) | +0.02 → +0.16 (p .89) |

The checker's measure (mean of the per-lag mouse curves) agrees: cue lags 0–0.3 s DA −0.75 → −0.20 and
−0.74 → −0.31, NE +0.04 → −0.11 and +0.01 → +0.13, ME rewarded −0.05 → +0.02; outcome lags −0.2–0 s NE
rewarded +0.39 → +0.03, unrewarded +0.20 → +0.28, DA unrewarded −0.33 → +0.04.

Window minus pre-cue, same trials (all trials → RT > 0.3 s): pre-outcome NE +0.48 (p .004) → −0.06 (p .16)
rewarded, +0.34 (p .012) → +0.26 (p .074) unrewarded; DA +0.41 (p < .001) → +0.23 (p .095), +0.20 (p .004)
→ +0.44 (p .76); ME +0.23 (p .003) → +0.18 (p .15), +0.23 (p .005) → +0.38 (p .030). Cue 0–0.3 s: DA −0.21
(p .001) → +0.09 (p .56), −0.24 (p < .001) → +0.06 (p .42).

With log RT as a nuisance (all trials), NE's pre-outcome contrast stays (+0.20, +0.14; p .012, .039) and DA's
goes (+0.07, −0.01, n.s.). The RT covariate is linear in log RT; the subset is not, which is why NE's rewarded
contrast survives the one and not the other.

**Answer per signal: does the slope start before the outcome?**
- **DA: not detected (n = 15).** Before the cue the slope is the near-constant offset from earlier outcomes.
  On RT > 0.3 s trials DA stays at that offset between cue and outcome (cue 0–0.3 s minus pre-cue +0.09 and
  +0.06; pre-outcome minus pre-cue +0.23 and +0.44; all n.s.). The large negative cue-window slopes on all
  trials (−0.72, −0.75) are post-outcome on most trials. DA's pre-outcome change on all trials goes with RT.
  Fast trials put the outcome, and the 3 Hz filter's backward spread of the outcome response (a brief event
  reaches 10 % of its peak about 140 ms early, stage 1 section 8), inside the window, so "fast trials have an earlier DA rise" cannot be told apart from that spread at 20 Hz.
- **NE: on rewarded trials, no; it is the outcome response reaching back.** The +0.39 pre-outcome slope
  (p .004, 9/9) is +0.01 on RT > 0.3 s trials (p .13). On all trials it comes from fast trials, where the
  −0.2–0 s window overlaps the cue response and, through the zero-phase filter, the outcome response. On
  unrewarded trials the estimate does not shrink (+0.23 → +0.26) but is not significant on 14 % of the trials
  (p .13, 7/9 mice): not detected, n = 9, and the data cannot decide. Before the cue NE's slope is small,
  negative and rising (not flat).
- **ME: partly yes.** Its pre-cue slope is negative and rises over the last second. On RT > 0.3 s trials the
  rewarded pre-outcome slope is +0.22 (p .022, 11/15) and the unrewarded window rises above its pre-cue slope
  (+0.38, p .030); the rewarded contrast is +0.18 (p .15). How the mouse moves before the first lick differs
  with RPE.
- What else: RT > 0.3 s trials are a selected 14 % (slow, possibly less engaged trials, unevenly spread over
  mice), so their slopes need not hold on fast trials, and "not detected" with 9 or 15 mice on 14 % of the
  trials is weak evidence; part of every −0.2–0 s value is the 3 Hz zero-phase filter spreading the outcome
  response backwards; the per-lag p values are uncorrected.

## 6. Reward history (`fig6_history.png`)

![history](figures/stage4/fig6_history.png)

Lags R1..R6 within outcome; `hist_sum` = R1..R6 (change convention).
- NE `hist_sum`: −0.26 (none), −0.33 (+ licks), −0.05 (ME + licks, n.s.); legacy ME change + licks −0.07.
  By outcome with ME + licks: rewarded −0.12 (p .004), unrewarded −0.00.
- DA `hist_sum`: −0.22, and −0.35 with ME + licks. ME's own history kernel: −0.24 change, −0.05 post (n.s.).
- History and RPE slopes are anti-correlated across mice (ρ −0.70 to −0.97 over signals, outcomes and
  conventions; `history_vs_rpe.csv`): they share Q.
- What else: history enters through the pre-cue level, which movement and arousal also set.

## 7. Licks (`fig7_licks.png`)

![licks](figures/stage4/fig7_licks.png)

- Spearman ρ of licks 0–2 s with RPE: −0.11 rewarded, −0.18 unrewarded (1/15 mice positive each).
- Adding licks raises the slopes: NE unrewarded change 0.217 → 0.271; DA rewarded change 0.01 → 0.22.
- What else: lick count after reward also tracks reward volume and consumption time.

## 8. E3: cue-locked value and carry-over (`fig8_e3.png`)

![E3](figures/stage4/fig8_e3.png)

(i) No-response trials (7,739 with Q held; NE 3,975 rows / 9 mice, 3,696 trials; DA 11,237 rows / 15 mice;
ME 7,598 / 15): a slope of NE cue windows against held Q_sum or Q_max is not detected (p 0.30–1.0,
n = 9 mice). ME pre-cue rises with
Q_max (+0.019, p .015). On responded trials NE cue windows vs Q_sum are also n.s.; DA cue early +0.92 (post).
(ii) Is NE's rewarded slope carried over from the cue response? NE late (0.5–2 s) RPE | rewarded: 0.425
change / 0.341 post; with the cue peak as covariate 0.415 / 0.274; with cue peak + ME + licks 0.248 / 0.242.
Matched on cue-peak quintile: change 0.434 → 0.448, post 0.356 → 0.315 (the peak's own RPE slope 0.50 →
0.13). It is not carried over. What else: the cue peak is one number; a slower cue component could remain.

## 9. Pair set vs site rule (`fig9_pair_vs_site.png`)

![pair vs site](figures/stage4/fig9_pair_vs_site.png)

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
- What else: with 9 and 10 mice, drops of 0.07 and 0.14 are within each other's spread; the two sets differ by
  one mouse and one hemisphere, so the disagreement can be which mice and sides are sampled, not the method.

## 10. Sensitivity (`fig10_sensitivity.png`)

![sensitivity](figures/stage4/fig10_sensitivity.png)

- Note (review T-2, Matt 2026-12-18): the data-driven window `data_A` is chosen on these data (on the
  rewarded − unrewarded difference of the same trials), so its p values are reported but a rewarded vs unrewarded
  test inside it is biased toward a difference; it is a sensitivity window only, never primary.
- Windows (Rachel 0.33–1, 0.33–1.5, data-driven A; nuisance `trial_frac`; covariate sets none, ME post +
  pre, ME post + pre + licks, ME change; conventions post, change, post_adj): NE RPE | rewarded 0.21–0.42
  (7–9/9 mice, p ≤ .02) in every cell. NE RPE | unrewarded post 0.07–0.14 with ME post + pre (± licks); with
  any movement term, change is −0.01 to 0.07 and not detected (p ≥ .10, n = 9). DA as in section 3: change
  positive for unrewarded (0.28–0.47, 15/15 in every cell; 0.44–0.47 with licks), post negative or n.s.
- Side camera instead of bottom (identical rows): same signs; NE unrewarded post with ME + licks 0.148
  (side) vs 0.114 (bottom), change n.s. on both.
- `rt+trial_frac` vs `trial_frac`: NE unrewarded post with ME + licks 0.096 vs 0.098.
- What else: the three windows overlap the full window and each other and use the same trials, so their
  agreement is not independent evidence; the side camera films the same movements from another angle.

## 11. Supporting tables

Per-mouse fits (`window_mouse.csv`), covariate task slopes (`covariate_change.csv`), match balance and
survival, lag clusters (cluster sign-flip test), sites, the time-course windows on all trials and on
RT > 0.3 s trials (`tc_window_summary.csv`, `tc_window_contrasts.csv`, column `subset`).
What else: these tables carry the numbers of sections 1 to 10 and make no claim of their own; the per-lag
p values in `lag_summary.csv` are uncorrected (the cluster test is the corrected one).

## Supporting: RPE decoding (M-11)

Entry point `code/dane/analysis/outcome_coding_supp.py` (figure script `code/dane/fig/fig_outcome_coding_supp.py`;
outputs in `scratch/dane/reorg/outcome_coding/supp/`, 195 s with 4 workers). It replaces
`analysis/rpe_decoding.py` (M-11, `docs/dane_ports/m11_rpe_decoding_raw.md`). The question: does ME carry
RPE information within an outcome that DA and NE together do not?

**Trials.** Stage 4's pair set (section 9): pair rule (same-side latNAcc DA + PL NE, one side per mouse,
≥ 3 pair sessions), usable bottom-camera ME, then stage 4's trial-set rules. n at every step (`counts.csv`):

| Step | Sessions | Mice | Trials |
|---|---|---|---|
| session table | 296 | 15 | |
| pair rule | 127 | 10 | 62,907 |
| usable bottom-camera ME (all 106 also in the site rule with ME) | 106 | 10 | 52,468 |
| kept trials (responded, no auto water, not after it) | 106 | 10 | 47,569 |
| `poor_model_fit` out (815334_2025-10-31, 818586_2026-01-05) | 104 | 10 | 46,581 |
| RPE and lick measures; RPE not flat; cells ≥ 20 (no loss) | 104 | 10 | 46,581 |
| DA, NE, ME pre-cue level and windows present; rt, window licks = **trial set** | **104** | **10** | **46,398** (22,342 rewarded) |
| of which with side camera and whisker pad | 75 | 9 | 34,316 |

These are exactly M-11's trials: the stage 4 rules M-11 did not have remove nothing here. Per mouse 2 to 20
sessions, 807 to 7,845 trials. No session falls under the decoding minimums (30 trials per subset, 10 per class).

**Raw first** (`supp_raw_binned.png`, `supp_raw_rpe_distributions.png`; within-session Spearman ρ with RPE,
mouse mean, mice > 0 of 10, Wilcoxon). Within an outcome RPE is −Q_chosen.
- ME post-outcome level: no relation (early +0.04 rewarded, −0.07 unrewarded; late +0.07, −0.02; all p ≥ .06).
- ME pre-cue level: falls with RPE (−0.14, 1/10 positive; −0.19, 0/10; p ≤ .004), as in section 2.
- So ME's change (window minus pre-cue) rises with RPE (M-11: late rewarded +0.12, 8/10, p .027) mostly
  through the pre-cue level.
- NE post level rises with RPE (late rewarded +0.17, 9/10, p .004). DA post level falls (early −0.14 and −0.23).

![raw](figures/stage4/supp_raw_binned.png)

**Decoders** (per session; 5 contiguous blocks of trials as folds; ridge for RPE, logistic for outcome;
early 0–0.5 s and late 0.5–2 s as features). Score: within-block r, the mean over the five test blocks of
Pearson r (AUC − 0.5 for outcome). Session → mouse mean, Wilcoxon over 10 mice. Post-outcome level
(the default; `supp_decoding.png`):

| set | RPE rewarded | RPE unrewarded | RPE all trials | outcome |
|---|---|---|---|---|
| ME | 0.131 | 0.130 | 0.600 | 0.396 |
| DA | 0.183 | 0.211 | 0.615 | 0.453 |
| NE | 0.172 | 0.037 (7/10) | 0.415 | 0.256 |
| DA+NE | 0.249 | 0.206 | 0.643 | 0.457 |
| DA+NE+ME | 0.277 | 0.256 | 0.690 | 0.463 |

All 10/10 mice > 0 unless noted.

**ME beyond DA and NE** (full model minus DA+NE; `supp_unique.png`; mean, mice > 0, p):

| features | RPE rewarded | RPE unrewarded | RPE all trials | outcome |
|---|---|---|---|---|
| change (M-11) | **+0.047 (10/10, .002)** | +0.024 (7/10, .049) | +0.043 (10/10, .002) | +0.017 (10/10, .002) |
| post (default) | +0.029 (7/10, .19) | +0.050 (7/10, .027) | +0.046 (10/10, .002) | +0.007 (9/10, .004) |
| post + pre-cue level | +0.040 (8/10, .084) | +0.041 (9/10, .006) | +0.040 (10/10, .002) | +0.006 (9/10, .020) |
| pre-cue level only | +0.029 (6/10, .43) | +0.012 (4/10, 1.0) | +0.012 (5/10, .56) | +0.005 (6/10, .11) |

- M-11's number is reproduced (+0.047, 10/10) with its features, the window minus the pre-cue level.
- On the post-outcome level, ME adds to DA + NE on unrewarded trials (+0.050) and on all trials together
  (+0.046, 10/10). On rewarded trials the gain is not detected (+0.029, 7/10, p .19, n = 10).
- So "ME carries within-outcome RPE information beyond DA and NE" holds on unrewarded trials under every
  convention with the window. On rewarded trials it holds only when the pre-cue level is subtracted.
- The pre-cue level alone gives no ME gain, but it does change the rewarded result when subtracted. ME pre-cue
  falls with RPE, so subtracting it adds that relation to each window value.
- Side camera and whisker pad (75 sessions, 9 mice; `supp_me_traces.png`): ME alone gives the same within-outcome
  scores as the bottom camera on the same sessions (rewarded 0.138, 0.143 vs 0.150; unrewarded 0.149, 0.126 vs
  0.146). The bottom camera is best for RPE on all trials (0.574 vs 0.495, 0.498) and outcome (0.382 vs 0.334,
  0.344).

**Score.** The pooled out-of-fold R² (M-11's first score) is ≤ 0 within an outcome under every convention
(full model, post: −0.018 rewarded, −0.024 unrewarded). Its test block's mean is not the training blocks' mean
while Q drifts (section 7 of `docs/dane_consolidation.md`). The default score is therefore the within-block r,
which M-11 already reported. Both scores are in every table (`score_type`); `supp_decoding_pooled_r2.png` shows
the pooled R².

![pooled R2](figures/stage4/supp_decoding_pooled_r2.png)

Note the gap between the two views: ME's post-outcome level has no detectable within-session ρ with RPE
(|ρ| ≤ 0.07), yet ME alone decodes RPE within an outcome at r ≈ 0.13. The decoder uses early and late
windows together and scores within 90-trial blocks, so it can pick up a combination of the two windows and
slow structure inside a block that a single-window ρ over the session does not show.

What else: within a block of about 90 trials, RPE (−Q_chosen) and ME still drift together slowly (engagement,
satiety), so part of the within-block r can be slow co-drift and not trial-by-trial coding. ME's outcome
information may be mostly licking and drinking, which ME films but the decoders do not separate.

Equivalence (`docs/dane_reorg/equiv_outcome_coding_supp.py`, old module run live, `LEGACY` on the same S-4 table):
15 of 15 tables pass at 1e-10 (counts, analysed rows, bins, ρ, ρ summary, session scores, mouse means,
summaries and tests for both scores, the secondary ME scores and summaries); every difference is 0. Old 181 s,
new 57 s. Old vs new default headline numbers: `docs/dane_reorg/equiv_outcome_coding_supp_defaults.csv`.

## Supporting: traces by RPE group (I-3)

Sections `rachel_psth`, `rpe_thirds` and `rpe_panels` of `analysis/outcome_coding_supp.py` (run
`python -m analysis.outcome_coding_supp --sections rachel_psth rpe_thirds rpe_panels`). They replace
`fig/wip_2026_12_14/rpe_rachel_psth.py` and `rpe_psth.py`, and hold the computation of paper panels 6c, 6d and 7c.
`fig/paper_2026_12/panel_6c.py`, `panel_6d.py` and `panel_7c.py` now only read the stored `p6c_*`, `p6d_*` and
`p7c_*` tables (directory `common.STAGE4_SUPP`, or `DANE_STAGE4_SUPP`).

**Rows.** Stage 4's long frame (`shared/stage4_trials.py`, the same code as section "Data and n at every filter"):
DA latNAcc 24 sites, 15 mice, 251 sessions, 167,780 site-trials; NE PL 10 sites, 9 mice, 105 sessions, 49,577; ME 15
mice, 251 sessions, 111,805. Every row has an RPE group and choice and go-cue times (0 dropped). Rachel's rule, site ×
session × group cells with ≥ 5 trials, drops 68 DA, 10 NE and 39 ME site-trial rows (DA 167,712, NE 49,567, ME
111,766 left).

**Two kinds of RPE groups.** They are separate rules, and only Rachel's groups changed:

| Where | Grouping | Old or new rule |
|---|---|---|
| Stage 4 sections 1, 3–11 (`rpe_bin`, `mt.add_bins`) | RPE thirds within session × outcome | Unaffected: sorted by outcome by construction |
| `rpe_thirds` (was `rpe_psth.py`) | the same `rpe_bin` | Unaffected |
| `rachel_psth`, `rpe_panels` (6c, 6d, 7c) (were `rpe_rachel_psth.py`, `panel_*.py`) | six fixed RPE groups, `rpe_group(rpe, rewarded, Settings.rpe_grouping)` | New by default (`outcome_first`, fe60110): unrewarded thirds 0–2, rewarded 3–5. `LEGACY_RPE_GROUPING` (`legacy_rpe_cut`) is the old cut of RPE alone, which put the unrewarded trials with Q_chosen = 0 in group 3 |
| Rachel's upstream `RPE-binned3` (`psth_by_subject_and_group`, `shared/selection`) | the old cut | Not changed here (upstream-owned) |

The new rule moves 1,565 DA, 518 NE and 1,124 ME site-trial rows from group 3 to group 2 (DA group 2: 47,131 →
48,696; group 3: 22,524 → 20,979). Group 3 falls by 1,545, not 1,565: Rachel's ≥ 5-trial cell rule drops 88 DA
site-trial rows under the legacy cut and 68 under the new one. No row has RPE exactly −1. The WIP outputs
(`scratch/dane/rpe_rachel/`, 18:46 UTC) and panels 6c, 6d, 7c (18:47) were made after fe60110, so they already used
the new rule. `new_panels_report.md` therefore needs no change. The old rule is behind the RPE mock 3 numbers of
`figure_plan_draft.md`, Fig 7a; see the table below.

![Rachel's recipe, mouse unit](figures/stage4/supp_rachel_psth_mouse.png)

`supp_rachel_psth_mouse.png`: Rachel's recipe with session → site → mouse as the unit (gap 1 of the figure plan;
Fig 6b and 7a used sites). `supp_rachel_psth_site.png` uses sites, as she does. Choice-aligned DA, NE and ME, −1 to 4 s,
as recorded and minus the 1 s before the go cue, with the pre-cue level by group. `supp_rachel_psth_mouse_legacy_groups.png`
shows the same with the old rule.

**High minus low expectation within outcome** (`rachel_offset`; mouse unit; group 3 − 5 rewarded, 0 − 2 unrewarded;
choice-aligned windows; Wilcoxon over mice):

| DA (15 mice) | pre-cue | 0–0.5 s | 0.5–1 s | 1.5–2 s | 3–4 s |
|---|---|---|---|---|---|
| rewarded, new | +0.353 (15/15, p 6e-5) | +0.472 (15/15) | +0.232 (11/15, p 0.064) | +0.300 (13/15, p 0.001) | +0.374 (15/15, p 6e-5) |
| rewarded, old | +0.327 (15/15) | +0.379 (13/15) | +0.094 (8/15, p 0.64) | +0.254 (12/15) | +0.338 (14/15) |
| unrewarded, new | +0.379 (15/15) | +0.500 (15/15) | +0.061 (11/15, p 0.12) | +0.071 (11/15, p 0.008) | +0.200 (15/15) |
| unrewarded, old | +0.382 (15/15) | +0.522 (15/15) | +0.073 (11/15) | +0.078 (11/15) | +0.206 (15/15) |

- **Gap 5 (the wrong mock 3 annotation).** For rewarded trials the pre-cue offset is not "about half its size at
  3–4 s". It is the same size: +0.374 at 3–4 s against +0.353 before the cue (15/15 both; old rule +0.338 against
  +0.327, 14/15 and 15/15). For unrewarded trials it is about half: +0.200 against +0.379.
- The omission minimum is the same in every unrewarded group: −0.59, −0.61, −0.59 z (mouse unit; site unit −0.58,
  −0.60, −0.58; old rule −0.59, −0.61, −0.60).
- The rewarded peak is higher in group 3 than in group 5: by +0.32 z (mouse unit; +0.37 site unit). With the old rule
  the difference is +0.12 (+0.16), because the old group 3 included omissions.
- NE: rewarded −0.20 at 0.5–1 s and −0.24 at 1.5–2 s (0/9 each, p 0.004), i.e. larger NE after the larger RPE. The
  pre-cue difference is +0.049 (6/9, p 0.16), not detected (n = 9).
- What else: within an outcome, the groups differ in Q and therefore in the earlier rewards. The pre-cue offset and
  the late offset can both be the tail of earlier rewards (stage 6) and not an expectation signal.

**Equivalence with Rachel's own pipeline on the 3-channel mice.** `docs/dane_reorg/equiv_stage4_rachel_3ch.py` runs
`psth_by_subject_and_group.compute_psth_panels` on `DANE_3channels_curated`, using her NWBs, her site inventory,
`RPE-binned3` and `data_z_norm`. It compares that with the legacy-rule site traces (minus the 1 s before the go cue).
The comparison is approximate: the trial sets differ wherever stage 4 drops trials. Result:
`docs/dane_reorg/equiv_stage4_rachel_3ch.csv`. Her inventory has 15 sites in 183 sessions; 12 DA and 3 NE sites are matched, 6 groups each. The site traces correlate at r median 0.999 (DA, minimum 0.985) and 0.997 (NE, minimum 0.965). The largest absolute difference per trace has median 0.18 z (DA) and 0.11 z (NE), and at most 0.87 z (DA mouse 816883: mean difference −0.33, 16 of her sessions). That is the size expected from different trials and sessions, not a different recipe. What else: her `data_z_norm` subtracts a per-trial baseline she defines; it is the 1 s before the go cue here, and a different window would show as a constant offset per trace, which r does not see.

**PSTHs by within-outcome RPE third** (`rpe_thirds`, was `rpe_psth.py`; stage 4's `rpe_bin`; per region 3 × 2 cells,
for example DA unrewarded 29,576 / 29,453 / 29,322 site-trials at the outcome): outcome- and go-cue-aligned, raw and
minus the pre-cue level, and go-cue traces minus the between-trial movement kernel's prediction. The kernel is stage
3 section 5's default (bottom ME + lick rate with the choice lick kept, 12 raised cosines, fit on `iti_span`).

![thirds, outcome](figures/stage4/supp_rpe_thirds_outcome_raw.png)
![thirds, go cue minus kernel](figures/stage4/supp_rpe_thirds_cue_kernel_resid.png)

`supp_rpe_thirds_outcome_baselined.png` and `supp_rpe_thirds_cue_raw.png` show the other views. After the kernel's
prediction is removed, DA's go-cue response keeps its order by RPE third before the cue and over the first 0.5 s, and
NE's rewarded high-RPE third stays above the others from 0.5 to 2 s. What else: the kernel is fitted between trials.
Movement after the cue that differs in kind from between-trial movement (licking to a spout) is not fully removed.

**Panels 6c, 6d and 7c** (`rpe_panels`): their tables are identical to the panel scripts' outputs of 2026-12-15 (all
differences ≤ 1.2e-15). **Lick rate (I-9, 2026-12-17):** 6c's lick rate is now licks per 50 ms bin without the 0.5 s centred running mean (`Settings.lick_smooth = 0`; `LEGACY_LICK_SMOOTH` keeps the old), the same rule as stage 6's T5 and panel 4b. Averaged around the choice the running mean showed licking up to 0.25 s before the choice lick. Changed numbers, old → new: rewarded groups 3 / 4 / 5, 0–2 s, 4.68 / 4.62 / 4.24 → 4.97 / 4.91 / 4.52 licks/s; group 5 − 3 −0.435 → −0.450 (0/9, p 0.004); unrewarded groups 0 / 1 / 2 1.30 / 1.23 / 1.06 → 1.54 / 1.47 / 1.29, group 2 − 0 −0.237 → −0.246 (1/9, p 0.008). Every non-lick row of the `p6c_*` tables and every other table of this file is unchanged (`docs/dane_reorg/equiv_figplan_analyses.csv`). Old rule against new, for the record (`equiv_stage4_wip.csv`, rows `DELIBERATE`):

| Panel | Contrast | new (default, = panels as made) | old rule |
|---|---|---|---|
| 6c | lick rate 0–2 s, rewarded, group 5 − 3 | −0.450 (0/9, p 0.004; −0.435 with the 0.5 s running mean) | −0.175 (2/9, p 0.25; running mean) |
| 6c | ME 0–2 s, rewarded | +0.030 (7/9, p 0.20) | +0.084 (7/9, p 0.098) |
| 6d | NE observed / predicted / remainder, rewarded | +0.194 / +0.069 / +0.125 | +0.204 / +0.081 / +0.123 |
| 7c | DA pre-cue / tail, rewarded | −0.353 / −0.313 | −0.327 / −0.287 |
| 7c | NE pre-cue, rewarded | −0.049 (3/9, p 0.16) | −0.042 (3/9, p 0.25) |

**Per-mouse values of the methods panel (gap 6).** `outcome_coding` now also writes `methods_mouse.csv`: region,
method, nuisance, convention, subject, term, slope, with the simple slope under nuisance "(none: simple slope)". These
are the per-mouse values behind deck 21 and `fig4_methods.png`; their means equal `methods_summary.csv`. Every other
stage 4 output is unchanged: 43 of 43 files identical on a rerun (`equiv_stage4_wip.csv`, rows "stage 4 rerun").

## Supporting: omission floor (I-4)

Section `omission_floor` of `analysis/outcome_coding_supp.py`. It replaces `fig/paper_2026_12/panel_floor.py` (which
now reads the section's `pfloor_*` tables; output identical) and `docs/dane_ports/m12l3_*`. The question is whether DA
after an omission is a fixed response added to the starting level (slope 1 on that level, or the level's own slope on
the start) or a common floor (slope 0). The answer is graded: **sub-additive, floor-like**. The omission minimum follows
the held-out tail at 0.07–0.16 of a unit (about an eighth of the additive prediction 0.79; trial-level p 0.035), the
0–2 s mean at 0.52, the rewarded response at about 1. The independent check is `docs/dane_reorg/check_stage4_supp.md`;
every number below is a table of this section (rerunnable) and reproduces the check's.

**Rows.** Stage 4's long frame, merged with stage 6 section 5's columns (`reorg/precue_state/s5_rows.parquet`: the
held-out tail at the outcome `tail_win`, the pre-cue level, `s5_ok`). Pre-cue levels agree to the row. Keeping
`s5_ok` drops 2,013 DA, 597 NE and 1,344 ME site-trial rows. That leaves DA 165,767 (15 mice, 24 sites, 251 sessions;
unrewarded 87,282), NE 48,980 (9 mice, 10 sites, 105 sessions; unrewarded 25,716) and ME 110,461. All of them have the
post-outcome trace, the level before, the tail and the pre-cue level (0 dropped).

**Measures** (0–2 s after the outcome, cut at the next go cue): minimum, maximum, mean, mean in the dip window
0.7–1.2 s, time of the minimum and maximum, time below 0 z and below half depth (`Settings.floor_half_depth` 0.5),
the minimum's percentile in its session, and within-session SDs.

**Starting levels:** the level just before the outcome (`Settings.floor_level_window`, −0.2 to 0 s), the held-out
tail, and the pre-cue level. Five bins of each within mouse × outcome; per mouse an OLS slope over the bin means;
session → site → mouse; Wilcoxon against 0, against 1 and against the slope of the level before on the same start.
The last test is needed because the tail and the pre-cue level predict the level before with a slope below 1 (DA 0.79
and 0.64). A fixed added response would then have that slope, not 1.

| Signal, outcome | Measure | on level before | on held-out tail (additive prediction) | on pre-cue level (additive prediction) |
|---|---|---|---|---|
| DA, unrewarded | minimum 0–2 s | +0.03 (13/15 > 0, p 0.004; vs 1 p 6e-5) | **+0.07** (9/15, p 0.12; vs 1 p 6e-5; vs 0.79 p 3e-4) | +0.07 (14/15, p 8e-4; vs 0.64 p 6e-5) |
| DA, unrewarded | mean 0.7–1.2 s | +0.05 (12/15, p 0.018) | +0.11 (11/15, p 0.19; vs 0.79 p 3e-4) | +0.09 (12/15, p 0.007) |
| DA, unrewarded | mean 0–2 s | +0.10 (13/15, p 6e-4) | +0.52 (15/15; vs 1 p 6e-5; vs 0.79 p 0.073) | +0.22 (15/15; vs 0.64 p 6e-5) |
| DA, rewarded (control) | maximum 0–2 s | +0.31 (12/15; vs 1 p 1e-4) | **+1.24** (13/15; vs 1 p 0.23; 10/15 > 1) | +0.82 (15/15; vs 1 p 0.19) |
| DA, rewarded (control) | mean 0–2 s | +0.17 | +1.00 (14/15; vs 1 p 0.93) | +0.53 (vs 0.58 p 0.56) |
| NE, unrewarded (control) | maximum / mean 0–2 s | +0.17 / +0.13 (9/9) | +0.34 / +0.44 (8/9, 9/9; vs 0.32 p 0.82, 0.91) | +0.17 / +0.20 (9/9) |
| NE, rewarded (control) | maximum / mean 0–2 s | +0.15 / +0.14 (9/9) | +0.14 / +0.12 (4/9, 6/9; n.s., n = 9) | +0.19 / +0.19 (9/9) |
| ME, unrewarded | mean 0–2 s | +0.12 (15/15) | +0.27 (12/15, p 0.01) | +0.13 (14/15) |

(Mice above 0; p against 0 unless stated. Against 1: every DA unrewarded slope p < 0.001 except the maximum on the
pre-cue level (p 0.0043); every NE slope p 0.0039 (the smallest p with 9 mice); DA rewarded not different from 1 for
the maximum, the 0–2 s mean and the dip-window mean on the tail (p 0.23, 0.93, 0.72) and the maximum on the pre-cue
level (0.19), while its dip-window mean on the pre-cue level is (p 0.0054). Full table: `floor_tests.csv`. Per-mouse
slopes: `floor_slopes.csv`.)

![floor bins](figures/stage4/supp_floor_bins.png)
![floor slopes](figures/stage4/supp_floor_slopes.png)

- **The DA omission minimum follows the starting level sub-additively; the rewarded peak follows it about fully.** On
  the held-out tail (DA quintile means −0.22 to +0.22 z), the level before the outcome rises from 0.62 to 0.96 z.
  Over the same quintiles the omission minimum is −0.88, −0.89, −0.90, −0.88, −0.84 z: slope +0.07 over bin means,
  against the additive 0.79 (p 3e-4). Over the same bins the rewarded peak rises with slope 1.24, not different from
  1. The rewarded peak is the positive control, and it passes.
  What else: the tail is a kernel fitted on pre-cue levels and evaluated at outcome + 1 s, not a measured carry-over.
  If the carry-over decays faster within a trial than the kernel says, a gain below 1 follows without any floor. The
  fitted gain is below 1 for NE (0.55 unrewarded, 0.38 rewarded) and ME (0.29, 0.09) too, which favours this reading
  over a DA-specific floor. What argues for an outcome-specific sub-additivity is DA's rewarded gain near 1 (0.79 as a
  covariate, 1.0 over bins) on the same tail.
- **The measured level before is not a usable start for the slope-1 test.** Even the controls fall far below 1 on it
  (DA rewarded peak +0.31, NE +0.15). On this start shared trial noise and regression to the mean pull every slope
  toward 0. The tail (fitted on other sessions) and the pre-cue level are the usable starts.
- **The mean over 0–2 s follows the tail about half way** (+0.52; not different from the additive 0.79 at p 0.073).
  The bottom of the dip follows least; the recovery after 1.2 s carries part of the starting level.
- NE follows its tail at its additive slope (+0.34 and +0.44 against 0.32; p 0.82 and 0.91), unrewarded. No floor-like
  pattern for NE.

**The slope three ways** (`floor_method_tests.csv`; DA, on the held-out tail; mean over 15 mice, mice above 0, p
against 0). Bin means pooled over a mouse's trials; bin means session → site → mouse (the table above); trial-level
OLS within site × session (measure ~ 1 + tail + `trial_frac`, ≥ 20 trials, 380 fits), session → site → mouse:

| | bins, trials pooled | bins, session → site → mouse | trial level |
|---|---|---|---|
| unrewarded: minimum | −0.007 (p 0.76) | +0.071 (9/15, p 0.12) | **+0.104 (11/15, p 0.035)** |
| unrewarded: dip-window mean | −0.000 (p 0.80) | +0.106 (11/15, p 0.19) | +0.161 (11/15, p 0.022) |
| unrewarded: mean 0–2 s | +0.39 | +0.52 | +0.56 |
| unrewarded: level before | +0.82 | +0.79 | +0.79 |
| rewarded: maximum (positive control) | +0.70 (vs 1 p 0.36) | +1.24 (vs 1 p 0.23) | +1.20 (vs 1 p 0.45) |

So the minimum's slope is 0.07–0.16 of a unit depending on pooling and measure, and different from 0 at the trial
level (p 0.035). The control's slope is 0.70–1.24 depending on pooling, never different from 1.

**The method's positive control: an additive dip, simulated** (`floor_sim.csv`, `floor_sim_lag.csv`; DA). SIM A
adds each mouse's mean (unrewarded − rewarded) trace to its rewarded trials, i.e. a dip that rides fully on the
rewarded trials' start. The same pipeline recovers a minimum slope of 0.78 (bins) / 0.74 (trial level), against the
additive reference 0.82 (SIM A's own tail slope in the dip window). SIM B (the real omission traces translated by
0.79 × tail) gives 0.86 / 0.89. SIM C, SIM A clipped at −0.90 (a hard floor at the mean real minimum), gives 0.21 /
0.21. The real minimum (0.07 / 0.10) sits between a hard floor and an additive dip, nearer the floor. The method
can see an additive dip; its small slope on the real data is not attenuation by the pipeline.

**The minimum in dF/F and as a percentile of its session** (`floor_dff_*`, `floor_pct_*`; DA unrewarded). dF/F is
z × the session SD + the session mean of the asset's `data` (`floor_dff_stats.csv`, per session and channel).
- In dF/F the trial-level slopes on the tail are 0.0133 for the minimum (11/15, p 0.035) and 0.114 for the level
  before (15/15): ratio 0.12 (per-session median 0.10; 0.13 in z). z-scoring does not make the pattern.
- The omission minimum sits at the session's 8.1, 7.5, 7.4, 8.3 and 11.0th percentile over the tail quintiles
  (session → site → mouse; per mouse 2.6–28). Per trial the median is the 3.9th percentile; 20 % of minima are below
  the session's 1st percentile, 57 % below its 5th. The rewarded trials' minimum: median 33.7th.
- Across sessions (380 site-sessions) the mean z minimum rises with the session's dF/F SD within mouse (Spearman
  +0.26, p < 0.001): a larger SD gives a shallower z minimum, so the depth is more nearly fixed in dF/F than in z
  (dF/F minimum vs SD within mouse +0.10). No dependence on brightness (mean dF/F; within mouse +0.03 in z, −0.01 in
  dF/F).

**Floor or no effect: two checks** (`supp_floor_checks.png`; DA unrewarded; expectation as Q_chosen tercile within tail
tercile; `floor_q_tests.csv`):

1. *Does the minimum's trial-to-trial variance shrink?* Yes, partly. The within-session SD of the minimum is
   0.16–0.20 z in every tail quintile (0.18 overall, `floor_trace_sd.csv`). The same trace at fixed lags 0.75–1.9 s
   has SD 0.37–0.44: the minimum is about 2 times less variable than the trace it is taken from (a minimum over 40
   samples is less variable than one sample, so part of this is the statistic). The level just before (0.84–1.02 z)
   and the rewarded peak (1.48–1.71 z) are not the right reference: they are other parts of the trace. The minimum's
   SD does not change with expectation (high − low Q +0.000, 8/15, p 0.89) and rises a little with the tail (slope
   +0.08, 13/15, p 0.003; the level-before SD rises +0.38). SIM A's minimum has SD 0.73.
2. *Does the time of the minimum or the dip's duration scale with expectation?* The time of the minimum does not:
   1.21 s in every tail quintile and Q tercile (high − low Q +0.006 s, 9/15, p 0.60). Width below half depth does not
   either (+0.016 s, 12/15, p 0.083). Time below 0 z is shorter with higher Q (−0.032 s, 3/15, p 0.010) and much
   shorter with a higher tail (1.54 → 1.37 s over the quintiles, 0/15 > 0, p 6e-5). That is the recovery starting
   from a higher level, not a longer dip. The minimum itself is slightly deeper with higher Q (−0.022 z, 2/15 above
   0, p 0.003; dip mean −0.032, p 0.018).

**RPE in the dip with the tail held** (`floor_rpe.csv`; per site × session measure ~ 1 + RPE + `trial_frac` (+ tail),
380 fits, session → site → mouse; RPE = −Q_chosen after an omission). With the tail as a covariate the minimum rises
+0.081 per unit RPE (13/15, p 0.001) and the dip-window mean +0.142 (13/15, p 0.002): over the 0.48 difference in
Q_chosen between the low and high tercile, about 0.04 and 0.07 z, deeper after higher Q, the RPE direction. With the pre-cue
level instead +0.040 (13/15, p 0.030) and +0.059 (p 0.048). Without either (raw) the minimum and dip mean have no RPE
slope (−0.016, −0.016; p 0.93, 0.98). Time of the minimum and width below half depth stay flat in every form
(|slope| ≤ 0.01 s with the tail, p ≥ 0.85). So expectation appears in the dip's depth by 0.04–0.07 z (13/15 mice),
small against the dip (about −0.9 z), and not in its variance, time of minimum or width.

**Floor caveat.** These data cannot tell a biological floor (DA release that cannot fall further, or a common
target level) from a measurement floor: dLight's response near zero DA, the dF/F baseline, or z-scoring (the dF/F
check above rules out only the last). Either gives a sub-additive minimum with small variance. A sensor-free check
(voltammetry, or a second sensor with a different affinity) would separate them. Under Matt's premise the isosbestic
channel cannot serve as that check for dLight: the 415 nm signal is not isosbestic and carries inverted DA.

**Time since the last reward** (`gap_*`; `supp_floor_gap_traces_raw.png`, `_tail_removed.png`). Groups 4.5–8.5,
8.5–21, 21–44 and 44–600 s from the last earned reward's outcome to this go cue; auto water is not a reward. 156 DA
and 31 NE site-trial rows have no earlier earned reward (or a longer gap) and drop out. Unit: session → site →
mouse; a mouse × group is kept with ≥ 30 trials summed over its sites and sessions (`Settings.gap_min_trials`).

![gap raw](figures/stage4/supp_floor_gap_traces_raw.png)

| DA, mean of 15 mice | gap 4.5–8.5 s | 8.5–21 | 21–44 | 44–600 | longest − shortest |
|---|---|---|---|---|---|
| unrewarded: dip 0.7–1.2 s | −0.524 | −0.606 | −0.621 | −0.565 | −0.042 (6/15, p 0.28) |
| unrewarded: level −0.2–0 s | 0.933 | 0.745 | 0.702 | 0.604 | −0.328 (1/15, p 1e-4) |
| rewarded: dip window 0.7–1.2 s | 1.194 | 0.948 | 0.844 | 0.825 | −0.370 (4/15, p 0.018) |
| unrewarded, minus tail: dip window | | | | | +0.326 (15/15, p 6e-5) |

Sensitivity to the cell rule (`gap_cells.csv`): with ≥ 30 trials per site × session × group cell instead, the
unrewarded dip is −0.554 / −0.608 / −0.622 / −0.541 and the level before 0.937 / 0.748 / 0.707 / 0.539.

The level before the outcome falls by 0.33 z from the shortest to the longest gap. The omission dip stays at −0.52 to
−0.62 z. Removing the tail makes the dip "rise" with the gap (+0.33, 15/15), because a falling tail is subtracted
at gain 1 from a dip that follows it at a small fraction of that.

- **Withdrawn: "the DA omission response rises with time since reward".** m12l3's slope of the response on
  log(s_lastR) was +0.083 minus the model tail (14/15, p 1e-4) and +0.101 minus the pre-cue level (14/15). The raw
  window gives −0.077 (3/15) and the pre-cue level −0.178 (0/15). Both positive slopes come from subtracting a
  starting level that falls with the gap from a dip that follows it sub-additively. They are not evidence that value
  decays with elapsed time. The rewarded test of the same idea also fails: minus the tail the rewarded slope is
  +0.009 (8/15, p 0.80).
- m12l3 reproduced: on m12l3's own rows and pooling (`docs/dane_reorg/equiv_stage4_m12l3_gap.py`), the section's
  trace code gives m12l3's mouse traces to 3.1e-15 (48,400 rows; DA unrewarded dip −0.550 / −0.618 / −0.627 /
  −0.552, level before 0.948 / 0.739 / 0.696 / 0.556).
- What else: long gaps are disengaged stretches (low Q, low lick rate). The flat dip could be a mix of a deeper
  response and a weaker one. The Q terciles at a fixed tail (check 2) argue against that.

**Consequence for the tail-removed RPE slopes** (`floor_gain.csv`, `floor_gain_k0.csv`; also
`docs/dane_reorg/check_stage4_floor_tail_covariate.py`; on stage 6's own rows; per site × session OLS of
post − k × start on 1 + RPE + `trial_frac`, 380 DA fits, session → site → mouse). Stage 6 subtracts the tail at
k = 1. The table gives the RPE slope at fixed gains and with the start as a covariate (fitted gain):

| unrewarded RPE slope of `post` (0–2 s) | k = 0 (raw) | 0.25 | 0.5 | 0.56 | 0.79 | 1 (stage 6) | tail as covariate | fitted gain |
|---|---|---|---|---|---|---|---|---|
| DA, minus tail | −0.240 (1/15) | −0.136 (4/15) | −0.032 (6/15, p 0.42) | −0.007 (7/15, p 0.72) | +0.089 (12/15, p 0.018) | +0.177 (13/15, p 4e-4) | **−0.006 (7/15, p 0.68)** | 0.56 (vs 1 p 1e-4) |
| DA, minus pre-cue level | −0.240 | −0.111 | +0.019 | +0.050 | +0.169 | +0.278 (15/15) | −0.130 (2/15, p 0.002) | 0.18 |
| DA rewarded, minus tail | −0.533 (1/15) | −0.433 | −0.334 | −0.310 | −0.218 | −0.135 (5/15, p 0.33) | −0.198 (5/15, p 0.018) | 0.79 (vs 1 p 0.23) |
| NE unrewarded, minus tail | +0.098 (8/9) | +0.116 | +0.134 | +0.138 | +0.154 | +0.170 (8/9) | +0.127 (8/9, p 0.020) | 0.55 |
| NE rewarded, minus tail | +0.277 (9/9) | +0.293 | +0.309 | +0.313 | +0.328 | +0.342 (9/9) | +0.290 (9/9, p 0.004) | 0.38 |
| ME unrewarded, minus tail | +0.001 | +0.039 | +0.078 | +0.087 | +0.123 | +0.156 (13/15, p 0.003) | +0.061 (10/15, p 0.15) | 0.29 |
| ME rewarded, minus tail | +0.047 | +0.084 | +0.121 | +0.130 | +0.164 | +0.195 (13/15, p 0.002) | +0.056 (11/15, p 0.064) | 0.09 |

- DA's unrewarded slope is linear in k and crosses 0 at k = 0.60 (median over mice; 13/15 mice below 1). The fitted
  gain is 0.52–0.56 (0.52 over bin means, 0.56 as a covariate; vs 1 p 1e-4), so subtraction at k = 1 removes more
  tail than the post level carries.
- The tail is a model prediction with noise. Its split-half reliability (held-out tails from two halves of the other
  sessions) is 0.877 (Spearman-Brown 0.932); corrected for that, the fitted-tail slope is +0.022
  (`docs/dane_reorg/check_stage4_supp_c4a.py`, `_c4a2.py`; stage 6's model, not ported here).
- **DA's unrewarded RPE slope after the tail: best estimate about 0** (−0.006 fitted, +0.022 corrected for the tail's
  noise); plausible range −0.13 (the pre-cue level as covariate; k = 0.25) to +0.09 (k = 0.79, the additive slope);
  hard bounds −0.24 (no tail removed) and +0.18 (k = 1, which the fitted gain rejects). A positive DA RPE slope on
  unrewarded trials is not established, and neither is a negative one.
- NE and ME stay positive at every k; ME's falls to +0.06 (n.s., n = 15) with the tail fitted.

Equivalence for this section and the one above: `docs/dane_reorg/equiv_stage4_wip.csv` (comparisons against
`rpe_rachel/`, `rpe_psth/`, `paper_panels/` (6c, 6d, 7c, floor), m12l3's traces, the stage 4 rerun and the check's
tables in `scratch/dane/r_check_stage4_supp/`; no row on one side only). The rows marked `DELIBERATE` list the
grouping change.

## Supporting: switch against stay (I-9, a control)

Section `switch` of `analysis/outcome_coding_supp.py` (run `python -m analysis.outcome_coding_supp --sections switch`,
about 30 s). It replaces the computation of `fig/paper_2026_12/panel_switch.py` (figure plan section 15, run on the
laptop 2026-12-14), which now only reads the stored `switch_*` tables. The pre-cue part is stage 6's T8. The rows and
the switch rule are in `shared/switch.py` (`trial_outcomes` moved there from `precue_state.py`, unchanged).

**What it controls for.** Mice switch spouts on about 9 % of trials, almost always onto the side the model values low.
Within rewarded trials a switch therefore goes with a large RPE (r 0.53 per mouse). The section asks whether the RPE slopes
of sections 3–4 are partly a switch effect, and whether a switch term is anything other than the previous outcome or
low expected reward, which the model already holds (rewarded RPE = 1 − Q_chosen).

**n at every filter** (`switch_counts.csv`; rows = stage 6 section 5's rows, i.e. this stage's trial set):

| Step | DA trials / site-trials, sessions, sites, mice | NE |
|---|---|---|
| stage 4 trial set | 111,805 / 167,780, 251, 24, 15 | 47,233 / 49,577, 105, 10, 9 |
| with a switch value (each session's first response dropped) | 111,555 / 167,402, 251, 24, 15 | 47,128 / 49,467, 105, 10, 9 |
| part 1: site × session cells with ≥ 5 switches, ≥ 2 per outcome | 103,381 / 155,314, 230, 24, 15 | 43,950 / 45,784, 96, 10, 9 |
| control sets: with the previous responded trial's reward and the held-out tail | no loss | no loss |
| traces: cells with both choice types in an outcome (≥ 3 trials each) | 111,245 / 167,092, 250 | 46,818 / 49,157, 104 |
| next switch: next responded trial's switch, R1, R2, movement (0–2 s), one row per mouse × trial | 111,289, 251, 15 | 47,019, 105, 9 |
| after a reward / after no reward, mice with ≥ 15 next switches | 52,388 / 58,901 (15 / 15 mice) | 22,413 / 24,606 (9 / 9) |
| checks (`switch_check_counts.csv`): part-1 rows with the previous outcome, tail, window response, pre-cue level, ME and licks | 103,381 / 155,314, 230 (no loss) | 43,950 / 45,784, 96 |
| of which rewarded | 48,634 / 73,602 | 20,823 / 21,614 |
| rewarded switch site-trials matched on Q_chosen bins / also on the previous outcome (of 12,267 DA, 3,048 NE) | 11,523 / 9,312 (228 / 225 sessions) | 2,860 / 2,435 |
| trials-since-switch rows: rewarded rows restricted to Q_chosen < 0.3 (unrewarded all) | 71,686 / 108,544 | 29,997 / 31,277 |

**Raw** (`switch_raw.csv`, per mouse then mean): switch rate 9.4 % in the DA mice (3.6–15.1 %), 8.0 % in the NE mice;
6.6 % after a reward against 12.0 % after no reward (DA mice). Q_chosen 0.07 on switch trials against 0.42 on stays
(rewarded trials 0.07 against 0.51). DA's response 0–2 s after a reward, site-trials pooled within mouse: 0.81 z after a
switch, 1.20 after a stay, although the RPE is larger after a switch. NE: 0.84 against 0.66 (larger after a switch).

**Part 1: switch terms in the trial model** (`switch_outcome_summary.csv`, 0–2 s; mean over mice, mice positive):

| | DA rewarded RPE, `post` | DA rewarded RPE, `change` | DA unrewarded, `post` | DA unrewarded, `change` | NE rewarded, `post` |
|---|---|---|---|---|---|
| no switch term | −0.51 (2/15) | 0.01 (8/15, p 0.76) | −0.24 (1/15) | 0.27 (15/15) | 0.29 (9/9) |
| + switch, switch × reward | −0.35 (5/15) | 0.23 (12/15, p 0.04) | −0.24 (1/15) | 0.29 (15/15) | 0.23 (9/9) |
| + movement | −0.27 (4/15) | 0.22 (11/15, p 0.01) | −0.13 (4/15) | 0.38 (15/15) | 0.23 (9/9) |
| + movement + switch, switch × reward | −0.19 (6/15, p 0.15) | 0.37 (13/15, p 0.001) | −0.13 (3/15) | 0.40 (15/15) | 0.20 (9/9) |

DA's switch × reward: −0.24 z `post` (0/15, p 6e-5), −0.23 `change` (0/15); the switch term on unrewarded trials +0.02
(n.s.). NE has no switch term at the outcome (switch × reward +0.03, 4/9; −0.06 `change`, n.s.).

**Controls of DA's switch × reward** (`switch_control_summary.csv`, `switch_check_summary.csv`; 0–2 s, same rows for
every set; mean over mice, mice positive, Wilcoxon over 15 mice):

| covariates added to switch, switch × reward | `post` | `change` |
|---|---|---|
| none | −0.243 (0/15, p 6e-5) | −0.234 (0/15) |
| previous responded trial's reward | −0.200 (1/15, p 2e-4) | −0.238 (1/15) |
| held-out past-reward tail (`tail_cue`) | −0.181 (2/15, p 3e-4) | −0.259 (0/15) |
| previous outcome + tail | −0.175 (2/15, p 3e-4) | −0.249 (0/15) |
| window ME | −0.229 (0/15) | −0.214 (0/15) |
| pre-cue ME | −0.241 (0/15) | −0.234 (0/15) |
| window licks | −0.095 (4/15, p 0.004) | −0.090 (5/15, p 0.02) |
| movement (window ME, pre-cue ME, window licks) | −0.093 (4/15, p 0.026) | −0.089 (5/15, p 0.03) |
| movement + tail | −0.036 (5/15, p 0.33) | −0.114 (3/15, p 0.007) |

Rewarded switch trials have fewer licks in 0–2 s (9.1 against 9.9 per trial, site-trials pooled; `switch_licks.csv`) and
DA's response rises with licks (+0.12 z per lick, 15/15, with the switch terms). So about 60 % of the switch × reward
term goes with the window's licks; with licks and the tail it is not detected in `post`.

**Is it a wrong Q on the new side?** (`switch_matched_summary.csv`, `switch_history_summary.csv`, `switch_history_raw.csv`;
DA, rewarded trials of the part-1 rows)

- Matched within site × session on Q_chosen bins (edges 0.03, 0.06, 0.1, 0.15, 0.2, 0.3, 0.5; 11,523 of 12,267 rewarded
  switch site-trials matched), switch minus stay: −0.163 `post` (3/15, p 0.007), −0.196 `change` (1/15, p 0.002). Also
  matched on the previous outcome (9,312 matched): −0.142 (4/15, p 0.03), −0.159 (1/15, p 0.004).
- Trials since the switch (reference: 4th trial on a side or later), × reward: first trial −0.217 (1/15, p 2e-4),
  second +0.076 (8/15, n.s.), third +0.047 (8/15, n.s.). Mean Q_chosen on rewarded trials 0.07 / 0.31 / 0.36 / 0.54.
  With rewarded rows restricted to Q_chosen < 0.3 (second trial Q 0.15, 4th or later 0.17): first −0.213 (1/15, p 1e-4),
  second +0.031 (10/15, n.s.), third −0.002 (8/15, n.s.). So the deficit is on the first trial only, also where Q on
  later trials is as low.
- Switch back to a side left 1 trial ago (A-B-A; 2,588 rewarded; Q 0.18) or 2 trials ago (A-B-B-A; 1,425; Q 0.11),
  against a side not chosen in the last two (8,254; Q 0.035): −0.093 (3/15, p 0.005), −0.073 (3/15, p 0.015) against
  −0.274 (0/15, p 6e-5).

**Result.** Relative to the model's RPE, DA's reward response on the first trial after a switch is smaller (−0.24;
−0.14 to −0.16 matched on Q_chosen and the previous outcome; about a third of that when switching back to a recently
visited side; about 60 % of it goes with fewer licks). From the second trial on it is absent. A wrong Q for the newly
chosen side and a smaller response cannot be told apart here. It is not the previous outcome or the seconds-scale
reward history (it survives both).

**The rewarded RPE slope, the tail and the switch terms** (`switch_check_summary.csv`, DA, 0–2 s, part-1 rows):

| model | `post` | `change` |
|---|---|---|
| no covariates | −0.51 (2/15, p 6e-4) | +0.01 (8/15, n.s.) |
| tail alone | −0.19 (5/15, p 0.02) | −0.11 (6/15, n.s.) |
| switch terms alone | −0.35 (5/15, p 0.01) | +0.23 (12/15, p 0.04) |
| tail + switch terms | +0.006 (9/15, n.s.) | +0.12 (9/15, n.s.) |

Tail, switch and RPE are collinear on rewarded trials (RPE = 1 − Q_chosen; r(switch, RPE) 0.55, r(tail, RPE) −0.52,
r(switch, tail) −0.25, site-trials pooled; `switch_licks.csv`), so the rewarded slope is not identified separately from
them: each model gives a different number and none is "the" slope. The tail-alone row agrees with this stage's gain
table (−0.198, section "omission floor"), which is the tail-only model on all DA rows.

**Part 2: does the outcome response predict the next switch?** (`switch_next_summary.csv`; per mouse logistic regression
within outcome, switch next ~ Q_chosen + R1 + R2 + position + response [+ movement], response z-scored within site ×
session; coefficient = log-odds per SD). Row rule: one row per mouse × trial (the response z-scored within site ×
session, then averaged over the mouse's sites); rows need the next responded trial's switch, Q_chosen, R1, R2, position
and the movement terms (window ME, pre-cue ME, licks), so the models with and without movement use the same rows;
covariates z-scored within mouse and outcome; mice with ≥ 15 next switches after that outcome. The check (own site
averaging, rows not restricted by movement) finds 1/15 positive after a reward where this rule gives 0/15.

| | after a reward | + movement | after no reward | + movement |
|---|---|---|---|---|
| DA 0–2 s | −0.46 (0/15, p 1e-4) | −0.29 (3/15, p 0.004) | −0.25 (3/15, p 0.01) | −0.38 (1/15, p 4e-4) |
| NE 0–2 s | −0.03 (4/9, n.s.) | +0.19 (7/9, n.s.) | +0.20 (9/9, p 0.004) | +0.13 (8/9, p 0.02) |
| NE 0.5–2 s | −0.03 (n.s.) | +0.21 (n.s.) | +0.22 (9/9, p 0.004) | +0.17 (8/9, p 0.01) |

Pooled over outcomes (`switch_next_pooled_summary.csv`, same rows and gate): DA −0.51 (0/15, p 6e-5); with this trial's
outcome as a covariate −0.37 (0/15); with movement −0.39 (0/15); with outcome and movement −0.35 (0/15). NE −0.04 pooled
(5/9, n.s.), +0.16 with the outcome (9/9, p 0.004), +0.18 with outcome and movement (8/9, p 0.02).

A larger DA response predicts staying after both outcomes, also with the outcome in the model, so it is not "reward →
stay"; a larger NE response after no reward predicts switching (+0.20, 9/9; +0.13, 8/9 with movement).

**Reading for the main results.** NE's RPE grading is unchanged by a switch term (0.29 → 0.20–0.30 `post` in every set,
also with movement, licks and the tail; 8–9/9). DA's rewarded slope depends on the model (table above): in `change` it is +0.23
(12/15, p 0.04) with the switch terms and +0.37 (13/15) with switch terms and movement, +0.01 or −0.11 without them. The
statement "on rewarded trials DA shows no positive RPE slope with any baseline" holds with no covariates and with the
tail alone; it fails with the switch terms; with tail + switch terms the slope is not detected either way.

What else could explain it: on a switch the model's value of the chosen side may be wrong (a mouse that switches may
expect reward on the new side), so the true RPE is smaller than the model's; the matched and switch-back checks say at
least some of it is the model's Q, and the first-trial-only pattern fits both. Fewer licks on rewarded switch trials
carry about 60 % of the term.

![switch, part 1](figures/stage4/supp_switch_outcome.png)
![switch, traces](figures/stage4/supp_switch_traces.png)
![switch, next](figures/stage4/supp_switch_next.png)

Equivalence: every table equals the old panel's output on the capsule (largest difference 0,
`docs/dane_reorg/equiv_figplan_analyses.csv`, group `moved`); the laptop's numbers of figure plan section 15 reproduce,
except the raw percentages, which were computed outside the script and pooled trials within mouse (see I-9 in
`docs/dane_movement_plan.md`).

Choices: the panel's (≥ 5 switches and ≥ 2 per outcome per cell, so the switch terms are estimable; ≥ 15 next switches per
mouse; switch against the last responded trial). New here: the control sets use the previous responded trial's earned
reward (not R1, which counts no-response trials) and stage 6's held-out tail `tail_cue`. Alternative: lagged rewards R1–R6;
it would move the tail-like part, not the switch × reward term, which survives both controls. Checks after the
independent check (2026-12-17): Q_chosen matching in coarse bins (exact matching is not possible: within Q < 0.15 the
switch trials still sit lower), ≥ 3 matched switch trials per cell; trials since the switch counted on responded trials;
all check sets on the rows with every covariate finite (no loss in the part-1 cells).

## Summary per signal and outcome

| | holds under every baseline convention | depends on the convention |
|---|---|---|
| NE, rewarded | positive RPE slope, 9/9 mice, with every movement method | size (0.18–0.38) |
| NE, unrewarded | positive without movement terms | with movement: `post` positive (9/9), `change` not detected (0.02–0.09, n = 9) |
| DA, rewarded | pre-cue level lower before high RPE | sign: `post` negative, `change` near zero (0.01, n.s., n = 15; positive with licks) |
| DA, unrewarded | pre-cue level lower before high RPE | sign: `change` positive (15/15), `post` negative |
| DA, unrewarded, tail (stage 6, omission floor) | the negative `post` slope is the tail of earlier rewards; with the tail fitted the slope is −0.006 (n.s., n = 15) | sign not established: −0.13 to +0.09 over plausible gains; post − tail +0.172 (13/15) only at gain 1, which the fitted gain (0.56) rejects; the omission minimum follows the tail at 0.07–0.16 (sub-additive, floor-like) |
| ME | pre-cue level lower before high RPE | post-outcome slope not detected (n = 15); `change` positive only through pre-cue |
| ME, tail (stage 6) | post slope not detected with the tail fitted (+0.06, +0.06; n = 15) | post − tail +0.158 / +0.192 (13/15) only with slope-1 subtraction |

## Equivalence and old vs new defaults

`docs/dane_reorg/equiv_outcome_coding.py` compares the entry point under `LEGACY_*` settings with the old
code; results in `docs/dane_reorg/equiv_outcome_coding.csv`. The trial set, long frame and M-10 steps 1–2
always run the old code live. c1, M-7 step 2, M-8, M-9 and M-10 (d) are compared with stored outputs by
default; with `--live DIR` the script reruns them first and compares with the fresh outputs. The table in the
repo is from a `--live` run (old side: c1 74 s, M-7 124 s, M-8 161 s, M-9 1047 s, M-10 (d) 268 s; whole
script 2756 s, 46 min, 4 workers). For M-9 the live run is step 3's `main` plus step 2's two kernels the
comparison reads (`raw_bottom`, `cos_bottom_lick_nonout`) with no shifted null: step 2's full `main` took
3344 s with 14 workers, mostly a refitted null that no comparison reads.

28 of 28 comparisons pass at 1e-10 (largest difference 6.7e-14, the identity check; all others ≤ 1.3e-14),
plus 2 reference rows where the stored M-10 step-1 outputs are stale. The comparisons cover the trial set
and long frame, c1 (fits, identity, history kernels, matching, raw terciles), M-7 and M-8 fits, M-9's three
kernels and its shifted null, M-10 step 2 and step 1 matching, and M-10 (d) lag slopes, clusters and session
grid. The reference rows compare the old code with itself: the stored `fine_sessions.csv` /
`coarse_sessions.csv` were written before the S-4 v2 trial table (35 rows only in the live run; max 0.73).
The CSV notes count the rows each filter drops before a compare: M-9 drops 0 of 4344 old rows (0 sessions)
in each of the three kernels and 0 of 36 null-summary rows; the M-10 step 2 balance drops one measure that
exists in one table only (old 120 rows `bout_licks`, new 120 rows `licks_full_0_2`). This is not a rename: the
two are different lick counts (equal on 89,008 of 111,805 trials, r 0.91), and their mouse-mean balance differs
by up to 0.31 SD; old and new code give identical balance on each measure (difference 0;
`docs/dane_reorg/check_s4_balance_bout_licks.py`).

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
- RT > 0.3 s subset on both alignments (new), with the lag fits' rule (≥ 10 trials per outcome per site ×
  session, no 50-trial minimum). With the 50-trial minimum most site × sessions would drop out. It matters for n
  and power, not for which way the numbers move.
- A cue 0–0.3 s window added to the time-course windows: on every RT > 0.3 s trial it ends before the outcome.
  The 0–0.2 s window gives the same picture (DA −0.64 / −0.69 → −0.36 / −0.46).
- Figure colours: the time-course and supporting figures use `shared/style.py` (DA blue, NE vermillion, ME dark
  grey). The other figures name the signal in each panel title and colour by covariate set, kernel or matching
  series (one fixed colour each), so DA and NE are not told apart by colour there. Presentation only.
- medNAcc is left out of the long frame (regions PL, latNAcc, ME). M-9 fitted medNAcc too; adding it
  would add 2 sites and change nothing reported here.
- Decoding (supporting section): stage 4's pair set and its trial rules instead of M-11's selection. Here they
  give the same 46,398 trials, so it does not matter.
- Decoding features: the post-outcome level by default (stage 4's display convention), with the change (M-11),
  the pre-cue level alone and post + pre-cue level beside it. The alternative is M-11's change alone. It matters:
  ME's rewarded-trial gain over DA + NE is +0.047 (10/10) with change and +0.029 (7/10, n.s.) on the post level.
- Decoding score: the within-block r as the headline, the pooled R² kept in every table. The alternative is a
  new score (per-block R², a block-permutation null); not done, since section 7 of the consolidation document
  judges the within-block r adequate for a supporting panel. A drift null could lower every within-outcome score.
- Decoders unchanged from M-11: ridge α = 1 and logistic C = 1 on features z-scored on the training blocks,
  5 contiguous blocks, ≥ 30 trials per subset and ≥ 10 per class, early and late windows as features. Unlikely
  to matter for the order of the sets.
- Decoding contrasts are not corrected for the number of targets and conventions (4 × 4 per signal).
- RPE groups for Rachel's recipe: outcome first (fe60110) as the single rule (`Settings.rpe_grouping`), with the old
  RPE-only cut as `LEGACY_RPE_GROUPING`. The alternative is her stored `RPE-binned3`. It matters only for group 2 and
  3 (1,565 DA site-trials move) and the rewarded contrasts that use group 3 (6c lick rate −0.44 against −0.18, both with
  the 0.5 s running mean).
- Lick rate around events (6c; I-9): per 50 ms bin, not smoothed, the default in stages 4 and 6. The alternative is the
  earlier 0.5 s centred running mean (`LEGACY_LICK_SMOOTH`); it moves window means by ≤ 0.3 licks/s and the 6c contrasts
  by ≤ 0.015, and puts licks before the choice lick that are not there.
- Switch against stay (I-9) as a supporting control, not a primary section: it changes DA's rewarded `change` slope
  (positive once switch is in the model), so a statement about that slope needs the switch term beside it.
- Rachel's recipe on stage 4's trial set and sites, not her NWB selection. That makes it comparable with the rest of
  stage 4; against her pipeline on the 3-channel mice the traces are close but not identical.
- Omission floor: starting levels binned in quintiles within mouse × outcome with per-mouse OLS over the bin means
  (as `panel_floor.py`), with trial-pooled bins and a trial-level regression within site × session beside it
  (`floor_method_tests.csv`). The minimum's slope is 0.07–0.16 across these; I report the range, not one. The tail
  and pre-cue starts are used for the verdict because the measured level before fails its own positive control.
- Additive prediction for the tail and pre-cue starts: the slope of the level before on that start (0.79, 0.64 for
  DA), not 1. This makes the floor test easier to pass than against 1. The minimum still fails it.
- Dip window 0.7–1.2 s, level before −0.2…0 s, tail at the outcome (`tail_win`), from `panel_floor` and m12l3
  unchanged. Other windows would move the dip mean, not the minimum.
- Time-since-reward groups 4.5/8.5/21/44/600 s and ≥ 30 trials per mouse × group (summed over sites and sessions),
  from m12l3; session → site → mouse instead of m12l3's pooled site-trials (`gap_pooling`; the pooled form is kept and
  reproduces m12l3 exactly). Per site × session cells ≥ 30 trials moves the dip by ≤ 0.03 z (`gap_cells.csv`).
- Positive control by simulation (SIM A: each mouse's mean unrewarded − rewarded trace added to rewarded trials;
  SIM C clipped at the mean real minimum). Another choice would be a parametric dip shape; the empirical difference
  trace keeps the real dip's timing per mouse.
- Gain table at k = 0, 0.25, 0.5, 0.56, 0.79, 1 (raw, quarter, half, the fitted gain, the additive slope, stage 6).
  The tail's split-half reliability and the disattenuated slope are the check's scripts (stage 6's model), cited, not
  ported.
- The tail-as-covariate check is a per site × session OLS with trial fraction only (no RT, no movement). It is a check
  of stage 6's statement, not a stage 4 model. With RT or movement terms the numbers would move a little, not the sign.
