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
3. **DA's sign depends on the convention.** Its pre-cue level falls with RPE (−0.51, 0/15 mice positive); its post
   level falls less (unrewarded −0.21, 1/15), so `change` is positive (+0.30, 15/15). With stage 6's outcome tail
   removed from the post level, the unrewarded slope is positive (+0.17, 13/15). DA's outcome response is not a
   movement response: the between-trial kernel under-predicts it by +0.44 z (15/15) (sections 3 and 4).
4. **The slope does not start before the outcome** for DA (not detected on RT > 0.3 s trials, n = 15) or for NE on
   rewarded trials (+0.39 on all trials, +0.01 on RT > 0.3 s). ME's partly does. ME's post-outcome slope is not
   detected (n = 15); with the tail removed it is +0.16 (stage 6) (sections 2 and 5).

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
  held-out outcome tail removed from both levels (stage 6, section 5(c)), ME's post slope is +0.16 unrewarded
  (13/15) and +0.19 rewarded (13/15): the raw post level hides an RPE slope under the tail of earlier rewards.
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
- **Stage 6 explains the negative `post` slope.** DA's post-outcome level carries the tail of earlier rewards,
  which is larger when Q is high and RPE low. Once the held-out tail is removed (stage 6, section 5(c)), the
  within-outcome RPE slope of the post level is positive on unrewarded trials (+0.172, 13/15, p 0.001) and the
  change slope is +0.201 (13/15). On rewarded trials post − tail is −0.14 (5/15, p 0.30): not detected, n = 15.
  Stage 6 fits on its 110,461 covariate rows, so its values differ from this table by up to 0.033.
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

## Summary per signal and outcome

| | holds under every baseline convention | depends on the convention |
|---|---|---|
| NE, rewarded | positive RPE slope, 9/9 mice, with every movement method | size (0.18–0.38) |
| NE, unrewarded | positive without movement terms | with movement: `post` positive (9/9), `change` not detected (0.02–0.09, n = 9) |
| DA, rewarded | pre-cue level lower before high RPE | sign: `post` negative, `change` near zero (0.01, n.s., n = 15; positive with licks) |
| DA, unrewarded | pre-cue level lower before high RPE | sign: `change` positive (15/15), `post` negative |
| DA, unrewarded, post − tail (stage 6) | positive (+0.172, 13/15): the negative `post` slope is the tail of earlier rewards | rewarded: post − tail −0.14, not detected (n = 15) |
| ME | pre-cue level lower before high RPE | post-outcome slope not detected (n = 15); `change` positive only through pre-cue |
| ME, post − tail (stage 6) | positive (+0.158 unrewarded, +0.192 rewarded; 13/15 each) | stage 4's raw post slope: not detected (n = 15) |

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
