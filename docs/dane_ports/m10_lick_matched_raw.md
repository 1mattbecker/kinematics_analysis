# M-10 `lick_matched_outcome`, step 1: raw look and matching

_2026-12-08. Branch `remote/dane-m10-lick-matched`. Code: `code/dane/analysis/lick_matched_outcome.py`
(imports only `shared.*`), `code/dane/fig/fig_lick_matched_outcome.py`. Outputs and figures:
`/root/capsule/scratch/dane/m10/`._

The question is whether licking explains the RPE coding of DA, NE and ME after the outcome. This is
the version without covariates. Within each outcome, trials are matched across RPE terciles on lick
count and bout length, and the RPE slope is compared on matched and unmatched trials of the same
sessions. M-7 step 3 is the version with covariates.

Run from `code/dane`: `python -m analysis.lick_matched_outcome --traces` (about 10 min; the traces
read the session grid with 8 workers).

## Selection and n

| step | trials | sessions | mice |
|---|---|---|---|
| S-4 table, all trials | 143,839 | 296 | 15 |
| kept (responded, no auto water, not the trial after) | 132,257 | 296 | 15 |
| − `poor_model_fit` sessions (10 sessions, 8 mice) | 128,035 | 286 | 15 |
| with `RPE_earned` and all four lick measures | 128,035 | 286 | 15 |
| − flat-RPE sessions (within-outcome SD < 0.05) | 0 dropped | 286 | 15 |
| − session × outcome cells with < 20 trials | 0 dropped | 286 | 15 |
| unrewarded / rewarded | 67,837 / 60,198 | 286 / 286 | 15 / 15 |

The site rule (`select_sites_with_me`) is applied per signal:
- **FIP sites:** every session that has the channel counts. 38 sites in 15 mice: PL 12 sites in 10 mice,
  latNAcc 24 in 15, medNAcc 2 in 2. Dropped: 809487 PL(R), 809491 latNAcc(L).
- **ME_bottom:** a site of its own, counting sessions with usable bottom-camera ME. 15 sites in 15 mice.

After the `poor_model_fit` drop, the sessions per region are PL 128, latNAcc 286, medNAcc 61 and ME 251
(unrewarded); 2 fewer in rewarded (see matching). medNAcc has 2 mice: it is shown, not interpreted.

## (a) Raw: lick measures by RPE tercile within outcome

`m10_a_raw_licks_by_rpe.png` shows pooled distributions (top) and per-mouse means (bottom). RPE bins are
terciles of `RPE_earned` within session × outcome, by rank.

**Licking falls as RPE rises, in both outcomes and in nearly every mouse.** Within an outcome, higher RPE
means lower Q_chosen, so mice lick more when they expected reward. Spearman ρ is computed per session,
then averaged per mouse; n = 15 mice:

| outcome | licks_0_2s | licks_to_next_cue | bout_licks | bout_duration |
|---|---|---|---|---|
| unrewarded | −0.17 (1/15 > 0) | −0.16 (1/15) | −0.17 (0/15) | −0.12 (1/15) |
| rewarded | −0.11 (1/15) | −0.11 (0/15) | −0.10 (1/15) | −0.08 (2/15) |

All p ≤ 1e-4 (Wilcoxon over mice). Mouse means from the low to the high bin:
- unrewarded licks_0_2s: 3.1 → 2.6
- rewarded licks_0_2s: 10.1 → 9.2

Rewarded high-RPE trials also have a tail of short bouts (1–5 licks) that the other bins lack: the mouse
did not expect water and licks little after it arrives.

_Alternative:_ the lick difference could come from engagement or satiety drifting with Q across the
session, not from expectation on that trial.

## (b) Matching

**Method.** Coarsened exact matching per session × outcome, on two variables:
- `licks_0_2s`: the exact count, top-coded at 14.
- `bout_duration`: single-lick bouts get their own bin; the rest are cut into 0.25 s bins up to 3 s, then
  one bin for > 3 s.

A stratum is kept if all three RPE bins have a trial in it. Within it, weights `w = p_s · n_b / n_sb`
give every bin the stratum distribution of the matched pool. A cell is usable if every bin keeps at
least 5 matched trials.

**Coarse version** (sensitivity check): counts in pairs, duration bins of 0.5–1 s.

**Survival.** Trials are kept by matching in every cell, at these rates:

| outcome | RPE low | mid | high | per-mouse range of fractions |
|---|---|---|---|---|
| unrewarded | 19,429 / 22,711 (86%) | 19,589 / 22,611 (87%) | 19,622 / 22,515 (87%) | 0.79–0.92 |
| rewarded | 14,635 / 20,163 (73%) | 14,456 / 20,066 (72%) | 12,794 / 19,969 (64%) | 0.50–0.82 |

- Usable cells: unrewarded 286/286 sessions; rewarded 284/286 (one session each in 816212 and 818586
  fails the ≥ 5 per bin rule).
- Per-mouse counts are in `fine_survival.csv`. The lowest is 816214, rewarded high bin: 190 of 345
  trials.
- Rewarded high-RPE trials are lost most, because they are the few-lick tail.

**Balance.** The table gives the high − low bin difference in cell SDs, mean over mice [min, max];
`m10_b_balance.png`:

| outcome | measure | before | after (fine) | after (coarse) |
|---|---|---|---|---|
| unrewarded | licks_0_2s | −0.33 [−0.68, 0.08] | 0.00 | −0.07 |
| | bout_licks | −0.31 | −0.00 [−0.01, 0.01] | −0.07 |
| | bout_duration | −0.21 | +0.02 [0.00, 0.05] | −0.02 |
| | licks_to_next_cue (not matched on) | −0.26 | −0.03 [−0.15, +0.16] | −0.08 |
| rewarded | licks_0_2s | −0.32 [−0.86, −0.08] | +0.00 | −0.00 |
| | bout_licks | −0.24 | +0.01 | −0.00 |
| | bout_duration | −0.19 | +0.01 | +0.01 |
| | licks_to_next_cue (not matched on) | −0.23 | −0.05 [−0.19, +0.02] | −0.06 |
| both | RPE high − low (raw) | unrewarded 0.55, rewarded 0.62 | 0.54, 0.60 | same |

Matching removes the lick difference and keeps the RPE contrast. Licks after 2 s
(`licks_to_next_cue`) remain only partly balanced in a few mice.

## (c) RPE slopes on matched vs unmatched trials

The responses are `_bs` windows. Slopes are OLS on `RPE_earned` per site × session × outcome, weighted on
matched trials. They are averaged session → site → mouse; Wilcoxon over mice. Unmatched slopes use all
trials of the same usable cells. Figures: `m10_c_rpe_slope.png`, `m10_c_high_minus_low.png` (same
pattern) and `m10_c_rpe_slope_coarse.png`.

Each cell gives the mouse mean, mice with a positive value, and p.

| outcome | signal | window | unmatched | lick-matched | matched − unmatched |
|---|---|---|---|---|---|
| unrewarded | **NE** PL (10 mice, 12 sites, 128 ses) | early 0–0.5 | +0.12, 9/10, p .04 | +0.18, 10/10, p .002 | +0.06, 8/10 |
| | | late 0.5–2 | +0.23, 9/10, p .006 | +0.29, 10/10, p .002 | +0.05, 7/10 |
| | | full 0–2 | +0.20, 9/10, p .01 | +0.26, 10/10, p .002 | +0.06, 8/10 |
| | | Rachel 0.33–1 | +0.13, 9/10, p .05 | +0.21, 9/10, p .004 | +0.08, 10/10 |
| | | data A | +0.24, 9/10, p .006 | +0.28, 10/10, p .002 | +0.04, 8/10 |
| | **DA** latNAcc (15 mice, 24 sites, 286 ses) | early | −0.20, 3/15, p .007 | −0.02, 7/15, n.s. | +0.18, 14/15 |
| | | late | +0.48, 15/15 | +0.46, 15/15 | −0.02, 4/15 |
| | | full | +0.31, 15/15 | +0.34, 15/15 | +0.03, 11/15 |
| | | Rachel 0.33–1 | +0.38, 15/15 | +0.42, 15/15 | +0.04, 11/15 |
| | | data A | +0.34, 15/15 | +0.38, 15/15 | +0.05, 12/15 |
| | **ME** bottom (15 mice, 251 ses) | early | +0.08, 9/15, n.s. | +0.25, 14/15, p 2e-4 | +0.17, 15/15 |
| | | late | +0.26, 14/15 | +0.36, 14/15 | +0.10, 12/15 |
| | | full | +0.22, 13/15 | +0.34, 14/15 | +0.12, 14/15 |
| rewarded | **NE** PL | early | +0.23, 8/10, p .01 | +0.32, 10/10, p .002 | +0.09, 9/10 |
| | | late | +0.42, 10/10 | +0.56, 10/10 | +0.14, 9/10 |
| | | full | +0.37, 10/10 | +0.50, 10/10 | +0.12, 9/10 |
| | | Rachel 0.33–1 | +0.31, 10/10 | +0.48, 10/10 | +0.16, 10/10 |
| | **DA** latNAcc (284 ses) | early | −0.23, 4/15, p .02 | +0.05, 10/15, n.s. | +0.29, 15/15 |
| | | late | +0.10, 8/15, n.s. | +0.25, 11/15, p .01 | +0.16, 12/15 |
| | | full | +0.01, 8/15, n.s. | +0.20, 11/15, p .02 | +0.19, 14/15 |
| | | Rachel 0.33–1 | +0.10, 9/15, n.s. | +0.49, 12/15, p .004 | +0.39, 15/15 |
| | | data A | +0.06, 9/15, n.s. | +0.43, 12/15, p .007 | +0.36, 15/15 |
| | **ME** bottom (249 ses) | full | +0.15, 12/15, p .02 | +0.35, 15/15, p 6e-5 | +0.21, 15/15 |

For NE (10 mice) the smallest possible Wilcoxon p is 0.002, and all cells at 10/10 reach it. medNAcc
(2 mice) is in `fine_summary.csv`, with no interpretation.

**Result: matching on licks does not remove any RPE slope. It makes most of them larger.** Licking falls
with RPE, and the responses rise with licking (S-4 step 2: NE with licks on unrewarded trials). Licking
therefore works *against* the positive RPE slopes, and balancing it uncovers more of them. This holds for:
- NE in both outcomes, in every window.
- DA on unrewarded trials from 0.33 s on.
- ME in both outcomes, which is notable: ME keeps a positive RPE slope at equal lick count and bout
  length. The movement that goes with RPE is not the licking.

Two signs change:
- DA's **negative** early-window (0–0.5 s) slope, in both outcomes, goes to ~0 with matching. That early
  negative term is lick-related.
- DA's slope on **rewarded** trials, n.s. unmatched (as M-7 found), becomes positive after matching:
  - full: +0.20, 11/15
  - Rachel 0.33–1: +0.49, 12/15
  - data A: +0.43, 12/15

The coarse matching gives the same picture (`coarse_summary.csv`). Examples:
- NE unrewarded, full: +0.26 (10/10)
- DA rewarded, Rachel window: +0.50 (12/15)
- DA unrewarded, early: −0.06 (7/15)

**Weighting null.** I shuffled the lick measures (as rows) within session × outcome, ran the same
matching, and repeated this 3 times. The matched − unmatched change is +0.00 to +0.03 for every signal and
window (`fine_null_shuffled_licks_summary.csv`), against observed changes of +0.04 to +0.39. Weighting
alone does not cause the increase.

**Comparison with M-7.** M-7 found NE's unrewarded RPE term goes to ~0 with ME as a covariate. That is
consistent with this result, not contradicted by it:
- Here ME itself has a positive RPE slope at matched licks.
- Matching on licks leaves the ME difference between RPE bins in place.

Whether the NE term is ME-driven is the covariate question of M-7 step 3 (or ME-matching here).

_Alternatives:_
- **Atypical matched trials.** Matching on a consequence of expectation keeps some high-Q trials with few
  licks (disengaged?) and low-Q trials with many licks. The matched contrast could carry their own
  differences (engagement, posture) and not "RPE at equal licking".
- **Unmatched licks after 2 s.** Licks after 2 s are not matched, which matters for the late and data-A
  windows (residual ±0.15 SD in a few mice).
- **Lick timing.** Lick timing within the bout (rate, ILI) is not matched.
- **DA rewarded slopes and pre-cue state.** The rewarded DA slopes appear only after matching. A
  pre-cue/cue-period DA difference by Q (visible before the outcome in the traces) could leak into the
  `_bs` windows differently in matched and unmatched sets.

## (d) Time-resolved matched traces

`m10_d_traces_matched.png` shows DA, NE, medNAcc DA and ME around the outcome by RPE tercile, plus lick
rate:
- Solid lines: matched (weighted) trials, mean ± SEM over mice.
- Dotted lines: the unmatched mean.
- Signals are z (ME on floor_sd), not baseline-subtracted.
- Unrewarded top row, rewarded bottom row. Lick rate in 0.1 s bins, cut at the next go cue.

What the traces show:
- After matching, lick rate overlaps exactly across bins, in both outcomes.
- **NE (rewarded):** the bins separate from ~0.5 s and stay apart to 3 s, high RPE above.
- **NE (unrewarded):** smaller separation, after ~1 s.
- **ME:** high-RPE ME stays above from ~1 s in both outcomes, even with lick rate identical.
- **DA:** bins differ already before the outcome. Low-RPE (high-Q) trials sit higher from −1 s, carried
  over from the cue and choice period. After the outcome the low bin's peak is higher on unrewarded
  trials (the dip is relative).

The per-trial window values subtract the pre-cue baseline, not this pre-outcome level.

_Alternative:_ the pre-outcome DA offset by RPE bin may be a Q-related cue/choice response rather than
outcome coding. A baseline taken just before the outcome (`baseline_preoutcome`) would separate the two.

## Open

- **ME-matching.** Match on ME after the outcome (alone and with licks) as the covariate-free counterpart
  of M-7's ME covariate. This is the next obvious step, given that ME keeps its RPE slope at matched
  licks.
- **Pre-outcome baseline.** Repeat (c) with `baseline_preoutcome` subtraction, to separate the pre-outcome
  DA offset from outcome coding.
- **Unmatched lick timing.** Licks after 2 s and lick timing are not matched. Options: a third matching
  variable (`licks_to_next_cue`) or nearest-neighbour matching on all four measures.
- **Time-resolved slopes.** RPE slope at every lag on matched trials, with a lick-rate difference trace;
  only mean traces are made here.
- **Site rule with ME.** FIP signals use the site rule where every session counts. The sessions with
  usable ME (M-7's section-6 variant) were not run separately.

## Choices I made

- **RPE bins:** terciles of `RPE_earned` by rank within session × outcome, not Rachel's `RPE-binned3`.
  The alternative is fixed edges across sessions, which mix sessions with different RPE ranges. It
  likely does not matter much: slopes on continuous RPE agree with the tercile differences.
- **Matching variables:** `licks_0_2s` + `bout_duration` (CEM).
  - `bout_licks` and `licks_to_next_cue` are only checked for balance.
  - Alternative: all four, or nearest neighbour (Mahalanobis).
  - `bout_licks` balances anyway; `licks_to_next_cue` keeps ±0.15 SD in a few mice, which could matter
    for the late windows.
- **Coarsening:** exact count (top-coded at 14) and 0.25 s duration bins.
  - The coarse scheme (counts in pairs, 0.5–1 s bins) gives the same result, so this does not matter.
- **CEM weights, not subsampling to equal counts:** deterministic, and uses all matched trials. The
  shuffle null shows weighting alone shifts slopes by ≤ 0.03.
- **Usable cell:** ≥ 20 trials before matching and ≥ 5 matched trials per bin. Only 2 rewarded cells
  fail, so this does not matter.
- **Slope model:** plain OLS on RPE, with no RT or trial-position nuisance terms (M-7 uses both).
  - Reason: keep this free of covariates and keep matched and unmatched comparable.
  - Unmatched values are close to M-7's but not identical, which could matter for direct comparison
    with M-7's numbers.
- **Unmatched comparison set:** all trials of the same usable cells, not the full M-7 trial set.
- **Site rule:** FIP sites count every session with the channel (`need_me=False`). ME_bottom is its own
  site, on sessions with usable ME. Alternative: restrict FIP to sessions with ME, which would cut
  latNAcc to ~250 sessions; likely minor.
- **`poor_model_fit`:** read from the asset's `df_sess_*.csv` (any row flagged), as in M-7, and dropped.
- **Traces:** z-scored signals, not baseline-subtracted; lick rate in 0.1 s bins, cut at the next go cue.
  Baseline subtraction would remove the pre-outcome DA offset visually.
- **Null:** 3 shuffles only. That is enough to show the null change is an order of magnitude smaller
  than observed, but it is not a formal p-value.
