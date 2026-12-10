# M-10 `lick_matched_outcome`, step 2: ME matching, licks to the next cue, pre-outcome baseline

_2026-12-09. Branch `remote/dane-m10-step2`. Code: `code/dane/analysis/lick_matched_outcome_step2.py`
(imports step 1's `analysis.lick_matched_outcome` and `shared.*`), `code/dane/fig/fig_lick_matched_outcome_step2.py`.
Outputs and figures: `/root/capsule/scratch/dane/m10/step2/`. S-4 table read-only from
`/root/capsule/scratch/dane/s4/trial_table/`._

**Table version.** Sections (a)–(c) were run on **S-4 version 1** (no lick refractory filter): a rerun on
`trial_table_v1/` reproduces `summary.csv` exactly (largest difference 0.000). The default
`trial_table/` is now version 2 (40 ms lick refractory filter, per-window lick counts). The rerun on v2
(`/root/capsule/scratch/dane/m10/step2/rerun_v2/`, v1 rerun in `rerun_v1/`) is summarised in
"(c) on S-4 version 2" below; section (d) runs on v2.

Run from `code/dane`: `python -m analysis.lick_matched_outcome_step2 [--table-dir DIR]` (~1.5 min).

Approved steps (Matt, 2026-12-09): (1) match on post-outcome bottom-camera ME, alone and with the lick
measures; (2) slopes with the pre-outcome baseline next to the pre-cue one; (3) `licks_to_next_cue` in
the lick matching.

## Selection and n

All matching variants run on the same trials: sessions with usable bottom-camera ME. The site rule now
counts only those sessions for every site (`need_me=True`, M-7's section-6 variant), so FIP and ME sites
use the same sessions.

| step | trials | sessions | mice |
|---|---|---|---|
| S-4 table, sessions with usable ME | 125,439 | 258 | 15 |
| kept (responded, no auto water, not after auto water) | 115,123 | 258 | 15 |
| − `poor_model_fit` (7 sessions, 6 mice) | 112,106 | 251 | 15 |
| with RPE and lick measures; flat-RPE sessions; cells < 20 trials | 0 dropped | 251 | 15 |
| − trials without ME window values (last trial etc., 193 sessions) | 111,805 (−301) | 251 | 15 |
| unrewarded / rewarded | 59,181 / 52,624 | 251 / 251 | 15 / 15 |

Sites (≥ 5 sessions with ME): 51 in 15 mice. PL 10 sites in **9 mice** (step 1: 12 in 10; 815334's two PL
sites have 4 ME sessions each and drop, as do 809487 PL(R) and 809491 latNAcc(L)); latNAcc 24 in 15;
medNAcc 2 in 2 (not interpreted); ME 15 in 15. Sessions: PL 105, latNAcc 251, ME 251 (unrewarded, `me`
variant). The smallest Wilcoxon p with 9 mice is 0.0039.

## (a) Raw: ME by RPE tercile, and ME vs licks

`m10s2_a_raw_me_by_rpe.png`. ME_bottom raw level (floor_sd), terciles of RPE within session × outcome,
session → mouse. Spearman ρ with RPE per session, mouse mean, n = 15:

| outcome | pre-cue −1–0 | pre-outcome −0.2–0 | 0–0.5 | 0.5–2 | 0–2 |
|---|---|---|---|---|---|
| unrewarded | −0.16 (0/15 > 0, p 6e-5) | +0.10 (13/15, p .003) | −0.06 (2/15, p .01) | +0.02 (8/15, n.s.) | −0.01 (7/15, n.s.) |
| rewarded | −0.14 (0/15, p 6e-5) | +0.17 (15/15, p 6e-5) | +0.07 (12/15, p .004) | +0.09 (14/15, p 6e-4) | +0.10 (14/15, p 4e-4) |

- **Post-outcome ME level barely depends on RPE** (unrewarded: none in 0–2 s; rewarded: small, +0.1 SD
  high − low). The positive ME "RPE slope" of step 1 (`_bs` windows) comes mostly from the **pre-cue
  baseline, which falls with RPE** (mice move more before the cue on high-Q trials) — subtracting it turns
  a flat post-outcome level into a positive slope.
- **Pre-outcome ME rises with RPE** in both outcomes (more movement just before the choice lick on low-Q
  trials).
- _Alternative:_ pre-cue ME and Q may both drift over the session (engagement), so the pre-cue relation
  need not be trial-by-trial expectation.

`m10s2_a2_me_vs_licks.png`. ME and licking go together strongly: ME 0–2 s rises monotonically with
`licks_0_2s` in every mouse (unrewarded ρ +0.48, rewarded +0.33, 15/15 and 14/15). Bout duration likewise
(+0.43 / +0.29). Licks after 2 s are unrelated to ME in 0–2 s (ρ ≈ 0). Since licking falls with RPE
(step 1) while post-outcome ME does not, **ME at a given lick count rises with RPE**: lick matching moves
the ME difference from +0.03 to +0.15 SD (unrewarded) and +0.12 to +0.29 SD (rewarded) (table below).
_Alternative:_ the bottom camera sees the tongue/jaw, so part of "ME" is licking; what is left at equal
lick count could be lick vigour (amplitude) rather than other body movement.

## (b) Matching

CEM per session × outcome, weights as in step 1 (`w = p_s · n_b / n_sb`, cell usable if every bin keeps
≥ 5 matched trials). Variants:

| variant | strata |
|---|---|
| `lick` | step 1: `licks_0_2s` exact (cap 14) × `bout_duration` 0.25 s bins |
| `lick3` | `lick` × licks after 2 s (`licks_to_next_cue − licks_0_2s`: 0, 1, 2, 3–4, 5–7, 8–12, ≥ 13) |
| `me` | ME_bottom 0–0.5 s quintile × 0.5–2 s quintile (within session × outcome) |
| `lick3_me` | step 1's coarse licks (pairs; 0.5–1 s bout bins) × licks after 2 s × ME 0–0.5 tercile × 0.5–2 tercile |

Matching on ME 0–2 s alone left the 0–0.5 s difference in place, hence the two ME windows. The fine lick
scheme × ME keeps too few rewarded trials (6% with `lick3`), hence the coarse lick scheme in `lick3_me`.

**Survival** (trials kept in usable cells; `survival.csv` per mouse and bin, `cells.csv`):

| variant | unrewarded low / mid / high | per-mouse range | rewarded low / mid / high | per-mouse range | usable sessions unr / rew |
|---|---|---|---|---|---|
| `lick` | 86 / 87 / 87% | 0.82–0.91 | 72 / 72 / 64% | 0.57–0.78 | 251 / 249 |
| `lick3` | 70 / 72 / 73% | 0.53–0.83 | 41 / 41 / 37% | 0.13–0.65 | 250 / 228 |
| `me` | 89 / 89 / 89% | 0.82–0.93 | 84 / 84 / 83% | 0.74–0.89 | 251 / 251 |
| `lick3_me` | 57 / 57 / 56% | 0.31–0.73 | 18 / 19 / 17% | **0.02**–0.44 | 240 / 174 |

Rewarded `lick3_me` is thin: 174 sessions, and 808057 keeps 42 of ~2,400 trials (rewarded PL: 67
sessions). Treat rewarded `lick3_me` as indicative only.

**Balance** (`m10s2_b_balance_survival.png`, `balance.csv`): high − low bin in cell SDs, mean over mice,
before → after.

| outcome | measure | before | `lick` | `lick3` | `me` | `lick3_me` |
|---|---|---|---|---|---|---|
| unrewarded | licks_0_2s | −0.33 | 0.00 | 0.00 | −0.29 | −0.07 |
| | licks_to_next_cue | −0.26 | −0.03 | 0.00 | −0.24 | −0.04 |
| | bout_duration | −0.21 | +0.02 | +0.03 | −0.18 | −0.02 |
| | ME 0–0.5 | −0.14 | +0.08 | +0.07 | −0.01 | +0.01 |
| | ME 0.5–2 | +0.07 | +0.15 | +0.11 | +0.04 | +0.05 |
| | ME pre-cue (not matched) | −0.26 | −0.29 | −0.30 | −0.26 | −0.31 |
| | ME pre-outcome (not matched) | +0.23 | +0.14 | +0.14 | +0.18 | +0.17 |
| rewarded | licks_0_2s | −0.31 | 0.00 | 0.00 | −0.29 | −0.02 |
| | licks_to_next_cue | −0.23 | −0.05 | −0.01 | −0.20 | −0.04 |
| | ME 0–0.5 | +0.08 | +0.22 | +0.18 | −0.05 | +0.03 |
| | ME 0.5–2 | +0.10 | +0.27 | +0.24 | −0.06 | +0.05 |
| | ME pre-cue (not matched) | −0.19 | −0.23 | −0.25 | −0.21 | −0.30 |
| | ME pre-outcome (not matched) | +0.40 | +0.34 | +0.30 | +0.34 | +0.30 |
| both | RPE high − low (raw) | 0.55 / 0.61 | 0.54 / 0.60 | 0.54 / 0.60 | 0.54 / 0.60 | 0.54 / 0.58 |

- Each variant balances what it matches; RPE contrast is kept.
- **ME matching does not balance licks** (−0.3 SD left) and lick matching unbalances ME (+0.15–0.29 SD);
  only `lick3_me` balances both (residuals ≤ 0.07 SD).
- No variant touches the **pre-cue and pre-outcome ME** differences (−0.2 to −0.3 / +0.15 to +0.4 SD).
  These matter for (c): they enter the `_bs` and `bo` responses.

## (c) RPE slopes, pre-cue vs pre-outcome baseline

OLS slope of the response on `RPE_earned` per site × session × outcome (weighted on matched trials),
session → site → mouse, Wilcoxon over mice. "Unmatched" = all trials of the usable cells (the `me`
variant's cells, ~all). Three baselines: `bs` (minus pre-cue −1–0 s, S-4 standard), `bo` (minus
`baseline_preoutcome`, −0.2–0 s from the outcome), raw (CSV only). A "pre-outcome" row gives the slope of
the pre-outcome level itself (minus pre-cue), so `slope(bo) = slope(bs) − slope(pre-outcome)`.
Figures: `m10s2_c_rpe_slope_bs.png`, `m10s2_c_rpe_slope_bo.png`; all numbers in `summary.csv`.

Cell = mouse mean, mice > 0, p.

### Pre-cue baseline (`_bs`)

| outcome | signal | window | unmatched | `lick` | `lick3` | `me` | `lick3_me` |
|---|---|---|---|---|---|---|---|
| unrewarded | **NE** PL (9 mice, 10 sites, 105 ses) | early 0–0.5 | +0.14, 9/9, .004 | +0.19, 9/9 | +0.21, 9/9 | +0.16, 9/9 | +0.21, 9/9 |
| | | late 0.5–2 | +0.27, 9/9 | +0.30, 9/9 | +0.30, 9/9 | +0.25, 9/9 | +0.26, 9/9 |
| | | full 0–2 | +0.23, 9/9 | +0.27, 9/9 | +0.28, 9/9 | +0.23, 9/9 | +0.25, 9/9 |
| | | Rachel 0.33–1 | +0.17, 9/9 | +0.22, 9/9 | +0.24, 9/9 | +0.18, 8/9, .008 | +0.22, 9/9 |
| | | pre-outcome | +0.42, 8/9, .008 | +0.35 | +0.41 | +0.40 | +0.42, 9/9 |
| | **DA** latNAcc (15 mice, 24 sites, 251 ses) | early | −0.18, 4/15, .02 | −0.01 n.s. | +0.01 n.s. | −0.11, 6/15, n.s. | −0.01 n.s. |
| | | late | +0.46, 15/15 | +0.45 | +0.44 | +0.46 | +0.47 |
| | | full | +0.30, 15/15 | +0.33 | +0.34 | +0.31 | +0.35 |
| | | Rachel | +0.38, 15/15 | +0.42 | +0.42 | +0.39 | +0.43 |
| | | pre-outcome | +0.30, 13/15, .002 | +0.19, .03 | +0.19, .03 | +0.27, .003 | +0.26, .001 |
| | **ME** bottom (15 mice, 251 ses) | early | +0.08, 9/15, n.s. | +0.25, 14/15 | +0.26 | +0.18, 13/15, 6e-4 | +0.22 |
| | | full | +0.22, 13/15, .002 | +0.34 | +0.32 | +0.23, 14/15 | +0.27, 15/15 |
| rewarded | **NE** PL (9 mice, 105 ses; `lick3_me` 67) | early | +0.24, 7/9, .02 | +0.33, 9/9 | +0.25, 8/9, n.s. | +0.26, 9/9, .004 | +0.26, 8/9, .02 |
| | | late | +0.43, 9/9 | +0.56, 9/9 | +0.49, 8/9 | +0.40, 9/9 | +0.32, 7/9, .055 |
| | | full | +0.39, 9/9 | +0.50, 9/9 | +0.43, 8/9 | +0.36, 9/9 | +0.30, 7/9, .03 |
| | | Rachel | +0.34, 9/9 | +0.50, 9/9 | +0.40, 8/9 | +0.33, 9/9 | +0.27, 7/9, .055 |
| | | pre-outcome | +0.58, 9/9 | +0.55 | +0.43 | +0.61 | +0.43 |
| | **DA** latNAcc | early | −0.24, 5/15, .03 | +0.06 n.s. | +0.04 n.s. | −0.24, 3/15, .008 | −0.11 n.s. |
| | | full | +0.01 n.s. | +0.20, 11/15, .02 | +0.16, .08 | +0.03 n.s. | +0.08 n.s. |
| | | Rachel | +0.09 n.s. | +0.48, 12/15, .004 | +0.43, .01 | +0.10 n.s. | +0.29, 12/15, .04 |
| | | pre-outcome | +0.54, 14/15 | +0.49 | +0.44 | +0.52 | +0.48 |
| | **ME** bottom | full | +0.15, 12/15, .02 | +0.35, 14/15 | +0.35 | +0.10, 11/15, .055 | +0.24, 15/15 |

**Result 1 — NE's RPE slope survives ME matching.** On unrewarded trials NE's slope is unchanged by
matching on post-outcome ME (full +0.23 → +0.23, 9/9) and by matching on ME and licks together (+0.25,
9/9), in every window. On rewarded trials it survives ME matching (+0.36, 9/9) and is somewhat smaller
with ME + licks (+0.30, 7/9, p .03; 67 sessions, 18% of trials). The ME-matched − unmatched change is
≤ 0.04 for NE in every window (`summary.csv`, `slope_change`). Unlike M-7's ME covariate (which removed
NE's unrewarded term), matching does not remove it.
_Alternative:_ matching balances post-outcome ME *level* in two windows; ME timing within the window,
and the pre-outcome/pre-cue ME differences, stay unbalanced (balance table), and the covariate in M-7
used lagged ME over more time points — the two answers can differ for that reason, not only because one
is a model.

**Result 2 — `licks_to_next_cue` changes little.** `lick3` ≈ `lick` for NE and DA (differences ≤ 0.07,
except rewarded NE late/full where `lick3` is 0.07 smaller, still 8/9). Rewarded trials lose 60% to it.
_Alternative:_ the after-2 s licks hardly correlate with the 0–2 s responses, so balancing them could
not matter much for windows ending at 2 s (late and data-A windows extend to ≤ 2 s too).

**Result 3 — DA.** ME matching alone reproduces the unmatched DA pattern (early negative, rewarded
n.s.), so step 1's DA changes are lick-related, not ME-related: the early negative term goes only when
licks are matched (any lick variant), and the rewarded positive slope (Rachel window +0.48 lick-matched)
is smaller with ME added (+0.29, 12/15, p .04; thin). Null check: shuffled-variable matching shifts
rewarded DA in `lick3_me` by up to +0.09 (+0.17 in the pre-outcome row), so the rewarded `lick3_me` DA
values are within noise of weighting alone. For `me` the null shift is ≤ 0.04 everywhere.

**Result 4 — ME's own slope.** Matching ME on ME leaves a positive `_bs` ME slope (+0.23 unrewarded, 14/15):
that slope lives in the pre-cue baseline, not in the post-outcome level (raw level slope with `me` match:
+0.02 / −0.04). Matched for licks, raw post-outcome ME does rise with RPE (rewarded full +0.17, 15/15).

### Pre-outcome baseline (`bo`)

| outcome | signal | window | unmatched | `lick` | `lick3` | `me` | `lick3_me` |
|---|---|---|---|---|---|---|---|
| unrewarded | **NE** PL | early | −0.28, 1/9, .01 | −0.17 n.s. | −0.20 n.s. | −0.24, .055 | −0.21 n.s. |
| | | late | −0.15 n.s. | −0.05 n.s. | −0.11 n.s. | −0.15 n.s. | −0.16 n.s. |
| | | full | −0.18, 3/9, n.s. | −0.08 n.s. | −0.13 n.s. | −0.17 n.s. | −0.17 n.s. |
| | | Rachel | −0.25, 1/9, .03 | −0.13 n.s. | −0.17 n.s. | −0.23 n.s. | −0.20 n.s. |
| | **DA** latNAcc | early | −0.48, 2/15, 6e-4 | −0.20, .08 | −0.17 n.s. | −0.38, .002 | −0.27, .03 |
| | | late | +0.16, 10/15, n.s. | +0.25, 12/15, .02 | +0.26, .03 | +0.19, .07 | +0.21, .02 |
| | | full | +0.00 n.s. | +0.14 n.s. | +0.15 n.s. | +0.05 n.s. | +0.09 n.s. |
| | | Rachel | +0.08 n.s. | +0.22, 12/15, .04 | +0.23, .02 | +0.12, .10 | +0.17 n.s. |
| | **ME** | full | −0.23, 2/15, .02 | −0.06 n.s. | −0.10 n.s. | −0.18, .06 | −0.18 n.s. |
| rewarded | **NE** PL | early | −0.34, 0/9, .004 | −0.22, .02 | −0.18 n.s. | −0.35, .004 | −0.17 n.s. |
| | | late | −0.15 n.s. | +0.01 n.s. | +0.06 n.s. | −0.22, .03 | −0.11 n.s. |
| | | full | −0.19, .10 | −0.04 n.s. | −0.00 n.s. | −0.25, 1/9, .008 | −0.13 n.s. |
| | | Rachel | −0.24 n.s. | −0.05 n.s. | −0.04 n.s. | −0.28, .055 | −0.16 n.s. |
| | **DA** latNAcc | early | −0.78, 2/15, 3e-4 | −0.43, .03 | −0.40, .02 | −0.76, 3e-4 | −0.59, .004 |
| | | full | −0.53, 1/15, 2e-4 | −0.29, .008 | −0.28, .03 | −0.49, 2e-4 | −0.40, .007 |
| | | Rachel | −0.45, 3/15, .004 | −0.01 n.s. | −0.00 n.s. | −0.42, .007 | −0.18 n.s. |
| | **ME** | full | −0.42, 1/15, 1e-4 | −0.23, .002 | −0.21, .005 | −0.44, 6e-5 | −0.34, .001 |

**Result 5 — with the pre-outcome baseline, NE's positive RPE slope is gone (and turns negative).** The
pre-outcome level (−0.2–0 s, minus pre-cue) already has a larger RPE slope than any post-outcome window:
NE +0.42 (unrewarded) / +0.58 (rewarded), DA +0.30 / +0.54, ME +0.44 / +0.56. So within outcome, the
NE difference between RPE bins is present before the outcome and does not grow after it. DA keeps a
positive late-window slope on unrewarded trials (+0.16, n.s. unmatched; +0.25, 12/15, p .02 lick-matched);
everything else is ≤ 0.

Within an outcome, RPE = outcome − Q_chosen, so the within-outcome RPE slope is a −Q_chosen slope. A
difference that exists before the outcome is a Q (expectation) signal or the movement/arousal that goes
with low Q, not a prediction error.

_Alternatives:_
- **The −0.2–0 s window is not a baseline for NE or ME.** In the step-1 traces (`../m10_d_traces_matched.png`)
  NE and ME start rising ~0.4 s before the outcome (the choice lick), so −0.2–0 s sits on the rising
  flank. An earlier rise on high-RPE trials (slower/longer pre-choice movement on low-Q trials; pre-outcome
  ME is +0.2–0.4 SD higher in the high bin and no variant balances it) would give a pre-outcome difference
  that is timing, not level, and subtracting it over-corrects. A baseline before the choice movement
  (e.g. −0.6 to −0.4 s from the outcome, or go cue → choice) would separate these; it is not in the S-4
  table.
- For DA, flat before −0.3 s, the pre-outcome difference is mostly the pre-cue/cue-period offset seen in
  step 1 (raw pre-outcome DA slope −0.20 unrewarded), so `bo` is reasonable for DA's early window but
  still sits on the start of the rise.

### (c) on S-4 version 2

Rerun of `python -m analysis.lick_matched_outcome_step2` on the default table (v2), compared with v1
cell by cell (`summary.csv`, slope rows of PL, latNAcc and ME, `bs` and `bo`):

- **Unrewarded trials and the `me` variant: no change > 0.02** (largest 0.022, one `lick3` cell).
- **Rewarded trials, lick-matched variants change**: cells with |Δ| > 0.02: `lick` 4 matched + 1 unmatched
  (largest 0.038), `lick3` 12 (largest 0.056), `lick3_me` 22 matched + 10 unmatched (largest 0.111, DA
  early `bo` −0.59 → −0.48). The filter removes ~20k licks (1.6%), mostly double-counted contacts on
  rewarded trials, so lick strata and the cells kept change (rewarded survival `lick3_me` 18.2% → 19.1%,
  `lick3` 39.6% → 40.7%).
- Significance changes (p crossing 0.05) in 8 cells, all within 0.03–0.10 of it, e.g. rewarded NE early
  `bs` `lick3` +0.25 (p .098) → +0.29 (p .027); rewarded NE full `bs` `lick3_me` +0.30 (p .027) → +0.28
  (p .055); rewarded DA early `bs` unmatched (`lick` cells) −0.21 (p .055) → −0.24 (p .030).
- No result statement of (a)–(c) changes. The tables above keep the v1 numbers.

## (d) Time-resolved RPE slope (pre-cue baseline only)

Approved by Matt 2026-12-09 ("option 1"), instead of a pre-outcome baseline. Question: when does the
within-outcome RPE difference appear, and does it jump or grow after the outcome, or is it already there
before and carried through? Code: `code/dane/analysis/rpe_slope_timecourse.py` (imports step 1/2 for the
selection). Outputs and figures: `/root/capsule/scratch/dane/m10/step2/time_resolved/` (rerun
2026-12-10 without `rt`, branch `remote/dane-m10-nort`; first-run figures in `time_resolved/with_rt/`). Run from
`code/dane`: `python -m analysis.rpe_slope_timecourse [--reuse]` (~2.5 min; `--reuse` ~2 min). S-4 v2.

**Method.** Step 2's trials and sites (no matching). Per trial and signal (DA latNAcc z, NE PL z, ME
bottom floor_sd) on the 20 Hz session grid (read as S-4 reads it; the grid reproduces the table's
`early_0_0.5` and `baseline_precue` to < 1e-14), minus the trial's S-4 `baseline_precue` (−1–0 s before
the go cue). Two alignments: go cue (−1…+3 s) and choice lick = `outcome` (−2…+3 s; `outcome` and
`choice_time` differ by < 1 ms). Both cut at the next go cue. In the choice alignment, samples before the
trial's own go cue are NaN, so pre-choice samples run back only to the cue. At every lag, per site ×
session, M-7's model design (`shared.task_model.fit_rpe_terms`): `y ~ 1 + rewarded + RPE·rewarded +
RPE·(1−rewarded) + trial_frac` on the trials with a value at that lag (≥ 10 per outcome, RPE SD ≥ 0.05);
`rpe_unrew` / `rpe_rew` are the within-outcome slopes. Two versions reported side by side (Matt 2026-12-10): no `rt` term
(figures, default) and `+ rt + trial_frac` (M-7's set, the first run). Also without any nuisance term (then
the two slopes are plain within-outcome OLS). session → site → mouse; Wilcoxon over mice per lag with
Benjamini–Hochberg over the lags of each curve; cluster sign-flip test over lags (threshold p < 0.05,
cluster mass, 5000 flips or all 2^9 for NE). Lags where < 10% of a curve's trials have data are
dropped (choice alignment before ≈ −0.3 s). Windows: the same model on per-trial window means.

### n

| step | trials | sessions | mice | sites |
|---|---|---|---|---|
| step 2 trial set (ME sessions, kept, − poor fit, ME values) | 111,805 (59,181 unrew / 52,624 rew) | 251 | 15 | |
| NE PL trial × site rows | 49,577 | 105 | 9 | 10 |
| DA latNAcc trial × site rows | 167,780 | 251 | 15 | 24 |
| ME bottom trial × site rows | 111,805 | 251 | 15 | 15 |
| − rows without a pre-cue baseline | 0 | | | |
| choice −0.5…−0.2 s window has data (RT > 0.2 s), NE / DA / ME rows unrew + rew | 14,340 / 37,774 / 27,125 | 97 / 218 / 218 | 9 / 15 / 15 | 10 / 24 / 15 |
| RT > 0.3 s subset (fitted cells), NE / DA / ME rows | 8,938 / 20,077 / 15,031 | 76 / 167 / 167 | 9 / 15 / 15 | 10 / 24 / 15 |
| RT > 0.5 s subset (fitted cells), NE / DA / ME rows | 2,140 / 3,327 / 2,650 | 37 / 52 / 52 | 7 / 11 / 11 | 8 / 17 / 11 |

Per window and outcome: `counts.csv`. Every cell with ≥ 10 trials per outcome is fitted; for the RT
subsets most session cells fail that rule, hence the drop in sessions.

### RT and RPE

`m10s2d_d_rt_vs_rpe.png`, `rt_rpe_slope.csv`. RT is short: median 0.16 s, 3.4% of kept trials > 0.5 s.
**RT rises with RPE (falls with Q_chosen) within outcome in every mouse**: +0.076 s per unit RPE
unrewarded, +0.114 rewarded (15/15, p 6e-5 each; with `trial_frac` +0.084 / +0.120). By tercile, mean RT
0.18 → 0.22 s (unrewarded) and 0.18 → 0.24 s (rewarded), and the share of trials with RT > 0.5 s is 1.8%
→ 4.5% and 2.1% → 7.2%. So RT subsets are not balanced in RPE, and at a fixed time before the choice lick
high-RPE trials sit later in the cue response.
_Alternative:_ RT and Q both drift over the session (engagement); `trial_frac` changes the slope little,
so the drift is not linear in trial position at least.

### Raw traces (raw first)

`m10s2d_a_traces_by_rpe.png`: mean traces by RPE tercile within outcome. In the **go-cue alignment** the
cue response (NE, ME, DA all start within 0.05–0.1 s of the cue) begins before the median choice lick
(0.16 s, dotted). "NE and ME start rising ~0.4 s before the choice lick" in step 1's traces is this cue
response: most trials have no pre-choice period after the cue longer than 0.2 s. NE terciles are
together at the cue peak (~0.3 s) and separate on the decay (high RPE decays more slowly), more so on
rewarded trials. DA: the cue peak is larger at low RPE (high Q); after the outcome, the unrewarded dip is
deepest at low RPE. ME separates a little from the cue onward.

### Slope time courses

**Default changed 2026-12-10 (Matt): no `rt` term in the time course** ("we were just looking at the time
course"); `trial_frac` kept (evidence under "Nuisance terms" below). Figures and tables below use
`y ~ 1 + rewarded + RPE·rewarded + RPE·(1−rewarded) + trial_frac`. The first run (+ `rt`, `trial_frac`,
M-7's set) is kept as `nuis == "rt_trial_frac"` in the CSVs, as the dotted grey line in `m10s2d_b`, and
its figures in `time_resolved/with_rt/`. n is unchanged (same trials, sites and cells; `counts.csv`
identical), and the with-`rt` numbers are reproduced exactly.

`m10s2d_b_rpe_slope_time.png` (all trials; solid + `trial_frac` = default, dashed no nuisance, dotted
grey + `rt`, `trial_frac`), `m10s2d_c_rpe_slope_rt_subsets.png` (choice alignment, all / RT > 0.3 / RT >
0.5 s, with data coverage per lag), `m10s2d_e_windows_all.png`, `m10s2d_e_windows_rt03.png`; numbers in
`lag_slopes.csv`, `clusters.csv`, `window_slopes.csv`, `window_post_minus_pre.csv`.

Key windows, + `trial_frac`, all trials (mouse mean, mice > 0, Wilcoxon p). "cue a–b" is s from the go
cue; "ch a–b" s from the choice lick (NaN before the go cue). "pre-cue level" is the RPE slope of the
subtracted baseline itself (raw); since the model is linear, the slope without baseline subtraction = the
table value + this.

| signal | outcome | pre-cue level | cue 0–0.2 | cue 0.5–1 | cue 1–2 | ch −0.5…−0.2 | ch −0.2…0 | ch 0–0.5 | ch 0.5–2 |
|---|---|---|---|---|---|---|---|---|---|
| NE PL (9) | unrew | −0.11, 3/9, n.s. | +0.09, 7/9, .055 | +0.24, 8/9, .012 | +0.33, 8/9, .008 | +0.03, 6/9, n.s. | +0.34, 8/9, .012 | +0.12, 7/9, .074 | +0.25, 8/9, .008 |
| | rew | −0.08, 2/9, .098 | +0.11, 7/9, .020 | +0.37, 9/9, .004 | +0.51, 9/9, .004 | +0.15, 7/9, n.s. | +0.48, 9/9, .004 | +0.23, 7/9, .027 | +0.42, 9/9, .004 |
| DA latNAcc (15) | unrew | −0.51, 0/15, 6e-5 | −0.18, 2/15, 6e-4 | +0.48, 15/15, 6e-5 | +0.47, 15/15, 6e-5 | +0.22, 11/15, .041 | +0.20, 13/15, .004 | −0.19, 4/15, .041 | +0.46, 15/15, 6e-5 |
| | rew | −0.51, 0/15, 6e-5 | −0.13, 4/15, .012 | +0.23, 10/15, n.s. | +0.22, 11/15, .026 | +0.27, 12/15, .002 | +0.40, 15/15, 6e-5 | −0.23, 4/15, .026 | +0.09, 9/15, n.s. |
| ME bottom (15) | unrew | −0.20, 0/15, 6e-5 | +0.09, 10/15, .018 | +0.26, 12/15, .004 | +0.33, 14/15, 1e-4 | +0.19, 12/15, .010 | +0.23, 11/15, .005 | +0.08, 9/15, n.s. | +0.27, 14/15, 3e-4 |
| | rew | −0.12, 2/15, .004 | +0.04, 10/15, n.s. | +0.20, 13/15, .010 | +0.19, 12/15, .012 | +0.14, 9/15, .055 | +0.23, 12/15, .003 | +0.13, 12/15, .015 | +0.15, 12/15, .022 |

Post − pre per mouse (paired Wilcoxon), + `trial_frac`, all trials:

| signal | outcome | cue 0.5–1 − cue 0–0.2 | cue 1–2 − cue 0–0.2 | ch 0–0.5 − ch −0.2…0 | ch 0.5–2 − ch −0.2…0 | ch 0.5–2 − ch −0.5…−0.2 |
|---|---|---|---|---|---|---|
| NE | unrew | **+0.15, 7/9, .039** | **+0.24, 8/9, .012** | **−0.22, 0/9, .004** | −0.09, 3/9, n.s. | +0.22, 7/9, n.s. |
| | rew | **+0.26, 7/9, .020** | **+0.40, 9/9, .004** | **−0.25, 1/9, .012** | −0.05, 4/9, n.s. | +0.27, 7/9, .098 |
| DA | unrew | **+0.65, 15/15, 6e-5** | **+0.65, 15/15, 6e-5** | **−0.39, 3/15, 9e-4** | **+0.26, 13/15, .002** | +0.24, 11/15, .064 |
| | rew | +0.35, 10/15, .064 | **+0.34, 12/15, .002** | **−0.63, 2/15, 3e-4** | **−0.31, 2/15, .003** | −0.17, 3/15, .083 |
| ME | unrew | **+0.17, 12/15, .015** | **+0.24, 13/15, 3e-4** | **−0.14, 3/15, .007** | +0.04, 11/15, n.s. | +0.08, 9/15, n.s. |
| | rew | **+0.16, 12/15, .012** | **+0.15, 14/15, .005** | **−0.11, 4/15, .035** | −0.08, 6/15, n.s. | +0.01, 6/15, n.s. |

**Read the go-cue alignment, not the choice alignment.** Without `rt`, the choice alignment compares
trials at different points of the cue response: at a fixed time before the choice lick, high-RPE trials
(which are slower, see "RT and RPE") are further into the cue response. So every signal has a peak of
the slope just before the choice lick (−0.1 s: NE +0.40 / +0.57, DA +0.25 / +0.57, ME +0.48 / +0.51, on
few trials) and a drop just after it, and the choice-aligned "ch 0–0.5 − ch −0.2…0" contrasts are all
negative. That is the RT smearing the old `rt` term removed, not a fall of the RPE difference at the
outcome. The go-cue alignment has no such shift (every trial has the same time since the cue), and the
statements below lean on it.

**NE.** Before the cue the slope is ~0 (−1…0 s is the baseline). It steps to +0.13 within 0.15 s of the
cue (cue response, about when the choice lick happens), stays there until ~0.5 s (unrewarded; rewarded starts rising at ~0.3 s), then **grows to +0.32
(unrewarded) / +0.51 (rewarded) by 1 s and stays up to 3 s** (+0.25 / +0.41 at 3 s). The growth is
significant on both outcomes now (cue 0.5–1 − cue 0–0.2: +0.15, 7/9, p .039 / +0.26, 7/9, p .020; cue 1–2
− cue 0–0.2: +0.24, 8/9, p .012 / +0.40, 9/9, p .004); with `rt` the unrewarded growth was a trend (+0.11,
p .074; +0.13, n.s.). Cluster test: unrewarded 0.55–3 s after the cue (p .008), rewarded 0.35–3 s (p
.004). On RT > 0.3 s trials, where cue 0–0.2 is wholly before the choice lick, the rewarded slope is −0.23
before the choice and +0.42 at cue 0.5–1 (growth +0.65, 8/9, p .027); unrewarded +0.05 → +0.19 (n.s.).
So NE's within-outcome difference is small at the cue response and most of it appears ~0.3–1 s after the
outcome. Without baseline subtraction (pre-cue level slope −0.11 / −0.08 added back), NE is ~0 at cue
0–0.2 (−0.02 / +0.03) and +0.22 / +0.43 at cue 1–2 s.
_Alternative:_ the late slope is ~1.5× larger without `rt` (+0.33 / +0.51 vs +0.20 / +0.36 at cue 1–2), so
part of it goes with RT: high-RPE trials are slower, and slow trials may carry more late NE (a later
movement, or a longer arousal response), not an outcome-evoked signal. And the growth may still be a
slower decay of the cue/arousal response on low-Q trials (the terciles separate on the decay, not at the
peak; the TODO match on cue-response peak would test this). The step at the cue (+0.09–0.13) is the size
of the pre-cue level's slope with opposite sign, so it may be regression of the baseline.

**DA.** Flat before the cue; **negative at the cue response** (−0.39 at 0.2 s unrewarded, −0.42 at 0.3 s
rewarded; cue 0–0.2 −0.18, 2/15, p 6e-4 / −0.13, 4/15, p .012): the cue response is larger on high-Q
trials. Then **a jump after the outcome**: unrewarded to +0.34 at 0.5 s and +0.54 at 1 s after the cue,
held at +0.3–0.5 to 3 s (cluster 0.45–3 s, p < 1e-3; cue 0.5–1 − cue 0–0.2 +0.65, 15/15, p 6e-5);
rewarded still −0.17 at 0.5 s, peak +0.39 at 0.85 s, back to 0 by ~2 s and slightly negative after
(cluster 0.8–1.8 s, p .032, which the `rt` model did not have; cue 1–2 − cue 0–0.2 +0.34, 12/15, p .002).
Without `rt`, the rise is ~0.1–0.2 s later than with it (unrewarded peak at 1.0 s instead of 0.6 s;
rewarded dip lasts to ~0.5 s): slower high-RPE trials have their cue response and outcome later. In the
choice alignment the pre-choice windows are now positive (+0.20 / +0.40 at −0.2…0) and 0–0.5 s is
negative (−0.19 / −0.23): the cue response's value term smeared by RT (above); with `rt` these were ≈ 0
and +0.10 / +0.20. The unrewarded ch 0.5–2 slope is +0.46 either way. On RT > 0.3 s trials pre-choice is
not different from 0 (+0.18 / +0.44 at −0.2…0, n.s.), and unrewarded 0–0.5 s is +0.69 (12/15, p .007;
cluster 0.25–3 s). This is the profile of a prediction error at the outcome on top of a value-scaled cue
response.
_Alternative:_ the pre-cue level has a large negative slope (−0.51, 0/15 mice): DA before the cue is
higher on high-Q trials. Without baseline subtraction the unrewarded cue 1–2 slope is ≈ −0.04 (+0.47 −
0.51): after an omission DA goes to a similar level whatever Q was, and the "RPE slope" is the difference
from the pre-cue level. A pre-cue state that tracks Q (and decays toward a common floor) would give this
without a trial-by-trial error signal.

**ME.** Flat before the cue; **+0.19 at the cue response** (0.15 s; unrewarded, +0.10 rewarded), then
**grows to +0.30 by 1 s** (unrewarded, held to ~2 s; cluster 0.25–3 s, p < 1e-3) and, rewarded, +0.17 at 1
s rising to +0.39 by 3 s (clusters 0.3–1 s, p .041, and 1.35–3 s, p .004). The growth from the cue window
is now significant on both outcomes (cue 0.5–1 − cue 0–0.2: +0.17, 12/15, p .015 / +0.16, 12/15, p .012;
cue 1–2 − cue 0–0.2: +0.24, 13/15, p 3e-4 / +0.15, 14/15, p .005). With `rt` the cue step was larger
(+0.27 / +0.22 at 0.15 s; cue 0–0.2 +0.16 / +0.14) and the growth was only unrewarded cue 1–2 (+0.11, p
.026): **this statement changes** — ME's within-outcome difference is not just carried through from the
cue response, it also grows after the outcome.
_Alternative:_ the smaller cue step without `rt` is the expected effect of RT on ME: high-RPE trials are
slower, so their movement starts later and ME in the first 0.2 s is lower; the `rt` term had removed
that, and some of the "growth" is that late start. The pre-cue ME level slope (−0.20 / −0.12) is about the
size of the cue step, so the step may be the baseline difference (mice move more before the cue on high-Q
trials).

**RT subsets** (`m10s2d_c`, `m10s2d_e_windows_rt03.png`): RT > 0.5 s leaves 37–52 sessions, 7–11 mice,
1–2k trials per outcome, and the curves are noise (SEM ≈ the effect). RT > 0.3 s (~10–20% of trials, 76–
167 sessions, all mice) is usable, and within a subset of slow trials `rt` matters less (the window slopes move
≤ 0.12, except DA rewarded, up to 0.36 before the choice): NE rewarded grows after the choice (above); DA unrewarded jumps after the choice
from ≈ 0; ME unrewarded pre-choice +0.37 (11/15, p .035) and post 0.5–2 +0.35 (13/15, p .001).
_Alternative:_ slow trials are a selected set (more high-RPE trials, and probably less engaged), so their
slopes need not hold for typical trials.

**Nuisance terms.** `rt`: dropped from the default (Matt, 2026-12-10). It changes the time course a lot
(per lag up to 0.17 / 0.33 / 0.14 for NE / DA / ME in the go-cue alignment, more in the choice alignment),
and since RT itself depends on Q, a model with `rt` removes part of the Q effect; the time course is now
the plain within-outcome difference. `trial_frac`: kept. Evidence (`trial_frac_vs_rpe.csv`,
`trial_frac_coef.csv`): (i) within outcome, RPE is not related to position in the session on average
(Spearman ρ per site × session, mouse mean +0.005 to +0.035, p ≥ .57 for every signal × outcome; SD over
sessions ~0.2, so some sessions drift); (ii) the signal is related to position in the session given
outcome and RPE, strongly for DA (the cue and early outcome response shrink over the session:
`trial_frac` coefficient −0.67 at cue 0–0.2, −0.93 at ch 0–0.5, 0–1/15 mice > 0, p ≤ 1e-4), for NE early
(+0.10 at cue 0–0.2, 9/9, p .004) and for ME at ch 0–0.5 (+0.14, 13/15, p .004). It is a predictor, not a
confounder: with vs without it the window slopes differ by ≤ 0.05 (largest DA rewarded ch −0.2…0, +0.40 vs
+0.35) and the lag curves by ≤ 0.04 in the go-cue alignment (≤ 0.09 in the choice alignment before −0.2 s,
on few trials). Kept because it soaks up the within-session drift of DA's responses in sessions where Q
drifts too, at no cost to the answer.

**Both versions are reported (Matt, 2026-12-10: "keep both, with and without rt").** Without `rt` is the
plain within-outcome difference; with `rt` asks what is left once the trial's RT is held fixed. Since RT
depends on Q, the gap between the two is the part of the time course that goes with RT. What holds in
both and what depends on RT:

| statement | without `rt` | with `rt` | read |
|---|---|---|---|
| NE: small at the cue response (cue 0–0.2) | +0.09 / +0.11 | similar | both |
| NE: grows after the outcome, rewarded (cue 1–2 − cue 0–0.2) | +0.40, p .004 | +0.25, p .008 | both |
| NE: grows after the outcome, unrewarded | +0.24, p .012 | +0.13, n.s. | depends on RT |
| NE: late size (cue 1–2) | +0.33 / +0.51 | +0.20 / +0.36 | ~1/3 goes with RT |
| DA: negative at the cue response, positive after the outcome | yes | yes | both |
| DA: unrewarded ch 0.5–2 | +0.46 | +0.47 | both |
| DA: rewarded cluster after the outcome (0.8–1.8 s) | p .032 | none | depends on RT |
| DA: timing of the rise | ~0.1–0.4 s later | earlier | depends on RT (alignment) |
| ME: step at the cue response (cue 0–0.2) | +0.09 / +0.04 | +0.16 / +0.14 | depends on RT |
| ME: grows after the outcome | both outcomes | unrewarded only (+0.11, p .026) | depends on RT |
| Choice-aligned pre-choice peak | all signals | ≈ 0 (DA), small (NE) | RT smearing; read the go-cue alignment |

**With `rt` (first run; `with_rt/`, and `nuis == "rt_trial_frac"` in the CSVs).** NE cue 1–2 +0.20 / +0.36 (growth from cue 0–0.2
+0.13 n.s. / +0.25, p .008); DA cue 0.5–1 +0.55 / +0.33, unrewarded ch 0.5–2 +0.47; ME cue 0–0.2 +0.16 /
+0.14, growth only unrewarded cue 1–2 (+0.11, p .026); choice-aligned pre-choice slopes ≈ 0 for DA and
+0.15 / +0.21 for NE.

**Answer for Matt's question** (pre-cue baseline only; both versions). In both, DA's difference is negative at the
cue response and reverses after the outcome, and NE's is small at the cue response and grows after the
outcome on rewarded trials. Whether NE also grows on unrewarded trials, and whether ME grows after the
outcome, depends on RT: both do without `rt`, not (or only unrewarded for ME) with it. Without `rt` in detail: DA's within-outcome RPE difference is
negative at the cue response and appears with the opposite sign after the outcome (jump; unrewarded and,
more briefly, rewarded). NE's is small at the cue response (+0.13, possibly baseline regression) and grows
over 0.3–1 s after the outcome to 2–4× that, on both outcomes. ME's is there from the cue response on and
also grows after it (both outcomes; the rewarded rise after ~1.5 s is late licking/movement). In the
choice alignment all three have a pre-choice peak that is RT position on the cue response, so the
go-cue alignment is the one to read. Step 2's "pre-outcome level already has a larger slope" for NE came
mostly from (i) RT-dependent position on the cue response in a window that spans the go cue and (ii) the
pre-cue baseline slope.

## Open

- **Raw vs pre-cue-subtracted.** DA's unrewarded slope (and much of ME's) is the pre-cue level's slope
  (section (d)): decide whether the baseline is subtracted, entered as a covariate (M-7's other mode), or
  dropped for this question.
- **Is NE's late growth outcome-evoked or a slower decay of the cue response?** Compare NE on trials
  with the same cue-response peak (match on the peak, or regress the decay on the peak), or
  NE on ignored trials (no outcome) by Q.
- **Rewarded `lick3_me`** keeps 18% of trials; a nearest-neighbour or entropy-balancing scheme would keep
  more.
- ~~Baseline before the choice movement~~: replaced by (d) (Matt, option 1); most trials have < 0.2 s
  between cue and choice, so a pre-movement baseline after the cue does not exist on most trials.
- ~~Time-resolved RPE slope~~: (d), on all trials (not ME-matched).
- ~~Rerun on `trial_table_v2`~~: done, "(c) on S-4 version 2".

## Choices I made

- **Session set: only sessions with usable bottom-camera ME, for every variant and signal; site rule
  with `need_me=True`.** Alternative: FIP signals on all sessions (step 1) with ME variants only where ME
  exists. Matters for n (PL 9 mice instead of 10; 251 instead of 286 latNAcc sessions); it makes the
  variants comparable. Lick-only numbers are close to step 1's.
- **ME matching variable: raw floor_sd level in 0–0.5 and 0.5–2 s (two variables, quintiles within
  session × outcome).** Alternatives: 0–2 s only (left the 0–0.5 s difference: −0.10 SD), the `_bs` ME
  (would also balance the pre-cue ME), or finer bins. Raw level = "movement after the outcome", which is
  what was asked; matching `_bs` ME would mix in the pre-cue baseline and could matter for the `_bs` slopes.
- **Quantile bins within session × outcome** rather than fixed floor_sd edges: adapts to each session's
  scale; residual imbalance ≤ 0.06 SD. Likely minor.
- **`licks_to_next_cue` entered as licks after 2 s** (`licks_to_next_cue − licks_0_2s`, 7 bins), since
  `licks_0_2s` is already matched exactly. Equivalent to binning `licks_to_next_cue` given the exact
  0–2 s count; the bin edges are mine. Balance on `licks_to_next_cue` is ≤ 0.01 SD after, so the edges
  are fine.
- **Combined variant uses the coarse lick scheme and ME terciles** to keep trials (fine scheme: 6% of
  rewarded trials). Alternative: nearest-neighbour matching. Matters for rewarded (18% kept, 174
  sessions); flagged above.
- **Pre-outcome baseline = S-4's `baseline_preoutcome` (−0.2–0 s)**, as asked. It sits on the NE/ME rise;
  this likely matters a lot (Result 5 alternatives).
- **Pre-outcome level reported as a "window"** (minus pre-cue) so the `bs`/`bo` difference is explicit.
- **"Unmatched" in the figures = the `me` variant's cells** (all trials of ~all cells); per-variant
  unmatched-on-own-cells and the change are in `summary.csv`. Minor.
- **Slope model, weights, cell rules, RPE terciles, Wilcoxon over mice:** unchanged from step 1.
- **Weighting null: 2 shuffles each for `me` and `lick3_me`** (variables shuffled jointly as rows within
  the cell). Enough to show `me` changes ≤ 0.04 and that rewarded `lick3_me` changes up to ~0.1–0.17
  are within weighting noise; not a formal test.
- **No traces in step 2**; the step-1 traces are used for the pre-outcome reading (286 sessions,
  lick-matched, not ME-matched).

### Choices I made in (d)

- **Pre-cue baseline subtracted (S-4 standard), nothing else.** Alternative: baseline as a covariate, or
  raw. Matters a lot for DA and ME (pre-cue level slopes −0.50 and −0.22); reported next to each result.
- **Nuisance `trial_frac` per lag, no `rt` (default since 2026-12-10; `rt` dropped by Matt, keeping
  `trial_frac` mine), joint model over both outcomes.** Alternatives: no nuisance (dashed lines,
  `nuis == "none"`; differs by ≤ 0.05 in the windows, does not matter), `rt` + `trial_frac` (the first
  run, `rt_trial_frac`, `with_rt/`; matters a lot in the choice alignment and for NE/ME growth), or
  separate fits per outcome. `trial_frac` kept because it predicts DA strongly and is unrelated to RPE
  within outcome on average (evidence under "Nuisance terms").
- **Statements read from the go-cue alignment.** Without `rt` the choice alignment carries RT position on
  the cue response; the choice-aligned windows are reported but not used for the "grows after the
  outcome" statements. Alternative: a choice alignment with RT handled by a different route (RT subsets,
  or matching), which is noisy on this short-RT data.
- **Choice alignment NaN before the trial's go cue** (as asked) and cut at the next cue. Alternative:
  keep the pre-cue samples. With them, the pre-choice window mixes pre-cue and cue response (step 2's
  pre-outcome window did). Matters for the pre-choice windows.
- **Choice lick = S-4 `outcome`** (differs from `choice_time` by < 1 ms on kept trials). Does not matter.
- **Cell rule per lag: ≥ 10 trials per outcome with RPE SD ≥ 0.05; lags with data on < 10% of a curve's
  trials dropped.** Alternative: 5 trials (first run): single cells with 5 slow trials gave slopes of
  ±100 that dominated mouse means before −0.3 s. Matters only before −0.3 s in the choice alignment and
  for the RT subsets.
- **Windows: cue 0–0.2 / 0.5–1 / 1–2 s added to the asked choice windows.** Alternative: only the choice
  windows. The cue windows avoid the RT smearing, so the NE and ME statements lean on them.
- **RT > 0.3 s subset added next to RT > 0.5 s.** RT > 0.5 s keeps 3% of trials and 7–11 mice; noisy.
- **Multiple comparisons: BH over lags per curve, and a cluster sign-flip test (my implementation in the
  module; `shared/stats.py` has neither).** Alternative: `stats_utils.cluster_test` (flat module, not
  used in `code/dane/`). The windows carry the main numbers, uncorrected across the 7 windows × 2
  outcomes × 3 signals; the strongest (p ≤ .008) survive any reasonable correction, the .02–.05 ones
  may not.
- **No matching in (d).** Alternative: ME- or lick-matched weights per lag. Step 2 showed matching
  changes NE's slope ≤ 0.04; not repeated here.
- **Same sessions and sites as step 2** (`need_me=True`; NE 9 mice). Alternative: all sessions for FIP
  (step 1, NE 10 mice). Minor.

