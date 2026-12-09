# M-11 `rpe_decoding`, step 1: raw look and first decoders

> **TODO (Matt, 2026-12-09; merged as is).** Pooled out-of-fold R² is ≤ 0 for RPE within an outcome. Likely cause: within an outcome RPE ≈ −Q_chosen, which drifts from block to block, so the intercept learned on the training blocks misses the test block's mean and that error outweighs the small signal; the within-block r ignores the offset. Still to decide: the score, a detrended version, or a block-permutation null. Plan open decision 10.

_2026-12-08, branch `remote/dane-m11-rpe-decoding` (off `remote/dane-movement`)._

Question: does post-outcome movement (ME) carry as much RPE information as DA or NE? If it does,
the signals' RPE coding could be movement.

**Module:** `code/dane/analysis/rpe_decoding.py` (imports only `shared.*`; nothing in `shared/`
changed). **Input:** the S-4 table `/root/capsule/scratch/dane/s4/trial_table/`, windows
`early_0_0.5_bs` and `late_0.5_2_bs` (s from the outcome, minus the pre-cue baseline).
**Run** (from `code/dane`, ~3 min on 6 cores):

    python -m analysis.rpe_decoding --table /root/capsule/scratch/dane/s4/trial_table \
        --data-dir /root/capsule/data/DANE_bilateral --out-dir /root/capsule/scratch/dane --fig-name m11

**Outputs** in `/root/capsule/scratch/dane/m11/`: figures `raw_rpe_distributions.png`,
`raw_binned_by_rpe.png`, `decoding_bottom.png` (pooled out-of-fold R²), `decoding_bottom_within_fold.png`
(within-block r), `decoding_me_traces.png`; tables `counts.csv`, `rho.csv`, `rho_summary.csv`,
`scores.csv` (per session × target × set, both scores), `animals*.csv`, `summary*.csv`, `tests*.csv`
(`_fold` = within-block score), `secondary_me.csv`.

## 1. n at every filter

| step | sessions | mice | trials |
|---|---|---|---|
| session table (`DANE_bilateral`) | 296 | 15 | |
| pair rule (same-side latNAcc DA + PL NE, one side per mouse, ≥ 3 sessions) | 127 | 10 | 62,907 (all trials) |
| usable bottom-camera ME | 106 | 10 | 52,468 |
| `poor_model_fit` out (815334_2025-10-31, 818586_2026-01-05) | 104 | 10 | 51,424 |
| kept trials (responded, no auto water, not after auto water) | 104 | 10 | 46,581 |
| finite RPE and DA, NE, bottom ME in both windows | **104** | **10** | **46,398** (22,342 rewarded) |
| of which with side camera (ME_side, ME_whiskerpad) | 75 | 9 | 34,316 |

106 / 10 after the ME step is M-6's number. Per mouse (sessions, trials): 800886 9 / 4828,
809487 12 / 5115, 809491 2 / 807, 815334 3 / 984, 816212 11 / 4624, 816214 5 / 2344,
818585 17 / 7580, 818586 20 / 7845, 820688 14 / 7033, 820691 11 / 5238. No session fell under the
decoding minimums (30 trials per subset, 10 per class).

## 2. Raw first

**RPE within outcome** (`raw_rpe_distributions.png`). Rewarded RPE spans 0 to 1 with a spike at 1;
unrewarded spans −1 to 0 with a spike at 0 (both are trials with Q_chosen = 0, early in a session
or after the forget step). Within an outcome RPE is `outcome − Q_chosen`, so **within-outcome RPE is
−Q_chosen**: decoding it is decoding the chosen value.

**Window value by RPE quintile within outcome** (`raw_binned_by_rpe.png`; quintiles per session,
then mouse means). Within-session Spearman ρ with RPE, mouse means (mice with ρ > 0 of n, Wilcoxon p):

| signal | early, rew | early, unrew | late, rew | late, unrew |
|---|---|---|---|---|
| DA | −0.04 (4/10) | −0.08 (3/10) | +0.03 (6/10) | **+0.24 (9/10, p = .004)** |
| NE | +0.07 (8/10, .049) | +0.05 (10/10, .002) | +0.14 (9/10, .004) | +0.07 (8/10, .020) |
| ME bottom | +0.09 (7/10) | +0.04 (5/10) | +0.12 (8/10, .027) | +0.07 (8/10) |
| ME side (9 mice) | +0.04 | −0.01 | +0.13 (7/9, .020) | +0.05 |
| ME whisker pad (9 mice) | +0.12 (8/9, .027) | +0.09 (7/9) | +0.10 (8/9, .039) | +0.05 |

Within outcome, the trial-by-trial relation of any one window value to RPE is weak (|ρ| ≤ 0.14)
except DA's late window on unrewarded trials (the dip deepens with Q_chosen). NE and ME both rise
with RPE by similar small amounts, rewarded trials more than unrewarded.
_Alternative:_ every within-outcome slope is a slope on −Q_chosen, which also drifts slowly over
the session (with engagement, satiety), so part of each ρ can be shared slow trends, not trial-level coding.

## 3. Decoders

Per session, five contiguous blocks of trials (trial order) as folds; ridge (α = 1 on z-scored
features) for RPE, logistic for outcome; features = early + late window of each signal in the set.
Two scores per session:

- **pooled out-of-fold R²** (predictions of the five test blocks pooled, SS around the session mean);
- **within-block score**: mean over the five test blocks of Pearson r (RPE) or AUC − 0.5 (outcome).

The pooled R² is **≤ 0 within outcome** for nearly every set (rewarded: full model −0.039,
4/10 mice > 0; unrewarded +0.009, 7/10): within-outcome RPE (= −Q_chosen) drifts across the session,
so each test block's mean sits away from the training blocks' mean and the intercept error swamps
the small trial-level signal. Fractions of a full model near 0 are meaningless, so for the
within-outcome targets the within-block r is the score to read; both are in the tables.

Mouse means of the within-block score (n = 10 mice, 104 sessions; all > 0 with p = .002 unless noted).
"r² frac" = (mouse-mean set / mouse-mean full)²:

| set | RPE rewarded r (r² frac) | RPE unrewarded r (r² frac) | RPE pooled r (r² frac) | outcome AUC − 0.5 (frac) |
|---|---|---|---|---|
| ME | 0.144 (0.40) | 0.131 (0.20) | 0.562 (0.66) | 0.365 (0.81) |
| DA | 0.113 (0.24) | 0.278 (0.89) | 0.628 (0.83) | 0.425 (0.95) |
| NE | 0.134 (0.34) | 0.055 (0.04; 8/10 > 0, p = .13) | 0.355 (0.27) | 0.217 (0.48) |
| DA+NE | 0.182 (0.63) | 0.270 (0.84) | 0.647 (0.88) | 0.432 (0.96) |
| DA+ME | 0.187 (0.66) | 0.299 (1.03) | 0.690 (1.00) | 0.448 (1.00) |
| NE+ME | 0.198 (0.75) | 0.135 (0.21) | 0.568 (0.68) | 0.373 (0.83) |
| DA+NE+ME | 0.229 | 0.294 | 0.690 | 0.449 |

Pooled out-of-fold R² (outcome and pooled RPE only, where it is well-behaved): pooled RPE ME 0.31,
DA 0.36, NE 0.12, full 0.46 (ME 0.68 of full); outcome AUC − 0.5: ME 0.35, DA 0.42, NE 0.19, full 0.44.

Contrasts over mice (within-block score; mean difference, mice > 0 of 10, Wilcoxon p):

| target | ME − DA | ME − NE | ME unique (full − DA+NE) |
|---|---|---|---|
| RPE rewarded | +0.031 (6/10, .28) | +0.010 (5/10, .77) | +0.047 (10/10, .002) |
| RPE unrewarded | −0.147 (2/10, .014) | +0.076 (8/10, .027) | +0.024 (7/10, .049) |
| RPE pooled | −0.066 (2/10, .010) | +0.207 (10/10, .002) | +0.043 (10/10, .002) |
| outcome | −0.060 (1/10, .006) | +0.149 (10/10, .002) | +0.017 (10/10, .002) |

Per-mouse ME − DA, rewarded RPE: 800886 −0.02, 809487 −0.00, 809491 +0.01, 815334 +0.03,
816212 −0.06, 816214 +0.11, 818585 +0.12, 818586 +0.12, 820688 +0.07, 820691 −0.07. Unrewarded:
all negative except 815334 (+0.09) and 818585 (+0.01). Per-mouse values for every contrast are in
`tests_fold.csv` (`per_mouse`).

**Reading.**
- **Outcome and pooled RPE:** ME alone decodes outcome nearly as well as DA (81% of the full model
  vs DA's 95%) and far better than NE (48%); in every mouse ME > NE. Pooled RPE is mostly outcome.
- **Rewarded trials:** the three signals carry about the same small amount of RPE (r 0.11–0.14,
  no pairwise difference), and each adds to the others (unique parts all > 0). ME is not behind DA
  or NE here.
- **Unrewarded trials:** DA carries most of it (89% of the full r²; its late-window dip), ME ~20%,
  NE almost none; ME beats NE (8/10) but is well behind DA (8/10 mice).
- So "ME carries as much RPE information as DA" holds for rewarded trials only; for NE, ME carries
  at least as much in every target.

_Alternatives:_ (i) ME's outcome information is largely licking/drinking (rewarded trials lick
longer), which M-7/M-10 address with lick covariates and matching; (ii) within-outcome scores can
reflect slow co-drift of the signals and Q_chosen within a ~1/5-session block rather than trial-level
coding (no detrending yet); (iii) NE's weak decoding may be a window choice (its outcome response is
slower and smaller) rather than less information.

**Secondary ME traces** (75 sessions, 9 mice; bottom camera rerun on the same sessions in
`secondary_me.csv`). Within-block score of ME alone, bottom / side / whisker pad: rewarded RPE
0.155 / 0.150 / 0.143; unrewarded 0.144 / 0.118 / 0.120; pooled 0.542 / 0.442 / 0.484; outcome
0.356 / 0.290 / 0.338. The bottom camera is the most informative trace for outcome and pooled RPE;
within outcome the three are close. `decoding_me_traces.png` shows the pooled R² version.

## 4. Open

- A detrended within-outcome version (e.g. regress out a running mean of RPE and of each feature
  within session, or difference adjacent trials) to separate trial-level coding from slow drift.
- A shuffle null for the within-block r (blocks of trials permuted) to calibrate chance level, since
  r can be nonzero from drift alone.
- Time-binned features (the trace in 100–250 ms bins) instead of two windows; S-4b held-out windows.
- Lick covariates (lick count, bout length) as a fourth feature set, to see whether ME's outcome
  and rewarded-RPE information is licking.
- No figure script `fig/fig_rpe_decoding.py` yet.

## Choices I made

- **Scores.** Pooled out-of-fold R² as asked, plus a within-block r (mean over test blocks), because
  the pooled R² is ≤ 0 within outcome (block-mean drift). Alternative: R² with the intercept refit on
  each test block, or a detrended target; likely matters for the within-outcome numbers, not their order.
- **Fraction of full** = ratio of mouse means (table), and per-mouse ratios in the figure (clipped
  to [−0.5, 1.5]); r² fractions in the table above are squares of the r ratio. Alternative: per-session
  ratios (unstable when the full score is near 0).
- **Ridge α = 1** on z-scored features (z-scored on the training folds), no tuning; with ≤ 6 features
  and > 100 trials per fit this is nearly OLS. Logistic C = 1. Unlikely to matter.
- **Folds:** 5 contiguous blocks of each decoded subset in trial order (within-outcome subsets are
  blocked after selecting the outcome). Alternative: blocks of the whole session; small effect.
- **Features:** `early_0_0.5_bs` and `late_0.5_2_bs` only (baseline-subtracted, the standard); no
  time-binned trace yet. Could matter for NE (slow response).
- **Selection:** session needs `me_bottom_ok` on all trials (it is per session); a trial needs finite
  RPE and all six bottom-camera features (183 trials lost); secondary traces use sessions where the
  trace is present on every analysed trial. `poor_model_fit` = any row True in `df_sess_<subject>.csv`.
- **Minimums:** 30 trials per decoded subset, 10 per class for outcome (none dropped).
- **Raw binning:** RPE quintiles within outcome within session, then mouse means; ρ is Spearman
  within session, then mouse mean. Alternative: pooled-trial bins per mouse (would mix sessions'
  Q ranges).
- **Averaging:** session → mouse (equal weight per session within mouse), Wilcoxon signed-rank over
  the 10 mice; no multiple-comparison correction across the many contrasts.
