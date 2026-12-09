# M-8 step 1: reward-history kernels and RPE slopes with movement and lick covariates

_2026-12-09, branch `remote/dane-m8-reward-history`. Code: `code/dane/analysis/reward_history_movement.py`
(run from `code/dane`: `python -m analysis.reward_history_movement --out-dir /root/capsule/scratch/dane`, about 40 min
on a loaded machine; figures again from the CSVs: `m8.write_figures(m8.read_tables(out), out)`). Check:
`docs/dane_ports/m8_defa_check.py`. Outputs: `/root/capsule/scratch/dane/m8/` (figures `f1`–`f5`, CSVs, `counts.csv`,
`selection.csv`, `fits.csv`, `settings.json`, the definition-a cache `defa_windows.parquet`)._

## Question

Plan M-8 (D.4 first item, D.2). Do DA and NE outcome responses depend on rewards n trials back (Bayer & Glimcher
kernels)? Do those weights survive covariates for the movement (ME) and licking in the same window? Does ME have a
reward-history kernel of its own? Then: the within-outcome RPE slopes with the same covariates.

## Short answer

- **Stefano's `bayer_glimcher` code could not be read.** `origin/stefano-rpe-figures` is not a branch of this
  repo's remote. `da-ne-paper-figures` is not reachable from this session: `add_repo` was refused for
  `AllenNeuralDynamics/da-ne-paper-figures` and `1mattbecker/da-ne-paper-figures`. So his per-mouse kernels (models
  A, B, C) are **not reproduced**.
  - Definition a uses what the plan states: `data_z`, baseline −1–0 s before the go cue, window 0–2 s.
  - It also uses the only co-author kernel code in the capsule: Rachel's `regression_choice_time_vs_reward` in
    `rachel_analysis_utils`, with lags 0–6 of `earned_reward`, OLS and no intercept.
  - The check below is against those two.
- **Definitions a and b give the same answer.** Kernels and RPE slopes differ by ≤ 0.02 in every cell for the same
  window (0–2 s). This is expected: `data_z` and our z-scored dF/F are both z-scores of one trace.
- **Raw (f1):** every signal has a larger rewarded response after fewer recent rewards. NE and ME show it clearly.
  DA latNAcc shows it on unrewarded trials (+0.18 after UUU → −0.06 after RRR, 0–2 s) and only weakly on rewarded
  ones.
- **Kernels without covariates.** The current reward is positive; past rewards are negative and decay over 1–6
  trials. That is the Bayer & Glimcher RPE shape, in DA latNAcc, NE PL and ME alike.
- **NE's reward-history weights do not survive ME.**
  - Sum of the lag 1–6 weights, def b full 0–2 s: −0.27 (0/9 mice > 0, p 0.004) → −0.11 with ME (p 0.055)
    → −0.07 with ME + licks (p 0.10). The lag-1 weight goes from −0.11 (p 0.004) to −0.04 (p 0.10) with ME.
  - Licks alone do not remove it (−0.34).
  - With ME, NE's current-reward weight turns negative (0.45 → −0.14).
- **DA's reward-history weights survive and grow with covariates.** Sum of lags 1–6: −0.21 → −0.20 with ME → −0.35
  with ME + licks (0/15 > 0). ME hardly changes DA; licks take most of DA's current-reward weight (1.23 → 0.40).
- **ME has its own reward-history kernel.** Current reward +0.91; lag 1 −0.09 (2/15 > 0, p 0.003); sum of lags 1–6
  −0.24 (1/15 > 0, p 3e-4). It grows with the lick covariate (−0.37).
- **RPE slopes.** Without covariates they match M-7. With ME + licks:
  - NE RPE | unrewarded goes to ≈ 0 in every window. This is M-7 step 2's ME result, now also with licks.
  - NE RPE | rewarded stays at 0.19–0.24 (8/9 mice, p 0.008), except in the early window (0.08, p 0.36).
  - DA's slopes are unchanged by ME and larger with licks.
  - ME's own slopes are 0.13–0.24, rising to 0.25–0.32 with licks.

## 1. Selection and n

The unit is the mouse. Each fit is per site × session (OLS). Coefficients are averaged session → site → mouse, with
Wilcoxon over mice. The mouse is the unit because the question is whether the kernel exists in animals; sites within
a mouse are not independent. The kernel fits keep `poor_model_fit` sessions, since they need no model. The RPE fits
drop them.

| step | rows (site × session × trial) | sites | sessions | mice | trials |
|---|---|---|---|---|---|
| S-4 v2 table (40 ms lick refractory, per-window licks) | | | 296 | 15 | 143,839 |
| **FIP, site rule, all sessions** (kernels without covariates, raw) | 320,656 | 38 (PL 12, latNAcc 24, medNAcc 2) | 296 | 15 | 143,839 |
|  responded | 299,386 | 38 | 296 | 15 | 134,512 |
|  kept (no auto water, not after auto water) | 294,403 | 38 | 296 | 15 | 132,257 |
|  rewards t … t−6 defined (first 6 trials out) | 290,858 | 38 | 296 | 15 | 130,665 |
| **FIP, site rule, ME sessions only** (covariate fits) | 271,706 | 36 (PL 10, latNAcc 24, medNAcc 2) | 258 | 15 | 125,439 |
|  kept, lags defined | 246,296 | 36 | 258 | 15 | 113,743 |
|  trial has ME_bottom values | 245,547 | 36 | 258 | 15 | 113,436 |
|  − poor_model_fit (7 sessions, 6 mice), RPE present (RPE fits) | 239,597 | 36 | 251 | 15 | 110,461 |
|  − flat-RPE sessions | 0 removed | | | | |
| **ME_bottom as a site** | 125,439 | 15 | 258 | 15 | |
|  kept, lags defined | 113,743 | 15 | 258 | 15 | |
|  − poor_model_fit, RPE present | 110,762 | 15 | 251 | 15 | |

Sites dropped by the site rule (< 5 sessions): 809487 PL(R) (1), 809491 latNAcc(L) (3 sessions; 2 with ME). With
ME required, 815334's two PL sites also drop (4 ME sessions each). So NE has 10 mice without covariates and 9 with.

Fits (≥ 50 trials each; `fits.csv`):

| | NE PL | DA latNAcc | ME |
|---|---|---|---|
| kernels, all sessions | 142 site-sessions (132 sessions, 12 sites, 10 mice) | 454 (296, 24, 15) | |
| kernels with covariates | 111 (106, 10, 9) | 392 (258, 24, 15) | 258 (258, 15, 15) |
| RPE slopes | 110 (105, 10, 9) | 380 (251, 24, 15) | 251 (251, 15, 15) |

Median trials per fit: about 465. medNAcc (2 mice) is in the CSVs but is not interpreted.

## 2. Raw: response by current outcome × previous 1–3 outcomes

**Figures:** `f1_raw_history_full_0_2.png` (def b, 0–2 s), `f1_raw_history_a_full_0_2.png` (def a, 0–2 s),
`f1_raw_history_data_A.png`. Patterns read t−n … t−1, where R is an earned reward and U is none (an ignored trial
counts as U). Cells need ≥ 3 trials per session. Values are mouse means ± SEM, with thin lines for individual mice.

Def b, full 0–2 s, mean over mice (`raw_history_full_0_2.csv`):

| signal | current | previous U → R | UUU → RRR |
|---|---|---|---|
| DA latNAcc (15) | rewarded | 1.33 → 1.29 | 1.31 → 1.24 |
| DA latNAcc | unrewarded | 0.14 → 0.04 | 0.18 → −0.06 |
| NE PL (10) | rewarded | 0.94 → 0.77 | 0.99 → 0.74 |
| NE PL | unrewarded | 0.48 → 0.41 | 0.51 → 0.36 |
| ME (15) | rewarded | 1.43 → 1.29 | 1.45 → 1.27 |
| ME | unrewarded | 0.50 → 0.42 | 0.55 → 0.39 |

Def a looks the same; the panels can hardly be told apart.

**Alternative explanation:** DA's pre-cue level carries a reward tail (M-12): it is higher after recent rewards. The
baseline is subtracted in both definitions, so it absorbs part of DA's history dependence on rewarded trials. That
holds for def a's baseline too. The flat rewarded DA curve may therefore be partly a baseline effect, not an absence
of history coding.

## 3. Definition a against the co-authors' code (step 2)

`m8_defa_check.py` (`defa_check.log`, `defa_check_rachel_regression.csv`):

1. **Baseline.** Our mean `data_z` over [go cue − 1, go cue) equals the asset's `data_z_<channel>_baseline` on all
   320,871 trial × channel rows that have it (296 sessions, 5 channels): max |diff| 6e-13. So signal, baseline window
   and session clock are the asset's.
2. **Regression.** Rachel's `regression_choice_time_vs_reward` (lags 0–6, no intercept), given the session's full
   trial sequence with our def-a response on kept trials, equals our `model = "no_intercept"` fits. That holds for
   1,316 site × session × window fits: same n, max |coef diff| 4e-15.
3. **Stefano's models A, B, C and his per-mouse kernels: not reproduced** (code not reachable; see above).

**Intercept matters.** Without an intercept, NE's history weights come out *positive*: lags 1–6 sum +0.49, 9/10
mice. The model then has to fit the positive mean response on unrewarded trials with the lag weights. With an
intercept they are negative (−0.26). DA is less affected, because its unrewarded response is about 0. All results
below use the intercept.

Def a kernels on all sessions (`f2_kernels_defa_all.png`, `s_all.csv`), intercept model, 0–2 s:

| | R(t) | R(t−1) | R(t−2) | sum t−1 … t−6 |
|---|---|---|---|---|
| NE PL (10) | 0.43 (10/10, p 0.002) | −0.10 (0/10, 0.002) | −0.06 (0/10, 0.002) | −0.26 (0/10, 0.002) |
| DA latNAcc (15) | 1.27 (15/15, 6e-5) | −0.05 (4/15, 0.048) | −0.06 (1/15, 1e-4) | −0.23 (1/15, 4e-4) |
| DA latNAcc, 0.33–1.5 s | 1.68 | −0.10 (2/15, 0.005) | −0.08 | −0.38 (1/15, 1e-4) |

Def b (full 0–2 s) on the same sessions: NE sum −0.27, DA −0.22. Each lag is within 0.01 of def a.

## 4. Kernels with covariates (sessions with bottom-camera ME)

Covariates come from the same trial and the same window:
- **ME:** `ME_bottom`, baseline-subtracted. For def a, its 0–2 s or 0.33–1.5 s value. For `data_A`, ME's own method-A
  window (as M-7).
- **Licks:** the licks in the window, from S-4 v2 `licks_<window>`; for `data_A`, `licks_data_A_<region>`.
- **RT:** go cue → choice lick.

Every covariate set of a site × session uses the same trials. Figure: `f3_kernels_covariates_fip.png` (def a 0–2,
def b full, def b data A). Tables: `s_cov.csv`, with changes against no covariates (per-mouse difference, Wilcoxon)
in `c_cov.csv`.

**Sum of lags 1–6** (mean over mice, p, mice > 0):

| signal, window | none | + ME | + licks | + ME + licks | + RT | + ME + licks + RT |
|---|---|---|---|---|---|---|
| NE PL, a 0–2 (9) | −0.27 (0.004; 0/9) | −0.11 (0.055) | −0.34 (0.004) | −0.07 (0.10) | −0.23 (0.008) | −0.05 (0.20) |
| NE PL, b full | −0.27 (0.004) | −0.11 (0.055) | −0.34 | −0.07 (0.10) | −0.23 | −0.05 (0.16) |
| NE PL, b late | −0.32 (0.004) | −0.14 (0.027) | −0.36 | −0.10 (0.074) | −0.26 | −0.08 (0.10) |
| NE PL, b early | −0.15 (0.039) | −0.06 (0.5) | −0.21 | −0.00 (0.65) | −0.16 | −0.01 (1) |
| NE PL, b data A | −0.32 (0.004) | −0.12 (0.055) | −0.35 | −0.09 (0.10) | −0.26 | −0.07 (0.16) |
| DA latNAcc, a 0–2 (15) | −0.22 (3e-4; 1/15) | −0.21 (6e-4) | −0.36 (6e-5) | −0.37 (6e-5) | −0.31 | −0.42 (6e-5; 0/15) |
| DA latNAcc, b full | −0.21 (4e-4) | −0.20 (0.001) | −0.35 | −0.35 (6e-5) | −0.30 | −0.40 |
| DA latNAcc, b early | **+0.23** (0.008; 12/15) | +0.22 | −0.02 (0.68) | −0.02 (0.42) | −0.05 | −0.20 (0.022) |
| DA latNAcc, b data A | −0.30 (0.003) | −0.26 (0.005) | −0.47 | −0.46 (3e-4) | −0.43 | −0.54 |

**Lag 1** (t−1):

| signal, window | none | + ME | + licks | + ME + licks |
|---|---|---|---|---|
| NE PL, a 0–2 | −0.10 (0.004; 0/9) | −0.04 (0.13) | −0.14 (0.004) | −0.02 (0.82) |
| NE PL, b data A | −0.12 (0.004) | −0.04 (0.16) | −0.14 | −0.03 (0.36) |
| DA latNAcc, a 0–2 | −0.05 (0.055; 4/15) | −0.05 (0.064) | −0.12 (4e-4) | −0.12 (4e-4) |
| DA latNAcc, b data A | −0.06 (0.11) | −0.05 (0.19) | −0.16 (0.002) | −0.15 (0.002) |

**Current reward R(t)**, a 0–2:
- NE: 0.45 → −0.14 (+ ME) → 0.15 (+ licks) → 0.09 (+ ME + licks).
- DA: 1.27 → 1.13 → 0.42 → 0.42.

**Covariate weights**, a 0–2: ME on NE +0.67 per ME SD (9/9). Licks on DA +0.13 per lick (15/15). ME on DA +0.13
alone, ≈ 0 once licks are in. Licks on NE are +0.05 alone and −0.04 with ME.

**Reading:**
- NE's history weights shrink by 60% with ME and by about 75% with ME + licks. No window keeps p < 0.05 for the
  sum with ME + licks.
- DA's do not shrink. They become more negative once licks take out the lick-driven part of the current-reward
  response.
- DA's early window (0–0.5 s) has a *positive* history sum. It disappears with licks, which suggests that animals
  lick more right after the choice when they have recently been rewarded.

**Alternative explanation for NE:** ME and NE may both be driven by one reward-history-dependent arousal or
consumption state, rather than NE being driven by movement. ME has the same kernel (section 5), so an ME covariate
removes any shared component, whatever its cause. The covariate cannot tell "NE follows movement" from "both follow
reward history". This is the same limit M-7 section 6 noted.

## 5. ME's own kernel

`f4_kernels_me.png`, `s_mes.csv`, `c_mes.csv`. 15 mice, 258 sessions. ME's def a = def b (ME has no `data_z`).

| window | R(t) | R(t−1) | R(t−2) | sum t−1 … t−6 | sum + licks | sum + RT |
|---|---|---|---|---|---|---|
| full 0–2 | 0.91 (15/15, 6e-5) | −0.09 (3/15, 0.003) | −0.04 (2/15, 0.002) | −0.24 (1/15, 3e-4) | −0.37 (0/15, 6e-5) | −0.24 |
| early 0–0.5 | 0.34 | −0.07 (0.03) | −0.01 (0.42) | −0.14 (0.012) | −0.30 | −0.18 |
| late 0.5–2 | 1.11 | −0.10 (0.003) | −0.05 | −0.27 (2e-4) | −0.35 | −0.26 |
| data A | 0.99 | −0.11 (6e-4) | −0.06 | −0.28 (1e-4) | −0.35 | −0.27 |
| 0.33–1.5 | 1.09 | −0.08 (0.012) | −0.04 | −0.23 (6e-4) | −0.34 | −0.23 |

- ME moves more after a reward that follows few recent rewards, the same shape as NE's.
- Licks take ME's current-reward weight (0.91 → 0.09) but leave the history weights, which grow.

**Alternative explanation:** ME after a reward is mostly consumption-related face and body movement. A less expected
reward (after few rewards) may simply be consumed more vigorously, or bring a larger startle or orienting movement.
That is vigor or value, not a movement "RPE". ME's kernel shows that the movement carries reward history. It does not
say why.

## 6. Within-outcome RPE slopes with the same covariates (step 4)

Model: `y ~ 1 + rewarded + RPE·rewarded + RPE·unrewarded + rt + trial_frac [+ covariates]`, as M-7. Figure:
`f5_rpe_slopes_covariates.png`. Tables: `rpe_summary.csv`, `rpe_change.csv`. Sessions: ME sessions with
`poor_model_fit` out (251).

Without covariates and with licks, these are M-7 step 2 / 3b on the ME-session subset:
- NE has 9 mice here (M-7: 10). For NE RPE | rew, full: 0.33 here vs 0.34 in M-7.
- With licks in the window: NE RPE | unrew, full 0.21 here vs 0.26 in M-7 3b. The difference is the NE subset with ME.

They are not redone here. New in M-8: ME and licks together, and def a.

| signal, term | window | none | + ME | + licks | + ME + licks |
|---|---|---|---|---|---|
| NE PL, RPE \| rew (9) | a 0–2 | 0.33 (9/9, 0.004) | 0.22 (8/9, 0.008) | 0.42 (0.004) | **0.19 (8/9, 0.008)** |
| | b early | 0.25 (0.008) | 0.12 (0.16) | 0.28 | 0.08 (0.36) |
| | b late | 0.36 | 0.26 (0.008) | 0.45 | 0.23 (0.008) |
| | b data A | 0.36 | 0.22 (0.008) | 0.43 | 0.19 (0.008) |
| NE PL, RPE \| unrew | a 0–2 | 0.16 (8/9, 0.012) | 0.03 (0.82) | 0.20 (0.004) | **0.005 (4/9, 0.65)** |
| | b full | 0.17 (0.012) | 0.03 (0.65) | 0.21 | 0.01 (0.73) |
| | b data A | 0.19 (0.02) | 0.03 (0.65) | 0.20 | 0.03 (0.73) |
| DA latNAcc, RPE \| rew (15) | a 0–2 | 0.12 (9/15, 0.25) | 0.11 (0.25) | 0.27 (0.005) | 0.27 (12/15, 0.007) |
| | b data A | 0.22 (0.14) | 0.19 | 0.41 (0.008) | 0.39 (0.01) |
| DA latNAcc, RPE \| unrew | a 0–2 | 0.37 (15/15, 6e-5) | 0.35 | 0.45 | 0.44 (15/15, 6e-5) |
| | b early | 0.04 (0.8) | 0.04 | 0.22 (0.01) | 0.21 (0.008) |
| ME, RPE \| rew (15) | a/b 0–2 | 0.17 (13/15, 0.007) | – | 0.31 (15/15, 6e-5) | – |
| ME, RPE \| unrew | a/b 0–2 | 0.21 (14/15, 0.001) | – | 0.29 (14/15, 1e-4) | – |

**Alternative explanation:** NE's RPE | rewarded survives ME + licks. That does not have to mean NE encodes RPE apart
from movement: ME and the lick count are coarse window summaries. A movement kernel with lags (M-9) or matching
(M-10) removes more of the movement than one window mean does. M-9 step 2 found NE RPE | rewarded survives its
kernels too.

## Open questions for Matt

1. **Stefano's code.** Can you give this session access to `da-ne-paper-figures` (branch `stefano-rpe-figures`), or
   export `fig/fig_bayer_glimcher.py` / `analysis/bayer_glimcher.py` into this repo? Step 2 (reproduce his per-mouse
   kernels, models A/B/C) waits on it. Our def a matches the asset's baseline and Rachel's regression exactly.
2. **Intercept.** Rachel's `regression_choice_time_vs_reward` has no intercept, and that flips NE's history weights
   positive. Which does Stefano's model A use? If none, that is worth raising with the group.
3. **Is the NE history result "explained by movement" or "shared with movement"?** One way to separate them: fit
   NE's kernel on ME's *residual* (ME minus its own reward-history kernel) as the covariate. Then only the
   reward-history-free part of movement is removed. Should this go into step 2?
4. **DA's baseline.** Should the kernel also be fit with the pre-cue level as a covariate instead of subtracted? M-12
   shows that level carries reward history. M-7 has this as its "covariate" baseline mode for RPE.
5. ME in each signal's own `data_A` window (needs the grid), as in M-7 open question 2?

## Choices I made

- **Lags 0–6, with intercept.** Taken from Rachel's function (`max_lag=6`); Stefano's lag count is unknown. The
  no-intercept variant is reported for def a only. Fewer lags (e.g. 5) would barely change anything, since lags 5–6
  are about −0.01 to −0.03. Dropping the intercept matters for NE (section 3).
- **Reward coding:** earned reward over the full trial sequence. Ignored trials, and auto-water trials (water but
  `earned_reward` 0), count as 0. The alternative is to exclude trials whose lags include an ignored or auto-water
  trial. That would change few trials (kept is 92% of trials); likely small.
- **Def a window from the choice lick** (`choice_time_in_session`), half-open [t+a, t+b), not cut at the next go
  cue; S-4 (def b) cuts at the next go cue. Def a and b agree within 0.02, so this hardly matters.
- **Def a AUC window 0.33–1.5 s, not 0.3–1.5 s.** It matches the asset's `avg_data_z_norm_*_0.33_1.5_choice` and
  S-4's `rachel_0.33_1.5` lick and ME columns. It is a window mean, not an integral (same ranking; scale × 1.17).
  Unlikely to matter.
- **Kernel fits keep `poor_model_fit` sessions** (no model is used); the RPE fits drop them (7 sessions, 6 mice). This
  follows Rachel's curation note.
- **Covariate fits only on sessions with a usable bottom camera** (site rule with `need_me=True`: NE 9 mice), and the
  same trials for every covariate set. Using all sessions for "none" would mix selection and covariate effects.
- **ME covariate for `data_A`:** ME's own method-A window (0.35–2.7 s), not the signal's (as M-7). It could matter
  for DA's data A (0.25–1.1 s).
- **Unit:** mouse (session → site → mouse), Wilcoxon over mice. Site-level averaging would count the bilateral mice
  twice.
- **Raw panels:** history patterns over the previous 1–3 *trials* (ignored = U), cells with ≥ 3 trials per session.
  Requiring responded previous trials is the alternative; it would drop a few percent of cells.
- **Minimum 50 trials per site × session fit.** It dropped nothing: every session has ≥ 147 kept trials, and the smallest fit used 141.
- **S-4 v2 default table** (40 ms refractory, per-window lick counts), method A as the data-driven window. The S-4b
  held-out windows were not run (a control).
