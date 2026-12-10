# Consolidation checks E1 and E2 (2026-12-10)

Two checks from `docs/dane_consolidation.md` section 7. Script: `docs/dane_ports/c1_ne_precue_check.py`
(run from `code/dane`, ~75 s). Output: `/root/capsule/scratch/dane/consolidation/c1/`. Not a module; it
reuses M-8's and M-10's functions without changing them.

## Trial set

One fixed set for everything (M-10 step 2's): site rule on sessions with usable bottom-camera ME, kept
trials, `poor_model_fit` out, RPE present.

| step | sessions | trials | mice |
|---|---|---|---|
| sessions with usable ME | 258 | 125,439 | 15 |
| kept (responded, no auto water, not after auto water) | 258 | 115,123 | 15 |
| `poor_model_fit` out (7 sessions) | 251 | 112,106 | 15 |
| with ME window values (301 trials out) | 251 | 111,805 | 15 |

NE (PL): 9 mice, 10 sites, 105 sessions, 47,233 trials. DA (latNAcc): 15 mice, 24 sites, 251 sessions.
ME: 15 mice. Model per site × session (≥ 50 trials): `y ~ 1 + rewarded + RPE·rewarded + RPE·(1−rewarded)
+ rt + trial_frac [+ covariates]`; session → site → mouse; Wilcoxon over mice. Window 0–2 s after the
outcome unless stated. Pre-cue level = mean −1…0 s before the go cue.

## E1. Where the within-outcome RPE slope lives

Slope on RPE, no movement covariate (mouse mean; mice > 0):

| | pre-cue level | post-outcome level (raw) | post − pre (subtracted) |
|---|---|---|---|
| NE, unrewarded | −0.09 (2/9) | +0.09 (8/9) | +0.18 (8/9) |
| NE, rewarded | −0.07 (2/9) | +0.26 (9/9) | +0.33 (9/9) |
| ME, unrewarded | −0.22 (0/15) | +0.00 (6/15) | +0.22 (14/15) |
| ME, rewarded | −0.14 (1/15) | +0.02 (8/15) | +0.15 (13/15) |
| DA, unrewarded | −0.50 (0/15) | −0.12 (4/15) | +0.38 (15/15) |
| DA, rewarded | −0.49 (0/15) | −0.36 (5/15) | +0.13 (10/15) |

- **ME after the outcome does not depend on RPE within outcome.** Its slope under subtraction is its
  pre-cue level, sign flipped. So every ME control of RPE coding so far was a control for pre-cue
  movement.
- **NE, unrewarded.** Half of the subtracted slope is the pre-cue level, half the post-outcome level.

NE slopes with movement covariates (unrewarded / rewarded):

| covariates | subtracted | raw level | pre-cue NE as covariate |
|---|---|---|---|
| none | 0.18 / 0.33 | 0.09 / 0.26 | 0.11 / 0.28 |
| ME change (M-7, M-8) | 0.04 / 0.23 | 0.04 / 0.23 | 0.05 / 0.24 |
| ME post level | 0.19 / 0.33 | 0.11 / 0.26 | 0.12 / 0.28 |
| ME pre-cue | 0.01 / 0.22 | 0.11 / 0.28 | 0.09 / 0.27 |
| ME post + pre-cue | 0.02 / 0.22 | 0.12 / 0.27 | 0.10 / 0.26 |
| ME post + pre-cue + licks | 0.00 / 0.18 | 0.10 / 0.22 | 0.08 / 0.21 |

Unrewarded with ME post + pre-cue + licks: subtracted 4/9 mice > 0 (p .65); raw 8/9 (p .008); pre-cue
covariate 8/9 (p .008). Rewarded: 8/9 or 9/9 in every cell.

The identity for the unrewarded slope (per session exact to 1e-13; mouse means):
change = −Σ gain × ME's own slope.

| covariate | gain on NE (subtracted) | ME's own RPE slope | contribution |
|---|---|---|---|
| ME change | +0.66 | +0.22 | −0.14 |
| ME post level (with pre-cue in the model) | +0.62 | −0.03 | +0.02 |
| ME pre-cue (with post in the model) | −0.72 | −0.25 | −0.18 |

Matching (CEM within session × outcome, slope on RPE; unrewarded, subtracted):

| matched on | trials kept | pre-cue ME imbalance (SD) before → after | NE slope unmatched → matched |
|---|---|---|---|
| post-outcome ME, early q5 × late q5 (M-10) | 89% | −0.26 → −0.26 | 0.235 → 0.228 (9/9) |
| pre-cue ME, q5 | 99.9% | −0.26 → +0.03 | 0.235 → 0.040 (7/9, p .36) |
| pre-cue q3 × early q3 × late q3 | 83% | −0.26 → +0.02 | 0.232 → 0.061 (5/9, p .50) |

Rewarded, subtracted: 0.386 → 0.363 / 0.235 / 0.234 (all 9/9). Raw NE level: unrewarded 0.14 → 0.15–0.16,
rewarded 0.31 → 0.23–0.31 (all 9/9). NE's pre-cue level slope changes sign once pre-cue ME is matched
(−0.10 → +0.11, 7/9, p .055).

What this settles:

1. The covariate (M-7, M-8, M-9) and matching (M-10) results disagreed because they used different ME
   measures. M-10 matched on post-outcome ME, which carries no RPE dependence. Matched on pre-cue ME,
   matching gives the covariate result.
2. NE's rewarded RPE slope is a post-outcome effect. It is in the raw level (0.26), no ME covariate changes
   it, and 0.18–0.22 remains with licks in every convention.
3. NE's unrewarded RPE slope is not an outcome-locked change beyond pre-cue movement: the change (post −
   pre) is 0.00–0.04 once pre-cue ME is in. What remains is a level difference: at equal movement NE is
   ~0.1 z per unit RPE higher on low-Q_chosen trials, before the cue (+0.10) and after the outcome
   (+0.10–0.12). Whether to call that RPE coding depends on the baseline convention.

Alternatives: (a) the pre-cue differences are carry-over from the previous trial (Q_chosen is high after
rewards; ME and NE may still be settling at the next cue), which this check does not separate from a
value-related state; (b) the level difference at equal ME could come from ME missing a movement that
differs by Q (licking before the cue is not in the model).

Nuisance without `rt`: same pattern, slopes ~0.03–0.04 larger (unrewarded subtracted 0.22 → 0.02 with
ME + pre-cue + licks; raw 0.11 → 0.10, 9/9). Early (0–0.5 s) and late (0.5–2 s) windows: same pattern;
the unrewarded raw slope is mostly late (0.04 early, 0.11 late).

DA for reference: no ME covariate or ME matching changes DA's slopes (unrewarded subtracted 0.38 →
0.35–0.37; matched 0.30 → 0.28–0.31). DA's convention dependence (already known) is large: the unrewarded
slope of 0.38 under subtraction is a pre-cue level slope of −0.50 against a post-outcome slope of −0.12.

## E2. Reward-history kernel by current outcome

`y ~ 1 + R1..R6 [+ covariates]` on rewarded and on unrewarded trials separately (≥ 30 trials); pooled as
M-8 (`+ R0`). Sum of lags 1–6, subtracted response (mouse mean; mice > 0; Wilcoxon p):

| NE | pooled | rewarded | unrewarded |
|---|---|---|---|
| none | −0.27 (0/9, .004) | −0.34 (0/9, .004) | −0.23 (1/9, .008) |
| ME change (M-8) | −0.11 (1/9, .055) | −0.20 (0/9, .004) | −0.04 (3/9, .43) |
| ME change + licks (M-8) | −0.07 (1/9, .098) | −0.14 (1/9, .008) | −0.02 (3/9, .57) |
| ME post + pre-cue + licks | −0.06 (3/9, .20) | −0.12 (1/9, .008) | −0.00 (3/9, .82) |

Fits: NE 110 site × sessions (23,264 rewarded and 25,716 unrewarded trials), 9 mice. The pooled rows
reproduce M-8 (−0.27 → −0.11 → −0.07).

- M-8's "NE loses its reward-history dependence with ME + licks" is the average of two cases: gone on
  unrewarded trials, reduced by ~60% but present on rewarded trials. Same pattern as the RPE slopes.
- On the raw level the dependence stays in both outcomes with ME + pre-cue + licks (rewarded −0.21,
  unrewarded −0.13, both 0/9 > 0, p .004). Same convention dependence as E1.
- ME's own history dependence is also pre-cue: subtracted −0.24 (1/15), raw post level −0.04 (5/15, n.s.).
- DA: subtracted −0.21 pooled, −0.13 rewarded (n.s.), −0.29 unrewarded (0/15); ME does not change it;
  licks make it more negative. Raw level: +0.33 (sign flips with the convention, as known).

Alternative: with ~210–230 trials per outcome per session and six lags plus up to three covariates, the
split fits are noisier than the pooled ones; the rewarded/unrewarded difference rests on 9 mice.

## Choices I made

- Trial set: M-10 step 2's (needs ME in every session). Alternative: M-7's pair set. Matters for exact
  numbers (the plan notes the two sets differ for the NE unrewarded ME effect), probably not for the pattern.
- Pre-cue level = −1…0 s before the go cue (the S-4 table's `baseline_precue`). Not varied.
- Window 0–2 s primary; early and late also run. Not varied further.
- Nuisance `rt + trial_frac` primary (M-7's), `trial_frac` alone also run. Small difference.
- ME pre-cue matched in quintiles; with post-outcome ME in terciles. Coarser bins leave more residual
  imbalance; balance after matching is reported.
- Split-kernel minimum 30 trials per outcome per session. No session was dropped by it.
- Licks covariate = lick count in the response window. Pre-cue licks are not in any model here.
