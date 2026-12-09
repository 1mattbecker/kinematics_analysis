# M-7 step 3a: licks vs RPE within outcome, the raw look

> **Step 3b (2026-12-09)** reruns this on the S-4 table with a 40 ms lick refractory filter and per-window lick
> counts: `m7_step3b_licks.md`. The conclusions below stand; `bout_rate` is usable there.

_2026-12-08, branch `remote/dane-m7-step3` (from `remote/dane-m7-step2`). Question (Matt, 2026-12-06): is the RPE
term, NE's in particular, tied to licking? Everything here is within one outcome, so drinking itself cannot drive it.
Part (iii), M-10's matching, is not here._

**Code:**
- `code/dane/analysis/rpe_coding.py`, section "Step 3a" (`lick_trials`, `lick_rpe_terciles`, `lick_rpe_stats`,
  `site_lick_rpe_terms`, `run_licks`). It imports only `shared.*`; no shared file was changed.
- Driver and figures: `docs/dane_ports/m7_step3_licks_raw.py`.
- To run it: `cd code/dane && python ../../docs/dane_ports/m7_step3_licks_raw.py`. It takes about 2 min.

**Outputs** are in `/root/capsule/scratch/dane/m7/step3/`: the figures, `counts.csv`, `trials_per_mouse.csv`,
`lick_*.csv`, `terc_*.csv` and `terms_*.csv`.

## Short answer

- **Within each outcome, licking goes *down* as RPE goes up.** Within an outcome, RPE is 1 − Q_chosen (rewarded) or
  −Q_chosen (unrewarded). So high RPE means low expected value, and mice lick less when they expected less.
- **DA, NE and ME all go *up* with licks** within outcome (all mice positive in most cells).
- **So licks work against the RPE slope, not for it.** Adding lick covariates makes every RPE slope *larger*.
  - For NE on unrewarded trials (full 0–2 s) the slope goes from 0.17 to 0.26, 10/10 mice positive.
  - The lick measures therefore cannot account for NE's RPE term on unrewarded trials.
  - That fits step 2: ME, not licking, is what took NE's unrewarded RPE term to ~0. Whatever in ME follows RPE is not
    lick count or bout length.
- **ME itself rises with RPE within outcome** (13–14/15 mice), even though licking falls with RPE. Some non-lick
  movement goes up after unexpected outcomes or low-value choices.

## n at every filter

Source: S-4 table, `DANE_bilateral` + `fa56230e`. Full log: `counts.csv`.

| step | rows (site × session × trial) | sites | sessions | mice |
|---|---|---|---|---|
| **FIP, site rule** (every session with the channel counts; sites need ≥ 5 sessions) | | | | |
| session table | | 40 candidate (38 kept) | 296 | 15 |
| dropped sites (< 5 sessions): `809487 PL(R)`, `809491 latNAcc(L)` | | −2 | | |
| trials | 320,656 | 38 | 296 | 15 |
| responded | 299,386 | | | |
| minus auto water (2,568) and the trial after it (2,415) = kept | 294,403 | 38 | 296 | 15 |
| minus `poor_model_fit` (10 sessions, 8 mice; 9,949 rows) | 284,454 | 38 | 286 | 15 |
| RPE present / not flat | 284,454 (no loss) | | 286 | 15 |
| baseline and all six windows finite = analysis rows | 283,638 | 38 | 286 | 15 |
| **ME as a site** (`ME_bottom`; usable bottom camera; ≥ 5 sessions) | | | | |
| trials | 125,439 | 15 | 258 | 15 |
| kept (−1,026 auto water, −962 after) | 115,123 | | 258 | |
| minus `poor_model_fit` (7 sessions) | 112,106 | | 251 | 15 |
| all windows finite | 111,805 | 15 | 251 | 15 |
| **(i) trials** (unique session × trial of the FIP rows) | 127,704 | | 286 | 15 |
| rewarded / unrewarded | 60,046 / 67,658 | | 286 / 286 | 15 / 15 |

- **Per region in (ii):**
  - NE PL: 12 sites, 128 sessions, 10 mice.
  - DA latNAcc: 24 sites, 286 sessions, 15 mice.
  - DA medNAcc: 2 sites, 61 sessions, 2 mice. That is too few to test, so it is shown but not interpreted.
  - ME: 15 sites, 251 sessions, 15 mice.
- **No session × outcome cell had fewer than 20 trials**, so nothing was skipped. No row lacked a lick measure.
- **Trials per mouse and outcome** are in `trials_per_mouse.csv`. They range from 1,036 / 1,308 (816214, 5 sessions) to
  7,115 / 8,362 (820688, 31 sessions).

## (i) Do the lick measures follow RPE within outcome?

**Raw levels.**

| | rewarded (median) | unrewarded (median) |
|---|---|---|
| licks in 0–2 s | 10 | 2 |
| first-bout duration | 1.60 s | 0.21 s |

The two outcomes barely overlap, which is why everything below is within outcome.

**By RPE tercile** (within session and outcome; figures f1 and f2):

| | low RPE | mid RPE | high RPE |
|---|---|---|---|
| unrewarded, licks 0–2 s (mean of mouse means) | 3.1 | 2.9 | 2.6 |
| unrewarded, first-bout duration | 0.36 s | 0.33 s | 0.29 s |
| rewarded, licks 0–2 s | 10.1 | 10.0 | 9.2 |

On rewarded trials the drop is mostly in the top tercile.

Rewarded trials with ≤ 2 licks in 0–2 s:
- By tercile, low to high RPE: 1.0% (198 trials), 1.6% (312) and 5.0% (1,001).
- In 15/15 mice the high tercile has more of them than the low one.
- So on some unexpected rewards the mouse barely licks: it is unclear whether it drank.

**Per session × outcome Spearman ρ(RPE, measure), mean of mouse means (15 mice; Wilcoxon over mice; f3):**

| measure | rewarded ρ (mice > 0) | p | unrewarded ρ (mice > 0) | p |
|---|---|---|---|---|
| licks_0_2s | −0.11 (1/15) | 4e-4 | −0.17 (1/15) | 1e-4 |
| licks_to_next_cue | −0.11 (0/15) | 6e-5 | −0.16 (1/15) | 3e-4 |
| bout_licks | −0.10 (1/15) | 4e-4 | −0.17 (0/15) | 6e-5 |
| bout_duration | −0.08 (2/15) | 4e-4 | −0.12 (1/15) | 1e-4 |
| bout_rate | −0.06 (4/15) | 0.008 | −0.10 (1/15) | 1e-4 |
| bout_median_ili | +0.02 (9/15) | 0.36 | +0.10 (14/15) | 1e-4 |
| licks_other_spout | +0.11 (15/15) | 6e-5 | +0.13 (15/15) | 6e-5 |
| last_lick_after_choice | −0.08 (0/15) | 6e-5 | −0.09 (2/15) | 0.002 |

**Slopes in measure units** (per unit RPE, with RT and trial position): the signs are the same.
- licks_0_2s: −1.05 licks per unit RPE (rewarded), −0.73 (unrewarded); 0/15 and 2/15 mice positive.

**`bout_rate` has outliers.** A few bouts have an ILI near 0 (double-detected licks), giving up to 15,624 licks/s on
23 rewarded and 393 unrewarded trials. Its slopes in licks/s are unusable (p 0.8–1), but its ρ is unaffected.

**In short:** within outcome, higher RPE means fewer and shorter licking, slightly slower licking and more licks on the
other spout. This holds in nearly every mouse, in both outcomes.

**Alternative explanation:** within outcome, RPE is minus Q_chosen. So this is "licking scales with expected value"
(anticipatory or consummatory vigor), not a response to the RPE. The extra other-spout licks at high RPE fit a mouse
that is less committed to a low-value choice.

## (ii) RPE slope of DA, NE and ME without and with lick covariates

**Model.** One fit per site × session × outcome:

`window_bs ~ 1 + RPE + rt + trial_frac [+ lick covariates]`

- The same trials are used for every covariate set.
- Unit: site × session × outcome → site mean → mouse mean; Wilcoxon over mice.
- Lick covariate sets:
  - `count` = licks_0_2s
  - `bout` = bout_licks + bout_duration
  - `count+bout` = licks_0_2s + bout_duration
  - `all` = licks_0_2s, licks_to_next_cue, bout_licks, bout_duration, licks_other_spout, last_lick_after_choice
- `lick_beta` is the signal's slope on licks_0_2s alone (+ rt, trial position; z or ME per lick).
- Figures: f4 (every window and set), f5 (per mouse, Rachel 0.33–1 and full 0–2), f6 (`lick_beta`).

**Check against step 2.** The "none" column reproduces step 2's within-outcome terms (`fit_rpe_terms`, which shares the
nuisance terms across outcomes). For example, NE full 0–2: 0.335 vs 0.332 (rewarded) and 0.167 vs 0.162 (unrewarded).
DA rewarded is n.s. in both.

**Cells below:** mean over mice (mice > 0 / mice, Wilcoxon p). Mice: NE 10, DA latNAcc 15, ME 15.

| signal | outcome | window | RPE slope, no licks | + count | + count+bout | + all | change (count+bout) | slope on licks |
|---|---|---|---|---|---|---|---|---|
| NE PL | rewarded | early 0–0.5 | 0.24 (10/10, .002) | 0.27 (10/10) | 0.27 (10/10) | 0.28 (10/10) | +0.04 (8/10, .06) | +0.02 (9/10, .01) |
| NE PL | rewarded | late 0.5–2 | 0.37 (10/10, .002) | 0.44 | 0.44 | 0.43 | +0.07 (8/10, .03) | +0.03 (8/10, .01) |
| NE PL | rewarded | full 0–2 | 0.34 (10/10, .002) | 0.40 | 0.40 | 0.39 | +0.06 (8/10, .03) | +0.03 (8/10, .01) |
| NE PL | rewarded | Rachel 0.33–1 | 0.29 (10/10, .002) | 0.38 | 0.38 | 0.37 | +0.08 (9/10, .02) | +0.04 (10/10, .002) |
| NE PL | rewarded | Rachel 0.33–1.5 | 0.34 (10/10, .002) | 0.41 | 0.41 | 0.41 | +0.08 (8/10, .03) | +0.03 (8/10, .01) |
| NE PL | rewarded | data A | 0.37 (10/10, .002) | 0.44 | 0.44 | 0.42 | +0.07 (9/10, .02) | +0.03 (9/10, .004) |
| NE PL | unrewarded | early 0–0.5 | 0.15 (9/10, .01) | 0.19 (10/10) | 0.19 (10/10) | 0.19 (10/10) | +0.04 (8/10, .02) | +0.04 (10/10, .002) |
| NE PL | unrewarded | late 0.5–2 | 0.17 (7/10, .03) | 0.28 (10/10) | 0.28 (10/10) | 0.25 (10/10) | +0.11 (9/10, .004) | +0.13 (10/10, .002) |
| NE PL | unrewarded | full 0–2 | 0.17 (8/10, .01) | 0.26 (10/10) | 0.26 (10/10) | 0.23 (10/10) | +0.09 (9/10, .004) | +0.11 (10/10, .002) |
| NE PL | unrewarded | Rachel 0.33–1 | 0.12 (8/10, .04) | 0.20 (9/10) | 0.20 (9/10) | 0.18 (10/10) | +0.07 (9/10, .006) | +0.10 (10/10, .002) |
| NE PL | unrewarded | Rachel 0.33–1.5 | 0.14 (8/10, .02) | 0.24 (10/10) | 0.24 (10/10) | 0.21 (10/10) | +0.09 (9/10, .006) | +0.12 (10/10, .002) |
| NE PL | unrewarded | data A | 0.18 (9/10, .01) | 0.27 (10/10) | 0.28 (10/10) | 0.25 (10/10) | +0.09 (9/10, .004) | +0.10 (10/10, .002) |
| DA latNAcc | rewarded | early 0–0.5 | 0.26 (12/15, .05) | 0.40 (13/15) | 0.40 (13/15) | 0.42 (13/15) | +0.14 (15/15, 6e-5) | +0.13 (15/15) |
| DA latNAcc | rewarded | late 0.5–2 | 0.16 (9/15, .11) | 0.31 (12/15) | 0.31 (12/15) | 0.32 (14/15) | +0.15 (14/15, 2e-4) | +0.11 (15/15) |
| DA latNAcc | rewarded | full 0–2 | 0.19 (10/15, .07) | 0.33 (13/15, .002) | 0.33 (13/15, .002) | 0.35 (13/15, 9e-4) | +0.14 (15/15, 6e-5) | +0.12 (15/15) |
| DA latNAcc | rewarded | Rachel 0.33–1 | 0.35 (10/15, .07) | 0.57 (13/15, .002) | 0.57 (13/15, .002) | 0.61 (13/15, .001) | +0.23 (13/15, 3e-4) | +0.17 (15/15) |
| DA latNAcc | rewarded | Rachel 0.33–1.5 | 0.24 (10/15, .10) | 0.43 (13/15) | 0.43 (13/15) | 0.45 (13/15) | +0.19 (14/15, 1e-4) | +0.14 (15/15) |
| DA latNAcc | rewarded | data A | 0.33 (10/15, .08) | 0.54 (13/15) | 0.54 (13/15) | 0.57 (13/15) | +0.21 (14/15, 2e-4) | +0.17 (15/15) |
| DA latNAcc | unrewarded | early 0–0.5 | 0.06 (8/15, .49) | 0.18 (11/15, .02) | 0.18 (11/15, .02) | 0.21 (11/15, .007) | +0.12 (13/15, 3e-4) | +0.15 (15/15) |
| DA latNAcc | unrewarded | late 0.5–2 | 0.46 (15/15, 6e-5) | 0.51 | 0.50 | 0.51 | +0.04 (11/15, .007) | +0.03 (13/15, .007) |
| DA latNAcc | unrewarded | full 0–2 | 0.36 (15/15, 6e-5) | 0.42 | 0.42 | 0.43 | +0.06 (13/15, 4e-4) | +0.06 (15/15) |
| DA latNAcc | unrewarded | Rachel 0.33–1 | 0.43 (15/15, 6e-5) | 0.53 | 0.52 | 0.54 | +0.09 (13/15, 3e-4) | +0.09 (15/15) |
| DA latNAcc | unrewarded | Rachel 0.33–1.5 | 0.45 (15/15, 6e-5) | 0.52 | 0.52 | 0.53 | +0.06 (13/15, 6e-4) | +0.06 (14/15) |
| DA latNAcc | unrewarded | data A | 0.40 (15/15, 6e-5) | 0.50 | 0.49 | 0.51 | +0.09 (13/15, 3e-4) | +0.09 (15/15) |
| ME | rewarded | early 0–0.5 | 0.19 (13/15, .001) | 0.27 (15/15) | 0.27 (15/15) | 0.27 (15/15) | +0.09 (15/15, 6e-5) | +0.06 (15/15) |
| ME | rewarded | full 0–2 | 0.18 (13/15, .003) | 0.30 (15/15) | 0.30 (15/15) | 0.29 (15/15) | +0.12 (14/15, 3e-4) | +0.10 (15/15) |
| ME | rewarded | Rachel 0.33–1 | 0.16 (13/15, .02) | 0.29 (14/15) | 0.29 (15/15) | 0.28 (15/15) | +0.13 (14/15, 3e-4) | +0.09 (15/15) |
| ME | unrewarded | early 0–0.5 | 0.15 (11/15, .02) | 0.24 (15/15) | 0.24 (15/15) | 0.24 (14/15) | +0.09 (13/15, .001) | +0.12 (15/15) |
| ME | unrewarded | full 0–2 | 0.20 (14/15, 4e-4) | 0.34 (15/15) | 0.34 (15/15) | 0.32 (15/15) | +0.13 (13/15, 3e-4) | +0.17 (15/15) |
| ME | unrewarded | Rachel 0.33–1 | 0.15 (11/15, .03) | 0.31 (14/15) | 0.30 (14/15) | 0.28 (13/15) | +0.15 (13/15, 6e-4) | +0.23 (15/15) |

- ME's late, Rachel 0.33–1.5 and data A windows look the same (`terms_summary.csv`).
- Where p is not given for a with-lick column, p ≤ 0.006 (NE), ≤ 0.007 (latNAcc) or ≤ 3e-4 (ME).
- With 10 mice, the smallest Wilcoxon p is 0.002; with 15 it is 6e-5.

**Reading:**
- **NE's RPE term is not carried by licking.**
  - Licking rises NE within outcome, most clearly on unrewarded trials (0.10–0.13 z per lick after 0.33 s, 10/10 mice).
    That matches the S-4 first look.
  - But licking falls with RPE, so controlling for it raises NE's RPE slope.
  - The step-1 pattern stays and gets stronger: rewarded 0.29–0.44, unrewarded 0.18–0.28 with licks, all 10/10.
- **DA latNAcc on rewarded trials becomes significant once licks are in.**
  - Full 0–2 s goes from 0.19 (10/15, p 0.07) to 0.33 (13/15, p 0.002).
  - So step 2's "DA's rewarded RPE term is n.s." is partly licking masking it. The change is 14–15/15 mice in every
    window.
  - The early window on unrewarded trials goes the same way: 0.06 n.s. → 0.18 (11/15, p 0.02).
- **The choice of lick covariate set hardly matters.** Licks in 0–2 s alone does almost all of it, and bout measures
  add nothing beyond it.

**Alternative explanations:**
- The lick terms may be standing in for value or engagement (Q_chosen), not for motor drive. The "with licks" slope is
  then the RPE slope with part of the expected-value signal removed, not a cleaner RPE. It is the RPE given lick count,
  which is a different quantity.
- The licks are a post-outcome measure. The signal itself, or reward consumption, could drive later licking (licks are
  a mediator or collider, not only a confound). That is why M-10's matching (iii) is the covariate-free check.

## Figures

All in `/root/capsule/scratch/dane/m7/step3/`:

| file | what |
|---|---|
| `f1_lick_distributions_by_rpe.png` | pooled per-trial distributions of licks 0–2 s, bout licks, bout duration and licks to the next cue, by RPE tercile, per outcome (raw) |
| `f2_lick_measures_by_rpe_tercile.png` | per-mouse tercile means of 7 lick measures, per outcome (grey = mice, colour = mean ± SEM) |
| `f3_lick_rpe_per_mouse.png` | per-mouse ρ(RPE, measure) and slope (+ rt, trial position) per measure and outcome, with mice > 0 and p |
| `f4_rpe_slope_with_licks.png` | RPE slope per window × covariate set, region × outcome, mean ± SEM over mice |
| `f5_rpe_slope_with_licks_per_mouse.png` | per mouse: none → count+bout → all, Rachel 0.33–1 and full 0–2 |
| `f6_signal_slope_on_licks.png` | each signal's slope on licks 0–2 s within outcome, per mouse, every window |

## Open

- **Time-resolved version** of (ii) (every time point) was not done. It needs the session grid (as step 2's
  `grid_timecourse`) with per-trial lick covariates; the table holds windows only.
- **Licks counted inside each window** (e.g. licks in 0–0.5 s for the early window) are not in the S-4 table. Here
  licks_0_2s stands in for every window.
- **ME and licks together.** Is NE's unrewarded RPE term, which ME removes (step 2), removed by the part of ME that
  licking does not explain? That would be a model with ME + licks, or ME residualised on licks.
- **Rewarded trials with ≤ 2 licks** (5% of top-tercile RPE trials, 15/15 mice): did the mouse drink? Rerun without them
  as a check.
- **`bout_rate` / `bout_median_ili` outliers** (ILI near 0): a refractory filter in S-4's lick measures would fix them.
  That is a shared-file change, for Matt to decide.
- **(iii)** M-10 matching (another agent).

## Choices I made

| choice | main alternative | likely matters? |
|---|---|---|
| **Within-outcome separate fits** (`y ~ RPE + rt + trial_frac + licks`, one per outcome), not `fit_rpe_terms` with shared covariates | one joint model with lick × outcome interactions | No: "none" matches step 2 to ~0.005 |
| **Nuisance rt and trial_frac** in every fit, as step 2 | no nuisance terms | Not tested |
| **Lick covariate sets** count / bout / count+bout / all; `bout_rate` and `bout_median_ili` left out of the covariates | include them after dropping 1-lick bouts | No: count alone does nearly everything; the rate needs outlier cleaning first |
| **licks_0_2s used as the lick covariate for every window**, including early 0–0.5 s | per-window lick counts from the raw lick times | Possibly for the early window; open item |
| **(i) on the union of the FIP site-rule sessions' trials** (286 sessions, 15 mice), each trial once | per region's sessions only | No: lick behaviour does not depend on the recorded channel |
| **Averaging unit:** site × session × outcome → site → mouse; Wilcoxon over mice. (i): session × outcome → mouse | trial-pooled mixed model | Standard house unit; sign counts given |
| **Minimum 20 trials** per session × outcome cell (as the S-4 check) | 30 (step 2's grid minimum) | No: no cell was below 20 |
| **RPE terciles within session and outcome** (by rank) for the raw plots | fixed RPE bins across sessions | No for direction |
| **ME = bottom camera whole frame** (`ME_bottom`), ME as a site | side camera or whisker pad | Not tested |
| **Same trials in all windows** (every window finite, as step 2) | per-window trial sets | No (816 rows dropped of 284,454) |
| **medNAcc shown but not interpreted** (2 mice) | drop it | No |
