# New panels for the figure plan: report

_2026-12-14, Code Ocean, branch `remote/dane-figure-plan`. Computes the panels marked **new** in
`docs/dane_results/figure_plan_draft.md`: Fig 3d, 4b, 6c, 6d, 7c and the omission floor test ("Section 3 gaps",
item 3). Code: `code/dane/fig/paper_2026_12/panel_{3d,4b,6c,6d,7c,floor}.py` and `common.py` (shared helpers, no
analysis). Tables: `/root/capsule/scratch/dane/paper_panels/<panel>/`, packed as
`/root/capsule/scratch/dane_paper_panels.tar.gz`. No stage was rerun from raw data. Everything reads M-9's record
cache (`m9/cache/records.pkl`), stage 4's trial frame (`outcome_coding.load_inputs`, which reads the S-4 table) and
stage 6's `s5_rows.parquet`. Runtimes: 3d 1 min, 6d 35 s, the others under 20 s each.

The mouse is the unit throughout: trials → session mean → site mean → mouse mean. Tests are Wilcoxon signed-rank
over mice (`shared.stats.wilcoxon_animals`). Every table is long format with one row per mouse and condition (and
time, for traces), and has a `counts.csv` beside it.

## Part A: the stored-table archive

`/root/capsule/scratch/dane_tables.tar`, **2.2 GB**, uncompressed (gzip saved about 7 % on these files). It holds
`reorg`, `s4b/trial_traces.npy`, `s4b/trial_traces_keys.parquet`, `tail_deck`, `rpe_rachel`, `rpe_mock`, `rpe_psth`
and `m9/cache/records.pkl`.

**Left out of `reorg`, at Matt's decision:**
- every `cache/` folder below `reorg`:
  - `encoding_model/cache`, `precue_state/cache`
  - also, because tar's wildcard matches across folders, `trial_coupling/equiv/cache`,
    `signal_relations/equiv/old/m14/cache` and `precue_state/equiv/old/leftovers/cache`
- `encoding_model_test`, `encoding_model_equiv`, `equiv_outcome_live`, `equiv_outcome_supp_live`, `fix36_test`
- `signals_overview/equiv`

`signals_overview/contexts/recs.pkl` (597 MB) was kept. No file in `fig/`, `analysis/` or `shared/` reads any
excluded file for plotting. The only reads of those caches are the stage loaders (`load`, `load_records`,
`load_sessions`), which rebuild a missing cache from raw data.

## One thing that looks wrong, affecting 6b/6c/6d/7a/7c: Rachel's bin edge at zero

`rpe_rachel_psth.EDGES = np.r_[np.arange(-1, 0.99, 1/3), 1.001]` puts the edge meant to be 0 at about −2e-16. Bins
are right-closed, so unrewarded trials with Q_chosen = 0 (RPE exactly 0) go into **bin 3 ("0 to 0.33", the lowest
rewarded bin)** instead of bin 2:
- NE: bin 3 is 92.5 % rewarded in the mouse mean (504 of its 7,269 trials are unrewarded);
- DA: bin 3 is 90.9 % rewarded (`fig7c/counts.csv`, `rewarded_share_mean`).

I kept the bins exactly as `rpe_rachel_psth` makes them, so the new panels line up with the existing 6b/7a traces.
Every bin table has a `rewarded_share` column. If the edge is fixed, all five panels and the 6b/7a traces need to be
redrawn together. Whether Rachel's own code does the same depends on her edges; I have not checked.

---

## Fig 3d. Go-cue-aligned NE and DA, observed against the between-trial movement model

- **Computed.** Stage 3 §5's default kernel (`me_lick_iti`: bottom ME + lick rate with the choice lick kept, 12
  raised cosines, ridge fit on outcome + 3 s → next go cue − 0.5 s). Fit per site × session, predicted over the whole
  session, cut −2…6 s around each go cue at 20 Hz. This is the same fit as `rpe_psth.kernel_cue`; the script asserts
  the two agree to 1e-10 on the first session.
- **Rows.** Stage 3's rows: the 557 site × session records.
  - NE: 111 site × sessions, 10 sites, 9 mice, 106 sessions.
  - DA: 392 site × sessions, 24 sites, 15 mice, 258 sessions.
  - Trials: responded, no auto water, not after it. DA: 54,025 rewarded and 61,098 unrewarded in 258 sessions (the
    same counts as `t0_post_outcome`). NE: 22,803 and 25,084.
  - Each trial is cut at the next go cue. medNAcc is left out.
- **Table.** `fig3d/traces.parquet`: `time_s`, `signal`, `outcome` (rewarded / unrewarded / pooled), `trace`
  (observed / predicted / observed minus predicted), `mouse`, `value`, `trials_at_time`. Window means per mouse are
  in `summary.csv`, tests in `tests.csv`.
- **Main numbers** (`tests.csv`, observed − predicted, mouse mean):

  | | 0–2 s after cue | 2–6 s | −2–0 s |
  |---|---|---|---|
  | DA rewarded | +1.00 (15/15) | +0.08 (14/15) | −0.02 |
  | DA unrewarded | +0.17 (13/15, p 0.002) | −0.12 (0/15) | −0.05 (0/15) |
  | DA pooled | +0.56 (15/15) | −0.02 | −0.04 |
  | NE rewarded | +0.15 (7/9, p 0.04) | −0.03 (2/9, p 0.03) | 0.00 |
  | NE unrewarded | +0.07 (7/9, p 0.055) | −0.03 (1/9, p 0.02) | +0.01 |
  | NE pooled | +0.11 (8/9, p 0.012) | −0.03 (0/9, p 0.004) | +0.01 |

- **Against the plan.** The plan says "NE's trace is reproduced". On the mean it nearly is: over 2–6 s the remainder
  is −0.03 and the S3 §5 task-period offset is +0.04. But the observed NE peak after the cue is above the prediction
  by about 0.45 z at ~0.2 s (`quicklook.png`), and the 0–2 s remainder is +0.11 (8/9). So the kernel reproduces NE's
  level and late time course, not its early cue response. This is not a different result from S3: S3's offset
  averages go cue → outcome + 3 s, where the early excess and the later deficit cancel. The panel's caption should
  say "level", not "trace".
- **Open choice.** Go cue → outcome + 3 s windows (S3's own) would reproduce S3's offsets exactly; I used fixed
  0–2 / 2–6 s windows for the summary because the panel is cue-aligned.
- *What else could explain it:* the early NE excess may be a movement the kernel cannot extrapolate (larger, faster
  movement at the cue than between trials, as S3 §5 notes), not a non-movement response.

## Fig 4b. Outcome-aligned DA and NE out to 20 s, with lick rate and ME

- **Computed.**
  - −2…20 s from the outcome at 20 Hz, each trial cut at the next go cue (later samples NaN).
  - DA and NE z as recorded. Lick rate as in `t0_post_outcome` (40 ms refractory, choice lick kept, 0.5 s running
    mean). Bottom-camera ME.
  - Rewarded and unrewarded separately.
- **Rows.** `t0_post_outcome`'s: all 258 record sessions, responded, no auto water, not after it (54,025 rewarded,
  61,098 unrewarded). DA 24 sites / 15 mice, NE 10 sites / 9 mice / 106 sessions, lick rate and ME 15 mice.
- **Table.**
  - `fig4b/traces.parquet` (`time_s`, `signal` = DA / NE / lick rate / ME, `outcome`, `mouse`, `value`,
    `trials_at_time` per mouse).
  - `trials_at_time.parquet` (all mice together).
  - `summary.csv` (window means per mouse), `tests.csv` (rewarded − unrewarded).
- **Trials still contributing:** all trials to 5 s; then rewarded 15,176 at 10 s, 4,492 at 15 s, 1,645 at 20 s
  (unrewarded 14,014 / 3,561 / 1,195).
- **Main numbers** (rewarded − unrewarded, `tests.csv`):

  | | 2–5 s | 5–10 s | 10–20 s |
  |---|---|---|---|
  | DA | +0.45 (15/15) | +0.28 (15/15) | +0.12 (15/15) |
  | NE | +0.24 (7/9, p 0.04) | +0.08 (6/9, p 0.10) | −0.04 (3/9, p 0.13) |
  | lick rate | +0.71 (15/15) | +0.24 (14/15) | +0.08 (13/15) |
  | ME | +0.46 (15/15) | +0.18 (14/15) | +0.01 (7/15, p 0.80) |

  DA levels by window (mouse means, `summary.csv`): rewarded +0.15 / −0.03 / −0.24, unrewarded −0.31 / −0.32 / −0.36.
- **Against the plan / stage documents.**
  - n for NE is 9 mice (site rule with ME), not the 10 of S6 §1–4. Those are the sites in the records; the 296-session
    set (S6 §1) would need the raw data reloaded.
  - DA's rewarded − unrewarded difference at 10–20 s (+0.12) matches S6 §1's +0.11 at 13–20 s on the pre-cue level.
- **Not a choice, a caveat:** past 5 s only trials with long inter-trial intervals remain (28 % at 10 s, 3 % at 20 s),
  and both outcomes drift down with time. The late part of the trace describes those trials.
- *What else could explain it:* the rewarded − unrewarded difference at 10–20 s could come from which trials are
  long (after a reward the mouse may wait longer before the next trial), not only from a slow tail.

## Fig 6c. Lick rate and ME by RPE bin, choice-aligned

- **Computed.** −1…4 s from the choice, continuous (not cut, like the NE traces). Lick rate and ME as in 4b. Trials →
  session mean per bin → mouse.
- **Rows.** The NE rows of `rpe_rachel_psth.py`: stage 4's trial set, PL sites (10 sites, 9 mice, 105 sessions),
  Rachel's six bins, cells ≥ 5 trials (12 site-trial rows in 6 cells dropped). Each session × trial is counted once
  (47,221 trials).
- **Table.**
  - `fig6c/traces.parquet` (`time_s`, `measure`, `rpe_bin`, `bin_label`, `outcome`, `mean_rpe`, `mouse`, `value`,
    `trials_at_time`).
  - `bins.csv` (per mouse and bin: mean RPE, trials, rewarded share).
  - `summary.csv` (0–2 s means), `tests.csv`.
- **Main numbers** (0–2 s after the choice, mouse means, bins 0…5):

  | bins 0…5 | 0 | 1 | 2 | 3 | 4 | 5 |
  |---|---|---|---|---|---|---|
  | lick rate (licks/s) | 1.30 | 1.23 | 1.06 | 4.42 | 4.62 | 4.24 |
  | ME (SD above floor) | 1.24 | 1.25 | 1.24 | 2.08 | 2.15 | 2.16 |

  Highest − lowest bin within outcome: lick rate rewarded −0.17 (2/9, p 0.25), unrewarded −0.24 (1/9, p 0.008); ME
  rewarded +0.08 (7/9, p 0.10), unrewarded +0.00 (4/9).
- **Against the plan.** The plan's caption ("licks 0–2 s fall with RPE, −1.57 rewarded, 0/15") is S4 §2's per-trial
  slope of the lick count on continuous RPE, from 15 mice. Here, on the 9 NE mice and Rachel's bins, the rewarded lick
  rate is not monotone (4.42 / 4.62 / 4.24). Bin 3 holds the unrewarded Q = 0 trials (above), which lick less and pull
  bin 3 down. So the bin traces will not show the slope as clearly as the caption says. The ME statement (no RPE slope
  after the outcome) agrees.
- **Open choice.** The instructions said "the same rows as the NE traces", and I followed that (9 mice). The plan's n
  for this panel (15 mice, 111,805 trials) is the full stage 4 set. Using all 15 mice is a one-line change
  (`cm.rachel_rows("PL")` → all regions, deduplicated), but then the panel no longer sits on the NE traces' trials.
- *What else could explain it:* the rewarded lick-rate differences between bins are within about 0.4 licks/s of a
  4–5 licks/s response, and could follow from session composition (bins drawn from different parts of sessions)
  rather than expectation.

## Fig 6d. The movement control on traces (NE)

- **Computed.**
  - Choice-aligned NE (−1…4 s, continuous) for the lowest and highest bin of each outcome group: unrewarded bins 0
    and 2, rewarded bins 3 and 5.
  - Three traces: observed (as recorded), the between-trial kernel's prediction (as in 3d), and the remainder.
- **Rows.** As 6c (NE rows of `rpe_rachel_psth`), restricted to bins 0, 2, 3, 5: 31,692 trials (33,161 site-trial
  rows), 10 sites, 9 mice, 105 sessions.
- **Table.** `fig6d/traces.parquet` (`time_s`, `outcome`, `bin` low/high, `rpe_bin`, `trace` observed / predicted /
  remainder, `mouse`, `value`, `trials_at_time`), `summary.csv`, `tests.csv`, `bins.csv`.
- **Main numbers** (0–2 s after the choice, high − low bin, `tests.csv`):

  | | observed | predicted | remainder |
  |---|---|---|---|
  | rewarded | +0.20 (9/9, p 0.004) | +0.08 (8/9, p 0.07) | +0.12 (8/9, p 0.02) |
  | unrewarded | +0.09 (9/9, p 0.004) | +0.04 (6/9, p 0.055) | +0.05 (7/9, p 0.02) |

  The kernel's prediction carries about 40 % of the bin difference in both outcomes. That fits the plan's "about a
  third" (S4 §4, rewarded `post` 0.291 → 0.187 with the kernel, 36 %), on a different measure.
- **Disagreement:** none beyond the bin-3 issue (bin 3 is 92.5 % rewarded).
- *What else could explain it:* the remainder is only what a linear kernel learned between trials leaves; a movement
  response that is larger in the task than between trials stays in it (see 3d).

## Fig 7c. Pre-cue level and held-out tail by RPE bin

- **Computed.**
  - Per bin: mean pre-cue level (−1…0 s before the go cue, as recorded) and mean held-out tail at the cue (stage 6
    `tail_cue`), on the same trials.
  - The tail has no intercept, so both are also given with the site × session mean removed (as `fig_tail_deck.t6`).
    I added these columns; the plan did not ask for them.
- **Rows.** The rows of Fig 7a / 6b (`rpe_rachel_psth`): DA latNAcc 24 sites, 15 mice, 251 sessions, 111,756 trials
  (167,692 site-trial rows). NE PL 10 sites, 9 mice, 105 sessions, 47,221 trials. Every row has a `tail_cue`
  (0 lost). The pre-cue values equal stage 6's `pre` (asserted).
- **Table.** `fig7c/summary.csv` (`signal`, `rpe_bin`, `bin_label`, `outcome`, `mouse`, `mean_rpe`, `rewarded_share`,
  `precue`, `tail`, `precue_session_mean_removed`, `tail_session_mean_removed`, `trials`, `sessions`, `sites`);
  `tests.csv`.
- **Main numbers** (highest − lowest RPE bin within outcome):

  | | pre-cue | tail | pre-cue, session mean removed | tail, session mean removed |
  |---|---|---|---|---|
  | DA rewarded | −0.33 (0/15) | −0.29 (0/15) | −0.33 | −0.29 |
  | DA unrewarded | −0.38 (0/15) | −0.34 (0/15) | −0.38 | −0.33 |
  | NE rewarded | −0.04 (3/9, p 0.25) | −0.06 (4/9, p 0.20) | | |
  | NE unrewarded | −0.07 (1/9, p 0.04) | −0.07 (3/9, p 0.10) | | |

  The tail gives 88 % of DA's pre-cue difference in each outcome (my arithmetic). The DA pre-cue differences equal
  the plan's +0.33 / +0.38 (high − low expectation, sign reversed). By bin, after removing the session mean: DA
  pre-cue +0.25 / +0.02 / −0.14 / +0.22 / +0.04 / −0.11, tail +0.20 / +0.03 / −0.14 / +0.18 / +0.05 / −0.11.
- **Against the plan.** Nothing. On the raw scale the tail sits about 0.2–0.25 z above the pre-cue level for DA
  because it has no intercept; that is why the session-mean-removed columns exist.
- **Open choice.** Which scale to draw: raw (pre-cue as recorded, tail on its own zero) or both with the session mean
  removed (comparable). I would draw the session-mean-removed pair.
- *What else could explain it:* the tail is built from reward times and Q from rewards, so agreement by bin does not
  separate recency of reward from value (S6 §5).

## Omission floor test (section 3 gap 3)

- **Computed.** Unrewarded trials. Per trial:
  - `tail`: the held-out tail at the outcome (stage 6 `tail_win`: kernels fitted without the trial's session, from
    outcomes before the current go cue − 1 s, evaluated at the outcome + 1 s, the centre of the 0–2 s window);
  - `before`: the level just before the outcome (S-4 `baseline_preoutcome`, −0.2…0 s);
  - DA `minimum`: minimum of DA 0–2 s after the outcome, as recorded, cut at the next go cue;
  - `drop` = minimum − before. ME: the 0–2 s mean (`full_0_2`) and the change from before, binned on ME's own tail.

  Bins: tail quintiles within mouse; then tail terciles within mouse × Q_chosen terciles within mouse × tail tercile.
- **Rows.** Stage 6 §5's comparison rows (`s5_ok`, 110,461 trials, 251 sessions), unrewarded: 58,466 trials. DA
  87,282 site-trial rows (24 sites, 15 mice); ME 58,466 (15 mice). No row lost after that.
- **Table.**
  - `floor/summary_tail_quintiles.csv` and `summary_tail_by_q.csv`: `signal`, bins, `mouse`, `tail`, `before`,
    `response` (DA minimum or ME 0–2 s mean; named in `response_measure`), `response_minus_before` (drop or change),
    `Q_chosen`, `trials`, `sessions`, `sites`.
  - `slopes.csv`: per mouse, OLS over the five bins.
  - `tests.csv`.
- **Main numbers, DA by tail quintile** (mouse means, quintile 0 → 4):

  | | Q1 | Q2 | Q3 | Q4 | Q5 | Q5 − Q1 |
  |---|---|---|---|---|---|---|
  | tail | −0.22 | −0.13 | −0.05 | +0.05 | +0.22 | +0.44 (15/15) |
  | level before the outcome | +0.62 | +0.69 | +0.73 | +0.79 | +0.96 | +0.34 (15/15) |
  | minimum 0–2 s | −0.88 | −0.89 | −0.90 | −0.88 | −0.84 | +0.04 (9/15, p 0.08) |
  | drop | −1.49 | −1.58 | −1.63 | −1.68 | −1.80 | −0.30 (0/15) |

  - Slopes over the five bins, per mouse: minimum on tail +0.07 (9/15, p 0.12; differs from 1 in 15/15), level before
    on tail +0.79 (15/15), drop on tail −0.72 (2/15, p 3e-4).
  - **Reading:** the minimum is the same in every tail bin; the drop grows with the starting level. This is the
    "common floor" pattern, not "a fixed response added to the tail".
- **Q within tail tercile (DA).**
  - High − low Q tercile, averaged over tail terciles: Q_chosen +0.41, tail +0.06 (the tail barely changes, as
    intended), level before +0.07 (10/15, p 0.14), minimum −0.02 (2/15, p 0.003), drop −0.09 (4/15, p 0.07).
  - With the starting level held, higher expectation (lower RPE) gives a minimum lower by 0.02 z. That is in the
    direction of RPE coding and small next to the 0.44 z tail range over which the minimum does not move.
- **ME (0–2 s mean in place of the minimum, ME's own tail):**
  - Q5 − Q1: tail +0.30, before −0.03 (n.s.), 0–2 s mean +0.08 (11/15, p 0.015), change +0.11 (10/15, p 0.09). ME's
    0–2 s level follows its tail partly (slope +0.27, 12/15).
  - Within tail tercile, high − low Q: before −0.14 (1/15, p 4e-4), 0–2 s mean −0.02 (n.s.), change +0.12 (12/15,
    p 0.003). So ME's "RPE-like" change after an omission comes from its level before the outcome, not from the
    response.
- **Against the plan / stage documents.** S6 §5 and `README.md` call the tail-removed slope (DA unrewarded +0.17) "the
  cleanest of the three". This test finds that DA's omission minimum does not follow the tail-predicted level (slope
  0.07, not 1). Subtracting the tail therefore assumes an additivity the data do not show at the minimum. Fig 7's
  provisional reading (a common level after an omission) agrees with this table.
- **Open choices.**
  1. *Tail at the outcome:* I used `tail_win` (outcome + 1 s, the 0–2 s window centre) because `s5_rows` stores no
     tail at the outcome itself. On these rows `tail_win` − `tail_cue` is −0.05 z on average (SD 0.06), and the two
     correlate at r 0.97, so the bins would barely change. `tail_cue` is the other stored option.
  2. *"Level just before the outcome":* −0.2…0 s before the outcome sits inside the go-cue response for DA (+0.6 to
     +0.96 z here), so `drop` is measured from the cue-response level, not from the level the tail set. The pre-cue
     level (−1…0 s before the go cue) is the alternative and would separate the tail from the cue response. I kept
     the instruction's definition. The minimum itself does not depend on this choice, and the floor reading rests on
     the minimum.
  3. Bins pool a mouse's sessions and sites. Signals are z-scored per session and the tail has no session intercept,
     so session offsets add noise to the bins and do not bias them.
- *What else could explain it:*
  - a true floor in the sensor or the z-scored signal (a lower limit on dF/F) gives the same flat minimum as a
    biological common level;
  - the minimum of a noisy trace is biased downward by noise, which differs little across tail bins and cannot by
    itself make the minimum flat while the level before rises by 0.34.

---

## Choices I made

| Choice | Alternative | Likely matters? |
|---|---|---|
| Kernel for 3d and 6d: stage 3 §5 default, via `common.kernel_prediction` (checked equal to `rpe_psth.kernel_cue`) | the clean fit set | For NE's early excess, possibly (S3: clean transfer R² lower); not for DA's offset |
| 3d: trials cut at the next go cue; trials = `kept` responded | no cut (pre-cue samples of the next trial enter at 4–6 s) | Little before 5 s |
| 3d summary windows 0–2 and 2–6 s after the cue | S3's go cue → outcome + 3 s | Changes the NE number from +0.11 to about S3's +0.04 |
| 4b: sites = the records' (site rule with ME), NE 9 mice | S6 §1's 296 sessions, NE 10 mice | Needs raw data; small |
| 6c/6d/7c: Rachel's bins kept with the −2e-16 edge | edge at exactly 0 | Moves ~7–9 % of bin 3's trials to bin 2; matters for the lowest rewarded bin |
| 6c: the 9 NE mice (as instructed) | all 15 mice of stage 4 | n; the panel's alignment with 6b |
| 6c/6d traces continuous (not cut at the next go cue), as Rachel's | cut | None within 4 s for most trials |
| 7c: session-mean-removed columns added | raw only | Needed to compare tail and level on one scale |
| Floor: `tail_win` as the tail at the outcome | `tail_cue` | Small |
| Floor: "before" = −0.2…0 s before the outcome | pre-cue level | Changes `drop`, not the minimum |
| Floor: ME binned on its own tail | on DA's tail | Changes what the ME rows test |
| Tests: highest − lowest bin, Wilcoxon over mice; floor also per-mouse OLS slopes over the five bins | trial-level models | Summary only |
