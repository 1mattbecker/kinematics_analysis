# Readiness vs vigor: go/no-go analysis plan

_Written 2026-11-25 on branch `kinematics-v052` (merged into `wild` 2026-11-28). Time box: two working weeks; decision due 2026-12-16._

## 1. The decision this plan serves

Is it worth building a first-author paper on the claim that readiness and vigor are separable
components of licking, with different reward-history timescales, and that pre-movement LC activity
tracks readiness rather than vigor? Three analyses answer it (A1-A3). If they pass, the FIP pose
model is trained next and the same analyses extend to DA and NE photometry. If they fail, the paper
pivots (see section 7). Nothing in this plan touches FIP data.

## 2. Constructs and measures

Constructs are named once here; claims use construct names, methods use measure names.

| Construct | Primary measure | Secondary measures |
|---|---|---|
| Readiness | `reaction_time_firstmove`: go cue to onset of the first tongue movement that starts after the cue (`latency_from_go`, `number_in_trial == 1`) | `reaction_time_cueresponse` (first bout-starting lick, <= 1 s) |
| Vigor | Amplitude-adjusted outbound speed: residual of log `out_peak_speed` regressed on log outbound amplitude (`max_distance` or `out_path_length`), fit per session | raw `out_peak_speed`, `out_mean_speed`, `out_duration` |

Why amplitude-adjusted: peak speed scales with movement amplitude (the main-sequence relation), so
raw speed mixes "how far" with "how vigorously". Report raw speed as a secondary measure so the
adjustment is visibly not driving results. Use the first movement of the trial for both constructs,
so they come from the same movement.

## 3. Where things stand (updated 2026-11-28)

**`kin_09` (A1, A2): written 2026-11-28; not yet run on real trial tables.** Code: `code/readiness_vigor.py` (trial
table, inclusion, vigor; `eph_10` uses it too) and `code/model_latents.py` (`kin_07`'s latent fetch). It reads each
session's `trials.parquet` (Code Ocean, or local copies from `export_trials_for_local.py`). A first local run rebuilt
trial outcomes from the movements' lick flags; those numbers are withdrawn (see section 9, trial types). From the
movements alone: on half the trials the first movement has no spout contact (mouse range 9-87%).

**Results already on v0.5.3 that this plan builds on:**
- `eph_03` (92 units): RT encoding survives control for every kinematic variable (87-96% of
  RT-significant units retained). Speed encoding mostly does not survive control for RT
  (`out_peak_speed` 19 -> 6 significant units, mean speed 34 -> 20, peak speed 4 -> 5). Endpoint and
  angle encoding persist, but those track choice side. Caveat for A3: `eph_03` counts spikes 0-0.2 s
  after the go cue, so on fast trials the movement starts inside the window. These are response-window
  results; the pre-cue (baseline) version is what A3 adds.
- `kin_07` (36 sessions with model fits, trial-level, FDR): previous-trial RPE predicts the speed of
  the cue-response movement (`peak_speed` median rho 0.106, `out_peak_speed` 0.068, `mean_speed`
  0.074), small but consistent across sessions. Same-trial value latents mainly predict direction
  (angle, `end_y`), which is choice. Held-out R2 for `rpe` is near zero (p_perm 0.25). `kin_07`
  does not screen reaction time, so the readiness side of A2 is new.
- `kin_04`: session drift and post-rewarded vs post-unrewarded vigor ran on all 40 sessions
  (figures only; no summary statistics printed).

**Reuse, do not rebuild:** `ephys_utils.build_trial_features` / `build_all_counts_df` (both RT
columns and `out_*` kinematics per trial), `eph_01`, `eph_03`, `eph_05`, `eph_07` bout helpers,
`PerUnitStatsRegistry`, `kin_04`'s post-reward split (the lag-1 case of A2), and `kin_07`'s
trial-latent table (`rpe`, `rpe_prev`, `q_sum`, `chosen_prob`; L/R convention validated).

**Constraints:**
1. Code Ocean only: trial tables, model latents, session bundles, spikes. All reported numbers come
   from v0.5.3 on Code Ocean; local work uses the step-7 copies.
2. v0.5.3 speed definitions differ from pre-migration ones (`peak_speed` ~9%); never compare with
   old figures.
3. Notebook numbering: `kin_08` is claimed twice in `TODO.md`; use `kin_09` and `eph_10`.

## 4. Analyses

Unit of inference: mouse. Fit per session, average sessions within mouse, test across mice
(Wilcoxon on animal means, `stats_utils`). Always show per-mouse values.

**Inclusion (all analyses):** responded trials (`animal_response` in {0, 1}) with a first movement after the cue;
exclude `spans_go_cue` trials; exclude trials whose outcome is not a task outcome (`extra_reward`: auto or manual
water; `reward_before_choice`) and the trial after each; drop RT below a physiological floor
(set it from the RT distribution's lower mode, report the choice and a sensitivity check without it);
exclude disengaged tails (end the session at the last 20-trial window with response rate >= 50%,
or reuse an existing engagement rule if one is in `behavior_utils`).

### A1. Are readiness and vigor separable trial to trial? (`kin_09` part 1)

1. Per session: Spearman r between log RT and vigor (primary measures).
2. Remove shared slow drift (satiety, engagement), then repeat: (a) residuals after a 50-trial
   running median of each measure; (b) first differences between consecutive trials.
3. Report raw, detrended and differenced r per mouse.
4. Secondary measures: same, as a robustness table.

**Pass:** detrended |r| < 0.3 (under ~10% shared variance) in most mice. A raw correlation that
mostly disappears after detrending is a pass, and is itself a finding: the coupling sits at slow
timescales.

### A2. Do they depend on reward history with different timescales? (`kin_09` part 2)

1. Per session, regress each measure (z-scored within session) on reward outcomes at lags 1-10,
   plus trial index and cumulative rewards as slow covariates. Use one shared design matrix for
   readiness and vigor so the kernels are comparable.
2. Summarize each kernel by (a) lag-1 weight / sum of weights (lag-1 dominance) and (b) the time
   constant of an exponential fit to lags 1-10.
3. Model-based version: regress each measure on `q_sum` (overall value) and previous-trial `rpe`
   from `kin_07`'s latent table. Predictions: readiness follows previous-trial outcome and RPE;
   vigor follows `q_sum`, which integrates over trials.
4. Compare across mice: paired Wilcoxon on lag-1 dominance and on time constants.

**Pass:** readiness kernel more lag-1 dominant than vigor (or vigor's time constant longer) in most
mice, significant across mice. If both kernels are flat, readiness and vigor are not
reward-modulated in this task, and that fails A2.

### A3. Does pre-movement LC activity track readiness, not vigor? (`eph_10`)

The published result uses the baseline window (-1 to 0 s before the go cue). NE tracks movement
within about 100 ms, so the window must contain no movement.

1. Rerun `eph_03`'s two partial analyses with the baseline window (-1 to 0 s before the go cue)
   instead of 0-0.2 s, using the same `AnalysisSpec` machinery.
2. Exclude trials with any tongue movement or lick in the count window (ITI bouts via the
   `eph_07`/`behavior_utils` bout helpers). Report how many trials and units remain.
3. On the clean trials: RT encoding per unit; partial RT | vigor and vigor | RT (`eph_03`'s
   machinery), with vigor as defined in section 2.
4. Compare the fraction of FDR-significant RT units and the population T distribution before and
   after exclusion.

**Pass:** RT encoding survives exclusion (most RT-significant units remain significant, or the
population T shift is preserved) and vigor | RT stays near null.

## 5. Pitfalls to guard against

- Pseudo-replication: never pool trials across sessions for a test (see `kin_07` section 3.6).
- RT near zero: spanning movements were the old source; check the bottom of the RT distribution.
- 2024 vs 2025 rigs: report results split by rig cohort if they differ.
- Speed definitions changed in v0.5.3: do not compare speed numbers with pre-migration figures.
- Selection on the outcome: fix the inclusion rules and measure definitions before looking at A2/A3.

## 6. Outputs

- `code/kin_09_readiness_vigor.ipynb` (A1, A2) and `code/eph_10_premovement_readiness.ipynb` (A3),
  following the repo's numbered-notebook conventions; reusable code goes into modules.
- Register A3's per-unit statistics in `PerUnitStatsRegistry`.
- `docs/readiness_vigor_results.md`: one page with the three verdicts, the key numbers per mouse,
  one figure each, and anything that surprised. This is the decision document.
- `CLAUDE.md` notebook tables, `CHANGELOG.md` and `TODO.md` updated.

## 7. Decision rules

| A1 | A2 | A3 | Verdict |
|---|---|---|---|
| pass | pass | pass | Go: train the FIP pose model; extend A1-A3 to DA/NE |
| pass | fail | pass | Go, narrower: paper centres on LC readiness; reward timescales become a DP5 question |
| fail | any | any | No-go on decomposition; pivot to "NE tracks movement, DA's RPE survives movement" (coordinate with the DA/NE paper first) |
| pass | pass | fail | Go on behavior; NE story moves to photometry, with movement-matched controls |

## 8. Out of scope during the time box

No FIP or photometry analysis, no pose-model training, no library changes, no environment changes,
no new repos. If something outside this list blocks an analysis,
stop and record it in the results doc instead of fixing it.

## 9. Decisions (2026-11-28)

- **Amplitude for the vigor adjustment: `amplitude`** (v0.5.3's name for `max_distance`: largest distance from
  the jaw, where the outbound phase ends). Median per-session R² of log `out_peak_speed` on it is 0.18, against
  0.60 for `out_path_length`, but path length is close to mean speed × duration and shares tracking jitter with
  the speed, so it is the secondary adjustment (`vigor_path`).
- **RT floor: 30 ms**, the trough between an early mode (0-20 ms, 1.8% of first movements) and the main mode
  (rising from ~40 ms, peak 80 ms). Check at 50 ms (3.0%).
- **Engagement:** no rule existed in `behavior_utils`; the plan's 20-trial / 50% rule is `rv.engaged_through`.
- **Trial types come from the task's record** (`trials.parquet`, data-utils `create_df_trials`): responded =
  `animal_response` in {0, 1} (the task's own judgement against the session's response window), rewarded =
  `earned_reward`. The lick/movement flags are not trial types: basic-analysis `cue_response` is the first
  bout-starting lick within a fixed 1 s of the go cue (it misses choices at 1-1.5 s, e.g. 782394 in April 2025),
  and `rewarded` marks the last lick within 0.25 s before any reward delivery, auto and manual water included, so on
  most rewarded trials it is a later lick than the choice.
- **Extra rewards** (auto and manual water) do not count as rewards. The trial and the next one are excluded;
  trial-to-trial differences do not reach across one; a trial with one among its reward-history lags is left out of
  A2's kernels. `reward_before_choice` trials are handled the same way.
- Open: no-response trials are coded 0 in A2's reward history, the same as unrewarded choices.
- Still open: whether the `kin_07` rpe_prev -> speed result holds with amplitude-adjusted vigor (`kin_09` §5,
  Code Ocean).
