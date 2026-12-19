# DA/NE paper: movement analysis modules, plan and status

_Branch `remote/dane-movement` of `kinematics_analysis`. Drafted 2026-12-03, placed here 2026-12-04._

> **2026-12-10:** a review of this work as a whole, with a proposed smaller set of analyses, is in
> `docs/dane_consolidation.md` (branch `remote/dane-consolidation`; a proposal, not yet agreed).

## Reorganization status (branch `remote/dane-consolidation`, started 2026-12-10)

Rules: `code/dane/README.md`, "Layout after the 2026-12 reorganization". One branch per item
(`remote/dane-c-<name>`), merged here with `--no-ff` after review.

| Item | What | Status |
|---|---|---|
| R-0 `shared` | `trial_model`, `matching`, `movement_kernel`, mask and basis in `task_model` | merged 2026-12-10; 71 of 71 comparisons with the old code within 1e-10 (`docs/dane_reorg/equiv_shared.csv`) |
| R-1 `signals_overview` | stage 1 | merged 2026-12-11; check passed; fix round merged 2026-12-12 (instructed-bout baseline before the go cue, auto-water bouts dropped, legacy kept; responses move ≤ 0.07, no p crosses 0.05) |
| R-2 `signal_relations` | stage 2 | merged 2026-12-11; 444 of 446 columns within 1e-10 (2 are a float32 null stored as text). New: outside lick bouts DA–NE r is 0.03 (n.s.), NE–ME 0.46. Independent check passed 2026-12-11 (`check_stage2.md`); text corrections applied; fix round merged 2026-12-12 (pair colours, settings.json) |
| R-3 `encoding_model` | stage 3 | merged 2026-12-12 (83/83). NE is mostly movement (ME added last 0.24 R²), DA mostly task (events added last 0.11); DA–NE covariance is shared with task and ME alike, whichever enters first takes it; residual r after task 0.008. Check passed; fix round merged 2026-12-12 (between-trial kernel on four fit sets: DA offset holds in all, transfer R² depends on the fit set) |
| R-4 `outcome_coding` | stage 4; adds the unsubtracted slope time course, the pair-set vs site-rule trace, E3 | merged 2026-12-11; check passed; fix round merged 2026-12-12: 28 of 28 comparisons run live, colours, time course rewritten (RT > 0.3 s on both alignments). M-11 decoding merged 2026-12-12 as `outcome_coding_supp.py` (15/15; rewarded gain needs the pre-cue subtraction) |
| R-5 `trial_coupling` | stage 5; adds pre-cue / post-outcome / change coupling | merged 2026-12-11; 210 of 210 columns within 1e-10. At 0–2 s about two thirds of the change coupling involves the pre-cue levels; at 0.33–1 s it is in the responses. Check passed; fix round merged 2026-12-12 (output folder, figures) |
| R-6 `precue_state` | stage 6, its own result; adds the previous-trial carry-over check | merged 2026-12-11 (104/104; carry-over: the outcome tail in seconds takes DA's pre-cue RPE slope from −0.52 to −0.08, ME's from −0.21 to −0.04; NE has no tail; check passed; fix round merged 2026-12-12; main file 3,305 lines, split not mechanical) |
| R-7 retirement | old modules to `analysis/legacy/`, step reports to `docs/dane_ports/archive/` | deferred 2026-12-12 at Matt's request (focus on results); old modules stay in place. Script ready: scratchpad `retire.py` |

## After consolidation (started 2026-12-15)

Base: `remote/dane-movement`. On 2026-12-15 (Matt's approval) it took, each with `--no-ff`:
`remote/dane-consolidation` (the six stages), `remote/dane-r-iti-reel` (which contains the deck figures, the WIP
tail/RPE figures, the figure plan and paper panels, and the ITI reel) and `remote/dane-r-reward-time`.
New work: one branch per item from this base (`remote/dane-r-<name>`), built and checked by agents, science
reviewed in the main session, merged here with `--no-ff`. Decks and the offline copy are **not** regenerated
until the figure organization is decided (Matt 2026-12-15); the stop point is the rerun of the six stages (I-5).

### Additions (Matt 2026-12-15)

| ID | What | Where | Decisions | Status |
|---|---|---|---|---|
| A-1 `iso_control` | Iso channel and the uncorrected sensor trace through the movement views, the stage 3 model and the stage 6 tail | new `shared/iso.py`, `analysis/iso_control.py` (control analyses live here; correction-method work stays in `fip-controls`) | location agreed | done: merged 2026-12-16 (`7bd1046`); rerun in I-5, 39 tables identical |
| A-2 no-movement events | random between-trial times with no ME onset and no lick, as a fourth between-trial event type in the DA, NE and ME panels | stage 1 `signals_overview` (`movement_contexts`) | exclusion window = the window the other event types use; matched to ME onsets without licking on time since the last outcome and time in session | done: merged 2026-12-16 (`bc5fc36`); rerun in I-5, equal to the builder's run |
| A-3 reverse model | ME predicted from task events, licks and lagged DA vs NE | stage 3 `encoding_model`, new section | licks in the base model | done: merged 2026-12-16 (`a463679`); rerun in I-5, equal to the builder's run |
| A-4 opposite fit window | movement kernels fit inside trials, tested between trials (2 x 2 with the existing fit) for the forward and the reverse model | stage 3 `encoding_model`, `kernel` section | done: merged 2026-12-16 with A-3 (`a463679`); rerun in I-5, equal to the builder's run |

### Integration of the work since consolidation

| ID | Item | Disposition | Status |
|---|---|---|---|
| I-1 | branches and merges (above); two local-only branches pushed | done 2026-12-15 | done |
| I-2 | WIP tail figures (`fig/wip_2026_12_14`: value slope with movement covariates, go-cue traces by Q, variance table, post-outcome licking and ME, "what the tail is") | into stage 6 (`precue_state_supp`) per `REFACTOR_PLAN.md`, with `Settings`, counts, equivalence with the WIP numbers | done: merged 2026-12-16 (`9b81dcf`, stage 6 supp; `215222d`, stage 6 wording) |
| I-3 | WIP RPE figures (Rachel's PSTH recipe, PSTHs by RPE third), the RPE regrouping `fe60110`, paper panels 3d / 4b / 6c / 6d / 7c | analysis into stage 4 (`outcome_coding_supp`); panels stay in `fig/paper_2026_12` and read stored tables | done: merged 2026-12-16 (`2c1ec72`) |
| I-4 | omission floor test (`fig/paper_2026_12/panel_floor.py`) and the outcome response by time since the last reward (`docs/dane_ports/m12l3_*`): one finding, the DA omission dip follows the starting level sub-additively (floor-like) | one supporting section in stage 4 | done: merged 2026-12-16 with I-3 (`2c1ec72`); stage 6 wording `215222d` |
| I-5 | rerun the six stages from the integrated base; results documents regenerated; the inconsistencies of `figure_plan_draft.md` section 8 resolved | after A-1..A-4 and I-2..I-4 | done 2026-12-17 on `remote/dane-r-rerun` (not merged): snapshot `scratch/dane/reorg_snapshot_2026-12-13/`; every stored table identical or extended with unchanged old rows; new tables equal the builders' runs (`docs/dane_reorg/compare_rerun_2026_12_17.csv`); paper panels 6c / 6d / 7c / floor equal; document numbers checked (`check_doc_numbers_2026_12_17.csv`); section 8 of the figure plan marked resolved / open |
| I-6 | figure organization, decks, offline copy | waits for Matt after I-5 | on hold |
| I-7 | ITI transient reel (`analysis/iti_transient_events.py`, `make_transient_reel.py`) | stays as is (exploratory; not a stage) | kept |
| I-8 | R-7 retirement, deleting merged `remote/dane-c-*` branches and agent worktrees, new handoff note | after I-5, with Matt's review | branches and worktrees done 2026-12-17 (approved by Matt): 30 merged `remote/dane-c-*` / `remote/dane-r-*` branches deleted locally and on GitHub, 21 of 27 agent worktrees removed, all recorded in `docs/dane_reorg/branch_ledger_2026-12-17.md` (tips, merge commits, scratch manifest; scratch kept). Left: 6 worktrees locked by the running session, with their local branch names (remove when the session ends); `remote/dane-figure-plan` merged the same day (`6cf5a8a`) and kept with `dane-consolidation`, `dane-deck-figures`, `dane-wip-tail-rpe-figs` until figures are settled. R-7 retirement and the handoff note: still to do |
| I-9 | figure-plan analyses on the capsule: rerun of `panel_ne_partition`, `panel_joint`, `panel_laterality`, `panel_switch`, `panel_su_compare` (laptop numbers checked); switch against stay and laterality into the stages as supporting controls; one lick-rate rule | stage 4 `outcome_coding_supp` section `switch` (outcome response, traces, next switch); stage 6 `precue_state_supp` T8 `switch_precue`, T9 `laterality`, T5 gains panel 4b's view; `shared/switch.py` (`trial_outcomes` moved from `precue_state.py`); panels switch / laterality / 4b read stored tables; lick rate per 50 ms bin is the default in both stages (`LEGACY_LICK_SMOOTH`) | done 2026-12-17; merged into `remote/dane-movement` as `c32e77a` and both supporting scripts rerun into `scratch/dane/reorg/` from that commit (`docs/dane_reorg/compare_rerun_i9_2026_12_17.csv`: 120 earlier tables identical, 6 changed only in their lick-rate rows, 43 new, the new ones identical to the builder's; copies from before in `scratch/dane/reorg_before_i9_2026-12-17/`). Rerun: every laptop number of figure plan sections 12, 13, 15 and the NE partition reproduces, except (a) Su comparison part 3 (ΔL slopes: NE rewarded 0.29 → 0.30, NE unrewarded p 0.012 → 0.008, DA all 0.27 → 0.26, DA unrewarded p 0.026 → 0.015; per-session logistic fits near separation, 2 sessions singular and 11 not converged under statsmodels 0.15 here, so library/BLAS differences) and (b) section 15's raw switch percentages (8.7 %, 11 % / 6 %, Q 0.44), computed outside the script (capsule: 9.1 % of stage 4 trials, 11.8 % / 6.1 %, Q 0.43 trials pooled; 0.81 / 1.20 and 0.07 / 0.51 reproduce with trials pooled within mouse). Equivalence `docs/dane_reorg/equiv_figplan_analyses.csv`: moved tables and panel outputs identical; 106 pre-existing supporting tables of stages 4 and 6 identical; lick-rate rows changed as listed. Outputs `scratch/dane/r_figplan/`. Fix round after the independent check (`docs/dane_reorg/check_figplan_analyses.md`, merged; 2026-12-17): the checker's numbers reproduce as rows of the sections (new tables only, every earlier table identical). Three statements changed: (1) DA's switch × reward is stated "relative to the model's RPE": smaller on the first trial after a switch (−0.24; −0.14 to −0.16 matched on Q_chosen and the previous outcome; about a third of that on switches back to a recently visited side; about 60 % with fewer licks: movement −0.09, 4/15; movement + tail −0.04, n.s.), absent from the second trial on; a wrong Q for the new side and a smaller response are not separable. (2) DA's rewarded RPE slope is given as a four-model table (`post` / `change`: none −0.51 / +0.01; tail −0.20 / −0.11; switch terms −0.35 / +0.23; both +0.006 / +0.12, n.s.); tail, switch and RPE are collinear on rewarded trials, so the slope is not identified separately from them; stage 4's gain table (−0.198) is the tail-only model. (3) NE's pre-cue switch term does not survive pre-cue ME (+0.08 → −0.03, 1/9, p 0.04, every form of ME); pre-cue ME also takes NE's pre-cue Q slope (+0.07 → −0.08, 2/9). Also: T9 spout against contra (sites' right − left r +0.90, spout SD 0.40 against contra +0.06; one-site +0.35 has SE ≈ 0.16 under a pure spout preference); next switch pooled over outcomes and with the outcome as a covariate (DA −0.51 / −0.37, 0/15); Su comparison part 3 quoted to one digit. Section 15's raw numbers now the capsule values (9.1 %, 11.8 % / 6.1 %, Q 0.07 / 0.43, r 0.53). New tables in `r_figplan/fix_round/` (copied into `r_figplan/stages/`). To do after merge: rerun stage 4 supp (`--sections rpe_panels switch`) and stage 6 supp tail into `reorg/` so the panels find the tables at the default paths |
| I-10 | is the DA reward tail movement? Three tests where reward and movement come apart (A still trials, B dose within rewarded trials, C primary: movement weights fitted without reward applied to all movement), raw distributions first | stage 6 `precue_state_supp` supporting section T10 `tail_movement` (`t10_*`, `shared/tail_movement.py`) | built 2026-12-17 on `remote/dane-r-tail-movement`, merged `6f19b58` and rerun into `reorg/` the same day (34 `t10_*` tables equal the builder's, no earlier table changed; `rerun_i10_precue_state_supp.log`), checked (`docs/dane_reorg/check_tail_movement.md`) and revised: DA tail 5–20 s +0.223 z; movement share by three estimates: matched stillness 4–17 % (ME matched; + no late lick, 15/15), transfer from reward-free movement 11–15 % with the held-out reward prediction, 22 % joint (extrapolated; reward-free movement alone −0.01 to −0.04), unrewarded 6+-lick trials adjusted for previous outcome and reward history +0.061–0.082 against +0.277–0.303 after reward (22–27 %); thresholded stillness 57 % (selection); lick-count dose +0.071 z/SD (15/15), pre-cue ME +0.033 (13/15); C2 unstable (18–43 % by reward definition). Outputs `scratch/dane/reorg/precue_state/supp_tail/t10_*`; results in `stage6_precue_state.md` T10 |
| I-11 | code review of `code/dane` (every shared module, then each paper panel back to its code) and its fixes | `docs/dane_review/ledger.md` (every item and Matt's decision), `decisions.md`, `panel_map.md`; safe fixes on the review branch (S-1 `rank_corr_shift_null` raises on non-finite input; two docstrings) | review done 2026-12-18 on `remote/dane-r-review` (`7bdd06b`), merged 2026-12-19. 24 result-changing fixes decided and held; they go on `remote/dane-r-review-fixes`, rerun into `scratch/dane/review_fixes/` (rerun 1: missing-data rule F-1, M-1, IMP-1 to IMP-5 and the safe items; rerun 2: auto water H-1 / TM-1, lick rate L-1, site rule P-2, Fig 3e median FIG3-1), compared table by table with `scratch/dane/reorg/` before the stored outputs are switched; then the figure pass (figure plan section 17 and the review's FIG items) |
| I-12 | regret licks: licks to the other spout after an unrewarded choice (what they are, which window predicts a switch, DA / NE around them; Matt's prediction of a large negative RPE-like dip) | `shared/regret_events.py`, `analysis/regret_licks.py`, `regret_licks_supp.py`, `regret_licks_supp_trials.py`; report `docs/dane_results/regret_licks_report.md`; outputs `scratch/dane/regret_licks/` | done 2026-12-19 on `remote/dane-r-regret-licks` (from `remote/dane-r-review-fixes`, not merged; waits for Matt's review). Early (< 1 s) other-spout licks follow 10.3 % of failures vs 2.2 % of successes (15/15 mice); an other-spout lick in any window after either outcome predicts a switch beyond the model, the early window adds nothing of its own; no large negative DA or NE deflection around them (prediction not supported; for early licks the DA minimum is at the floor, so only the mean could be tested). Open for Matt: whether licks at 1 s or later count; two 816883 sessions with crossed sensor and valve; licks in the first 0.2 s. Bears on §7 item 12 (report section 3.3) |

Open notes after I-5 (2026-12-17; recorded, not fixed):
- `analysis/encoding_model.py` is 3,357 lines, above the README guidance of ~2,500; its supporting sections could move
  to an `encoding_model_supp.py`.
- `analysis/precue_state.py` keeps its own copy of the stage 4 trial-set code; `shared/stage4_trials.py` differs in
  columns and count tables, so it was not switched.
- Stage 3's older 200-shift band null is still part of the standard run (Matt asked whether to make it opt-in).
- Stage 1's default no-movement exclusion window is −1..+1 s, pending Matt's choice (alt −2..+3 s is reported beside it).
- `scratch/dane/reorg/signals_overview/contexts/` (deck script output, 2026-12-13) is not written by any stage module;
  the rerun left it as it was.

## Where this work lives

- **Here first, then migrate.** Modules are built on this branch under `code/dane/`, which mirrors
  `da-ne-paper-figures/code/` exactly (`shared/`, `analysis/`, `fig/`). Migration to
  `da-ne-paper-figures` is a file copy of `code/dane/*` into its `code/`.
- **Seed.** `code/dane/` was copied on 2026-12-04 from `da-ne-paper-figures` branch
  `movement/analysis` at `37b5d8f` (local to Matt's laptop, not pushed). That branch sits on `main`
  after PR #3 (`e53dc0f`). `code/dane/UPSTREAM_CLAUDE.md` is that repo's `CLAUDE.md` at the same
  commit; follow its conventions inside `code/dane/`.
- **Upstream-owned files** (Rachel's; change them in `da-ne-paper-figures` first, never only here):
  `shared/config.py`, `shared/style.py`, `shared/selection.py`, `shared/fip_summary.py`,
  `analysis/psth_by_subject_and_group.py`, `fig/fig_psth_by_subject_and_group.py`.
  Ours, free to change here: `shared/behavior.py`, `fip_sessions.py`, `motion_energy.py`,
  `pairs.py`, `signal.py`, `stats.py`, and every new module.
- **Run on Code Ocean**, from `code/dane/`:
  `python -m analysis.<module> --data-dir /root/capsule/data/DANE_bilateral/ --me-root /root/capsule/data/fip_motion_energy_aligned --out-dir /root/capsule/scratch/dane`.
  Both assets are attached to this capsule: `15f8fac5` DANE_bilateral (296 sessions, 15 mice) and,
  since 2026-12-05, `fa56230e` fip_motion_energy_aligned (built 2026-11-20; 300 sessions, 534
  cameras ok). It replaced `e542022e` (the 97 notebook sessions), whose 194 index rows it repeats
  unchanged. It covers 294 of the 296 DANE_bilateral sessions, 259 with a usable bottom camera
  (all 15 mice). `da-ne-paper-figures` mounts the same `fa56230e` (not checked from here).
- **Do not import** the flat `code/*.py` modules (`fip_utils`, `signal_utils`, ...) from
  `code/dane/`. Port what is needed into `code/dane/shared/` so migration stays a copy. The
  notebooks `fip_10`-`fip_19`, `men_00`-`men_06` stay where they are as the reference results
  each module is checked against.
- **Each module's first run reproduces its notebook's numbers** on the notebook's selection
  (pairs, 97 sessions / 88 with ME, animal means), then switches to the site rule and reports
  the change in n and in each number.
- **Decided 2026-12-05 (Matt):** the 4-channel rebuild the notebooks read (`ddcccb0f`) is not
  attached, so the notebook check runs on the 3 mice of `DANE_3channels_curated` (800886, 818585,
  818586; 36 sessions), whose input is exactly the notebooks'. That is enough to validate a port.
  The final analysis product runs on `DANE_bilateral` and the full ME table (`fa56230e`). Note that
  `DANE_bilateral` is re-processed and re-curated: under the pair rule it keeps 56 of the notebooks'
  97 sessions (no PL fiber for 808054, 3 pair sessions for 809491), so final numbers will differ from
  the notebooks for that reason as well as the selection.

---

## 1. Conventions

Already in the repo (`CLAUDE.md`, `REFACTOR_PLAN.md`):

- `code/dane/analysis/<name>.py` here (`code/analysis/<name>.py` upstream): per-figure constants, compute functions, `plot_*`, a
  `main(data_dir, out_dir="/scratch", ...)`, and a usage block above `__main__`.
  Run with `cd code && python -m analysis.<name> --data-dir /data/DANE_bilateral/`.
- `code/fig/fig_<name>.py`: about 10 lines that call `main(DATA_DIR, out_dir="/results")`.
- Dependency direction is fig -> analysis -> shared. Analysis files do not import each other.
- Promote into `shared/` only when a second analysis needs it.

Proposed additions, so figure generators can combine modules (need Rachel's and Stefano's
agreement):

1. Each module has a `run(...)` that returns tidy tables and does no plotting. `main` calls
   `run`, writes the tables to `<out_dir>/<module>/`, then plots.
2. `plot_*` functions accept an `ax`, so a figure script can place panels from several modules.
3. A module that needs another module's result reads its written table. It never imports it.
   Example: `movement_heterogeneity` reads the per-site coefficient table that
   `bayer_glimcher` writes.

---

## 2. Shared prerequisites (do first; these are what block parallel work)

| ID | Piece | Status | Blocks |
|---|---|---|---|
| S-1 | Session table and keep/drop rules (`shared/selection.py`), PR #3 | Done, merged to `main` (`e53dc0f`) | everything on `main` |
| S-2 | `shared/signal`, `stats`, `behavior`, `motion_energy`, `fip_sessions`, `pairs` | Done here (seeded from `37b5d8f`); upstream only on Matt's local `movement/analysis`, no PR yet | all M modules |
| S-3 | `shared/task_model.py` (`event_design`, `lagged_columns`, `task_residuals`, `trial_measures`, `fit_rpe_terms`, `residualize`, from `fip_utils`) | Ported 2026-12-05, plus `task_events`, `TASK_EVENTS` and `as_pair` (record → flat `pair`); `fip_13`'s three fits on 800886_2025-09-03 equal the flat code's (R² identical, β ≤ 1e-12; `docs/dane_ports/s3_task_model_check.py`). All 33 sessions with ME of the 3ch mice (Matt's option a): inputs, every event block, `fip_13`'s three fits and `fip_14`'s three task models ± ME equal the flat code's (R² ≤ 3e-16, β ≤ 3e-10; `s3_task_model_check_all.py`). The shuffled-RPE null first differed (the lazy `task_events` drew fewer permutations); it now draws in the flat order and matches exactly over 10 draws per session (`s3_task_model_shuffle_check.py`). 2026-12-09: `Q_sum` / `RPE_earned` added to `fip_sessions.TRIAL_COLS`, so the value-weighted events build from the default loader (`VALUE_COLS`: an all-NaN column, not an error, if a session lacks them; a column asked for twice is read once, at its last place, so modules that add them keep their column order and cache key). All 296 `DANE_bilateral` sessions have both columns; the 10 `poor_model_fit` sessions have them all NaN. Before/after (`docs/dane_ports/s3_value_cols_check.py`): every record field identical on the 36 3ch pairs and all 296 bilateral sessions, `trials` identical plus the two columns; the `TRIAL_COLS` of `task_regression`, `rpe_coding`, `trial_table` give identical records; `s3_task_model_check_all.py` with the default `trial_cols` on 3 sessions (one per mouse): inputs and every event block identical, fits as before (≤ 3e-16 R²). M-3 `task_regression` (site rule, `DANE_3channels_curated`, 164 sessions, 17 sites, 8 mice): all 9 tables identical before and after | M-3, M-6, M-7, M-8, M-9 |
| S-4 | Per-trial table (DA, NE, ME in fixed windows; RT; lick measures; outcome; RPE; Q) built once and cached | Done 2026-12-07, approved by Matt (`shared/trial_table.py`; `docs/dane_ports/s4_trial_table.md`; branch `remote/dane-s4-trial-table`). Decided (Matt, 2026-12-05/06): outcome window sets early 0–0.5 / late 0.5–2 / full 0–2 s, Rachel's 0.33–1 s (fip_15) and 0.33–1.5 s, and a data-driven set by method A for now (per signal, the span where the animal-mean rewarded − unrewarded difference is above half its peak; chosen on all data, so circular: see S-4b); signal: our z-scored dF/F (not `data_z`); baseline (2026-12-06): window values stored raw and baseline-subtracted, subtracted is the standard; the per-trial pre-cue baseline level of DA, NE and ME is its own column too, to regress against (M-7 baseline vs value, M-12); RT: go cue to first lick (lickometer), movement-onset RT as an extra column; exclusions as flags on every trial row (responded, auto water, trial after auto water), modules filter; RT: lick RT only until pose tracking gives a movement onset (Matt 2026-12-07; `rt_me` not for use, `docs/dane_ports/s4_rtme_why.md`); value columns `Q_chosen`, `Q_sum`, `Q_diff`, `RPE_earned`, choice; ME from all three traces (bottom whole frame default, side whole frame, side whisker pad); lick measures: every basic parameter, with licks on the other spout replacing the two empty measures (licks cue→choice, first-spout fraction) | M-7, M-8, M-10, M-11, M-12 |
| S-4b | Data-driven outcome windows chosen on held-out data (method B): window from half the sessions (or alternate trials) per signal, tested on the other half; needs a split-and-refit layer over the S-4 table | Built 2026-12-09 (`shared/heldout_windows.py`; `docs/dane_ports/s4b_heldout_windows.md`; branch `remote/dane-s4b-heldout-windows`). Windows chosen on half the sessions match A to one 50-ms bin at the start (end ±0.3 s for NE/ME); held-out effects within ~1% of A (≤ 4.6% in any split; no p crosses 0.05), so A was not inflated. Decided (Matt 2026-12-09): **method A (`data_A`) stays the default; method B is a control** that validates it (session split, alternate sessions per mouse, two-fold cross-fitted; `load_heldout`). Merged 2026-12-09 | M-7, M-8, M-10, M-11 |
| S-5 | Reward-history design and fit shared with `bayer_glimcher` | To do, only if Stefano agrees; otherwise M-8 keeps its own copy | M-8 |
| S-6 | ME asset attached to the capsule; environment rebuild (pyarrow, utilities pin) | ME asset: done here 2026-12-05 (`fa56230e`); upstream capsule and environment rebuild: to do (`REFACTOR_PLAN` open items 5, 6) | Code Ocean runs of all M modules |
| S-7 | Gridded sessions frozen as an intermediate data asset | Open decision (`REFACTOR_PLAN` open item 7) | run time only |
| S-8 | ME color in `shared/style.py` | To do | figure scripts |
| S-9 | Shared site selection with ME (`shared/sites.py`), cross-correlation and shift helpers (`shared/signal.py`, `shared/stats.py`) | Done 2026-12-06 (65 tables and site lists identical; `docs/dane_ports/s9_shared_consolidation.md`) | M-2, M-3, M-4, M-6 |

---

## 3. Status table

Two status columns. **Result**: does the analysis exist and has it run, anywhere. **Module**:
does it exist as `code/analysis/<name>.py` in `da-ne-paper-figures`. Values: Done, Partial,
To do, Unknown (not reviewed).

### 3a. Signal description (Rachel, Kenta, Stefano)

| ID | Module | Question | Owner | Where it is now | Result | Module |
|---|---|---|---|---|---|---|
| A-1 | `psth_by_subject_and_group` | A.1, A.2: PSTH and baseline by RPE bin and reward history, per site and region | Rachel | `main`, with `fig/fig_psth_by_subject_and_group.py` | Done | Done |
| A-2 | `bayer_glimcher` | A.1, A.2: reward-history kernels (models A, B, C), simulated scenarios, decay rate | Stefano | `origin/stefano-rpe-figures` (e673012), with `fig/fig_bayer_glimcher.py` | Done | Partial: not merged to `main` |
| A-3 | `fiber_location` | A.1: do kernel coefficients depend on recording site | Kenta, Stefano | Stefano's `bayer_glimcher.ipynb` §11 (between mice, CP vs ACB, left vs right); fiber locations returned 11/30, input format pending | Partial | To do |
| A-4 | `rpe_profiles` | A.1: share of sites that are value-like, mixed, RPE-like | Stefano | to-do sheet "on-going"; not in the repo | Partial | To do |
| A-5 | `behavior_vs_rpe` | A.1: does a mouse's choice kernel predict its neural lag-1 coefficient | Rachel, Stefano | plan in the 11/23 notes only | To do | To do |
| A-6 | `behavior_summary` | Fig 1: choice regression on reward history, Q-learning fit | unowned | sheet "need to output"; Stefano's external `fig1` builder | Partial | To do |
| A-7 | `stay_switch` | AUROC for stay/switch and left/right with the reward effect removed | Rachel | sheet "on-going"; not in the repo | Partial | To do |
| A-8 | `rpe_progression` | Does the lag-1 coefficient change across training days | Rachel | `explore_data.ipynb` ("progression") on `rachel_analysis`; slides 11/16: no clear effect | Partial (preliminary) | To do |
| A-9 | `pavlovian_rpe` | A.3: RPE-likeness of DA and LC-axon in Pavlovian | Rachel, Kenta | curation ongoing; Stefano's external `fig3`, `fig4` builders | Partial | To do |
| A-10 | `da_three_stage` | Fig 2: axon calcium vs release | Stefano | not in the repo | Unknown | To do |
| A-11 | `data_accounting` | Sessions and mice per site, per pair, with video | Rachel, Matt | `explore_data.ipynb`; session table (S-1); `me_session_accounting.py` in `kinematics_analysis` | Done | Partial |

### 3b. Movement and DA-NE coupling (Matt)

| ID | Module | Question | Where it is now | Result | Module |
|---|---|---|---|---|---|
| M-1 | `me_task` | E.2 (pre-cue ME vs Q_chosen), D.3 (ME by outcome), ME panel for Fig 1 | `men_00`, `men_02` | Done | Done here 2026-12-05 (`analysis/me_task.py`, `fig/fig_me_task.py`; exact against `men_00`/`men_02` code on the 3ch mice, saved 9-mouse numbers reproduced with the 4ch mice's trials from `DANE_bilateral`; `docs/dane_ports/m1_me_task.md`). Default run on `DANE_bilateral` + `fa56230e`: 258 bottom / 231 side sessions. `men_02` §3 cross-validated R² added 2026-12-05 (Matt; 60/60 saved rows) |
| M-2 | `movement_responses` | C.2: DA, NE, ME at ME onsets and at four movement types | `fip_12`; `analysis/movement_responses.py` on local `movement/analysis` | Done | Done here 2026-12-05 (`fig/fig_movement_responses.py`; code equal to `fip_12`'s cells on the same input, `docs/dane_ports/m2_movement_responses.md`). Censoring: none for now (Matt, 2026-12-05), as in `fip_12`; final run on `DANE_bilateral` done 2026-12-06 (106 sessions, 10 mice; `docs/dane_ports/final_runs_1.md`) |
| M-3 | `task_regression` | C.1: variance from task, ME, both; three task models; RPE's unique variance with and without ME (D.1) | `fip_13` §1-3, `fip_14` | Done | Done here 2026-12-05 (`analysis/task_regression.py`, `fig/fig_task_regression.py`; fip_14 exact and fip_13 §1 ≤ 1e-12 on the 3ch mice, `docs/dane_ports/m3_task_regression.md`). Default: site rule, 36 sites with ≥ 5 ME sessions (PL 10, latNAcc 24, medNAcc 2) |
| M-4 | `signal_correlation` | C.3: cross-correlation and coherence for DA-NE, DA-ME, NE-ME, by band | `fip_10` | Done | Done here 2026-12-05 (`analysis/signal_correlation.py`, `fig/fig_signal_correlation.py`; 63/63 per-mouse values match on the 3ch mice, `docs/dane_ports/m4_signal_correlation.md`); final run on `DANE_bilateral` done 2026-12-06 (106 sessions, 10 mice; `n_jobs` parallel, identical tables, ~4x faster; `docs/dane_ports/final_runs_1.md`) |
| M-5 | `transients` | B.2: shared vs solo large transients, lag, size, ME around them | `fip_11` | Done; open: solo vs partnered ME within task context | Done here 2026-12-05 (`analysis/transients.py`, `fig/fig_transients.py`; exact per-mouse match on the 3ch mice, `docs/dane_ports/m5_transients.md`); final run on `DANE_bilateral` done 2026-12-06 (106 sessions, 10 mice; `docs/dane_ports/final_runs_1.md`) |
| M-6 | `residual_coupling` | B.1: DA-NE r raw, after task, after task + ME; by timescale | `fip_13` §4-5 | Done; the rise is answered by the covariance decomposition (below) | Done here 2026-12-05 (`analysis/residual_coupling.py`, `fig/fig_residual_coupling.py`; exact on the 3ch mice, `docs/dane_ports/m6_residual_coupling.md`). Added (Matt, options C + D): DA-NE covariance split into task, ME and residual parts in both orders. Task and ME predict the same shared covariance (0.20 / 0.18 of 0.21); after the task, ME's predicted parts are anti-correlated (−0.016), and the rise in residual r (+0.034) splits into covariance +0.024 (p 0.065) and NE SD +0.009 (p 0.010) |
| M-7 | `rpe_coding` | B.3, D.1, D.2: outcome and RPE terms of DA, NE, ME; with ME covariate; DA-NE trial coupling; baseline vs value | `fip_15`, `fip_16` | Done | Step 1 done 2026-12-07 (port of `fip_16`, 201/201 on the 3ch mice). Step 2 merged 2026-12-09 (S-4 table, all window sets, site and pair rules). Step 3 merged 2026-12-09 (approved by Matt): 3a licks vs RPE within outcome (licking falls with RPE; lick covariates raise every RPE slope); 3b 40 ms lick refractory filter and per-window lick counts in S-4, now the default table (`m7_step3b_licks.md`): RPE slopes unchanged (≤ 0.01), every slope positive and significant with the window's own lick count. `fip_15` merged 2026-12-10 (approved by Matt): port on our own code (`analysis/task_responses.py`, 240/240 against her functions on the 3ch mice, `m7_fip15_port.md`) and DA–NE trial coupling (`analysis/task_coupling.py`, `m7_fip15_coupling.md`): size coupling within outcome ~70% left after RT, licks, ME and RPE; timing couples on rewarded trials only; DA's peak latency switches between cue and reward responses. Decided (Matt 2026-12-10), next step: DA timing from the reward peak only (rewarded) and the dip time (unrewarded); a slow-drift-removal control; drop `poor_model_fit` from the RPE control; ME control chosen to answer "how much of the coupling is shared movement encoding": the window ME level, not its change from pre-cue. Step 2 merged 2026-12-10 (approved by Matt; `analysis/task_coupling_timing.py`, `m7_fip15_coupling2.md`): DA reward peak (0.2–1.0 s after the choice lick) is one response that follows the lick; movement (window ME + licks) removes ~20–27% of the size coupling (rewarded 0.166 → 0.121, unrewarded 0.120 → 0.096, Rachel window) and none of the reward-peak timing coupling (ρ 0.093); slow drift removes neither; DA dip vs NE peak timing not coupled. TODO (Matt 2026-12-10): better peak / onset detection for the timing analysis: dip onset instead of dip minimum on unrewarded trials (defined on 87% vs 40%); NE peak window starting at 0.2 s to leave out the pre-lick response; whether timing coupling is response size (partial out both amplitudes) |
| M-8 | `reward_history_movement` | D.4 (first item), D.2: reward-history kernels and RPE slopes with ME and lick covariates, on the co-authors' signal and window; ME through the same regression | none | To do | Step 1 merged 2026-12-09 (approved by Matt for now; `analysis/reward_history_movement.py`, `docs/dane_ports/m8_reward_history_raw.md`): definition (a) checked against Rachel's code in the asset (baseline and `regression_choice_time_vs_reward` exact); (a) and (b) agree within 0.02. NE's reward-history weights do not survive ME + licks (sum lags 1–6 −0.27 → −0.07, n.s.); DA's survive and grow; ME has its own reward-history kernel. TODO: reproduce Stefano's `bayer_glimcher` when his code is available (not reachable from this session); his model uses the pre-cue baseline as an additional regressor (Matt), so add that. TODO (important, Matt): NE losing its reward-history dependence when ME is controlled |
| M-9 | `iti_kernel_prediction` | D.4 (second item): ME-to-signal kernel fit on inter-trial movement, used to predict the outcome period; RPE tested on the residual | none | To do | Steps 1–3 merged 2026-12-09 (approved by Matt; `analysis/iti_kernel_prediction.py`, `iti_kernel_step2.py`, `iti_kernel_step3.py`; reports `m9_iti_kernel_raw.md`, `_step2.md`, `_step3.md`). Default kernel (Matt): fit on the ITI only with ITI licks kept, bottom-camera ME + lick rate, 12 raised cosines; fixed-kernel shifted-ME null (refit null degenerate; trial-shuffle null not informative). With it the NE over-prediction is gone (offset +0.07, n.s.), NE RPE \| unrewarded is removed across mice (0.18 → 0.03; population result), NE RPE \| rewarded survives (0.33 → 0.17, p 0.008), DA RPE terms unchanged, DA reward term 0.99 → 0.65. Paper: default, with step 1 (lick-free ITI ME) and step 2 non-outcome ME + lick as bounds. Lick rule imported from `shared.trial_table` after the merge (was a copy; identical). Open: early-window NE reward over-subtraction (bout-onset or saturating lick regressor?); shared cause (arousal) vs movement driving NE |
| M-10 | `lick_matched_outcome` | D.4 (third item), D.3: unrewarded trials matched for lick count and bout length; time-resolved RPE separation against lick and ME time course | none | To do | Step 1 merged 2026-12-09 (`m10_lick_matched_raw.md`): lick matching removes no RPE slope. Step 2 merged 2026-12-10 (approved by Matt; `analysis/lick_matched_outcome_step2.py`, `analysis/rpe_slope_timecourse.py`, `m10_lick_matched_step2.md`): ME matching leaves NE's slope; the −0.2–0 s pre-outcome baseline is not usable (median RT 0.16 s, so it is mostly pre-cue and cue onset); time-resolved within-outcome RPE slope with the pre-cue baseline: DA's difference appears after the outcome, NE steps at the cue response then grows 0.3–1 s after the outcome, ME's is there from the cue on. Decided (Matt 2026-12-10): pre-cue baseline question set aside for now; no matching for (d); the time course is reported both without RT (figures) and with RT as a nuisance term, side by side: rerun 2026-12-10 (merged 2026-12-10, approved by Matt); in both, DA reverses after the outcome and NE grows after the outcome on rewarded trials; NE unrewarded growth and ME growth depend on RT. TODO: separate NE's outcome response from a slower decay of the cue response by matching on cue-response peak |
| M-11 | `rpe_decoding` | D.4 (fourth item): decode RPE from ME vs DA vs NE, normalized to the full model | none (asked for on 10/7) | To do | Step 1 merged 2026-12-09 as is (Matt; `analysis/rpe_decoding.py`, `docs/dane_ports/m11_rpe_decoding_raw.md`). Open (Matt 2026-12-09, TODO): pooled out-of-fold R² is ≤ 0 for RPE within outcome (block-to-block drift of Q_chosen, intercept error); the agent's within-block r stands in. Decide the score, detrended version or block-permutation null |
| M-12 | `precue_state` | E.1, E.3: pre-cue DA and NE vs RT; reward history to pre-cue level to RT; controls for pre-cue ME and time since last outcome | `fip_19` in `kinematics_analysis` only (not on `movement-da-ne`) | Partial: E.1 run locally; E.3 controls not run | Merged 2026-12-09 (approved by Matt; `analysis/precue_state.py`, `fig/fig_precue_state.py`, report `docs/dane_ports/m12_precue_state.md`, organized from observations to models, with `m12_reward_tail.md`, `m12_impulse.md`, `m12_tail_vs_q.md`). Pre-cue DA (lateral NAc) = summed outcome tails (reward +0.43 z at 5 s, τ 6.6 s + ~20 s part); predicts the streak curve held out (slope 1.01); larger tail for reward after reward; the tail carries all of pre-cue DA's relation to RT and adds to Q. Open: seconds vs trials kernel (DA and RT, held out); response size by previous outcome; licks/ME as events Follow-ups merged 2026-12-10 (approved by Matt; `m12_leftovers.md`, `m12_leftovers2.md`): pre-cue DA decays with seconds since reward, not trials, and the reward term survives elapsed time; the fast tail is lick-linked, the slow ~20 s part is not; both parts relate to RT independently; each outcome's kick is a fixed part plus a part scaling with that trial's phasic response, not RPE. Not pursued for now (Matt 2026-12-10): time since last lick / previous RT in the RT model, tail parts vs Q_chosen, an AR/drift term, the negative RPE weight |
| M-13 | `movement_heterogeneity` | F.1: do sites or mice with more value-like DA differ in licking or DA-ME coupling | none | To do | To do (reads A-2's table; site rule with ME via `add_channel`) |
| M-14 | `movement_effectors` | C.4: licks vs whisker pad vs whole frame | whisker-pad trace described in `men_06` (64 sessions, 8 mice); not yet used in `fip_12` / `fip_13` | To do | Step 1 merged 2026-12-09 (`docs/dane_ports/m14_effectors_raw.py`, `m14_effectors_raw.md`): DA follows licking, NE face/body movement; the three ME traces are one signal at 20 Hz outside lick bouts. Go-cue check merged 2026-12-09 (`m14_gocue_check.py`, approved by Matt): with go cue −0.5…+3 s also masked, the DA dip-then-peak outside bouts persists (peak − null 0.125 → 0.136, 13/13 mice); NE unchanged |
| M-15 | `pavlovian_movement` | G.1: does movement account for the task difference | none; no Pavlovian ME built | To do | To do (blocked on ME for Pavlovian video and the Pavlovian asset) |
| M-16 | `cue_startle` | H.1: is the cue-aligned NE peak tied to the go-cue ME jump | ME side in `men_04` (stays exploratory); NE link not run | Partial | Step 1 merged 2026-12-09 (`docs/dane_ports/m16_cue_startle_*.py`, `m16_cue_startle_raw.md`): movement steps 14-16 ms after the cue; `df_fip` is low-passed at 3 Hz zero-phase, so onsets before an event cannot be read from it (applies to every module); averages from per-trial interpolation to a 10 ms grid |
| M-17 | `contralateral_control` | C.4: DA from the opposite NAc against NE and ME | none | To do | Step 1 merged 2026-12-09 (`docs/dane_ports/m17_contralateral_raw.py`, `.md`): opposite-NAc DA couples with NE and movement as much as same-side DA (5 mice). Open (TODO): 816212's left DA fiber couples less in all 18 sessions |
| M-18 | isosbestic control | C.4 | `fip-controls` repo | Unknown | stays outside this repo |

### 3c. Cross-cutting

| ID | Item | Question | Status |
|---|---|---|---|
| X-1 | `qc_sensitivity` | H.2: do conclusions hold across QC thresholds (Karel) | To do, unowned. A runner that calls each module's `run` across thresholds |
| X-2 | Final-asset rerun | H.3: M modules ran on 97 pair sessions (9 mice, 88 with ME); `DANE_bilateral` has 286 sessions, 15 mice, 128 simultaneous with RPE | To do, per module: first on the notebook's selection, then switch, report the change |
| X-3 | ME QC and normalization | Methods and supplement | Done in `men_01`, `men_03`; stays exploratory by `REFACTOR_PLAN` |
| X-4 | GRU behavior model (Han) | Complement to Q-learning | To do, at the end (sheet) |

---

## 4. Module specs for the ones not yet built

Each runs alone: `python -m analysis.<name> --data-dir /data/DANE_bilateral/`. Each writes
tables and PDFs to `<out_dir>/<name>/`.

**M-1 `me_task`.** Selection: sessions with usable ME, no photometry. Outputs: ME aligned to go
cue and choice by outcome; lick-triggered clock check; pre-cue ME vs Q_chosen with the
session-permutation null; numbers table.

**M-3 `task_regression`.** Selection: site rule, every site with ME. Outputs: per-session R² for
task, ME alone, task + ME under three task models; ME increment vs shifted-ME null; RPE increment
vs shuffled values; fitted kernels.

**M-4 `signal_correlation`.** Selection: pair rule. Outputs: peak r, lag, zero-lag r and
coherence for the three pairs against circular-shift nulls; coherence by band. Keeps its own
coherence nulls.

**M-5 `transients`.** Selection: pair rule. Outputs: rate, shared and solo fractions against
chance, chance-corrected coupling, lag and size of matched pairs, ME around each group. Add:
ME comparison within task context.

**M-6 `residual_coupling`.** Selection: pair rule with ME. Outputs: DA-NE r under four
residualizations and five timescale bands. Add: correlation of the ME-predicted parts.

**M-7 `rpe_coding`.** Selection: site rule per signal; pair rule for DA-NE comparisons. Outputs:
reward and RPE terms in three windows and at every time point; the same terms with ME as a
covariate; ME's own terms; trial-level DA-NE coupling beyond outcome and RPE; baseline vs value.
Add (Matt, 2026-12-06), a major part of this module: is the RPE term, NE's in particular, tied to
licking? Within each outcome (so drinking itself cannot drive it): (i) do lick count, bout length and
the other lick measures follow RPE; (ii) the RPE slope of DA, NE and ME with and without lick
covariates, in each window set and at every time point; (iii) M-10's matching as the
covariate-free version. A first look is `docs/dane_ports/s4_lick_rpe_check.py` (S-4 step 2).

**M-8 `reward_history_movement`.** Selection: site rule, sites with ME. For each site: the
reward-history regression and the RPE slope exactly as A-1 and A-2 define them (signal column,
baseline and outcome windows), then again with ME and lick covariates in the same windows.
Outputs: per-site coefficients with and without covariates; the change, tested across animals;
ME's own kernel. This is the module that speaks directly to Figs 3 and 4.

**M-9 `iti_kernel_prediction`.** Selection: site rule, sites with ME. Fit a lagged ME kernel on
inter-trial periods only (no outcome within the kernel span), predict the outcome period, test
RPE and reward terms on the residual. Outputs: held-out R² of the kernel in the inter-trial
period; residual RPE terms; comparison with M-7's covariate version.

**M-10 `lick_matched_outcome`.** Selection: site rule. Match unrewarded trials across RPE bins
on lick count and bout length (and rewarded trials likewise); compare responses within matched
strata. Outputs: matched-trial RPE slopes; time-resolved RPE separation next to lick rate and ME.

**M-11 `rpe_decoding`.** Selection: pair rule with ME. Cross-validated decoding of RPE (and of
outcome alone) from post-outcome ME, DA, NE and their combinations, each as a fraction of the
full model. Outputs: per-session scores, animal means.

**M-12 `precue_state`.** Selection: site rule per signal. Port of `fip_19` plus two controls:
pre-cue ME as a covariate, and time since the previous outcome.

**M-13 `movement_heterogeneity`.** Selection: all DA sites with ME (264 sessions with usable
bottom-camera ME across 15 mice, before the site rule). Inputs: A-2's per-site coefficients.
Outputs: per-site DA-ME coupling and lick statistics against lag-0 and lag-1 coefficients,
between mice and within mouse across hemispheres.

**M-14 to M-17.** Small modules; each reuses M-2 or M-3 code paths with a different signal or
selection.

---

## 5. Parallel lanes

After S-2 is pushed and S-3, S-4 exist, nothing below waits on anything else in its lane or in
another lane.

| Lane | Needs | Modules |
|---|---|---|
| 1. No task model | S-2 | M-1, M-2 (finish), M-4, M-5 |
| 2. Task model | S-3 | M-3, M-6, M-9 |
| 3. Trial table | S-4 | M-7, M-8, M-10, M-11, M-12 |
| 4. New inputs | ROI traces, Pavlovian ME, rig metadata | M-14, M-15, M-16, M-17 |
| 5. Reads other modules' tables | A-2 merged; any M module done | M-13, X-1 |

Order by impact on the paper:

1. S-3 and S-4.
2. M-8, M-9, M-10. They decide whether LC-axon RPE coding survives movement.
3. M-3, M-7, M-2 (finish). They supply the panels the claim rests on today.
4. M-4, M-5, M-6, M-1.
5. M-11, M-12, M-13.
6. M-14 to M-17, X-1.

---

## 6. Figure generators

Figure numbers follow the to-do sheet. The Fig 5 / Fig 6 split is a proposal and has not been
agreed with the group.

| Figure script | Calls |
|---|---|
| `fig_1_behavior` | A-6, M-1 (ME panel), A-11 |
| `fig_2_axon_vs_release` | A-10, A-2 |
| `fig_3_nac_da` | A-1, A-2, A-3, A-4, A-5, M-13 |
| `fig_4_pl_lc_axon` | A-1, A-2, A-3 |
| `fig_5_coupling_and_movement` (proposed) | M-4, M-5, M-6, M-2, M-3 |
| `fig_6_rpe_and_movement` (proposed) | M-7, M-8, M-9, M-10, M-11, A-7 |
| `fig_7_pavlovian` | A-9, M-15 |
| Supplement | X-3, M-12, M-14, M-16, M-17, A-8, X-1 |

---

## 7. Open decisions

1. **Module count.** `REFACTOR_PLAN` decision 1 fixes five modules. This file splits
   `da_ne_coupling` into M-4, M-5, M-6 and adds M-8 to M-11 beside `rpe_coding`, so they can be
   built in parallel. Merge them back if one file per topic is preferred.
2. **Composable plots and written tables** (section 1, proposed additions).
3. **Signal and window for M-8.** `bayer_glimcher` uses `data_z`, baseline -1 to 0 s, outcome
   0 to 2 s. Rachel's slides use AUC 0.3 to 1.5 s. The movement modules z-score `data` over the
   task window themselves (`REFACTOR_PLAN` decision 4). A control of the co-authors' figures has
   to run on their definition; report it on ours as well. The 11/23 notes say the window needs
   to be made consistent.
4. **`rpe_coding` and Rachel's functions.** Decided 2026-12-07 (Matt): write our own code where it is
   cleaner, as long as it neither contradicts nor duplicates `shared/`; don't reinvent what her code or
   `shared/` already does. `fip_16` stays on our code (the M-7 port); `fip_15` is ported on our own code
   and checked against her functions. (Before: `fip_todo.md`, 2026-10-02, agreed to move `fip_16` onto her
   code; `REFACTOR_PLAN` decision 2, in `da-ne-paper-figures`, said not to use her analysis functions.)
5. **Averaging unit:** animal or site (`REFACTOR_PLAN` open item 1). Decided 2026-12-07 (Matt): it depends on the question; each module states its unit and why.
6. **`poor_model_fit` sessions** (10 in `df_sess_agg`) in RPE analyses. Decided 2026-12-07 (Matt): drop them for now, reporting n before and after.
7. **`data_z` mis-scaling** in `DANE_bilateral` (5 channels that enter Rachel's figures); note
   to Rachel pending.
8. **Stefano's external figure builders** (`analysis.figs` `fig1`, `fig3`, `fig4`, `fig5`,
   `figS09`, rebuilt from a stage-1 cache) are not in this repo. His `fig5` is "simultaneous
   DA/NE and the coding matrix"; check overlap with M-4 to M-7 before writing `fig_5` and `fig_6`.
9. **Fig 5 / Fig 6 split and authorship:** raise with the group before the outline is locked.
10. **Open checks (Matt 2026-12-09, keep as to-do):** M-8: NE loses its reward-history dependence when ME is controlled — important; separate "explained by movement" from "shared with movement" (ME also has a reward-history kernel). M-8: Stefano's kernels with the baseline as a regressor, once his code is available. M-11's negative out-of-fold R² within outcome (why, and
    which score to use); M-17's 816212 left DA fiber (couples less with NE and movement, task model explains less).
11. **Stage 3 clean-set kernel fails in a few sessions (Matt 2026-12-18, to-do).** With the clean fit set
    (outcome + 6.4 s to next cue − 1.4 s), NE task R² is −7.0 and −8.2 in 818586 2026-01-29 and 2026-02-04
    (default 0.54, 0.49), and −1.46 in 800886 2025-09-08. Those fits have 9–15 lick bins and task ME up to
    2.6 × the fit range; the prediction sits 1.4–2.2 z below the recording. Find out which term (ME or lick
    kernel) carries the offset (refit with the prediction split by term) and whether drift contributes.
    Figure 3e now uses the session median per site (review decision FIG3-1), so this no longer moves a mouse.
12. **Switch against stay needs a closer and deeper look (Matt 2026-12-19, to-do).** It stays a supplementary control
    figure as it stands (figure plan section 17, decision 5). Open: whether the smaller DA reward response on the first
    trial after a switch (−0.24 z; −0.14 matched on Q_chosen and previous outcome; −0.09 with lick count; −0.04 n.s. with
    movement terms and the reward tail) is a wrong model value for the new side or a smaller response; why it is a
    third as large on a return to a side just left; DA's rewarded RPE slope is not identified separately from switching
    and the reward tail (−0.51 / −0.19 / −0.35 / +0.01); what the DA response predicting staying (panel e) is. Start
    from raw: counts and traces by trials since the switch and by the side's history, before any model.
    From the regret-licks work (I-12, 2026-12-19): on 45 % of post-failure switches (13 % of stays) the mouse has already
    licked the new side between trials; other-spout licking before the cue (and its movement) is a needed covariate
    or matching variable for any switch-against-stay comparison (`docs/dane_results/regret_licks_report.md`, 3.3).
