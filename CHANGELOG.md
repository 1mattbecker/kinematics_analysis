# Changelog

Notable changes to this project. Newest first. Dates are YYYY-MM-DD.

## 2026-12-21 — `remote/dane-r-review-fixes`: rerun 3 (Fig 6e option (iii), Decision 1, Decision 3, slow band)

- Fig 6e option (iii) (Matt 2026-12-21): the record grid starts 30 s before the first go cue
  (`fip_sessions.GRID_LEAD_S`, `n_lead` on the record); photometry missing there, ME and licks present. Photometry z,
  the ME scale and ME onsets stay on the stored span (z identical to rerun 2); shift nulls roll within it; counts and
  seconds count it only. Caches keyed by the new fingerprint. Rows regained: stage 4 first kept trial (424 rows,
  219 sessions), stage 6 pre-cue levels (+454 DA site-trials), stage 3 lag edges (+80 rows per session)
  (61977a0, 6da999a, 2223613, e0f4021, adea16a).
- Decision 1 (Fig 2d): zero-lag r with licking on a unit-area Gaussian (SD 0.1 s, ±5 SD) at the kept lick times;
  the L-1 value kept as `r0_binrate`; `corr_lick_sigma_s` removed; the example draws licks as ticks; lick peak-lag
  rows out of the Fig 2d panel and headline table. Rule recorded: event-aligned lick-rate curves are histograms of
  lick times, bin edge on the event, no smoothing (inventory only) (037a410).
- Decision 3 (auto water), Matt 2026-12-21: "this is all handled appropriately. i don't think we can penalize our
  analysis simply because the model didnt use the autowater in model fitting." No change; Su ΔL stays earned.
- Slow band (Matt 2026-12-21): stage 3 main bands 30 s–2 min … 0.5–2 s with the filter (`Settings.band_estimator`,
  default "filter"); 2–10 min only as a mouse-level supplement (`bands_slow_supp*`, `timescales_slow_supp.png`,
  filter and multitaper side by side) (6da999a, c15248d).
- Rerun 3 of every stage and panel into `scratch/dane/review_fixes/rerun3/`; comparison
  `docs/dane_reorg/compare_review_fixes_rerun3_summary.md`, `panel_table_rerun3.md` / `.csv`,
  `panel_table_rerun3_all_rows.csv`; ledger FIG6E-iii, FIG2D-L, AW-1, BAND-2.

## 2026-12-19 — `remote/dane-r-review-fixes`: checker 3 follow-ups

- Supp Su ΔL: the reward history is earned reward by default (as Q), pending Matt; the delivered version and the
  per-mouse count of trials whose history differs are written beside it (b9ebb59). `switch_table(reward=)` added,
  default delivered unchanged; `switch.earned_reward`.
- Labels and docstrings that said "earned" for water delivered corrected; `precue_state_supp.reward_history` documented
  as earned in effect (1384ad3).
- Stage 2 Setting `corr_lick_sigma_s` (default 0) for showing Fig 2d with a smoothed lick rate (8ef22b3).
- Rerun-2 summary, panel table and ledger corrected (panels changed r1 → r2, Fig 3e sessions, the 55 NaNs closed).

## 2026-12-19 — `remote/dane-r-review-fixes`: rerun 2

- Rerun 2 of every stage and panel into `scratch/dane/review_fixes/rerun2/` (head 95ea346; stored outputs unchanged by
  checksum). Comparison and findings: `docs/dane_reorg/compare_review_fixes_rerun2_summary.md`; per-panel headlines
  `docs/dane_reorg/panel_table_rerun2.md`; table `compare_review_fixes_rerun2.csv`.
- Follow-ups found in the rerun: `encoding_model.iti_licks` counted from a removed variable (dcb8cbf, L-1); stage 6 supp
  T10 C2 "no earned reward" counted responded auto water as earned since H-1 (95ea346).
- Fig 2d lick pairs inside bouts lose their correlation under L-1 (DA 0.311 → 0.011): the smoothing alone (targeted
  test); open for Matt. Fig 3e NE clean set becomes significant under FIG3-1 (session values identical).

## 2026-12-19 — `remote/dane-r-review-fixes`: review group 2 (code)

- H-1 / TM-1: delivered auto water counts as a reward everywhere "rewarded" is derived (`behavior.reward_delivered`,
  `reward_event_times`; trial table `rewarded` plus new `earned`, task-model outcome events, reward history, stage 1
  contexts, stage 6). 578 trials relabelled; auto-water trials weigh 0 in the RPE events.
- L-1: one lick rate (`trial_table.kept_licks`, `movement_kernel.lick_rate`: 40 ms refractory, choice lick kept, per
  50 ms bin); stage 2 and stage 3's effector section no longer use the all-licks Gaussian rate; optional lick
  smoothing is causal.
- P-2: stage 1's task traces count every session with the channel (`task_site_need_me=False`); sections with ME keep
  the ME rule. Stage 4 held (see ledger).
- FIG3-1: stage 3's fit-set summary takes the session median per site (`site_mouse(site_stat=...)`).
- T-2, P-1: text only (`docs/dane_results/`).
- Group-1 checker follow-ups: IMP-7 (stage 6 kick weights no longer filled; rows reached by a missing weight
  dropped), window coverage rule (`config.MIN_WINDOW_COVERAGE` 0.9 for every window mean), NaN-safe shift p values,
  iso cache check over present samples, F-3 gaps (panels read records through the key check; the trial table has a
  `key.json`; record fingerprints hold `TRIAL_COLS`); rerun-1 summary and crossings corrected.
- BAND-1 (coordinator's default pending Matt): stage 3 band correlation by multitaper
  (`signal.band_corr_multitaper`); iso bands and `slow_example` filtered on a mirrored extension.
- CHK-5 (coordinator's default pending Matt): an auto-water outcome has no model RPE, so the samples its
  "rewarded × RPE" kernel reaches are missing in stage 3's variance section (all its models, compared on identical
  rows): 1,067 events, 221 of 251 RPE sessions, 104,800 samples (0.475 %). `task_events(missing_value=)`,
  `task_model.value_design`, `encoding_model.Settings.rpe_missing`. P-2 stage 4 stays on the ME trial set (open for Matt).

## 2026-12-19 — `remote/dane-r-review-fixes`: review group 1 (missing-data rule and safe items)

- Missing data (Matt 2026-12-18: nothing is invented where no data exist): FIP gaps over 1 s are NaN
  (`fip_sessions.FIP_GAP_MAX_S`, F-1; the Iso grid follows, IMP-3); ME bins without video stay NaN (M-1);
  `task_model.lagged_columns` gives NaN for lags off the grid (IMP-1); fits in stages 2–6 and `fig/paper_2026_12/common.py`
  drop rows with a missing sample instead of `nan_to_num` (IMP-2) and count them (`n_samples_missing`, `missing_*`,
  count rows); no interpolation or zero-fill over empty ME bins (IMP-5); stage 6 drops a trial with no
  previous-outcome response (IMP-4). Code paths are unchanged when nothing is missing.
- Safe items: `config.channels_in` removed (C-1); `build_site_inventory` raises on an unmapped channel (G-1); switch
  history NaN where unknown (SW-1); cache keys hold the ME constants, the gap rule and the video-screen file, and the
  record caches are key-checked (F-3).
- New `shared/paths.py`: every stage output and cache default follows `DANE_SCRATCH` (Iso cache `DANE_ISO_CACHE`), so a
  rerun can write elsewhere without touching `scratch/dane/reorg/`.
- Ledger statuses in `docs/dane_review/ledger.md`. Not applied: `fig/wip_2026_12_14/rpe_psth.py` (outside the task).
- Fixes found in rerun 1: SW-1's first run keeps its known lower bound from the 4th response (`4e4a53a`; before it
  removed up to 159 site-trials per session); stage 4's fixed-kernel null takes window means over the samples present
  and refits the trials present (`364f2f6`, `873352f`, `c232c40`; before it was NaN for every shift).
- Rerun 1 of all stages and panels into `scratch/dane/review_fixes/rerun1/` (stored outputs unchanged, checked by
  checksum); table-by-table comparison in `docs/dane_reorg/compare_review_fixes_rerun1.csv` and `_summary.md`.

## 2026-12-17 — `remote/dane-movement`: I-10 merged and rerun into the stored outputs

- Merged `remote/dane-r-tail-movement` (with its check branch) as `6f19b58`; `precue_state_supp --part tail --sections
  tail_movement --overwrite` rerun into `scratch/dane/reorg/precue_state/supp_tail/` (78 s, log
  `rerun_i10_precue_state_supp.log`): 37 new files, the 34 `t10_*` tables equal the builder's, no earlier table changed
  (`settings.json` gains the `tm_*` fields).
- Fix: a run of some tail sections (`--sections`) rewrote `tail_counts.csv` with only the rows of the sections it ran;
  `main_tail` now keeps the stored count rows of the other sections. The stored table is byte-identical to before.

## 2026-12-17 — branch `remote/dane-r-tail-movement`: stage 6 T10, is the reward tail movement? (I-10)

- New supporting section `tail_movement` (T10) in `code/dane/analysis/precue_state_supp.py` (`--part tail --sections
  tail_movement`, ~50 s) and `code/dane/shared/tail_movement.py` (window counts and means, reward-free mask, lagged movement
  design, within-session thirds, circular shifts). New `Settings` fields `tm_*`; no existing table changes (the section is
  added to the registry and the figure list; `tail_counts` does not include it).
- R0/R1 raw movement after the outcome; A tail on still trials; B dose within rewarded trials; C movement weights fitted
  without reward applied to all movement (C1 with stage 6's reward terms, C2 far from rewards, 10 shifted controls).
  Results: `docs/dane_results/stage6_precue_state.md` T10; figures `supp_t10_tail_movement.png`, `supp_t10_raw.png`;
  outputs `scratch/dane/r_tail_movement/`. Ledger row I-10 in `docs/dane_movement_plan.md`.
- Revised after the independent check (merged from `remote/dane-r-check-tail-movement`): matched A (pre-cue ME matched
  within mouse × bin, with and without no late lick; unique-trial cells) as A's primary form (83–96 % kept); R1 adjusted for
  the previous outcome, reward-tail load, Q_chosen and trial position, with the split by previous outcome; C with stage 6's
  held-out reward prediction as covariate or offset (11–15 %) and the reward-free-only row; C2 with the checker's
  earned-reward rule reproduces its 38–43 % (mine 18–32 %), so C2 is marked unstable; B gains the pre-cue ME dose and a
  joint dose model. Earlier `t10_*` tables unchanged apart from added rows; new tables `t10_a_matched*`,
  `t10_r1_adjusted*`, `t10_r1_composition`, `t10_r1_match`, `t10_b_joint`, `t10_c_reward_coef`. Main figure redrawn,
  second figure `supp_t10_supp.png`; T10 text and Answer-in-brief item 6 rewritten as three converging estimates.

## 2026-12-17 — `remote/dane-movement`: Fig 4b to 12 s, Fig 5d with movement given the reward model's form

- Fig 4b (`fig4.py`, `B_XMAX = 12`): post-outcome traces drawn to 12 s in the original four-panel style (Matt). Stored
  traces still run to 20 s (stage 6 T5).
- Fig 5d (`fig5.py`): two columns added from stage 6 T1 (`t1_variant_mouse.csv`): "past licks" (every lick and ME onset,
  slope 0.24) and "past licks, unrewarded trials" (0.48), next to "movement measures" (0.44) and "past rewards" (0.10).
  Stars from the mouse slopes against 0; a mean bar per column.

## 2026-12-17 — `remote/dane-movement`: I-9 merged and rerun into the stored outputs

- Merged `remote/dane-r-figplan-analyses` (`c32e77a`). `outcome_coding_supp` and `precue_state_supp --part all` rerun into
  `scratch/dane/reorg/` from that commit (logs `rerun_i9_*.log`). Comparison with the tables from before
  (`docs/dane_reorg/compare_rerun_i9_2026_12_17.csv`): 120 identical, 43 new (identical to the builder's), 6 changed only
  in their lick-rate rows (`p6c_*`, `t5_bins`, `t5_survivor`, `t5_traces`; lick rate per 50 ms bin). Copies from before:
  `scratch/dane/reorg_before_i9_2026-12-17/`.
- "at equal RPE" replaced by "relative to the model's RPE" in `figS_switch.py` (label) and `build_slides.py` (slide text);
  no figure or deck regenerated.

## 2026-12-17 — branch `remote/dane-r-figplan-analyses`: figure-plan analyses into the stages (I-9)

- Fix round after the independent check (`docs/dane_reorg/check_figplan_analyses.md`, merged): new rows in stage 4's
  `switch` section (`switch_check_*` movement / licks / tail sets and the four rewarded-slope models, `switch_matched_*`,
  `switch_history_*` trials since the switch and switch back, `switch_licks`, `switch_next_pooled_*`), stage 6 T8 with
  pre-cue ME (`t8_switch_precue_me_*`, `t8_me_*`) and T9 spout against contra (`t9_spout_*`); `shared.switch.switch_history`.
  NE's pre-cue switch term does not survive pre-cue ME; DA's switch × reward is "relative to the model's RPE", first trial
  only, about 60 % with licks; DA's rewarded RPE slope given per model. Earlier tables identical (equivalence group
  `fix round`). Figure plan sections 15 and 16 and the plan row I-9 updated.

- Reran `panel_ne_partition`, `panel_joint`, `panel_laterality`, `panel_switch`, `panel_su_compare` on the capsule's
  tables (`scratch/dane/r_figplan/panels_capsule/`): the laptop numbers reproduce except Su comparison part 3 and the
  raw switch percentages of figure plan section 15 (details in the plan, I-9).
- Switch against stay: stage 4 supporting section `switch` (`outcome_coding_supp`), with control sets for the previous
  outcome and the held-out past-reward tail; stage 6 tail section T8 `switch_precue`. Laterality: stage 6 tail section
  T9 `laterality`. Rows and switch rule in the new `shared/switch.py` (`trial_outcomes` moved from `precue_state.py`).
- Lick rate around events per 50 ms bin without the 0.5 s running mean in both stages (stage 4 `lick_smooth = 0`, stage 6
  `lick_smooth_samples = 0`; `LEGACY_LICK_SMOOTH`). Panel 4b's computation moved into stage 6 T5 (`t5_p4b_*`).
- `panel_switch`, `panel_laterality`, `panel_4b` only read stored tables (`DANE_STAGE4_SUPP`, new `DANE_STAGE6_SUPP_TAIL`);
  outputs identical. Equivalence: `docs/dane_reorg/equiv_figplan_analyses.py` / `.csv`.

## 2026-12-17 — `remote/dane-movement`: figure-plan merged, cleanup of merged work branches (I-8, part)

- Merged `remote/dane-figure-plan` (paper figures 2–7, switch against stay, laterality, Su comparison, joint DA panel, deck v8
  sources). `fig/paper_2026_12/panel_6c.py` kept as the stored-table reader; the figure-plan side's unsmoothed lick rate
  for 6c is not yet in stage 4's supporting section.
- Deleted 30 merged `remote/dane-c-*` / `remote/dane-r-*` branches (local and GitHub) and 21 agent worktrees, after
  recording tips and merge commits in `docs/dane_reorg/branch_ledger_2026-12-17.md` (with a scratch manifest). Scratch kept.

## 2026-12-17 — branch `remote/dane-r-rerun`: rerun of the six stages from the integrated base (I-5)

- Snapshot of the stored outputs: `scratch/dane/reorg/` copied to `scratch/dane/reorg_snapshot_2026-12-13/` (1,886
  files, 7,600,068,686 bytes, counts and sizes verified).
- Rerun into `scratch/dane/reorg/` with default settings (no rigorous nulls), 12 workers at most; logs
  `reorg/rerun_2026-12-17_<stage>.log`, wall times `reorg/rerun_2026-12-17_times.txt`: signal_relations 832 s, supp 481 s;
  precue_state 1,026 s, supp 692 s; outcome_coding_supp 361 s; outcome_coding 709 s; trial_coupling 108 s;
  encoding_model 2,661 s; signals_overview 606 s, supp 373 s; iso_control 356 s (into `reorg/iso_control/`).
  No stage failed; no code changed.
- `docs/dane_reorg/compare_rerun_2026_12_17.py` → `.csv`: every stored table identical (≤ 1e-12, NaN / inf patterns
  equal) or extended with every old row unchanged (stage 1's 11 tables with the A-2 rows; stage 3 `counts`); 184 new
  tables, equal to the builders' own runs. Paper panels 6c, 6d, 7c and floor from the rerun equal
  `scratch/dane/paper_panels/` (only count-step labels differ). Result figures byte-identical; none copied.
- `docs/dane_reorg/check_doc_numbers_2026_12_17.py` → `.csv`: every number in the results documents looked up in the
  rerun tables; none changed.
- Documents: rerun notes in each stage document; `README.md` gains A-2 matched controls, A-3 reverse model, the T1
  movement tail, T5's 10 s traces and the A-1 iso bounds; stages 1 and 3 cite the iso result where they discuss motion
  artefact; stage 2 and README say which licking DA goes with; stage 6 cites A-1's sign test; figure plan section 8
  marked resolved / open. Plan: A-1..A-4, I-2..I-5 done, open notes recorded.

## 2026-12-16 — branch `remote/dane-r-stage6-wording`: stage 6 RPE-slope wording after the omission floor (I-4)

- `code/dane/analysis/precue_state_supp.py`: section `tail_gain` (T7, `--part tail --sections tail_gain`). It reads
  stage 6's stored `s5_rows` and `impulse_preds` and gives:
  - the RPE slope of the post level at fixed tail gains 0–1, with the tail (or the pre-cue level) as a covariate, by
    outcome for DA, NE and ME (`t7_gain*`);
  - the gain at which DA's slope crosses 0;
  - the split-half reliability of the held-out tail and the slope corrected for it (`t7_reliability*`,
    `t7_disattenuated_mouse`), ported from `docs/dane_reorg/check_stage4_supp_c4a*.py`.
  New tables only. `analysis/precue_state.py` is unchanged.
- `docs/dane_reorg/equiv_stage6_gain.py` → `.csv`:
  - T7 equals stage 4's `floor_gain`, `floor_gain_mouse` and `floor_gain_k0` (difference 0);
  - the reliability and the corrected slope equal the check's (≤ 1e-11);
  - the rebuilt tail equals the stored `tail_win` (3e-14);
  - stage 6's stored tables are reproduced by a rerun on this branch.
- `docs/dane_results/stage6_precue_state.md`:
  - answer 3, section 5(c) (fitted-gain columns, gain table, reliability, reading with the alternative), "What this
    means" and the advice are rewritten. DA's unrewarded slope after the tail lies between −0.13 and +0.09, with +0.18
    (gain 1) the upper bound;
  - new T7 subsection;
  - the three "pending I-4" notes are removed.
- `docs/dane_results/README.md`: the stage 6 bullet now leads with the range, not +0.17.
- `docs/dane_results/figure_plan_draft.md`:
  - Fig 4b now runs to 10 s, with a 15 s long-ITI panel;
  - Fig 7's claims, section 3 gap 3, section 8 item 1, section 9 rows and the choices line are brought in line with
    the range statement.

## 2026-12-16 — branch `remote/dane-r-stage4-supp`: I-3 and I-4, stage 4 supporting sections

- `code/dane/shared/stage4_trials.py`: stage 4's trial set, long frame and record loader, moved out of
  `analysis/outcome_coding.py` (identical rows) so the supporting file can build the same rows.
- `code/dane/analysis/outcome_coding_supp.py`: sections `rachel_psth` (Rachel's recipe; site and mouse units),
  `rpe_thirds` (PSTHs by within-outcome RPE third, also minus the movement kernel), `rpe_panels` (the computation of
  paper panels 6c, 6d, 7c) and `omission_floor` (slope-0 vs slope-1 test on three starting levels, variance and timing
  checks, time since reward). `rpe_group` with `Settings.rpe_grouping` (outcome first; `LEGACY_RPE_GROUPING`).
- `code/dane/analysis/outcome_coding.py`: `methods_mouse.csv` (per-mouse values of the methods panel); the other 43
  outputs are identical.
- `code/dane/fig/paper_2026_12/panel_{6c,6d,7c}.py` only read stored tables (`common.STAGE4_SUPP`).
- Equivalence and checks: `docs/dane_reorg/equiv_stage4_wip.{py,csv}`, `equiv_stage4_m12l3_gap.py`,
  `equiv_stage4_rachel_3ch.{py,csv}`, `check_stage4_floor_tail_covariate.{py,csv}`. Results: stage 4 document, sections
  "traces by RPE group" and "omission floor".
- Fix round after the independent check (`docs/dane_reorg/check_stage4_supp.md`): `omission_floor` adds the slope three
  ways (trial level beside bin means), the simulated additive dip and hard floor, dF/F and session percentiles, the gain
  table (fixed k, fitted gain, zero crossing) for DA/NE/ME, RPE in the dip with the tail held, and the gap cell-rule
  sensitivity; all reproduce the check (`docs/dane_reorg/equiv_stage4_check.{py,csv}`). Wording: the floor result is
  graded (minimum follows the tail at 0.07–0.16, "sub-additive, floor-like"); DA's unrewarded RPE slope after the tail
  is not established either way. `Settings.floor_half_depth`, `floor_level_window`, `gap_tail_col`; `panel_floor.py`
  reads the stored `pfloor_*` tables (output identical); `main` of both stage 4 files refuses to overwrite a stored
  stage folder under `scratch/dane/reorg` without `--overwrite`. Proposed stage 6 wording:
  `docs/dane_reorg/stage6_wording_after_floor.md`.

## 2026-12-16 — branch `remote/dane-r-stage6-supp`: I-2, the WIP tail analyses into stage 6

- Fix round after the independent check (`docs/dane_reorg/check_stage6_supp.md`): T1 movement-tail variants as
  rerunnable rows (`t1_variants.csv`: lick-bout onsets, ME onsets, licks, events after unrewarded outcomes, events
  > 15 s after a reward, joint-fit parts, random 24 % and time-shifted controls); the T1 answer rewritten (the movement
  tail's 56 % is lick counts, i.e. consumption; movement not tied to consumption removes 2-11 % but is a weak tail).
  T5 drawn to 10 s with coverage by trial and per mouse, 10-15 s only as a labelled long-ITI panel, survivor-bias table
  (`t5_survivor.csv`). T3 adds leave-one-session-out and within-session time-block rows. T4 alternative-explanation
  line. `Settings` holds the one-exponential start and bounds; `main` / `main_tail` refuse to overwrite an existing folder
  under `scratch/dane/reorg` without `--overwrite`; `equiv_stage6_wip.py` counts NaN-vs-number cells. Stage 6's
  tail-removed RPE statements marked "under revision, pending I-4".

- `code/dane/shared/impulse_basis.py`: the impulse model's `tent`, `demean`, `lsq`, `folds` (moved unchanged from
  `analysis/precue_state.py`, which imports them) and `event_tent_sums`. Stage 6's 135 tables rerun identical.
- `code/dane/analysis/precue_state_supp.py`: sections T1–T6 (`Settings`, `run_tail`, `main_tail`, `plot_*`,
  `--part tail`): value slope with movement covariates and a held-out movement tail of equal form (licks + ME onsets),
  go-cue traces by Q tercile, variance in sample and cross-validated, what the tail is, post-outcome licking / ME / DA /
  NE to 20 s, the example session. DA: movement tail removes 56 % of the Q slope against 82 % for the reward tail, at
  equal held-out R². Results: `docs/dane_results/stage6_precue_state.md` section 8; equivalence with the WIP scripts:
  `docs/dane_reorg/equiv_stage6_wip.csv`. `fig/wip_2026_12_14/` left in place.

## 2026-12-15/16 — branch `remote/dane-r-iso-control`: A-1, isosbestic control

- `code/dane/shared/iso.py`: Iso and the uncorrected sensor (bleach-only stage, 3 Hz) of every fibre from the processed
  NWBs on public S3, cached per session in `/root/capsule/scratch/dane/iso_cache/` (296/296 sessions, 662 channels);
  the NWB's corrected stage equals the asset's `data` exactly.
- `code/dane/analysis/iso_control.py`: corrected / uncorrected / Iso through stage 1's events, stage 2's r with ME,
  stage 3's model and stage 6's reward tail, in units of the corrected trace's SD. NE: a shared artefact above 2.6–8.4 %
  of each headline effect is excluded (bootstrap CI over mice; × 1.3 for NE's gain), and the correction (beta ~1.3,
  fitted below 0.05 Hz) adds +40 % Iso noise. DA: Iso carries inverted dopamine (Matt, 2026-12-16), so no bound; the
  sign test calls the reward tail dopamine-like, fast responses undetermined. Also bands, a positive control, a
  broken-Iso rule and uncorrected NE as a sensitivity. Results: `docs/dane_results/iso_control.md`.

## 2026-12-14 — branch `remote/dane-figure-plan`: paper figures and slides, second pass

- Deck v8: `fig4.panel_c` draws each bin at the median time of its trials (`fig4.bin_medians`; the 20–60 s bin at
  24 s, not its geometric middle of 35 s), axis 5–30 s. `build_slides.py`: the pending edits (lick rate, switch
  slides, summary bullets) and two supplementary slides comparing with Su et al.
- `code/dane/fig/paper_2026_12/build_slides.py`: outline slides for the three sections, a main point and a
  transition in the speaker notes, question boxes, a diagram slide type, description slides for the two models.
- New panels for the slides: `fig3.panel_c_example` (the between-trial movement model on one session),
  `fig4.panel_trials_seconds` and `fig4.panel_exponential` (stored stage 6 tables), `fig6.panel_shared`,
  `fig7.panel_joint_traces` / `panel_joint_slope` / `panel_schematic`. `fig5.panel_b` now shows recorded minus
  predicted.
- New analyses, run locally on stored tables (not yet on Code Ocean): `panel_ne_partition.py` (NE response variance
  that goes with movement only, RPE only, both) and `panel_joint.py` (DA through the trial against the level
  predicted from past rewards at each moment). Numbers and changed readings: `docs/dane_results/figure_plan_draft.md`
  section 12.
- `fig4.trials_seconds_shares`: per mouse, how much of the variation between the cells of the seconds-against-trials
  panel the time bin, the trial number and the two stored models account for; printed when `fig4` is built and
  quoted on the slide in place of the single-trial held-out R².
- `panel_switch.py`: switch against stay in stage 4's trial model and Fig 5d's regression, and the next switch
  from the outcome response (per-mouse logistic). Plan section 15; one changed reading (DA's rewarded RPE slope
  minus the level before the cue is positive with a switch term). `panel_switch traces` adds outcome-aligned
  traces after a stay and a switch (`traces.parquet`, `raw.csv`); `figS_switch.py` draws the supplementary figure (panel c now DA and NE).
- `panel_su_compare.py` / `figS_su_compare.py`: Su et al. (Nature 2026) tests on our data: switch at the go cue
  (with RT, value, outcome/RPE added), level before ignored go cues, pre-cue switch with previous ignored and RT,
  change in choice likelihood against the outcome response. Plan section 16.
- Lick rate in the event-aligned panels (`panel_4b`, `panel_6c`) is now licks per 50 ms bin without smoothing
  (`common.lick_rate`); the 0.5 s centred running mean showed licks before the choice. `common.rachel_rows` reads
  stage 4's trial set from `s5_rows.parquet` where the capsule data are not mounted. Plan section 14.
- Laterality (supplementary): `panel_laterality.py` (left against right DA site of a mouse: agreement and the
  main slopes on each side; contra against ipsi choice for DA and NE) and `figS_laterality.py`. Results in
  `docs/dane_results/figure_plan_draft.md` section 13; `docs/dane_results/local_panels_prompt.md` is the prompt
  to rerun the three laptop analyses on Code Ocean.
- `panel_joint.py`: a second prediction that adds the trace of the trial's own outcome from 5 s after it; window
  to 15 s (a mouse's value at a time needs 20 trials; a time point 12 mice); tests of recorded minus each
  prediction at 5 to 8 s and 8 to 12 s. `fig7.panel_joint_traces` draws it dotted.

## 2026-12-14 — branch `remote/dane-wip-tail-rpe-figs`: work-in-progress figures for two working decks

- `code/dane/fig/wip_2026_12_14/`: exploratory figure scripts for the RPE-section mock-up and the reward-tail deck
  (Rachel's PSTH recipe on stage 4 trials; tail model walk-through; tail vs value views; a new movement-covariate
  control of pre-cue DA's value slope). Not yet in the stage layout: `README.md` there lists files, outputs and
  known issues; `REFACTOR_PLAN.md` proposes where each piece goes.

## 2026-12-14 — branch `remote/dane-consolidation`: stage 1 task vs between-trial events

- `code/dane/analysis/signals_overview.py`: new primary section `movement_contexts` (Matt's categories): DA, NE and
  ME at task events aligned to the go cue (rewarded, unrewarded, no response) and at between-trial events (lick
  bouts, ME onsets with licking, ME onsets without licking; the stage 1 ITI rule), with the time from the last
  outcome and reward to each between-trial event. Figures `fig_movement_contexts.png` (task and between-trial rows
  share a y range per signal) and `fig_context_timing.png`. `movement_types` becomes supporting.
- Result: the cue alone gives DA 0.51 z, so stage 1's "DA follows task licking" was largely the cue; between trials
  DA does not change over 0–1 s at licking (a brief rise and a dip cancel). Stage 1 results section 3 (old 3 is 3b),
  answer 2 and the results README updated.
- Deck: slide 8 replaced by two slides (traces; per-mouse responses), figures from `scratch/dane/deck/deck_s1_contexts.py`.

## 2026-12-10 — branch `remote/dane-consolidation`: scientific consolidation proposal

- `docs/dane_consolidation.md`: review of the movement and DA–NE coupling modules as a whole; five-stage order,
  shared defaults, reassessed to-dos, restructuring plan and a module mapping. Proposal only; no analysis code changed.
- Checks E1 and E2 from that document (`docs/dane_ports/c1_ne_precue_check.py`, `.md`): where NE's within-outcome
  RPE slope lives (pre-cue vs post-outcome level, three baseline conventions, ME as level and pre-cue term,
  matching on pre-cue ME) and M-8's reward-history kernel by current outcome. A check script, not a module.

## 2026-12-10 — branch `remote/dane-movement`: M-10 step 2, M-12 follow-ups and the fip_15 port merged

- M-10 step 2 (approved by Matt): ME matching, the pre-outcome baseline check and the time-resolved within-outcome
  RPE slope (`analysis/rpe_slope_timecourse.py`). Next: RT out of the nuisance terms.
- M-10 (d) rerun (approved): the time course reported without RT (figures) and with RT as a nuisance term, side by
  side; `trial_frac` kept. In both, DA reverses after the outcome and NE grows after it on rewarded trials; NE's
  unrewarded growth and ME's growth depend on RT.
- M-12 follow-ups (approved): seconds vs trials, response by previous outcome, licks/ME in the impulse model,
  elapsed time, tail parts vs RT, kick scaling (`docs/dane_ports/m12_leftovers*.md`).
- M-7 `fip_15` port and DA–NE trial coupling (approved): `analysis/task_responses.py`, `analysis/task_coupling.py`.
  Next: reward-peak / dip timing, drift control, `poor_model_fit` out of the RPE control.
- M-7 `fip_15` step 2 (approved): `analysis/task_coupling_timing.py`. DA reward-peak and dip timing, slow-drift
  control, movement-shared fraction (window ME level + licks removes ~20–27% of the size coupling, none of the
  timing coupling). TODO: better peak / onset detection for the timing analysis.

## 2026-12-09 — branch `remote/dane-movement`: M-9 steps 1–3 merged

- M-9 `iti_kernel_prediction` (approved by Matt): ME (+ lick) kernels fit on inter-trial time predict the outcome
  period; RPE terms on the residual. Default kernel: ITI only, ITI licks kept, ME + lick rate on raised cosines. NE
  RPE | unrewarded is carried by the movement prediction (across mice); NE RPE | rewarded and DA's RPE terms survive.
  The copied S-4 lick rule in `iti_kernel_step2/3` now imports `shared.trial_table.refractory_mask` / `choice_licks`.

## 2026-12-09 — branch `remote/dane-movement`: M-8 step 1 merged

- M-8 `reward_history_movement` step 1 (approved by Matt for now): reward-history kernels of DA, NE and ME with ME,
  lick and RT covariates on the co-authors' definition (checked exactly against Rachel's code in the asset) and ours.
  NE's history weights do not survive ME + licks; DA's survive. To do: Stefano's `bayer_glimcher` (baseline as a
  regressor) when available; the NE result (important).

## 2026-12-09 — branch `remote/dane-s3-value-cols`: `Q_sum` / `RPE_earned` in the session loader (S-3)

- `shared/fip_sessions.py`: `TRIAL_COLS` now includes `Q_sum` and `RPE_earned`, so the value-weighted events of
  `shared/task_model.task_events` build from the default loader. New `VALUE_COLS`: if a session's `df_trials` lacks
  either column it is added all NaN (value events then weight every trial 0) instead of being left out. A column
  asked for twice is read once, at its last place, so modules that add the two columns themselves
  (`task_regression`, `rpe_coding`, `trial_table`) keep their column order and cache key.
- All 296 `DANE_bilateral` sessions have both columns; the 10 `poor_model_fit` sessions have them all NaN.
- Checked (`docs/dane_ports/s3_value_cols_check.py`): loader records identical before/after except the two added
  `trials` columns (36 3ch pairs, 296 bilateral sessions, the three modules' column lists); M-3 `task_regression`
  on `DANE_3channels_curated` writes identical tables; `s3_task_model_check_all.py` with the default columns on one
  session per 3ch mouse gives identical inputs and event blocks.

## 2026-12-09 — branch `remote/dane-movement`: M-14 go-cue check and M-11 step 1 merged

- M-14 go-cue check (`docs/dane_ports/m14_gocue_check.py`): with go cue −0.5…+3 s masked as well as lick bouts, DA's
  dip-then-peak relation to movement persists (peak − null 0.125 → 0.136, 13/13 mice); NE unchanged.
- M-11 step 1 (`analysis/rpe_decoding.py`, `docs/dane_ports/m11_rpe_decoding_raw.md`), merged as is with the
  negative out-of-fold R² for within-outcome RPE kept as a TODO.

## 2026-12-09 — branch `remote/dane-movement`: S-4b merged as a control

- S-4b (`shared/heldout_windows.py`, `docs/dane_ports/s4b_heldout_windows.md`): data-driven outcome windows chosen on
  held-out sessions (method B). Held-out effects are within ~1% of method A and no p crosses 0.05. Matt decided:
  method A (`data_A` in the S-4 table) stays the default; method B is the control that validates it
  (`load_heldout`, session split, alternate sessions, two-fold cross-fitted).

## 2026-12-09 — branch `remote/dane-movement`: M-7 step 3 merged; S-4 table version 2 is the default

- M-7 step 3 (approved by Matt): 3a licks vs RPE within outcome; 3b inter-lick intervals show a double-detection
  cluster at 15-25 ms (real licks from ~80 ms). `shared/trial_table.py` now filters licks at 40 ms (both spouts,
  earlier lick kept, choice licks protected) and adds per-window lick counts by default (Matt: filtering is the
  default). The default cache `scratch/dane/s4/trial_table/` is version 2; version 1 (2026-12-07) is kept in
  `trial_table_v1/` (`TABLE_DIR_V1`; build it with `--refractory 0 --no-window-licks`). Only lick columns differ.

## 2026-12-09 — branch `remote/dane-movement`: M-12 `precue_state` merged

- Approved by Matt 2026-12-09. Port of `fip_19` (101/101 on the 3ch mice) plus: reward tail of the last outcome
  (`m12_reward_tail.py`), Rachel's streak curve (`m12_streaks.py`), summed outcome impulse responses
  (`m12_impulse.py`: predicts the streak curve held out, slope 1.01; reward kernel τ 6.6 s), tail vs Q for RT
  (`m12_tail_vs_q.py`). Report `docs/dane_ports/m12_precue_state.md` reorganized from observations to models,
  port and first controls in a supplement.
- The merge commit `63fcbd4` was committed with conflict markers in this plan's M-10 to M-12 rows; fixed in the
  next commit (HEAD's rows kept, M-12 row updated).

## 2026-12-09 — branch `remote/dane-movement`: M-7 step 2, M-10, M-14, M-16, M-17 step 1 merged

- Approved by Matt 2026-12-09, merged with `--no-ff`: M-7 step 2 (`rpe_coding` on the S-4 table, every window set,
  site and pair rules), M-10 step 1 (`lick_matched_outcome`: lick matching removes no RPE slope), M-14 step 1
  (licks vs whisker pad vs whole frame against DA and NE), M-16 step 1 (`cue_startle` raw look; per-trial
  interpolation for averages; `df_fip` is 3 Hz zero-phase low-passed), M-17 step 1 (opposite-NAc DA control).
- Decided: refractory filter on S-4 lick times (30-40 ms) and lick counts per outcome window; M-12 approved, its
  report to be reorganized around the reward tail, streaks and impulse response.

## 2026-12-07 — branch `remote/dane-movement`: M-7 `rpe_coding` step 1 merged

- Port of `fip_16` (from `remote/dane-m7-rpe-coding`): `analysis/rpe_coding.py`, `fig/fig_rpe_coding.py`; 201/201
  quantities match the notebook's own code on the 3ch mice (max diff 9.1e-14). `poor_model_fit` sessions dropped by
  default (no change on `DANE_bilateral`). Report: `docs/dane_ports/m7_rpe_coding.md`.
- Decisions (Matt): lick RT only until pose tracking; site rule for single-signal analyses, pair rule for DA-NE ones.

## 2026-12-07 — branch `remote/dane-movement`: S-4 per-trial table merged

- `code/dane/shared/trial_table.py` (from `remote/dane-s4-trial-table`): one row per trial (flags, outcome, choice,
  value columns, RT, lick measures incl. other-spout licks) and one row per trial x signal (FIP channels and three ME
  traces: pre-cue and pre-outcome baselines; five fixed outcome windows plus method A, raw and pre-cue-subtracted),
  every session of `DANE_bilateral`, cached in `scratch/dane/s4/trial_table/`. Reproduces S-4 steps 1-2; matches the
  asset's 0.33-1.5 s column at r 0.999. `rt_me` not for use yet (under investigation). `shared/motion_energy.py`:
  `roi=` option. Report: `docs/dane_ports/s4_trial_table.md`.

## 2026-12-06 — branch `remote/dane-movement`: final runs of M-2, M-4, M-5 and S-9 merged

- Final runs (from `remote/dane-final-runs-1`): M-2, M-4, M-5 on `DANE_bilateral` + ME asset `fa56230e`,
  106 sessions, 10 mice. `signal_correlation` gains `n_jobs` (pre-drawn shifts, identical tables at 1 and 6
  workers). Report: `docs/dane_ports/final_runs_1.md`.
- S-9 (from `remote/dane-s9-shared-consolidation`): `shared/sites.py` (`select_sites_with_me`, the site
  selection M-2 and M-3 each had a copy of, differences kept as options), `norm_xcorr` / `circular_xcorr` /
  `circular_shifts` / `band_corr_with_null` in `shared/signal.py`, `shift_p` / `shift_z` in `shared/stats.py`.
  All 65 output tables of M-2 to M-6 and the site lists identical. Report: `docs/dane_ports/s9_shared_consolidation.md`.

## 2026-12-05 — branch `remote/dane-movement`: M-3 `task_regression`, M-6 `residual_coupling`, M-1 R² merged

- M-3 (from `remote/dane-m3-task-regression`): port of `fip_14` and `fip_13` §1-3, site rule by default.
  Exact against the notebooks' code on the 3ch mice. Report: `docs/dane_ports/m3_task_regression.md`.
- M-6 (from `remote/dane-m6-residual-coupling`): port of `fip_13` §4-5, exact on the 3ch mice, plus a new
  DA-NE covariance decomposition (task first / ME first, shifted-ME null, covariance vs SD split of the
  rise in residual r). Report: `docs/dane_ports/m6_residual_coupling.md`.
- M-1 (from `remote/dane-m1b-me-task-cv`): `men_02` §3, cross-validated R² of Q_chosen with the
  session-permutation null; 60/60 saved `men_02` rows reproduced.

## 2026-12-05 — branch `remote/dane-movement`: S-3 `task_model` checked on all 3ch sessions

- `shared/task_model.py` against `fip_utils` on all 33 sessions with bottom-camera ME (3 mice): inputs,
  every event block, `fip_13`'s fits and `fip_14`'s three task models with and without ME agree to
  rounding. `task_events` with `rng` now draws its permutations in the flat code's order (Q_sum, then the
  two RPE events) whatever is requested, so `fip_14`'s shuffled-RPE null is reproduced exactly; before,
  the same seed gave different shuffles. Scripts and results in `docs/dane_ports/s3_task_model_*`.

## 2026-12-05 — branch `remote/dane-movement`: M-4 `signal_correlation` and M-1 `me_task` ported

- M-4 (merged from `remote/dane-m4-signal-correlation`): `analysis/signal_correlation.py` +
  `fig/fig_signal_correlation.py`, port of `fip_10`. All 63 per-mouse values `fip_10` printed for the 3
  mice of `DANE_3channels_curated` match. Report: `docs/dane_ports/m4_signal_correlation.md`.
- M-1 (merged from `remote/dane-m1-me-task`): `analysis/me_task.py` + `fig/fig_me_task.py`, port of
  `men_00` (clock check, ME by outcome, Fig 1 ME panel) and `men_02` (pre-cue ME vs Q_chosen with the
  session-permutation null). Exact against the notebooks' code on the 3ch mice; with the 4ch mice's
  trials and licks from `DANE_bilateral` it reproduces every saved 9-mouse number in scope. Default run
  (`DANE_bilateral` + `fa56230e`): 258 bottom / 231 side sessions, 15 mice. `men_02` §3 (cross-validated
  R²) not ported. Report: `docs/dane_ports/m1_me_task.md`.

## 2026-12-05 — branch `remote/dane-movement`: M-2 `movement_responses` finished

- Merged from `remote/dane-m2-movement-responses`: optional `sessions=` / `--sessions-file`, PNG next to
  each PDF, `fig/fig_movement_responses.py`. `fip_12`'s own cells on the same input give identical
  per-session numbers. No censoring of windows at neighbouring events (Matt: none in this module for
  now). Report: `docs/dane_ports/m2_movement_responses.md`.

## 2026-12-05 — branch `remote/dane-movement`: M-5 `transients` ported

- `code/dane/analysis/transients.py` + `fig/fig_transients.py`: port of `fip_11` (merged from
  `remote/dane-m5-transients`). On the 3 mice of `DANE_3channels_curated` it reproduces every per-mouse
  number `fip_11` printed; the other 6 mice need the 4-channel rebuild `ddcccb0f`, not attached.
  Report: `docs/dane_ports/m5_transients.md`. Plan: notebook checks on those 3 mice suffice; final runs
  use `DANE_bilateral` + the full ME table.

## 2026-12-05 — branch `remote/dane-movement`: ME table for all FIP sessions attached

- The capsule's `fip_motion_energy_aligned` mount is now asset `fa56230e` (2026-11-20, 300 sessions)
  instead of `e542022e` (97 sessions). The 194 old index rows are repeated unchanged, so the `fip_*` /
  `men_*` notebook results stand. It covers 294 of `DANE_bilateral`'s 296 sessions (259 with a usable
  bottom camera, 15 mice). Plan (S-6) and `CLAUDE.md` updated.

## 2026-12-04 — branch `remote/dane-movement`: DA/NE paper modules

- `docs/dane_movement_plan.md`: analysis modules for the DA/NE paper, status table, parallel lanes,
  figure map and open decisions.
- `code/dane/`: staging mirror of `da-ne-paper-figures/code/`, seeded from its `movement/analysis`
  branch at `37b5d8f` (`shared/`, `analysis/movement_responses.py`, Rachel's PSTH module and figure
  script), with that repo's `CLAUDE.md` as `UPSTREAM_CLAUDE.md`. No code changes.

## 2026-12-01

### Plan for one LC × RT notebook, and spike times for local runs

- `docs/lc_rt_encoding_plan.md`: design of `eph_12_lc_rt_encoding` (not yet built). One rule (a count window is
  used only on trials whose movement starts after it), one statistic (detrended Spearman r of count and RT with a
  trial-shift p), units as the level of inference, one section per sub-question (baseline, burst size and timing,
  time course, direction, effect size and controls, models).
- `code/export_spikes_for_local.py` (Code Ocean): the filtered units' spike trains on the session clock into
  `scratch/for_local/eph_spikes/`, so spike analyses can run locally. Not yet run.

## 2026-11-30

### `eph_11` made readable

- Sections renamed as the questions they answer, a "how to read" note per figure, effects as % change in the
  chance of moving, and a §9 answer table.
- §4: firing on fast and slow trials aligned to the cue and to onset (`srt.aligned_rates`, cached as
  `rates.parquet`) replaces the GLM kernel plot.
- §5: one figure (which measures predict onset, alone and with controls; each count unit's direction; how far
  back spikes count, sign-aligned).
- §6: the jitter kept spikes inside [0, onset − guard), which by itself relates them to RT (`post` rose to 1.29
  at ±100 ms); the null is now jittered the same way (`srt.jitter_test`, cache `jitter_v2_guard25.parquet`).
- T4 (threshold and fixed-delay signatures) removed: a rate difference produces both, so it could not
  separate count from timing; `srt.threshold_delay_stats` removed.

### `eph_11` results

- Code Ocean run (92 units, ~10 min); per-unit results copied to `data/for_local/eph_11/` so the analysis cells run
  locally. Pre-onset spike count predicts onset in 27/92 units (half after behavioural controls), integrated over
  ~150 ms; spike timing adds little. §5 adds a sign-aligned lag kernel and the held-out gain of the count units; §10
  interpretation and `docs/readiness_vigor_results.md` written.

### `eph_11` rebuilt: spike count vs spike timing and RT

- `code/eph_11_spike_count_timing_rt.ipynb` replaces `eph_11_movement_free_rt_encoding`. Designed from the question
  of whether more or fewer (or earlier) LC spikes predict when the movement starts: RT as time-to-event, only spikes
  before onset − 25 ms; five models (reverse, count, timing, tonic, shared cause) and five tests (cue- vs
  movement-locked GLM, discrete-time hazard with count / timing / tonic / synchrony contrasts, count-preserving
  jitter, threshold and fixed-delay signatures, behavioural and population controls) against a trial-shift null.
  Units primary; leave-one-mouse-out and guards 0/50 ms as sensitivity. Code Ocean only; not yet run.
- `code/spike_rt.py` (`srt`): the machinery. `ephys_utils`: `binned_counts` / `build_binned_counts_df` removed (only
  the old `eph_11` used them).

## 2026-11-28

### Pre-cue DA and NE vs readiness (`fip_19`)

- `code/fip_19_readiness.ipynb`: pre-cue (−1–0 s) DA and NE vs first-lick RT on the 97 FIP sessions (detrended,
  circular-shift null), reward history → pre-cue level → RT mediation, go-cue response vs RT on slow trials.
  `reward_before_choice` rebuilt as reward time < choice time without extra reward (0 FIP trials). Pre-cue DA is
  higher before faster licks in 9/9 animals and carries 9–13% of reward's effect on RT; NE is coupled with either
  sign and carries ~1%, as the LC units do.

### Movement-free RT encoding (`eph_11`)

- `code/eph_11_movement_free_rt_encoding.ipynb`: `eph_01`'s 0–0.2 s RT fit on trials whose window holds no
  movement (RT ≥ 0.2 s) and on trials where it does, with the pre-cue fit as control for the restricted RT range;
  by mouse; detrended; the first spike after the cue in a window that ends before the movement (2026-11-30). Local
  result: the negative units' (15) count tracks RT beyond their early cue-timed spike (14/15) and only when the
  movement is in the window, so it is most likely movement-related (movement-aligned check on Code Ocean); the positive
  units (23) keep their coupling without movement, but 16 are mouse 782394's. Code Ocean sections (not yet run):
  time-resolved fits in 50 ms bins on trials not yet moving, movement-aligned bins, and `eph_08`'s 0–0.5 s fit
  against the rate from the go cue to movement onset.
- `ephys_utils`: `binned_counts`, `build_binned_counts_df` (trial × unit × bin counts around an event).

### Readiness vs vigor: results (`kin_09` follow-ups, `eph_10`, `docs/readiness_vigor_results.md`)

- `kin_09` run on the real trial tables; added the reward-integration time-constant scan (A2 verdict reads it),
  staying vs switching, time since the last movement, and RT × vigor coupling beyond the shared drivers.
- `code/eph_10_premovement_readiness.ipynb` (A3): pre-cue LC firing vs RT and vigor with movement trials excluded,
  detrended coupling against a circular-shift null, reliability, reward/RPE, unit properties, the 0–0.2 s window.
- Verdicts: A1 pass, A2 fail (same reward time constant, ~2–3 trials), A3 pass with caveats (RT coupling in a subset
  of units and 9/15 mice; vigor | RT weak, negative). Decision: go, narrower. `docs/readiness_vigor_results.md`.
- `signal_utils`: `rank_corr_shift_null`, `running_median_detrend`. `readiness_vigor`: `reward_history`,
  `movement_before_cue`, `choice`/`switch`.

### Readiness vs vigor: `kin_09_readiness_vigor` (A1, A2)

- `code/kin_09_readiness_vigor.ipynb`: trial table and inclusion; RT floor; amplitude adjustment; what the first
  movement is; A1 (log RT × vigor, raw / detrended / differenced, secondary measures, 50 ms floor); A2
  (reward-history kernels, lag-1 dominance and τ; `q_sum` and previous-trial RPE on Code Ocean); verdicts. Not yet
  run on real trial tables (the analysis cells skip without them).
- `code/readiness_vigor.py` (`rv`): per-trial first-movement table; trial types from each session's
  `trials.parquet` only (responded = `animal_response` in {0, 1}, rewarded = `earned_reward`), not from the
  lick flags; extra rewards (auto/manual water) and rewards before the choice excluded with the trial after each,
  and kept out of trial-to-trial differences and reward-history lags; amplitude-adjusted vigor.
- `code/export_trials_for_local.py` (Code Ocean): copies the pooled sessions' `trials.parquet` for local runs into
  `kin_utils.LOCAL_SESSION_ROOT`; `kin_utils.session_root()` picks the batch or the local copies.
- `code/model_latents.py`: `kin_07`'s model-latent functions (`kin_07` keeps its copies); `build_trial_latents`
  takes `session_dir` and `drop_reward_before_choice`.
- `docs/readiness_vigor_plan.md`: §9 decisions (amplitude measure, RT floor 30 ms, engagement rule) and status.

### Kinematics core: Code Ocean rerun and comparison (branch `kinematics-v052`)

- All 22 `kin_*` / `eph_*` / `val_*` notebooks rerun on library 0.5.3 (2026-11-25). Fixed first, both older bugs:
  `eph_00`'s raster cells (event names, trial IDs, spike clock; they had never run) and `eph_04`'s mesh path.
- Against each notebook's last run: 44 → 40 sessions, 104 → 93 units (the 11 in the 3 timing-refused sessions),
  `eph_08` 88 units with RT and CCF (41 FDR-significant, reference 43); `val_02`/`val_03` per-session numbers
  identical; `kin_06`'s positions shift with the new jaw (~3 px), decode AUC 0.835 → 0.841, its per-session
  Stay R vs Switch→R test p 0.027 → 0.080 (§8.5's numbers updated).
- `check_kin02_kin05_trials.py`: `kin_02` is identical on the 12,979 trials both tables have; its changes come from
  the 4 dropped sessions and 1,642 trials the old table lacked (their movements had gone into the session's last
  trial). That is also `kin_05`'s old maximum of 3,326 movements per trial and r = 0.687 (0.124 without those 19
  trials, new 0.121).
- `val_03`/`val_04` list session folders only (they took the batch's `errors.txt` for a session).

## 2026-11-23

### `fip_18` and the isosbestic controls moved to `fip-controls` (branch `me-roi`)

`code/fip_18_iso_correction.ipynb` and `code/fip_isosbestic_todo.md` moved to the personal repo `fip-controls`
(`notebooks/01_iso_correction.ipynb`, `TODO.md`), which collects the work on the FIP control channels: the iso
correction, fiber events, and the ITI square wave (aind-fip-qc-raw#30). `scratch/fip_18/` and the `fip_18_*`
figures moved with it. `fip_utils` keeps its NWB-stage functions; the repo has a verbatim copy.

### FIP sessions with usable motion energy, per mouse (branch `me-roi`)

`code/me_session_accounting.py` writes `docs/me_session_accounting.md`: for each of the 15 mice, the FIP sessions
with usable bottom- and side-camera ME, alone and with the same-side DA + LC pair and the 97-session analysis set,
and the excluded cameras by QC category (clock step, trigger count, clock rate, unreadable, overexposed, blurred,
image changed). It reads only the two tables in `inputs/`. Of 301 sessions, 264 bottom and 236 side cameras are
usable; of the 97 analysis sessions, 88 have bottom-camera ME. Bottom-camera losses are timing (28 clock steps,
6 trigger counts) with 3 image exclusions; the side camera loses another 33 to overexposure (809487 all 13
otherwise usable, 818586 18).

## 2026-11-20

### `men_06` §8–10: a whisking index, the pad's timing around licks, the whisking rhythm by pixel (branch `me-roi`)

§8 tracks whisking over time: in 0.5 s windows (50 ms step), log10 power at 16–30 Hz minus at 2–8 Hz, relative to
still segments. After the go cue, the choice and lick-bout onsets the pad's index stays ~0.2–0.25 above still
(bottom ~0.1, side whole frame ~0); it drops 0.6–0.9 at every movement onset on every trace, because an onset adds
low-frequency power, and it is noisy where ME is at its floor. §9 replaces the 100 Hz lick-triggered lag: at 500 Hz
the peaks around first, within-bout and isolated licks scatter ~±0.1 s on every trace (broad two-humped tops, the
source of the earlier +0.03 s), and within bouts the pad and side whole frame cross-correlate at 0 ms. §10 cuts 1 s
side-camera clips after 30 pad events without licking and at 30 still times in one session per mouse (908 clips) and
maps §7's contrast per 4 × 4 px block (new `cm.clip_band_maps`, `cm.clip_region_traces`; clips match the table's pad
trace at offset 0, r 0.98–0.99). The rise is on the whisker shafts, a fan from the pad that reaches well outside the
box, in every mouse. The top 3% of blocks, chosen on half the clips, lies mostly outside the box (0–9% inside; 40% in
816212); on the other half its contrast exceeds the whole frame's (+0.32, p = 0.039, 8 mice) and the box's by +0.09
(p = 0.38). Blocks with no motion (black frame edges) get contrast 0.

### `men_04` §5–9: the go-cue response on the side camera, the jump by rig, a second session (branch `me-roi`)

§5 puts the side camera's whole frame and whisker-pad box (500 Hz) next to the bottom camera in the first 150 ms
after the go cue. In the jump mice the side whole frame jumps 0.94 z and the pad 0.29 z (no-jump mice 0.07 / −0.04 z,
bottom 0.74 / 0.01 z); the pad rises mostly at 20–50 ms and its first peak (26–36 ms) is later than the bottom's
(22–26 ms); the second peak (~50–62 ms) is in every trace. §6 fits a smooth rise to each mouse's ME and passes it
through the 15 Hz high-pass: in 3 of 4 no-jump mice it makes a broader, smaller peak at 28–34 ms, ~6 ms after their
sharp 22–24 ms peak, so the filter does not make that peak. §7 sets the jump against session settings read from the raw
assets' JSON on S3 (new `mu.session_settings`): it follows the rig session more than the mouse (808054 jumps in box
447-1-D, barely in 447-2-D; 818585 flat in 446-7-D, jumping in 447-2-D and 447-3-D; 818586 only at attenuation 10;
in 447-2-D rig versions 20251111–20251209 jump, 20250923 and 20251222 don't). Tone, calibrated level (71–76 dB),
camera settings and codec are constant. §8 repeats the maps on a second session per mouse: same whisker fans, region
peaks within a few ms, clips aligned to the table (r 0.94–0.99 at offset 0). §9 prints `make_me_example_clip.py`
commands for slowed cue-aligned clips; six are in `scratch/figures/men/men04_cue_*`. `cue_me_maps.load_frame_table`
reads any column; new `cue_me_maps.full_windows` (used by `cue_maps`; caches unchanged).

### ME table: all FIP sessions, not only the 97 (branch `me-roi`)

`build_me_asset_map.py` and `build_me_table.py` take every session in `inputs/me_sessions_fip_curated.csv`
(the 301 sessions of the 3- and 4-channel curated assets) instead of the 97 `used_in_fip05_07` ones, so one
table covers any curation of these recordings. Rachel's `DANE_bilateral` (`15f8fac5`, 2026-11-16) keeps 127
same-side DA/NE sessions, of which the current table (`e542022e`) holds 56. A session without a completed ME run
is now listed and left out instead of stopping the build. `inputs/me_assets_fip.csv` regenerated: 300 sessions,
all from the rois_v2 run `5a12ee5d`; `behavior_820688_2026-01-27_13-02-14` has none (left out of rois_v2 for its
dark side video). The 97 earlier rows are unchanged. Built on a workstation and saved as asset
`fa56230e-8633-4e0f-9177-cfbcabb9dba2` (20 GB; 534 cameras ok, 66 refused by the timing check; the 97 earlier
sessions' index rows identical to `e542022e`'s). New `fu.pair_sessions`: the `fip_*` notebooks' sessions, for the
`men_*` notebooks to restrict the now larger ME index to (done in `da-ne-paper-figures`). `FIP_ASSET_SETS` also
accepts the final `DANE_bilateral` asset's download name (`15f8fac5`).

## 2026-11-19

### `fip_utils`: repository root found at any depth (branch `me-roi`)

`fu.REPO_ROOT` is `/root/capsule` on Code Ocean and otherwise the nearest folder above the module that
holds `code/`, instead of the module's grandparent, so the same file works in `code/movement_da_ne/` of
the DA/NE paper's capsule (`da-ne-paper-figures`). New `fu.INPUTS_DIR` (`inputs/` next to the module if
present, else the repository's `inputs/`) replaces the second fixed-depth path in `VIDEO_SCREEN_CSV` and
`PROCESSED_NWB_CSV`. Paths here are unchanged.

## 2026-11-18

### `fip_18` §2c and §7: summary figure and a test of a fix (branch `me-roi`)

§2c is a single summary figure for the NE fiber: bleach-only and corrected spectra, their ratio, and the
Iso–G coherence against frequency. §7 tests the fix in `fip_isosbestic_todo.md` §3 item 8: new
`fu.iso_denoise` filters Iso with the zero-phase gain max(0, 1 − N / P_iso) (N = Iso's 5–9 Hz floor), and
the pipeline's β times the denoised Iso is subtracted. On NE it keeps the slow subtraction and leaves
bleach-only power at 0.05–3 Hz (1–3 Hz: 2.29 → 1.01 × bleach-only) and on R; NE × ME peak r 0.637 →
0.710. On DA it subtracts almost what the pipeline does, because the DA fiber's Iso stays above its floor
up to ~2.6 Hz. Also: injected-artifact test, and §5's measures with the fix. Numbers are now §8.

§2 also has `fip_18_2_iso_floor`: each Iso spectrum (native NWB samples, full recording) over its own 5–9 Hz
floor, against a band of 1/f^α spectra (α = 1–2) meeting the floor at 3 Hz. NE Iso falls
below 2 × its floor at a median 0.024 Hz (animals 0.015–0.34); DA Iso at 2.1 Hz. §7 now uses R as a no-sensor reference on the PL fiber only (the NAc fiber has a red sensor in some cohorts).
Spectra of the grid traces are not used for this: the linear interpolation onto the grid attenuates
power near Nyquist and lowers the 5–9 Hz floor.

### `fip_18` §2b: the pipeline's β step by step, per fiber-session (branch `me-roi`)

New `fu.iso_beta_steps` reproduces the pipeline's β fit (to 1e-11) and splits it into steps: least
squares on the 0.05 Hz low-passed traces (= the slopes of G on Iso below 0.01 Hz and at 0.01–0.05 Hz,
weighted by each band's share of the low-passed Iso power), the robust weights, the clip at 0. The
band below 0.01 Hz holds a median 82% of that power on both fibers, so the pipeline's β follows the
slope there (NE r = 0.94). On DA the robust weights move β by a median 1.4 (r = 0.62 with least
squares), and 38 of the 41 β = 0 fiber-sessions have a negative slope below 0.01 Hz while their
0.01–0.05 Hz slope is positive in 26. §2b's figure shows every band slope, the fit before the clip and
r(G, Iso) per band for each fiber-session. The asymmetric Tukey norm is copied into `fip_utils`
(`aind-fip-dff` is not installed locally).

## 2026-11-17

### `fip_18` §6: the `bright-v2` F0 fit (branch `me-roi`)

`aind-fip-dff` PR #91 (2026-11-03) added a second F0 fit, `bright-v2`, now the pipeline's default; the
curated traces use `bright`. New §6 reads both from the same NWBs and repeats §2's power ratios and §5's
coupling measures with `bright-v2`. Every result about the iso subtraction on NE is unchanged: the two
bleach-only traces agree to 1 − r ≤ 3e-5 in every band from 0.01 to 3 Hz, β correlates 0.94, and the NE
power ratio at 1–3 Hz is 2.34 vs 2.29. Old §6 (numbers) is now §7.

- `fip_utils.load_nwb_stages` keeps every series fetched so far in its cache and fetches only the missing
  ones (it used to rewrite the cache with the requested series only).
- `fip_utils.load_pipeline_qc` reads either method's F0 terms (`bright-v2` names them `b1`, `tau1`, …) and
  adds `pre_gocue_dff` and `pre_gocue_drift`.

## 2026-11-16

### `fip_18_iso_correction`: what the isosbestic correction does to the curated traces (branch `me-roi`)

New notebook and `fip_isosbestic_todo.md` (plan, background and results). The curated `data` column is
`dff-bright_mc-iso-IRLS` from `aind-fip-dff` 19.0 (`c1733bb`): one iso coefficient β per fiber, fitted on
traces low-passed at 0.05 Hz and applied at every frequency, then a 3 Hz low-pass. The notebook reads every
stage of both fibers (raw, bleach-only, corrected; G, Iso, R) and the pipeline's `quality_control.json` from
the processed NWBs on public S3 and reproduces the corrected trace exactly. Findings on 85 sessions / 9
animals: the DA fiber has β = 0 in 41 fiber-sessions (uncorrected, unlabelled); on the NE fiber Iso is at
the noise floor above 0.2 Hz, incoherent with G there, and the subtraction raises NE's power at 1–3 Hz
2.3× (noise inflation median 1.5); Iso carries almost no movement response on the PL fiber; one fiber event
(809491 2025-10-20); a common-mode step ~3 s after every task event in all channels; bleach-only NE gives
higher NE × ME (0.64 → 0.70) and DA × NE (0.27 → 0.31) coupling. Decision on the NE target still open.

- `fip_utils`: `processed_nwb_locations`, `load_nwb_stages` (zarr over HTTPS, cached), `load_pipeline_qc`,
  `fiber_of_events`, `session_time_offset`, `noise_lowpass`, `s3_to_https`; `inputs/fip_processed_nwb.csv`
  (session → public NWB, from `DANE_bilateral`'s `df_sess` tables).

### `fip_*` / `men_*`: one place for data locations; old NWB-list path removed (branch `me-roi`)

Getting the ME and DA–NE analyses ready for the DA/NE paper's shared repo (a Code Ocean capsule that
also runs locally). Plan and what goes there: `fip_todo.md`, "Moving to the DA/NE paper's shared repo".

- `fip_utils`: `DATA_ROOT` (`data/` next to `code/`, which is `/root/capsule/data` on Code Ocean;
  locally `$FIP_DATA_ROOT`, or `$ME_DATA_ROOT` as before), `CACHE_ROOT` (`scratch/`, or `$FIP_CACHE_ROOT`),
  `FIG_ROOT` (`scratch/figures`), `FIP_ASSET_SETS` and `fip_asset_roots`. It returns the first complete set:
  Rachel's combined `DANE_bilateral` (asset `4686d370`, a test version) when attached, else
  `DANE_3channels_curated` + `DANE_4channels_curated`. It never uses a partial set: before, a missing
  4-channel asset silently dropped its six animals.
- `fip_10`–`fip_17`, `men_00`–`men_06`: the copied `ASSET_CANDIDATES` table, `IS_CO` switches and
  `../../data` paths replaced by `fu.fip_asset_roots(DATA_ROOT)` and the locations above
  (`ME_DATA_ROOT` → `DATA_ROOT` in the notebooks). `cue_me_maps.py`, `make_me_example_clip.py`,
  `make_me_noise_clips.py`: `--me-root`, `--fip-roots`, `--clip-dir`, `--out-dir` default to the same.
- Caches renamed: `fip_05/pairs.pkl` → `fip/pairs.pkl`, `fip_07/trial_tables.pkl` → `fip/trial_tables.pkl`
  (on Code Ocean they rebuild once; `men_00`, `men_04`, `men_06` keep their scratch folders). Locally the
  caches and the `fip`/`men` figures moved into `scratch/` (now in `.gitignore`).
- `fip_utils` drops the NWB-list path used only by the archived `fip_00`–`fip_04` (`load_curated_sessions`,
  `select_session`, `build_meta`, `pick_example(s)`, `iter_region_signals`, `enrich_trials`,
  `streak_go_cues`, `process_session`, `attach_me_to_df_fip`, `peri_event`, `window_mean` and their
  constants) and its `fastparquet`, `rachel_analysis_utils` and `alignment` imports: 1,686 → ~1,100 lines.

### `men_06` §6–7: whisker-pad events without licking, against the bottom camera and in the whisking band (branch `me-roi`)

- §6: 70 ± 6% of the whisker-pad events without licking have no bottom-camera ME event within ±0.25 s (1.8 ±
  0.3 per min; 36–89% by mouse). The bottom camera's ME still rises after them as much as the pad's (0–0.5 s:
  bottom 1.95, side 1.88, pad 1.96 SD above p1); it stays below its own event threshold.
- §7 (revised the same day): spectra of the 500 Hz traces (`fu.motion_energy_to_session`, Hann periodogram of the
  1 s after each event) against still windows (≤ 300 random 1 s segments per session with no whisker-pad event or
  lick from 2 s before to 1 s after). ME is unsigned, so 8–15 Hz whisking appears at 16–30 Hz (licking likewise
  at ~6 and ~12 Hz). After events without licking the whisker pad's power over still rises more in 16–30 Hz than
  in 2–8 Hz in all 8 mice (log10 contrast 0.23 ± 0.03; bottom 0.08 ± 0.04, side 0.04 ± 0.06; pad − side p = 0.008,
  pad − bottom p = 0.016, Wilcoxon on animals), peaking at 18–30 Hz in 7 mice (818586: 9 Hz, weakest contrast
  0.06). The same holds for events with no bottom-camera event (§6). Several mice (800886, 809491, 816212, 816214)
  show a 16–30 Hz bump in the pad's absolute spectrum, also after events with licking. The ~28 Hz peak in the
  first version's bottom-camera mean spectrum is one mouse (808054) and is as large in still windows (with a line
  at ~55 Hz and a smaller copy on its side camera): an imaging artefact.
- Numbers moved to §8.

### `kin_08_nose_jaw_movement` §11b: low-likelihood positions and the image centre

- Tests whether low-likelihood positions sit at the image centre (where Lightning Pose's heatmap average lands
  when the heatmap is flat): raw positions below `CONF` by likelihood band with the image centre and the
  confident median marked, distance to the centre by band, and the jaw's displacement split into the part toward
  the centre and the part along image x. The image size comes from a §6 frame on Code Ocean
  (`NOSE_JAW_IMAGE_SIZE` locally). Checked locally on the synthetic session only.

## 2026-11-12

### `men_06_whisker_pad_me`: the whisker-pad ME trace (branch `me-roi`)

New notebook describing the side camera's whisker-pad ROI trace (`SideCameraRight_whiskerpad_box`, asset
`e542022e`) next to the whole-frame bottom and side traces, on men_00's 100 Hz grid and the `floor_sd` scale. 64
sessions from 8 mice (62 with the bottom camera); loaded through `mu.load_sessions` with
`cameras=(BottomCamera, SideCameraRight, SideCameraRight:whiskerpad_box)` into its own cache. Run locally.

- The box on one mid-video frame per mask group (6 groups with usable side cameras; `c0_l33` holds only
  screen-excluded cameras). It sits on the whisker pad behind the nose in every group.
- r over the task span, mean ± SEM over animals: pad × side 0.85 ± 0.01, pad × bottom 0.88 ± 0.02,
  side × bottom 0.89 ± 0.01.
- Around the go cue, choice, licks and lick-bout onsets the pad trace has the shape of the whole-frame traces,
  including the lick-locked ripple, ~10–20% lower in session SDs (0–1 s after the cue: pad 1.68, side 1.91,
  bottom 2.04 SD above p1).
- `floor_sd` on the pad: still periods sit 0.050 ± 0.003 SD above 0 (bottom 0.071, side 0.059), with a smaller
  spread over the session (p90 − p10 of 60-s window floors 0.042 vs 0.071 / 0.063) and no drift.
- The pad's lick-triggered peak lag (+0.03 ± 0.03 s; +0.09 and +0.18 s in 818585 and 818586) differs from the
  whole frame's (−0.02 / −0.03 s). The pad's lick-triggered trace is flat from about −0.1 to +0.1 s, so the
  argmax moves within that plateau; the frames are the side camera's, so no clock offset is possible.
- §5, whisker-pad ME events without licking (men_00's onset rule on the z-scored pad trace; no lick from 0.5 s
  before to 1 s after): 2.8 ± 0.3 per min, 39% of pad events, 69% in quiet inter-trial time. Bottom and side
  whole-frame ME rise as much as the pad in them (0–0.5 s: 2.10, 2.05, 2.09 SD above p1), so they are face and
  body movements seen by every camera; the box alone does not separate whisking.
- `make_me_example_clip.py`: `--roi` (box outlined on the side camera, its trace in the strip with both whole-frame
  traces), `--marks-csv` (labelled times, e.g. the pad events `men_06` §5 writes), `--playback-fps` (slow motion),
  `--prefix`; frames cut with the library's `video_clips.cut_clip` instead of its own ffmpeg call. `men_06` §5
  prints the command for its example window (809491 2025-10-30, 30 s at 0.2×; alignment check offset 0 on both cameras).

### `kin_08_nose_jaw_movement`: full frames, nose likelihood, grooming flag

- §6 shows the full video frame (it showed a ±120 px crop around the nose and jaw medians, which hid where
  off-face points landed; `FRAME_HALF` crops on request).
- §11: distance from each keypoint's usual position by likelihood band and lick context, and nose frames at
  likelihood 0.7–0.9 and 0.5–0.7, to choose the nose's threshold.
- §12: a grooming flag from the paw keypoints (a confident paw point within `GROOM_RADIUS_PX` of the jaw median,
  a first guess to set from the distance histogram), nose and jaw confidence inside and outside it, the share of
  the largest confident steps inside it, and frames to check it. Grooming gave the largest confident jaw jumps in
  the first example sessions. §1's export now includes the paws (delete old export folders to re-export).
- All figures are saved per session (`FIG_DIR/<SESSION>/`).
- Checked locally on a synthetic session only; the frames need Code Ocean.

## 2026-10-29

### `kin_08_nose_jaw_movement`: description of nose and jaw movement

New notebook toward default kinematics-core settings and quality numbers for `nose_tip` and `jaw`. §1 (Code Ocean)
ranks every batch session by the confident fraction (likelihood ≥ 0.9) and frame-to-frame steps of both keypoints
and exports four example sessions for local work. §2–§10 describe one session from the raw pose: traces, drift,
likelihood, positions and principal axes, steps, video frames at low likelihood and large steps (CO), spectra
(1-s windows, ≥ 95% of frames confident, gaps ≤ 5 frames filled) and speed after `signal.smooth` at 50/30/20/10 Hz, by lick
context; jaw relative to nose; position around licks. Checked locally on a synthetic session only.

### Tongue kinematics on the library's 0.5.x core (branch `kinematics-v052`)

Works through `docs/kinematics_core_handoff.md`. Every `kin_*`, `eph_*` and `val_*` notebook and the shared
modules read the library batch's per-session tables (`kin_utils.KINEMATICS_ROOT/<session>/`) and the new pooled
tables instead of `session_analysis_mlk/<session>/intermediate_data/` and `all_tongue_movements_04022026`. Column
names are the library's (`peak_speed`, `path_length`, `end_x`, `angle_deg`, `number_in_trial`, `latency_from_go`,
`n_licks`, `lick_side`, …).

- **Checked locally:** each migrated notebook was run on the old pooled table converted to the new names (and the
  eph_* notebooks on the cached `all_counts_df` with renamed columns) against the pre-migration notebook on the old
  data. Identical numbers except where listed below. What the new *data* change is checked on Code Ocean by
  `verify_kinematics_v053.ipynb`.
- **Library 0.5.3 (PR #19, tagged `c904311`):** an `extremes` feature group (`x_max`, `y_at_x_max`, `x_min`, … `y_at_extent_x`,
  `x_at_extent_y`), so the old `max_x_distance` (= |`x_max`|), `max_y_distance` (= |`extent_y`|) and
  `max_*_from_jaw_*` are reproduced exactly instead of approximated by `extent_x`.
- Shared modules: `kin_utils` holds the data locations (`KINEMATICS_ROOT`, pooled names, `pooled_path`; `load_kps_raw`
  and `jaw_position` removed); `data_loading` reads `record.json` through the library (coverage threshold 0.90 on
  the 0–1 scale); `build_all_tongue_movements` pools `movements.parquet` with the trial columns
  `cue_response_movement_number`, `lick_latency`, `reward_before_choice`, plus landmarks; `ephys_utils`
  (`build_trial_features` on the new tables, `firstMove` from movements); `lickometer_qc` (`pose.parquet` +
  `signal.mask`, spouts still the mean of all points; `filter_timestamps_refractory`); `run_batch_analysis.py` runs
  the library's `run_batch(ignore_trial_errors=True)`.
- Decisions (2026-10-29): trials flagged `reward_before_choice` stay, and are dropped only in `kin_07` (value/RPE);
  `eph_07` keeps the repo bout rule; `kin_07`'s value screen drops the absolute-pixel columns (`min_x` … `max_yv`) and
  `time_to_endpoint` (= `out_duration`), 24 → 15 columns.
- Where results change by design: `kin_03`'s UMAP uses jaw-relative `end_x/y` (absolute before); `kin_06` no longer
  recovers the jaw (y positions differed by ≤ 0.2 px from the old grid estimate); `kin_04` keeps `rewarded` NA on
  lick-less movements, as before (the library writes False). Fix: `kin_05` §7 no longer pools movements without a
  trial into one pseudo-trial per session (14,149 → 14,138 trials on the old table).
- `eph_08` uses `data_loading`'s quality filter instead of its inline copy (same criteria). `val_02`/`val_03` use
  `lickometer_qc.load_session` instead of their own copies.
- Archived (pre-0.5.0 pipeline or finished one-off checks): `add_outbound`, `attach_data`, `test_session_wrapper`,
  `run_batch_analysis_modeltest.py`, `tongue_movements_all`, `verify_library_migration`, `model_quality`,
  `env_00_reference_sessions`, `verify_video_timing_qc`, `test_session_quality_analysis`.
- `environment/Dockerfile`: library pinned to v0.5.3 (`c904311`); the image needs a rebuild.
- 3 of the 32 ephys sessions (754897 03-14, 758018 03-20, 761038 04-15) fail the new timing checks and are not in
  the new batch, so their units leave the `eph_*` analyses.


## 2026-10-27

### ME table and loaders: ROI traces (branch `me-roi`)

- `me_results.py`: `read_me_traces` returns the whole frame and every ROI of a result (`read_me_clean` keeps its
  signature and returns `full_frame`); `me_column` names the table columns; `read_roi_masks` reads the masks
  copy. Padding is unchanged: 0.3.0's N−1 values get one leading NaN, 0.4.0's N rows (NaN at row 0) are taken as
  written. Checked on 800886 2025-08-28: the 0.4.0 `full_frame` column equals the current table's `me_clean` at
  offset 0 (shift ±1: r 0.96–0.97), both cameras. A 0.3.0 result computed on a `--roi` box is now refused.
- `build_me_table.py`: one `me_clean_<roi id>` column per ROI (whole frame stays `me_clean`), the run's masks
  saved as `<session>/<camera>_roi_masks.npz`, `rois` and `roi_masks` in `index.csv`; a session whose ME asset
  changed in `inputs/me_assets_fip.csv` counts as not built. Two sessions rebuilt locally (800886 2025-08-28,
  816214 2025-12-02, a re-index session): every existing column is identical to the current table.
- `fip_utils`: `roi=` in `load_me`, `motion_energy_to_session`, `add_motion_energy`, `me_sessions` (id with or
  without the `<camera>_` prefix, `resolve_roi`); `me_rois` (ROI ids and session counts); `load_roi_masks`.
  `load_me_index` no longer warns when no camera was refused.
- `men_utils.load_session`: `cameras` entries may be `"<camera>:<roi>"` (`split_source`).
- Full table built locally from the 0.4.0 assets (97 sessions; 178 cameras ok, 16 refused, as before). Every
  existing column of all 178 cameras is identical to asset `90c2d0a7`, so whole-frame results do not change; all
  90 ok side cameras have `me_clean_SideCameraRight_whiskerpad_box` (64 pass the video screen). Refused rows now
  have an empty `action` and the library 0.5.0 error wording.
- Code Ocean: the same build run in a workstation (2026-10-28) and saved as asset `e542022e-7d56-48ec-a940-d2dcc7ec4733`,
  attached at `fip_motion_energy_aligned` in place of `90c2d0a7`.

### ME asset map: the 0.4.0 `rois_v2` run (branch `me-roi`)

- `build_me_asset_map.py`: the aind-motion-energy 0.4.0 `rois_v2` batch run (`5a12ee5d…`; whole frame plus a
  whisker-pad ROI on the side camera, every session) is the last entry in `RUNS`, so it replaces the earlier
  runs. `inputs/me_assets_fip.csv` was regenerated from it: all 97 sessions now point to their 0.4.0 ME asset.
- The aligned ME table is not rebuilt yet: nothing that reads ME changes until it is. This branch is for the
  ROI processing (table columns per ROI, an ROI argument in `fu.load_me`; see `fip_todo.md`).

## 2026-10-23

### Video clips and frames by frame index; `get_video_time` gone

Every place that cut a clip or grabbed a frame did it by seconds into the MP4: session time plus a
constant offset (`get_video_time`, `session_time_to_video_time`), or `tongue_kins.time` as the
`ffmpeg -ss` value. Frame `i` sits at about `i / fps` in the MP4, but its Harp time also counts
every frame dropped before it, so in drop sessions those clips started late by the dropped time.
The analyses themselves were not affected: pose, lickometer, trial and ME times are all per-frame
corrected Harp time, and shifting between Harp-clock bases by a constant is exact.

- `val_02` §9, `val_03` §6, `val_04` §8, `kin_00` §7 and `tongue_movements_all`
  (`extract_clip_for_movements`) find frames on the per-frame times and cut by frame index with the
  library's `video_clips.cut_event_clips` / `write_frames` (library PR #14, 0.4.0). `val_02`'s clips
  also used to take session time as video time with no offset at all, from a fixed label-test
  video; they now come from the session's own labeled video.
- `lickometer_qc.load_session` and `val_03`'s `load_session` no longer return `video_offset`, and
  the per-session sidecar and `val_03_summary.json` no longer carry it.
- Environment: the library pin moves to `v0.4.0` (`a6bac04`), `aind-video-utils==0.7.0` is
  installed (the `video-clips` extra; new line in `constraints.txt`), and ffmpeg 8.1.2 (conda-forge
  GPL build, with libx264) replaces the apt ffmpeg 4.4, which lacks `-fps_mode`. It sits in its own
  conda env, `/opt/ffmpeg`, linked into `/usr/local/bin`. The clip cells run on Code Ocean once the
  image is rebuilt.

## 2026-10-22

### ME scale: floor ÷ SD adopted

Decision (`men_03`): ME traces, levels, responses, regressions and figures use **floor ÷ SD**
(max(0, ME − p1) / SD per session). ME onsets stay on the z-scored trace, and DA and NE stay z-scored.
Within a session the two ME scales differ only by a constant, so only ME *levels* read differently. For
levels, stillness is the zero that means the same in every session.

- `su.floor_scale` (new): SDs above a low percentile, clipped at 0. `fu.normalise_me("floor_sd")` and
  `mu.normalise("floor_sd")` (new option) use it.
- `fu.add_motion_energy`: `me_norm` now defaults to `floor_sd` (was `zscore`).
- `fip_10`–`fip_14`, `fip_16`: `ME_NORM = "floor_sd"` in the config cell. ME axes take their unit from it
  ("SD above p1"); the prose says DA/NE are z-scored and ME is floor ÷ SD.
  - Every response, difference, coefficient, R² and p-value is unchanged, or changes in the 4th digit
    (`fip_13`/`fip_14` ME increments, from the zero-padded edge lags).
  - Only ME levels move. In `fip_11` §4, ME around large transients goes from 0.72/0.30/0.70/0.31 z to
    1.68/1.25/1.65/1.26 SD above p1 (DA with NE / DA solo / NE with DA / NE solo); the solo − shared
    differences are the same. In `fip_12` §1, the peak of ME at ME onsets goes from 2.67 to 3.63.
- `men_00`, `men_02`: `ME_NORM = "floor_sd"` with an `ME_UNIT` label. `men_00`'s ME events are detected on
  the raw trace z-scored, as before. Its §9 (onset latency after the go cue, 500 Hz) stays on the
  z-score, because it detects onsets.
- `men_01`, `men_05`: ME on floor ÷ SD for the example traces and levels. `men_01`'s onset rate now
  z-scores the raw trace itself; correlations between cameras are unchanged.
- `men_03`: states the decision; the "z-score (current)" label becomes "z-score". Its check now confirms
  that floor ÷ SD matches `add_motion_energy`'s default.
- All the notebooks above were rerun.

## 2026-10-21

### ME normalization: `men_03` (new), `fu.normalise_me`, `add_motion_energy(me_norm=...)`

- **`fu.normalise_me`** (`zscore`, `sd`, `floor_sd` = max(0, ME − p1) / SD; `ME_NORMS`, `ME_FLOOR_PCT`)
  and **`fu.add_motion_energy(me_norm=..., keep_raw=...)`**. The default stays `zscore`, so no notebook
  changes; ME onsets are still found on the z-scored trace for every scale.
- **`men_03_me_normalization`** (new): the 88 FIP sessions' bottom-camera ME on the three scales. The
  floor is measured without onsets (5th percentile per 60 s window of the 20 Hz trace, median over
  windows). It sits at −0.89 z (median) on the z-score, 0.22–2.92 on ÷ SD, and 0.03–0.17 on floor ÷ SD.
  It is flat across sessions (p90 − p10 over windows: median 0.09 session SDs). The session SD does not
  track how much the mouse moves (ρ = −0.20 with ME onsets per minute, p = 0.06).
  - In the 15 sessions with more than 35% of ME power above 10 Hz (808054 in September, 818586 in
    January), a 10 Hz low-pass changes the 20 Hz SD by ≤ 2%, except 808054 2025-09-05 (0.85). After p1
    subtraction their floor sits at 0.06–0.16 SD, as in the rest.
  - `fip_12` §1–2, `fip_11` §4 and `fip_16` §6 on each scale: responses, differences, coefficients
    and every p are the same (floor ÷ SD within the clipping of the lowest 1%). Only the ME level around
    transients reads differently (`fip_11` §4: DA solo 0.30 z vs 1.26 SD above p1).
- **`men_01` §6** (new): what sets the ME floor (bottom camera, 500 Hz). Spectra show the encoder's
  lines in every session: an I-frame every 250 frames (2 Hz comb) and, mostly, a P-frame every 4th frame
  (near 125 Hz). Also the share of ME power above 10 Hz by mouse and date (its correlation with the floor
  in SDs is ρ = 0.85) and the floor across the session in the high-share sessions. A flickering
  reflection on the spouts raises their floor as a constant offset. §6 → 7 (Numbers), §7 → 8 (slide panels).
- **`make_me_noise_clips.py`** (new): frame-exact bottom-camera clips (library `video_clips.cut_clip`,
  checked against `me_clean` at offset 0) of sessions with low and high floors (`--set across`,
  `--set 818586`). It writes a side-by-side video with |frame difference| and ME, frame and
  quiet-second difference images, 500 Hz brightness and spectra, and the encoder frame types (`ffprobe`).
- `fip_todo.md`: ongoing items. Decide the `me_norm` default after rerunning the `fip_*` notebooks that
  read ME; switch `men_00` and `men_02` if floor ÷ SD is adopted; 808054 2025-09-05 is kept for now.

## 2026-10-08

### `fip_11`: section 1 figure as shared fractions

- The section 1 figure is now `plot_section1(view)` and is drawn twice: solo fractions (unchanged)
  and shared fractions (`fip_11_1_transients_shared`): shared and solo labels in the schematic,
  shared vs chance, shared fraction by size and by task context. The numbers table adds the DA and
  NE shared fractions.
- The schematic (panel a) is now a stretch holding a shared DA–NE pair, a solo DA and a solo NE
  transient; the notebook stops if the example session has no such stretch.

### `men_05_camera_agreement` (new)

- Bottom vs side camera ME correlation in the 62 sessions (8 mice) where both cameras pass QC:
  whole-session r, cross-correlation, r in 60-s windows across the session, r in task periods
  (0–2 s after each go cue) vs inter-trial, r in lick bouts vs no licking.
- Result: r = 0.89 ± 0.01 across mice, peak at 0 lag, flat across the session. Agreement is lower
  during licking (0.69 vs 0.91) and in task periods (0.81 vs 0.91). In lick bouts both cameras' ME
  is high (mean ~1.1 session SD); the side camera's varies more around that level (SD 0.99 vs 0.84).
- New helpers: `su.rolling_corr`, `su.interval_mask`, `mu.per_animal_timecourse` (moved out of
  `men_00` §6, which now calls it).

### `men_04_cue_evoked_motion_maps` (new)

- The `cue_me_maps.py` analysis as a notebook, over all mice: 500 Hz cue-triggered ME per session
  (early jump 10–16 ms, fast part; responded vs no response), per-pixel maps for one session per
  mouse, ME by region with the regions drawn as filled masks, and the timing of the fast peaks.
- Results (88 sessions, 9 mice; maps from 100 cues of one session per mouse): five mice (809487,
  816214, 808054, 816212, 809491) have a jump in ME 10–16 ms after the cue (0.4–1.3 z), the other
  four have none (≤ 0.11 z); the jump is also there on no-response trials (responded − no response
  +0.11 z). The high-passed ME (15 Hz) peaks again at a median 54 ms (jump mice) / 58 ms (others),
  in every session of every mouse, and at ~24 ms in most sessions; the maps put both on the whiskers.
  In mice without the jump the ~24 ms peak coincides with the start of the movement and may be the
  filter's response to it. Later peaks (~80 ms) are not consistent.
- Ripples are separated from the rise with a 15 Hz zero-phase Butterworth high-pass
  (`cm.highpass`, `cm.highpass_peaks`); it replaces a 16 ms running-mean subtraction, which made the
  ME appear to dip before the jump. Both filters spread a fast rise over ~±25 ms, so only ≥ 20 ms
  after the cue is read.
- Clips cut by `video_clips` carry a 4-frame ME cycle from the x264 re-encode (every clip starts on
  the same frame type; 10–25% deep, same in every clip). `cm.smooth_encoder_cycle` (4-frame mean)
  removes it from the maps; timing comes from the ME table (original video).
- `cue_me_maps.py` is now a module (`cue_maps` with an `.npz` cache, `smooth_encoder_cycle`,
  `excess_maps`, `region_masks`, `highpass`, `highpass_peaks`, `band_power_map`, `draw_regions`) and still a
  script. `video_url` builds the S3 URL from the index's `source_video`, so nested-layout sessions
  (`behavior-videos/BottomCamera/video.mp4`) work; `make_me_example_clip.py` still assumes the flat
  layout.
- `.venv-fip` gained the video-analysis library (`video-clips` extra, editable from the local clone)
  and PyAV; nothing already installed changed.

### Where the fast ME after the go cue comes from (`cue_me_maps.py`)

- **`cue_me_maps.py`** (new): per-pixel |frame difference| at each 2 ms lag around N go cues. Frame
  windows from the library's `video_alignment.event_frame_ranges` on the ME table's corrected
  `harp_time`; frame-exact clips from the S3 MP4 with `video_clips.cut_clips` (library v0.3.0, not
  yet the capsule pin); stops unless the clips' ME matches the table's `me_clean` at offset 0. Writes
  the maps and an ME-by-region figure to `data/figures/men/`.
- Result for `men_00` §9b's ~30 Hz ringing (809487_2025-10-10 vs 815334_2025-11-14, 150 cues each):
  in 809487 a jolt across the whole face/body edge at ~12–16 ms, then the ringing, which is on the
  whiskers (both sides of the snout, peaks ~30 and ~57 ms); the face/body edge does not ring. 815334
  has no jolt; whiskers start at ~20–25 ms and ME ramps over 50–100 ms with little fast component.

### FIP notebooks regrouped by analysis type (`fip-refactor`)

- **`fip_10`–`fip_17`** replace `fip_00`–`fip_09`, one notebook per kind of analysis:
  `fip_10_correlation` (DA × NE and DA/NE/ME pairs, xcorr, coherence, bands), `fip_11_transients`
  (shared/solo transients, matched pairs, ME at transients), `fip_12_movement_events` (ME onsets,
  instructed vs uninstructed), `fip_13_task_me_regression` (R², model, kernels, DA–NE r with task/ME
  removed, by timescale), `fip_14_task_model_variants` (was `fip_09`), `fip_15_task_responses`
  (`fip_07` Fig 3, Rachel's pipeline), `fip_16_rpe_coding` (`fip_05` §1/2/4 + `fip_08` §3),
  `fip_17_rpe_split` (was `fip_06`). Cells were copied, not rewritten; every figure in the
  2026-10-07 talk is reproduced.
- **Archived** (`code/archive/`, with a where-it-went table in its README): `fip_00`–`fip_04` (old
  JSON-curated asset, superseded), `fip_05`, `fip_07`, `fip_08` (split into the above). Dropped as
  duplicates: `fip_05`'s example traces, its go-cue latency figure (`fip_15` §2 has it on Rachel's
  pipeline) and its dissociation figure (= `fip_11` §1).
- **`fu.add_motion_energy`** (new): the "keep sessions with a usable camera, put z-scored DA, NE, ME,
  ME onsets and lick events on the pair grid" block that `fip_08`/`fip_09` repeated inline.
- All eight rerun locally (97 sessions / 88 with ME, 9 mice). Numbers equal the earlier runs except
  shift-null draws (matched-pair lag centre 0.084 → 0.088 s) and `fip_13` §5, the DA–NE correlation
  by timescale, which now uses the 88 ME sessions instead of 97 (e.g. raw 2–8 s r 0.349 → 0.345).

### men_02: fixed-length lick window and session-permutation null (`fip-motion-energy`)

- **`men_02_value_from_video`**: the go cue → first lick window (RT long, so partly a measure of RT) is
  replaced by −0.5…0 s before the first lick. Sections 2 and 3 add a session-permutation null (Harris
  2020): Q_chosen of one session against the predictors of each other session of the same animal and
  camera, truncated to the shorter session; each session's excess is its own statistic minus the
  partner mean on the same trials. Results (bottom; side alike): r with Q_chosen −2…−1 s 0.15, −1…0 s
  0.11, −0.5…0 s before the lick −0.10 (1/9 mice positive), log RT −0.27; the permuted r is ≈ 0
  for all, so session drift does not produce the correlations. The permuted CV R² is ≈ −0.075 (the
  block-offset effect); CV R² above it: single ME windows 0.02–0.03, all ME windows 0.08 (9/9 mice),
  log RT 0.09, ME windows + RT 0.12. Q_chosen confirmed pre-update (RPE_earned = reward − Q_chosen).

## 2026-10-07

### men_02: predicting Q_chosen from motion energy before the outcome (`fip-motion-energy`)

- **`men_02_value_from_video`** (new): does ME before the outcome predict Q_chosen trial by trial?
  Three ME windows (−2…−1 and −1…0 s before the go cue; go cue → first lick) and log RT, 88 bottom /
  64 side sessions. Per-session r with Q_chosen (bottom; side alike): −2…−1 s 0.15 (9/9 mice, 80/88
  sessions), −1…0 s 0.11 (8/9), response window ≈ 0, log RT −0.27 (9/9 negative). Cross-validated R²
  over 5 contiguous blocks is negative for every ME window (−0.03 to −0.06): each held-out block is
  mispredicted by its offset from the other blocks' mean Q_chosen. Log RT 0.02, ME windows + RT 0.04.
  A first version with more targets, ridge/binned decoders, behavioral reference predictors and a
  shifted-target null was cut back to this the same day.
- **`signal_utils.window_mean_grid`**: `a`/`b` may be one value per event (variable windows, e.g. go
  cue → first lick). Scalars behave as before.
- **`men_utils.TRIAL_COLS`**: adds `Q_unchosen`, `Q_sum` (the shared men cache rebuilds once).

### fip_09: task × ME regression with three task models (`fip-motion-energy`)

- **`fip_09_task_me_models`** (new): `fip_08` §1's regression refit with *events* (go cue, rewarded,
  unrewarded outcome), *events + licks* (`fip_08`'s) and *events + RPE* (rewarded/unrewarded outcome ×
  RPE kernels), each with and without ME, ME lags now −1…4 s. 88 sessions, 9 mice. ME adds far more to NE
  (ΔR² above shifted null 0.28–0.30 across models) than DA (0.02–0.03); dropping licks raises DA's ME
  increment 0.019 → 0.032 and barely changes NE's. −1…4 s vs −1…2 s ME lags change ΔR² by ≤ 0.006.
  RPE adds ΔR² 0.014 (DA) and 0.004 (NE) above shuffled values; with ME, 0.013 and 0.002. A go cue ×
  Q_sum kernel was tried and dropped: collinear with RPE (r ≈ −0.9 on rewarded trials), the two
  kernels traded off and flipped the DA RPE kernel's sign.
- **`fip_utils`**: `event_design` / `task_residuals` take an optional `events=` list; new
  `task_events` and `TASK_EVENTS` build plain and trial-weighted (Q_sum, RPE) event regressors.
  Defaults unchanged (design matrix identical to before).

### fip_08: cross-correlation and coherence of each pair (`fip-motion-energy`)

- **`fip_08` section 0b** (new): `fip_07` Figure 1 run for DA–NE, DA–ME and NE–ME on the 88 ME sessions,
  shown as one overlaid figure per level (one example session; animal means) in place of three copies.
  Peak r: DA–NE 0.27, DA–ME 0.33, NE–ME 0.63; coherence 0.02–2 Hz above the shift null 0.06, 0.12, 0.33.
  NE–ME exceeds both other pairs in 9/9 mice; DA–ME exceeds DA–NE in 8/9. Figures
  `fip_08_0b_pairs_example`, `fip_08_0b_pairs_summary`; rows added to the section 6 numbers table.
- **`fip_08` section 0b, by band** (new figure `fip_08_0b_pairs_bands`; earlier figures unchanged):
  coherence above the shift null in 0.02–0.1, 0.1–0.5 and 0.5–2 Hz. The single 0.02–2 Hz mean is
  mostly its 0.5–2 Hz bins (Welch bins are evenly spaced in Hz) and understates NE–ME (0.68, 0.64, 0.23
  by band). DA–ME and DA–NE do not differ at 0.1–0.5 Hz (the trial rate); DA–ME is higher at
  0.02–0.1 Hz (9/9 mice) and 0.5–2 Hz (8/9).
- **`fip_08` section 4**: panel c retitled — it is the mean ME over −0.5 to +0.5 s, not the ME peak.
  New figure `fip_08_4_transients_peak`: per animal, the peak of the average ME trace within ±0.5 s
  and its time. Solo NE 0.81 z vs solo DA 0.52 z (7/9 mice, p = 0.07), though their window means match
  (0.31, 0.30): NE solo transients sit on a narrow ME peak 0.1 s earlier, DA solo on broad low ME.

## 2026-10-06

### Motion-energy QC notebook and summary figure (`fip-motion-energy`)

- **`men_01_motion_energy_qc`** (new): example session; timing QC (63 cameras per camera type as written,
  10 glitches fixed, 15–17 re-indexed, 16 refused); without the re-indexing a row-count clock would be
  280–670 s off by session end; after correction the lick-triggered ME peak sits within ±0.14 s in every
  usable camera, whatever the correction. Image quality: 26 side cameras excluded for overexposure (809487 all
  8, 818586 18 of 23); the clipped pixels sit on the jaw and tongue. Bottom camera: 88 usable sessions, 9 mice;
  side: 64, 8 mice. ME scale differs between sessions (per-session z-score needed); onset rate 0.1–12/min;
  bottom vs side r = 0.91 (median).
- **`men_00` section 9:** one summary figure (bottom camera): go-cue and choice-aligned ME by outcome, the first
  150 ms after the go cue at 500 Hz (onset 12 ms median, 8–18 ms), per-mouse ME after the choice.
- **`make_me_example_clip.py`:** frame-exact clip of `men_01`'s 60-s example (809491_2025-10-23), both cameras, event labels and an ME strip, in `data/figures/men/`. Session time → frame index through the corrected `harp_time` (`video_alignment.behavior_time_to_frame_index`), frame → MP4 presentation time from the file's sample tables (`aind_video_utils`; the MP4 timeline is not a uniform grid). Checked: ME recomputed from the decoded frames matches `me_clean` best at 0 frames offset (r = 0.93 bottom, 0.95 side).
- `men_utils.lick_clock_check` (shared by `men_00` and `men_01`); `inputs/video_screen_fip.csv` now carries the
  timing method, frames lost and quality medians.

## 2026-10-05

### Video-analysis library v0.2.0; `build_me_table` uses `timing_verdict` (`timing-verdict`)

`environment/Dockerfile` pins `aind-dynamic-foraging-behavior-video-analysis` at tag `v0.2.0`
(`0e1c8df`, was `v0.1.0`). The library deprecates `timing_action` (removed in a later release) for
`timing_verdict` (`use` / `exclude: <check>`), whose checks include the trigger log and the video
frame count; every camera is used or refused as before.

- `build_me_table.py` passes the trigger log to `check_video_timing`, refuses unless the verdict is
  `use`, and drops its own frame-count refusal. `index.csv` gains `verdict`; `action` keeps its
  strings (`use harp as written` / `fix glitches` / `re-index`) for usable cameras, so
  `me_sessions(exclude_actions=...)` and the built asset are unaffected, and is empty for refused
  cameras (was `refuse: <check>`).
- `verify_video_timing_qc.ipynb` builds its action strings from `timing_verdict`.
- Verified on Code Ocean (dry run, all 97 sessions, compared with the `v0.1.0` dry run at
  `c1b7ddc:metadata/me_dry_run_fip.csv`): every camera has the same status, and every usable
  camera the same `action`. 178 ok (126 `use harp as written`, 32 `re-index`, 20 `fix glitches`),
  16 refused (12 `exclude: harp_evenly_spaced`, 4 `exclude: trigger_log_count`). The 4 trigger-log
  refusals word their error differently (`trigger_log_count failed: trigger log has N events,
  frame numbers span M exposures`), since the check, not `correct_video_timing`, now refuses.

### Motion energy × DA/NE: `fip_08`, quality screen, local runs (`fip-motion-energy`)

- **Plan** for the brain-wide NM meeting talk rewritten in `code/fip_todo.md` (one dataset, one grid,
  animal-level Wilcoxon throughout).
- **Video quality screen applied to the ME table.** `inputs/video_screen_fip.csv` is the library's
  301-session screen (0.2.0); `fu.load_me_index` marks cameras the build kept but the screen excludes as
  `excluded` (26 side cameras: 818586, 809487, clipping). Bottom camera unaffected (88 usable).
- **Local runs.** ME functions default to `$ME_DATA_ROOT`; kernel `kinematics_fip` (`.venv-fip`) sets it.
  `men_00` run on all 97 sessions: lick-triggered ME peaks within 0.07 s of the lick on every bottom
  camera, so no session or animal (816212 included) is excluded.
- **`fip_08_movement_da_ne`** (new), 88 sessions / 9 animals, bottom camera. First results: NE tracks ME
  (peak r 0.63, NE 0.17 s later) far more than DA (0.33); lagged ME adds ΔR² 0.28 to NE beyond the task model
  and 0.02 to DA. DA–NE r 0.26 raw, 0.02 after the task model, 0.06 after task + ME. With ME as a covariate,
  DA's RPE terms do not change; NE's RPE|rewarded term survives (0.33 → 0.22), its reward term turns negative
  (ME after the outcome is mostly consumption, so it shares variance with reward). Partnered large transients
  sit on more movement than solo ones (ME 0.7 vs 0.3 z). NE responds to uninstructed lick bouts and to
  movement without licking (~0.55 z); DA does not.
- **`fip_08` model figures:** the regression drawn for one session (inputs, observed vs predicted, contribution of each regressor group, design matrix) and a supplementary figure of the fitted kernels. With ME in the model, NE's lick kernel turns negative and its go-cue kernel halves (licks and ME are collinear); DA's ME filter is small, with a dip ~0.3 s after movement.
- **`fip_utils`:** `lagged_columns`; `task_residuals(extra=, task=)` (now also returns coefficients); `large_transients` (fip_07's rule);
  `fit_rpe_terms` also returns covariate coefficients.

## 2026-10-02

### Helper clean-up: one implementation per operation (`fip-motion-energy`)

From an audit of functions duplicated across notebooks and modules; item-by-item record in
`code/helper_cleanup.md`. Results are preliminary, so outputs were allowed to change; each item was
checked for working as intended.

- **New modules.** `signal_utils` (generic time series, one cross-correlation lag convention,
  circular-shift nulls), `stats_utils` (animal pooling, mean ± SEM with ddof=1, tests, cluster test,
  hierarchical bootstrap via `aind_hierarchical_bootstrap`, FDR and Wilson via statsmodels),
  `plot_utils` (mean ± SEM bands, tidy-ETR plots, strip plots), `behavior_utils` (library lick
  bouts, bout split, task context), `kin_utils`, `s3_utils`.
- **`fip_coupling.py` merged into `fip_utils.py`** and deleted; `men_utils` keeps only ME loading.
  The bout helpers left `ephys_utils` for `behavior_utils` (second user: `men_00`).
- **Library / standard code used instead of copies:** basic-analysis `annotate_lick_bouts`
  (`men_00` bouts now use its 0.7 s gap, was 0.5 s), Rachel's `enrich_df_trials` (local copy
  removed), `aind_hierarchical_bootstrap` (`fip_04`; its CI is on the session-weighted mean),
  statsmodels FDR / Wilson, the video library's `get_session_prefix` and `find_labeled_video`.
- **Behaviour changes worth knowing:** `fip_03`'s xcorr null uses a 60 s minimum shift (was 1 s);
  `fip_02`'s coincidence null a 30 s minimum (was 0 s); `men_00` labels ME events without licking
  with the FIP task contexts; several SEMs that used ddof=0 now use ddof=1; `window_mean_grid`
  skips NaN samples.
- **Bug found on the way:** `eph_00`'s raster cell read an undefined `bundle_cache`; it now calls
  `make_session_bundle`.
- **Checked:** `fip_05`, `fip_06`, `fip_07`, `kin_02`, `kin_05`, `kin_06`, `val_04` run locally
  (outputs unchanged apart from random null draws and the noted changes); `men_00` on a synthetic
  ME table built on real sessions; every moved helper against its old copy; the rest lint clean.
  `fip_00`–`fip_04`, `kin_07` and `eph_*` still need a Code Ocean run.

### Motion energy: task-window z-scores, onset rule in seconds, bin-averaged in `fip_03` (`fip-motion-energy`)

Three fixes to how the `fip_*` notebooks prepare motion energy. Not yet re-run on Code Ocean;
`fip_03`'s numbers (44 sessions, partition NE-unique 0.34 / shared 0.095 / DA-unique 0.019) will move.

- **Cut to the task.** `fu.motion_energy_to_session` now returns ME from `ME_TASK_PAD_S` (30 s)
  before the first go cue to 30 s after the last (`pad_s=None` gives the whole video, the old
  behaviour). The video starts about 10 min before the task, and setup movement there set the SD of
  every ME z-score (`process_session`, `fip_00`, and `zscore_fip` in `fip_01`–`fip_03`), so onset
  counts depended on how much setup each session had. Same margin as `men_00`'s grid.
- **Onset persistence in seconds.** `fu.threshold_onsets` takes `min_run_s` (converted with the
  median sample interval). `fu.ME_ONSET_KW` (2.5 SD, 30 ms, 0.5 s refractory) is the one ME onset
  rule: `process_session`'s default, `fip_00`, `fip_03`'s `ONSET_KW`, and `men_utils.detect_me_events`,
  which now passes `min_run_s` through. The old `min_run=3` was 3 samples, i.e. 6 ms at 500 fps.
  FIP-trace onsets (20 Hz, in samples) are unchanged.
- **`fip_03` bin-averages ME onto its 20 Hz grid** with `men_utils.bin_to_grid` (25 frames per bin)
  instead of `np.interp`, which took one 500-fps frame per bin and folded fast ME into 0–10 Hz.
  The cache file is renamed (`fip_03_sessions_me_binned.pkl`) so the old one is not reused.

## 2026-10-01

### `men_00`: motion energy described against the task (`fip-motion-energy`)

New `men_*` series. `code/men_00_motion_energy_description.ipynb` + `code/men_utils.py` describe
ME from both cameras (aligned ME table) against go cues, choices, outcomes and licks in the FIP
sessions: a lick-triggered clock check, trial averages, rewarded vs unrewarded, responded vs no
response (plus isolated no-response trials), instructed vs uninstructed lick bouts, ME events
with vs without licking (shifted-lick chance), running mean over the session with lick rate, and
ME by reward/failure streak entering the trial. Animal is the unit. Checked locally on the 4 test
sessions (3 animals); not yet run on Code Ocean.

## 2026-09-30

### Aligned motion-energy table for the FIP sessions (`fip-motion-energy`)

Per `code/fip_me_aligned_table_plan.md`. `metadata/me_assets_fip.csv` maps the 97
`used_in_fip05_07` sessions to their ME result assets from the batch manifests
(`code/build_me_asset_map.py`). `code/build_me_table.py` writes per-frame corrected Harp time
and `me_clean` per camera, timed by the library's `video_timing_qc` from the trigger log; it runs
in a cloud workstation and the output folder is saved as one data asset.
Dry pass: 178 cameras ok, 16 refused and excluded for now (6 Harp clock-step sessions; trigger
log with more events than exposures in `818586_2026-01-16` and two 816212 bottom cameras).
In `818586_2026-01-16` the cameras missed the first 2.65 s of triggers
(`code/check_leading_lost_frames.py`), reported as library issue #8.

Built in a workstation (asset `90c2d0a7-82e3-4abf-b205-e398c2f7736e`, 5.8 GB). `fip_utils` now
reads ME from it: `load_me` divides by `diff(frame_number)` and resamples to an even grid,
`motion_energy_to_session(session_id, df_trials)` is `harp_time − first go cue` (new signature;
`locate_me_assets` removed), refused cameras raise `MotionEnergyRefused`, `me_sessions` selects
by action. `fip_00`–`fip_03` ME cells updated (not re-run); `fip_03`'s cache file is renamed so
the old-loader cache is rebuilt.

### Environment: pin the video-analysis library at v0.1.0 (`wild`)

`environment/Dockerfile` now installs `aind-dynamic-foraging-behavior-video-analysis` at tag
`v0.1.0` (`41e5b59`) instead of `@main`. That release adds the video timing QC to
`integrate_keypoints_with_video_time`: keypoint `time_raw` is corrected for dropped frames and
Harp glitches, header-row video CSVs load, and sessions whose Harp clock steps are refused (they
raise and are skipped by `run_batch_analysis`). The batch uses each session's Harp trigger log
when present. Verified with `code/verify_video_timing_qc.ipynb`: ok sessions identical, glitch
sessions differ by 8 µs on one row with nothing downstream changed, clock-step sessions refused.

Rollback: pin tag `pre-video-timing-qc` (`5738b32`, library `main` just before the QC), rebuild,
and re-run the batch.

## 2026-09-28

### Environment: package upgrade (`env/deps-upgrade` -> `wild`)

The 3.12 image held every package at its 3.9-era version. This moves the major scientific
libraries to current releases, with pandas and the NWB stack held back:

- **Upgraded:** numpy 2.0.2 → 2.5.3, scipy 1.13.0 → 1.18.1, matplotlib 3.9.4 → 3.11.2,
  scikit-learn 1.6.1 → 1.9.1, statsmodels 0.14.2 → 0.15.0, scanpy 1.10.3 → 1.12.4 (anndata
  0.10.9 → 0.11.4), numba 0.60 → 0.67 (llvmlite 0.43 → 0.49), scikit-image 0.24 → 0.26,
  pyarrow 21 → 25, contourpy 1.3 → 1.4, aind-ephys-utils 0.0.15 → 0.4.0,
  aind-dynamic-foraging-models 0.16.0 → 0.18.0.
- **Held:** pandas 2.3.3, pynwb 3.0.0, hdmf 4.3.1 (requires pandas<3), hdmf-zarr, zarr.
- **Removed** (no live code uses them): spikeinterface, open-ephys-python-tools,
  wavpack-numcodecs, pymupdf, PyPDF2. The only import of any of them is an unused
  `import spikeinterface as si` / `from PyPDF2 import PdfMerger` in
  `archive/reference/F_ephys_behavior_action&outcome.ipynb`, whose first cell now fails on
  those two lines.
- `environment/py39-constraints.txt` is renamed `environment/constraints.txt`; its header
  records the history. `py39-freeze.txt` stays as the 3.9 baseline.
- **`eph_05`:** `RidgeCV(store_cv_values=False)` → `RidgeCV()`. scikit-learn 1.7 removed the
  argument (already the default). Under 1.9 it raised `TypeError`, which the fit loop's
  `except` swallowed, so the notebook reported "Fit 0 units" instead of failing.
- **Validated** in a duplicate capsule on the branch:
  - `env_00_reference_sessions` against `env_reference_py39` (both reference sessions, 17 parquet
    files + quality stats each): 0 DIFF, 9 checks "close" (within rtol 1e-6 / atol 1e-9), the rest
    identical. Outputs saved as the data asset `env_reference_py312_deps`.
  - Ran without errors after the eph_05 fix: eph_01, eph_05, eph_08, eph_09, kin_03, kin_06,
    kin_07, and fip_03 rebuilt without its cache.

### `fip_07_da_ne_summary.ipynb`: DA × NE summary figures

New notebook collecting `fip_04` and `fip_05` on the CSV-curated assets (9 animals, 97 sessions):
Fig 1 cross-correlation and coherence (coherence tested ≤ 2 Hz), Fig 2 large transients with an
annotated detection schematic, Fig 3 task-aligned responses, RPE-sorted traces within each outcome
(Rachel's `Qch-binned3`) and trial-by-trial coupling of response size and peak latency. Fig 3 runs
through Rachel's functions on `data_z_norm`; her window recomputed with
`get_average_signal_window` matches her stored column on all 43,794 trials. Fig 3 is drawn for
four windows (Rachel 0.33–1 s, early, late, full).

### `fip_05` section 3: latency split by outcome; the "NE 0.2 s after DA" lag was the omission dip

- Fig 3a adds unrewarded trials (dashed), each outcome scaled by the animal's rewarded peak.
- Latency (argmax 0–1.5 s after the cue) now counts a trial only if both signals peak ≥ 1 z above
  baseline inside the window (`MIN_PEAK_Z`); 87% of rewarded and 76% of unrewarded trials pass.
- Split by outcome, rewarded-trial latencies match (DA 0.55 s, NE 0.57 s; +19 ms, n.s.). On
  unrewarded trials DA peaks at 0.25 s and dips while NE peaks at 0.40 s. The previous pooled
  result (NE 198 ms later, 9/9) came from mixing the two. The peak of the averaged trace is
  reported too (rewarded: DA 0.58, NE 0.48 s; DA's response has two components).
- The latency correlation now uses section 2's categories: total ρ = 0.22, within rewarded 0.10,
  within unrewarded 0.06, residual after outcome + RPE 0.09.

### `fip_05`: section 2 is total / within-outcome / residual; tuning similarity moves to section 1

- **Signal and noise correlation removed.** "Signal" r correlated the two signals' *predicted*
  outcome + RPE responses, so it measured how alike their coefficients are (≈0.89, near 1 whenever
  both are higher after rewards). It said nothing about whether the measured signals co-vary.
- **Section 2** now correlates measured responses: total, within rewarded / unrewarded, and the
  residual after outcome + RPE only (r = 0.13, 8/9 animals). The old "noise" model also removed
  response time, trial position and each signal's own baseline.
- **Section 2b (Figure 2b)** adds those covariates to the outcome + RPE model one at a time, as
  separate controls, with both baselines in both models. None moves the residual r by more than
  0.02.
- **Figure 1c** compares DA's and NE's outcome/RPE coefficients at the trial level (the old
  "signal" r), across sessions within animal, and across animals (Spearman).
- **Two sessions excluded** from `resp` (816212_2025-12-10, 818586_2026-01-05; `MIN_RPE_SD = 0.05`).
  Their Q-learning fit leaves RPE almost constant within each outcome (SD ≈ 0.01, every other
  session ≥ 0.06), so their RPE slopes reached ±10–16. They had pulled animal means and made the
  cross-session coefficient correlation look strongly negative (r ≈ −0.8). Section 1 changes:
  NE's early (0–0.5 s) reward response now scales with RPE in 9/9 animals under both baseline
  treatments; DA's early reward response scales with RPE with the baseline subtracted (+0.35, 8/9)
  and not with it as a covariate. The interpretation text is updated to match.

### `fip_06_rpe_split.ipynb`: RPE-sign split vs outcome split for RPE slopes

Rachel's `add_AUC_and_rpe_slope` fits RPE_earned ≥ 0 and < 0 separately. That differs from an
outcome split only for unrewarded trials with Q_chosen = 0 (1,400, 1.0%; no rewarded trial has
Q = 1). 854 come from 37 sessions whose `forget_rate_unchosen` was fit at 1.0, and 465 from
before the session's first reward. The forget = 1 trials look like omissions (10/10 animals for
DA). Rachel's split puts them on the reward line: in the example session, that turns the DA reward
slope from −0.85 into +1.32. Pooled, DA's reward-side slope goes from +0.36 to +0.15, and NE is
unchanged. Session-start trials resemble neither group. Recommendation: split by outcome and drop
trials before the first reward. Rachel's slopes recomputed with her function match her
`rpe_slope.csv` exactly (229 session-channels).

New local environment `.venv-fip` (Python 3.12) with Rachel's libraries at the Dockerfile pin;
see CLAUDE.md.

### `fip_05`: RPE is `RPE_earned`, extra-water trials excluded, time-resolved RPE regression

- **RPE column.** `RPE_all` → `RPE_earned` (earned reward − Q_chosen, from the per-session
  `QLearning_L1F1_CK1_softmax` fit, via `enrich_dfs.enrich_df_trials_fm` in Rachel's wrapper).
  This is the column Rachel's own RPE binning uses. `RPE_all` adds extra (unearned) water; the 393
  responded trials (0.9%) with extra water are now excluded from the RPE and trial-coupling
  analyses.
- **Result change.** Those trials (RPE up to 2, double-water responses) had enough leverage to
  make DA's reward response look RPE-scaled (+0.44). Without them it is −0.03 (n.s.).
- **Nuisance terms.** Response time and trial position are in every RPE regression. Low-value
  choices are slower, which put an RPE-signed coefficient just before the outcome.
- **Fig 1b (new).** RPE coefficients at every time point, with the pre-cue baseline both
  subtracted and entered as a covariate. NE's late (0.75–2 s) reward-RPE scaling holds under both
  (9/9). DA's omission-dip RPE scaling holds only with the baseline subtracted, because DA's
  baseline tracks value and is nearly collinear with within-outcome RPE.
- The noise correlation also controls for each signal's own baseline (r = 0.14, 8/9).
- `fc.fit_rpe_terms` takes `rpe_col` and `covariates`; the pair cache key includes the trial
  column list.

## 2026-09-27

### `fip_05_da_ne_rpe_coupling.ipynb` + `fip_coupling.py`: DA × NE RPE, phasic, tonic and dissociation

New notebook on how the DA (lateral NAc dLight) and NE (PL LC-axon GCaMP) signals relate. It asks,
in order: does each carry an RPE; do outcome responses covary trial by trial (signal vs noise
correlation); do phasic transients line up in timing and magnitude; do tonic levels covary, and at
what timescales (raw vs with task-evoked responses removed); how often each has a large transient
without the other. Animal is the unit throughout (9 animals, 97 sessions, same-side pairs, one side
per animal).

- Reads the two CSV-curated parquet assets (`DANE_3channels_curated` and the 2026-09-22
  4-channel rebuild) directly, so it runs locally against the copies in `../data/`. The
  NWB/curation path in `fip_utils` is not used.
- `fip_coupling.py` holds the loading, per-trial measures, the FIR event model, band-limited
  correlation with circular-shift nulls, and transient pairing (numpy/pandas/scipy only).
- First local run (RPE part superseded 2026-09-28): both signals carry a signed RPE (NE's on top
  of a large outcome-independent transient). Outcome-response noise correlation is r ≈ 0.15. NE peaks ≈0.2 s after DA. Only DA's
  baseline tracks value. The continuous correlation (0.26) is almost all shared task drive (0.025
  in the residual). 17% of large DA transients vs 55% of large NE transients have no partner.
- Settles `fip_04`'s high-frequency coherence question: the signals are already low-passed, with
  power 10⁻⁸ above 5 Hz. The 8.8 Hz coherence spike and the 2.4/3.9/6.4 Hz lines are shared
  narrowband artifact in the noise floor. The correlation above 5 Hz is ≈0.03.

## 2026-09-25

### `fip_04`: panel e is now peak lag per animal

The peak-lag × peak-r scatter showed no relationship, and most sessions sit at or near lag 0.
Panel e is now a per-animal strip of peak lag (Wilcoxon vs 0 in the title), and h stays peak r per
animal. e, h and i share one animal order (ascending mean peak r). `animal_strip` takes the null
bar and a reference line as optional arguments.

### `fip_04` reads a second, pre-curated asset; `fu.build_meta` reads build-time curation

`DANE_3channels_curated` (Rachel, 8 animals, none shared with `DA_NE_4channels`) was built with
rachel-analysis-utils' CSV curation (`b7b7487` onward): each event is already renamed to its
target (`latNAcc(L)-DA`, `PL(L)-LCAxonCa`), failed fibers are gone, the patch cord is in
`patch_cord`, the variant is in `preprocessing`, and there is no `intended_measurement`.

- **`fu.build_meta`** gains a branch for that format: when `intended_measurement` is absent and
  `patch_cord` is present, the region is the event name. Assets with `intended_measurement`
  (every existing `fip_*` notebook) take the unchanged path.
- **`fip_04`** loads each asset in `USE_ASSETS` with its own `use_curation` setting, caches each
  one separately (`fip_04_pairs_<asset>.pkl`, which replaces `fip_04_pairs.pkl`), and releases each
  NWB list before loading the next. DA/NE labels are matched by `DA_REGION_RE` / `NE_REGION_RE`,
  which accept both namings. Every animal carries its asset as `cohort`, and panels h/i label it.
  The strip-plot labels are now single-line and angled, to fit 10+ animals.
- **The environment pin stays at `864550d`.** `load_nwb_list` is unchanged upstream, so the pinned
  version reads the new asset; only the curation step moved.

The synthetic harness now also builds sessions in the new format. The new asset loads with
`use_curation=False`, pairs come out as `PL(L)-LCAxonCa` × `latNAcc(L)-DA`, and medial-site and
NE-less sessions are excluded. All earlier ground-truth checks still pass.

### `fip_04_da_ne_xcorr.ipynb` — DA × NE cross-correlation and coherence across animals

New notebook. Extends `fip_03` §3–§3b, which covered only the 10 sessions with motion energy (one
animal), to every curated session with a same-side DA/NE pair, and makes animal the unit.
Produces one main figure (example traces + zoom, single-session xcorr and coherence, grand-mean
xcorr and coherence over animals, peak lag × peak r scatter, per-animal peak r against the null) and
a supplementary one (band coherence per animal, peak r across days, windowed zero-lag r within the
session).

Decisions worth recording:

- **Same-hemisphere pairs.** `PL(X)-Gcamp` is paired with `NAc(X)-dLight` by the side in the curated
  region label. Curation drops each animal's noisy PL fiber, so most animals have one usable side;
  an animal with both is held to the side with more sessions (`HEMI_BY_SUBJECT` overrides). Side
  therefore varies between animals and is confounded with animal.
- **Grand means are means of per-animal means**, SEM over animals; tests are Wilcoxon on animal
  means; CIs are a hierarchical bootstrap (animals, then sessions).
- **Circular-shift null via one FFT per session**: a shift of k samples at lag L equals the circular
  cross-correlation at k + L. The minimum shift is 60 s (`fip_03` used 1 s), well past the
  2–8 s shared timescale.
- **Task period only**: first go cue to last go cue + 10 s.
- **`BAND_HZ = (0.12, 0.45)`** is `fip_03`'s cluster, fixed in advance. 808054 is in both datasets,
  so for that animal the band is not an independent choice.
- No `fip_utils` change; the pairing and summary helpers are notebook-local.

Validated statically (py3.9 parse, pyflakes) and by exec'ing the notebook's own cells against
synthetic sessions with known structure. A +0.5 s NE lead planted in one animal is recovered at
+0.50 s. An uncoupled animal scores peak r 0.06 against a null of 0.05. The planted
0.12–0.45 Hz band is recovered as the grand-mean cluster (0.117–0.488 Hz). The both-sides,
misconnect, too-short, NaN-heavy and too-few-sessions cases route correctly. The circular null
matches `fu.norm_xcorr` on shifted data to 1.4e-3. Not yet run on Code Ocean.

### Environment: Python 3.12 adopted (`env/py312` -> `wild`)

Validation in a duplicate capsule, on `env/py312`:
- `env_00_reference_sessions` outputs were bit-for-bit identical to the 3.9 baseline (2 sessions,
  17 parquet files each, plus quality stats).
- Every module in `code/` imports.
- `eph_01`, `eph_09`, `kin_02`, `kin_03`, `kin_07` and `fip_01` run end to end, and `kin_07`'s
  live docDB query works.

For adoption, the three AIND libraries go back from their baseline SHAs to `@main`, as before
the migration. Since the baseline, upstream changed only `compute_side_bias` in basic-analysis
(a failed logistic fit now gives NaN instead of raising) and a `hdmf_zarr<0.14` cap in
data-utils. `aind-dynamic-foraging-models` stays at 0.16.0 in `py39-constraints.txt`.
`CLAUDE.md` keeps the 3.9-syntax rule until every active branch has migrated.

## 2026-09-24

### Environment: Python 3.12 on the AIND capsule template (`env/py312` only)

`environment/Dockerfile` moves from `jupyterlab:3.6.1-miniconda4.12.0-python3.9-ubuntu20.04` to
AIND's template base, `mambaforge3:24.5.0-0-python3.12.4-ubuntu22.04`. The new
`environment/py39-constraints.txt`, generated from `py39-freeze.txt`, holds every package at
its 3.9-baseline version through `pip install -c`. Only Python, the OS and the Jupyter tooling
change (JupyterLab 3.6 -> 4.1, ipywidgets 7 -> 8). All 187 constrained versions resolved for
Linux + Python 3.12 before this commit.

Other changes: apt packages are no longer pinned to Ubuntu 20.04 builds; `python3-tk` is dropped
(conda-forge Python ships its own Tk); `git`, `curl` and `ca-certificates` are added, since the
minimal base doesn't have them; and the `--ignore-requires-python` workaround for
`rachel-analysis-utils` is removed. Not yet built on Code Ocean. `wavpack-numcodecs` compiles
from source (as it already did on 3.9) and is the step most likely to fail. Validate with
`env_00_reference_sessions.ipynb` against the `env_reference_py39` data asset before merging into
`wild`.

**2026-09-25, after the first build failed on PyYAML 6.0**, which has no 3.12 wheel and whose
source build breaks under Cython 3: every resolved package was checked for a Linux 3.12 wheel.
PyYAML (6.0.1), pyzmq (25.1.1) and MarkupSafe (2.1.3) got the smallest bump that has one.
pymongo stays at 4.3.3 because `aind-data-access-api` pins it exactly; its C extensions are
optional. The three AIND libraries are now pinned to their baseline commits instead of `@main`,
and `aind-dynamic-foraging-models` to 0.16.0, so the comparison isn't affected by upstream
changes made since the baseline. Set them back to `@main` when adopting.

**2026-09-25, notebook kernels hanging at startup in VS Code** (eph_01, kin_07; imports worked
in a terminal): `debugpy` was still 1.6.6 from the baseline, which predates Python 3.12 support.
It had installed only because it ships a generic pure-Python wheel, and ipykernel loads it at
every kernel start. It's now 1.8.20. `ipykernel` is held at 6.29.5 (last 6.x) instead of
floating to 7.1. Both are notebook tooling. A scan for other packages with compiled wheels only
for Python <= 3.11 found pymongo (compiled from source, C extensions confirmed working) and
pyrsistent (pure-Python fallback, Jupyter-only).

### `env_00_reference_sessions`: baseline for the Python 3.12 environment migration

New notebook for Stage 2 of the library's `PYTHON_311_UPGRADE_PLAN.md`. It runs
`run_batch_analysis` on 1–2 reference sessions into `scratch/env_reference/py<version>/`, with
`force_rerun=True` and no clips. It records the sessions, Python and key package versions
(`reference_sessions.json`) and `pip freeze`.

Run it twice. On the current 3.9 capsule it produces the baseline, which is then saved as a data
asset. On the 3.12 duplicate capsule (`env/py312`), with `BASELINE_DIR` set, it reruns the same
sessions and compares every `intermediate_data/*.parquet` file and `tongue_quality_stats.json`
against the baseline. Numeric drift within `RTOL`/`ATOL` is reported as "close". pandas 3's
`datetime64[ns] -> [us]` unit change is reported as a "note". Anything else is a "DIFF".
Writes only under `scratch/env_reference/`. Code-Ocean-only, guarded by `IS_CO`.

## 2026-09-23

### `fip_03`: cache the per-session traces so the NWB load can be skipped

`load_curated_sessions()` costs tens of GB and several minutes, and nothing past section 2
needs it -- `sessions` holds only interpolated traces, a few tens of MB. Section 2 now pickles
that to `/root/capsule/scratch/fip_03_sessions.pkl` and skips the load when it exists, so a
fresh kernel reaches section 3 in seconds.

One boolean (`USE_CACHE`, computed once in the load cell and read in the next) drives both
cells, so they cannot disagree. `REBUILD = True` forces a reload, and is also required by the
channel-diagnostic work that walks `nwb_list` directly, since it stays undefined on the cached
path. `fu.load_curated_sessions` is kept verbatim inside the rebuild branch, per CLAUDE.md's
rule on data-loading cells.

The cache holds **ingredients only** -- the two FIP traces, the raw motion-energy trace, the
time grid, the event times and the labels. `me` and `y` are derived from `me_raw` in a short
block that runs on both the cached and the rebuild path, so one file serves every setting of
`TARGET` and `ME_TRANSFORM` and switching them never rebuilds.

This replaced a first attempt that cached `y` itself and keyed the filename on `RUN_TAG`. That
version broke on the first switch flip: a cache built under `TARGET="continuous"` holds a
z-scored `y` with negative values, and `PoissonRegressor` rejects it with `"Some value(s) of y
are out of the valid range of the loss 'HalfPoissonLoss'"`. Caching a derived value made the
cache inherit that value's dependencies; caching the inputs instead removes the problem rather
than naming around it, and the events target is now non-negative by construction. `FS` and
`ONSET_KW` do affect the ingredients (`me_onsets` is computed at camera rate inside
`process_session`), so those still require `REBUILD = True`.

Verified by executing both branches against a stubbed `fu.load_curated_sessions` that raises
if called: the cached path never reaches it, arrays round-trip identically, and the summary
prints run either way.

### `fip_03`: coherence section added, motion energy added to the spectra panel

Both changes follow the first real Code Ocean run of the notebook.

**Section 3b, coherence.** Section 3's cross-correlation put the DA/NE peak at lag 0.00 in 9 of
10 sessions, which is the signature of a shared measurement artifact. Working through it:

- The isosbestic cannot be used as a control — it is already regressed out upstream, visible in
  the single variant name every channel carries, `dff-bright_mc-iso-IRLS`. There is no raw
  variant in the asset.
- An all-pairs cross-correlation over the five real channels ruled out a global artifact:
  bilateral rAch is uncorrelated (+0.066) while bilateral dLight is +0.983 and DA x NE is +0.29.
- Whole-session correlation is dominated by the slowest components present, so drift was the
  leading hypothesis. It was wrong: high-passing at 0.05 Hz *raises* the peak (0.293 to 0.345).
  Each channel drifts, but the drifts are unrelated to each other, so they diluted the estimate.
- Coherence settles it. The relationship is a band-limited peak (0.369 at 0.176 Hz, roughly
  0.12-0.45 Hz / 2-8 s timescales), at the null below 0.1 Hz and above ~0.5 Hz. Broadband
  crosstalk between two spectrally similar green sensors would be flat, so this is not that.

Significance is a cluster-based permutation test rather than a per-frequency threshold: across
513 bins the pointwise 97.5% null flags 8-18 bins on genuinely independent signals (measured).
Contiguous runs are scored by area above a cluster-forming threshold and compared with the
largest cluster the circular-shift null produces anywhere in the spectrum. This also fixed a
plotting bug — shading from `min` to `max` of a non-contiguous mask stretched the band across
the whole axis whenever an isolated instrumental spike cleared threshold.

The high-pass test that produced the 0.293 to 0.345 result is deliberately **not** kept as a
cell; it answered its question and the coherence section measures the same thing at 0.02 Hz
resolution. Its result is recorded in section 3's markdown. Sections 5 and 6 remain unfiltered;
whether to high-pass them is an open question noted in `code/fip_todo.md`.

The phase/delay half of the coherence analysis was dropped as well. Lag is section 3's
measurement, and the extra resolution the phase method offers (~6 ms vs the 0.05 s
cross-correlation grid) is below what differing dLight and GCaMP kinetics can support.

**Section 2.** The spectra panel now plots motion energy alongside DA and NE, and the bold
legend lines are the mean spectrum across sessions rather than empty placeholder plots.

Validated statically as before, plus synthetic-data checks of each new estimator: the cluster
test returns 0 clusters on independent signals and keeps a planted band while rejecting a
planted 6.5 Hz tone.

## 2026-09-22

### `fip_03_da_ne_commonality.ipynb` — DA/NE variance partition against motion energy

New notebook, fourth in the `fip_*` series. Takes `fip_02`'s finding that DA and NE-proxy
transients coincide above a circular-shift null and asks how the motion-energy variance the two
signals explain splits into DA-unique, NE-unique and shared. Runs linearly: load/align (§2),
cross-correlation with a circular-shift null (§3), event-locked amplitude coupling (§4), a lagged
ridge encoding model with contiguous-block CV (§5), commonality analysis with a bootstrap over
sessions (§6), and what the partition can support (§7).

Decisions worth recording:

- **Session is the sampling unit and there is one animal.** Motion energy exists for 10 of 172
  curated sessions, all subject 808054 (verified against `.codeocean/datasets.json`). No
  animal-level test is possible; §6's bootstrap intervals describe sessions within one animal.
  §8 records the lick/choice-target route to real animal-level inference.
- **Two run-level switches**, `TARGET` (`"continuous"` | `"events"`) and `ME_TRANSFORM`
  (`"log1p"` | `"raw"`), each resolved in exactly one place and stamped into every saved
  filename. Prose, section order and figure count do not branch.
- **Bandwidth is measured, not matched.** Both channels share an acquisition, clock and upstream
  dF/F, so the only remaining asymmetry is dLight-vs-GCaMP kinetics, which resampling cannot fix.
  Figure 1b reports each channel's median power frequency instead; §7 carries that into the
  reading of the unique components.
- **One ridge penalty per session**, selected on the joint design and reused for the DA-only and
  NE-only fits, so the nested-model comparison is not confounded by different regularization.
- **Held-out scores use the training-fold mean as the null**, with a `EMBARGO_S = 7 s` gap either
  side of each test block because the lagged design reaches across block boundaries.
- Uses `plotstyle.py`, unlike `fip_00`–`fip_02`, which use bare matplotlib. Figures go to
  `/root/capsule/scratch/figures/fip`, which a reproducible run does not preserve.
- No new module: `lagged_design`, `block_cv_score`, `select_alpha`, `commonality`, `event_amps`
  and `median_freq` are notebook-local. `encoding_methods.py` was not reusable — it fits only
  univariate `y ~ 1 + x` per group with no R² and no cross-validation.

Validated statically (`nbformat`, `nbconvert`+`py_compile`, `pyflakes`, a 3.10+ syntax scan) and
by dry-running the notebook's own model cells on synthetic data: a planted DA-private driver is
recovered as DA-unique 0.49 / NE-unique 0.00 / shared 0.20; an unrelated AR(1) target scores
R² = −0.004, so block CV with the embargo does not manufacture signal; a kernel planted at +1.0 s
is recovered at +0.75 s (one basis bump); the Poisson path returns a finite positive D². Not yet
run against real data on Code Ocean.

### `run_batch_analysis.py` re-pointed at a fresh full pipeline re-run

Re-points the capsule's Reproducible Run entrypoint (`code/run` → `run_batch_analysis.py`) to
re-run the existing `pred_csv_list_20250113.json` session list through the migrated library
into a new `session_analysis_fall2026` output dir, leaving `session_analysis_mlk` untouched,
then pool the result into a freshly dated `all_tongue_movements_MMDDYYYY.parquet`.
`build_all_tongue_movements()` gained `base`/`out` parameters (default-backward-compatible) so
this could reuse it instead of duplicating the pooling logic. A first pass reconstructed the
session list from each mlk session's own recorded `pred_csv` instead of trusting the January
2025 JSON list; reverted to the minimal version above on request — the JSON list is known
current. Not yet run — staged for the next Code Ocean session.

### Library boundary PR merged and verified on Code Ocean; outbound metrics confirmed on real data

- **PR #4 merged** into `aind-dynamic-foraging-behavior-video-analysis`. Image rebuilt.
- **`verify_library_migration.ipynb` run on the capsule.** §2 (imports) passed after the
  `build_all_tongue_movements.py` `__main__` guard fix above. §4
  (`aggregate_tongue_movements` real-data parity) passed on `behavior_782394_2025-04-23_10-51-14`:
  3,761/3,761 movements match, 50 via the documented zero-length-outbound convention (`0.0` vs
  `NaN`), 0 unexplained. §3 (session-filter parity): `load_session_quality_filter` and a
  hand-parsed re-derivation agree on the same 44 sessions. All three sections pass — the
  migration's acceptance checklist is complete.
- **§4's checker was too strict** and needed a fix of its own: it flagged the known convention
  difference as a hard failure with no way to distinguish it from a real regression. Rewrote it
  to decompose mismatches into convention-explained (verified against a synthetic case matching
  the reported failure, and against a deliberately injected real mismatch to confirm it still
  fails when it should) vs unexplained, and only raise on the latter.
- **Local venv repointed** at the library clone (`./.venv/bin/pip install -e
  ../aind-dynamic-foraging-behavior-video-analysis --no-deps`) — an earlier attempt at this had
  silently failed; confirmed this time by resolving `TONGUE_QUALITY_STATS_FILENAME` through the
  installed package and re-running the repo's own module imports.

### `build_all_tongue_movements.py` ran its whole batch job on plain `import`

Found while verifying the library migration on Code Ocean: `verify_library_migration.ipynb`
imports `build_all_tongue_movements` purely to check that its imports resolve, but the script
had no `if __name__ == "__main__":` guard — the session loop, quality filter, concatenation and
`to_parquet` write all ran at module import time. The import check silently ran the full batch
job and wrote to `scratch/temp/`. No canonical file was touched (`OUT` is a scratch path), but
the side effect was real and unintended.

Fixed: the loop is now `build_all_tongue_movements()`, called only under
`if __name__ == "__main__":`. `%run build_all_tongue_movements.py` (used by
`tongue_movements_all.ipynb` cell 1) sets `__name__ == "__main__"` the same as running the
script directly, so that notebook's behavior is unchanged; a plain `import
build_all_tongue_movements` now loads the helpers with no side effect, which is what the
verification notebook needed all along.

### Library boundary decided; outbound metrics and the quality-stats contract moved into the library

Two `TODO.md` items closed on the library side (branch `library-boundary-outbound` in the local
clone of `aind-dynamic-foraging-behavior-video-analysis`; needs a PR, then an image rebuild).

- **Boundary rule** written into `CLAUDE.md` ("Library vs repo boundary") and the library
  `README.md` ("Scope"): the library owns whatever produces or annotates the per-session
  intermediates and is generic to tongue-kinematics sessions; this repo owns analysis built on
  top of them. Layering docstrings added to `tongue_kinematics_utils`, `tongue_lickometer_utils`
  and `tongue_ephys` in the library and to `ephys_utils.py` here. Library plotters are QC
  artefacts with no styling contract; presentation plotting stays here.
- **Library de-duplication.** `tongue_lickometer_utils` keeps `detect_licks`,
  `calculate_metrics`, `calculate_metrics_witheventkeys` (the `tongue_kinematics_utils` copies,
  a 225x slower row loop and a meaningless `tn`, are deleted). `tongue_kinematics_utils` keeps
  `load_keypoints_from_csv`, `mask_keypoint_data`, `filter_timestamps_refractory`.
  `extract_clips_ffmpeg_encode` (frame-accurate re-encode) moved to `video_clip_utils` next to
  the `-c copy` variant. Import cells of `val_02`, `val_03`, `val_04` updated accordingly.
- **Outbound metrics.** `compute_outbound_metrics` is now a library function and
  `aggregate_tongue_movements` calls it, so `tongue_movs.parquet` carries `out_*` from
  segmentation. The pooled parquet was found to follow the `tongue_movements_all` copy's
  convention (`out_duration = 0.0`, not NaN, when the endpoint is the first frame: 18,515 rows),
  and the library reproduces that copy exactly. `add_outbound.ipynb` and
  `tongue_movements_all.ipynb` import it instead of defining it; the backfill stays until the
  per-session pipeline is re-run.
- **`tongue_quality_stats.json` contract.** Schema documented on
  `TONGUE_QUALITY_STATS_FILENAME` in `tongue_analysis.py`, with `load_tongue_quality_stats` and
  `get_quality_summary`; `data_loading.load_session_quality_filter` and
  `build_all_tongue_movements.py` read through them instead of parsing the JSON by hand.
- Library gets its first real tests (10, passing on Python 3.9).
- `TODO.md`: the `val_02` repair item retired (run on Code Ocean) and replaced by
  "Recharacterize lickometer validation from the ground up".

### `val_04_lickometer_qc` rewritten around candidate missed licks; `val_05_lickometer_qc_methods` and `lickometer_qc.py` added

The previous metric, the fraction of pose licks with no paired lickometer event, turned out to
measure pose noise rather than the lickometer. Working on the exported event tables (now in
`data/for_local/`), the 38% "miss rate" of `791691 2025-06-24` decomposed as: 380 excursions
before the first lickometer event, ~260 in the disengaged final half hour, and, of the rest, 733
excursions that were shallower or briefer than that session's own lickometer-confirmed contacts
(a keypoint jittering at the 10 px threshold crosses it 11 to 22 times per second). Cross-
correlating the streams per 5-minute block showed no clock offset anywhere in the session.

- A *confirmed contact* is an excursion with a lickometer event within 100 ms
  of closest approach. *Contact-like* is calibrated per session: at least as deep as the median
  confirmed contact, dwelling between the 25th percentile and twice the 95th percentile of
  confirmed dwell (the median confirmed approach runs 3.9 to 8.8 px across sessions, so a fixed
  pixel rule scores sessions unequally). A *candidate missed lick* is contact-like, has no
  lickometer event within 100 ms, and occurs while the lickometer was active (event within 60 s
  on both sides). Miss rate = candidates / (candidates + confirmed). Matching is "any event in
  the window" rather than one-to-one pairing: the greedy matcher was re-verified optimal on all
  53 real sessions, but pairing imposes a count floor and left 271 excursions unmatched with a
  lickometer event inside their window.
- Median session 0.8%. Flagged (Wilson lower bound > 5%, ≥ 200 contact-like
  excursions, |stream offset| ≤ 50 ms): `791691` 2025-06-26 (10.1%) and 2025-06-24 (9.2%),
  `751004` 2024-12-22 (8.3%). `763590` (33%, 16%) is gated on count and, for 05-01, on a −66 ms
  offset. Candidates are split by lickometer context; skipped beats inside bouts, the issue's
  pattern, are 112 of 596 candidates. `758018` has the highest skipped-beat fraction on all three
  days (28/15/13% of double intervals hold an excursion) but those excursions are shallower and
  briefer than its confirmed contacts, so they read as short protrusions rather than misses;
  `784806 2025-06-18`'s are contact-like. `751004 2024-12-22`'s flag is sensitive to the exact
  contact-like boundary; `791691`'s two flags survive every variant tested.
- `lickometer_qc.py` (flat module, numpy/pandas only, library imported lazily) holds the
  shared pipeline; `build_event_tables` writes a `val_04_sessions.parquet` sidecar with
  `lick_coverage` and trial bounds, which the local run does not yet have (the coverage gate is
  skipped locally and reported as such).
- `val_05_lickometer_qc_methods` holds the anatomy of the example session, depth/dwell and
  neighbour-count tables, the matching choices, the skipped-beat test with its single-interval
  control, and a one-at-a-time sensitivity table. The previous `val_04` appendix moved there.
- Both notebooks run locally on `data/for_local/val_04_*_events.parquet`; the Code Ocean-only
  cells (event-table build, clips, confidence-threshold comparison, trace export) are guarded.

### `val_04_lickometer_qc`: a short notebook answering dynamic-foraging-processing#96

A new notebook covering the method, the per-session miss rate across 53 sessions, the limitations
and two QC metrics, in 21 cells rather than `val_03`'s 35. The threshold sweep table, the
single-event trajectory panels, the video clip extraction, the per-trial flag and the
high-confidence event list all stay in `val_03`, which remains the full workup.

- Everything runs at one distance, `D0` = 10 px, which is 2.7x the 3.67 px `tongue_tip_center`
  error. The threshold sweep survives only as the calibration curve in §2, where recall is 0.45 and
  the miss rate 0.9% at 10 px, against 0.90 and 3.6% at 30 px.
- `val_03` §8 listed five candidate QC metrics; this keeps two. The first is the session miss rate,
  gated on `n_pose` >= 300 and `lick_coverage` >= 0.90 and flagged when the Wilson lower bound
  exceeds 10%, which gives a ranked list of sessions to review. The second is the day-to-day range
  within a subject, flagged above 10 points, which indicates whether a high rate is the rig or the
  animal. The second one also picks up `763590`, which the first one's `n_pose` gate excludes.
- `791691` gives 38.2%, 1.9%, 31.1% and 13.0% on four consecutive days. The median session across
  the set is 2.8% and the range is 0.0% to 38.2%.
- §5 lists six limitations, each tied to a number: there is no ground truth, since precision is
  measured against the instrument being tested; `D0` biases the rate in both directions; the pixel
  scale varies by a factor of 1.8 across sessions; the miss rate correlates with `tracked_frac` at
  +0.277; detection uses one camera and a session-mean spout position; and #96's own session has no
  pose output.
- §6 writes `val_04_lickometer_qc.csv`, one row per session with both flags.
- §7 takes the session flagged by both metrics with the highest miss rate, which on this set is
  `behavior_791691_2025-06-24` (38.2%, 1,499 false negatives of 3,928 pose licks, subject range
  36.3 points). It plots the distance-to-spout trace around ten randomly drawn false negatives and
  cuts a 1 s labeled-video clip for each. `load_session` now carries `video_offset` for the clip
  timing, and the config gained a `DATA` root for `find_labeled_video`.
- The first full Code Ocean run changed several counts, and the prose now matches it. With
  `lick_coverage` measured per session the gates pass 46 of 53 rather than 51, and metric A flags
  four sessions rather than five: `752014 2025-03-25` scores 16.2% on a coverage of 71.5% and is
  gated out. Metric B flags three subjects covering 12 sessions; `763590` has a 13.0-point range
  over only two sessions and misses the three-session requirement, so neither metric reaches it.
- The diagnostics added while investigating one session now sit in a clearly marked appendix rather
  than interleaved with the answer to #96. Sections 1-7 are the deliverable: the method, the
  per-session miss rate, the day-to-day range, the limitations, the two QC metrics, and the example
  panels with clips. The appendix holds why events score as false negatives, the matcher against an
  optimum, the confidence threshold comparison and the event series export. Nothing was deleted.
- §9 exports the event series to parquet: one row per pose excursion below `D0` (with the
  `detect_licks` onset and the moment of closest approach) and one row per lickometer event, for all
  53 sessions, plus the distance traces around each false negative in the §7 session. Both streams
  are written **before** the refractory filter, each row flagged `kept` and scored `TP`/`FN`/`FP`,
  so the filter and the matching can both be redone downstream. `refractory_mask` reproduces
  `filter_timestamps_refractory` positionally, which a value-based membership test does not do when
  timestamps repeat.
- §7 also carries `match_events_optimal`, an order-preserving maximum matching, so the greedy
  matcher in the library can be checked against an upper bound on the same event lists. Over ~9,400
  synthetic trials, including dense 8 Hz bouts and the regime where the predicted stream is denser
  than the actual one, it never found more pairs than greedy, so greedy appears already optimal and
  a false negative with a lickometer event in its window is forced by the event lists rather than by
  the pairing. The companion diagnostic measures the gap from each false negative to the nearest
  other pose lick: a cluster just above the 100 ms refractory period means `detect_licks` split one
  contact into two events too far apart for the filter to merge.
- §7 gained a diagnostic for why an event is a false negative when the panel shows both a pose lick
  and a lickometer tick. Three mechanisms, measured per session: the event-count floor
  (`miss rate >= 1 - n_lickometer / n_pose`, since the matcher pairs each lickometer event at most
  once, so a detector that fires twice as often as the lickometer has a 50% miss rate whatever the
  hardware did); consumption, where a lickometer event claimed by one pose lick leaves the next one
  unmatched with a tick inside its own window; and a clock offset, which sends every event to false
  negative and false positive together. It reports the split and plots the pose-to-lickometer offset
  distribution.
- §7's panels and clips are locked to the same window and numbered to match. `HALFWIN` is now
  `CLIP_LENGTH / 2`, so changing the clip length moves the panels with it; the panel title reads
  `clip n · <time> s` and the clips cell prints a table of clip number, event time in session and
  video clocks, and clip span, matching the `_clip_<n>_` in each filename. §8's overlay uses the
  same window and titles.
- §7's panels now show lickometer events as ticks along the bottom, with the 100 ms match window
  shaded, and print the gap to the nearest lickometer event for each of the ten. A panel with no
  ticks is a stretch where the lickometer recorded nothing; ticks just outside the band are a timing
  disagreement rather than a dropout. Both figures also pin the time axis, which autoscaled per
  panel because the trace only exists on tracked frames, and §7's legend uses a proxy handle so it
  appears whether or not the first panel happens to contain a lickometer event.
- `EXAMPLE_OVERRIDE` in §7 chooses the session for the plots and clips. It takes any substring of a
  session name, reports an ambiguous or missing match instead of failing, and warns when the chosen
  session is not flagged by both metrics. Left as `None` it keeps the automatic pick. §8 follows §7,
  so setting it once moves both sections.
- §8 reloads the §7 session at `CONF` = 0.8 and 0.95 and overlays the distance-to-spout traces for
  the same ten events, with the session-level numbers at each floor and whether metric A's flag
  survives. `CONF` = 0.8 is inherited from `val_02`; the library's `mask_keypoint_data` defaults to
  0.9 and `tongue_analysis` masks at 0.90, so the val_* series runs below the rest of the codebase.
  `load_session` gained an optional `conf` argument for this, defaulting to `CONF`, so every
  existing call is unchanged.
- §8 also records that the §7 clips carry the Lightning Pose pipeline's own overlay threshold, set
  when `*_labeled.mp4` was rendered. It is neither `CONF` nor recorded anywhere in this repo, so a
  frame masked out of the analysis can still show a marker in the clip.
- `tracked_frac` is gone. It mixed tongue-out time with tracking quality, so the sign of its
  correlation with the miss rate had two readings, and nothing in the notebook acted on it. The
  correlation it rested on was +0.277 over 51 sessions, which is p = 0.049 with a 95% CI of
  [0.00, 0.51]. Limitation 4 now states the behavioural confound from first principles and says
  that nothing here measures it.
- Terminology follows the confusion matrix in
  [Precision and recall](https://en.wikipedia.org/wiki/Precision_and_recall#Definition), with the
  pose lick as the actual condition and the lickometer as the prediction. §1 carries the 2x2 table.
  Under that assignment `miss_rate` = FN / P is the false negative rate and the name was already
  right, but the curve labelled `recall` was TP / (TP + FP), which is precision, and has been
  renamed. True recall is 1 - `miss_rate`. `n_lickometer_only` (FP) and `precision` are now carried
  through to the per-session table and the CSV. Checked against the library: it takes
  (ground_truth, detected_events) and returns (tp, fp, fn), so passing pose first already put the
  roles this way.

Not yet executed: it needs `session_analysis_mlk/*/intermediate_data/` on Code Ocean. The numbers
quoted in the prose come from the 53-session run recorded in `val_03`.

## 2026-09-16

### `val_03_missed_licks`: §7 — `lick_coverage`, Wilson intervals, within-subject spread

The executed run gave `spearman(miss_rate@10px, tracked_frac) = +0.277`, against +0.329 at 30 px.
Conditioning on a tight `d` did **not** remove the correlation.

`tracked_frac` is the wrong covariate. It counts every tongue-visible frame, so it rises with
non-lick tongue movement as well as with tracking quality; a session with more tongue-out time
produces more excursions that pass within 10 px of a spout without contacting. Meanwhile
`spearman(miss_rate, n_pose) = -0.081` — the number of qualifying events does not predict the
rate, so the correlation is not a sample-size effect.

- **`lick_coverage`** replaces it: of the lickometer's licks, the fraction with a tracked tongue
  within ±100 ms. It conditions on a lick having happened, so behaviour divides out and what is
  left is pose sensitivity. Both are printed with their ranges; the correlation is reported as
  "n/a (no spread)" when a covariate is near-constant, which is itself the answer — the example
  session had coverage 99.98%, and if that holds everywhere then pose sensitivity is uniform and
  the `tracked_frac` correlation is behavioural.
- **Wilson 95% intervals** on every miss rate, drawn on the ranking. `n_pose` spans 145 to 3928,
  so intervals run from 0.9 to 15.1 points wide. `MIN_N_POSE = 300` marks sessions as reported but
  not ranked — under the old ranking, positions 2 and 4 were the two smallest-n sessions in the
  set (`763590`: 48/145 and 43/214).
- **Within-subject spread** as a second table. `791691` ran 1.8% / 13.0% / 31.1% / 38.2% on four
  consecutive days; `782394` ran 0.0-1.6%. A 20x swing inside one animal in one week is not
  behaviour, and is a stronger flag than a high rank.

§3 and §7 figures moved to `layout="constrained"`.

### `val_03_missed_licks`: direct prose throughout; §4 and §5 conclusions corrected

Markdown 13,036 -> 7,986 chars. Cut the contrastive framing and the reader-instruction asides:
"triage, not prevalence", "characterizations, not recommendations", "Panel 2 is the deliverable",
"the honest QC output is", "The central caveat, stated once up front", and all three
"What to take from it" headers. Sections named after what they compute.

**Two §4 conclusions were contradicted by the executed run and are now corrected.**

- Was: "the distance at a confirmed lick is a broad distribution, not a value" and "no threshold is
  correct." Actual: median 11.0 px, 90th percentile 29.9, saturating by 50 px. A 30 px threshold
  captures 90% of confirmed licks. The distribution is concentrated, not broad.
- Was: "a fraction of lickometer licks have no tracked tongue at all ... a floor on how well any
  pose-based QC can do." Actual: **1 of 5,846** (0.0%), against 69.6% of random windows. Tracking
  is present essentially whenever the lickometer fires. This was written as a weakness; it is a
  positive result.

§5's takeaway said "nothing in this data picks one for you." It largely does: precision stays
above 0.95 out to 35 px while recall climbs 0.45 -> 0.94, and the curves cross near 35 px.

Also corrected: the cohort is **53 sessions / 17 subjects**, not the 44 / 15 in the pooled parquet
(`session_analysis_mlk` holds more). §9 limitation 2 rewritten — the pixel threshold does have a
measurable contact radius, and the live limitation is the glancing-contact bias at tight `d`;
limitation 3 replaced with the cross-session scale spread (Euclidean jaw-to-endpoint 53-95 px,
1.8x).

Unchanged: §2, left as trimmed by hand.

### `val_03_missed_licks`: §7 rewritten around `precision(d)`

**Previous version tagged `val_03-fixed-30px-baseline`** — the executed 53-session run at a fixed
30 px threshold. Return there if the curve version does not work out.

A single threshold sits on the shoulder of the contact-radius distribution. From the executed run,
the marginal fraction of newly-admitted excursions that the lickometer confirms is 0.97 (10-15 px),
0.94 (20-25), 0.86 (25-30), 0.65 (30-35), 0.11 (35-40). At 30 px the two populations — real licks
and non-contact approaches — are mixed, which is why the reported rate tracked `tracked_frac`
(spearman +0.329).

§7 now reports `precision(d)` = P(lickometer fires | tongue reached within `d`) over
`DIAG_THRESHOLDS = [10, 15, 20, 25, 30, 40]`, and ranks sessions by the miss rate at `D0 = 10 px`.
`D0` is 2.7x the `tongue_tip_center` error of 3.67 px (`pixel_error.ipynb`), the tightest distance
still above the noise floor.

- Purpose stated: **triage**, not prevalence. The output is a ranked review queue.
- `session_precision_curve` replaces `process_session_dir`; loads each session once and sweeps `d`
  inside, so the extra thresholds cost no extra I/O.
- Two panels instead of three. The old panels 2 and 3 plotted the same quantity — `pose_only_frac`
  is exactly `1 - precision`.
- The confound check is now printed rather than plotted: `spearman(miss_rate@D0, tracked_frac)`,
  against the +0.329 the 30 px version gave.
- `filter_timestamps_refractory`'s per-call print is muted in the loop via `redirect_stdout`; it
  was emitting ~106 lines and burying the per-session output.
- §8 metric A and the §10 export follow the new quantities.

On the example session the headline drops from 198 candidates (3.63%, 30 px) to 24 (0.91%, 10 px),
with a *narrower* confidence interval — [0.61%, 1.35%] vs [3.16%, 4.15%] — because the rate falls
faster than n does.

**Known limitation, unresolved.** If the lickometer fails on glancing contacts, those licks sit at
larger `d` and `D0` excludes them, biasing the miss rate low. The shape of each curve carries the
evidence; only hand-scored video settles it.

### `REORG.md` retired; `CLAUDE.md` now carries the real map of `code/`

The reorg is finished, so its planning document is gone. Two files nominally held the same
job — a map of `code/` — and the one Claude actually reads at session start was the weaker
one: `CLAUDE.md`'s "Key notebooks and scripts" described `fip_utils`/`fip_00` in detail and
said nothing about the 19 `eph_*`/`kin_*` notebooks.

**`CLAUDE.md`** gained an accurate map: all 30 notebooks as one-line questions by series
(`kin_*`, `eph_*`, `fip_*`, `val_*`, model-quality, pipeline), a table of the ten repo modules
and what each owns, and a "things worth knowing before editing" list (the two cached
intermediates, the load-bearing `eph_08`/`eph_09` spike-count windows, the absolute-vs-relative
column-name trap in the pooled parquet, and the QC definition of noise). Also documents the
flat-module import constraint, which was only recorded in `REORG.md`.

**New section on the library.** `aind-dynamic-foraging-behavior-video-analysis` was never
described in `CLAUDE.md` at all, despite being where most domain code lives and what the open
TODO items refer to. It now records the repo and local clone path, that
`environment/Dockerfile` installs it as an editable checkout pinned to `@main` (so a merge
upstream reaches the capsule on its next image build, with no version pin to shield against
it), `requires-python = ">=3.9"`, a table of its eight modules, and that its `README.md` is
still the unedited AIND template — read the source, not the README. The known
library-vs-repo boundary problem is stated there with a pointer to the `TODO.md` item.

**Two misclassifications fixed rather than copied forward.** `TODO.md` had flagged both, and
they would have been inherited verbatim:

- `model_quality.ipynb` is a single-session Lightning-Pose pipeline walkthrough, **not**
  foraging behavioral-model quality.
- `test_session_wrapper.ipynb` is a batch runner wrapping `run_batch_analysis` — operations,
  not methods evaluation. Moved to pipeline / data generation.

**New `code/archive/README.md`** carries the archive rationale that would otherwise have been
lost: what each archived notebook was superseded by, and — the part that matters — the warning
not to strip outputs from `spatial_axis_comparison_rt_encoding.ipynb`, whose stored outputs are
the only surviving record of the poster figure's provenance and are what made the replication
possible.

`REORG.md` itself is deleted; read it at `git show 52585bf:REORG.md`.

### `eph_09` MERFISH block ran — the reorg has nothing left waiting on a run

The capsule image rebuild picked up `scanpy==1.10.3` and the MERFISH structural axis ran on
Code Ocean. Two consequences recorded in `TODO.md` and `REORG.md`:

- All four items in the `eph_09` "NOT verified — needs a Code Ocean run" list are closed.
  The list is kept as a record of what was checked, not as open work.
- The `scipy==1.13.0` tripwire re-asserted in the scanpy Dockerfile layer **did not fire** —
  the build succeeded, so scanpy did not move shared packages. The tripwire stays: isolated
  `RUN` layers separate pip's *resolution*, not the environment, so a later build could still
  hit it.

`REORG.md` now states plainly that the reorg is complete and the file is a current-state map
of `code/` rather than a plan. Also cleared the last two "written, unrun" markers (`kin_07`,
`eph_09`) from the port-plan table and `kin_07`'s KEEP entry, and the stale trailing paragraph
of the execution plan, which still described three archive gates as open.

No analysis code touched.

### Docs: reconcile `TODO.md` / `REORG.md` with the completed runs

Status review after `eph_09` and `kin_07` ran on Code Ocean. Five places still described work
that is finished:

- `TODO.md` carried an **orphaned second gate table** — an earlier patch replaced the table
  header but left the old body rows, so the file listed three archive gates as still open
  directly below the table saying all five were met. Removed.
- `TODO.md` recommended-order items 4 and 6 still read "not yet run on Code Ocean" / "Code
  Ocean-only sections unrun" for `eph_09` and `kin_07`. Both now record the 2026-09-16 runs.
- `TODO.md`'s `eph_09` "NOT verified" item 2 ("Everything in `eph_09` past §1. No cell
  touching real data has run.") is struck through — the run needed none of the debugging it
  anticipated. Only the MERFISH block remains gated, on the `scanpy` image rebuild.
- `REORG.md`'s "Planned additions" still said `kin_07` and `eph_09` were unexecuted and
  holding three gates open.
- `REORG.md`'s `val_02_lickometer` entry still described it as not running and mid-repair;
  `val_03_missed_licks.ipynb` was missing from KEEP entirely.

Also corrected the notebook count: `code/` went 34 → 29 at Phase 2 close, and is at 30 now
that `val_03_missed_licks` has landed.

No analysis code touched.

### `val_03_missed_licks`: state the confidence conditioning in §4, plot densities

Both §4 distributions were already measured from the same confidence-filtered arrays —
`spout_distance` exists only on frames surviving `mask_keypoint_data` at `CONF`, and both the
lick-time and random-time measurements read those same arrays. The filtering was symmetric. Its
effect is not.

On a stand-in session, 3.4% of lick windows contain no tracked frame against 56.4% of random
windows, because the tongue is only visible when protruded. So the comparison distribution is not
"wherever the tongue happens to be" — it is "wherever a *tracked* tongue happens to be", i.e.
moments when the tongue was already out of the mouth. That is the conservative null, and the right
one, but it was described wrongly and its consequences were invisible:

- Both histograms now plot **densities**. They were raw counts at samples differing by more than
  2x after empty windows are dropped, which made the shapes not comparable.
- Both carry their **n** in the legend; only the lick distribution did.
- The **no-tracked-frame rate is printed for both**, next to the session-wide rate of frames
  passing the confidence floor. Previously only the lick rate was reported.
- §4 and its takeaways now state the conditioning explicitly, and note that a null drawn over all
  frames regardless of tracking would look better separated and mean less.

No change to any computed distance or to the threshold sweep.

### `val_03_missed_licks`: use the library's video alignment instead of a hand-rolled offset

§2 computed the session-to-video offset itself, as the per-row difference between `kps_raw_*`'s
video-relative `time` and `tongue_kins`'s `time_in_session`. The library already owns this:

- `kinematics.video_clip_utils.get_video_time(session_time, tongue_kins)` reads the offset off the
  first row of `tongue_kins`, which carries both time bases. Called at 0 it returns the offset.
- `video_alignment.session_time_to_video_time(times, offset)` applies it in §6.
- `kinematics.video_clip_utils.find_labeled_video(session_id, data_root)` locates the session's
  labeled video under `<root>/<session>*/pred_outputs/video_preds/labeled_videos/*_labeled.mp4`,
  replacing a hardcoded `video_preds_labeltest` path.

`load_session` now reads `time` and `time_in_session` from `tongue_kins` and returns the library's
offset. Checked: the library offset and the previous per-row median agree exactly on a planted
12.34 s offset, `session_time_to_video_time` matches `get_video_time` elementwise, and the
session→video→session round trip is exact. `find_labeled_video` was tested both ways — it returns
the file when the layout exists and raises `FileNotFoundError` otherwise, which the cell catches
and reports as a skip.

`video_alignment.compute_video_session_offset` is the other entry point, computing the same
quantity from the raw acquisition CSV plus the first go-cue time. It is noted in §2 but not used,
since the intermediate tables already carry both bases and the raw CSV is not in
`intermediate_data/`.

Clip cutting stays on `tongue_lickometer_utils.extract_clips_ffmpeg_encode`, which re-encodes and
so lands on the requested frame. `video_clip_utils.extract_clips_ffmpeg_after_reencode` is faster
and supports `filename_stems`, but stream-copies with `-c copy`, which snaps the start to the
nearest preceding keyframe — too coarse for a 1 s clip centered on one event at 500 fps. The
tradeoff is recorded in a comment at the call site.

### `val_03_missed_licks`: new notebook — pose tracking as QC on lickometer misses

Answers [dynamic-foraging-processing#96](https://github.com/AllenNeuralDynamics/dynamic-foraging-processing/issues/96),
"QC request for missed licks". Inverts `val_02`: there the lickometer was the reference and pose
was scored against it; here pose is the instrument auditing the lickometer, and the quantity of
interest is the **pose-only** event — tongue at the spout, no lickometer contact.

Written to read linearly for someone who does not work with this data. 35 cells, 19 code.

- **§3 what the pose data looks like** — an 8 s window of tongue x/y with spout positions, over a
  distance-to-nearer-spout trace with the threshold and lickometer ticks marked.
- **§4 distance at lickometer licks** — minimum tracked tongue-spout distance within ±100 ms of
  every lickometer lick, against a random-time null, plus a CDF annotated with what each candidate
  threshold captures. This is the figure that shows why no single pixel threshold is correct.
  Also reports the fraction of lickometer licks with no tracked tongue at all, which floors the
  method's sensitivity.
- **§5 threshold sweep** — precision and recall vs threshold, the three event counts vs threshold,
  and the two plotted against each other as an explicit operating-point curve.
- **§6 what pose-only events are** — trajectory panels for pose-only events beside matched licks
  for contrast, then labeled-video clips. Clip times convert session time back to video time via
  `VIDEO_OFFSET`, recovered from the per-row difference between `kps_raw_*`'s video-relative
  `time` and `tongue_kins`'s `time_in_session`. (`val_02` §9 cut clips at session times against a
  video-time video, so its clips are offset by that amount.)
- **§7 across all sessions** — the §5 classification over every session in `session_analysis_mlk`,
  reporting per-session rate ranked and colored by tracking quality, rate vs tracked fraction as
  the confound control, and the spread of precision.
- **§8 possible QC metrics**, characterized not prescribed: session-level rate, per-trial flag,
  a high-confidence subset cut at a low percentile of the confirmed-lick distance distribution
  (the answer to the false-positive rate in §5), and a tracking-coverage gate. §9 lists six
  limitations, including that the issue's own session has no pose output.
- **§10** writes every figure's numbers to `FIG_DIR/val_03_summary.json` for building a
  shareable write-up.

Verified: all 19 code cells parse under Python 3.9, no use-before-definition, and every cell was
executed end to end against a three-session stand-in fixture on disk — no errors, no warnings.
Locally the notebook opens clean, printing one skip line per data-dependent cell. **It has not
been run against real data**, so no number in it has been seen yet.

### `val_02_lickometer`: clear the `idxmin` FutureWarning in §8

`tongue_masked[spout_cols].idxmin(axis=1, skipna=True)` ran over every frame, including the
untracked ones where both distance columns are NaN. pandas warns that all-NA rows will raise
`ValueError` in a future version.

It was also mislabelling those frames. `idxmin` returns NaN for an all-NA row, and NaN fails the
`== 'distance_to_left_spout'` test, so the lambda fell through to `'Right'` — every frame below
the confidence threshold was labelled right-spout. `idxmin` now runs only over the rows that
have a distance, and untracked frames are left unlabelled.

Nothing downstream reads `nearest_spout`; only `nearest_spout_distance` is plotted, and that is
unchanged. Checked against the old path: identical on every tracked frame, NaN instead of
`'Right'` on untracked ones.

The one warning left when the notebook runs is a `DeprecationWarning` about Jupyter migrating to
platformdirs, raised from `seaborn`'s import chain and from `tongue_kinematics_utils`, not from
notebook code. Its fix is `JUPYTER_PLATFORM_DIRS=1` in the image, which is `/environment`'s call,
and it would fire from the kernel before any cell runs regardless. Not silenced here — a blanket
warnings filter would hide unrelated deprecations too.

### `val_02_lickometer`: name the counts for what they measure; formatting cleanup

`calculate_metrics(a, b, w)` returns `(matched, unmatched-in-b, unmatched-in-a)`. The notebook
passes pose licks as `a` and lickometer licks as `b`, so the legacy names were the wrong way
round: `fp` counted unmatched *lickometer* events and `fn` unmatched *pose* events, which made
`precision` a property of the lickometer list and `recall` a property of the pose list. Renamed
throughout to say which list each number describes. **No value changes** — verified against the
legacy formulas over 200 randomized inputs through the real library function, max absolute
difference 0.

| was | now | is |
|---|---|---|
| `tp` | `n_matched` | pose licks matched to a lickometer lick within the window |
| `fp` | `n_lickometer_only` | lickometer licks with no pose match |
| `fn` | `n_pose_only` | pose licks with no lickometer match |
| `recall` | `pose_matched_frac` | of the pose licks, fraction matched |
| `false_negative_rate` | `pose_only_frac` | of the pose licks, fraction unmatched |
| `precision` | `lickometer_matched_frac` | of the lickometer licks, fraction matched |
| `false_discovery_rate` | `lickometer_only_frac` | of the lickometer licks, fraction unmatched |
| `f1_score` | `f1_score` | symmetric in the two lists; name was already correct |
| `FP_times` | `lickometer_only_times` | lickometer licks with no pose match |
| `FN_times` | `pose_only_times` | pose licks with no lickometer match |

`n_matched + n_pose_only` is the pose lick count and `n_matched + n_lickometer_only` the
lickometer lick count; both identities are asserted in the verification above. The §3 header
states the convention once; the §8 header records that the `Status` strings in the classified
tables (`False Positive` / `False Negative`) are the library's own and keep their original
spelling. §9's output directory is now `labeled_clips/lickometer_only/`, was `false_positive/`.
Figure titles and axis labels follow the new names.

- **Removed the two missing-image references** in §3 — `threshold_example_image.jpg` and
  `examples_of_problems.jpg` under `/root/capsule/scratch/figures/`, neither present. The two
  headings they illustrated are kept as text.
- **Formatting** — consistent `# ` comment spacing; dead code dropped (`tp_rate`/`fp_rate`/
  `fn_rate`, computed and never used; an unused `import subprocess`; superseded commented-out
  plotting calls); the three near-identical interaction-plot blocks in §5 and the two ILI
  histogram blocks in §6 collapsed into loops over their differing parameter; `.copy()` on the
  FacetGrid slice in §5 to silence a `SettingWithCopyWarning`; f-strings with no placeholders
  turned into plain strings; a NumPy-style docstring on `plot_tongue_trajectory`; interpretation
  cells given consistent `### Interpretation` headers, claims unchanged.

Verified: all 17 code cells parse under Python 3.9, no use-before-definition in execution order,
and every rewritten analysis and figure cell was executed against stand-in data outside the
notebook. Setup and the guarded load cell were run locally.

### `val_02_lickometer`: verification pass on the port
Checked the ported notebook against the legacy source at `5e0bc8e:code/tongue_lickometer.ipynb`.
All 17 code cells parse under Python 3.9; imports, the `ENV` block and the guarded load cell
were executed locally (the load cell takes the `[skip]` branch). No use-before-definition across
cells in execution order. Library paths and signatures confirmed against the installed package:
`detect_licks` resolves to the 4-argument `tongue_lickometer_utils` copy, not the 5-argument
`tongue_kinematics_utils` one.

- Dropped the last mention of `load_keypoints_from_csv`, in a comment in §2 explaining why the
  original's `.insert()` was replaced by an assignment. The remaining comment states the fact:
  `kps_raw_*` already has a video-relative `time` column, overwritten with go-cue-relative
  session time.
- §8 header now records the argument-order behavior: `calculate_metrics_witheventkeys` names
  its parameters `ground_truth, detected_events` but is passed pose events first, so `fn`
  counts unmatched pose events and `fp` unmatched lickometer events. `FP_times` therefore comes
  from the lickometer frame and §9 writes to `false_positive/`. Left as written.

No change to the detection algorithm, the parameter sweep, any figure, or any metric name.

### `val_02_lickometer`: fix `cannot insert time, already exists`
`kps_raw_*.parquet` already carries a `time` column (`integrate_keypoints_with_video_time`
writes it as `Behav_Time - Behav_Time[0]`, alongside `time_raw`), so the original's
`tongue_masked.insert(0, 'time', ...)` collides. That line was correct against
`load_keypoints_from_csv`, which returns only `x`/`y`/`confidence`, and was carried over
verbatim when the data source changed. Now assigns instead, overwriting the video-relative
`time` with the go-cue-relative session time that `all_licks` is on.

### `val_02_lickometer`: original analysis, organized setup and loading
Same analysis as the previous entry's revert — the original algorithm, parameter sweep, figures
and interpretation, unchanged — put back into a sectioned notebook structure.

- **Setup (§1)** — imports on full dotted library paths; `ENV` / `IS_CO` / `SCRATCH` / `DATA` /
  `FIG_DIR` / `SAVE_FIG` block; `SESSION_DIR`, `EXAMPLE_SESSION` and `CONF = 0.8` named at the
  top instead of scattered as literals.
- **Load (§2)** — `find_session_dir` plus the per-session `intermediate_data/` parquets, behind
  an `IS_CO` guard so the notebook opens clean locally. `all_licks` and the spout means are
  computed once here rather than repeated in two analysis cells (they previously depended on
  `nwb` and `keypoint_timebase`, which no longer exist).
- **§3-§9** — the original cells, verbatim. Worked example at 30 px / 0.05 s; the three-way
  sweep over spatial threshold x refractory x coincidence window; F1 heatmaps and interaction
  plots; the refractory FacetGrid; ILI CDFs and histograms; metric curves at 30 px / 0.1 s; the
  event-key classification; distance to nearest spout; `plot_tongue_trajectory`; clip extraction.
  Metric names (`recall`, `precision`, `false_negative_rate`, `false_discovery_rate`,
  `f1_score`) as originally written.
- **Comment-only cells promoted to markdown**, wording unchanged — the parameter-search
  conclusions, the ILI reasoning, the 30 px / 100 ms motivation, and the final-stats note. These
  were code cells containing nothing but comments.
- Hardcoded `/root/capsule` paths in the clip cell now go through `DATA` / `SCRATCH`.

Nothing from the earlier redesign returns: no Implementation B, no tests, no alternative
metrics, no added figures. 32 cells, 17 of them code.

## 2026-09-16

### `val_02_lickometer`: reverted to the original notebook, library translation only
Reverted the whole redesign. The notebook is now the original `tongue_lickometer.ipynb`
algorithm and figures, with two changes and nothing else:

- **Imports** — full dotted library paths (`kinematics.tongue_lickometer_utils`,
  `kinematics.tongue_kinematics_utils`) replacing the bare module names. The runtime
  `pip install` cells are dropped; both packages are Dockerfile-pinned.
- **Data loading** — old cells 3-4 (NWB glob, `parseSessionID`, the always-`False` date filter,
  the raw Lightning-Pose CSV, `trim_kinematics_timebase_to_match`) replaced by one cell reading
  the per-session `intermediate_data/` parquets. `time_in_session` comes from `tongue_kins`;
  the keypoint is now `tongue_tip_center` (the current model's name for `tongue_tip`);
  masking stays at the original `confidence_threshold=0.8`; the `spout_l`/`spout_r` swap is
  preserved.

Every analysis cell after that is the original, verbatim: the 30 px / 0.05 s worked example,
the three-way parameter sweep, the F1 heatmaps and interaction plots, the refractory FacetGrid,
the ILI CDFs and histograms, the metric curves at 30 px / 0.1 s, the event-key classification,
the distance-to-spout column, `plot_tongue_trajectory`, and the video clip extraction.

**Removed entirely** (all of it added 2026-09-16 and reverted the same day): Implementation B
and its unit tests, the scoring-convention self-test, the directional rate wrappers, the
precision-recall surfaces and QC operating points, the confidence-premise measurement, the
event-time offset analysis, the refractory-vs-hysteresis test, the disagreement triage, the
`plotstyle` restyling, the `IS_CO` skip-guards and the section commentary. 37 cells -> 18.

The original's metric names (`recall`, `precision`, `false_negative_rate`,
`false_discovery_rate`, `f1_score`) are restored as written.

## 2026-09-16

### `val_02_lickometer` §3: simplify the loading cell
- **`time_in_session` is now read from `tongue_kins.parquet`** rather than recomputed.
  `kinematics_filter` reindexes onto its input rows, copies extra columns back by position, and
  asserts `result['time'] == df['time']`, so `tongue_kins` and `kps_raw_tongue_tip_center` are
  row-aligned. Correcting the earlier entry, which claimed the filter restricted its output to
  the tracked-frame span — that restriction applies only to the internal interpolation grid.
- **Drops the whole time-base apparatus**: the `nwb_df_trials` read, the `goCue_start_time_raw`
  column-candidate lookup, `t0`, the `raw_timestamps` cross-check and the range-overlap
  assertion. The `goCue_start_time` KeyError is moot — the trials table is no longer read.
- **Drops `REQUIRED_INTERMEDIATES` and the two explicit existence checks.** A missing file now
  raises from `pd.read_parquet` naming the path, which is the same information.
- §3 loading cell: **98 lines → 32**. The §3 markdown loses two paragraphs.
- Positions still come from `kps_raw_*`, not `tongue_kins` — unchanged, and for the unchanged
  reason: `kinematics_filter` interpolates across NaN gaps, contaminating x/y at protrusion
  edges, which is where a contact threshold is crossed. Only the *time* column is taken from
  `tongue_kins`, and that one the filter guarantees.
- Local run and mock smoke test both pass; the mock now writes a row-aligned `tongue_kins`.

## 2026-09-16

### `val_02_lickometer`: fix the `goCue_start_time` KeyError; use `find_session_dir`; drop the §2 self-test
- **Bug fix (first Code Ocean run).** `nwb_df_trials.parquet` has no `goCue_start_time` column.
  `create_df_trials(adjust_time=True)` **drops** every absolute time column and replaces each
  with `<col>_in_session` / `<col>_in_trial`, keeping the unshifted first-go-cue value as
  `goCue_start_time_raw`. The plan's A1 block (`TODO.md`) specified `goCue_start_time`, which
  never existed in that table. Now reads `goCue_start_time_raw`, accepts the pre-`adjust_time`
  name as a fallback, and raises listing the actual columns if neither is present. The value is
  printed so the time base is visible in the run log.
  *Confirms `session_analysis_mlk/<session>/intermediate_data/` exists — the item's first open
  assumption.*
- **`find_session_dir`** (`ephys.tongue_ephys`) replaces the hand-built `SESSION_DIR / session`
  path, matching `ephys_utils.py:348`. It handles the exact-match-then-prefix-glob lookup.
- ~~Considered and rejected: sourcing `time_in_session` from `tongue_kins.parquet`.~~
  **Wrong — corrected in the next entry.** The `[t_min, t_max]` restriction in
  `kinematics_filter` applies to its internal interpolation grid, not to its output; the
  function reindexes back onto the input rows, copies extra columns by position, and asserts
  `result['time'] == df['time']`. `tongue_kins` is row-aligned with `kps_raw_*`.
- **Considered and rejected: `load_intermediate_data`** for the trials/licks reads. It loads five
  tables including `tongue_kins`, `tongue_movs` and `nwb_df_events`, none of which this notebook
  uses — a large read to obtain two small ones.
- **Removed the §2 self-test cell.** The direction is resolved in code: the two wrappers convert
  `tp`/`fp`/`fn` once and nothing downstream reads them. The test asserted what those six lines
  already state, and the library change that would break it (the pending de-duplication) alters
  arity and so fails loudly anyway. The convention statement stays in the §2 markdown, now with
  the original notebook's stored counts as a scale reference for a fresh run
  (recall 0.926 / precision 0.968).
- **Still not covered by any library function**: loading `kps_raw_*.parquet`. `kin_06` has an
  inline `load_kps_raw` and this notebook now has a second ad-hoc reader — a repo-side duplicate
  worth folding into the library alongside the other pending changes.

## 2026-09-16

### `tongue_lickometer.ipynb` → `val_02_lickometer.ipynb`; markdown rewritten
- **Renamed** (`git mv`), with `FIG_DIR` and the references in `REORG.md` and `TODO.md` updated.
  `pixel_error` / `test_session_quality_analysis` deliberately not moved — that is a separate
  repo-wide decision.
- **All 18 markdown cells rewritten to state facts only.** Removed the framing prose: the
  "where this is going" section, the argument that F1 is the wrong objective, the "labelling
  trap" / "the deliverable" / "the QC product" headings, and the read-this-before instructions.
  The header is now one sentence of goal, the two lick definitions, the quantities reported, and
  scope. F1 and the two directional rates are presented as three reported quantities rather than
  as competing objectives — the sweep computes all three at every parameter combination, so both
  questions are answered from the same output.
- Same treatment applied to the print statements and docstrings: verdict blocks in §§3.2, 7, 8
  and 9 now state the outcome and its consequence without commentary.
- No code paths changed. Re-verified after the rewrite: local run (§1, §2, §4.1, §5 unit tests)
  and the synthetic-`intermediate_data/` smoke test of every Code Ocean cell both pass.

## 2026-09-16

### `tongue_lickometer.ipynb`: Implementation B, the six comparison figures, the refractory test
Second half of the `TODO.md` plan. B lives in the notebook, not the library, until it is
validated on real data; `detect_licks` stays as the baseline.

- **`detect_contacts_hysteretic`** — gap-aware hysteretic contact detection, fully vectorized
  (running maxima of the last open/close frame index; no Python loop over frames, ~0.12 s on
  1.8 M frames). Four changes to A, one per structural property: the full time base is kept so
  an untracked gap longer than `max_gap_s` terminates a contact; events are timestamped at
  closest approach rather than first entry; enter and exit use different thresholds with a dead
  band between; and confidence is gated asymmetrically (`conf_assert` to open, `conf_deny` to
  close). Fixed parameters are justified from elsewhere rather than tuned — `max_gap_s = 0.020`
  is the library's own `segment_movements_trimnans(max_dropped_frames=10)` tolerance at 500 Hz,
  `conf_assert = 0.90` is the pipeline's, `conf_deny = 0.60` is a sanity-check value whose
  sensitivity is reported as a line rather than given an axis.
- **Five unit tests for B, run locally on synthetic traces** — closest-approach timing invariant
  across entry thresholds; one event on a noisy protrusion where A emits two; immunity to A's
  re-arming collapse; gap termination on the same trace §4.1 uses for A; and agreement with an
  explicit frame loop over a 20 s noisy trace.
- **Dead-band bounds are measured, not picked.** Lower: `pixel_error.ipynb` gives
  `tongue_tip_center` = 3.67 ± 2.02 px against human labels, so the band must clear ~4-6 px.
  Upper: §3.1 computes this session's jaw→spout distance. The grid spans 5-25 px.
- **Six figures**: (1) detection counts and ILI distributions, A vs B at confidence 0.80/0.90;
  (2) the precision–recall surface with two named QC operating points; (3) event-time offset vs
  threshold; (4) the refractory-vs-hysteresis test; (5) the two disagreement populations with
  distance-to-spout triage; (6) labeled video clips.
- **Two design problems found and fixed while building, both departures from the plan as
  written:**
  - *The overlap window was free during operating-point selection.* It is a **scoring**
    parameter, not a detector parameter — letting it float lets the search buy agreement by
    widening the window until everything matches, flattering whichever detector has worse
    timing. The surface and both operating points are now evaluated at a fixed 100 ms window;
    §8 asks separately whether 100 ms is justified. The full overlap sweep is still computed,
    because §8 needs it.
  - *The flat-in-refractory test was confounded.* The refractory filter also deletes **genuine**
    fast licks, so F1 moves along the refractory axis whenever the refractory period approaches
    the real ILI, whether or not artifacts remain — the test could report "not flat" for a
    reason unrelated to hysteresis. Now the flatness check is restricted to refractory periods
    below the shortest genuine ILI (taken from the lickometer's own distribution, not assumed),
    and the direct measurement — how many events the filter still finds to delete — is reported
    and plotted alongside. Both criteria must pass, and the failure branch names the three
    candidate second sources of double-triggering.
- **§10's triage buckets are now mutually exclusive**, cut at the detector's own two thresholds,
  so each count points at a different explanation: pose blind (dropout), inside the entry
  threshold (pose should have fired), inside the dead band (near-miss), beyond it (the only row
  that is a QC finding on its own).
- Every verdict in §§3.2, 7, 8 and 9 prints both branches and states what a contradicting result
  would mean. Everything the plan asserted about B — the 14-22 ms latency offset, the
  threshold-dependent drift, the flat-in-refractory prediction — came from synthetic traces and
  is labelled as a prediction in the notebook.

**What was executed.** Locally: §1, §2, §4.1's synthetic demonstrations and §5's five unit
tests — all pass. Every Code Ocean-only cell was additionally smoke-tested end to end against
synthetic stand-in `intermediate_data/` parquets, which caught a missing `io` import, an invalid
per-bar `alpha` list, and the two design problems above. **No cell has been run against the real
session**; `data/for_local/` has only the pooled parquet. Two assumptions remain unverified and
are checked at runtime rather than assumed: that
`session_analysis_mlk/<session>/intermediate_data/` exists (the loader raises with the
missing-file list instead of falling back), and that tracking confidence is lowest during
retraction (§3.2 measures it and prints a verdict with a stated consequence for B's change 4).

## 2026-09-16

### `tongue_lickometer.ipynb`: repair (A1/A2/A3) and Implementation A
Implements the first half of the `TODO.md` plan logged earlier today. The notebook now runs;
before this it could not, because every domain import was a bare name for a module that had
moved into the library.

- **Imports (A2)** — full dotted library paths, choosing deliberately between the two modules
  that define the same six names: `detect_licks` / `calculate_metrics` /
  `calculate_metrics_witheventkeys` / `filter_timestamps_refractory` from
  `kinematics.tongue_lickometer_utils`, `mask_keypoint_data` /
  `plot_keypoint_confidence_analysis` from `kinematics.tongue_kinematics_utils`. These are the
  paths that survive the pending library-side de-duplication, so the notebook does not block on
  that PR.
- **Loading (A1)** — re-pointed at the per-session `intermediate_data/` parquets. Deleted the
  old cells 3-4 entirely: the NWB glob with its always-`False` date comparison, `parseSessionID`,
  the hand-rolled `trim_kinematics_timebase_to_match`, the raw Lightning-Pose CSV load and the
  manual time-zeroing. Also drops the dependency on the `matt_test_DLC_LP_results_20240920`
  asset. Positions come from `kps_raw_*.parquet` rather than `tongue_kins.parquet`, because the
  latter is post-`kinematics_filter` and its values are interpolation-contaminated at protrusion
  edges — exactly where a contact threshold is crossed.
- **Verified the time base rather than assuming it.** `create_df_events(adjust_time=True)` sets
  the first go cue to t=0 and keeps the unshifted values in `raw_timestamps`, so
  `time_raw - goCue_start_time[0]` puts tongue frames and `nwb_df_licks['timestamps']` on one
  base with no offset arithmetic anywhere. The loader asserts that relation and the range
  overlap, so an upstream change fails loudly instead of yielding plausible, wrong rates.
- **No fallback when `intermediate_data/` is missing** — the cell raises with the list of files
  it wanted. `kin_05`/`kin_06` assume this path but neither has been run against it, so its
  existence is still unconfirmed.
- **Scoring layer (A3), with directional names.** `score_pose_vs_lickometer` /
  `classify_pose_vs_lickometer` / `sweep_overlap_window` report
  `pose_recall_vs_lickometer` and `pose_precision_vs_lickometer`, never a bare
  `precision`/`recall`. **New §2 self-test** — hand-built events pinning down which output slot
  of `calculate_metrics` is which; it runs locally and confirms that with pose events passed
  first (as every call site does), `fn` holds pose-only events and `fp` holds lickometer-only
  events. This is the mislabelling the old cells 19-20 had backwards. Re-reading the notebook's
  own stored counts under the checked convention: `pose_recall_vs_lickometer` = 0.926,
  `pose_precision_vs_lickometer` = 0.968 (180 pose-only, 435 lickometer-only events).
- **Implementation A ported unchanged** as the baseline, with its three structural properties
  demonstrated on synthetic traces that run locally. One correction to the plan: A's re-arming
  failure is **not** unconditional. It collapses to one event per session precisely when the
  confidence mask is at least as tight as the spatial threshold (measured boundary: at a 30 px
  threshold, masking at 35 px gives the correct 4 events, masking at 30 px gives 1).
- **Checked the tracking-confidence premise** that B's asymmetric gate rests on (§3.2): written
  as a peri-apex confidence measurement with an explicit printed verdict and a stated
  consequence if it fails. Code Ocean only, so still unmeasured.
- Conventions brought in line with `kin_00`/`kin_06`/`eph_09`: runtime `pip install` cells
  removed (both packages are Dockerfile-pinned), `ENV`/`IS_CO`/`FIG_DIR`/`SAVE_FIG` block added,
  `plotstyle` applied, question-first markdown header, `IS_CO` skip-guards throughout.
- Filename left as `tongue_lickometer.ipynb`; the `val_02_spout_contact_detection` rename is a
  repo-wide prefix decision to be taken on its own, and nothing here depends on it.

## 2026-09-16

### Planning: repair and refocus `tongue_lickometer.ipynb` (plan only, no notebook changes)
- Audited `code/tongue_lickometer.ipynb` (21 cells). It does not run: every domain import is a
  bare name for a module promoted into `aind-dynamic-foraging-behavior-video-analysis`.
- **The library's two kinematics modules define the same six functions, and four have drifted.**
  `detect_licks` differs in *signature* (extra `timestamps` arg) and is **225× slower** in
  `tongue_kinematics_utils` (pure-Python row loop: 51.8 s vs 0.2 s per 1.8 M-frame session);
  `calculate_metrics` / `calculate_metrics_witheventkeys` differ in return arity, the extra
  `tn` being computed as counts subtracted from a timestamp. Call sites fail loudly against
  `tongue_kinematics_utils`, not silently. Resolution recorded in the library/repo boundary item.
- Reframed the notebook around the question it actually asks — can pose tracking detect a lick
  *defined as tongue–spout contact* — which no other notebook or library path asks; the
  pipeline's `coverage_pct` route is contact-agnostic and recall-only. Consequence: **F1 is the
  wrong objective** for the stated goal of using pose as QC on the lickometer, since the two QC
  uses want opposite precision/recall asymmetries. Plan replaces the F1 argmax with a
  precision–recall surface and two named operating points.
- Scope settled: **one session**, two detector implementations compared — the current
  threshold+refractory detector as baseline, and a gap-aware hysteretic detector timestamped at
  closest approach. Multi-session deferred as not-yet-well-posed (the threshold is in pixels,
  which are not transferable across sessions).
- Benchmarked both sweep grids (A ~38 s, B ~6 s per session) and prototyped the hysteretic
  detector against three known failure modes of the current one. All B results so far are
  synthetic and flagged as such.
- Added the plan as a `TODO.md` item; updated the `tongue_lickometer.ipynb` entry in `REORG.md`;
  appended the duplication resolution to the boundary item. Three adjacent findings
  (`model_quality.ipynb` misdescribed, `test_session_wrapper.ipynb` misfiled,
  `detect_licks_multiple` orphaned in `tongue_kinematics.ipynb`) recorded as explicitly
  **out of scope** for that item.

### Reorg Phase 2 complete: all five HOLD notebooks ported and archived
- `eph_09` and `kin_07` verified on Code Ocean by the user; `eph_08` had already replicated
  the reference poster figure (r=0.184, p=0.0681, n=99). That cleared the last gates.
- `git mv`'d all five into `code/archive/`: `tongue_latency`,
  `tongue_kinematics_ephys_intertrialmovs`, `spatial_axis_comparison_rt_encoding_update`,
  `tongue_kinematics`, `tongue_kinematics_cueresponse`. `code/` goes from 34 to 29 notebooks.
- Checked first that nothing in `code/` executably depends on any of the five — every
  apparent reference was the library module `tongue_kinematics_utils` (a substring match) or
  a provenance comment.
- Confirmed `spatial_axis_comparison_rt_encoding_update` is fully superseded: `eph_09` covers
  its §1-§4, §6-§9 and §9b; §5's machinery is `spatial_axes.py`; the abs-`T_rt` panel is
  `eph_08` §5; §12's commented registry sketch is answered by eph_09's proper registry use.
- `TODO.md` gate table and `REORG.md` HOLD / execution-plan sections rewritten to record
  completion. This closes the HOLD-port work begun 2026-09-11.

### Docs: record the reference-figure replication
- `TODO.md`: replaced the stale "eph_08 output equivalence … not verified" item (and the
  earlier claim that the target was unreproducible) with a "Replication of the reference
  figure" subsection — where the figure came from, the two root causes (windows, ML fold),
  what was deliberately not matched (the mesh), and why the archived notebook's stored
  outputs and `execution_count` values were the whole case. Superseded the window values in
  the 2026-09-15 `all_counts_df` fix note. (Two further items raised here — eph_09 §8's
  signed `T_rt` and the absence of an anatomical filter outside eph_08/eph_09 — were
  reviewed and dropped 2026-09-16.)
- `REORG.md`: corrected `spatial_axis_comparison_rt_encoding.ipynb`'s ARCHIVE entry — it is
  **not** an "old dup of `_update`" but the notebook that generated the poster figure, and
  the only surviving record of its provenance. Updated both HOLD rows.

### eph_08 / eph_09: fold ML to the positive side (second replication fix)
- After the window fix, `eph_08` produced r=0.19, p=0.0637, n=99 against the reference's
  r=0.184, p=0.0681, n=99 — n exact, r off by ~0.006.
- Cause: the ML fold sign. Both notebooks folded unit coordinates to `-ML`
  (`ccfs[:, ml] = -np.abs(...)`) while the structural axes are *fitted* in `+ML` space
  (`ccf_wf[:, ml] = np.abs(...)`), flipping the ML component of every projection relative to
  the axis it is projected onto. The reference folds to `+ML` ("POSITIVE, matching upstream").
  Isolated locally: `+ML` gives r=0.0130 and `-ML` gives r=0.0230 on the cached table, a
  +0.010 shift matching the observed gap in sign and magnitude.
- Flipped to `np.abs` in `ccf_points_lps_mm` (parameter renamed `fold_left` -> `fold_right`,
  all call sites updated), the mesh centroid, and `eph_09`'s §7 arrow origin.
- Kept the newer `20250418_transformed_remesh_10_ccf25.obj` mesh rather than the reference's
  `new_core_mesh.obj`. Centering is a pure translation along the axis, so this leaves r, p
  and n unchanged and only offsets the plotted x-axis (~0.19 mm vs the reference figure).
  Verified the mesh is entirely `+ML` (0.519-1.311 mm, 0 of 40208 vertices negative), so
  `eph_09`'s §7 contours are unaffected by the fold change.

### eph_08 / eph_09: use the reference run's spike-count windows and z_ccf filter
- Traced the poster figure `rt_response_projection_abs.svg` (2026-05-04 00:34:41) to
  `code/archive/spatial_axis_comparison_rt_encoding.ipynb` cell 42 (`execution_count` 37),
  committed 16 min later in `2f20188`. Confirmed by the SVG's per-panel tick colours, which
  are that notebook's `COLORS` entries for the waveform / MERFISH / retrograde axes, and by
  cell 42's stored output matching the figure's r/p/n exactly.
- **Root cause of the failed replication: the spike-count windows.** Cell 9 of that run
  (`execution_count` 7) builds `all_counts_df` with `count_window_s=(0.0, 0.5)` and
  `baseline_window_s=(-2, 0.0)`. `eph_08`/`eph_09` had `(0.0, 0.2)` / `(-1.0, 0.0)`,
  inherited from a commented-out cfg in `spatial_axis_comparison_rt_encoding_update.ipynb`
  — a file created *after* the figure, in the same commit, whose commented block had already
  been changed. The 500 ms / 2 s windows also match the published analysis.
- Changed both notebooks to `(0.0, 0.5)` / `(-2.0, 0.0)`; both continue to build
  `all_counts_df` in-notebook. Added a markdown note before each counts cell recording the
  provenance and a numeric check (response window should give 50 nominally / 43 FDR
  significant units of 103; 42 / 36 means the old windows are still in effect), plus prints
  of those counts.
- Added the reference's `z_ccf` ∈ [-5.2, -3.5] anatomical filter with its own note. It drops
  exactly one mislocalised unit (`behavior_758017_2025-02-06_11-26-14` unit 85,
  `z_ccf = -2.174`, 2.25 mm from the mesh centroid vs 0.79 mm for every other unit), taking
  the projection from n=100 to the reference's n=99. In `eph_09` it is placed after the axis
  fits and before §8, matching the reference's ordering (axis fit n=100, projections n=99).
- Verified locally against `data/for_local/`: with the old windows the pipeline reproduces
  the current `eph_08` output exactly (r=0.011, p=0.9109, n=100, proj max 2.196,
  |T_rt| max 12.096), and reproduces the reference's mesh centroid to 8 decimals, its
  unit counts, and its waveform axis — isolating the windows as the only remaining
  difference. Rebuilding counts needs spike times, so the final check must run on Code Ocean.

## 2026-09-15 (8)

### `kin_07_value_encoding.ipynb` — two fixes from the first Code Ocean run

- **Fixed a `KeyError: 'max_x_from_jaw_y'` in §5.** `build_trial_tables` selected only
  `KIN_COLS`, so the column §5 derives `max_x_from_jaw_y_rel` / `_distance` from never
  reached `trials_cue`. Added `AUX_KIN_COLS` — carried into both trial tables but
  deliberately excluded from §6's screen grid, since the raw absolute version is a
  near-duplicate of `max_y_from_jaw` and would add a redundant heatmap row.
- **Replaced the RidgeCV "beats null by 2 SD" criterion with a permutation p-value.**
  Found by the new integration test below: on fabricated noise latents, `summarize_screen`
  reported `rpe` as beating its null on an R² of +0.0000 against a null of −0.0024. With
  3 shuffles the null SD is itself noise, so the criterion was meaningless. `ridge_r2_screen`
  now defaults to 20 shuffles and returns `p_perm` = `(1 + #{null >= r2}) / (1 + n_shuffles)`;
  a latent counts as predicted only if R² > 0 **and** `p_perm` < 0.05, starred on the panel.
  §8's checklist item 3 updated to say so — this feeds the notebook's headline conclusion.
- **`run_value_screen` gained a `methods` argument.** §6.3 reads only the Spearman panel but
  was paying for the random forest and both nulls; it now requests `("spearman",)`. Skipped
  panels come back NaN-shaped so the plot/summary helpers still accept the result.
- Added a loud warning when `add_jaw_relative_columns` resolves zero jaw keypoints, instead
  of silently producing all-NaN columns, and guarded §5's Wilcoxon the way `spearman_screen`
  already was.

**New verification.** `verify_pipeline.py` fabricates a `trial_latents` table with the real
schema from the local parquet and runs every stage §3.6 onward — `build_trial_tables`,
`add_jaw_relative_columns`, `per_session_slopes`, `run_value_screen` (all four methods and
spearman-only), `add_previous_trial_rpe`, `plot_value_screen`, `summarize_screen`. It
validates *column availability at each stage*, not any scientific result, and is what would
have caught the `max_x_from_jaw_y` bug before the Code Ocean run. All stages pass; the
synthetic-latent screen test still passes unchanged.

## 2026-09-15 (7)

### `kin_07_value_encoding.ipynb` — new: do behavioural-model latents explain tongue kinematics?

Sixth and last of the HOLD ports. Merges the kinematics-vs-model-latents analysis that
existed in two partly-overlapping single-session copies — `tongue_kinematics.ipynb` cells
111-138 and `tongue_kinematics_cueresponse.ipynb` cells 17-28 — into one pooled notebook.
No `kin_*` or `eph_*` notebook previously used behavioural-model latents against
kinematics (`eph_06` uses them against ephys), so this is a topic the refactored series
did not track at all.

**Status: written, executed locally only to the extent the data allows.** §6.1 (the
kinematic covariance structure) runs on the pooled parquet and has real output; everything
from §3.4 on needs per-session `nwb_df_trials.parquet` and is Code Ocean-only, so it is
written and reasoned through but unexecuted. The notebook was run end-to-end locally to
confirm every gate takes its skip path cleanly (no errors, 23 code cells).

**Dependency check, done before writing anything.** `get_mle_model_fitting` still resolves,
and the fetch is fast enough that pooling was never in question:

- The import path both sources use —
  `aind_analysis_arch_result_access.han_pipeline.get_mle_model_fitting` — is now a
  **deprecated shim** forwarding to `...df_mle_model_fitting.get_mle_model_fitting`. The
  notebook prefers the new path and falls back to the shim, so it survives the shim's
  removal. `environment/Dockerfile` installs the package unpinned, so Code Ocean tracks
  whatever is current — which is the argument for not importing through the shim. No
  Dockerfile change needed (and none made).
- **Coverage, measured over all 44 sessions in ~48 s:** 40 sessions have a
  `QLearning_L2F1_CKfull_softmax` fit; the four sessions of subject **751004**
  (2024-12-20 … 2024-12-23) have no MLE records at all and drop out.
- Latent shapes confirmed: `q_value` and `choice_kernel` are `(2, N+1)`, `choice_prob`
  `(2, N)`, `rpe` `(N,)`.

**Pooled, not single-session.** Both sources run on one session. At ~1 s/session the fetch
is not the cost driver, and pooling is what makes **session** available as a sampling unit
— which is the whole point, given the statistics below. 40 sessions.

### Three statistical problems in the sources, not inherited

- **Pseudo-replication.** Both sources merge trial-level latents onto **movement**-level
  rows (`tongue_with_q = tongue_movements.merge(...)`), so *n* becomes the movement count
  while the predictor only varies per trial. Measured inflation in this dataset: 246,359
  movements against ~14,000 trials. Fixed two ways together — aggregate to one row per
  trial (`trials_cue`, the cue-response movement; `trials_mean`, the per-trial mean over
  all movements), **and** make session the unit of inference (statistic computed within
  session, tested across sessions). The one-cue-response-movement-per-trial assumption is
  checked rather than assumed: 14,138 trials carry one, 9 carry two (0.06%), and the first
  is kept.
- **Multiple comparisons.** §6's grid is 24 kinematics × 11 latents = 264 tests;
  uncorrected, ~13 would clear p < 0.05 with nothing present. Every p is BH-FDR corrected
  across the whole grid (`multipletests(method="fdr_bh")`), matching `encoding_methods.py`
  and `per_unit_stats_registry.py`. Noted in the notebook: a Wilcoxon on ~40 sessions has
  a p-value **floor** (~8e-13 at n=44), so strong and very strong effects report the same
  q — rank by |ρ|, not by q.
- **Correlated features.** Quantified rather than asserted, in §6.1 (which runs): median
  |ρ| among the 276 kinematic pairs is a mild 0.27, but 21 pairs exceed 0.7 and **five
  exceed 0.99**. Within-session z-scored, `max_x` / `max_x_from_jaw` / `max_x_distance` are
  literally the same variable (ρ = 1.000), as are `time_to_endpoint` / `out_duration`;
  `endpoint_y` / `max_y_from_jaw` sit at 0.996. The prose next to the 2×2 figure says
  plainly that RF importance splits credit arbitrarily across such blocks and MI
  double-counts them, and that **only the RidgeCV R² panel is a genuinely predictive
  measure** — it uses all kinematics jointly and is scored on held-out sessions
  (`GroupKFold`, the same discipline `kin_06` §8 uses).

### Other decisions worth recording

- **`TODO.md` was wrong that `attach_model_latents_to_trials` is defined identically in the
  two sources.** They differ in the sign of `q_diff` — `cueresponse` cell 13 computes
  `R_value − L_value`, `tongue_kinematics` cell 115 computes `L_value − R_value` — which
  flips the sign of every correlation involving it. Ported once, as **`R_value − L_value`**,
  so that positive `q_diff` and positive `endpoint_y` in `kin_06`'s jaw-centred frame both
  mean "toward the animal's right". The second difference: `tongue_kinematics` derives
  `q_diff_c` from `animal_response` inside the function while `cueresponse` has that block
  commented out and derives it later from the movement's `event`; the `animal_response`
  version is used, being defined for every responded trial.
- **Restored the alignment assertions both sources commented out.** A length mismatch
  between the latent arrays and the trial table would otherwise shift every latent by an
  unknown offset without raising. Because the upstream API does not document which trials
  it fits, the function checks the fit length against *both* candidates (responded trials
  vs all trials) and records which matched in a `latent_index_mode` column, so a mixture
  across sessions is visible rather than silent.
- **Added two checks of the left/right row convention (§3.5), which neither source makes.**
  Both assume row 0 of each `(2, N)` array is left; a swap would negate `q_diff` and turn
  `chosen_prob` into 1 − `chosen_prob` without erroring. Check 1 compares mean
  `chosen_prob` against the fit's own reported `prediction_accuracy` (under a swap it would
  match 1 − that instead); check 2 asserts mean `q_diff_c` > 0. Both fall out of quantities
  the fit already reports.
- **`q_sum` is new, not ported.** `TODO.md` §3 asks for it and neither source has it. It is
  the natural control for `q_diff`: `q_diff` is about which option is better, `q_sum` about
  how good the environment is overall — the vigour-like quantity a motor effect would most
  plausibly track.
- **§5's four pinned pairs are framed as descriptive, and §6.3 tests them.** The source
  picked those pairs after looking at the data and attached p-values that ignore the
  search. §6.3 re-runs the screen with the two jaw-derived columns appended and reports
  each pinned pair's q and its rank within the full FDR-corrected grid, so "do the pinned
  pairs fall out of the screen" is answered by the notebook rather than by the reader.
- **`rpe_prev` is computed on the complete trial table before the merge**, not after.
  Shifting after a merge that drops trials would make `rpe_prev` the RPE of the previous
  trial *that had a cue-response movement*, which can be several trials back. The sources
  happen to get this right; it is made explicit because the ordering is easy to invert.
  §7 screens both `trials_cue` and `trials_mean`, since "how the animal moves on the next
  trial" includes the preparatory non-lick movements `kin_05` establishes are real.
- **No jaw-reconstruction code duplicated from `kin_06`.** `kin_06` §2.1 carries an
  algebraic fallback because that notebook must run locally. `kin_07` cannot run locally at
  all, so it reads the real `kps_raw_jaw.parquet` keypoint directly (`get_jaw_y`, 6 lines)
  and the ~100-line fallback is deliberately not copied.
- Dropped from the port as redundant or superseded: `tongue_kinematics` cells 119-134
  (one-off `plot_kinematics_vs_q` calls, subsumed by the §6 screen), cells 131-134
  (hexbin/scatter of kinematics against each other, no latents involved — that is `kin_01`
  territory), and `cueresponse` cells 17, 22-24 (a commented-out plot helper and the
  keypoint loading `kin_06` already owns).

### Verification

The model-fit path cannot run here, so the §6 screen machinery was tested **independently
of the real latents**: real kinematics from
`data/for_local/all_tongue_movements_04022026.parquet` (14,039 cue-response trials, 44
sessions) against a *synthetic* latent built as a known linear function of one kinematic
column plus noise, at two noise levels, with a pure-noise negative control. The driver was
chosen to be a hard target — `excursion_angle_deg` sits at ρ = 0.92-0.97 with `endpoint_y`,
`min_y`, `max_y` and `max_y_from_jaw` — so this tests discrimination against near-twins,
not just against unrelated columns. Result: **all four methods ranked the planted driver
first at both noise levels**; the noise control gave driver q = 0.99 and held-out
R² = −0.001; RidgeCV ordered strong (0.80) > weak (0.31) > noise (−0.001). The test
execs the notebook's own cell sources, so it exercises the shipped code rather than a copy.

That run also produced the number quoted in §6's prose: a latent planted on **one**
kinematic column made **17 of 24** columns clear FDR in the Spearman panel. Sixteen were
not findings — which is the correlated-feature caveat, measured.

### Files

- `code/kin_07_value_encoding.ipynb` — new, 40 cells (8 sections).
- `TODO.md`, `REORG.md` — `kin_07` moved out of planned; both HOLD rows updated.

## 2026-09-15 (6)

### `kin_06_lick_geometry_choice.ipynb` — jaw position now read from real keypoints, preferentially

Three follow-ups to the `kin_06` port (previous entry), landed interactively after publishing it.

- **Stopped overclaiming validation of the jaw reconstruction.** The notebook's own §2.1
  prose said its fit residual "confirms the reconstruction" — it doesn't. That residual is
  an internal self-consistency check (how tightly each row's two `max_y_from_jaw ±
  max_y_distance` candidates cluster), not a comparison to the true jaw keypoint, and can't
  catch a systematic offset. Corrected in the notebook (§2.1/§3 prose, docstrings, print
  statements) and in `TODO.md`/`REORG.md`, which repeated the same overclaim.
- **§9's example-session panel now reuses `EXAMPLE_SESSION`** (the same session §3/§4 use,
  and the source `cueresponse` notebook's own session) instead of auto-picking whichever
  session has the most paired trials, so one example recurs through the notebook.
- **Investigated a user-flagged anomaly** in §9's pooled scatter (a few cue-response
  endpoints on the "wrong" side of the midline; the changed-mind marginal shifted
  negative). Traced both to real, non-bug causes: (1) the marginal shift is exactly the
  sign-flip definition applied to an already-known asymmetry — right-lick trials flip side
  25.1% of the time vs left-lick's 10.4%, so changed-mind trials skew toward the
  "flipped-to-right" case (753 of 1,185); (2) a handful of individual right-lick trials
  (10 of 3,003, 0.33%) do cross the fitted midline, concentrated in sessions with unusually
  small right-lick excursion magnitude. That surfaced a bigger, previously unflagged
  finding: **41 of 44 sessions show `|left-lick excursion| > right-lick excursion`** from
  the fitted jaw, by a median of 13 px (up to 57 px) — plausibly real spout geometry (right
  spout closer to the jaw's rest position for most animals), but only checkable against the
  true keypoint, not from the pooled parquet alone.
- **Checked whether a better local jaw estimate existed before reaching for Code Ocean.**
  Neither `startpoint_x/y` nor the movement bounding-box columns (`min_x/y`, `max_x/y`) sit
  at a fixed point — within-session SD 11-39 px, all far noisier than the algebraic
  reconstruction's own ~0.1 px internal residual. Confirms the reconstruction was already
  the best available *local* estimate; the open question was never precision, it was
  whether that recovered constant is the *same* point Code Ocean's `kps_raw['jaw']` calls
  the jaw.
- **New `load_jaw_from_keypoints()` + `get_jaw_positions()`** (§2.1). `get_jaw_positions`
  now tries every session's real `kps_raw_jaw.parquet` mean first and only falls back to
  `estimate_jaw_position()`'s algebraic reconstruction where that file is missing — locally,
  all 44 sessions, since no keypoint data exists in `data/for_local/`. Where both exist, it
  reports the gap between them directly, so the fallback's accuracy is validated
  automatically across every available session the first time this runs on Code Ocean,
  rather than spot-checked on one example the way §3's old cross-check did. `estimate_jaw_
  position()` itself is unchanged — it's now explicitly documented as the fallback, not the
  primary path. Re-executed end-to-end locally: prints "0 of 44 sessions from the real
  keypoint, 44 from the algebraic fallback," all downstream numbers unchanged.

## 2026-09-15 (5)

### New `code/kin_06_lick_geometry_choice.ipynb` — does pre-lick tongue direction predict choice?

Phase 2 of the repo reorg: the fifth of the six HOLD-notebook ports. Source is
`tongue_kinematics_cueresponse.ipynb` cells 19, 49-56, 93-95 plus `tongue_kinematics`
cell 60. `tongue_kinematics_cueresponse.ipynb` now gates on `kin_07` alone.

**35 cells, §1-§9.** Structured so the landmark figures read as the setup (§3-§4) and the
choice decode as the result (§7-§8), per the `TODO.md` outline. Executed end-to-end
locally against `data/for_local/all_tongue_movements_04022026.parquet` (246,359 movements,
44 sessions); §3-§4 print skip messages and are unexecuted.

**Correction to `TODO.md`'s data-availability note: `max_*_from_jaw` is NOT jaw-relative.**
`max_x_from_jaw` / `max_y_from_jaw` are the *absolute* pixel coordinates of the point
farthest from the jaw; the jaw-relative distances are `max_x_distance` / `max_y_distance`
(pooled means ~368 px vs ~25 px). So those columns are **not** pooled-safe as written, and
neither are `endpoint_x/y` — per-session mean `endpoint_y` spans ~80 px across the 44
sessions against a ~51 px within-session SD. Pooling them raw would have smeared the
anatomical frame the whole notebook rests on.

**The jaw origin turns out to be recoverable from the pooled parquet** — no Code Ocean
needed. New `estimate_jaw_position()` (§2.1) solves for each session's jaw keypoint from
the absolute/distance column pairs: `jaw_x = median(max_x_from_jaw - max_x_distance)`
(the tongue protrudes in +x, so the minus branch is correct — within-session SD ~4 px vs
~20 px for the plus branch), and `jaw_y` by a 1-D search over the two per-row candidates
`max_y_from_jaw ± max_y_distance`. Worst-session residual 0.25 px across all 44 sessions —
**but that residual is an internal self-consistency check, not external validation.** It
measures how tightly each row's two candidates cluster around the fitted point; it cannot
detect a systematic offset (e.g. `jaw_y` skewed toward whichever spout draws more excursions).
The real check — comparing against the actual `kps_raw['jaw']` keypoint mean — is written into
§3 but has **not executed**, since no `kps_raw_*.parquet` exists in `data/for_local/`. Treat
the reconstructed `jaw_y` as unverified until that cell runs on Code Ocean.
Everything from §5 on works in the resulting jaw-centered `*_rel` frame. This is what lets
§5-§9 pool at all while §3-§4 stay Code Ocean-only: the **spouts** still need per-session
keypoint means (`kps_raw_*.parquet`); the jaw is the only landmark recoverable without them,
and even that recovery is pending confirmation.

- **§3-§4 (Code Ocean only, unexecuted)** — `plot_standard_lick_landmarks` (source cell 19,
  the only copy in the repo) brought in here and restyled onto `plotstyle`; **not**
  promoted to `plotstyle.py`, which is style-only and has no second consumer. Plus the
  jaw↔spout scale printout (cell 94), a cross-check of the §2.1 reconstruction against the
  true keypoint mean, and cue-response endpoints coloured by lick side over the landmarks
  (cell 93). The source's mirrored spout naming (`spout_l` is the animal's *right* spout —
  the bottom camera flips left/right) is preserved and documented.
- **§5 — lick vs non-lick excursion geometry.** `tongue_kinematics` cell 60 **==**
  `cueresponse` cell 95; **ported once**, here, as `TODO.md` specifies. Pooled and
  jaw-centered, as 2-D density rather than the source's alpha scatter (246k points
  saturate where the source's ~7k did not). With lick 65.3 ± 10.9 px from the jaw vs
  40.8 ± 15.8 px without; per-session paired medians 66.2 vs 39.3 px, Wilcoxon p = 1.1e-13
  (n = 44 sessions).
- **§6 — non-lick endpoints by movement ordinal** (cells 54, 56). The source referenced two
  names (`nonlick`, `licks`) it never defined — leftovers from another notebook;
  reconstructed here as the obvious `has_lick` split.
- **§7 — does pre-lick direction predict choice?** (cells 49, 55). 7,138 trials, 44
  sessions; class balance **57.9% left / 42.1% right** (majority-class accuracy 0.579).
  Last pre-lick excursion angle: median -60.0° before a left lick vs +38.5° before a right
  lick (session-paired Wilcoxon p = 1e-11, n = 44). Binned P(right lick) rises monotonically
  from 0.08 to 0.94 across `endpoint_y_rel`, crossing the base rate within one bin of the
  jaw midline, and 0.09 → 0.88 across `excursion_angle_deg`.
- **§8 — ridge-logistic decode** (cells 44, 47, 48). **The source's evaluation could not be
  reused.** It calls `train_test_split(random_state=42)` on one session's trials; applied
  to pooled data that leaks session identity across the split. Replaced with two
  evaluations, reported side by side because they answer different questions:
  - **`GroupKFold`, session as the group (primary)** — held-out-session AUC
    **0.835 ± 0.100** (SD over 5 folds), pooled out-of-fold AUC 0.836, accuracy 0.808.
    Asks whether *one* geometry→choice mapping generalizes across animals and rigs.
  - **Per-session fits (secondary)** — median AUC **0.943** over the 39 sessions with
    n ≥ 40 and ≥ 10 per class; 97% above 0.5, Wilcoxon p = 7.3e-12. Higher than the shared
    decoder, which is what session-specific camera geometry predicts — the reason both are
    reported.
  - **Shuffled-label null**, labels permuted *within* session over 200 permutations: mean
    0.530, 95th pct 0.545, observed 0.835, p = 0.005 (the permutation resolution floor).
    The null sits above 0.5 because within-session shuffling preserves session base rates,
    which a pooled evaluation can exploit; that offset, not 0.5, is the right reference.
  - **Permutation importance** (on held-out sessions, not held-out trials): `last_angle`
    0.168, `mean_distance` 0.098, `mean_angle` 0.070, `mean_duration` 0.035 ΔAUC; both
    peak-velocity terms and `session_time` ≈ 0. Direction carries the decode, not vigor.
- **§8.4-§8.5 — the block-structure caveat, quantified rather than asserted.** Left/right
  choice in this task is block-driven, so a lick-side decoder may be reading recent choice.
  Measured: **P(stay) = 0.910** and **previous choice alone reaches AUC 0.907** — *better*
  than kinematics. But kinematics still reads AUC 0.815 / 0.772 *within* each
  previous-choice stratum, so it is not simply re-encoding choice history. Not resolved
  here; separating them needs block-aware regressors, which is `kin_07`'s dependency.
- **§9 — pre-lick → cue-response displacement** (cells 50-52). Pre-lick and cue-response
  endpoints land on the same side of the jaw midline in **84.0% ± 2.2%** of trials (SEM,
  session as the sampling unit), with the cue-response lick carrying the tongue 15-23 px
  *further* from the midline (Wilcoxon p < 1e-300 both sides). Per-session
  r(pre-lick y, cue-response y) median 0.776.

Other port decisions:

- **Every grouping is on `(session, trial)`**, not `trial` — trial numbers repeat across
  sessions in the pooled parquet. Same class of bug as the one fixed in `kin_05` §7.
- **Session is the sampling unit for every population claim** — §5's paired excursion
  medians, §7's violin panel and binned curves (binned *within* session on pooled quantile
  edges, then mean ± SEM *across* sessions), §8's grouping, §9's same-side fraction.
- Dropped from the source throughout: hardcoded hex colors, seaborn violin/`palette`
  defaults, `plt.grid(True)`, and the absolute `/root/capsule/scratch/figures` save paths.
  All 8 figures end with `save_fig(..., fig_dir=FIG_DIR, save=SAVE_FIG)`.
- Label joins use merges rather than `pd.MultiIndex.from_frame(...).map(...)`, and §7's
  binning uses integer bin labels rather than Interval categoricals — both to keep pandas
  off its object-hashing path, which emitted a `RuntimeWarning` on the NaN-bearing `trial`
  column. Notebook now executes warning-free.
- `fmt_p()` reports SciPy p-value underflow as `< 1e-300` rather than printing `0`.

Deliberately **not** done: no `git mv` of `tongue_kinematics_cueresponse.ipynb`. Unlike
`eph_07` / `eph_09`, `kin_06` does not clear its source on its own — that notebook is gated
on `kin_06` **and** `kin_07` (the value-encoding port), so it stays in `code/`.

## 2026-09-15 (4)

### New `code/spatial_axes.py` + `eph_09_structural_axes.ipynb`; `eph_08` refactored onto the module

Phase 2 of the repo reorg: the fourth of the six HOLD-notebook ports. Source is
`spatial_axis_comparison_rt_encoding_update.ipynb` cells 13-38, which is now fully
replicated and (pending a Code Ocean run) becomes archivable.

- **New `code/spatial_axes.py` (~700 lines).** Fitting and comparing 3-D spatial *axes* —
  the direction along which a feature varies fastest. `fit_spatial_axis_linear` / `_cca` /
  `_LDA` (scalar / multivariate / categorical features) with bootstrap wrappers,
  `compare_bootstrap_directions` (tangent-plane Wald test), `cone_half_angle`,
  `vectors_to_az_el`, `plot_projected_arrow_with_cone`, `get_regression_CI` and
  `plot_projection_scatter`. Ported from source cells 14, 15, 31 with function bodies
  unchanged. Kept separate from `spatial_encoding.py` deliberately: that module asks
  *where* a statistic is large (CCF maps, permutation tests) and has no axis-fitting
  machinery; this one asks *in which direction* it changes.
- **`eph_08_waveform_axis.ipynb` refactored onto it** — its two private inline copies of
  `fit_spatial_axis_cca` / `bootstrap_spatial_axis_cca` (51 lines) deleted in favor of
  `from spatial_axes import bootstrap_spatial_axis_cca`. Structured as a pure move: no
  other change, because its projection figure is the poster figure
  `rt_response_projection_abs`. **Not verified against real data** — `eph_08` is Code
  Ocean only and skips locally. What *was* verified: the module and the deleted inline
  copies produce bit-identical axes, bootstrap clouds, cone half-angles and downstream
  projections on synthetic waveform-shaped input (same seed, same RNG draw sequence).
- **New `code/eph_09_structural_axes.ipynb` (34 cells).** Asks whether the RT-encoding
  spatial gradient is the *same* gradient as LC's structural ones.
  - Fits the RT-encoding axis (`T_rt`) and its baseline control (`T_rt_bl`) —
    **the step `eph_08` skipped**; `eph_08` projects onto the waveform axis but never
    fits the RT axis, so there was previously nothing to compare against.
  - Three structural axes, each behind its own `HAS_WAVEFORM` / `HAS_MERFISH` /
    `HAS_RETRO` guard so a missing asset drops that axis from every downstream
    comparison rather than failing or being substituted.
  - Pairwise direction comparison (angle, Wald W, chi2 p, bootstrap p) + summary table,
    three-plane arrow-and-cone figure, azimuth-elevation bootstrap scatter, and
    projection scatters of `T_rt` / `T_rt_bl` onto each structural axis.
  - Carries over the source's interpretation guide, extended with the two failure modes
    the summary table hides (small angle + significant p; large angle + wide cone).
  - Source cell 40 (a commented-out registry sketch) dropped. Instead the RT statistics
    are computed through the real machinery — `AnalysisSpec` / `fit_encoding` /
    `PerUnitStatsRegistry`, as `eph_01` does — so `T_rt` is the same quantity
    `eph_01`-`eph_04` report and no third inline copy of `build_rt_encoding_stats` was
    created. Session/unit QC likewise goes through `data_loading` rather than being
    reimplemented inline as `eph_08` does.
  - **One deliberate departure from `eph_01`:** no RT trial window (`trial_query=""`,
    `min_trials=50`), matching the source notebook and `eph_08` so the fitted axes
    describe the same units the poster figure projects. `RT_QUERY` is left in place for
    a sensitivity check.
- **Retrograde LDA sign convention preserved** — an LDA axis sign is arbitrary, so it is
  pinned to the waveform axis as the source does, and the notebook says so explicitly
  (and warns when no waveform axis is available to pin against).
- **`environment/Dockerfile`: added `scanpy==1.10.3`** in its own layer, following the
  `rachel-analysis-utils` precedent. The MERFISH axis cannot run without it, and it was
  absent from the pip block. 1.10.3 is the last scanpy supporting python 3.9 (1.10.4+
  require >=3.10); `scipy==1.13.0` is re-asserted alongside it as a tripwire so a future
  scanpy bump fails the build loudly instead of silently moving numpy/scipy under the
  other pins. **This triggers a Code Ocean image rebuild.**

**Verification status.** `spatial_axes.py` is pure numpy/sklearn math and was tested
locally against synthetic data (30 checks, all passing): `fit_spatial_axis_linear`
recovers a planted gradient to 0.00 deg noise-free and 3.4 deg at heavy noise;
`_cca` and `_LDA` recover planted axes to ~1-4 deg; `compare_bootstrap_directions`
gives 0.00 deg / p=1.0 for identical axes, 0.25 deg / p=0.98 for two samples of the same
axis, and 89.7 deg / p<0.002 for orthogonal ones; `cone_half_angle` widens monotonically
with noise (0.46 -> 2.49 -> 6.43 -> 20.26 deg) and as n falls (5.3 -> 13.2 deg).
`eph_08` and `eph_09` both execute clean locally through their skip paths, but **neither
has been run on Code Ocean**, so no real-data output — including `eph_08`'s poster-figure
equivalence — has been confirmed. See `TODO.md`.

## 2026-09-15 (3)

### Extract shared `fip_*` setup into `code/fip_utils.py` (Pass 1 of 2)

- **New `code/fip_utils.py`.** `fip_00_explore.ipynb`, `fip_01_movement_value_coding.ipynb` and
  `fip_02_ne_only_events.ipynb` each carried their own copy of the same load -> curate ->
  session-setup preamble (283/248/241 non-blank lines, ~490 of them pure duplication). Every bug
  fix this cycle had to be applied 2-3 times by hand; the `regex=False` substring fix alone
  touched 7 call sites. The module follows the existing `plotstyle.py`/`ephys_utils.py`
  convention (flat module in `code/`, bare import, no `sys.path` juggling) and carries the
  loading/curation, session select, `parse_event`/`get_trace`/`build_meta`/`pick_example`,
  trial enrichment, motion-energy-on-the-FIP-clock, signal helpers, and the multi-session
  `process_session` pipeline. Notebook code drops 1657 -> 893 lines (-764).
- **Memory fix is now structural.** `load_curated_sessions` holds the pre-curation `nwb_list_raw`
  and the unused second curated list as function locals, so both are released on return. The
  `del nwb_list_raw, _nwb_list_curated_unused; gc.collect()` incantation is no longer something
  each notebook has to remember.
- **Two switches onto upstream functions** (everything else is a move, not a change):
  - `fu.enrich_trials` calls `rachel_analysis_utils.analysis_utils.enrich_df_trials`, with a
    local two-column reimplementation only as a fallback. This replaces *two* separate
    reimplementations — `fip_00`'s `enrich_streaks` (which never tried upstream) and `fip_01`'s
    `_enrich_streaks_and_rpe_bins_fallback`. The reason `fip_00` avoided upstream ("won't parse
    on Python 3.9, nested-quote f-string at `analysis_utils.py:294`") is stale: that file is 177
    lines and `python3.9 -m py_compile` clean. The fallback keeps `fip_00`'s `ses_idx` grouping,
    which `fip_01`'s bare `.shift(1)` lacked and which multi-session needs so streaks don't run
    across session boundaries.
  - Onset detection consumes the upstream `data_z` column
    (`fu.threshold_onsets(..., already_z=True)`) instead of z-scoring internally, so one
    normalization convention runs throughout. `fu.zscore` switches to `ddof=1` to match
    `enrich_dfs.zscore_fip` exactly — verified equal to
    `scipy.stats.zscore(x, ddof=1, nan_policy="omit")` to 4e-16, and the `ddof` change moves zero
    samples across threshold at n=100k, so onset times are unaffected.
- **`attach_me_to_df_fip` convention reconciled to raw ME.** `fip_00`'s multi-session copy stored
  `me_z` while `fip_01`/`fip_02` stored raw. Raw is correct: `fip_psth_inner_compute` takes a
  `data_column` argument (default `"data"`) and never z-scores internally, so raw-in-`data` plus
  `data_column="data_z"` is the composable form, and the `enrich_dfs` functions z-score `data`
  themselves. Only affects `fip_00`'s `BUILD_NWB_LIST_ME=False` cell, which prints guidance.
- **`fip_00`'s internal duplication resolved** — `build_meta`, `locate_me_assets` and
  `attach_me_to_df_fip` were each defined twice, once in the single-session cells and again in
  the multi-session helpers cell. The multi-session cell keeps only the four functions Pass 2
  will replace (`session_etr_mean`, `aggregate_series`, `collect_region_etr`, `plot_by_subject`)
  and imports the rest by name, leaving the four analysis cells and results table untouched.
- **`fip_01` sheds a dead helper cell** — `zscore`/`threshold_onsets`/`peri_event` became unused
  there when Figure 3 moved to `fip_02`.
- Each notebook's imports cell gains `%load_ext autoreload` / `%autoreload 2`: a session load is
  tens of GB and minutes, so without it every `fip_utils.py` edit would cost a kernel restart
  and a full reload.
- **Upstream curation API has been rewritten — Dockerfile pin needed.** At
  `rachel-analysis-utils` main (`b7b7487`, "CSV-based data curation inputs"),
  `apply_curation_nwb_list` no longer exists; `data_curation_helpers.py` is now
  `load_curation` + `apply_curation_df_fip`, reading CSVs via
  `aind_bwnm_fiber_data_curation_utils` — imported at module top level but declared in no
  packaging metadata (`dependencies = []` at main as well as at the pin), so pip installs
  nothing for it and the import raises `ModuleNotFoundError` — while overwriting
  `df_fip['event']` with target names and dropping `intended_measurement` entirely. `environment/Dockerfile:60` installs `@main`
  unpinned; the cached image still has the old API, so the next rebuild would break the curation
  cell and then `parse_event`/`build_meta`/`pick_example`. Recommended pin
  (`864550d55356ecb4906d05801cdae694bd000fde`) is written up in `code/fip_todo.md` — not applied
  here, since CLAUDE.md puts `/environment` off limits.
- Verification is static only (CO-only data assets): `python3.9 -m py_compile` on the module,
  `nbformat` validate + `nbconvert --to script` + `compile()` + `pyflakes` (no undefined names,
  no shadowed module functions) on all three notebooks. Pass 1 has **not** been run on Code
  Ocean yet.

## 2026-09-15 (2)

### Create `eph_07_bout_encoding.ipynb` — bout helpers consolidated into `ephys_utils.py`
- **Bout helpers ported into `ephys_utils.py`.** `annotate_movement_bouts` (previously the sole
  copy, living only in `tongue_kinematics_ephys_intertrialmovs.ipynb` cell 10) is relocated
  unchanged. The within-trial/ITI classifier — copy-pasted across four near-identical
  `get_session_bout_times` cells in the source, with drifting thresholds (`2.0/2.0/1.0` at cell
  12 vs `1.0/2.0/0.5` at cell 29) — is consolidated into two functions: `classify_bout_times`
  (the shared dt-to-nearest-go-cue logic, generalized to take arbitrary bout onset times) and
  `get_session_bout_times` (wraps it with `annotate_movement_bouts` for the movement-bout
  definition), both with the thresholds as explicit parameters rather than hardcoded. Verified
  locally against `data/for_local/all_tongue_movements_04022026.parquet` (44 sessions, 246,359
  movements → 31,081 bouts; median bout size 5, row-weighted mean 17.9; pinned thresholds
  `GAP_THRESHOLD_S=0.5, GO_RESPONSE_WINDOW_S=2.0, ITI_MIN_POST_CUE_S=2.0,
  ITI_MIN_PRE_NEXT_S=1.0` give 14,368 go-responsive and 9,297 ITI bouts pooled across sessions).
- **`eph_07_bout_encoding.ipynb`** ports the movement-bout-derived within-trial vs ITI ephys
  comparison from `tongue_kinematics_ephys_intertrialmovs.ipynb`, following `TODO.md`'s port
  plan: movement-derived bouts as primary (doesn't inherit the lickometer's blind spot for
  non-lick movements, per `kin_05`'s finding), lick-bout-derived (`licks["bout_start"]`) as a
  lighter-weight robustness check in §9. Consolidated the four near-identical population-PETH
  cells (source 14/15/19/22) into one pass, keeping the session-wide z-scoring normalization
  (source cell 15). Per-unit go-responsive-vs-ITI Δ firing rate comparison (source cells 29–31)
  registered through `encoding_methods.fit_encoding` + `per_unit_stats_registry` (binary `is_iti`
  predictor, OLS) so it composes with `eph_01`–`eph_04` rather than standing alone as a one-off
  Wilcoxon test. Dropped source cell 37 (video-clip extraction — a one-off, and the clip helpers
  are library-owned).
- Reused `eph_00`'s `make_rp_and_events`/`compute_psth`/`smooth_vector`/`plot_psth` raster/PSTH
  path throughout (single-unit example in §5 and the population loop in §6), rather than the
  source's hand-rolled `peth_for_unit` — the population loop still builds a `RasterPlotter` per
  unit × condition, at a coarser 20 ms bin size to keep the loop over hundreds of units cheap
  (matching the source's own reason for that bin-size choice, not a reason to avoid the shared
  path).
- **Only §4 (the bout-helper verification) executed this session** — everything from §5 onward
  needs per-session spike times and intermediate data that exist only on Code Ocean. Written and
  reasoned through, syntax-verified (the notebook was actually executed end-to-end locally; every
  Code-Ocean-only cell took its `ENV == "local"` skip branch without error, which at minimum
  confirms every such cell parses), but not run — none of it should be treated as a finding until
  it runs there.
- **Flag, not acted on:** `CHANGELOG.md` already had a `## 2026-09-15` section (now below,
  unnumbered) placed *after* the `## 2026-09-14 (9)`…`(2)` block instead of above it — out of the
  file's stated newest-first order. Left as found; worth a cleanup pass if noticed independently.
- Not archived this session: `eph_07` is `tongue_kinematics_ephys_intertrialmovs.ipynb`'s sole
  remaining port gate (see `TODO.md`/`REORG.md`), but archiving is a separate step after review.

## 2026-09-14 (9)

### `fip_02_ne_only_events`: add a z-threshold sensitivity sweep
- New closing section: reruns onset detection and all four quantitative NE-DA
  analyses (shuffle control, lag distribution, peak-amplitude correlation, ME
  alignment) across `Z_SWEEP = [1.0, 1.5, 2.0, 2.5, 3.0]`, one four-panel summary
  figure per threshold, to check how much of the main analysis depends on the
  choice of detection threshold. Ends with a small per-threshold summary table
  (onset counts, coincidence rate + p-value, median lag, Pearson r).
- Refactored as `analyze_at_zthresh(z_thresh)` returning a dict, rather than five
  copies of the module-level analysis cells — reuses the existing `threshold_onsets`,
  `peak_in_window`, `peri_event`, and `coincidence_rate` helpers unchanged; only
  `z_thresh` varies across the sweep, `REFRACTORY`/`MIN_RUN`/`WINDOW` stay fixed at
  the notebook's main values. Shuffle count reduced to 500 (from 1000) per sweep
  point since the whole pipeline reruns five times.
- Not executed — same Code-Ocean-only data assets as the rest of the `fip_*` series.
  Validated via `nbformat.validate` read-back and `ast.parse`/`py_compile` on the
  converted script.

## 2026-09-14 (8)

### `fip_02_ne_only_events`: add raw-trace and cross-correlation views ahead of onset analysis
- Two new sections inserted right after the z-scored NE/DA/ME traces are built, **before**
  onset detection — a qualitative continuous-signal look precedes the discrete-event analysis
  that follows it:
  - **NE/DA raw traces over a window** (`TRACE_WINDOW_DUR`, default 10s, plus a
    `plot_ne_da_window(t_start, duration)` helper to scan other parts of the session) — overlay
    the two z-scored traces to get a visual sense of how correlated they look before
    quantifying anything.
  - **NE↔DA cross-correlation**: resample both onto a common 20 Hz grid over their time overlap
    (same recipe `fip_00_explore.ipynb` uses for motion energy × FIP) and run `norm_xcorr`
    (added to the Helpers cell, same function `fip_00` defines). Sign convention deliberately
    set to match the onset-lag distribution further down the notebook (positive = NE leads DA).
- No changes to the onset-detection/classification/quantitative sections below — this is a
  qualitative + continuous-signal complement to the existing analyses, placed to build the
  notebook's narrative forward (raw look → continuous relationship → discrete events →
  event classification → event-level quantification → behavioral comparison).
- Not executed — needs the same Code Ocean-only data assets the rest of the `fip_*` series does.
  Validated via `nbformat` read-back and `ast.parse`/`py_compile` on the converted script.

## 2026-09-14 (7)

### Remove Figure 3 from `fip_01`; new `fip_02_ne_only_events` — NE/DA transient dissociation
- **`fip_01_movement_value_coding.ipynb`**: removed Figure 3 ("NE"-only onsets aligned to
  movement) — it treated every PL-GCaMP ("NE") onset alike, which is now a distinct notebook's
  question. Also removed the now-unused `NE_EVENT` selection and trimmed the title/example-
  signals markdown accordingly. `fip_01` is left with its original two figures (movement per
  RPE bin; z-scored AUC per consecutive R-/R+), both still looped over all example FIP channels.
- **New `code/fip_02_ne_only_events.ipynb`**: which NE (PL-GCaMP) transients happen *without* a
  concurrent DA (NAc dLight) transient ("NE-only") versus with one ("NE+DA"), and does movement
  (motion energy) look different around the two kinds of NE event. Classification: independent
  `threshold_onsets()` on NE and DA (same parameters used throughout this notebook family), an
  NE onset counts as NE+DA if a DA onset falls within ±0.5 s of it, otherwise NE-only — reuses
  the existing onset-detection machinery symmetrically rather than a separate DA-magnitude rule.
  Four analyses quantify the relationship beyond that binary split: DA z-score peak distribution
  around every NE onset (with `z_thresh` marked, to show whether the split is a real dichotomy
  or a continuum); a circular-shift shuffle control for the coincidence rate (empirical p-value
  against each signal's own baseline event rate); lag distribution for coincident pairs (does DA
  lead/lag NE); and NE-vs-DA peak-amplitude correlation (Pearson + Spearman) for coincident
  pairs. A QC figure (example NE-only vs. NE+DA traces) sits before those. Main figure: ME
  aligned to each onset group, mean ± SEM overlaid.
  - Only needs continuous-time `data_z` (via `aind_dynamic_foraging_data_utils.enrich_dfs.
    zscore_fip`, same as `fip_01`) — deliberately skips `fip_01`'s per-trial
    `enrich_fip_in_df_trials`/`remove_tonic_df_fip` pipeline, since this analysis is onset-based,
    not per-trial. Setup cells (data load, curation + memory fix, session select, `pick_example`,
    motion-energy alignment) copied from `fip_01`, same as `fip_01` copied from `fip_00` — now a
    3rd notebook duplicating this setup; `fip_todo.md` updated to flag the shared-module
    extraction as overdue.
- Not executed — needs the same Code Ocean-only data assets the rest of the `fip_*` series does.
  Validated via `nbformat` read-back and `ast.parse`/`py_compile` on both notebooks; confirmed
  no leftover `NE_EVENT`/Figure-3 references remain in `fip_01`.

## 2026-09-14 (6)

### Create `fip_01_movement_value_coding.ipynb` — movement × RPE/value coding
- New notebook, built on the example session `fip_00_explore.ipynb` loads (`SESSION_IDX=0`,
  subject 808054). Extends the analysis used for the FIP-only phasic/tonic-DA poster figure
  (baseline AUC by consecutive-reward streak, outcome traces by RPE bin) to motion energy (ME)
  and to the "NE" channel (this dataset's curation has no nLight sensor; PL-GCaMP stands in for
  NE per project convention). Three figures: (1) session-averaged movement per RPE bin, via
  `aind_dynamic_foraging_basic_analysis.plot.plot_fip.plot_fip_psth_compare_alignments` on an
  ME pseudo-channel, aligned to choice and split by `RPE-binned3` — same function/window/color
  convention as the reference pipeline's `PAC_2026.ipynb` recipe; (2) z-scored AUC per
  consecutive R-/R+, via `aind_dynamic_foraging_data_utils.enrich_dfs.enrich_fip_in_df_trials`
  + `remove_tonic_df_fip` (Rachel's actual baseline/tonic-normalization functions — not a
  reimplementation), paired with `num_reward_past` shifted by one trial (the exact pairing
  convention traced from `power_analysis.ipynb`/`foraging_summary_plots.py::plot_baseline_corr`,
  easy to get backwards); (3) "NE"-only onsets aligned to movement — no analog in Rachel's
  pipeline (she never analyzed motion energy), reuses `fip_00_explore.ipynb`'s own
  `threshold_onsets`/`peri_event` machinery restricted to the PL-GCaMP channel.
- Traced the recipe through `rachel-analysis-utils`, `aind-dynamic-foraging-basic-analysis`,
  `aind-dynamic-foraging-data-utils`, and (for plotting conventions only, not a dependency)
  `AllenNeuralDynamics/DA_phasic_tonic`. Full trace, function-by-function, and a dedicated
  review of deviations from Rachel's actual pipeline (what was fixed vs. inherent since ME was
  never part of her analysis) are in the implementation plan for this notebook.
- Incidental finding while tracing this: `rachel_analysis_utils.analysis_utils`'s
  Python-3.9-incompatible nested-quote f-string (cited in `TODO.md`'s Python-3.11-upgrade
  section) appears fixed upstream — a fresh clone of `main` compiles cleanly under
  `python3.9 -m py_compile`. Not yet verified on Code Ocean; logged in the new `fip_todo.md`
  (see below) rather than acted on.
- **New file `fip_todo.md`**: a short to-do list scoped to the `fip_*` series, separate from
  `TODO.md`/`REORG.md`'s `kin_*`/`eph_*` port-plan tracking. Seeded with the `fip_utils.py`
  extraction (this notebook currently duplicates `fip_00_explore.ipynb`'s setup cells rather
  than sharing a module), the `analysis_utils` Python-3.9 re-verification above, and the
  "anticipatory movement during CS+Delay" figure that was requested alongside these three but
  deferred (no literal CS+/delay epoch exists in this dynamic-foraging task).
- Not executed — needs the same Code Ocean-only data assets `fip_00_explore.ipynb` does.
  Validated via `nbformat` read-back and `ast.parse`/`py_compile` on the converted script only.

## 2026-09-14 (5)

### Create `kin_05_nonlick_movements.ipynb` (Phase 2 port, item 2/6)
- New notebook: do the lickometer and video-derived movement streams describe the same
  events, and what are the movements that aren't licks? Framed as a definitional
  question, not a QC filter — lickometer agreement, confidence, and duration are not
  valid noise criteria (that's `kin_00`'s job). §3 three-way correspondence tally
  (licks w/o movements, movements w/ >1 lick, movements w/o licks), §4 licks without
  movements, §5 movements with multiple licks, §6 kinematic profile of non-lick
  movements (extends `kin_01` §5 to `duration`/`total_distance`, not a duplicate of its
  `out_peak_velocity`/`out_duration`), §7 per-trial lick vs. non-lick structure, §8
  preparatory timing (prevalence of non-lick movements before the cue-response lick +
  donut of trials by pre-lick movement count). §9 (illustrative single-trial/raster
  figures) already landed in `kin_02` §11 last session — not re-ported.
- **Correction to the port plan: §3 needed a partial Code-Ocean-only split, not just
  §4.** `TODO.md` labeled §3 "pooled and locally testable" with only §4 flagged
  Code-Ocean-only. Checked directly against the source (`tongue_kinematics` cell 35):
  part (a), "licks without movement," computes
  `nwb.df_licks['nearest_movement_id'].isna().sum()` — a per-session column, confirmed
  absent from all 49 columns of `all_tongue_movements_04022026.parquet`. Parts (b) and
  (c) use `tongue_movements['lick_count']`/`['has_lick']`, both pooled. Split §3
  accordingly: (b)/(c) compute and print locally (verified: 8,585/151,404 = 5.67%
  movements with >1 lick; 94,955/246,359 = 38.54% movements without licks); (a) moved
  under the existing §4 Code-Ocean guard (written, unexecuted, with the expected
  `nwb_df_licks.parquet` schema documented).
- **Second plan gap, same category:** `TODO.md`'s §5 spec ("cells 43, 44 ... pooled")
  is only true of cell 43 (the `lick_count > 1` tally, already covered by §3b — not
  re-run). Cell 44, the multi-lick example-trace figure, needs per-frame `tongue_segmented`
  and per-session `nwb.df_licks` — Code-Ocean-only, same as §4. Given the tally is
  already the pooled result and the per-session example is a qualitative aside on an
  already-rare event (~0.03–32% by session, median ~2.9%), didn't port it as a second
  CO-only guarded block; ported a pooled `lick_count` distribution + per-session rate
  instead, which is the actual population-level finding cell 44 can't provide from a
  single session.
- **Bug fix in the port, not present in the source:** the source's per-trial structure
  (cells 64-68) grouped by `trial` alone, correct only because that notebook runs on one
  session. `trial` numbers repeat across sessions in the pooled parquet, so §7 groups by
  `(session, trial)` instead — silent cross-session pooling would have inflated the
  per-trial movement counts.
- §8 uses the pooled `movement_before_cue_response` column directly rather than
  reconstructing it from `nearest_movement_id` (what the source did) — the reconstruction
  needs the per-session lick table and is unnecessary since the flag is already pooled.
- Verified end-to-end locally against `data/for_local/all_tongue_movements_04022026.parquet`
  (246,359 movements, 44 sessions) via `jupyter nbconvert --execute`; 0 errors, 6 figures
  rendered. Only §4 (licks without movements) is unexecuted, Code-Ocean-only.
- `tongue_kinematics.ipynb` archiving now gates on `kin_07` alone (`kin_05` gate met).

## 2026-09-14 (4)

### `fip_00_explore`: drop the `video_alignment`-branch workaround, use `read_video_csv`
- **Cleanup, no behavior change on the current dataset.** `aind-dynamic-foraging-behavior-
  video-analysis`'s `video_alignment` module (previously only on a `video_alignment` branch)
  is now merged to `main`, and the Dockerfile already installs `@main` (`environment/
  Dockerfile:48`). Section 8b's import cell no longer needs to git-fetch/checkout the
  `video_alignment` branch inside the editable install at `/src` — replaced with a plain
  `import ... as va`, falling back to a pip install from `@main` only for a from-scratch env.
- **Use the package's own CSV reader.** `video_alignment` now ships `read_video_csv` (auto-
  detects the Old/flat headerless camera CSV vs. the New/AIND headered layout, which names the
  behavior-time column `ReferenceTime` instead of `Behav_Time`) plus the `DEFAULT_COLUMNS` /
  `TIME_COLUMN_ALIASES` constants. `motion_energy_to_session` now calls `va.read_video_csv`
  and resolves the behavior-time column from `va.TIME_COLUMN_ALIASES` instead of hand-rolling
  `pd.read_csv(..., header=None, names=CAM_COLUMNS)` with a hardcoded `cam["Behav_Time"]`
  lookup — so it no longer silently mis-reads a New/AIND-layout CSV as headerless data.
- Verified `video_alignment.py`'s public function signatures (`compute_video_session_offset`,
  `get_first_frame_behavior_time`, `behavior_time_to_video_time`, `video_time_to_session_time`)
  are unchanged from what the notebook already called. Not executed locally (needs Code Ocean
  data assets); validated via `nbformat` read-back and `ast.parse` on the converted script.

## 2026-09-14 (3)

### `kin_02_latency` §11: fix raster rendering artifact and illegible legends
- **Rendering bug.** Both §11 raster figures (movement type, movement ordinal) showed
  spurious horizontal gaps — bands of trials with no visible ticks. Root cause: at the
  notebook's default `figure.dpi` (110, from `plotstyle.apply_style()`), a 6×6 in raster
  with ~570 trial rows renders at ~649×649 px, under 1.2 px/trial; matplotlib's
  anti-aliasing drops some trial rows unevenly at that density. Confirmed directly —
  extracted the actual embedded PNG bytes from the executed notebook, reproduced the
  identical banding at 649×649 px, and confirmed it disappears entirely by ~1180×1180 px
  (dpi 200). Fixed by passing `dpi=220` explicitly to `plt.subplots()` in both raster
  cells (scoped to just those two cells, not a `plotstyle.py`-wide change — the other
  figures in this notebook aren't dense enough to need it).
- **Illegible legend.** Both raster legends sat directly over dense scatter data with no
  background (`plotstyle`'s global `legend.frameon=False` convention), making them
  unreadable. Added `frameon=True, facecolor="white", edgecolor="none", framealpha=0.9`
  to both legend calls — a scoped exception to the frameless convention for these two
  data-dense figures specifically.
- Re-executed end-to-end; both figures confirmed banding-free with readable legends.

## 2026-09-14 (2)

### `kin_02_latency`: fix §3–§7 ordinal filter; add §11 single-session illustration
- **Correctness fix.** §3's filter never restricted to `movement_number_in_trial ==
  cue_response_movement_number` — since `cue_response_movement_number` is a trial-level
  constant, grouping by k pooled in every movement from a k-labeled trial, not just the k-th
  one. Only ~11% of the rows plotted in §4 (and consumed by §5–§7) were actually the
  cue-response movement (verified: 6,958 / 57,925 at k=1). Split §3 into `movements_valid`
  (all movements in a trial with a valid k — what §8's Δt estimate needs) and `df` (only the
  cue-response movement itself, one row per trial — what §4–§7 use); re-pointed §8's `lat_df`
  at `movements_valid`. Re-executed end-to-end: §4–§7's numbers changed substantively (e.g.
  k=1 log-normality n: 57,925 → 6,958; medians now cleanly spaced ~0.13–0.66 s across k=1–4),
  §8–§10 were unaffected since they already carried their own independent restriction.
- **New: §11, single-session illustration.** Ported the example-trial and raster/histogram
  figures from `tongue_latency.ipynb` cells 5, 8, 9, 14 (one example session,
  `behavior_716325_2024-05-31_10-31-14` — the session the source notebook itself used):
  a trial raster colored by movement type (cue-response lick / other lick / non-lick), a
  raster colored by movement ordinal (viridis, cue-response movement outlined), and a
  colored-histogram panel (lick vs. 1st/2nd-move latency, and lick latency by k reusing §8's
  `k_colors` so the same k means the same color throughout the notebook). The single-trial
  tongue y-position trace (source cell 5) needs per-frame `tongue_kins.parquet`, not in the
  pooled parquet — written with the `ENV`/`kin_00`-style guard but Code Ocean only, unexecuted.
  Checked `kin_00`/`kin_01`/`kin_03` first for duplicates: none (`kin_00`'s rasters are
  unrelated QC/spatial-radius figures; `kin_01`/`kin_03`'s "raster" hits were the
  `rasterized=True` matplotlib flag, not raster plots).
  - This content was previously slated for `kin_05_nonlick_movements` (not yet built);
    reassigned here since it fit naturally as `kin_02`'s closing illustration and the user
    asked for it directly. Added a `coerce_bool` helper (`tongue_latency` cells 6/8) since
    `cue_response` is object-dtype with `True`/`False`/`None` in the pooled parquet.
  - **Consequence:** `tongue_latency.ipynb`'s entire audited unreplicated-content list (RT +
    IMI decomposition, single-trial example, both rasters) is now ported. Its archive gate no
    longer includes `kin_05` — it has no remaining port gate. Not archived this session (out
    of scope); `TODO.md`/`REORG.md` updated to reflect this so a future session (or the user)
    can `git mv` it directly.
- Updated `TODO.md` (item body, overview table, archive-gate table) and `REORG.md` (HOLD table,
  `kin_02` KEEP note, planned-additions table) to match.

## 2026-09-14

### `kin_02_latency`: RT + IMI decomposition (Phase 2 port, item 1 of 6)
- Appended §8–§10 to `kin_02_latency.ipynb`, porting the "nice story" left behind in
  `tongue_latency.ipynb` (cells 15, 17, 18, 26): reaction time modeled as a first-movement
  latency plus a sequence of inter-movement intervals, RT ≈ RT₁ + (k−1)·Δt.
  - §8 estimates Δt as the median within-trial inter-movement interval, then de-shifts
    `lick_latency` by `(k−1)·Δt` per cue-response movement ordinal k and shows the
    distributions partially collapse onto k=1 (hist + KDE overlay).
  - §9 runs KS tests of each de-shifted k against de-shifted k=1.
  - §10 checks whether the spread of `lick_latency` grows with k (bootstrap 95% CI on SD),
    then the cross-session population version (grand mean ± SEM by k, session as the
    sampling unit).
  - Carried over the source notebook's caveat as closing markdown: the residual mismatch at
    k=1/k=2 is attributed to further covert preparatory movements, stated as an open question
    that `kin_05_nonlick_movements` (not yet built) is meant to test.
- Made the `lick_latency` (conditioned on `cue_response_movement_number`) vs
  `movement_latency_from_go` (what §4–§7 already plot) distinction explicit in prose, per
  `TODO.md`'s note — these are different quantities on different event streams.
- Flagged and fixed a latent issue in the source: `tongue_latency` cell 17's "raw vs aligned SD"
  comparison compares a quantity to itself (shifting a group by its own constant offset cannot
  change that group's SD) — kept both columns in the results table for continuity but dropped
  the redundant duplicate line from the plot and added an explanatory note.
- Fully local-testable; executed end-to-end against
  `data/for_local/all_tongue_movements_04022026.parquet` (44 sessions) with no new dependencies.
  Δt ≈ 0.172 s; KS tests reject full collapse at k=2/3/4 (p ≪ 0.001), consistent with the
  carried-over caveat.
- Updated `TODO.md` (item marked done, archive-gate table) and `REORG.md` (moved the entry out
  of "Planned additions" into the `kin_02_latency` KEEP note, updated the HOLD table and
  execution-plan checklist). `tongue_latency.ipynb` archiving still waits on
  `kin_05_nonlick_movements`.

## 2026-09-15

### Reorg planning refinements
- Dropped the planned `bout_utils.py`. `annotate_movement_bouts` and the within-trial/ITI
  classifier now fold into the existing `ephys_utils.py` — which already holds behavior-derived
  features that serve ephys alignment (`build_trial_features` takes movs/licks/trials and touches
  no spikes), so bout segmentation is the same category. `eph_07` already imports from
  `ephys_utils`, and a module with one consumer isn't worth the file. `spatial_axes.py` remains
  the only new module planned. Rationale recorded in `TODO.md`'s `eph_07` item.
- Added a `TODO.md` item: **define the boundary between the library and this repo's `code/`
  modules.** Both sides carry "kinematics utils" and "ephys utils" with no stated rule, which
  causes: duplicate definitions inside the library (`tongue_lickometer_utils` and
  `tongue_kinematics_utils` share six identically-named functions); no home rule for plotting
  (the library ships ~10 plot functions that predate and ignore `plotstyle.py`, so every port
  restyles by hand); undocumented layering between `tongue_ephys.py` and `ephys_utils.py`; and
  an undeclared cross-boundary contract on `tongue_quality_stats.json`. Item proposes criteria
  to agree and record in `CLAUDE.md`, and should be batched with the outbound-metrics
  consolidation since both need a library PR + pin bump.

## 2026-09-11

### Repo reorganization — Phase 2 planning (HOLD notebook port plan)
- Audited all five HOLD notebooks cell-by-cell (`tongue_latency`, `tongue_kinematics`,
  `tongue_kinematics_cueresponse`, `tongue_kinematics_ephys_intertrialmovs`,
  `spatial_axis_comparison_rt_encoding_update`) against the current `kin_*`/`eph_*` series to
  determine what is genuinely unreplicated.
- Found the leftover content clusters into five scientific questions that cut *across* notebooks
  rather than mapping one-notebook-to-one-port; rewrote the plan around question-oriented target
  notebooks: `kin_02` §8–§10 (RT + IMI decomposition), `kin_05_nonlick_movements`,
  `kin_06_lick_geometry_choice`, `kin_07_value_encoding`, `eph_07_bout_encoding`,
  `eph_09_structural_axes`, plus modules `bout_utils.py` and `spatial_axes.py`.
- Two findings that changed the previous plan: (1) kinematics × behavioral-model latents
  (Q values, RPE) is a topic no `kin_*`/`eph_*` notebook covers, present in *two* HOLD notebooks,
  so it gates two archivals; (2) `tongue_kinematics_cueresponse` is a choice-prediction analysis,
  not only "spatial geometry". Also confirmed `eph_08` never fits the RT spatial axis itself, and
  that `spatial_encoding.py` has no axis-fitting machinery.
- Recorded known cross-notebook duplication (port-once cases), content already covered by
  `tongue_lickometer.ipynb` (do not port), orphan code needing a home
  (`annotate_movement_bouts` — verified absent from the library on all three branches;
  `plot_standard_lick_landmarks`), pooled-parquet column availability (drives local vs Code
  Ocean-only sections), a recommended work order, and per-notebook archiving gates.
- Rewrote `TODO.md` (overview section + six work items) and updated `REORG.md` (planned
  additions, audited HOLD table, execution plan). No code changed.

### Repo reorganization — Phase 1 (archive superseded notebooks)
- Reviewed every notebook/script in `code/` against the refactored `eph_*`/`kin_*`/`fip_*` series
  and shared modules; recorded the full classification in `REORG.md`.
- Created `code/archive/` (+ `code/archive/reference/`) and `git mv`'d 15 files there (renames,
  history preserved): superseded pipelines/notebooks (`rt_ols_registry_pipeline`,
  `registry_usage_example.py`, `umap`, `tongue_kinematics_ephys`, `tongue_kinematics_ephys_figures`,
  `spatial_axis_comparison_rt_encoding` old dup), library-promoted/dev scratch
  (`old_functions_tongue_kinematics`, `cue_response_lick_processing_example`,
  `tongue_segmentation_test`, `batch_clips`, `create_labeled_clip`, `example`,
  `extract_tongue_kinematics`, `event_timeline`), and a collaborator reference notebook
  (`F_ephys_behavior_action&outcome` → `archive/reference/`).
- Tagged `wild-prereorg` as a restore point before moving anything.
- Kept in place: active analysis + shared modules, data-generation/pipeline infra, model-quality
  evaluation notebooks, and 5 notebooks with not-yet-replicated content held for porting.
- `TODO.md`: logged the outstanding ports (RT+IMI latency story, ITI bout ephys, MERFISH/retrograde
  spatial axes, lick↔movement correspondence, cue-response geometry) and the outbound-metrics
  library consolidation.

## 2026-09-07

### Repo housekeeping
- Added `TODO.md` for deferred work. First entry: upgrading the Code Ocean environment off
  Python 3.9, which is the shared root cause of the `--ignore-requires-python` layer in the
  Dockerfile, the un-importable `rachel_analysis_utils.analysis_utils` (and the local
  `enrich_streaks` reimplementation that works around it), and the repo-wide 3.9 syntax rule.
- `.gitignore`: ignore `*.code-workspace`. VS Code multi-root workspace files point at
  machine-specific paths (e.g. `../.venv/src/...`) and are not portable to Code Ocean.

### Upstream: `video_alignment` merged to main
- `aind-dynamic-foraging-behavior-video-analysis` merged the `video_alignment` branch to `main`
  (PR #2). The module is now on `main`, which `environment/Dockerfile` already tracks.
- **Follow-up, not yet done:** rebuild the Code Ocean environment, then delete the runtime
  `git fetch`/`git checkout` bootstrap in `fip_00_explore.ipynb` section 8b — it exists only
  because `main` previously lacked `video_alignment.py`, and becomes a no-op after the rebuild.
  Worth adding `fastparquet` to the Dockerfile pip block at the same time, to retire the other
  runtime `pip install` bootstrap in the imports section.

## 2026-06-30

### fip_00_explore.ipynb — multi-session comparison
- Added a "Multi-session comparison" section that reruns the single-session pipeline over all
  curated sessions and pools results with session as the sampling unit (mean ± SEM), grouped
  by region × subject. The single-session cells are unchanged and still serve as a detailed view.
- New helpers: `process_session` (per-session enrich + ME load + onsets), `build_meta`,
  `locate_me_assets`, `attach_me_to_df_fip` (injects motion energy as a `df_fip` pseudo-channel
  `event="ME"` so the upstream `plot_fip` PSTH machinery can treat it like a FIP channel), plus
  cross-session aggregation helpers (`session_etr_mean`, `aggregate_series`, `iter_region_signals`,
  `collect_region_etr`, `plot_by_subject`, `window_mean`, `streak_go_cues`).
- Four cross-session analyses: (1) ETR of FIP from ME onsets, (2) ETR of ME from FIP transients,
  (3) within-trial (0–2 s) vs ITI (2–4 s) relative to go cue, (4) peri-go-cue responses binned by
  consecutive rewards/failures via `rachel_analysis_utils.analysis_utils.enrich_df_trials`
  (`num_reward_past`). Scalar summaries collected into an in-memory `df_results`.
- `peri_event` gained an optional `censor_times` passthrough (additive) so streak/ITI go-cue
  subsets are censored against the full go-cue set.
- Sessions missing ME/video assets are skipped and logged, not fatal.
- 3.9 fix: dropped the `rachel_analysis_utils.analysis_utils` import (that module has a
  nested-quote f-string at line 294 that doesn't parse on Python 3.9, the CO env). Reimplemented
  the only piece we use — `num_reward_past` — as a local 3.9-safe `enrich_streaks` helper
  (verified to match the package's definition exactly).

## 2026-06-29

### fip_00_explore.ipynb
- Added example-signal analyses (`134bdcc`): pick one NAc DA (dLight), PL (GCaMP), and
  NAc ACh (rAch) series via curated `intended_measurement`; full-session + 60 s traces,
  peri-go-cue averages, z-scored motion energy, FIP↔ME onset alignment, ME×FIP xcorr.
- Refactored into 4 phases (`e195cc0`): imports → data loading → data processing → data viz
  (42→37 cells). Removed old single-FIBER plots + FIBER/VARIANT scaffolding; consolidated
  helpers; excluded `pearsonR` series (signal-signal correlations, not photometry); curation
  set to `..._firstpass` (has `correct_mapping`; `secondpass` does not).
- Onset detection made causal: dropped the centered `uniform_filter1d` smoothing (acausal,
  biased onsets early). `threshold_onsets` now uses a sustained-crossing rule (`min_run`
  consecutive samples above threshold; onset time = true first crossing). `me_z` is raw
  z-scored ME (no pre-smoothing); the xcorr runs on raw z-scored traces with NaN-safe
  interpolation only.
- Motion energy: pad a leading 0 so ME is 1-to-1 with video frames. `aind-motion-energy`
  emits a consecutive-frame difference (N frames → N−1 values, no value for frame 0); the
  pad is gated on the ME metadata (`n_me_frames` vs `n_frames_decoded`) so it auto-disables
  once the library pads upstream. Length-mismatch warning now fires only on genuine anomalies.
- Simplified helpers: assert (don't sort) that `df_fip` timestamps are time-ordered per
  event after session-pick, so `get_trace` no longer re-sorts; merged
  `peri_event`/`peri_event_series` into one array-based
  `peri_event(t, y, event_times, censor=...)` (FIP traces pass `*get_trace(df_fip, ev)`).

### eph_00_single_unit_inspection.ipynb
- Import fix (`9f4b4ec`): `load_intermediate_data` / `find_session_dir` now come from
  `aind_dynamic_foraging_behavior_video_analysis.ephys.tongue_ephys`, not `data_loading`
  (where they don't exist — the old import raised ImportError).

### Other
- Started this CHANGELOG; CLAUDE.md Git-workflow section now points at it.
- Updated CLAUDE.md fip_00 description.
- Diagnosed bad curation JSON: `DA_NE_4channel_datacuration_secondpass.json` is malformed
  (line 4) and lacks `correct_mapping`; use `firstpass`.
