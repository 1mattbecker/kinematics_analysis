# Paper panels → stored tables → code (review scope for the stages)

From the figure scripts' docstrings and the writers of each table (2026-12-17, `remote/dane-r-review`).
Tables live under `scratch/dane/reorg/<stage>/` unless named otherwise.

| Fig | Panels | Tables read | Code that computes them | Review path |
|---|---|---|---|---|
| 1 | a–d: example traces, event-type traces (task / ITI), one response per mouse | `signals_overview/{example_*, context_traces, context_values}` | stage 1 `analysis/signals_overview.py` | stage 1 |
| 2 | a–d: example, cross-correlation, coherence, zero-lag r (whole session, outside bouts) | `signal_relations/{example_traces, xcorr_curves, coherence_curves, corr_animals, corr_summary}` | stage 2 `analysis/signal_relations.py` (+ `shared/coupling.py`) | stage 2 |
| 3 | a–c, e: example, variance parts, between-trial kernel, fit sets | `encoding_model/{example, variance_*, kernel_shapes, fitset_mouse, kernel_fit_sets}` | stage 3 `analysis/encoding_model.py` | stage 3 |
| 3 | d: recorded vs predicted go-cue traces | `paper_panels/fig3d/traces` | `fig/paper_2026_12/panel_3d.py` (kernel from `shared/movement_kernel`) | panel script |
| 4 | a: go-cue traces by Q | computed in the figure from `precue_state/s5_rows` + `m9/cache/records.pkl` | **`fig/wip_2026_12_14/fig_tail_deck.psth_by_q`** (WIP module) | WIP + stage 6 |
| 4 | b: outcome-aligned DA, NE, licks, ME to 12 s | `paper_panels/fig4b/traces` | `panel_4b.py` | panel script |
| 4 | c–f: level vs time since outcome, one session, fitted traces, streaks | `precue_state/{tail_raw_bins, impulse_kernels, s5_rows, streak_obs_vs_pred_per_mouse}` | stage 6 `analysis/precue_state.py` (+ `shared/impulse_basis.py`); d repeats `fig_tail_deck.t4` | stage 6 |
| 5 | a–b: level by Q, recorded vs predicted; by time since reward × Q | computed in the figure from `fig_tail_deck.rows()` (`precue_state/s5_rows`) | **`fig/wip_2026_12_14/fig_tail_deck`** aggregation, repeated in `fig5.py` | WIP + stage 6 |
| 5 | c: reward trace with ME onsets / licks added | `precue_state/ev_kernels_per_mouse` | stage 6 | stage 6 |
| 5 | d: Q slope with six covariate sets | `tail_deck/movement_control_mouse.csv` + `precue_state/supp_tail/t1_variant_mouse.csv` | **`fig/wip_2026_12_14/tail_movement_control.py`** (WIP, outside the stages) + stage 6 supp T1 | WIP + stage 6 supp |
| 6 | b: NE by RPE group; c: licks, ME by RPE group; d: NE recorded / predicted / remainder | `rpe_rachel/{traces, precue}`, `paper_panels/fig6c`, `fig6d` | stage 4 supp `rachel_psth` (`analysis/outcome_coding_supp.py`); `panel_6c.py`, `panel_6d.py` | stage 4 supp + panels |
| 6 | e–f: RPE slope per mouse under controls; slope by time | `outcome_coding/{window_mouse, kernel_fits, match_slopes, methods_summary, lag_summary}` | stage 4 `analysis/outcome_coding.py` (+ `shared/trial_model`, `matching`, `movement_kernel`) | stage 4 |
| 7 | a–b: DA by RPE group, raw and baselined | `rpe_rachel/traces` | stage 4 supp | stage 4 supp |
| 7 | c: pre-cue level vs prediction by RPE group | `paper_panels/fig7c/summary.csv` | `panel_7c.py` | panel script |
| 7 | d: RPE slope post / post − prediction / change | `precue_state/{s5_tc_mouse, s5_tc_summary}` | stage 6 section 5 | stage 6 |
| 7 | e: omission floor | `paper_panels/floor/summary_tail_quintiles.csv` | `panel_floor.py` | panel script |
| S | laterality, Su comparison, switch | `paper_panels/{laterality, su_compare, switch}/` | `panel_laterality.py`, `panel_su_compare.py`, `panel_switch.py` (rows from `shared/switch.py`) | panel scripts |

Not in any figure: stage 5 `trial_coupling` (DA–NE trial coupling) and `iso_control` (A-1). Stage 5 is
reviewed only if a statement in the text rests on it.

Notes for the review:
- Figs 4a, 5a–b and 5d depend on `fig/wip_2026_12_14/` code that is not part of a stage (I-2 moved the WIP
  analyses into stage 6 supp, but these figures still call the WIP module, and 5d's "deck" columns come from
  `tail_movement_control.py`).
- Figs 3a, 4a and 4d read `m9/cache/records.pkl` directly (no cache key check; ledger F-3).
- Fig 1's NE n (9 mice) is the ME-session site rule (ledger P-2).
