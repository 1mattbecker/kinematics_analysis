# Draft plan: moving the 2026-12-14 work into the stage layout

_Draft, 2026-12-14, for review. Not started. Rules it follows: `code/dane/README.md` ("Rules for an entry point")
and `UPSTREAM_CLAUDE.md`._

## Problems with the current layout

1. **Analysis inside `fig/`.** `tail_movement_control.py`, `rpe_rachel_psth.py`, `rpe_psth.py` and parts of
   `fig_tail_deck.py` (`psth_by_q`, `variance_table`, `t0_post_outcome`) compute results; `fig/` files should only
   call an entry point's `main` or redraw stored outputs.
2. **Figure scripts import analysis files.** `rpe_rachel_psth` and `rpe_psth` import `analysis.outcome_coding`;
   `fig_tail_howto` imports `analysis.precue_state.tent`.
3. **No `Settings`, no counts tables, no `settings.json`.** Choices (windows, guards, bins, example-session rule)
   are module constants or arguments.
4. **No manifest or number check** for either deck, unlike `docs/dane_results/figures/deck_2026-12/`.
5. **Outputs only in `scratch/`.** Neither deck's figures are in the repo.

## Proposed moves

| Piece | Destination | Section kind | Notes |
|---|---|---|---|
| `tail_movement_control` (Q slope with movement covariates, with and without the tail) | `analysis/precue_state_supp.py`, new section "movement covariates and the value slope" | primary for the deck's movement conclusion; supporting for stage 6 | Covariate set and the previous-trial rule go in `Settings`; counts table (325,208 → 311,928 site-trials) |
| `psth_by_q` (go-cue DA/NE by Q tercile, no baseline) | `analysis/precue_state_supp.py`, section "pre-cue level by value, traces" | supporting | Guard after the previous outcome (3 s) and tercile rule in `Settings` |
| `variance_table` (R² of Q, tail, both; Q after tail) | same file, section "tail vs value: variance" | supporting | State in-sample, free gain |
| `t0_post_outcome` (lick rate and ME after the outcome) | `analysis/signals_overview.py` (stage 1) or its supp | supporting | Stage 1 already owns outcome-aligned ME; check for overlap before adding |
| `fig_tail_summary` numbers (two-exponential fit to the mean kernel; stacking; tail spread) | `analysis/precue_state_supp.py`, section "what the tail is" | supporting | Read the phasic peaks from stored outputs instead of `CUE_PEAK` / `REWARD_PEAK` |
| `t4`, `t4b`, `example_session`, `fig_tail_howto` | `plot_*` functions in `precue_state_supp.py` | — | Need the record cache; replace `analysis.precue_state.tent` import by moving `tent` to `shared/` (it is generic) |
| `t1`, `t2`, `t3`, `t5`–`t10` (re-plots of stored stage 6 tables) | `plot_*` functions in stage 6, or a deck pass | — | No new numbers |
| `rpe_rachel_psth` (Rachel's recipe: six fixed RPE bins, pre-cue subtraction) | `analysis/outcome_coding_supp.py`, section "Rachel's PSTH recipe" | supporting (cross-reference with co-authors) | Equivalence check against `psth_by_subject_and_group` on the 3-channel mice, as for other ports |
| `rpe_psth` (stage 4 PSTHs by within-outcome RPE thirds; go-cue traces minus the ITI movement kernel) | `analysis/outcome_coding_supp.py`, section "PSTHs by RPE third" | supporting | The kernel part uses `shared/movement_kernel.py` already |
| `fig_rpe_mock` m1–m4 | a deck pass (below) | — | Fix m3's rewarded-trial annotation first |
| `fig_deck_rpe.py` | delete | — | Superseded |

## Deck passes

Following `fig/fig_deck_2026_12.py`:

- `fig/fig_deck_tail.py` → `docs/dane_results/figures/deck_tail_2026-12/` (PNG 300 dpi + SVG, `MANIFEST.md`:
  slide → file → function → caption, `numbers_check.csv`).
- `fig/fig_deck_rpe_section.py` → `docs/dane_results/figures/deck_rpe_2026-12/`, same contents; or slides added to
  `deck_2026-12` if the mock replaces main-deck slides 18–22.

Each calls the stage module's `plot_*` on stored outputs and only restyles.

## Documents

- `docs/dane_results/stage6_precue_state.md`: new sections for the movement control of the value slope, the go-cue
  PSTH by Q, variance (Q vs tail) and "what the tail is"; each with n at every filter, an alternative explanation
  and "Choices I made".
- `docs/dane_results/stage4_outcome_coding.md`: Rachel's recipe cross-reference; DA's rewarded response by
  expectation (same peak, possibly slower decay 0.5–1.5 s; weak, n.s. per lag in §5).
- `docs/dane_results/README.md`: one line per new section.

## Order

1. Move `tent` to `shared/`; add the stage 6 supp sections with `Settings` and counts; rerun stage 6 supp and
   check the deck numbers reproduce (the values in `README.md` here).
2. Add the stage 4 supp sections; equivalence check for Rachel's recipe.
3. Deck passes with manifests.
4. Documents.
5. Delete this folder once every figure is produced from the new places.

## Open questions for Matt

- Does `t0_post_outcome` belong in stage 1 or stage 6?
- Keep the RPE mock as its own deck folder, or fold it into `deck_2026-12`?
- Richer movement covariates for the value slope (ME as a lagged kernel rather than its pre-cue level)?
