# Handoff: DA/NE results reorganization (2026-12-13)

For the next Claude session on this repo. Read `CLAUDE.md` first (working style: Matt decides, small steps,
figures shown, n at every filter, "Choices I made"), then `docs/dane_movement_plan.md` ("Reorganization status").

## Where things stand

- **Branch:** `remote/dane-consolidation` (pushed, head `b8d6ffa`). The six-stage reorganization is complete:
  every stage built, independently checked, fix rounds merged, cross-stage consistency check and a final editing
  round merged. It is **not yet merged into `remote/dane-movement`**; do that only when Matt says so
  (`git merge --no-ff`).
- **Results:** `docs/dane_results/README.md` (summary page) and `stage1_…` to `stage6_….md`, figures in
  `docs/dane_results/figures/stageN/`. Checks: `docs/dane_reorg/check_stage*.md`, `check_cross_stage.md`;
  equivalence with the old modules: `docs/dane_reorg/equiv_*.py` / `.csv`.
- **Code:** six entry points in `code/dane/analysis/` (`signals_overview`, `signal_relations`, `encoding_model`,
  `outcome_coding` (+ `_supp`, holds M-11), `trial_coupling`, `precue_state` (+ `_supp`; old module is
  `precue_state_m12.py`)), each with a frozen `Settings`, `run()` → tidy tables, `plot_*`. Outputs in
  `scratch/dane/reorg/<name>/`. Python `/opt/conda/bin/python`, run from `code/dane`.

## Things Matt can open

- Results, offline copy (HTML + PDF, all figures embedded): claude.ai artifact
  https://claude.ai/artifact/VRPnYfQfiPBBkjNUufyVkQ ; files in `scratch/dane/reorg/offline/`.
- Presentation (33 slides, Slides artifact): https://claude.ai/artifact/R2PVfpSHr9LUcd3QGRvqfa ;
  slide sources, figure script (`deck_figures.py`) and the new example figures in `scratch/dane/deck/`.
  Not previewed in a browser (none in the container); layout was sized by arithmetic, so check for overflow.
- Older port-review page: https://claude.ai/artifact/U4gvaUVW5bhjj3dNgN5ENi (not updated with the six stages).

## Open items (none started)

1. Merge `remote/dane-consolidation` into `remote/dane-movement` when Matt approves.
2. Deferred by Matt (2026-12-12): R-7 retirement (old modules to `analysis/legacy`, `fig/legacy`; a dry-run
   import rewrite touched 94 files) and deleting the merged `remote/dane-c-*` branches (16 on origin; delete only
   Claude-created ones, after review).
3. Minor: stage 1 `fig_filter_timing.png` draws its simulation in blue `#0072b2`, close to DA's colour; a docstring in
   `signals_overview_supp.py` still says half-rise within "about 10 ms" (docs say 15 ms).
4. Deck: possible backup slides (M-11 decoding, stage 2 coherence/effectors, sensitivity figures) if Matt wants them.

## Constraints that bit before

- Never `git commit -a`: `.codeocean/datasets.json` is modified locally and `.claude/` holds agent worktrees.
- Don't touch `/environment`, `.codeocean/`, or the upstream-owned files listed in `code/dane/README.md`.
- Push only `remote/dane-movement` and `remote/dane-*`; no force-push or rebase; check merge conflicts before
  committing.
- Results numbers to quote carefully: DA's post − tail RPE slope is positive on **unrewarded** trials only
  (+0.17, 13/15; rewarded −0.14, n.s.); stage 3 residual r (0.008, samples) and stage 5 r ≈ 0.1 (trial sizes)
  are different measures.
