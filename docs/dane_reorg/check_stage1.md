# Independent check, stage 1 (signals overview)

Checker run 2026-12-11 on `remote/dane-consolidation`. Nothing in the entry points or the results document was changed.
Verdict at the end. Scratch reruns are in `/root/capsule/scratch/dane/reorg_check/` (`s1/`, `open_points/`).

## 1. Rules

- No analysis file imports another analysis file (checked `signals_overview.py`, `signals_overview_supp.py`, and the whole
  `analysis/` folder for `from analysis`, comment lines ignored). The old modules do import each other; that is the old code and is unchanged.
- `git diff --stat origin/remote/dane-movement -- code/dane` lists only added files. The six upstream-owned files and every old
  module in `analysis/` and `fig/` are not in the diff.
- `Settings` (frozen dataclass) and `LEGACY` exist in `signals_overview.py`. The supporting file calls its class `SuppSettings`
  (not `Settings`) and its `LEGACY` is the same as the defaults. Minor.
- `run` returns a dict with a `counts` table in both files. `main` writes `settings.json` in both. A usage block sits above
  `__main__` in both (lines 1751 and 1121). `fig/fig_signals_overview.py` is 11 lines.
- `plot_*(tables, ax=None)` functions exist for every figure (10 in the main file, 7 in the supporting file).

## 2. Reproducibility

Ran `python -m analysis.signals_overview --out-dir ...reorg_check/s1 --n-jobs 2` and `signals_overview_supp.main(n_jobs=2)`
with default settings, into a clean folder.

- Main: 45 CSV/parquet tables, all equal to the builder's, largest difference 0.0. `settings.json` identical.
- Supporting: 31 tables, all equal, largest difference 0.0.
- Spot check of PNGs (example session, task traces, me_value): byte-identical.
- Run time at 2 workers under load: main about 15 min, supporting about 15 min.

## 3. Equivalence claim

Ran `docs/dane_reorg/equiv_signals_overview.py --default-from <builder folder>` on the existing caches (the cold run takes longer
than 45 min: it reads every session again). It finished in 245 s and wrote CSVs byte-identical to the committed ones
(`git status` clean).

- 100 rows, 99 pass, 1 fails. Matches the results document.
- The failing row is M-16 `latencies` column `peak`, 2.13e-07, old CSV. The explanation (the old CSV prints float32 to 7 digits)
  holds: the in-memory rows (same function, no CSV) are 0.0 for all three columns, and the other two columns of the CSV row are
  1e-16. Judged: holds.
- The seven rows between 1e-16 and 2.2e-16 are summation order. Holds.
- Old default vs new default table: all 14 rows agree with `equiv_signals_overview_defaults.csv` (values, mice n). Two p
  values are written "1e-4" in the document where the CSV has 6.1e-05 (DA go cue rewarded old and new). Minor.

## 4. Numbers in the document

Checked against `headline.csv`, `counts.csv`, `supp/counts.csv`, `supp/cue_*.csv`. About 130 numbers.

- Headline table (section 2): all 18 cells with SEM, p and mice match.
- Section 3 table (four kinds): all 12 means, SEM, p and mice match.
- Sections 4, 5, 6, 7: all match (1.05 ± 0.06, 54,550 / 61,535, the four r and r minus null, side camera, clock).
- Section 5 CV numbers (-0.05 to -0.06; +0.02 to +0.11; 14-15/15) match.
- Section 8: 25 numbers match (ME ratio 2.3 / 72% / 64%, onset 80%, rho -0.48, half-max 16/22/65/85 ms, rho +0.11/-0.12/+0.02,
  +0.04 p 0.10, +0.39/+0.41, 0.64 z / 6,129, 0.29 z / 679, lat terciles 0 ms p 0.63).
- n table: steps subtract correctly. 134,512 - 1,161 - 1,094 = 132,257. 117,111 - 1,026 = 116,085 = 54,550 + 61,535.
  125,439 = 115,123 + 8,328 + 1,988. 55 - 4 = 51 sites = 10 + 24 + 2 + 15.
- Mismatches:
  1. Section 9 / n table last row: the Rachel check compares 15,764 trials per signal (figure title, sum of `trials` in
     `supp/rachel_etr_compare.csv` / 2), the n table says 15,624. The difference (140) is the extra-water trials: the ETR check
     uses all responded trials (`signals_overview_supp.py` line 692), the by-outcome traces exclude them (line 707). Both numbers
     are right for what they count; the document gives only one.
  2. Section 8, "NE ... no response ~0.9 z at 0.17 s": the median over mice of the per-mouse peak is 1.02 z at 0.165 s
     (`cue_latencies.csv`); 0.9 is the peak of the mouse-mean trace in the figure. Consistent with the figure, not with the table
     the other numbers come from. Say which.
  3. Section 9 header table cell "Rachel check ... 36 | 3 | 15,624" see 1.

## 5. Figures (17 PNGs read)

All 17 render and are readable. Convention check (DA blue, NE vermillion, ME dark grey):
- DA, NE and ME keep their colours in `fig_task_traces`, `fig_movement_types`, `fig_me_onsets`, `fig_cue_zoom`, `fig_cue_timing`,
  `fig_task_traces_rpe` (title colours), `fig_example_session`.
- ME is pink and the log RT measure dark grey / orange in `fig_me_value`, `fig_me_value_cv`, `fig_side_camera` (lower row).
  Minor: not the ME colour used elsewhere in the same document.
- `fig_clock` right panel uses blue for the bottom camera and orange for the side camera: these are the DA and NE colours. Minor.
- `fig_cue_zoom`: legends sit on the traces in the right column (rows 1, 3, 4); text is partly covered. Minor.
- `fig_cue_timing` right panel: legend over the traces. Minor.
- `fig_rachel_check`: title says 15764 trials, document says 15,624 (see 4.1).
- `fig_side_camera`: large empty band between the top and bottom rows. Cosmetic.
- Legend n matches the panel signal in every figure that has one (DA 15, NE 9, ME 15; side camera 14).

## 6. Wording

- Section 8, "the trial-to-trial NE-step link is carried by movement before the cue, not by the size of the evoked movement":
  the step and the pre-cue ME are strongly anti-correlated (rho -0.48), so the two partial links cannot be separated
  by these rho values. Among still-before-cue trials the step link is +0.04, p = 0.10 with 9 mice: weak evidence, not absence.
  Reword as "consistent with" and give n.
- Section 8, "NE does not follow the ME onset's timing (half-max difference 0 ms, p = 0.63)": 9 mice, 50 ms samples, a median
  of 0 ms. A non-significant result, not evidence of equal timing. Add "no difference detected, n = 9".
- Timing paragraph: "half-rise times hold to about 10 ms"; the table in `filter_timing.csv` gives -15 to +12 ms. Say "within 15 ms".
- Section 2 "NE ... decays more slowly after a reward" and "outcome then changes DA most": fine, the alternative is given.
- Section 3 "NE follows movement in general; DA follows task licking, and especially reward": the alternative (movement amount
  differs between kinds) is given, but the DA "no-lick" response of +0.09 z is tested only against zero. Fine.
- Section 5 "when the chosen side's value is high, the mouse moves more before the cue": the alternative is stated. Fine.
- Every result section has an "else" line except section 7 (clock) and section 9 (Rachel check); both are validations. Fine.

## 7. Open points from the old M-2 module (script: `docs/dane_reorg/check_stage1_open_points.py`)

Reuses the entry point's loaders and event definition (site rule, 40 ms refractory, 258 sessions, 122,650 instructed bouts).
The script reproduces the headline means exactly under the default baseline (DA 2.092 / 0.413, NE 1.114 / 0.772, ME 1.493 / 0.807).
Tables: `/root/capsule/scratch/dane/reorg_check/open_points/open_points_*.csv`.

**(a) The baseline holds the go cue.**
- 44,344 of 122,650 instructed bouts (36.2%) start 0.2-1 s after the cue, so the -1 to -0.2 s window contains the cue.
- 43,478 of 115,123 kept trials (37.8%) have such a bout. The claimed 38% is right (of kept trials; of bouts it is 36%).
- Baseline taken from -1 to -0.2 s before the go cue instead (the two non-instructed kinds are untouched by construction):

| Response (mean over mice) | DA rewarded | DA unrewarded | NE rewarded | NE unrewarded | ME rewarded | ME unrewarded |
|---|---|---|---|---|---|---|
| bout baseline (document) | 2.09 | 0.41 | 1.11 | 0.77 | 1.49 | 0.81 |
| pre-cue baseline | 2.16 | 0.46 | 1.18 | 0.84 | 1.56 | 0.88 |
| change | +0.06 | +0.05 | +0.06 | +0.07 | +0.07 | +0.07 |

  n mice 15 / 15 / 9 / 9 / 15 / 15, same p values, same mice positive (DA unrewarded 14/15). Rewarded minus unrewarded changes by
  +0.02 (DA), -0.01 (NE), +0.00 (ME). So the baseline artefact lowers the two instructed responses by about 0.05-0.07
  (3% for DA rewarded, 12% for DA unrewarded) and moves no sign, p or contrast. Not blocking.
- Alternative reading: with the cue-baseline the window still contains pre-cue drift (arousal before the cue). Both baselines are
  approximations.

**(b) Auto-water trials in the instructed split.**
- 1,077 of 122,650 instructed bouts (0.9%) are on auto-water trials (`extra_reward > 0`).
- They are not all "unrewarded": 601 have `earned_reward` true and sit in "rewarded", 476 in "unrewarded". The document says
  only that they count as unrewarded. Fix the sentence.
- Removing them: DA rewarded 2.092 -> 2.053, DA unrewarded 0.413 -> 0.393, NE 1.114 -> 1.108 and 0.772 -> 0.769, ME 1.493 -> 1.489
  and 0.807 -> 0.802. Largest change -0.04. No sign, p or mice count changes (DA unrewarded p 1.8e-4 -> 3.1e-4).
- Both changes together: changes of +0.02 to +0.07 relative to the document values.

## Findings (sorted)

Blocking: none.

Should fix:
1. `docs/dane_results/stage1_signals_overview.md`, n table last row (line 43) and section 9 (line 183): Rachel check trial n is
   15,624 in the document, 15,764 in the figure and the compared data; state both and why (140 extra-water trials).
2. Same file, "Choices I made", old-code point on M-2 (line 285): auto-water bouts are split by `earned_reward`; 601 of the
   1,077 are counted rewarded, not unrewarded. Add the sizes from point 7 (effects below 0.07 z, no sign change).
3. Same file, section 8 description paragraph (lines 175-177): the "carried by movement before the cue" and "NE does not follow the
   onset timing" sentences claim more than rho +0.04 (p 0.10) and a 0 ms difference (p 0.63, 9 mice) show.

Minor:
4. Same file, line 166, NE no-response peak 0.9 z vs 1.02 z in the per-mouse table; name the statistic.
5. Same file, line 157, filter-timing paragraph: "about 10 ms" vs -15 to +12 ms.
6. Same file, line 227, old/new table: two p values written 1e-4, tables say 6e-5.
7. `analysis/signals_overview_supp.py` line 117: `SuppSettings`, not `Settings`; `LEGACY` identical to default.
8. Figure colours: ME pink in `fig_me_value*`, `fig_side_camera`; blue/orange as camera colours in `fig_clock`; legends over the
   traces in `fig_cue_zoom` and `fig_cue_timing`.

## Verdict

Stage 1 passes. Tables reproduce exactly (76 tables, difference 0.0), the equivalence file is what the script writes and the 99/100
claim is right, and every number I checked matches except one trial count that is stated differently in text and figure. The two open
points from the old module are real but small (at most 0.07 z, no sign or p changes). Fix the three wording items and the Rachel n
before the document is relied on.
