# Independent check, stage 5 (trial coupling)

Checker run 2026-12-11/12 on `remote/dane-consolidation`, including the later commit 9c91671 ("Answer in brief" added to the results document).
Nothing in the entry point or the document was changed. Reruns are in `/root/capsule/scratch/dane/reorg_check/s5/`.
Check scripts: `check_compare_folders.py`, `check_s5_numbers.py`, `check_s5_decomposition.py`, `check_s5_windows.py`.

## Rules

- `trial_coupling.py` imports only `shared/*` and external libraries; no other analysis file.
- Frozen `Settings` (line 174), `LEGACY_M7`, `LEGACY_FIP15`, `LEGACY_FIP15_STEP2` and a `LEGACY` dict, `run` (1069), `plot_*(tables, ax=None)`, `main` writes `settings.json`, usage block above `__main__`. `fig/fig_trial_coupling.py` is 9 lines.
- `table_dir`/`me_root` handling as stage 2: `me_root` is accepted and not read (documented).
- Old modules and the six upstream-owned files are untouched (diff against `origin/remote/dane-movement`: only `README.md` and the append-only `shared/task_model.py` are modified). The output folder is nested twice (`trial_coupling/trial_coupling/`), a known issue (`main` joins `out_dir` and `name`).

## Reproducibility

Default settings, 1 worker, clean folder: 202 s. 52 tables (CSV and parquet) compared, all identical, largest difference 0.0. 11 PNGs byte-identical, `settings.json` equal. The PNGs in `docs/dane_results/figures/stage5/` are byte-identical to the builder's.

## Equivalence

Re-ran `equiv_trial_coupling.py` (359 s, 4 workers, no `EQUIV_CACHE`, so the old modules run live). The CSV is byte-identical to the committed one: 210 of 210 columns pass, largest difference 2.1e-14 (the bootstrap share removed).

- The script runs the old `rpe_coding` section 3 to 5 table path, `task_coupling` and `task_coupling_timing` live and compares each numeric column on its keys, with row and NaN placement.
- Limit: it tests the LEGACY settings against the old code. The quantities the new document leans on (triple and the four-term split, identical trials in every set, ME two terms, post_adj, six windows incl. 0.33-1 s with the new row rule, bootstrap shares at the new default) have no old counterpart. I tested the split independently (below); the rest follows from the engine that the equivalence does cover.
- The compare step caches old results in `equiv/cache` only when `EQUIV_CACHE` is set; the committed run is live as stated.

## Numbers

About 200 numbers compared. Section 1 to 6 tables, the counts table, the old-vs-new table (spot checks of 12 rows against `equiv_trial_coupling_defaults.csv`) and the "Answer in brief" match except:

| Where | Stated | Table |
|---|---|---|
| Section 1, change r, unrewarded, share of sessions > 0 | 64 % | 63 % (65 of 104) |
| Section 4, 0.33-1.5 s rewarded, no covariate | 0.133 | 0.132 |
| "Answer in brief" 1 | "r ≈ 0.1, in every window" | heading says every window; the text says five of six; data_A rewarded is 0.046 (p .037 over mice) and 0.5-2 s unrewarded 0.069. Pick one. |
| "Answer in brief" 3 | "Movement shares ... none at 0-2 s" | 0-2 s: rewarded -14 % [-141, 22], unrewarded +17 % [-150, 63]; fine as "not distinguishable from none", not as "none" |

n table: 296 -> 134 pair sessions -> 127 after one side per mouse and >= 3 sessions (L + R counts 134; sum of used sessions 127 over 10 mice; 7 sessions are the second side of mice with both). Trials 62,907 -> 57,173 (kept) -> 55,196 (4 poor-fit sessions) -> 54,998 (finite) -> 46,398 (bottom-camera ME usable; 123 -> 104 sessions). 22,342 + 24,056 = 46,398. All subtract correctly and agree with `counts.csv` and `pair_rule.csv`. The same 104 sessions / 46,398 rows are stage 4's pair set. Every p of .002 is the smallest possible Wilcoxon p for 10 mice (10 of 10 positive).

## Statistics and logic

- **Unit.** Session r -> mouse mean (one side per mouse) -> Wilcoxon over 10 mice. Bootstrap for the share removed resamples the 10 mouse means (2,000 draws, percentile interval of 1 - mean(partial)/mean(raw)); it is not hierarchical. Sessions are never n.
- **Pair rule.** Same-side DA + NE in one session, one side per mouse, >= 3 sessions: 127 sessions, 10 mice (`pair_rule.csv`). The analysis set of 104 sessions and 46,398 trials follows from the filters above.
- **Decomposition** (`check_s5_decomposition.py`): for 5 random sessions x 2 outcomes x 2 windows (20 cases) I recomputed r_change and the four terms from `analysis_trials.parquet` with numpy. The terms sum to r_change to 3e-16, the shares sum to 100 %, and all agree with `triple_sessions` exactly. The mouse-mean terms match the document (0-2 s rewarded 0.030 + 0.018 + 0.030 + 0.015 = 0.093; unrewarded 0.038 - 0.027 + 0.050 + 0.036 = 0.096; 0.33-1 s 0.111 + 0.032 + 0.018 + 0.008 = 0.170 and 0.071 - 0.008 + 0.029 + 0.028 = 0.119). The stated shares (16 / 38 %, 5 / 24 %, cross terms 52 / 24 %, "two thirds" 68 / 62 %, post x post 65 / 60 %) are right. The cross terms depend on the SD scaling of each change; "involves the pre-cue levels" is a statement about covariance bookkeeping, not about a mechanism, and the document's alternative line (value drives both) covers it.
- **"Movement shares about 30 % (CI 7-48 %)".** It is `coupling_fraction.csv`, 0.33-1 s, rewarded, change convention, ME two terms + licks: 0.300 [0.065, 0.483]; a bootstrap over the 10 mice. It is one cell. Same window, other conventions or outcome: post 16 % [-36, 38], post_adj 25 % [-5, 42] (rewarded); unrewarded change 16 % [-49, 48], post 0 % [-112, 35], post_adj 6 % [-78, 36]. So "about a third" holds for the change convention in rewarded trials only; the CI crosses 0 in five of six cells. 0.33-1.5 s rewarded change: 15 % [-34, 39]. Say "0 to 30 %, depending on convention and outcome".
- **Open point (b), robustness across conventions** (`check_s5_windows.py`). Given movement + RPE + position ("together", detrend 0), partial r at 0-2 s: change 0.095 / 0.079, post 0.122 / 0.089, post_adj 0.130 / 0.100 (rewarded / unrewarded), p .002 to .014, 9 to 10 of 10 mice. At 0.33-1 s: 0.114 / 0.105, 0.131 / 0.111, 0.137 / 0.124, all p <= .004. Without covariates at 0-2 s: change 0.093 (p .014) / 0.096 (p .16), post 0.037 (p .43) / 0.062 (p .13), post_adj 0.079 (p .105) / 0.088 (p .084); at 0.33-1 s every cell is 0.10 to 0.17, p <= .014, 8 to 10 of 10 mice. The tables support: (i) coupling given task and movement is 0.08 to 0.13 in both windows under all three conventions (but the covariates *raise* the 0-2 s post r from 0.037 to 0.122, a suppression, so "given" is not "after removing a confound"); (ii) the raw 0-2 s coupling is not robust (n.s. in 5 of 6 raw cells); the 0.33-1 s coupling is robust; (iii) the movement share is window- and convention-dependent. The new "Answer in brief" 1 to 3 say this. Point 1 reads "does not depend on ... how the baseline is handled": the partial r is 0.095 to 0.130 across conventions at 0-2 s rewarded, so the ordering holds but the size does move by 35 %.
- **Suppression versus noise.** Section 3 says the partial r is now significant "because the covariates remove noise". The tables show the partial r is higher than the raw r (0.093 -> 0.106 with ME + licks), which is also what a suppressor gives (movement covaries with DA and NE with opposite signs, section 6). The noise reading is not tested. Use "rises when movement is partialled out" and name both readings.
- **Absence claims.** "Nothing on unrewarded trials" (timing, rho -0.029, p .63); "animal level (10 mice): nothing" (|rho| <= 0.44, p >= 0.2). Ten mice cannot exclude rho 0.4. "No set removes the coupling" is supported (shares 0.2 +- CI spanning 0).
- **Timing.** The limit paragraph (3 Hz filter, 50 ms quantisation, shape and size coupling) is present and its alternative line is right.
- **Alternative lines.** Present in every section, including the new brief.

## Figures

I read `fig_raw`, `fig_triple`, `fig_removal`, `fig_timing`. I did not read `fig_windows`, `fig_sensitivity`, `fig_precue`, `fig_tuning`, `fig_all_trials`, `fig_covariates`, `fig_removal_033_1`.

- Colours: rewarded orange and unrewarded grey as specified; no DA or NE colour appears in these figures (they plot r). Good.
- `fig_removal`: the middle bottom panel (post convention) has intervals running off the axis (clipped at -0.75 and 1.3); the document says to read the top row. Hollow versus filled markers are explained in the title. Fine.
- `fig_triple`: error bars are not defined (SEM over mice? 95 % CI?). `fig_raw`: legend and n per scatter are fine; the bottom-right panel has no n of sessions per mouse.
- `fig_timing`: the "reward-peak window" box (orange, drawn at the bottom of the DA panel) and "dip window" box (grey, at the top) sit at the opposite heights from the features they bound, which reads as swapped. Legend n (10 mice) matches.

## Wording

"Because the covariates remove noise" (section 3); "nothing" (animal-level tuning, unrewarded timing); "Answer in brief" 1 "in every window" against "five of six".

## Open points

(a) is stage 4. (b) Sized above: the 0-2 s and 0.33-1 s couplings given task and movement are the same size (0.08 to 0.13) under all conventions; only the raw size and the movement share differ.

## Findings (sorted)

**Blocking**
- None.

**Should fix**
1. "Answer in brief" 3 and section 3 result: "about a third (CI 7-48 %)" is one cell (change convention, rewarded, 0.33-1 s). State the range across conventions and outcomes (0-30 %, intervals spanning 0 in five of six cells at 0.33-1 s).
2. "Answer in brief" 1: "in every window" versus "five of six"; name data_A (0.046 rewarded) in the headline.
3. Section 3: replace "because the covariates remove noise" by the two readings (noise, suppression); the second is already supported by the document's own section 6.
4. Say that the share-removed bootstrap resamples 10 mouse means (percentile, not hierarchical) next to the CIs.

**Minor**
- Section 1 "64 %" -> 63 %; section 4 "0.133" -> 0.132.
- "Nothing" at 10 mice (tuning, unrewarded timing): add "cannot exclude |rho| 0.4".
- `fig_triple` error bars undefined; `fig_timing` window boxes at opposite heights; `fig_removal` clipped intervals in the middle column.
- Output folder nested twice (`trial_coupling/trial_coupling`).

## Verdict

Accept. Code, tables, figures and the equivalence rerun reproduce exactly; the decomposition is exact on independent recomputation; the n table subtracts correctly. The headline claim in "Answer in brief" is supported by the tables. The movement-share statement is stronger than its tables (one cell) and should carry the range.

## Not checked

Seven of the eleven figures not read. The old-vs-new table was spot checked (12 of 57 rows), not row by row. Peak-timing detection (`timing` section) was compared numerically and with the equivalence rerun, not re-implemented. The isosbestic and shared-measurement alternatives named in the brief are not testable from these tables.
