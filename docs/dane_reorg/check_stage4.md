# Independent check, stage 4 (outcome coding)

Checker run 2026-12-11/12 on `remote/dane-consolidation` (stage 4 files unchanged by the later commit 9c91671).
Nothing in the entry point or the results document was changed. Reruns are in `/root/capsule/scratch/dane/reorg_check/s4/`.
Check scripts: `check_compare_folders.py`, `check_s4_conventions.py`, `check_s4_identity.py`, `check_s4_numbers.py`, `check_s4_open_point_a.py`.

## Rules

- `outcome_coding.py` imports only `shared/*` and external libraries. No other analysis file is imported (old module names appear only in comments).
- Frozen `Settings` (line 138), `LEGACY_C1/M7/M8/M9/M10D`, `run` (1117), `plot_*(T, ax=None)`, `main` writes `settings.json`, usage block above `__main__`. `fig/fig_outcome_coding.py` is 12 lines.
- Against `origin/remote/dane-movement` only `README.md` and `shared/task_model.py` are modified; the task_model change is append-only (masked fit, raised cosine). No old module and none of the six upstream-owned files is touched.
- `RECORDS_CACHE` points at `/root/capsule/scratch/dane/m9/cache/records.pkl`, outside the repo and the output folder. The entry point reproduces only where that cache exists. The usage block should say so.

## Reproducibility

Default settings, 3 workers, clean folder: 677 s (not 26 min; the records cache was warm). 43 tables compared, all identical (largest difference 0.0). 13 PNGs byte-identical, `settings.json` equal. The PNGs in `docs/dane_results/figures/stage4/` are byte-identical to the builder's.

## Equivalence

Re-ran `equiv_outcome_coding.py` (580 s, 4 workers). It rewrote both CSVs byte-identical to the committed ones; 28 of 30 rows pass.

- The 2 failures are the "(reference, old vs old)" rows: the live old `lick_matched_outcome` against its stored `fine_sessions.csv` and `coarse_sessions.csv` (35 rows in one table only; max 0.73). They are not new-vs-old rows. The honest count is 28 of 28 equivalence comparisons pass, plus 2 rows showing that stored outputs of the old code were stale. The document's "28 of 30" mixes the two.
- Not live: only the trial set and frame (c1 `frame()`) and M-10 steps 1 and 2 are computed by the old code in the run. The c1 tables (fits, identity, kernels, matching, terciles), M-7 step 2, M-8, M-9 and M-10 (d) are compared with stored CSVs or caches of the old code. The document says the script "reruns the old code (c1, M-7, M-8, M-9, M-10 steps 1-2 and (d))". That overstates it. The M-10 rows show stored outputs can go stale; the others agree to 1e-14, so they were not stale.
- Silent filters on the old side: M-9 `old = old[old.ses_idx.isin(new)]` and `ns[ns.window.isin(old.window)]` drop rows without counting them, so rows present only in the old file are not detected there.
- The compared quantities are coefficients, summaries and matching tables under the LEGACY settings. The headline numbers of the new defaults (trial_frac, ME two terms, four conventions, default matching and kernel) have no old counterpart; I verified the algebra by hand refits (below).

## Numbers

About 190 numbers compared with the tables. The n table matches `counts.csv` and `selection_log.csv`; subtractions are right (125,439 - 10,316 = 115,123; - 3,017 = 112,106; - 301 = 111,805; 59,181 + 52,624 = 111,805; 49,577 + 167,780 + 111,805 = 329,162; 258 - 251 = 7 flagged sessions). Sections 2 to 4, 6 to 9 and the old-vs-new table match to the printed digits (`headline.csv` equals the defaults CSV exactly).

Mismatches:

| Where | Stated | Table |
|---|---|---|
| Section 1, DA pre-cue | -0.27 rewarded, -0.32 unrewarded | `raw_contrast.csv`: rewarded -0.319, unrewarded -0.272 (swapped; fig1 agrees with the table) |
| Section 4, lick slope after matching | -0.83 -> -0.36 unrewarded | -0.825 -> -0.364 (rounds to -0.82) |
| Section 6, history vs RPE | rho -0.73 to -0.97 | `history_vs_rpe.csv`: -0.70 to -0.97 (ME change rewarded -0.70, post_adj -0.72) |
| Section 10, NE rewarded, windows | 0.21-0.42 (8-9/9) | 0.18-0.42, 7-9/9 (ME + licks, change) |
| Section 10, DA unrewarded change | 0.28-0.47 | 0.28-0.52 (with licks 0.44-0.52) |
| Section 4, kernel null | "NE slopes after the kernel are above the null for all terms (7/9)" | PL early `reward`: obs -0.246, below the null, 1/9 above; the RPE terms are 7/9 |
| Data section and Choices | "Two medNAcc sites are in the rows but not reported" | `signal_frame` keeps PL, latNAcc, ME only: 49 sites = 10 + 24 + 15 and the rows sum without medNAcc |

## Statistics and logic

- **Unit of analysis.** Every summary goes site -> mouse via `wilcoxon_animals`; the lag test is a cluster sign-flip over mice (all 512 flips for 9 mice, 5,000 random for 15). Kernel null: 100 circular shifts, per-mouse means. No test uses trials or sessions as n. NE has 9 mice (one has two hemispheres, averaged first). With 9 mice the smallest Wilcoxon p is 0.0039; with 100 shifts the smallest null p is 0.0198.
- **Conventions.** On all 4,446 cells with a `pre` fit: change = post - pre for every coefficient to 5e-15; `g_pre` exists only in `post_adj`; post_adj = post - g_pre x pre-cue coefficients (Frisch-Waugh) to 8e-14. With covariates `pre` is not stored, so I refit 8 site x session cells by hand with numpy (`check_s4_identity.py`): change = post - pre to 9e-16; post_adj has the pre-cue level as a regressor with coefficient equal to the table's `g_pre`; hand fit equals the table to 8 digits.
- **Identity.** Change in a task coefficient when covariates are added = -sum(gain x covariate's own task slope): verified by hand on 8 cells x 2 covariate sets, for post and change, max 2e-14. Table max 9.5e-14 over 158,760 fits.
- **Matching.** Strata are quantile bins of ME pre-cue, ME post and licks within session x outcome; RPE terciles in the same cell. No neural response enters the strata or bins. The strata use post-outcome covariates (ME post, licks) that RPE itself moves, so matching conditions on mediators, as the covariate and kernel methods do. 80% of trials survive (89,879 of 111,805). The document states the residual lick imbalance (slope -1.60 -> -1.02 rewarded, -0.82 -> -0.36 unrewarded); the balance table also shows bout duration unbalanced in rewarded cells. "Balances ME but not licks fully" is fair.
- **"Flat before the cue" (section 5).** The document says "Pre-cue offset is flat (DA -0.55, NE -0.15, ME -0.25)". `lag_summary.csv`, cue-aligned, post, `trial_frac`, lags -2 to 0: DA rewarded -0.56 to -0.48 (all 40 lags p < .05, a constant nonzero offset); NE rewarded -0.16 to -0.01 (min p .004 at -1.10 s); NE unrewarded -0.20 to -0.07; ME rewarded -0.26 to -0.06; ME unrewarded -0.32 to -0.17. The largest pre-cue slope by size: DA -0.58 at -2.0 s (p < .001), NE -0.20 (p about .004), ME -0.32 (p < .001). Only DA is near-constant. NE and ME rise by 0.1 to 0.2 over the last second before the cue, so "flat" is not supported for them.
- **Zero-phase filter.** The Terms list and section 5 acknowledge the 3 Hz backward spread (about 150 ms). The sentence "DA's pre-outcome change goes with RT (fast trials ... earlier DA rise)" is a timing claim without that caveat.
- **RT > 0.3 s (open point a).** RT <= 0.3 s on 95,907 of 111,805 trials (85.8%; median RT 0.16 s; 62% to 98% by mouse). 15,898 trials remain and 121 session x outcome cells have < 10 trials. The subset is applied to the outcome-aligned curves only; the cue-aligned panels of `fig5c` are identical to `fig5` although the title says "RT subset rt>0.3". Applying it to the cue-aligned curve (`check_s4_open_point_a.py`; M-10 (d) grid; post; `trial_frac`; mouse mean of the slope over cue lags 0 to 0.3 s): DA rewarded -0.75 -> -0.20, DA unrewarded -0.74 -> -0.31 (p .022), NE rewarded +0.037 -> -0.106 (p .055 -> .82), NE unrewarded +0.005 -> +0.129 (n.s.), ME rewarded -0.047 -> +0.020. So the cue-aligned "pre-outcome" windows (cue 0-0.2 s: NE +0.11, DA -0.13 / -0.18) are post-outcome on most trials. Outcome-aligned -0.2 to 0 s on RT > 0.3 s: NE rewarded +0.39 -> +0.03 (p .004 -> .13), NE unrewarded +0.20 -> +0.28 (p .055 -> .13), DA unrewarded -0.33 -> +0.04. "No signal is flat between cue and outcome" does not hold for NE once the subset is applied (n.s. in both outcomes; 9 mice, little power), and the 86% loss is not reported.
- **Absence claims.** "NE pre-cue: no difference" (section 1; p .25, .43; 9 mice); "NE cue windows show no slope against held Q" (section 8; p .3 to 1); "goes to zero" for NE unrewarded change (0.018, p 1.0, 4/9 positive). Non-significant at 9 mice, described as absence.
- **Alternative lines.** Present in sections 1 to 4 and 6 to 8; section 5 has only the filter; sections 9, 10, 11 have none.

## Figures

All 13 PNGs exist and equal the builder's. I read figs 1, 3, 4, 5, 5c, 6, 8, 9, 10, 11 (not 2, 5b, 7).

- Colour: `COLOR` sets NE (PL) blue `#0072B2` and DA (latNAcc) vermillion `#D55E00`, the reverse of the convention (DA blue, NE vermillion, ME dark grey). Seen in fig5 and fig5c (lines). ME dark grey, rewarded orange, unrewarded grey are right in fig1.
- Method and covariate colours reuse blue and vermillion with other meanings and change between figures: fig3 (blue = ME post + pre), fig4 (blue = ME + licks covariates, vermillion = unmatched), fig6 (blue = licks), fig8 (blue = cue peak), fig9 and fig10 (blue = ME change legacy / ME post + pre).
- fig10: legend over the NE rpe_rew `data_A` bar. fig8: "15/15" labels overlap in the DA panel. fig11: variant key v1 to v8 in tiny text.
- fig5, 5c: y label "RPE slope (post-outcome level)" also covers the pre-cue part; units (z per unit RPE) not given; fig5c choice-aligned bands are very wide and carry no n. fig6: no y label. Legend n (9 / 15 mice) matches the panels.

## Wording

"Flat" (section 5); "no difference", "no slope", "goes to zero" (above); "28 of 30" and "reruns the old code" (Equivalence).

## Open points

(a) Sized above: 85.8% of trials removed by RT > 0.3 s; the cue-aligned 0-0.3 s slope changes strongly (DA -0.75 -> -0.20 and -0.74 -> -0.31; NE changes sign). (b) belongs to stage 5.

## Findings (sorted)

**Blocking**
- None. Tables, defaults table and n table reproduce exactly.

**Should fix**
1. `stage4_outcome_coding.md` section 5, "Pre-cue offset is flat" and "no signal is flat between cue and outcome": not supported (NE and ME rise 0.1 to 0.2 before the cue; offsets are nonzero; the RT > 0.3 s subset removes NE's pre-outcome effect). Rewrite with the ranges above.
2. Section 5: state that RT > 0.3 s keeps 14% of trials (15,898), applies to the choice-aligned curves only, and that cue 0-0.2 s windows are post-outcome on most trials (median RT 0.16 s). Add the cue-aligned numbers or apply the subset to the cue-aligned curve (`outcome_coding.py` line 789, `if align == "cue" and sub != "all": continue`).
3. Section 1: DA pre-cue values swapped.
4. Equivalence paragraph: say which comparisons are live (frame, M-10) and which read stored old outputs (c1, M-7, M-8, M-9, M-10 (d)); report 28 of 28 pass plus 2 failing reference rows; count or remove the silent `isin` filters in `equiv_outcome_coding.py` (M-9).
5. Colours: set `COLOR` to the shared style (DA blue, NE vermillion) and give each covariate set one colour across figs 3, 4, 6, 8, 9, 10.
6. Data section and Choices: medNAcc is not in the long frame; correct the sentence.

**Minor**
- Section 4 lick slope -0.82; section 6 rho -0.70 to -0.97; section 10 ranges; kernel null "above" for early `reward`.
- Absence wording at 9 mice (sections 1, 5, 8).
- Alternative lines for sections 5, 9, 10, 11.
- fig10 legend, fig6 y label, fig5c title, fig8 overlap.
- Usage block: name the M-9 records cache; `n_shifts` 100 limits the null p to 0.02.

## Verdict

Code and numbers are sound and reproduce bit for bit (tables, PNGs, equivalence CSVs); the convention algebra and the identity hold on independent refits. Accept after the corrections to section 5 and section 1. Section 5's pre-cue and pre-outcome statements overreach.

## Not checked

Figs 2, 5b, 7 not read. The old modules behind the stored M-7, M-8, M-9 outputs were not rerun (the stored files agree with the new code to 1e-14). Matching and kernel internals were checked by numbers and logic, not re-implemented. Pair-vs-site and E3 tables were compared, not refit. The M-10 grid cache was used for open point (a), not rebuilt.
