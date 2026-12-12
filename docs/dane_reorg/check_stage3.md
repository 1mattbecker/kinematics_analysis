# Independent check, stage 3 (encoding model)

Checker run 2026-12-12 on `remote/dane-consolidation` (head 88ab96f). Nothing in the entry point or the document was changed.
Reruns are in `/root/capsule/scratch/dane/reorg_check/s3/` and `.../s3_*`.
Check scripts: `check_compare_folders.py`, `check_s3_cv.py`, `check_s3_cov.py`, `check_s3_leak.py`, `check_s3_edge_bump.py`.

## Rules

- `encoding_model.py` imports only `shared/*` and external libraries (import block, lines 67 to 104). No analysis file.
- Frozen `Settings` (line 156), `LEGACY_M3`, `LEGACY_M6`, `LEGACY_M9`, `LEGACY_M14` and a `LEGACY` dict, `run` (1437) returns tidy tables including `counts`, `plot_*(tables, ax=None)` for each panel, `main` writes `settings.json`, usage block above `__main__`. `fig/fig_encoding_model.py` is 9 lines.
- Old modules and the six upstream-owned files are untouched (diff against `origin/remote/dane-movement`: only `README.md`, the new files and the append-only `shared/task_model.py`). Nothing in `environment/` or `.codeocean/`.
- CLI uses `--out-dir`; stage 6 uses `--out` (inconsistent).

## Reproducibility

Default settings, 2 workers (builder 4), empty folder: 2368 s. All tables and the PNGs compared with `check_compare_folders.py`: 28 tables identical (only the run-time row differs) and 12 PNGs byte-identical.

## Equivalence

- The script has parts A (new `LEGACY_*` runs on every session **against the old modules' stored outputs** in `/root/capsule/scratch/dane/{task_regression,residual_coupling,m9,m14}`), B (the old M-3, M-6, M-9, M-14 code **run live** on 4 sessions against `em.run` on the same sessions) and C (the old-vs-new default table, from the stored old tables).
- Committed CSV: 83 rows, 83 pass at 1e-10, largest 6.9e-12, the smallest table 4 rows. Confirmed by reading the CSV.
- So 83/83 is a mix: the 4-session comparisons are against live old code; the whole-asset comparisons (557 fits, 106 sessions) are against stored old outputs. The document says this (Part A and Part B), correctly. I did not rerun Part A (four LEGACY runs of the whole asset, over two hours with my worker limit).
- Parts B, B9, B14 and C rerun by me (old code live on 4 sessions, patched copy of `equiv_encoding_model.py`, 2 workers, 376 s): 74 of 74 comparisons pass at 1e-10, max difference 6.9e-12. Part A (stored old outputs) was not rerun by me beyond what the reproducibility run covers.
- Silent filters: `compare_frames` outer-joins and counts rows present in one table only as failure; float keys are rounded to 6 decimals before the join; NaN equals NaN. A column that is entirely NaN on both sides passes trivially; I did not find such a column in the compared sets. One compare (M-9 step 3 summary) was changed to compare only the old rows (the document says so).

## Numbers

About 130 numbers compared with the tables (`variance_summary`, `covariance_summary`, `bands`, `kernel_summary`, `kernel_shapes`, `sensitivity`, `effectors_summary`, `missing_samples`, `kernel_iti_counts`, `iti_licks_*`, `counts`, `variance_sessions`). All tables 2, 3, 4, 5, 6 and 7, the n tables, the missing-sample paragraph and most of sections 8 match, except:

| Where | Stated | Table |
|---|---|---|
| Section 4, timescale table, raw 2 to 8 s | 0.279 | 0.278 |
| Section 2, kernels | NE rises "within 0.1 s of the go cue (0.42 z)" | peak 0.417 at 0.15 s (0.37 at 0.1 s) |
| Section 6, last row of the lead table | "share of the ME prediction from lags before −0.15 s, NE 1.3 %, DA 21 %" | the table column is `lead var / movement var`, where movement is **licks + ME** together (`site_job`: `mov = L ∪ M`, `far` = lick and ME lags before −0.15 s). It is the variance of the part from long leads over the variance of the lick + ME part, not a share of the ME prediction, and variances do not add. Reword. |
| Section 8, ITI onsets | "72,379 ME onsets, 9,737 between trials and 43,848 in the task period" | numbers right; the 9,737 are onsets in the between-trial span with **no lick and no go cue within −1 to +2 s** (`onset_groups`); 25,046 onsets lie in the between-trial span. The text does not say "lick-free" (see below). |
| Section 5 | "42.9 min per session, median" | `fit_s` mean 42.3 (NE) and 43.7 (DA) min; the median over sessions I did not recompute |

n tables: 296 → 258 (usable bottom ME) → 40 candidate sites (−4 under 5 sessions) → 36 sites; 557 site × session fits (111 PL, 392 latNAcc, 54 medNAcc: sums to 557); pair rule 134 → 127 → 106 sessions, 10 mice; effectors 220 sessions, 13 mice, 31 sites, 470 fits. Missing samples: 22,712,175 samples = 315.1 h; 25,800 = 258 sessions × 100; 2,990 empty bins. All subtract correctly. "kept 258 sessions" after dropping four sites holds only because each session has another kept site; the table shows 258 and 258.

## Statistics and logic

- **Unit.** Site → mouse (PL 10 sites in 9 mice; latNAcc 24 in 15; pair rule one side per mouse). Wilcoxon over mice. No pseudo-replication found. With 9 mice the smallest p is 0.004, as the document says.
- **Cross-validated R² (`check_s3_cv.py`).** For 5 sessions, 13 site fits, I rebuilt X = [S | M] with the shared task-model functions and refit with `np.linalg.solve` directly (ridge 1e-3, 5 contiguous blocks of the whole session, SST around the training mean). R²cv of E+L+M, E+L and M agree with `variance_sessions.csv` to 1.5e-15. This checks the Gram-matrix solver, the folds and the SST convention, not the design matrices, which I took from `shared/task_model`. The between-trial kernel's `cv_r2` uses SST around the mean of the pooled held-out samples, not the training mean (`shared/movement_kernel.py: r2`). The document's "SST around the training mean" is the continuous model's rule; say so.
- **Zero-padded lag edges.** Dropping the first 4 s and last 1 s from fit and score changes R²cv(E+L+M) by −0.0006 to +0.0043 (13 fits; positive in 10 of 13). So the 0.11 % of samples cost up to 0.004 of R² for one session; at the mean level it cannot matter to the third decimal. The claim holds.
- **Covariance orders (`check_s3_cov.py`).** First + second + third = `cov_fit[E+L+M]` to 2e-16 in all 106 sessions, in both orders (mouse means: 0.1848 + 0.0169 − 0.0161 = 0.1856; 0.1829 − 0.0129 + 0.0157 = 0.1857). Total − fit − cross = residual covariance to 2e-16. Mean total − fit is 0.0147 over sessions and 0.0218 over mice (mouse weighting); the document's 0.022 is the mouse mean. Sessions per mouse range from 5 to 29, so mouse and session means differ; stated as mice, fine.
- **Residual r.** For 4 sessions I refit with numpy: r_res of E+L, E+L+M and M, `cov_fit`, Δr, numerator and denominator agree with the tables to 7e-15. "Removing the task leaves 0.008" = 0.0079 ± 0.022 (6/10 mice positive). The statement "leaves no DA–NE correlation" is a null at 10 mice (SEM 0.022); say "0.008 ± 0.022".
- **72 % / 28 % split.** Ratio of the mouse means: num 0.0248 / dr 0.0345 = 72 %. Per mouse the numerator share runs from 41 % to 221 % (one mouse has both negative), median 93 %, mean 91 %. The 72 % is the ratio of means and is pulled down by mice with small numerators (41 % to 62 % in four mice). State "of the mean change" and give the spread.
- **Covariance and residual r are in-sample.** The R² are cross-validated (default) but `cov_fit`, `r_res` and the band r use the fit to the whole session (`pair_job`: `F.beta`, `F.fitted`). With about 500 columns for 90,000 samples the overfit is small, and the shifted-ME null (0.0003, 9e-6) bounds it for M, but there is no null for the task block. The document never says this; it should, next to the cross-validated R² table.
- **Between-trial kernel: are training and test periods disjoint?** The fit set is [outcome + 3 s, next cue − 0.5 s); the task period (go cue to outcome + 3 s) and outcome period (outcome to +2 s) are disjoint from it in the target sample. But the kernel reads ME and licks from t − 3.35 s to t + 1.36 s of each target sample. So the first 3.35 s of every fit set read outcome-period movement and the last 0.86 s read the next trial's go-cue period. "A kernel that never saw a trial" is true of the targets only. I refit the default variant on every session with `check_s3_leak.py` (the default reproduces the builder's table exactly: NE outcome R² 0.325, DA 0.116):

  | fit set | fit time (min, NE / DA) | NE held-out | NE outcome R² | NE task R² | DA held-out | DA outcome R² | DA task R² |
  |---|---|---|---|---|---|---|---|
  | default (3.0 s after outcome, 0.5 s before cue) | 42 / 44 | 0.342 | 0.325 | 0.384 | 0.109 | 0.116 | 0.127 |
  | same amount of data, random 35 % of 60 s chunks | 14 / 14 | 0.335 | 0.282 | 0.353 | 0.091 | 0.060 | 0.076 |
  | 4.5 s after outcome | 30 / 32 | 0.327 | 0.275 | 0.346 | 0.104 | 0.060 | 0.070 |
  | clean: 6.4 s after outcome, 1.4 s before cue (lag window never touches a trial) | 14 / 16 | 0.312 | 0.078 | 0.192 | 0.053 | 0.010 | 0.018 |

  Per-mouse means (9 PL, 15 latNAcc mice), `s3_leak_summary.csv`. Reading: the DA transfer (0.116 and 0.127) is halved by less data alone and nearly gone with the clean fit set (0.01 and 0.02); NE transfer stays positive in the clean set (0.078 outcome, 0.19 task) and the NE offset stays near zero (+0.05 to +0.08) but falls by two thirds. Two readings: (i) leakage, the fit set's edges carry the outcome tail and the cue anticipation; (ii) the clean set holds only quiet far-from-trial time with small movements, so it cannot extrapolate to large movements (the document's own alternative) and has a third of the data. The check cannot separate them. It shows that "NE transfers as well as it predicts between trials" depends on the samples nearest the trials, and that the DA transfer R² is not robust. The conclusion "DA is 0.3 to 0.4 z above the prediction in every mouse" holds in the clean set (offsets +0.39 and +0.52, 15/15 in the default; clean offsets from `s3_leak_summary.csv`); that is the robust DA result.
- **The lead result (DA transfer depends on leads up to −1.3 s).** I checked whether the lead weights are an artefact of the overlap: the DA lick kernel at lags −1.0 to −0.5 s is 0.0027 with the default fit set and 0.0028 with the clean set (`check_s3_edge_bump.py`, 130 fits). So the leads are not made by the fit set's edges. The kernel also has a second rise at +2.5 to +3.3 s (0.0021 default, 0.0017 clean; NE none) which is not the 3 s gap either. The text's reading (DA rises before spontaneous licks) is one of at least three: (a) a slow state (arousal, engagement, expectation of the cue) that raises DA and the chance of licks together; (b) lick-bout autocorrelation: a lick at t + 1 s in a bout is predicted by licks at t, and DA responds to those; the 0.1 s smoothing of the rate does not remove this; (c) the licks themselves are a response to DA-related reward expectation. The document gives (b) in part and says "motor preparation or reward anticipation cannot be told apart"; add (a) and name that the lead is a regression result, not a timing.
- **Lick-free ITI onsets (section 8).** The "between trials" group is selected to have no lick within −1 to +2 s; the task group has no such condition (licks follow the outcome). So "DA barely moves around between-trial onsets but rises around task onsets" compares lick-free movement with movement that is mostly followed by licking. It is consistent with the same finding (DA follows licks) and says nothing new; the text suggests a task-versus-ITI difference. Say "lick-free" and compare like with like.
- **Photometry motion artefact.** ME explains 0.40 of NE (LC-axon GCaMP in PL) and 0.14 of DA variance. A motion artefact of the fibre that tracks body movement would look the same, and no alternative line names it. Add it to sections 2 and 4 (the document's "else" lines cover coding and ME coarseness only). I could not test it (no isosbestic channel in these tables).
- **Absence claims.** "Removing the task alone leaves no correlation" (n = 10); "ME adds nothing positive" (−0.016, p 0.049, 1/10 mice: a negative addition at the 0.05 edge, bolded); the slow anti-correlation "(9/10)" at 2 to 10 min with a 40 min session is 2 to 3 cycles; the document says so. Sensitivity rows with p 0.03 on a difference of 0.0006 are described ("differences of 0.001 reach p < 0.05 because they are consistent"): fine.
- **RPE (section 8).** "RPE explains < 1 % ... for NE the cross-validated gain is zero": −0.0001 (3/9, p 0.82). Fine, a null stated as such.
- Alternative-explanation lines are present in every section.

## Figures

Read `variance`, `covariance`, `between_trial_kernel`, `kernel_r2`, `residual_r`, `sensitivity`, `kernels`, `example`. Not read: `timescales`, `supporting`, `iti_onsets`, `effectors`.
- Colours: DA blue and NE vermillion in `between_trial_kernel`, `sensitivity` (NE orange, DA blue, covariance grey), ME dark grey; task events light blue and licks green as the document says. In `variance`, `covariance`, `kernels` the colours mark blocks, not signals, so DA and NE are not colour-coded there (titles name them with n). In `kernel_r2` light blue and orange mark the periods, which clashes with DA blue and NE vermillion on the same figure.
- n is in the titles of `variance`, `covariance`, `residual_r`, `kernels`, `between_trial_kernel`'s legend not (the panels have no n). `sensitivity` has no n and no spread: it plots mean differences only and the document's p values are not on the figure.
- `example.png`: legends over data free area; units on axes. `kernel_r2`: y label "R²" without saying held-out or period definition (legend does).
- The `sensitivity` y labels are long; readable.

## Wording

"A kernel that never saw a trial" (inputs and targets, see above); "removes the task alone leaves no correlation"; "share of the ME prediction" (it is lick + ME); "SST around the training mean" for the kernel; "42.9 min per session, median"; the 72 %/28 % split without its spread; "within 0.1 s of the go cue" (peak 0.15 s); 0.279 for 0.278.

## Findings (sorted)

**Blocking**
- None.

**Should fix**
1. Section 5 and 6: the between-trial kernel's input window reads trial periods (first 3.35 s and last 0.86 s of every fit set). My refit with a clean fit set cuts the DA transfer R² to about 0.01 to 0.02 and NE to 0.08 (outcome) and 0.19 (task), against 0.12 and 0.33 in the default. State that the transfer R² depends on the fit set, and give the clean-set numbers next to the default (script `check_s3_leak.py`). The offsets (DA +0.4 to +0.5) are robust.
2. State that the covariance terms, residual r and band r are in-sample fits and R² is cross-validated (section 3, 4, "Choices I made").
3. Section 6 lead table: "share of the ME prediction" is the lick + ME variance ratio; reword.
4. Section 8 ITI onsets: say the 9,737 are lick-free onsets and the comparison is with onsets that mostly precede licks.
5. Add a motion-artefact line to the alternative explanations of NE and DA movement shares.
6. Report the Δr split with its spread (72 % of the mean change; per mouse 41 % to 221 %, median 93 %), or drop the percentages.
7. Add the lead alternative (a) a slow state, and say it is a regression lead.

**Minor**
- 0.279 → 0.278 (raw 2 to 8 s); "within 0.1 s" → peak at 0.15 s; "SST around the training mean" does not hold for `mk.cv_r2`.
- `sensitivity.png`: no n, no spread; `kernel_r2.png` colours clash with the DA/NE colours.
- The CLI flag `--out-dir` against stage 6's `--out`.
- One BLAS thread per worker set at import: fine; the equivalence script's part A has no live old rerun (stated).

## Verdict

Accept with the fixes above. The code reproduces exactly, the cross-validated R², covariance orders, residual r and Δr recompute to 1e-14 in independent numpy, and about 130 numbers match. The statements that need softening are the between-trial transfer ("never saw a trial") and the DA transfer R², which depends on training samples near the trials; and the in-sample status of the covariance results.

## Not checked

Part A of the equivalence (whole-asset LEGACY runs) was not rerun; the stored-output comparison is the builder's. The design matrices (`event_design`, `lagged_columns`) were taken from the shared module, not re-implemented. `timescales`, `supporting`, `iti_onsets`, `effectors` figures. The effector section (M-14) beyond table values; the RPE-shuffle numbers beyond four rows; the side-camera set selection. The photometry motion-artefact alternative.
