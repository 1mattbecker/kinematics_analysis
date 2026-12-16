# Check of A-4 (opposite fit window) and A-3 (reverse model), stage 3

Checker, 2026-12-16, branch `remote/dane-r-check-reverse` (from `remote/dane-r-reverse-model`, commit a96eead).
Scripts: `docs/dane_reorg/check_reverse_lib.py` (own implementation), `check_reverse_1_3.py`, `_2.py`, `_3b.py`,
`_4_5.py`, `_5b.py`, `_6_7.py`, `_6_7_summary.py`, `_8.py`, `_9.py`, `_prep.py`. Outputs (CSV) in
`/root/capsule/scratch/dane/r_check_reverse/`. Builder code and outputs were only read. Where the builder's code
was called it was for data (`select`, cached records, `filtered_licks`) or, in checks 2 and 5, as the object
under test.

| # | Check | Verdict |
|---|---|---|
| 1 | Independent refit, 12 pair sessions | PASS |
| 2 | Lag direction | PASS |
| 3 | Cross-validation leakage | PASS |
| 4 | Offset-free R² | PASS (definition legitimate; one wording CONCERN) |
| 5 | Sample sets | PASS (one-sample float tie) |
| 6 | DA vs NE fairness | PASS for the data statement; CONCERN for the wording |
| 7 | Shift null | PASS (CONCERN: 10 shifts) |
| 8 | Stored-output equivalence | PASS (CONCERN: scope of the builder's verify script) |
| 9 | Document vs tables | PASS (113 numbers); wording CONCERNS |
| 10 | Code rules | CONCERN (file length; default `OUT_DIR`) |

## 1. Independent refit: PASS
Own code (dense FIR design, lagged signals, ridge 1e-3 on the normal equations, contiguous 5-fold CV, SST around the
training mean). 12 pair-rule sessions, seeded (one per mouse plus 2 extra). Max |mine − builder| over the 12 sessions:
base E+L 0.0002, DA added to E+L 0.0000, NE added to E+L 0.0001, full 0.0002, DA added last 0.0000, NE added last 0.0001,
DA alone 0.0000, NE alone 0.0000 (`check1_3.csv`). The 0.0002 comes from one session (818585_2026-01-26), not
explained; far below the 0.01 tolerance. Over the 12: base 0.435, DA added last 0.0074, NE added last 0.179.

## 2. Lag direction: PASS
Builder's `reverse_job` on one session (820691_2026-01-14) with synthetic signals (`check2_reverse.csv`):

| signal | DA alone R² | DA added last |
|---|---|---|
| ME delayed 2.0 s (signal follows ME) | 1.000 | 0.482 |
| ME delayed 0.5 s | 1.000 | 0.483 |
| ME advanced 0.5 s (inside the 1 s lead) | 1.000 | 0.468 |
| ME advanced 2.0 s (outside the 1 s lead) | 0.024 | 0.012 |
| ME delayed 5 s (outside +4 s) | 0.024 | 0.008 |

Second signal (NE slot) = ME advanced by 2 s: alone 0.024, added last 0.000. So the lag span means what the
document says: ME(t) is predicted from the signal at t − 1 … t + 4 s. Forward ME block (lags −1 … +4 s,
`tm.lagged_columns`, own CV): signal = ME delayed 2 s → 1.000, 0.5 s → 1.000, advanced 0.5 s → 1.000, advanced
2 s → 0.024. Consistent.

## 3. Cross-validation leakage: PASS
- Reverse model, 12 sessions: dropping a ±5 s guard from training around each test block changes R² by at most 0.0003
  (base, +DA, +NE, full, added last all within 0.0003); additionally trimming 5 s from the test block edges changes means by
  +0.001 to +0.003 (fewer, more typical samples; not leakage). Lagged regressors and FIR kernels straddle fold edges, but
  they carry inputs only, and the effect is nil.
- 2 × 2 windows: the fold rule is `np.array_split` of the sorted sample indices of the set, so each fold is one time
  block; I confirmed the 5 folds are disjoint in time in 6 sessions × 2 sets (and each session has 4 boundaries, each
  cutting a run of set samples once). No interleaving within a trial. A 5 s guard on forward in-trial / between held-out R²
  (DA and NE, 6 sessions) changes R² by at most 0.0004 (`check3b_forward_guard.csv`).
- Not a leak but worth knowing: with only 5 blocks, a slow drift in the signal across the session counts against
  held-out R² in every cell equally.

## 4. Offset-free R²: PASS
Definition (`_transfer`): `1 − Σ(e − ē)² / Σ(y − ȳ)²`, e = observed − predicted on the test set, ȳ the test mean.
It removes one number fitted on the test set (the mean error), not slopes; the predicted shape is untouched. It is a
legitimate transfer measure of the kernel shape/gain, but it is not a fully held-out prediction: it uses the test mean.
For held-out cells the code sets offset-free = held-out R² (offset included), so a transfer cell's offset-free value is
compared with a held-out value that includes a (tiny, same-set) offset; the effect is negligible for within-set cells.
Recomputed with my own code (own set definitions, own design from the shared cosine basis) for 6 sessions × DA, NE ×
three cells: max |mine − builder| raw R² 8e-9, offset-free 3e-14 (`check4_offset_free.csv`). Mean over the 6:
NE between→in trial raw 0.371 / offset-free 0.377; NE in(b)→between 0.137 / 0.322; DA between→in 0.074 / 0.122;
DA in(b)→between −1.04 / −0.021; DA in(a)→between −0.30 / −0.22. The raw numbers for fit (b) (e.g. DA −3.03 in one session)
are dominated by the intercept the event kernels leave unidentified, so using offset-free for them is justified.
CONCERN (wording): say that offset-free fits one constant on the test set, and that in cells (b)→between it is the only
number that can be read; do not call it "free of refitting".

## 5. Sample sets: PASS
10 seeded sessions, sets rebuilt from the document's words (between = outcome + 3 s, go cue + 3 s without response, to
next go cue − 0.5 s, lag-valid; in trial = union of [go cue − 0.5 s, outcome + 3 s) over trials, lag-valid). Samples in
both: 0 in every session; in neither (lag-valid, not between, not in trial): 0 in every session; no lag-valid sample before
the first go cue − 0.5 s. My sets equal the builder's exactly in 9/10 sessions. In 816214_2025-12-01 one sample (index
25883) differs: it lies at next go cue − 0.5 s within 3.7e-9 s, a float tie resolved differently by `ranges_mask` (±1e-9 tolerance).
It is in exactly one of the two builder sets. Immaterial. The table totals (22,712,175 / 13,495,805 / 9,192,118 /
24,252 invalid) match `kernel_window_sets.csv`.

## 6. DA vs NE in the reverse model: answer
Pair rule, 106 sessions, 10 mice, my own implementation (mouse mean ± SEM of session values; `check6_7_sessions.csv`).
Added-last values; "base" = E+L.

| rows used | base | DA added last | NE added last | NE / DA |
|---|---|---|---|---|
| all samples (as the document) | 0.432 | 0.0066 ± 0.0013 | 0.183 ± 0.019 | 27 |
| between trials only (50,113 samples/session) | 0.214 | 0.0160 ± 0.0030 | 0.259 ± 0.028 | 16 |
| no lick within −4…+1 s (22,699/session, min 1,587) | 0.016 | 0.0214 ± 0.0061 | 0.300 ± 0.023 | 14 |
| between trials and lick-free (20,347/session, min 1,454) | −0.003 | 0.0232 ± 0.0068 | 0.302 ± 0.026 | 13 |
| both signals residualised on E+L first | 0.432 | 0.0070 ± 0.0013 | 0.183 ± 0.019 | 26 |

NE added last > DA added last in 106/106 sessions (all rows), 104/106 (lick-free), 105/106 (between and lick-free).
Variance left after removing E+L: DA 55 %, NE 79 %.

(i) Reliability. After the 3 Hz filter the lag-1 autocorrelation is DA 0.983 (mouse range 0.969–0.993), NE 0.943
(0.917–0.990); variance in 1–3 Hz is DA 10 %, NE 26 %; second-difference roughness DA 0.0014, NE 0.0098. NE is the
rougher, not the smoother, signal, so a higher SNR for NE is not what these numbers show. (They cannot separate fast
signal from noise inside the band; the 3 Hz filter hides the noise floor. dLight and GCaMP kinetics also differ.) Direct
test: adding independent 3 Hz low-passed noise to NE (noise power = ratio × NE power):

| NE noise : signal | NE reliability | NE added last | NE alone |
|---|---|---|---|
| 0 | 1.0 | 0.183 | 0.449 |
| 1 | 0.5 | 0.106 ± 0.011 | 0.305 |
| 4 | 0.2 | 0.043 ± 0.006 | 0.151 |
| 9 | 0.1 | −0.004 ± 0.007 | 0.037 |

For NE to fall to DA's 0.007 it would have to be about 90 % noise; DA would need a reliability under 10 % relative to NE
(not supported by the roughness numbers) for SNR alone to produce the gap. SNR alone is therefore unlikely to explain it,
but unequal sensor kinetics (a slower dLight response, a different link to the fast ME) cannot be excluded and
cannot be tested here.
(ii) Between trials only and lick-free: the ratio shrinks from 27 to 13–16 because DA's unique part rises
(0.007 → 0.016–0.023), NE's rises too (0.18 → 0.26–0.30). NE's advantage does not depend on licking or on the task period.
(iii) Residualising both on E+L leaves the result unchanged (0.0070 / 0.183), so the NE advantage is not task-locked
signal sharing.

Statement "NE carries far more information about ME than DA beyond task events and licking": SUPPORTED as a statement
about these two recordings (the NE recording in PL axons vs the dLight recording in latNAcc), on these sessions: 13–27
times, all 10 mice, 104–106 of 106 sessions, robust to the rows used, to residualising and to a heavy NE noise load.
NOT supported as a statement about the LC or dopamine systems (the document already says so in caveat 1; keep it), and not
as causal direction (common arousal driver; fibre motion artefact in PL, no isosbestic control). One more point:
because ME is predicted from the signal at t − 1 … t + 4 s, "carries information" is not "signal follows movement".

## 7. Shift null: PASS (CONCERN: only 10 shifts)
Code read: per session one stream per signal (`rng([0, crc32(session), 200 + k])`), `rng.integers(60 s, n − 60 s)`
samples, `np.roll` of the tested signal's z-trace only, lagged columns rebuilt in the tested signal's column block;
base E+L and the other signal untouched; null = median over 10 shifts; "added last" uses the unshifted other signal
for the reduced model. Recomputed on all 106 sessions with my own seeds: DA added-last null median −0.0012 (builder
−0.0012), NE −0.0016 (builder −0.0015); observed above all 10 of my shifts in 100/106 sessions (DA) and 106/106 (NE),
equal to the builder's count. My observed added-last values equal the builder's to 0.0001 (DA) and 0.0005 (NE).
CONCERN: with 10 shifts the smallest p is 1/11 = 0.091, so "sessions beyond every shift" is a count, not a p-value, and
the document's per-mouse Wilcoxon p (floor 0.002 at n = 10) is the only inference; the document says so.

## 8. Stored-output equivalence: PASS (CONCERN: scope)
Own comparison (values, NaN pattern, string columns) of every CSV the builder's run shares with
`/root/capsule/scratch/dane/reorg/encoding_model/`: fitset_mouse, iti_licks_mice, iti_licks_sessions, kernel_fit_sets,
kernel_fit_sets_sessions, kernel_fits, kernel_iti_counts, kernel_mouse, kernel_shapes, kernel_summary, missing_samples:
max |diff| 0, 0 NaN-pattern and 0 string mismatches (`check8_equivalence.csv`). `counts.csv` differs only by added rows
(56 → 73), as expected. I did not rerun the builder's verify script (it writes into the builder's output folder); its
code ignores NaN-vs-value mismatches and string columns, which my comparison covers. Variance, covariance, effectors,
sensitivity and supporting sections were not rerun by the builder (and not by me); their code is untouched except the
`need_site` set, which only gains `kernel_window` (diff reviewed: 4 deleted lines, all list extensions). That the
stored tables for those sections are unchanged is by construction, not by a rerun.

## 9. Document vs tables: PASS
113 numbers in sections 9 and 10 compared with the tables (means, SEMs, mice > 0, sample counts, per-session medians
and ranges, null counts, sqrt / log(1 + ME) rows, all 12 cells of the reverse 2 × 2, forward asymmetry NE 0.24 / DA
0.015 from `variance_summary.csv`): 0 mismatches at the printed precision (`check9_numbers.csv`; offset +0.25 prints
0.245). Counts before and after filters are given (258 / 557 fits / 106 pair sessions, 10 mice; no fit lost; 0 samples
in neither). Alternative explanations are given in both sections ("Else" paragraphs, caveats 1–4).
Not verified: kernel-shape sentences (ME kernel +0.035 at 0 s vs −0.013; lick +0.034 vs +0.013) and the contrast p values
(0.004, 0.13, 0.36, < 0.001, 0.010) were not recomputed.
Raw transfer R² values: sec. 9 tables print the raw cells (NE 0.150; DA −0.263, −0.283) next to the offset-free
values and the text directs the reader to the offset-free value; the brief's headline lists them too. CONCERN: raw
values for fit (b) → between (DA −0.283, NE 0.150) should be marked "not interpretable (intercept not identified)" or
moved to the table file, so they are not quoted as results.
Other wording CONCERNS: (a) "NE: the kernel is the same wherever it is learned" compares offset-free transfer 0.332 with
held-out 0.342; say "offset removed". (b) "NE's contribution to ME transfers in both directions and is about as large
across windows as within them (0.27–0.33)": the in-trial held-out values are 0.15–0.21, so "as large" is true for
transfer cells vs between-trial held-out only. (c) The 2 × 2 reverse DA row uses increments of tiny values (0.005–0.027);
the text is correct but the DA cells should not be read as differences between windows.

## 10. Code rules: CONCERN
- Imports: only `shared/*`, numpy, pandas, scipy (added `scipy.sparse`), matplotlib; no other analysis file. PASS.
- Choices in `Settings`: window set, variant, signal lags, targets, shifts, min shift, window span, folds, ridge,
  kernel span are all in `Settings`. Hard-coded in code: `win_s=60.0` and the 2 s lead in `reverse_example`
  (display), the 12-cosine basis (from `shared.movement_kernel`), the `WINDOW_FITS` table and `PAIR_EVENTS` (module
  constants, structural). Acceptable.
- Writes: `main` default `OUT_DIR = /root/capsule/scratch/dane/reorg` was already the default; the builder passed
  `--out-dir`, and I found no write under `scratch/dane/reorg/` by the new code; stored files are unchanged (check 8).
  CONCERN: a run of `main()` without `--out-dir` would overwrite the stored outputs.
- File length 2,915 lines against the README's ~2,500-line guidance (supporting sections may move to
  `encoding_model_supp.py`). CONCERN (style).

## Required fixes and wording changes
1. Section 9: say once that offset-free fits one constant on the test set; replace "the kernel is the same wherever it
   is learned" by a statement with the offset removed (0.332 vs 0.342); mark raw fit-(b) → between cells as not
   interpretable.
2. Section 10: "about as large across windows as within them" should read "as large as the between-trial held-out value (0.27) and
   larger than the in-trial held-out values (0.15–0.21), offset removed". Do not read the DA cells as window differences.
3. Section 10 caveat 1: add the checker's tests (NE degraded with noise: reliability 0.5 → 0.106, 0.2 → 0.043, 0.1 → 0;
   between-trial-only 0.259 vs 0.016; lick-free 0.300 vs 0.021; residualised 0.183 vs 0.007) and that NE is rougher than
   DA after the 3 Hz filter, so SNR does not favour NE; keep "recording, not system".
4. Do not describe "sessions beyond every shift" as a significance test (10 shifts, p floor 0.091).
5. Default `OUT_DIR` should not point at the stored outputs for new sections (or guard overwrite); consider splitting
   the file.
6. Recompute or drop the unverified shape and contrast p values, or have them checked.

## Could not verify
Sensor kinetics and in-band noise of the two signals (the filter hides them); the kernel shape numbers and contrast p
values (above); the unchanged state of sections not rerun (variance, covariance, effectors) beyond reading the diff; the one session's 0.0002
base difference in check 1.
