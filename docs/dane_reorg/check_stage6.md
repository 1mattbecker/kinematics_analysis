# Independent check, stage 6 (pre-cue state)

Checker run 2026-12-12 on `remote/dane-consolidation` (head 88ab96f). Nothing in the entry point or the document was changed.
Reruns are in `/root/capsule/scratch/dane/reorg_check/s6/` and `.../s6_equiv/`.
Check scripts: `check_compare_folders.py` (shared with stage 5), `check_s6_stats.py`.

## Rules

- `precue_state.py` imports only `shared/*` and external libraries (grep of the import block). `precue_state_supp.py` imports `shared.signal`, `shared.stats`, `shared.style` only. Neither imports an analysis file.
- Frozen `Settings` (line 110), `LEGACY_M12`, `LEGACY_LEFTOVERS`, `run` (2839) with `counts` in the returned dict, `main` writes `settings.json`, usage block above `__main__`, `fig/fig_precue_state.py` 14 lines.
- `plot_*` of the main file take `(T, ax=None)`. **The supp file's `plot_*` take `(ax, res)`**, the reverse order and no default for `ax` (lines 476 to 583). Deviation from the contract.
- CLI flags differ between entry points: `--out` here, `--out-dir` in stage 3 and in the README example.
- The old module is kept as `precue_state_m12.py`, byte-identical to the previous `precue_state.py` (diff empty). The six upstream-owned files are untouched. `shared/task_model.py` is append-only (checked in the diff). Nothing under `environment/` or `.codeocean/` changed.

## Reproducibility

Default settings, 2 workers (builder used 4), clean folder: main 995 s, supp 55 s. 135 tables (CSV and parquet) compared with `check_compare_folders.py`: **largest difference 0.0 in every table**; 14 PNGs (9 main, 5 supp) byte-identical; `settings.json` equal. The 9 PNGs in `docs/dane_results/figures/stage6/` are the builder's. Results do not depend on the worker count.

## Equivalence

- `equiv_precue_state.py` runs the old module and the 11 M-12 scripts live when `--only old` is used, then the new code with `LEGACY_M12` and `LEGACY_LEFTOVERS` on the same record cache, then compares.
- **What I did**: (a) the compare step on the builder's stored live outputs: 104 of 104 pass, largest difference 1.1e-16, identical to the committed CSV row by row. (b) The new side rerun by me with the final code (`--only new compare defaults`, outputs in `s6_equiv/`, the old outputs linked from the builder's folder): see "Rerun result" below.
- **Staleness found.** The builder's stored `equiv/new_m12` and `equiv/new_leftovers` outputs were written 2026-12-11 02:40 to 02:47. `precue_state.py` was committed again at 02:49:53 (d7df5a2: section 5 rows, BLAS threads, figures). The LEGACY sections are not changed by that commit as far as I can tell, but the committed 104/104 was not made with the final file. The rerun below removes that gap.
- The old code was not rerun by me (about an hour with 2 workers). The old outputs are the builder's live outputs from 2026-12-11 02:23. The old record cache is shared with the new code (same inputs for both sides, by design).
- Silent filters: the compare helper turns non-numeric strings in float columns into NaN on both sides (NaN equals NaN) and joins on all non-float columns with an outer join; rows in one table only give an infinite difference. I found no case where rows were dropped before comparing. The `skip_old=1` option (counts table of seconds-vs-trials, first row) and `round_new=4` (tail vs Q) are stated in the CSV notes.

Rerun of the new side with the final code: 104 of 104 comparisons pass, max difference 1.1e-16 (846,054 rows compared). The result is identical to the committed `equiv_precue_state.csv` (difference 0.0).

## Numbers

About 110 numbers compared against the tables (sections 1 to 7, the n table, the old-vs-new table, equivalence text). Everything matches except:

| Line (document) | Stated | Table |
|---|---|---|
| Section 3, seconds vs trials | "trials add nothing to seconds (−0.001, 9/15)" | true for free kernels (`both_fir − sec_fir` −0.0006, 9/15, p 0.93). For the exponential model `both_exp − sec_exp` is **+0.014, 15/15, p 0.0001** (`svt_cv_comparisons.csv`). The text omits it. |
| Section 5(a), last bullet | "NE and ME: no tercile difference within the previous outcome" | ME after an unrewarded outcome: high − low Q +0.043 (10/15, p 0.048) in `s5_raw_tercile_summary.csv` |
| Section 5, history | "NE pre-cue weights are n.s." | R6 is +0.031 (9/9, p 0.004); R1 to R5 are n.s. |
| Section 2 | "NE and ME: the last outcome is enough" | NE streak curve: observed on predicted slope 0.93, r 0.54 for last-only against 1.07, 0.74 for the summed tails. The curve is noisy; "enough" is not tested. |

n table: 143,839 trials, 296 sessions, 15 mice; responded 134,512; usable 133,351 and 132,257; engaged 132,139; RT ≥ 30 ms 131,561. Section 5: 111,805 trials and 329,162 rows; 325,208 rows with every covariate (165,767 + 48,980 + 110,461). `s5_rows.parquet` has 329,162 rows with 3,954 flagged `s5_ok` false (2,013 + 597 + 1,344); 329,162 − 3,954 = 325,208. Subtractions agree with `counts.csv`. The 10 poor-fit sessions: stated as kept in sections 1 to 4 and dropped in 5; not re-derived.

## Statistics and logic

- **Unit.** Session → site → mouse; Wilcoxon over mice (15 DA and ME, 9 or 10 NE). No pseudo-replication found. The smallest possible p is 6.1e-5 (15 mice) and 0.004 (9 mice).
- **Held-out tail (leakage).** In `impulse_mouse` the folds are `rng.permutation(sessions) % 5` within mouse × region; the kernel for a session's fold is fitted on the other four folds (`fold != f`), and `fold_tails` applies `fold_ker[fold_of[session]]` to that session's own event matrices. So the covariate of a trial comes from a kernel fitted without its session: no leakage of the current session. The event matrix of trial i holds only trials before i with outcome before go cue − 1 s (`events`: `j = arange(i)[::-1]`, `ev_t[j] < cue[i] − 1`), also when the reference time is outcome + 1 s (the window centre). So the current trial's outcome is not in its own tail. I did not rerun the perturbation test (change one session's signal, see the other sessions' tails stay put); I read the code path. Caveat: sessions of one mouse are not independent (same animal, same days), so "held-out by session" is not held-out by day; the fit uses the same mouse's other sessions.
- **Identity.** `check_s6_stats.py` refit 36 site-sessions (12 per signal) by numpy lstsq with and without covariates: slopes agree with `s5_slope_fits.csv` to 2e-16; change in the unrewarded RPE slope equals −Σ(covariate gain × covariate's slope on RPE) to 8e-15 (also the stored max residual is 1.5e-14, 1.1e-12 for the τ 3 s set).
- **Collinearity of "lags + elapsed" with RPE** (unrewarded rows, within site × session, with `trial_frac`; R² of RPE on the set, mouse means): lags + elapsed 0.76 (ME), 0.81 (NE), 0.76 (DA); the held-out tail alone 0.27 (ME), 0.15 (NE), **0.48 (DA)**; `trial_frac` alone 0.05. So the document's statement is quantified and right for lags. But the tail is also strongly collinear with RPE for DA (R² 0.48), so "less collinear" holds only against the lags and not for DA in absolute terms. That the tail removes 85 % of the DA slope while it removes 55 % of NE's (small, n.s. anyway) is partly this collinearity times the size of the tail's gain. The held-out fitting protects against overfitting the session, not against collinearity.
- **"Seconds, not trials".** The exponential comparison (+0.043, 15/15) has the same parameters in both models (3 amplitudes, 1 τ, trend). The free-kernel comparison (+0.052) does not: 16 knots × 3 = 48 seconds parameters against 13 × 3 = 39 for trials. It is held out, so a parameter surplus cannot inflate it, but the document should use the exponential number first. The trial exponential is scaled on `Ln − 1`, fair. Counter-finding: trials add to the exponential seconds model (+0.014, 15/15). So the clock is not purely seconds; "seconds, not trials" should read "seconds carries most of it, trials add a little for the exponential". For log RT the clocks tie (+0.005 to +0.006, p 0.08 to 0.12): "tie" is right, an equal-evidence statement at 15 mice.
- **Section 4, "the DA–RT relation is the tail's".** Pre-cue DA × log RT r −0.126 (15/15). Minus the exponential tail: −0.042 (13/15, p 0.0006), minus the tail + response size: −0.027 (12/15, p 0.02). Only with tail + response size + 2-back it is −0.008 (9/15, p 0.42). So the tail accounts for two thirds of r, and the rest needs two more covariates, one of which (2-back reward) is itself reward history. n.s. at 15 mice is not absence. Also the figure title (`fig4_rt.png`) states the claim without the qualifiers. Say "most of the relation (two thirds with the tail alone, all with tail + response + 2-back)".
- **Section 5 headline "DA: yes, mostly".** 85 % of the DA slope goes with the tail as covariate, leaving −0.079 (12/15 mice still negative, p 0.001). With the tail subtracted from the level (gain fixed at 1) −0.029 (n.s.). The two versions leave different residuals; the document lists both but the headline uses the second. Alternative not stated in the headline: the tail is built from reward times, Q is built from reward history, so "tail explains Q dependence" cannot separate value from recency of reward. The document's "What else" line says this; keep it in the answer line.
- **Sensitivity to τ.** The DA slope moves from −0.36 (τ 3 s) to +0.01 (τ 20 s). The answer depends on the tail's shape and not only on the seconds-vs-trials choice. Present as stated; fine.
- **ME "all baseline".** "its change slope is all baseline" (post slope 0.004): after tail removal the post slope is +0.158, so "all baseline" is the raw reading; wording.
- **Absence claims.** "NE: no tail" (held-out R² 0.010, kernels ±0.05) is a null at 10 mice with noisy per-mouse kernels (first knot N: +0.18 ± large); "no reliable difference" is a better phrase. "NE: little to explain" (slope −0.11, p 0.10, n = 9) is the same.
- **Alternative-explanation lines**: present in sections 1 to 5 and in the choices; missing in section 6 and for the "streaks are summed tails" result beyond one line. The ME and lick confound of the DA tail is covered (licks halve the 5 to 10 s kernel).

## Figures

Read all nine PNGs of `figures/stage6/`.
- Colours as the convention: DA blue, NE vermillion, ME dark grey, rewarded orange, unrewarded grey. In `fig2_kernels.png` "no response" is light blue (not in the convention, legend present).
- **n is not in any panel or legend** (15 DA, 10 NE, 15 ME mice; 9 NE mice in section 5). The titles say "mean ± SEM over mice" only. Add n to panel titles.
- `fig4_rt.png` left title "RT relation is the tail's" over-claims (see above); right title says "carry similar information" while Q_chosen (0.076) beats the tail (0.062).
- `fig5_carryover.png`, `fig5b`: bars show mean ± SEM with mouse dots; fine. `fig5c` has a legend over data free area. `fig6`: right panel has no error bars and median over mice (the text says median).
- Axis labels and units present (z, s).

## Wording

"The DA–RT relation is the tail's"; "DA: yes, mostly"; "trials add nothing to seconds" (omits the exponential +0.014); "NE: no tail"; "n.s." used for p 0.055 (NE tail covariate) without the p; "ME: ... all baseline".

## File length and a split

`precue_state.py` is 3,305 lines. Rough section sizes: loading and trial tables 240 to 710 (470), impulse engine (design, events, tent, `impulse_mouse`, `fold_tails`) 530 to 950, last-outcome tail 1000 to 1300 (300), seconds vs trials 1365 to 1543 (180), kick scaling 1543 to 1809 (270), tail parts and tail vs Q 1809 to 2048 (240), licks and ME events 2048 to 2178 (130), elapsed time 2178 to 2358 (180), response by previous outcome 2358 to 2531 (170), section 5 2565 to 2796 (230), plots 3002 to 3305 (300).
A split that respects "supp may not import main": move the **impulse engine** (design, `events`, `tent`, `fir_block`, `exp_block`, `demean`, `lsq`, `folds`, `session_inputs`, `impulse_mouse`, `fold_tails`, about 420 lines) into a new `shared/impulse_tail.py` (it is generic: events in time, tent basis, held-out by session; stage 4 or later work could use it). Then move kick scaling, tail parts, licks and ME events, elapsed time and response by previous outcome (about 1,000 lines, all supporting) into `precue_state_supp2.py` (or into the existing supp), importing the shared engine. The main file falls to about 1,900 lines. The existing supp reads the main tables only, so it needs no change. Cost: the equivalence script imports the moved functions by name; update the import paths and rerun it.

## Findings (sorted)

**Blocking**
- None.

**Should fix**
1. Section 3: "trials add nothing to seconds" omits `both_exp − sec_exp` +0.014 (15/15). Report both and soften "seconds, not trials" (`stage6_precue_state.md` section 3).
2. Section 4 and `fig4_rt.png` title: "the DA–RT relation is the tail's" is two thirds with the tail alone (−0.042, 13/15, p 0.0006) and needs tail + response size + 2-back to reach −0.008. State both.
3. Section 5: state that RPE is collinear with the tail for DA too (R² 0.48), so the tail's 85 % is gain times collinearity. Keep the "recency of reward, not value" line in the answer, not only in "What else".
4. Equivalence: the committed 104/104 predates the final `precue_state.py` by minutes (see above); rerun `--only new compare` after the last commit and commit that CSV. (My rerun is in the section above.)
5. Supp `plot_*` signatures `(ax, res)` against the contract `(tables, ax=None)`.
6. Add n to every figure.

**Minor**
- ME tercile difference after an unrewarded outcome is p 0.048 (stated as none); NE pre-cue R6 weight p 0.004 (stated n.s.).
- Wording: "all baseline", "n.s." for p 0.055, "NE: last outcome is enough".
- CLI flag `--out` against `--out-dir` in stage 3.
- File length: split above.
- The document says outcomes "before the current go cue"; the code uses before go cue − 1 s (the events docstring says so).

## Verdict

Accept with the fixes above. Code, tables, figures and the old-vs-new equivalence reproduce exactly (135 tables, difference 0.0). The held-out tail is fitted without its own session and cannot see the current outcome; the identity holds to 1e-14. The claims that are stronger than the tables are the "seconds, not trials" and "relation is the tail's" statements.

## Not checked

The old code run live (only its stored live outputs compared). The perturbation test of the held-out tail (read, not run). Sections 3 kick scaling, tail parts, elapsed time, licks and ME events and the supp fip_19 numbers were checked for identity with the old code (equivalence) and about 15 numbers each, not re-derived. The 10 poor-fit sessions. Side-camera ME check. The mediation tables in supp (8 % indirect) were not recomputed.
