# S-9: shared consolidation of duplicated helpers

Branch `remote/dane-s9-shared-consolidation`, from `origin/remote/dane-movement` at `d6c3e9a`.
Code that two or more ported modules had copied now lives in `code/dane/shared/`. **Verdict:
no number changed.** Every output table of every affected module is bit-identical before and
after the move (max |diff| = 0). The old and new functions give equal results on real traces.
The site lists are identical on `DANE_bilateral` and on the 3ch asset.

Check script: `docs/dane_ports/s9_consolidation_check.py`. Its outputs are in
`/root/capsule/scratch/dane/s9/` (`s9_check_tables.csv`, `s9_check_functions.csv`,
`s9_check_sites.csv`, `s9_site_lists_bilateral.csv`, `s9_check_merged_m4_njobs2.csv`), with
the run logs in `logs_before/` and `logs_after/`. The module outputs themselves (`before/`,
`after/`, `merged/`, 70 MB) were deleted after the check. To redo it, run
`scratch/dane/s9/run_all.sh` / `run_rest.sh` (pre-S-9 code in `scratch/dane/s9/code_before/`),
then the check script.

## 1. What moved where

| Old location (copies) | New function | Signature |
|---|---|---|
| `signal_correlation.norm_xcorr`, `residual_coupling.norm_xcorr` | `shared.signal.norm_xcorr` | `(a, b, fs, maxlag=3.0) -> (lags_s, r)`; + lag = `a` later |
| `signal_correlation.circular_xcorr`, `residual_coupling.circular_xcorr` | `shared.signal.circular_xcorr` | `(a, b) -> r at every circular shift` |
| `signal_correlation._shifts`, `residual_coupling._shifts` | `shared.signal.circular_shifts` | `(n, fs, n_shift, min_shift_s, rng=None)`; `rng=None` → `default_rng(0)` as before (both modules had `SEED = 0`) |
| `residual_coupling.band_corr_with_null` (only copy with `shifts=`) | `shared.signal.band_corr_with_null` | `(a, b, fs, bands, min_shift_s=120.0, n_null=200, rng=None, shifts=None)` |
| `signal_correlation._zscore`, `residual_coupling._zscore` | `shared.signal.zscore` (already there, same code) | `(y, ddof=1)` |
| `signal_correlation.shift_p` / `shift_z`, `transients.shift_p` / `shift_z` | `shared.stats.shift_p`, `shared.stats.shift_z` | `(obs, null) -> float` |
| `movement_responses.select_sites` (M-2), `task_regression.select_sites` (M-3) | `shared.sites.select_sites_with_me` (new file) | `(table, me_ok, subjects=None, min_sessions=None, need_me=True, me_channel=None, region_map=None, channel_order=None, regions=None, detail_log=False, log=None) -> (sites, load_rows, chans)` |

What stays in the modules, so that the public API does not change:

- `signal_correlation` imports `norm_xcorr`, `circular_xcorr`, `shift_p` and `shift_z`, and
  they stay in its `__all__`. **`_shifts` stays importable as an alias**,
  `_shifts = su.circular_shifts`, with the same arguments in the same order. The parallel M-4
  code on `remote/dane-final-runs-1` calls `_shifts` by name, so it keeps working after both
  branches merge. In this file I changed only helper definitions, imports and two docstring
  lines. The run loop, `main` and argparse are untouched.
- `residual_coupling` imports `norm_xcorr` and `circular_xcorr`. Its `band_corr_with_null`
  is now a one-line wrapper around the shared function. The wrapper keeps the module's public
  signature, including the default `bands=BANDS`; the shared function, like the flat original,
  takes `bands` with no default. `draw_shifts` now calls `su.circular_shifts` and draws the
  same values in the same order.
- `transients` imports `shift_p` and `shift_z`, which stay in its `__all__`.
- `movement_responses.select_sites` and `task_regression.select_sites` keep their
  signatures. Each is now a single call to `select_sites_with_me`.

The rule went into a new `shared/sites.py` rather than `shared/pairs.py`. `pairs.py` holds the
pair rule (same-side DA + NE, one side per animal), which is a different selection.
`shared/selection.py` is upstream-owned and is not touched.

## 2. Differences between the copies, and how each caller's behaviour was kept

**Correlation helpers.** The code was identical. Only the docstrings differed, and the merged
docstring now carries both texts. One real difference: only M-6's `band_corr_with_null`
accepted `shifts=`. With `shifts=None` it is exactly the flat version, so both callers are
reproduced.

**`select_sites` (M-2 vs M-3).** There are three differences. Each one is now an argument of
`select_sites_with_me`.

| | M-2 `movement_responses` | M-3 `task_regression` | Argument |
|---|---|---|---|
| Which sessions count toward a site's minimum | `need_me` argument (default True = only sessions with usable ME; False = all sessions with the channel; only the ME count is logged) | always only sessions with usable ME | `need_me` |
| ME as a site | yes: `add_channel` adds `ME-BottomCamera` to every ME session. It becomes a site (region "ME") through `SITE_REGION_MAP` / `SITE_CHANNEL_ORDER`, and its rows are left out of `load_rows` | no | `me_channel`, `region_map`, `channel_order`, `regions` |
| Log (`counts.csv`) | candidate row: "candidate sites (animal x channel, incl. ME)" | two more rows ("  session x channel rows", "  session x site fits"); candidate row without "incl. ME" | `detail_log`, and the label follows `me_channel` |

There is one small code-level difference. M-2 dropped the ME rows with
`channel != ME_CHANNEL`; the shared function drops `channel != cfg.fip_key(me_channel)`, the
spelling `add_channel` writes. The two are the same for `ME-BottomCamera`, and the check shows
equal `load_rows`.

Site lists on `DANE_bilateral` + `fa56230e`. Old and new are identical in every case:

| Selection | Sites | Animals | Sessions read | Sites by region |
|---|---|---|---|---|
| M-2, `need_me=True` (default) | 51 | 15 | 258 | ME 15, PL 10, latNAcc 24, medNAcc 2 |
| M-2, `need_me=False` | 53 | 15 | 296 | ME 15, PL 12, latNAcc 24, medNAcc 2 |
| M-3 | 36 | 15 | 258 | PL 10, latNAcc 24, medNAcc 2 |

(M-3's 36 sites match its report.) The check also covers the 3ch asset, and a subject subset
with `min_sessions=3`, for both modules. In every case the sites, `load_rows`, `chans` and the
log are equal.

## 3. Before/after comparison

**Before** is the code at the branch point, copied to `scratch/dane/s9/code_before/`.
**After** is this branch. Both ran on the 3ch check input (`DANE_3channels_curated` +
`fip_motion_energy_aligned`), with the commands in each module's report in this folder:

- M-2: sites rule, and pairs on the notebook window;
- M-3: sites rule, and pairs on the notebook window;
- M-4: notebook window;
- M-5: notebook window;
- M-6: notebook window, 4 jobs.

Each cell below is the max |diff| over the numeric cells of that run's tables. In every table
the shape, columns, NaN pattern and text cells are also equal. The per-table rows are in
`s9_check_tables.csv`.

| Module | Run | Tables compared | max \|diff\| |
|---|---|---|---|
| M-2 `movement_responses` | pairs, notebook window | 3 (counts, numbers, responses_by_animal) | 0 |
| M-2 `movement_responses` | sites | 5 (counts, numbers, responses_by_animal, responses_by_site, sites) | 0 |
| M-3 `task_regression` | pairs, notebook window | 9 (incl. sessions 66x43, kernels 24516 rows, example_predictions) | 0 |
| M-3 `task_regression` | sites | 9 (incl. sessions 319x43, kernels_sites 69462 rows) | 0 |
| M-4 `signal_correlation` | notebook window | 11 (incl. sessions_da_ne, sessions_pairs, xcorr and coherence curves) | 0 |
| M-5 `transients` | notebook window | 16 (incl. large_transients.parquet, 71350 rows) | 0 |
| M-6 `residual_coupling` | notebook window | 11 (incl. sessions, bands, cov_*, xcorr_curves) | 0 |

**Direct function test.** The old copies were loaded from `code_before/` and run next to the
new functions on four 3ch sessions (DA, NE and ME traces). Every result has max |diff| = 0:

- `norm_xcorr` (both copies, also with the default `maxlag`);
- `circular_xcorr` (both copies);
- `_shifts` (both copies, and with `rng=None`);
- `xcorr_shift_null`;
- `coherence_shift_null` (20 shifts);
- `band_corr_with_null`: with `rng`, with pre-drawn `shifts=`, with the module defaults, and on DA x ME;
- `draw_shifts`;
- `shift_p` / `shift_z` (the M-4 and M-5 copies), including edge cases: an empty null, a single value, and NaNs.

**Merge test with `remote/dane-final-runs-1`.** I merged their branch into this one in a
throwaway clone (`git merge --no-commit --no-ff`; not pushed). It merges cleanly: the
auto-merge of `signal_correlation.py` had no conflicts. Their new `compute_da_ne` /
`compute_pairs` call `_shifts`, which resolves to the alias. The merged code imports and runs.
The merged M-4 run with `--n-jobs 2` is identical to the serial "before" run (§3b).

## 3b. Merge test with the parallel M-4 (`remote/dane-final-runs-1`)

The merged code ran M-4 on the 3ch input, notebook window, with `--n-jobs 2`, from the
throwaway clone. Compared with the serial "before" run, all 12 tables are equal: max |diff| =
0, with the same shapes, NaN patterns and text cells
(`scratch/dane/s9/s9_check_merged_m4_njobs2.csv`). Merging their branch first and then this one
should therefore need no fix.

Their `final_runs_1_m4_identity.py` calls `DataFrame.to_markdown`, which needs `tabulate`. That
package is not installed in this image, so I ran the comparison with this check's
`check_tables` instead.

## 4. Other duplicates found (not moved)

I compared the AST of every function in `code/dane/analysis/*.py` and `shared/*.py`, ignoring
docstrings. Besides the helpers above:

| Function | Identical in | Why not moved |
|---|---|---|
| `_roots` | all 6 ported modules | I/O helper of 2 lines; moving it touches every module |
| `print_log` | movement_responses, residual_coupling, signal_correlation, task_regression, transients (`me_task`'s differs) | same reason |
| `_style_ax` | all 6 | plotting; style belongs in `shared/style.py`, which is upstream-owned |
| `plot_mean_sem` | movement_responses = signal_correlation; task_regression = transients (two versions) | plotting; the two versions differ (`ls` argument) |
| `animal_traces` | movement_responses, transients | same text, but each uses its own module's `ETA_LAGS`, so it is not exactly equal in behaviour |
| `select_pairs`, `load`, `strip_by_measure`, `_row`, `_signals`, `_regions`, `_save`, `per_animal`, `plot_xcorr`, `plot_coupling` | several modules | same name, different code |

## 5. Choices I made

| Choice | Alternative | Matters? |
|---|---|---|
| The ME site rule goes in a new `shared/sites.py` | Add it to `shared/pairs.py` | Naming only |
| Each difference between the two `select_sites` copies is an argument (`need_me`, `me_channel` + region map / order / regions, `detail_log`). M-3's extra log rows are kept | Unify the logs | Unifying would change `counts.csv` for one module, so I kept both |
| `residual_coupling.band_corr_with_null` is a one-line wrapper with `bands=BANDS` | Give the shared function a default band set; or drop the module name (breaks its public API) | No numbers |
| The shared `band_corr_with_null` keeps the flat signature and adds `shifts=` at the end; `n_null` is ignored when `shifts` is given | Make `shifts` the only way | No |
| `_shifts` is renamed `circular_shifts` in `shared.signal`, with a `_shifts` alias kept in `signal_correlation` | Keep the private name in shared | No; the alias keeps the parallel-M-4 branch working |
| `shift_p` / `shift_z` moved to `shared.stats` (trivial and exactly equal) | Leave them | No |
| `_roots`, `print_log`, `_style_ax`, `plot_mean_sem`, `animal_traces` not moved | Move the exactly-equal ones | No; it is churn across every module |
| The direct test fills NaN with 0 before the FFT and band filters (the same input goes to old and new) | Use only NaN-free sessions | No |
| Proof on the 3ch check input plus the site lists on DANE_bilateral, not full DANE_bilateral module runs | Rerun every module on DANE_bilateral | Low: the changed code paths are identical function by function |
