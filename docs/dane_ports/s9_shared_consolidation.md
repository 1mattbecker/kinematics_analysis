# S-9: shared consolidation of duplicated helpers

Branch `remote/dane-s9-shared-consolidation` (from `origin/remote/dane-movement` at `d6c3e9a`). The full report (what moved, before/after table, choices) is to be written when the
work resumes.

## Status (paused)

Paused 2026-12-05 at Matt's request.

### Done (committed in the WIP commit)

- `shared/signal.py`: added `norm_xcorr(a, b, fs, maxlag=3.0)`, `circular_xcorr(a, b)`,
  `circular_shifts(n, fs, n_shift, min_shift_s, rng=None)` (was the private `_shifts` in both
  modules) and `band_corr_with_null(a, b, fs, bands, min_shift_s=120.0, n_null=200, rng=None,
  shifts=None)`. Bodies are the modules' copies unchanged (lag convention kept:
  `norm_xcorr(a, b)` peaks at + lag when `a` is later). The `_zscore` copies are replaced by
  `shared.signal.zscore` (same code).
- `shared/stats.py`: added `shift_p`, `shift_z` (identical copies in `signal_correlation` and
  `transients`).
- `analysis/signal_correlation.py` (helper definitions and imports only, plus two docstring
  lines; run loop untouched): copies of `_zscore`, `norm_xcorr`, `circular_xcorr`, `_shifts`,
  `shift_p`, `shift_z` deleted, imported from `shared`; names stay in `__all__`.
- `analysis/residual_coupling.py`: copies deleted; `band_corr_with_null` is now a one-line
  wrapper that keeps the module's public signature (default `bands=BANDS`) and calls the shared
  one; `draw_shifts` uses `su.circular_shifts` (same draws, same order).
- `analysis/transients.py`: `shift_p`, `shift_z` copies deleted, imported from `shared.stats`.
- `shared/sites.py` (new): `select_sites_with_me(table, me_ok, subjects=None, min_sessions=None,
  need_me=True, me_channel=None, region_map=None, channel_order=None, regions=None,
  detail_log=False, log=None)`. **Not yet wired** into M-2 / M-3.
- Differences found between the two `select_sites` copies (each kept by an argument):
  1. M-2 has `need_me` (default True; False counts all sessions); M-3 always counts only ME sessions.
  2. M-2 adds ME as its own site channel (`add_channel`, `SITE_REGION_MAP`,
     `SITE_CHANNEL_ORDER`, regions incl. "ME") and drops the ME rows from `load_rows`; M-3 does not.
  3. M-3 logs two extra rows in `counts.csv` ("  session x channel rows", "  session x site
     fits"); the candidate-sites label differs (", incl. ME" in M-2).
- Duplicate scan (AST, docstrings ignored) of `analysis/*.py`: identical in ≥ 2 modules besides
  the above: `_roots` (6 modules), `print_log` (5; `me_task` differs), `_style_ax` (6),
  `plot_mean_sem` (movement_responses = signal_correlation; task_regression = transients),
  `animal_traces` (movement_responses = transients, but uses each module's `ETA_LAGS`). Not moved.

### Verified so far

- Imports of `signal_correlation`, `residual_coupling`, `transients`, `shared.sites` succeed.
- Nothing else verified yet; no after-runs.

### Before-runs (pre-edit code, copied to `/root/capsule/scratch/dane/s9/code_before/`)

Outputs in `/root/capsule/scratch/dane/s9/before/`, logs in `.../logs_before/`, all on
`DANE_3channels_curated` + `fip_motion_energy_aligned`:

| Run | Status |
|---|---|
| `m2_sites_3ch` (M-2, `--selection sites`) | complete |
| `m2_pairs_3ch` (M-2, `--notebook-window`) | complete |
| `m3_sites_3ch` (M-3, site rule, default window) | complete |
| `transients/` (M-5, `--notebook-window`) | complete |
| `signal_correlation/` (M-4, `--notebook-window`) | **stopped** at pause; rerun (~17 min) |
| `m6_3ch` (M-6, `--notebook-window --n-jobs 4`) | not started |
| `m3_pairs_3ch` (M-3, `--selection pairs --notebook-window`) | not started |

The runner is `/root/capsule/scratch/dane/s9/run_all.sh <code_dir> <out_dir> <log_dir>`
(5-6 processes, 1 BLAS thread each). Keep `code_before/` until the comparison is done.

### Next steps

1. Wire `movement_responses.select_sites` and `task_regression.select_sites` to
   `shared.sites.select_sites_with_me` (keep their signatures; M-2 passes `me_channel=ME_CHANNEL,
   region_map=SITE_REGION_MAP, channel_order=SITE_CHANNEL_ORDER, regions=SITE_REGIONS, need_me`;
   M-3 passes `regions=REGIONS, detail_log=True`). Drop the now unused `add_channel` /
   `build_site_inventory` imports.
2. Finish the before-runs from `code_before/`: M-4, M-6, M-3 pairs (only those, e.g. by hand
   with the lines of `run_all.sh`).
3. After-runs: `run_all.sh <worktree>/code/dane /root/capsule/scratch/dane/s9/after .../logs_after`.
4. Write `docs/dane_ports/s9_consolidation_check.py`: compare every CSV/parquet in `before/` vs
   `after/` (max |diff|, expect 0); direct equality of old (`code_before`) vs new functions on
   real session traces (norm_xcorr, circular_xcorr, band_corr_with_null with and without
   `shifts=`, xcorr/coherence nulls, shift_p/z); site lists of both `select_sites` old vs new on
   `DANE_bilateral` (M-2 with `need_me` True and False, M-3), incl. the logs.
5. Write the report sections (what moved, differences, comparison table, other duplicates,
   "Choices I made"); delete large intermediates in `scratch/dane/s9/`; commit and push.

### Choices so far

- Site rule in a new `shared/sites.py` rather than `shared/pairs.py`: `pairs.py` is the pair
  rule; the two rules are separate selections. Alternative: one `pairs.py` holding both. Matters
  only for naming.
- `residual_coupling.band_corr_with_null` kept as a one-line wrapper for its `bands=BANDS`
  default (the shared one, like the flat original, takes `bands` with no default). Alternative:
  a default band set in `shared/signal.py`. Does not change any number.
- `shift_p` / `shift_z` moved too (exactly equal, trivial); `_roots`, `print_log`, `_style_ax`,
  `plot_mean_sem` left in place (plotting/IO; would touch every module).
