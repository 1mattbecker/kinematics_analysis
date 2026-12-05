# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this is

A Code Ocean capsule (branch `rachel_analysis`) for the DA/NE paper figures (dopamine / LC-axon calcium fiber photometry in dynamic-foraging mice). Python 3.12; the environment is pinned in `environment/Dockerfile`. There is no test suite, linter or build step.

## Commands

- Reproducible run: `cd code && bash run` → `python -u run_capsule.py`. It reads `/data/aggregate_data/df_{curation,sess,qc}*.csv` and writes `/results/df_*_agg.csv`. Paths are absolute (`/data`, `/results`).
- Figure and exploratory work is done in notebooks under `code/exploratory/`. Notebooks import `shared` and `analysis`, so run them with `code/` as the working directory or on `sys.path`.
- `code/run` has a commented-out `test_misconnects.py` line. That script and `plot_data_curation_stats.py` exist only as stale `__pycache__` entries.

## Architecture

- **Data** (`/data`, gitignored, mounted by Code Ocean):
  - `DANE_bilateral/` is the attached dataset. It holds per-subject folders (`<subject>/<subject>_<date>` session dirs) plus per-subject `df_curation_*`, `df_sess_*`, `df_qc_*` CSVs and `*_agg.csv` rollups.
  - `aggregate_data/` is a separate data asset of per-subject CSVs.
- **`code/run_capsule.py`**: concatenates the per-subject CSVs by filename prefix. For `df_curation` it groups by `(session_id, fiber)`, takes the first value of each other column, ANDs the `keep` flag across files and records the contributing files in `source_file`.
- **Layout (merged with the group)**: `code/shared/` = config, style, session keep/drop rules and FIP summaries; `code/analysis/` = `.py` analysis promoted from exploratory, using `shared` for aggregation and style, each with a `main()` that writes figures and intermediate assets to `/scratch`; `code/fig/` = final figure scripts that call `analysis`; `code/exploratory/` = shareable notebooks, kept on each person's own branch.
- **`code/shared/config.py`** holds dataset facts only: `REGION_MAP`, channel and region order, `MIN_SESSIONS`, `N_BOOT` and `SEED`, plus name normalizers.
- **`code/shared/style.py`** holds presentation only. Color is the region family, and marker is the hemisphere (filled circle = L, hollow triangle = R). It raises at import if its channel keys differ from `config.REGION_MAP`, so add a new channel to both.
- **`code/shared/selection.py`** decides which sessions and sites go into an analysis. Session table: one row per session × channel (`ses_idx, subject_id, channel, has_<group_col>`), no traces. `session_table(nwbs)` reads loaded sessions; `session_table_from_asset(root)` reads only the channel names and group columns from the asset folders (same result, faster). `add_channel` adds a channel that is not in `df_fip`, such as motion energy, so it goes through the same site rule. Keep/drop and counting rules: `has_group_data`, `usable_nwbs`, `build_site_inventory` (takes loaded sessions or a session table). Their defaults come from `config` (`MIN_SESSIONS`, `REGION_MAP`, `CHANNEL_ORDER`). Pass `group_col=None` to skip the RPE-data requirement.
- **`code/shared/fip_summary.py`** holds the FIP ETR code: `compute_site_etr` (keeps per-session means), `bin_labels_from`, the long-form ETR frame helpers, `group_summary` (average of site averages), and `psth_by_site` / `assert_matches_upstream`, which call the upstream plot function. It imports the keep/drop rules from `selection`.
- **Promote into `shared/` only when a second analysis needs it.** Code used by one figure stays in that figure's `analysis/` module. The per-trial metric summaries (`summarize_trial_metric`, `pool_trial_metric`) live in the psth module for that reason.
- **`code/analysis/psth_by_subject_and_group.py`** holds per-figure choices (the `RPE_GROUP_COL`, `ALIGN_COL`, `PSTH_WINDOW` constants) and the figure assembly. It computes PSTH and baseline panels per site, then pools them to region level. Keep/drop rules come from `shared/selection.py` and ETR/group summaries from `shared/fip_summary.py` (both moved out of `rachel_analysis_utils.plot_utils`); the low-level plot helpers live in this module. Per-figure choices stay with the analysis module.
- **External code** is installed editable under `/src`: `rachel-analysis-utils`, `aind-dynamic-foraging-basic-analysis`, `aind-dynamic-foraging-data-utils` and `aind-bwnm-fiber-data-curation-utils`. These are listed in `pyrightconfig.json` extraPaths and are also added as working directories. Several are pinned by commit through `ENV` in the Dockerfile, so a change there means a rebuild.

## Gotchas

- **Channel naming**: `df_fip['event']` has bare names (`latNAcc(L)-DA`). `config.REGION_MAP`, the style dicts and `df_bg['channel']` use a trailing underscore (`latNAcc(L)-DA_`). A raw lookup silently misses. Always go through `cfg.fip_key` / `cfg.style_key`; the latter raises on an unknown channel. `split('_dff')[0]` is a no-op here.
- **Ragged channel coverage**: no subject has all five channels. Get the channels from `cfg.channels_in(nwb)` (it reads `df_fip['event']`), never from `df_trials` columns, which can contain baseline columns for unrecorded channels.
- **Sites**: a site is one `(subject, channel)` pair (`cfg.site_id`). The group-level SEM is over sites, so n_sites exceeds n_mice. Sites with fewer than `MIN_SESSIONS` (5) sessions are dropped.
- **RPE bin labels**: they include the literal `'-0.0'`. Read them from `.cat.categories` and never hand-write them.
- **Signal columns**: PSTHs use `data_z_norm` (baseline removed). Baseline panels use `data_z` (baseline kept).
- **Session IDs** are `<subject>_<date>`; use `cfg.subject_of` to split them.

## Working conventions

- **Notebook edits**: when asked to change a notebook, touch only the cells the request concerns. Never delete or rewrite existing cells that are unrelated to the requested change.

- **Usage block in analysis modules**: every `analysis/*.py` file carries a comment block above its `__main__` entry point showing how to run it. Cover the CLI (`cd code && python -m analysis.<module> ...`) and a notebook call, with the all-subjects default plus subject and region subsets, the valid values for each argument, and where outputs go (`/scratch` by default). Copy the block in `analysis/psth_by_subject_and_group.py`.

## Integration goal

The code is being merged with the group's shared layout (`shared/`, `analysis/`, `fig/`, `exploratory/`; see Architecture). Dataset facts go in `shared.config`, session/site selection and keep-drop rules in `shared.selection`, presentation in `shared.style`, and analysis modules use both rather than redefining them. Exploratory notebooks stay on each person's own branch.
