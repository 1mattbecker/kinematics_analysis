# code/dane — DA/NE paper modules (staging area)

Mirror of `da-ne-paper-figures/code/` (`shared/`, `analysis/`, `fig/`), built here first and
copied there when a module is ready. Plan, status and ownership rules: `docs/dane_movement_plan.md`.
That repo's conventions: `UPSTREAM_CLAUDE.md`.

Run from this folder, as modules:

    cd code/dane
    python -m analysis.movement_responses --data-dir /root/capsule/data/DANE_bilateral/ \
        --me-root /root/capsule/data/fip_motion_energy_aligned --out-dir /root/capsule/scratch/dane

---

## Layout after the 2026-12 reorganization (in progress on `remote/dane-consolidation`)

Agreed with Matt 2026-12-10. Science and stage order: `docs/dane_consolidation.md`. Status: the
"Reorganization status" table in `docs/dane_movement_plan.md`.

### Six entry points

| `analysis/` file | Stage and question | Takes over |
|---|---|---|
| `signals_overview.py` | 1. What do DA, NE and movement look like? | `me_task`, `movement_responses`, trace panels of `task_responses`, M-16 scripts |
| `signal_relations.py` | 2. How do the signals relate, and through which movement? | `signal_correlation`, M-14 and M-17 scripts; `transients` as a supporting section |
| `encoding_model.py` | 3. How much of each signal and of their covariance is task, how much movement? | `task_regression`, `residual_coupling`, kernel fitting of `iti_kernel_*` |
| `outcome_coding.py` | 4. Does reward, value and RPE coding survive movement? | `rpe_coding` §1, 2, 6 and step 3, `reward_history_movement`, `lick_matched_outcome*`, `rpe_slope_timecourse`, RPE test of `iti_kernel_*`, check `c1`; `rpe_decoding` as a supporting section |
| `trial_coupling.py` | 5. Do DA and NE co-vary beyond task and movement? | `rpe_coding` §3–5, `task_coupling`, `task_coupling_timing` |
| `precue_state.py` | 6. Pre-cue state (its own result; presented on its own) | `precue_state` and the M-12 scripts in `docs/dane_ports/` |

### Rules for an entry point

- **Imports:** `shared/*` and external libraries only. No analysis file imports another analysis file.
  `fig/fig_<name>.py` stays about 10 lines and calls `main`.
- **Not to be edited here** (upstream-owned): `shared/config.py`, `shared/style.py`, `shared/selection.py`,
  `shared/fip_summary.py`, `analysis/psth_by_subject_and_group.py`, `fig/fig_psth_by_subject_and_group.py`.
- **Shape:**
  - `Settings`: a frozen dataclass holding every analytic choice of the entry point (windows, baseline
    convention, covariate sets, nuisance terms, selection rule, thresholds). `LEGACY` instances reproduce the old
    modules' choices.
  - `run(settings=Settings(), data_dir=..., me_root=..., table_dir=..., sections=None, n_jobs=4)` returns a dict
    of tidy DataFrames and does no plotting. Every table that involves a filter has its counts in a
    `counts` table (sessions, sites, mice, trials before and after each filter).
  - `plot_<what>(tables, ax=None)` for each panel.
  - `main(out_dir=..., ...)` writes `<out_dir>/<name>/`: tables (parquet or CSV), PNG figures, `settings.json`.
  - Usage block above `__main__` as in `UPSTREAM_CLAUDE.md`.
- **Sections.** Each entry point is divided into named sections, each marked `primary`, `sensitivity` or
  `supporting`. Supporting sections keep interesting results and validations for the supplement; nothing
  with a finding is dropped. If a file would pass ~2,500 lines, its supporting sections may go in
  `analysis/<name>_supp.py` (same import rule).
- **Shared code** (used by two or more entry points):
  - `shared/trial_model.py`: the trial-level fit (outcome + expectation within outcome + pre-cue terms +
    movement terms + nuisance; by window or by lag; lagged-reward variant) and the session → site → mouse
    summary with Wilcoxon over mice.
  - `shared/matching.py`: coarsened exact matching within session × outcome.
  - `shared/task_model.py`: continuous-time design; gains a sample mask and the raised-cosine basis.
  - `shared/movement_kernel.py`: the between-trial movement kernel (fit and window prediction).
  - `shared/trial_table.py`: the S-4 trial table. All windows are kept.

### Agreed defaults (2026-12-10)

| Choice | Primary | Beside it, always | Sensitivity |
|---|---|---|---|
| Outcome window | 0–2 s, with early 0–0.5 s and late 0.5–2 s as its split | — | 0.33–1 s, 0.33–1.5 s, data-driven window |
| RT as nuisance | without RT (`trial_frac` only) | with RT | — |
| Baseline | pre-cue level, post-outcome level and change reported as a triple for Q, RPE and history | pre-cue level as a covariate | — |
| ME as a trial covariate | two terms: post-outcome level and pre-cue level | — | window minus pre-cue as one term (legacy) |
| Display for Q, RPE, history | slope over time on the unsubtracted signal, before the cue through the outcome | — | — |
| ME trace | bottom camera, whole frame, floor ÷ SD | — | side camera, one check per stage |
| Licks | lick rate (continuous); lick count in the window (trial); 40 ms refractory (stage 2 does not apply it; stated there) | — | bout length |
| ME onsets | upward crossing of z 2.5 on the z-scored 100 Hz bottom-camera ME, ≥ 30 ms above, at most one per 0.5 s (`ME_ONSET_KW`, `shared/motion_energy.py`) | — | — |
| Expectation | RPE from the behaviour model, within outcome | — | lagged rewards |
| Selection | site rule for one signal; pair rule for coupling; methods compared on identical rows | — | — |
| Aggregation | session → site → mouse; Wilcoxon over mice; mice positive reported | — | hierarchical bootstrap |

Colours come from `shared/style.py`: DA blue, NE vermillion, ME dark grey. This is the reverse of the kinematics repo's
FIP notebooks (DA vermillion, NE blue).

### Equivalence and retirement

- `docs/dane_reorg/equiv_<name>.py` runs the old module(s) and the new entry point with `LEGACY` settings on
  the same rows and writes `docs/dane_reorg/equiv_<name>.csv`: one row per compared table and column, with
  the largest absolute difference. Expected ≤ 1e-10 where the code path is the same; any larger difference
  is explained in the stage's results document.
- Where a default changed, the results document tabulates each headline number under the old and the new
  default.
- Old modules stay in place and importable until equivalence is checked. They are then moved, with history,
  to `analysis/legacy/` and `fig/legacy/` in one step by the orchestrating session, not by the port.
- Results documents: `docs/dane_results/stage<k>_<name>.md`, written from raw observation to model, with n
  at every filter, one alternative explanation per result, the choices made, and the step reports
  (`docs/dane_ports/`) each draws on.
- Outputs during the reorganization: `/root/capsule/scratch/dane/reorg/<name>/`.
