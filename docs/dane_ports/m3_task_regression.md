# M-3 `task_regression`: port of `fip_14_task_model_variants.ipynb` and `fip_13_task_me_regression.ipynb` §1-3

_2026-12-05, branch `remote/dane-m3-task-regression` (off `origin/remote/dane-movement` `ee834ea`)._

**Short version.**

- **Exact match on the 3 mice whose input is attached.** On the 3ch mice (800886, 818585, 818586; 33
  sessions with ME), the module's output equals the notebooks' own code run on the same input. This covers
  every fip_14 per-session and per-mouse value, both nulls, every coefficient and the animal-mean kernels
  (max |diff| 0.0). fip_13 §1's R²s and coefficients match to ≤ 1e-12.
- **One thing differs by design.** fip_13 §1's shifted-ME null drew its own 10 shifts from its own
  generator. The module uses fip_14's null for the same model and span, so that null (and "vs null")
  differs by draws only: ≤ 7e-5 per mouse, against ME increments of 0.008–0.26.
- **Default run** (site rule, `DANE_bilateral` + `fa56230e`): 258 sessions, 15 mice, 36 sites, 557
  session × site fits.
  - ME adds ΔR² 0.24 to NE (PL) beyond events + licks, against 0.017 for DA (latNAcc).
  - RPE adds 0.004 (PL) and 0.012 (latNAcc) beyond the shuffled null. With ME in the model, that drops
    to 0.002 and 0.011.
  - All 9/9 PL and 15/15 latNAcc mice are positive.

## 1. What was ported, input, run

`code/dane/analysis/task_regression.py`, with the same structure as `movement_responses` /
`signal_correlation`:

- constants;
- selection and loading (`select_sites`, `select_pairs`, `load`);
- compute (`session_inputs`, `draw_nulls`, `normal_eqs`, `solve`, `all_r2`, `fit_session`, table builders);
- `run(recs, chans, sites, seed, n_jobs)`, which returns tidy tables and does no plotting;
- figure functions;
- `main(data_dir, me_root, out_dir, ...)`, which writes CSVs, then PNG (150 dpi) and PDF to
  `<out_dir>/task_regression/`.

There is also a usage block and argparse. `code/dane/fig/fig_task_regression.py` calls `main`.

**Section → function map.** fip_14 supersedes fip_13 §1, so the union is ported once:

| Notebook | Module |
|---|---|
| fip_14 cell 7 (superset design, `normal_eqs`, `solve`, `all_r2`) | the same functions; the superset design is `shared.task_model.event_design` + `task_events(ALL_EVENTS)` + `lagged_columns` |
| fip_14 cell 8 (per-session loop, ME-shift and RPE-shuffle nulls) | `draw_nulls` (serial, one generator, the notebook's order) + `fit_session` (parallel over sessions) |
| fip_14 §1 R² | `plot_variance`; measures `<model>`, `<model> + ME`, `ME only` |
| fip_14 §2 ME increment, −1…4 and −1…2 s | `plot_me_added`; `ME added to <model>[ short][ null][ vs null]` |
| fip_14 §3 licks increment | `plot_licks_added`; `licks added`, `licks added with ME` |
| fip_14 §4 RPE increment + RPE kernels | `plot_rpe`; `RPE added[ with ME][ null][ vs null]` |
| fip_14 §5 one session | `plot_example` (also covers fip_13 §2 b, d) |
| fip_14 §6 every kernel | `plot_kernels_all` (one figure per region), `kernels_*.csv` |
| fip_14 §7 numbers | `numbers.csv` |
| fip_13 §1 `task`, `me`, `task_me`, `me_added` | `events + licks`, `ME only short`, `events + licks + ME short` (new column; fip_14 only used it inside increments), `ME added to events + licks short` |
| fip_13 §1 `me_added_null` | `ME added to events + licks short null` (fip_14's draws, see §3) |
| fip_13 §2 a, c, e (inputs, NE contributions, design matrix) | `plot_example_design` |
| fip_13 §3 kernels (events + licks, task vs task + ME −1…2 s) | `plot_kernels`; fit `me_short` kernels added for this |

**Left out.**

- fip_13 §4-6 (the DA-NE correlation of the residuals and by timescale): these are M-6
  `residual_coupling`.
- fip_13 §1 b's figure: it is the `events + licks`, −1…2 s column of `plot_me_added`.

**Helpers.** Everything model-related comes from `shared.task_model`: `as_pair`, `task_events`,
`event_design`, `lagged_columns`, `TASK_EVENTS`. `normal_eqs` / `solve` / `all_r2` / `split_beta` are
fip_14's cell functions, ported into the module. The strip plot and mean ± SEM helpers are ported here,
as the other modules do. Nothing in `shared/` was changed, and no flat module is imported.

**One signal per site.** In the site rule each site is fit on its own signal. Per session, the
`pair` the task model reads is `tm.as_pair(rec, {"da": ch, "ne": ch})`, with the session's first fitted
channel in both roles. Only its length, clock, trials and licks enter the design. The design and the ME
columns are shared by every site of the session: `X'X` is built once and `X'y` once per site, so a
session with three sites costs little more than one. I did not use `task_residuals`, because fip_14
solves every model from one Gram matrix. Its fits equal `task_residuals`' (fip_14 cell 9 asserts it, and
this check confirms it against fip_13's `task_residuals` calls, §3).

**Input.**

- Check: `DANE_3channels_curated` (= a278f830, the notebooks' 3-channel input), read with the notebooks'
  grid (`window=(5, 10)`). `trial_cols = fsn.TRIAL_COLS + ["Q_sum", "RPE_earned"]` (the module constant
  `TRIAL_COLS`). ME comes from `fip_motion_energy_aligned` (fa56230e).
- Default: `DANE_bilateral` (15f8fac5) + fa56230e, grid = the stored rows (`window="stored"`).

**Runs** (from `code/dane/`, OMP/MKL/OPENBLAS threads 1, `--n-jobs 6`):

| Run | Command | Wall time |
|---|---|---|
| Check (pairs, notebook grid) | `python -m analysis.task_regression --data-dir /root/capsule/data/DANE_3channels_curated --me-root /root/capsule/data/fip_motion_energy_aligned --out-dir /root/capsule/scratch/dane/task_regression --selection pairs --notebook-window --fig-name check_run_3ch --n-jobs 6` | ~1.5 min |
| **Default** (site rule) | `python -m analysis.task_regression --data-dir /root/capsule/data/DANE_bilateral --me-root /root/capsule/data/fip_motion_energy_aligned --out-dir /root/capsule/scratch/dane --n-jobs 6` | 7 min |
| Notebook code vs module | `python docs/dane_ports/m3_task_regression_check.py /root/capsule/scratch/dane/task_regression/check` (serial, 6 BLAS threads) | 15 min (fip_13's `task_residuals` loop is 10 of them) |

## 2. n at every filter

Full logs: `counts.csv` in each run folder.

| Step | Notebook (saved, fip_13/14 cell 5) | Check run (3ch, pair rule) | Default run (`DANE_bilateral`, site rule) |
|---|---|---|---|
| Session table | 3ch + 4ch assets | 183 sessions, 8 mice | 296 sessions, 15 mice (662 session × channel rows) |
| Same-side DA+NE pairs | n/p | 38 (5 mice); dropped 820688, 820691 (1 pair session each) | – |
| One side per animal, ≥ 3 sessions | 97, 9 | 36, 3 (800886 5, 818585 8, 818586 23) | – |
| Usable bottom-camera ME | 88, 9 (800886 4, 818585 7, 818586 22, …) | 33, 3 (4 / 7 / 22: match). No ME: 800886_2025-08-26, 818585_2025-12-10, 818586_2026-01-16 | 258, 15 (only these count for a site) |
| Candidate sites (animal × channel) | – | – | 40, 15 |
| Sites with ≥ 5 sessions (`cfg.MIN_SESSIONS`) | – | (3 latNAcc + 3 PL, one per animal) | 36, 15: PL 10 (9 mice), latNAcc 24 (15), medNAcc 2 (2). Dropped: 809487 PL(R) 1, 809491 latNAcc(L) 2, 815334 PL(L) 4, 815334 PL(R) 4 sessions |
| Sessions read / used | 88 | 33 / 33 | 258 / 258 |
| Session × site fits | 88 × 2 | 66 | 557 (PL 111, latNAcc 392, medNAcc 54) |
| Sessions without RPE values (RPE measures NaN) | 0 | 0 | 7 sessions (14 fits): 808057_2025-09-08, 815334_2025-10-21, 815334_2025-10-31, 816883_2026-01-09, 818580_2025-11-11, 818585_2025-12-05, 818586_2026-01-05 |

(n/p = not printed.)

## 3. Numbers

**(a) Check: module against the notebooks' code on the same input** (`check_summary.csv`,
`check_sessions.csv` in `/root/capsule/scratch/dane/task_regression/check/`).

- A = the notebooks' cells run verbatim with `fip_utils` loading (`inventory_pairs`, `choose_side`,
  `load_pairs`, `add_motion_energy`).
- B = the module.
- The module draws nulls in the notebook's order: sessions sorted by subject then session (= the flat
  glob order); per session, 10 ME shifts and then 10 value shuffles from one `default_rng(0)`.

| Quantity | n | Max \|diff\| | Result |
|---|---|---|---|
| Session order (draw order) | 33 | 0 | Match |
| fip_14 per session: R² (3 models, ± ME, ME only, −1…4 / −1…2 s) | 528 | 0 | Match |
| fip_14: ME increment / its shifted-ME null / vs null | 396 / 792 / 396 | 0 | Match |
| fip_14: licks increment | 132 | 0 | Match |
| fip_14: RPE increment / shuffled null / vs null | 132 / 264 / 132 | 0 | Match |
| fip_14 per mouse: every measure | 204 | 0 | Match |
| fip_14 coefficients (3 models × task / + ME, both signals) | 396 vectors | 0 | Match |
| fip_14 animal-mean kernels (every model, regressor, fit) | 54 curves | 0 | Match |
| fip_13 §1 per session: task, ME, task + ME, ME added | 66 each | ≤ 2.7e-14 | Match |
| fip_13 §1 per mouse: the same | 24 | 8.6e-15 | Match |
| fip_13 §1/§3 coefficients (task; task + ME −1…2 s) | 132 vectors | 9.5e-13 | Match (`task_residuals` vs Gram-subset solve: summation order) |
| fip_13 §1 `me_added_null` / `vs_null`, per session | 66 | 4.9e-4 | Differs: different draws (fip_13's own generator) |
| fip_13 §1 `me_added_null`, per mouse (DA / NE) | 3 / 3 | 6.8e-5 / 5.0e-5 | Differs, by draws only. DA nb 0.000332 / 0.000459 / 0.000486, module 0.000346 / 0.000445 / 0.000418 |
| fip_13 §1 `me_added_vs_null`, per mouse (DA / NE) | 3 / 3 | 6.8e-5 / 5.0e-5 | Differs, by draws only. NE nb 0.2559 / 0.1442 / 0.2181, module 0.2559 / 0.1442 / 0.2181 |

The `main` run with `--n-jobs 6` and 1 BLAS thread gives the same per-session values as the notebook
code to ≤ 1.4e-15. That is thread-count rounding, so the parallel path does not change results.

**Saved notebook outputs.** fip_13 and fip_14 print only 9-mouse means (and per-mouse session counts,
which match). No per-mouse value for the 3ch mice is printed, so for these mice the check is code
against code. The 9-mouse means need the 4ch rebuild (`ddcccb0f`), which is not attached. For the record,
the module's 3-mouse means next to the notebooks' 9-mouse means (not a reproduction):

| Measure (mean over mice) | fip_14, 9 mice | Check run, 3 mice |
|---|---|---|
| DA R² events / + licks / + RPE | 0.398 / 0.453 / 0.414 | 0.465 / 0.508 / 0.480 |
| NE R² events / + licks / + RPE | 0.226 / 0.254 / 0.232 | 0.282 / 0.304 / 0.289 |
| DA / NE R² ME only | 0.167 / 0.494 | 0.164 / 0.467 |
| DA / NE ME added to events + licks, vs null (−1…4 s) | 0.019 / 0.282 | 0.022 / 0.208 |
| DA / NE licks added | 0.055 / 0.028 | 0.043 / 0.022 |
| DA / NE RPE added vs null | 0.014 / 0.004 | 0.014 / 0.005 |
| DA / NE RPE added with ME vs null | 0.013 / 0.002 | 0.012 / 0.002 |

**(b) Default run** (site rule; `numbers.csv` in `/root/capsule/scratch/dane/task_regression/`). Means
are over mice (an animal's L and R sites averaged), with sites in brackets. Wilcoxon p on mice:
PL 0.0039 (9 mice), latNAcc 0.0001 (15), medNAcc 0.5 (2). Every measure below is positive in every mouse
and every site.

| Measure | PL (NE), 9 mice [10 sites] | latNAcc (DA), 15 [24] | medNAcc (DA), 2 [2] |
|---|---|---|---|
| R² ME only (−1…4 s) | 0.404 [0.418] | 0.149 [0.145] | 0.072 |
| R² events | 0.170 [0.180] | 0.422 [0.427] | 0.185 |
| R² events + ME | 0.430 [0.443] | 0.451 [0.457] | 0.207 |
| R² events + licks | 0.200 [0.211] | 0.477 [0.484] | 0.216 |
| R² events + licks + ME | 0.440 [0.453] | 0.495 [0.502] | 0.231 |
| R² events + RPE | 0.176 [0.186] | 0.434 [0.439] | 0.203 |
| R² events + RPE + ME | 0.434 [0.448] | 0.463 [0.469] | 0.223 |
| ME added to events, vs null | 0.259 | 0.029 | 0.021 |
| ME added to events + licks, vs null (−1…4 s / −1…2 s) | 0.239 / 0.237 | 0.017 / 0.016 | 0.014 / 0.012 |
| ME added to events + RPE, vs null | 0.257 | 0.028 | 0.019 |
| Licks added / with ME | 0.031 / 0.010 | 0.056 / 0.044 | 0.031 / 0.024 |
| RPE added vs shuffled null / with ME | 0.0037 / 0.0022 | 0.0121 / 0.0112 | 0.0169 / 0.0150 |

Compared with the check run, this run differs in four ways: the mice, the selection, the grid (stored rows,
not padded) and the asset (re-processed). The pattern is the same: ME is about half of NE's explainable
variance and a few percent of DA's. ME removes about 40% of NE's RPE increment and about 7% of DA's.

## 4. Figures

Default run in `/root/capsule/scratch/dane/task_regression/`; check run in `…/task_regression/check_run_3ch/`.

- `variance.png`: fip_14 §1, one panel per region. Same layout and order as the notebook, with points
  per mouse.
- `me_added.png`: fip_14 §2, (−1…4 s, −1…2 s) × region. The events + licks column at −1…2 s is
  fip_13 §1 b.
- `licks_added.png`: fip_14 §3.
- `rpe.png`: fip_14 §4; ΔR² strip plus the RPE kernels per region, without and with ME.
- `example.png`: fip_14 §5. The session is the PL ΔR² from ME closest to the median (fip_14's rule on
  NE): 818586_2026-01-15 in the check run (fip_13 §2's rule, on the −1…2 s increment, picks the neighbouring 818586_2026-01-14); 816214_2025-12-05 in the default run.
- `example_design.png`: fip_13 §2 a, c, e (inputs, contributions of each regressor group to the PL
  prediction, design matrix over 6 s).
- `kernels.png`: fip_13 §3 (events + licks, task solid vs + ME −1…2 s dashed).
- `kernels_<region>.png`: fip_14 §6, one figure per region.

Colors follow `shared.style`: DA = latNAcc dark blue, medNAcc light blue, NE = PL orange. The notebooks
used DA vermillion and NE blue, so colors differ by design. Model colors are the notebook's. The check-run
figures have the notebooks' shapes, on 3 mice instead of 9.

## 5. Choices I made

| Choice | Main alternative | Likely matters? |
|---|---|---|
| Port fip_14's single-Gram-matrix fit for everything; fip_13 §1's numbers are read off it | Keep fip_13's `task_residuals` loop as well | No: equal to 1e-12. The only difference is fip_13's separately drawn null (≤ 7e-5 per mouse) |
| One shifted-ME null for both spans (fip_14's), not fip_13's own draws | Reproduce fip_13's generator too | No (Monte Carlo noise) |
| Site rule: only sessions with usable bottom-camera ME count toward a site's ≥ 5 (`movement_responses`' `SITE_SESSIONS_NEED_ME`) | Count all sessions with the channel and fit only those with ME | Small. 4 sites dropped (809487 PL(R), 809491 latNAcc(L), 815334 PL L/R). 815334 loses its NE entirely, so PL has 9 mice |
| Site rule with `group_col=None` (no RPE-bin requirement); sessions without RPE values get NaN RPE measures and no events + RPE kernels | Require `has_RPE-binned3` (Rachel's default), dropping those sessions from every measure | Small: 7 of 258 sessions |
| `MIN_SESSIONS = 5` (config) for sites; pair rule keeps 3 | 3 for both | Small |
| Mouse summary = mean of the mouse's site means within region; also reported over sites | Sites only | No for PL (one mouse has 2 sites); small for latNAcc |
| Default grid = stored rows (`window="stored"`), as the other ports; the check uses the notebooks' padded grid | Padded grid | A little: padded edges add flat samples to the fit and to the R² denominator |
| Example session picked by PL's ΔR² from ME closest to the median (fip_14's NE rule); first region if no PL | fip_13's rule (−1…2 s increment) | No (illustration only); it picks a different session (818586_2026-01-14 in the check run) |
| Nulls drawn serially in record order, fits in `n_jobs` processes | Per-session seeds | No: same result for any `n_jobs` |
| Kernel tables at site and mouse level only (no per-session file) | Write per-session kernels (≈ 3M rows) | No; the arrays are in `res["fits"]` |

## 6. Noticed / open questions

- **`shared/` (not changed):**
  - `fip_sessions.TRIAL_COLS` still lacks `Q_sum` / `RPE_earned` (S-4's open decision). The module
    passes its own `TRIAL_COLS`.
  - The site rule with ME (`select_sites`) is now copied in two modules (`movement_responses`, here).
    That makes it a candidate for `shared/selection` once a third module needs it.
  - `as_pair` works for one signal only by naming it twice. A `task_model.fit_signals(pair, ys, ...)` that
    takes any number of signals would say this directly. I implemented that pattern locally (`normal_eqs`
    with a dict of signals).
- **Sessions without RPE values.** 7 `DANE_bilateral` sessions have no finite `RPE_earned` (presumably
  no model fit). This may overlap the plan's open decision 6 (`poor_model_fit`).
- **ME dominates NE.** In the default run, ME alone explains more NE variance (0.40) than the full task
  model (0.20), and adding ME more than doubles R². For DA it is the reverse (0.15 vs 0.48).
  - What else could explain it: ME and LC-axon GCaMP share slow arousal or state covariation that is not
    movement per se, and the in-sample R² of 101 lagged columns rewards slow shared trends. The shifted
    null covers chance fit but not shared slow drift.
- **ME adds little to DA beyond licks** (0.017). What else could explain it: the lick kernels already
  absorb most licking-related movement, so "ME" here means non-lick movement. ME adds 0.029 beyond
  events alone.
- **RPE increment shrinks with ME for NE** (0.0037 → 0.0022), barely for DA (0.0121 → 0.0112). What
  else could explain it: RPE covaries with post-outcome licking vigour (more licks after unexpected
  reward), so ME takes RPE-correlated variance whether or not movement drives NE. The increment is also
  small in absolute terms (< 1.5% of variance) for both.
- **Licks add more to DA than to NE**, and with ME the NE lick increment falls by two thirds (0.031 →
  0.010). What else could explain it: the lick kernel stands in for movement in NE. For DA it may carry
  a lick-locked or consumption-related signal that ME does not capture.
- **The DA RPE kernels sit below zero from −1 s on** (latNAcc about −0.45 z per unit RPE before the
  outcome, on both outcome classes), with a phasic positive deflection after a rewarded outcome on top of
  that. fip_14 §4's text reads this as a value signal (RPE = const − Q_chosen within a class, so a
  negative level means DA is higher when Q_chosen is high) carried by the −1…4 s kernel span. What else
  could explain it: slow, value-correlated drift of the DA baseline within a session, which an in-sample
  kernel absorbs. PL's kernels are positive after the outcome; with ME, the rewarded one is smaller in the
  first second.
- **medNAcc** has 2 mice. Its numbers are listed, but no test is possible (p = 0.5).
- The notebooks' 9-mouse means cannot be reproduced here: the 4ch rebuild `ddcccb0f` is not attached.
  The 3-mouse values are close for DA and lower for NE's ME increment (0.21 vs 0.28).
- **Scratch.**
  - Outputs are in `/root/capsule/scratch/dane/task_regression/`: the default run at the top level,
    `check_run_3ch/`, `check/`, and logs.
  - No session cache was written (`--cache-dir` was not used). The largest files are `kernels_sites.csv`
    (13 MB) and `kernels_animals.csv` (7 MB).
