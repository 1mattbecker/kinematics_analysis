# M-6 `residual_coupling`: port of `fip_13_task_me_regression.ipynb` §4–5

_2026-12-05, branch `remote/dane-m6-residual-coupling` (off `remote/dane-movement` at `ee834ea`)._

## 1. What was ported, input, run

**Ported:** `fip_13` §4 and §5 into `code/dane/analysis/residual_coupling.py`, plus
`code/dane/fig/fig_residual_coupling.py`. One new analysis (§6, a covariance decomposition, Matt's definition) is added separately and kept out of the notebook comparison.

| notebook | module |
|---|---|
| §1 fits that §4–5 use (task; ME alone; task + ME) | `session_fits` (calls `shared.task_model.task_residuals` / `lagged_columns`) |
| §4 DA–NE zero-lag r: raw, − ME, − task, − task − ME; the two differences | `coupling_row`; animal table in `run` |
| §5a band r (five bands), raw and task residual, against 200 circular shifts of NE (≥ 120 s); grand-mean null | `band_row`, `band_corr_with_null` (copied from flat `signal_utils`), `_bands_table` |
| §5 whole-signal r of raw, residual and fitted parts | `band_row` |
| §5b cross-correlation of the raw traces and of the task residuals (+ lag = NE later); residual peak lag per animal | `xcorr_row`, `norm_xcorr` (copied) |
| §5c one session's slow components (< 1/120 Hz); session = §2's rule (NE ΔR² from ME closest to the median) | `run` (`example`), `plot_slow` |
| §6 numbers table, the rows of §4–5 | `numbers_table` |
| **new:** covariance decomposition, orders C and D, shifted-ME null, split of Δr | `cov_terms`, `cov_decomposition`, `cov_numbers`, `plot_cov_components`, `plot_me_increment_null`, `plot_dr_split` |

**Left out:** `fip_13` §1–3 (variance explained, the model in one session, kernels). They are M-3 `task_regression`. §1's fits are recomputed here because §4–6 need them; their R² go into `sessions.csv` only.

**Structure** as the other ports: constants; compute functions; `run(recs, roles, seed, n_jobs)` returning tidy tables, no plotting; `plot_*(ax, res)` panels and `fig_*` assemblers; `main(data_dir, me_root, out_dir, ...)` writing tables, then PNG (150 dpi) + PDF to `<out_dir>/residual_coupling/`; usage block; argparse. Nothing in `shared/` was changed; no flat modules and no other analysis modules are imported.

**Random draws.** One generator (seed 0) is drawn before any fitting, in `fip_13`'s order: the ME shifts of every session (10 of ≥ 60 s, `fip_13` §1's null; used by §6's null here), then per session the band-null shifts (raw, then residual). So the band nulls equal the notebook's, §6's ME shifts are exactly `fip_13` §1's, and sessions can run in parallel (`n_jobs`) without changing any number. The one change to the copied `band_corr_with_null` is an optional `shifts=` argument for the pre-drawn shifts.

**Input.** Check run: `DANE_3channels_curated` (= `a278f830`, the notebook's 3ch input), notebook grid (`window=(5, 10)`), ME from `fa56230e`. Default run: `DANE_bilateral` (`15f8fac5`) + `fa56230e`, stored-row grid.

**Run** (from `code/dane/`):

    # default
    python -m analysis.residual_coupling --data-dir /root/capsule/data/DANE_bilateral \
        --me-root /root/capsule/data/fip_motion_energy_aligned --out-dir /root/capsule/scratch/dane --n-jobs 6
    # check input on the notebook grid
    python -m analysis.residual_coupling --data-dir /root/capsule/data/DANE_3channels_curated \
        --me-root /root/capsule/data/fip_motion_energy_aligned --out-dir /root/capsule/scratch/dane \
        --notebook-window --n-jobs 6 --fig-name residual_coupling_check3ch
    # notebook code vs module (§4-5)
    python docs/dane_ports/m6_residual_coupling_check.py

Run times (6 workers, 1 BLAS thread each): default 697 s (106 sessions; most of it is §6's 20 shifted-ME fits per session); check-input module run 212 s; check script 848 s (it also reruns the notebook's §1 serially).

**Outputs:** `/root/capsule/scratch/dane/residual_coupling/` (default) and `.../residual_coupling_check3ch/` (check input): `numbers.csv`, `sessions.csv`, `animals.csv`, `bands.csv`, `xcorr_curves.csv`, `cov_numbers.csv`, `cov_models.csv` (per session × model), `cov_sessions.csv` (per session: increments, nulls, Δr split), `cov_animals.csv`, `counts.csv`, `pair_rule.csv`; figures `coupling`, `timescales`, `cov_decomposition` (.png, .pdf). Check table: `docs/dane_ports/m6_residual_coupling_check.csv`.

## 2. n at every filter

| step | notebook (sessions / mice) | check run, 3ch (sessions / mice) | default run, DANE_bilateral (sessions / mice) |
|---|---|---|---|
| asset | 3ch `a278f830` + 4ch `ddcccb0f` | 3ch `a278f830` | `15f8fac5` |
| session table | not printed | 183 / 8 | 296 / 15 |
| same-side DA+NE pairs (session × side) | not printed | 38 / 5 | 134 / 10 |
| dropped: < 3 sessions on the side used | not printed | 820688 (1), 820691 (1) | none (7 pair rows lost to the one-side rule) |
| pair rule kept | 97 / 9 | 36 / 3 | 127 / 10 |
| dropped: no usable bottom-camera ME | 9 | 3 (`refused`) | 21 (20 `refused`, 1 no row in the ME table) |
| **analysed (pair rule with ME)** | **88 / 9** | **33 / 3** (800886 4, 818585 7, 818586 22; = notebook for these mice) | **106 / 10** (800886 9, 809487 12, 809491 2, 815334 4, 816212 11, 816214 5, 818585 17, 818586 21, 820688 14, 820691 11) |

The ≥ 3-session rule is applied before the ME filter, as in the notebook, so 809491 enters the default run with 2 sessions.

## 3. Numbers

### 3a. Check run: module vs the notebook's code on the same input (3ch mice)

`m6_residual_coupling_check.py` runs the notebook's cells (§1 loop with its draws, §4, §5) with `fip_utils` / `signal_utils` / `stats_utils`, and the module (`select_pairs`, `load`, `run`) on the same asset. Session order is the same in both (asserted). **40 / 40 Match.**

| quantity | values | max \|diff\| | |
|---|---|---|---|
| §4 per-session r: raw, − ME, − task, − task − ME | 4 × 33 | ≤ 1.1e-16 | Match |
| §4 per-mouse r (4) and the two differences | 6 × 3 | ≤ 2.8e-17 | Match |
| §5 per-session band r, raw / task residual | 2 × 165 | ≤ 1.2e-11 | Match |
| §5 per-mouse band r, raw / task residual | 2 × 15 | ≤ 1.7e-12 | Match |
| §5 per-session null medians, raw / residual | 2 × 165 | ≤ 2.8e-12 | Match |
| §5 grand-mean null, every draw, raw / residual | 2 × 1000 | ≤ 1.2e-12 | Match |
| §5 null 2.5 / 97.5 %, raw / residual | 2 × 10 | ≤ 5.9e-13 | Match |
| §5 Wilcoxon p per band, raw / residual | 2 × 5 | 0 | Match |
| §5 whole-signal r (raw, residual, fit) and task R² (DA, NE), per session and per mouse | 5 × (33 + 3) | ≤ 5.6e-16 | Match |
| §5b per-mouse xcorr curves, raw / residual | 2 × 363 | ≤ 8.3e-17 | Match |
| §5b residual xcorr peak lag per mouse | 3 | 0 | Match |
| example session (§5c) | 1 | 818586_2026-01-14 in both | Match |
| ME shifts (`fip_13` §1's draws, used by the new §6 null) | 330 | 0 | Match |
| **saved notebook output**: residual xcorr peak lag 800886 / 818585 / 818586 | −0.45 / −0.10 / −0.25 s | 0 | Match |

The band-r differences of ~1e-11 are filter round-off (`sosfiltfilt`). The notebook printed no other per-mouse values for §4–5; its numbers table holds means over 9 mice, which need the 4ch asset (as for M-4, M-5).

Check-run per-mouse r (module = notebook code):

| mouse | raw | − ME | − task | − task − ME | (− task − ME) − (− task) |
|---|---|---|---|---|---|
| 800886 | 0.306 | 0.132 | 0.006 | 0.045 | 0.039 |
| 818585 | 0.163 | 0.082 | −0.062 | 0.025 | 0.086 |
| 818586 | 0.304 | 0.055 | −0.038 | 0.014 | 0.052 |

### 3b. Default run (DANE_bilateral + `fa56230e`, pair rule with ME, 106 sessions, 10 mice)

Mean over mice ± SEM, Wilcoxon p on mice, mice positive. The notebook column (88 sessions, 9 mice) is for reference only; the mouse set differs.

| measure | default run | notebook |
|---|---|---|
| DA–NE r, raw | 0.207 ± 0.034, p 0.002, 10/10 | 0.255, 9/9 |
| − ME | 0.037 ± 0.018, p 0.084, 7/10 | 0.062, 7/9 |
| − task | 0.008 ± 0.022, p 0.92, 6/10 | 0.019, 6/9 |
| − task − ME | 0.041 ± 0.014, p 0.004, 9/10 | 0.065, 8/9 |
| (− task − ME) − (− task) | 0.034 ± 0.011, p 0.010, 9/10 | 0.046, 8/9 |
| (− ME) − raw | −0.171 ± 0.023, p 0.002, 0/10 | −0.193 |
| whole-signal r of the task fits | 0.670 | 0.716 |

Band r (mean over mice; grand-mean null 2.5–97.5 % in brackets):

| band | raw | task residual |
|---|---|---|
| 2–10 min | 0.069 (p 0.43, 5/10) [−0.031, 0.029] | −0.086 (p 0.014, 2/10) [−0.028, 0.027] |
| 30 s–2 min | 0.263 (p 0.004, 9/10) | −0.035 (p 0.16, 2/10) |
| 8–30 s | 0.280 (p 0.002, 10/10) | 0.021 (p 0.63, 6/10) |
| 2–8 s | 0.278 (p 0.004, 9/10) | 0.025 (p 0.32, 7/10) |
| 0.5–2 s | 0.126 (p 0.002, 10/10) | −0.011 (p 0.19, 2/10) |

Same pattern as the notebook: raw coupling in every band from 0.5 s to 2 min. After the task model nothing is left, except a negative slow (2–10 min) component (notebook −0.133, p 0.02, 2/9). The raw cross-correlation peaks near 0 (NE slightly later). The residual one has two small peaks, near −0.6 s and +0.1 s (`timescales` figure).

### 3c. New (not in the notebook): DA–NE covariance decomposition

**Definition (Matt's, options C + D).** Per session, DA and NE are z-scored and fit with the same design (`task_residuals` with the same regressors for both). In sample, `cov(DA, NE) = cov(DA_fit, NE_fit) + cov(DA_res, NE_res) + cross`, where `cross = cov(DA_fit, NE_res) + cov(DA_res, NE_fit)`. Covariances are population moments. The models are task, ME alone (lags −1…+2 s) and task + ME (the same fit as "ME + task").
- **C (task first, then ME):** `cov_fit[task]`, then the ME increment `Δcov_fit = cov_fit[task+ME] − cov_fit[task]`.
- **D (ME first, then task):** `cov_fit[ME]`, then the task increment `cov_fit[task+ME] − cov_fit[ME]`.
- **Null:** ME circularly shifted (10 shifts ≥ 60 s, `fip_13` §1's draws) for both ME increments.
- **Split of Δr** between models a → b, with `r = c / s` (c = residual covariance, s = sd(DA_res)·sd(NE_res)): `Δr = (c_b − c_a)/s_a + c_b·(1/s_b − 1/s_a)`, i.e. a numerator part plus a denominator part. This is exact.

Per session → per mouse → Wilcoxon on mice.

**Cross terms**, computed rather than assumed: max |cross| over sessions and models is **5.4e-6** (default) and 5.5e-6 (check input), from the 1e-3 ridge. Their mouse means are ~1e-7. They are consistently signed, so the Wilcoxon stars on them in panel a mean nothing.

Default run, 10 mice (covariances in z units; the total equals raw r):

| quantity | mean ± SEM | p (Wilcoxon), mice positive |
|---|---|---|
| total cov(DA, NE) | 0.207 ± 0.034 | 0.002, 10/10 |
| shared predicted cov, task + ME | 0.186 ± 0.030 | 0.002, 10/10 |
| residual cov, task / task + ME | 0.0056 / 0.0213 | 0.85 / 0.004 (9/10) |
| **C**: task first | 0.202 ± 0.026 | 0.002, 10/10 |
| **C**: ME after task, Δcov_fit | **−0.0157 ± 0.0089** | 0.049, 1/10 positive |
|   shifted-ME null median (ME after task) | 0.00001 | 0.70; observed beyond every shift in 105/106 sessions |
| **D**: ME first | **0.184 ± 0.027** | 0.002, 10/10 |
|   shifted-ME null median (ME first) | 0.0002 | observed beyond every shift in 106/106 sessions |
| **D**: task after ME | 0.0018 ± 0.010 | 0.63, 6/10 |
| sd(DA_res), sd(NE_res): task | 0.738, 0.891 | |
| sd(DA_res), sd(NE_res): task + ME | 0.726, 0.741 | |
| sd(DA_res), sd(NE_res): ME alone | 0.919, 0.765 | |

Order decides who gets the shared covariance. Entered first, the task takes 0.202 and ME 0.184 of the 0.186 that task + ME predicts together, i.e. each one alone takes almost all of it. Entered second, ME adds −0.016 and the task adds +0.002. So the shared DA–NE covariance that the two blocks predict is nearly the same covariance, and it cannot be assigned to task or movement from these fits.

**The open question: why the residual r rises from about 0.01–0.02 (− task) to about 0.04–0.06 (− task − ME).** Split (task → task + ME, order C):

| | default (10 mice) | check input (3 mice) |
|---|---|---|
| Δr | **+0.034** ± 0.011 (p 0.010, 9/10) | +0.059 |
| numerator part, Δc / s_task | **+0.024** ± 0.013 (p 0.064, 9/10); 72 % | +0.054; 91 % |
| denominator part, c_task+ME (1/s_task+ME − 1/s_task) | **+0.009** ± 0.004 (p 0.010, 9/10); 28 % | +0.006; 9 % |
| s_task / s_task+ME | 1.24 | 1.23 |

The numerator part is positive because ME's increment in shared predicted covariance after the task is negative (−0.016). Taking that component out raises the residual covariance from 0.006 to 0.021. The denominator part comes from the smaller residual SD product. That is mostly NE: sd(NE_res) falls from 0.89 to 0.74, while DA's barely moves (0.74 to 0.73).

The reverse step for comparison (order D, ME → ME + task): Δr +0.005 (p 1.0, 4/10) = numerator −0.004 + denominator +0.008.

Per mouse, the ME increment after the task is negative in 9/10. The exception is 809491 (+0.039, with 2 sessions), which is also the one mouse whose r falls (−0.028).

## 4. Figures

Default run, `/root/capsule/scratch/dane/residual_coupling/` (each also .pdf). Check-input versions are in `.../residual_coupling_check3ch/`.
- `coupling.png`: §4, per-mouse r under the four residualizations, with lines joining mice. Same layout and shape as the notebook's `fip_13_4_coupling`: a large drop with ME or the task removed, then a small rise from − task to − task − ME.
- `timescales.png`: §5a band r with null bars, §5b cross-correlation, §5c slow components. Same as the notebook's `fip_13_5_timescales`. Differences: panel a's title is on two lines; DA/NE use the `shared.style` region colors. The example session in the default run is 818586_2026-01-05 (the notebook's rule applied to the new set).
- `cov_decomposition.png` (new): a, DA–NE covariance by model and order (total; C task first, ME after task; D ME first, task after ME; residual after task + ME; cross terms), dots = mice, bar = mean; b, ME's increment after the task and first, each next to its shifted-ME null; c, Δr split into numerator and denominator parts for "+ ME after task" (C) and "+ task after ME" (D).

## 5. Choices I made

| choice | main alternative | likely matters? |
|---|---|---|
| (beyond Matt's definition) Covariances as population moments (mean of centred products) on the z-scored traces | ddof = 1 | No: the factor (n−1)/n is the same for every term and cancels in r |
| Null for "ME first" is ME alone with shifted ME; for "ME after task" it is task + shifted ME minus the task fit; both use the same 10 shifts per session | separate draws for the two nulls | No |
| Per-session shift test two-sided on \|value\|. With 10 shifts the smallest p is 1/11, so the table counts sessions "beyond every shift" instead of p < 0.05 | more shifts (e.g. 200) for a usable per-session p | No for the conclusion: the null medians are ~1e-5, against an observed −0.016 / 0.18 |
| The Δr split is reported for four steps (task → task + ME, ME → ME + task, raw → task, raw → ME); the headline is task → task + ME | only the headline step | No |
| One generator, drawn upfront in `fip_13`'s order (ME shifts, then band shifts), so the band null and §6's shifts equal the notebook's, and sessions run in parallel | a separate seed for §6 | Only for exact reproduction |
| Pair rule ≥ 3 sessions applied before the ME filter (809491 enters with 2 sessions) | require ≥ 3 sessions with ME | Little: one mouse in 10. It is the one mouse where ME after task is positive |
| Default grid = stored rows; the check run uses the notebook's padded grid | the notebook grid everywhere | Small (M-4 measured ≤ 0.002 on its means); not re-measured here |
| Added a per-session two-sided shift p per band and a "sessions p < 0.05" column in §5's rows; extra rows ((− ME) − raw, whole-signal r) and SEM / n columns | the notebook's rows only | No |
| Colors: `shared.style` region colors for DA/NE; ME reddish purple and task sky blue set locally (ME is not in `shared.style`, S-8) | the notebook's colors | Presentation only |
| Unchanged from the notebook: kernels −1…4 s, ME lags −1…+2 s, ridge 1e-3, bands, 200 shifts ≥ 120 s, ±3 s xcorr, `floor_sd` ME, animal means, Wilcoxon | — | — |

The first version of the addition (r of the "ME-predicted parts", before − after residuals) was replaced by Matt's definition above before the commit. Its numbers agreed with the C split.

## 6. Noticed / open questions

- **Exact match** of every §4–5 number on the 3ch mice, including the null draws, plus the three saved per-mouse peak lags.
- **The rise once ME is removed** holds on DANE_bilateral (0.008 → 0.041, 9/10 mice). About 70 % is numerator (ME's increment in shared covariance after the task is negative) and about 30 % denominator (NE's residual SD shrinks). What else could explain it:
  - (1) After the task, DA and NE respond to movement with opposite sign: a real divergence.
  - (2) The task model leaves trial-locked structure that lagged ME absorbs with opposite sign in the two signals: a model artefact. Richer task models (M-3 / `fip_14`) or the ME kernels would test it.
  - (3) ME leads by up to 1 s, so it can absorb anticipatory activity.
- **Task and ME predict the same shared covariance** (task first 0.202, ME first 0.184, jointly 0.186). What else could explain it: licking and outcome events are themselves movement, so ME and the task regressors are collinear. This decomposition cannot say which one drives the coupling; only designs that separate them (M-9's inter-trial kernel, M-10's matching) can.
- **Raw r drops by ~0.17 with ME alone.** Same collinearity caveat: "ME alone" also removes task-locked shared variance.
- **Negative slow residual band (2–10 min, −0.086, 2/10 positive).** What else could explain it: slow drifts with opposite trends (bleaching; z-scoring over the session), or the task model absorbing slow engagement changes differently in the two signals. A shift null at 2–10 min with ≥ 2-min shifts is weak.
- **Residual cross-correlation** peaks at about −0.6 s (NE earlier) in the default run; the 3ch mice peaked at −0.45, −0.10 and −0.25 s. The indicators' kinetics differ, so this is not timing in the brain.
- `shared/`: nothing needed changing. `band_corr_with_null`, `norm_xcorr` and `circular_xcorr` are now copied both in M-4 and here, so they are candidates for `shared/signal.py`. That was not done, per the rules; the version here also takes pre-drawn shifts.
- No caches were created (`--cache-dir` not used). Scratch outputs are small CSVs and figures (about 2 MB). The smoke-run folders and the outputs of the replaced first addition were deleted.
