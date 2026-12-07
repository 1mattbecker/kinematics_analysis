# M-12 `precue_state`: port of `fip_19_readiness` plus two controls

_2026-12-07. Branch `remote/dane-m12-precue-state`._

Files:

- `code/dane/analysis/precue_state.py` (module), `code/dane/fig/fig_precue_state.py`
- `code/dane/shared/signal.py`: added `rank_corr_shift_null` and `running_median_detrend`,
  copied unchanged from the flat `signal_utils` (generic per-trial helpers; no existing function changed)
- `docs/dane_ports/m12_precue_state_check.py` (+ `.csv`): the notebook check
- `docs/dane_ports/m12_trial_table_compare.py` (+ `.csv`): the module's per-trial values against the S-4 table

`readiness_vigor`'s `trial_outcomes`, `engaged_through` and `reward_history` are copied unchanged
into the module, not into `shared/behavior.py`. They carry fip_19/kin_09's inclusion rules
(reward before the choice, the trial after any unusable outcome, the engaged part), which differ from
the S-4 table's flags. Putting a second set of outcome flags in `shared/` would make two definitions
of "kept".

## Section map

| fip_19 | module | averaging unit (as fip_19) and why |
|---|---|---|
| §2 data, trial types (cells 5–7) | `select_pairs` / `select_sites`, `load`, `session_trials`, `build_tables` → `counts`, `trials.parquet`, `site_trials.parquet` | per trial |
| §3 lick RT, ME-onset latency (cell 9) | `readiness_measures` → `readiness`, `readiness_animals`; `plot_rt_hist`, `plot_me_latency_hist`, `plot_rt_me_latency` | RT quantiles pooled over included trials (a description of the trials). The log RT × log ME-latency r is fit per session and averaged per animal, because the question is within-animal, trial to trial |
| §4 pre-cue × readiness (cells 11–12) | `coupling`, `summarize` → `pre_rt`, `pre_rt_summary`, `pre_rt_sign_counts`; `plot_precue_vs_rt` | detrended r per session (the relation is trial to trial within a session, and the shift null is within a session). Then session → site → animal mean, Wilcoxon across animals, so every animal weighs the same. "Coupled sessions" counts session × site with a binomial test against 5%, which asks how often a session shows coupling |
| §5 τ scan (cell 14) | `tau_scan` → `tau_profile`, `best_tau`, `TAU`; `plot_tau` | R² per session, mean per animal, best τ per animal, then the median over animals (one τ per animal, so animals with many sessions do not set it) |
| §5 mediation (cells 15–16) | `mediation`, `mediation_summary`; `plot_mediation` | paths per session (within-session regression), session → site → animal, Wilcoxon on animals; indirect / total = ratio of the animal means |
| §6 cue traces (cell 18) | `cue_traces`; `plot_cue_traces` | session mean (≥ 5 trials per RT bin) → site → animal, mean ± SEM over animals |
| §6 cue response × RT (cell 19) | `cue_rt`, `cue_rt_summary` | as §4 |
| §6 RT ~ pre + cue (cell 20) | `tonic_phasic` | as §5's mediation |
| §7 numbers (cell 22) | `numbers_table` → `numbers.csv` | — |
| (new) step 2 | `control_coupling`, `control_mediation`, `covariate_relations` → `control_*`, `covariate_relations_summary`; `plot_controls` | as §4 / §5 |

Site → animal: under the pair rule each animal has one latNAcc and one PL site, so this is fip_19's
session → animal mean exactly (verified). Under the site rule an animal can have two sites of a region
(latNAcc L and R). Their session means are averaged per site first, then the animal's sites are
averaged, so every animal still weighs the same.

Random draws: one generator (seed 0) in the notebook's order. That is §4's shift nulls, then the
jitter of cell 12's strip plot (the module takes those draws in `run`, without drawing), then §6's
shift nulls. Step 2 uses its own generator (seed 1), so the port's numbers do not depend on it.

## Check on the 3ch mice (800886, 818585, 818586)

A = fip_19's cells run with the flat modules on `DANE_3channels_curated`, the notebook's grid
(−5 s / +10 s around the go cues) and its generator. B = `precue_state` with `select_pairs`,
`NOTEBOOK_WINDOW` and the pair rule's joint signal step.

n: session table 183 sessions / 8 mice → 38 same-side pair sessions / 5 mice. 820688 and 820691
are dropped (1 pair session each), leaving 36 sessions / 3 mice. Of these, 33 have usable bottom-camera ME.
Trials: 17,509 → responded 15,764 → outcome usable 15,624 → previous outcome usable 15,492 →
engaged 15,476 → RT ≥ 30 ms 15,449 → pre-cue DA and NE 15,449 → session ≥ 50 trials 15,449
(36 sessions, 3 mice). A and B agree at every step.

**Result: 101 of 101 compared quantities match** (`m12_precue_state_check.csv`), with no NaN mismatches:

| section | quantities | values compared | max \|diff\| |
|---|---|---|---|
| §2 counts and every per-trial column (outcomes, RT, ME latency, ME before cue, lick before cue, engaged, include, reward history, previous reward; DA/NE pre, peak, latency, cue response) | 37 | 507,777 | 1.5e-13 |
| §3 RT and ME-latency numbers, per-animal r and lead | 11 | 13 | 0 |
| §4 per-session r, p, n and the summary (coupled counts by sign, binomial p, animal mean r, Wilcoxon p) | 11 | 778 | 0 |
| §5 τ profile, best τ, TAU, per-session paths, summary | 21 | 815 | 1.2e-15 |
| §6 cue traces, per-session r, p, n, summary, RT ~ pre + cue table | 21 | 1,770 | 8.9e-16 |

The shift-null p-values match exactly, so the draw order is the notebook's. The largest difference,
1.5e-13, is in the per-trial z-scored values: the dane loader z-scores each trace once and
`trial_measures` z-scores it again (float noise).

3ch numbers (B = A): DA pre × log RT, animal mean r −0.229 (0/3 positive; 33/36 sessions
coupled, all negative). NE −0.004 (9/36 coupled: 1 +, 8 −). Mediation, reward history τ = 4: DA a
+0.33, b −0.086, indirect/total 0.091; NE 0.004.

## Default run: DANE_bilateral, site rule per signal

Command: `python -m analysis.precue_state --data-dir /root/capsule/data/DANE_bilateral/ --me-root
/root/capsule/data/fip_motion_energy_aligned --out-dir /root/capsule/scratch/dane/m12 --n-jobs 5`.
Outputs are in `/root/capsule/scratch/dane/m12/precue_state/`.

n: 296 sessions / 15 mice, 258 of them with usable bottom-camera ME. Sites (≥ 5 sessions, every session
with the channel counts): 40 candidates → 38 kept: latNAcc 24 (15 mice), medNAcc 2, PL 12 (10 mice).
Dropped: 809487 PL(R) (1 session) and 809491 latNAcc(L) (3).
Trials: 143,839 → responded 134,512 → outcome usable 133,351 → previous usable 132,257 →
engaged 132,139 → RT ≥ 30 ms 131,561 (296 sessions; every session has ≥ 50). Per site, with the
pre-cue level and ≥ 50 trials: latNAcc 198,873 trials (454 session × site rows, 296 sessions,
15 mice); medNAcc 29,349 (62, 2 mice); PL 63,312 (142 session × site rows, 132 sessions, 10 mice).
The first trial of each session drops out under the stored grid, because its −1…0 s window starts before the
grid (1 trial per session × site; the notebook's padded grid kept it).
poor_model_fit: 10 flagged sessions (8 mice) are among those read. No section uses model latents, so none is dropped
(see below).

Headline numbers (animal mean, Wilcoxon on animals):

| measure | latNAcc DA | PL NE | medNAcc DA |
|---|---|---|---|
| §4 pre × log lick RT, all trials | r −0.127, 0/15 positive, p 6e-5; 261/454 coupled (7 +, 254 −) | r +0.003, 6/10, p 0.92; 56/142 coupled (28 +, 28 −) | −0.069, 0/2 |
| §4 same, no ME onset −1–0 s | −0.126, 0/15, p 6e-5 | +0.002, 6/10 | −0.070 |
| §4 pre × log ME-onset latency | −0.059, 3/12 positive, p 0.016 | +0.021, 6/9 | −0.074 |
| §5 mediation, reward history τ = 6: total / a / b / indirect/total | −0.184 / +0.224 / −0.061 (14/15 < 0) / 0.081 | −0.215 / +0.027 (p 0.04) / +0.013 (p 0.70) / 0.012 | −0.262 / +0.158 / +0.003 / −0.003 |
| §5 same, previous trial rewarded | −0.173 / +0.258 / −0.059 / 0.099 | −0.191 / +0.043 / +0.015 / 0.024 | — |
| §6 0–0.3 s cue response × log RT, RT > 0.3 s | −0.053, 4/14 positive, p 0.049 | +0.008, 5/8 | −0.047 |
| §6 RT ~ pre + cue, all trials: b_pre / b_cue | −0.123 / −0.097 (0/15 positive) | +0.014 / +0.014 | — |

Readiness: lick RT median 161 ms (IQR 116–249), 14.5% of trials > 0.3 s. In the ME sessions an ME onset
falls within 1 s after the cue on 21% of trials, and from −1 to 0 s before the cue on 2.5%. Log RT × log ME
latency r +0.19 (animal mean, 12 animals). The ME onset comes 149 ms after the first lick (median over animals).
TAU = 6 (best τ per animal: 1.5–32).

Pair rule on DANE_bilateral for comparison (`precue_state_pairs/`; 127 sessions / 10 mice, 56,645
trials): DA −0.135 (0/10), NE −0.005 (5/10), DA indirect/total 0.060. The site rule adds 5 mice
to DA and sessions to both, with the same sign and size.

Figures (`/root/capsule/scratch/dane/m12/precue_state/`): `readiness_measures.png`,
`precue_vs_rt.png`, `reward_mediation.png`, `cue_response_slow_trials.png`, `controls.png` (+ pdf).

Compared with fip_19's saved results (97 sessions, 9 animals): DA r −0.15 → −0.127 here, 9/9 → 0/15
positive. NE ≈ 0 with mixed signs in both. DA indirect/total 9–13% → 8–10%. NE ~1% in both.
"Early cue response does not predict RT on slow trials": NE still does not. DA reaches p 0.049 here
(−0.053, 4/14), weak.

### poor_model_fit (Matt, 2026-12-07)

The option is `drop_poor_model_fit=True` (default) with `poor_fit_scope="model"`. fip_19 uses no model
latent: the reward history is the exponentially weighted *earned reward*, and the other reward term is the
previous outcome. So the default drops nothing, and it logs the 10 flagged sessions (8 mice).
As a sensitivity check, `poor_fit_scope="all"` drops them from every section
(`precue_state_poorfit_dropped_all/`). That leaves 286 sessions / 15 mice and 127,355 trials. Per site:
latNAcc 437 session × site rows, PL 137, medNAcc 61.

| | kept (default) | dropped everywhere |
|---|---|---|
| DA pre × log RT | −0.1266 (0/15), 261/454 coupled | −0.1265 (0/15), 247/437 |
| NE pre × log RT | +0.0026 (6/10), 56/142 | +0.0024 (6/10), 57/137 |
| DA mediation a / b / indirect/total | 0.224 / −0.061 / 0.081 | 0.225 / −0.060 / 0.080 |
| NE indirect/total | 0.012 | 0.012 |
| TAU | 6 | 6 |

Nothing changes beyond the third decimal.

## Step 2: controls (new; the port's numbers are unchanged)

Covariates:

- **Pre-cue ME**: bottom camera, `floor_sd` scale, mean −1…0 s before the go cue.
- **Time since the last outcome**: go cue − the outcome of the last responded trial, log s. Median 7.7 s,
  5th–95th percentile 5.2–18.3 s, minimum 5.0 s.

Both covariates are detrended with the same 50-trial running median as the pre-cue level and RT. They
are then partialled out of both series by least squares before the rank correlation and shift null
(new generator, seed 1), or added to all three mediation regressions. Each covariate set is fit on the
same trials, together with a no-covariate fit on that subset. Two subsets: all sessions (time since outcome only),
and sessions with ME (392 latNAcc / 119 PL session × site rows).

How the covariates relate to the pre-cue level and to RT (detrended r per session, animal mean):

| | DA latNAcc pre | NE PL pre | log RT |
|---|---|---|---|
| pre-cue ME | +0.053 (12/15, p 0.026) | **+0.572 (10/10, p 0.002)** | +0.02 to +0.03 (n.s.) |
| log time since last outcome | **−0.179 (0/15, p 6e-5)** | −0.017 (n.s.) | **+0.11 (15/15; 10/10)** |

Pre-cue level × log RT with the covariates partialled out (sessions with ME; animal mean r):

| covariates | DA latNAcc | NE PL |
|---|---|---|
| none (this subset) | −0.129 (0/15); 224/392 coupled | +0.013 (6/10); 50/119 coupled (23 +, 27 −) |
| pre-cue ME | −0.133 (0/15); 233/392 | −0.013 (4/10); **23/119** (9 +, 14 −) |
| time since outcome | −0.106 (0/15); 187/392 | +0.013 (6/10); 51/119 |
| both | −0.109 (0/15, p 6e-5); 200/392 | −0.024 (2/10, p 0.08); 24/119 |

On all sessions, time since outcome moves DA from −0.127 to −0.105 (0/15 positive in both).

Mediation, reward history (sessions with ME): DA indirect/total 0.088 (none) → 0.092 (ME) →
0.066 (time since outcome) → 0.069 (both). b: −0.064 → −0.047 (both; 12/15 < 0, p 0.0009). a stays
+0.22. NE: a goes from +0.023 (p 0.05) to −0.023 (ME) and −0.019 (both). The small positive "reward raises
pre-cue NE" effect follows pre-cue ME. NE indirect stays ~0.

Reading:

- **Superseded 2026-12-07 (`m12_reward_tail.md`): the time-since-outcome control below was too weak.**
  A log-time covariate removes the tail's time course but not its outcome-dependent size. Pre-cue DA is
  mostly an exponential tail of the last outcome response (τ ≈ 6 s, ~6× larger after a reward, scaled
  by the response size) plus the reward two trials back. Removing those leaves no relation to RT
  (r −0.126 → −0.008, 9/15 mice negative, p 0.42). The paragraph below is kept as the record of
  the first control.
- **DA.** Pre-cue DA predicts the next RT beyond both controls: r −0.11 with both partialled out,
  0/15 animals positive. About a sixth of the coupling, and about a quarter of the mediated reward
  effect, goes with time since the last outcome. Longer gaps lower pre-cue DA (r −0.18) and slow
  the response (+0.11). This matches the plan's worry that the pre-cue level carries the previous
  outcome's tail, or a general elapsed-time effect. Pre-cue ME explains none of the DA coupling.
  Alternative explanation: time since outcome is set by the task's ITI draw and by the animal's licking
  after the outcome. Both could change arousal and RT through paths other than DA, and the log-linear
  term may not capture the shape of the tail (a decay with outcome-specific time constants would).
- **NE.** Pre-cue PL NE tracks pre-cue movement closely (r 0.57 within session). About half of the
  sessions where NE was coupled to RT stop being coupled once pre-cue ME is partialled out (50 → 23 of
  119; still ~4× the 5% chance rate). Across animals, NE pre × RT stays ≈ 0. So NE's session-level
  coupling to RT is largely movement-linked. Alternative explanation: ME and LC-axon calcium may share a common
  arousal source, and the camera ME may be a noisy proxy for it. Partialling ME then removes arousal
  variance, not a movement artefact.

## Can the S-4 trial table replace the per-trial computation?

`m12_trial_table_compare.py` compares the default run's per-trial values with
`/root/capsule/scratch/dane/s4/trial_table` (its `rt_me` is not used):

| quantity | trials compared | max \|diff\| | where they differ |
|---|---|---|---|
| pre-cue level per site (`baseline_precue`) | 318,516 | 6e-13 | 734 trials where the table has a value and the module NaN: the first trial of a session, whose window runs past the grid start. The table averages the part inside, the module returns NaN. None is an included trial |
| pre-cue ME (`ME_bottom` `baseline_precue`) | 124,644 | 5e-12 | same first-trial case (288) |
| go cue, RT (`response_time` vs choice − go cue), time since last outcome | 143,839 / 134,512 / 143,112 | 0 | — |
| responded; fip_19's usable & previous usable & responded vs the table's `kept` | 143,839 | identical sets | on this asset, reward before choice and the trial after it never occur outside the table's auto-water flags |

So the table could supply the pre-cue levels, pre-cue ME, RT and time since outcome; only the first
trial of each session would differ, by being kept with a partial window. The module still computes
these itself, because it also needs pieces the table lacks: the peak and latency in 0–1.5 s, the 0–0.3 s
cue response, the notebook-grid check, the engaged-part flag and ME-onset latency. Switching would change no
reported number beyond float noise.

## Not ported, or changed

- Nothing of fip_19 is left out. The notebook's markdown result text is not reproduced. Its printed
  per-animal sign-count table is `pre_rt_sign_counts.csv`.
- The ME-onset latency (§3, §4's second readiness measure and the "no ME onset" trial set) uses the
  shared ME-onset detection, which is under investigation by another agent. The port reproduces the
  notebook's onsets exactly, but if the onset rule changes, these numbers change.
- `numbers.csv` keeps fip_19's §7 lines as columns (value, p, detail), not as printed sentences.

## Choices I made

- **Site rule per signal (default)**: every session with the channel counts toward a site (ME not
  required). Each site's own pre-cue level is the signal step, not "DA and NE both present"
  (that is the pair rule's, kept for the check). Alternative: count only sessions with ME, as M-3 does.
  This mainly matters for the ME-latency rows, which are restricted to ME sessions anyway.
- **medNAcc included** as its own region (2 mice, 62 session × site rows). It is shown but not
  interpretable across animals (Wilcoxon minimum p 0.5).
- **Site → animal averaging** when an animal has two sites of a region. The alternative is pooling
  sessions within animal across sites, which would weight hemispheres by session count. 9 of the 15 mice
  have both latNAcc sides, so the choice changes the weights; the two were not compared.
- **`MIN_TRIALS` = 50 per session × site** under the site rule; fip_19 applies it per session. The same
  under the pair rule.
- **τ scan and §3** use the behaviour-only inclusion under the site rule. fip_19 also required both
  pre-cue levels. Under the stored grid the difference is the trials without a pre-cue level (the
  first trial of a session).
- **Time since the last outcome** = from the last *responded* trial's outcome, log seconds. Alternatives:
  only the previous trial (NaN after a no-response trial), raw seconds, or an exponential tail per
  outcome type. The log form is a guess at a decaying tail, and it could matter for how much of DA's
  coupling it absorbs.
- **Covariates detrended** like the pre-cue level and RT, then partialled linearly. Alternative: partial on
  ranks. This is probably minor.
- **Step-2 null** from a separate generator (seed 1), so the port's p-values stay the notebook's.
- **poor_model_fit**: the default scope only applies to model-latent sections. There are none here, so
  nothing is dropped; the "all" scope is reported as a sensitivity check (no change).
- **Stored grid** (default) instead of the notebook's padded grid. It loses the first trial of each
  session (its pre-cue window starts before the data) instead of filling it with the first sample.
