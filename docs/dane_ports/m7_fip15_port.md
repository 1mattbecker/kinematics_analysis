# M-7: port of `fip_15_task_responses` (on our own code, checked against Rachel's functions)

_2026-12-09, branch `remote/dane-m7-fip15` (from `remote/dane-movement`)._

**What this is.** The last part of M-7. All of `fip_15` is now in `code/dane/analysis/task_responses.py`, with
`code/dane/fig/fig_task_responses.py`. Following Matt's open decision 4 (2026-12-07), it is our own code, not
Rachel's pipeline: no `dummy_nwb`, `get_average_signal_window` or `event_triggered_response`, and no stored
`Qch-binned3` column. It is checked against her functions. The module imports only `shared.*`:

- `config`, `fip_sessions`, `stats`, `style`, `pairs`, `selection` and `sites`;
- `trial_table` (S-4's `load`, `load_windows` and `peri`);
- `motion_energy.me_sessions` (only to log the site rule's ME counts).

**No shared file was changed.**

**Check (3ch mice): 240 of 240 compared quantities match.**

- Float64 quantities differ by at most 3.6e-15.
- Traces differ by at most 4.5e-7. They are float32 in both, as fip_15 stores them.

The check is `m7_fip15_check.py`, with its output in `m7_fip15_check.csv`.

## Section map

| fip_15 | module | how | output (`<out>/task_responses/`) |
|---|---|---|---|
| setup (cell 3) | constants | `NB_WINDOWS`, `PSTH_T`, `LATENCY_WIN`, `MIN_PEAK_Z`, `MIN_RPE_SD`; Qch bins | |
| §0 data (cell 5): `inventory_pairs` + `choose_side` | `select_pairs` | `shared.pairs.pair_filter` (same rule, as M-7 step 1) | `counts.csv` |
| §0 per-trial measures (cell 8): Rachel's `get_average_signal_window` (40 Hz) and `event_triggered_response` (traces −1–3 s; go cue 0–1.5 s) | `etr`, `time_array`, `peak_latency`, `notebook_session`, `load_notebook` | **new code**. `etr` is a vectorised version of her ETR: linear interpolation at event + lag from the samples within one mean interval of the window, censored at the neighbouring events of the same list. It is 15 s instead of fip_15's 8.5 min on the 3ch mice. Used only by `source="notebook"` | |
| | `load_table_source` | **S-4**: window values `<w>_bs` / `<w>` from `signals.parquet`; traces and go-cue latency from the stored-rows grid with `trial_table.peri` (cut at the next go cue), minus `baseline_precue`; trials = S-4 `kept` | |
| §0 exclusions (cell 9): extra water, flat RPE, before the first reward, `Qch-binned3` | `rpe_flags`, `qch_bin` | `qch_bin` is Rachel's `pd.cut` of Q_chosen (from `enrich_df_trials`); it equals the stored column on 15,624 / 15,624 trials | `rpe_excluded.csv` |
| §1 traces by outcome and by RPE group (cell 11) | `group_traces`, `by_outcome`, `by_rpe_group` | session → site → animal with `shared.stats.group_means` (with the pair rule, site = animal) | `outcome_traces.csv`, `rpe_traces.csv`, `*_counts.csv` |
| §2 response-size r (cell 13) | `size_coupling` | Pearson per session (≥ 11 trials), `st.animal_means` | `size_sessions.csv`, `size_animals.csv` |
| §2 latency ρ, NE − DA median latency (cell 14) | `latency_coupling` | Spearman per session; medians per outcome | `latency_*.csv` |
| per-animal tables (cells 6, 13, 14) | `per_animal`, `per_animal_tables` | same columns | `per_animal.csv` |
| §3 figures (cell 16) | `fig_window` | same 2 × 4 layout | `task_<window>.png/.pdf` |
| §4 numbers (cell 18) | `numbers_table` | not rounded; adds SEM and n sessions | `numbers.csv` |

**What stays Rachel's.** Nothing at run time. Her functions are the reference in the check, and the module
reproduces three things she defined:

- the `Qch-binned3` edges;
- the 40 Hz window sampling;
- ETR censoring, notebook path only.

## The check (`m7_fip15_check.py`, 3ch mice: 800886, 818585, 818586; 36 sessions)

**A** executes fip_15's code cells 2, 3, 5, 6, 8, 9, 11, 13, 14 and 18 from the `.ipynb` itself, with the
flat modules and Rachel's functions. Only inputs and output were edited:

- the asset root is the 3ch asset only;
- the trial cache is a temporary file;
- figure saving is off;
- §4's rounding is removed.

**B** runs `select_pairs`, then `load_notebook`, then `run(source="notebook")`.

| quantity (groups of rows in the CSV) | values | max \|diff\| |
|---|---|---|
| §0 sessions per mouse; trial count; every trial's `{da,ne}_{rachel,early,late,full,lat,peak,edge}`, `rewarded`, `RPE_earned` | 15,624 × 18 | 3.6e-15 |
| §0 flat-RPE sessions (818586_2026-01-05), trials before the first reward (86, every flag) | | 0 |
| §0 our `qch_bin` vs the stored `Qch-binned3`; our Rachel window vs her stored `avg_data_z_norm_<ch>_choice_time` (15,599 trials each signal) | | 0 mismatches / 3.6e-15 |
| §1 4 outcome traces and 12 RPE-group traces per mouse (81 lags), keys, time axis | 243 each | 4.5e-7 (float32) |
| §2 size r and p per session (24 cols), per mouse (12) | 36 / 3 | 2e-15 |
| §2 latency: both-latency share by outcome, per-trial `both_ok`, per session (13 cols), per mouse (13) | | 0 |
| §2 all 17 per-animal tables (every column) and their header lines (mean, Wilcoxon p, n) | | 2.8e-15 |
| §4 numbers: mean, p, animals positive, sessions p < 0.05 (17 rows) | | 5.6e-17 |

All 240 rows match, and counts and p values are identical. The float32 traces differ by ≤ 4.5e-7 for one
reason: fip_15 averages float32 session means in float32, while `group_means` averages in float64.

## Default run (DANE_bilateral, S-4 table)

**What was run.**

```
cd code/dane && python -m analysis.task_responses --data-dir /root/capsule/data/DANE_bilateral \
    --out-dir /root/capsule/scratch/dane/m7/fip15
```

- **Run time:** 73 s.
- **Outputs:** `/root/capsule/scratch/dane/m7/fip15/task_responses/`. The full N log is `counts.csv`.
- **S-4 cache:** `scratch/dane/s4/trial_table/` was read only. That folder is now version 2; it differs from v1
  only in lick columns, which this module does not read.

### n at every filter

| step | n | mice |
|---|---|---|
| S-4 trials (296 sessions) | 143,839 | 15 |
| responded | 134,512 | |
| − auto water / − trial after auto water | 1,161 / 1,094 | |
| kept | 132,257 (296 sessions) | 15 |
| **§1 site rule** (≥ 5 sessions with the channel): candidate sites | 40 | 15 |
| − 809487 PL(R) (1 session), − 809491 latNAcc(L) (3 sessions) | 38 sites | 15 |
| latNAcc: site × session traces | 454 (24 sites, 296 sessions, 200,894 kept trials) | 15 |
| PL: site × session traces | 142 (12 sites, 132 sessions, 63,892 trials) | 10 |
| medNAcc (in the tables, not the figures) | 62 (2 sites, 62 sessions) | 2 |
| RPE groups: − `poor_model_fit` sessions (all 10 flagged; flat RPE: none beyond them) | 296 → 286 sessions, −4,222 trials | 15 → 15 |
| RPE groups: − trials before the first reward | −819 | |
| RPE groups in the fits: latNAcc / PL / medNAcc | 286 / 128 / 61 sessions; 192,659 / 61,045 / 28,958 site-trials | 15 / 10 / 2 |
| site × session groups with < 3 trials (not averaged), mostly high-Q unrewarded / rewarded thirds | latNAcc 106, PL 15, medNAcc 4 | |
| **§2 pair rule**: same-side pairs | 134 (session × side) | 10 |
| one side per mouse, ≥ 3 sessions | 127 sessions | 10 |
| kept trials | 57,173 | 10 |
| trials with a latency in both signals (baseline-subtracted peak ≥ 1) | 46,507 (rewarded 87.1 %, unrewarded 76.6 %) | 10 |
| same, raw-peak rule (fip_15's code) | 45,357 (87.3 % / 72.5 %) | 10 |

The pair rule keeps 4 `poor_model_fit` sessions (815334_2025-10-31, 816212_2025-12-10, 818586_2026-01-05,
820691_2026-01-23). Section 2 uses no model, so they stay. Dropping them moves every §2 number by ≤ 0.001
(e.g. within-unrewarded r, Rachel window: 0.114 → 0.113, p 0.010 → 0.014). The figures' DA and NE traces come
from different mouse sets: 15 mice for DA, 10 for NE.

### Averaging unit per section

| section | unit | why |
|---|---|---|
| §1 traces | trials → session mean (≥ 3 trials) → site → animal; mean ± SEM over animals | single-signal question; each site counts once within its mouse, and each mouse once |
| §2 size r, latency ρ, NE − DA latency | r / ρ / median per session → animal mean → Wilcoxon over animals | a DA–NE question, so it needs both signals on the same side. Under the pair rule a mouse has one pair, so animal = site |

### Headline numbers vs the notebook's saved ones

**What is being compared.** The notebook's saved numbers are from 9 mice and 97 sessions (CSV-curated 3ch +
4ch assets, `data_z_norm`). The default run uses 10 mice and 127 sessions (DANE_bilateral, z-scored dF/F; S-4
windows are on the 20 Hz grid and baseline-subtracted). Each cell gives mean of animal means (Wilcoxon p;
animals positive).

| measure | notebook (saved) | default (`_bs`) | default (raw windows) |
|---|---|---|---|
| size r, total, Rachel 0.33–1 | 0.349 (0.004; 9/9) | 0.296 (0.002; 10/10) | 0.328 (0.002) |
| size r, within rewarded, Rachel | 0.205 (0.008; 8/9) | 0.171 (0.004; 9/10) | 0.129 (0.006) |
| size r, within unrewarded, Rachel | 0.153 (0.020; 7/9) | 0.114 (0.010; 8/10) | 0.113 (0.010) |
| size r, total / rew / unrew, early 0–0.5 | 0.192 / 0.165 / 0.123 | 0.121 / 0.104 / 0.068 (p 0.006 / 0.010 / 0.11) | 0.124 / 0.069 / 0.070 |
| size r, total / rew / unrew, late 0.5–2 | 0.321 / 0.143 / 0.121 (p 0.074) | 0.270 / 0.104 / 0.099 (p 0.004 / 0.020 / 0.084) | 0.319 / 0.058 / 0.083 |
| size r, total / rew / unrew, full 0–2 | 0.314 / 0.139 / 0.126 (p 0.055) | 0.253 / 0.097 / 0.089 (p 0.002 / 0.020 / 0.19) | 0.307 / 0.038 / 0.067 |
| size r, total / rew / unrew, Rachel 0.33–1.5 (new) | | 0.294 / 0.134 / 0.102 (p 0.002 / 0.010 / 0.065) | 0.339 / 0.085 / 0.090 |
| size r, total / rew / unrew, data A (new; circular) | | 0.289 / 0.100 / 0.109 (p 0.002 / 0.004 / 0.020) | 0.336 / 0.034 / 0.078 |
| latency ρ, total | 0.218 (0.004; 9/9) | 0.174 (0.002; 10/10) | raw-peak rule 0.172 |
| latency ρ, within rewarded | 0.100 (0.004; 9/9) | 0.089 (0.002; 10/10) | 0.084 |
| latency ρ, within unrewarded | 0.042 (0.004; 9/9) | 0.050 (0.004; 9/10) | 0.054 |
| NE − DA median latency, rewarded (s) | +0.017 (0.73; 4/9) | +0.068 (0.065; 8/10) | +0.066 |
| NE − DA median latency, unrewarded (s) | +0.157 (0.004; 9/9) | +0.208 (0.002; 10/10) | +0.206 |
| share of trials with both latencies, rewarded / unrewarded | 0.875 / 0.765 | 0.871 / 0.766 | 0.873 / 0.725 |

**What changes.** The pattern holds:

- Coupling across all trials is clearly positive.
- Within-outcome coupling is weaker but positive, and strongest in Rachel's window.
- Within-outcome coupling of the full and late windows is not significant for unrewarded trials.
- Latency ρ is positive within both outcomes.
- After an omission NE peaks about 0.2 s later than DA.

The within-outcome r is about 0.03–0.05 lower than the notebook's. Three reasons are possible: a different
mouse set (808054 out, 815334 / 816214 / 820688 / 820691 in), our z-scored dF/F instead of `data_z_norm`, and
baseline subtraction.

**Baseline subtraction matters in two directions.**

- Raw windows give a higher **total** r (0.31–0.34 vs 0.25–0.30; early is about equal). That is consistent with slow shared drift
  in the baseline adding to it.
- Raw windows give a lower **within-rewarded** r in the late and full windows (0.038 vs 0.097 for full).

So the subtracted pre-cue baseline is itself coupled between DA and NE, in a way that differs by outcome. The
notebook's raw `data_z_norm` numbers sit between the two.

**Traces (figures).**

- DA latNAcc: the rewarded peak does not change with RPE; after an omission the dip deepens as RPE falls.
- NE PL: the rewarded response grows with RPE after about 0.5 s; there is little RPE order on unrewarded trials.

This agrees with M-7 step 2's terms (NE RPE | rewarded 0.31, DA RPE | unrewarded 0.48 in Rachel's window).

### Figures

`/root/capsule/scratch/dane/m7/fip15/task_responses/` holds `task_rachel_0.33_1`, `task_early_0_0.5`,
`task_late_0.5_2`, `task_full_0_2`, `task_rachel_0.33_1.5` and `task_data_A`, as `.png` and `.pdf`. Each has the
same panels:

- a–b: traces by outcome, minus the pre-cue baseline;
- c: DA–NE r of the window means;
- d: latency ρ;
- e–h: traces by RPE group.

They differ only in the shaded window and panel c. `data_A` shades each region's own window.

### Other explanations, one per result

- **Total DA–NE r of response size.** Much of it is the shared outcome effect: both signals are larger
  after reward. That is why the within-outcome values are the ones that test trial-by-trial coupling.
- **Within-outcome r (0.10–0.17).** Shared trial variables could drive both signals: lick vigour and number
  (M-7 step 3a shows licking follows RPE), RPE itself (M-7 step 2's residual r after outcome + RPE is about
  0.09–0.14), or arousal. It does not need a DA–NE interaction.
- **Raw vs baseline-subtracted.** A slow common drift (z-scoring over the session, bleaching, state) adds to
  the raw total r. The subtracted baseline can also add noise that is anti-correlated with the window value.
- **Latency ρ.** Both peaks follow the first lick, so variable reaction time and licking move both latencies
  together. Pinning this down needs the latency measured from the choice, or a partial ρ on RT (not done).
- **NE later than DA after omissions (+0.2 s).** This may be indicator kinetics (GCaMP in LC axons vs dLight)
  and peak shape. With a broad NE response, a small dip-related DA peak can sit early. It is not a timing
  claim about the brain.
- **RPE-ordered NE on rewarded trials, late.** This may be longer or more vigorous licking after a less
  expected reward (M-7 step 3a), not an RPE signal in NE.

## Open items

- The peak threshold rule: fip_15's text says "≥ 1 above the pre-cue baseline", but its code compares the raw
  value. The default uses the baseline-subtracted rule; the raw rule is in `numbers.csv` ("raw-peak rule")
  and changes ρ by ≤ 0.005. Matt to pick.
- Latency is measured from the go cue, so it includes RT. A version from the choice, or one partialled on RT,
  would separate the two.
- The plan's status row for M-7 is not edited here, to avoid conflicts; update it on merge ("fip_15 ported").
- S-4b (held-out data windows) would replace `data_A` here as in step 2.

## Choices I made

- **Default signal and windows: S-4** (z-scored dF/F; `<w>_bs` = minus the pre-cue baseline; S-4's 20 Hz
  nearest-sample windows, end exclusive, cut at the next go cue). The alternative is fip_15's `data_z_norm`
  with 40 Hz interpolated windows (`--source notebook`; checked on the 3ch asset only). It matters for
  absolute values; the pattern holds (table above).
- **Raw windows reported next to `_bs`.** Baseline subtraction moves total r up by about 0.04 when off, and
  within-rewarded r down by up to 0.06. That matters for interpretation, so both are in `numbers.csv`.
- **Traces minus the pre-cue baseline** (fip_15 plotted raw `data_z_norm`). Alternative: raw z. This affects
  only the y offset of the traces.
- **Traces censored at the next go cue** (S-4), not at the previous or next choice (Rachel's ETR). This
  rarely matters within 3 s.
- **Latency threshold on the baseline-subtracted peak**, following the notebook's text rather than its code.
  The raw rule is also reported. It changes ρ by ≤ 0.005 and the unrewarded both-latency share from 72.5 to
  76.6 %.
- **Trials = S-4 `kept`**, which also drops the trial after auto water (1,094). fip_15 kept those trials.
  This likely matters little.
- **Selection:** the site rule for §1 (single signal, FIP only, ≥ 5 sessions, as M-7 step 2) and the pair
  rule for §2. medNAcc (2 mice) is in the tables but not the figures.
- **`poor_model_fit`:** dropped only from the RPE groups, the one part that uses the model (as M-7 and plan
  decision 6, "in RPE analyses"). It is kept in the outcome traces and in §2. Dropping it everywhere changes
  §2 by ≤ 0.001.
- **Flat-RPE rule and before-first-reward exclusion kept** from fip_15. With `poor_model_fit` dropped, no
  session is flat on DANE_bilateral.
- **All six S-4 window sets get a figure** (fip_15 had four). `data_A` is circular until S-4b.
- **Averaging session → site → animal** (fip_15: session → animal). Under the pair rule the two are the same.
- **Traces kept in float32**, as fip_15 does. The check tolerance for traces is therefore 1e-5 (largest
  difference 4.5e-7).
- **Colours** follow M-7: DA and NE region colours from `shared.style`, rewarded orange, RPE groups in
  Oranges / Greys as fip_15. fip_15 used vermillion for DA and blue for NE.
