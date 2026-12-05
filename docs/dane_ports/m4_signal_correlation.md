# M-4 `signal_correlation`: port of `fip_10_correlation.ipynb`

_2026-12-05, branch `remote/dane-m4-signal-correlation` (off `remote/dane-movement` at `1b66025`)._

## 1. What was ported, input, run

**Ported:** all of `fip_10`, the notebook's three sections, into `code/dane/analysis/signal_correlation.py`, plus
`code/dane/fig/fig_signal_correlation.py`.
- §1: DA × NE in every pair session. Normalized cross-correlation within ±3 s and Welch coherence (51.2-s segments), each against 200 circular shifts of at least 60 s.
- §2: DA–NE, DA–ME and NE–ME on the sessions with a usable bottom camera. Pair-against-pair Wilcoxon tests, and coherence in three bands.
- §3: the numbers table.

The module has the M-2 structure: constants, compute functions, `run(recs, roles)` (tidy tables, no plotting), `plot_*` (panel functions take `ax`; figure assemblers take `res`), `main(data_dir, out_dir, ...)` and a usage block. The circular-shift machinery (`norm_xcorr`, `circular_xcorr`, `xcorr_shift_null`, `coherence_shift_null`, `shift_p`, `shift_z`) is copied unchanged from the flat `signal_utils` / `stats_utils` into the module ("keeps its own coherence nulls"). Nothing in `shared/` was changed. Selection, loading and ME come from `shared.pairs`, `shared.fip_sessions` and `shared.motion_energy`.

**Which asset produced the notebook's saved outputs.** The notebook's first output prints
`FIP asset 3ch: .../results-a278f830-...` and `FIP asset 4ch: .../results-ddcccb0f-.../data`. So the outputs came from the CSV-curated assets, not from `DANE_bilateral`. The run was local, on Matt's laptop.
- **3ch** `a278f830` is attached here as `DANE_3channels_curated`. The pair rule on it gives exactly the notebook's three 3ch animals and session counts: 800886 (5), 818585 (8), 818586 (23).
- **4ch** `ddcccb0f` is **not attached**. `DA_NE_4channels` (`6babbf3d`) is a different, uncurated asset: its fiber-indexed event names (`G_0_dff-...`) give 0 pairs under the pair rule, and it lacks 809487 and 815334. `DANE_bilateral` has no 808054, and its 809491 has 3 sessions where the notebook had 20. The cached `scratch/fip/pairs.pkl` was built from `DANE_bilateral` (127 sessions, 10 animals), not from the notebook's input.
- So the notebook's six 4ch animals (808054, 809487, 809491, 815334, 816212, 816214; 61 of the 97 sessions) **cannot be reproduced** from what is attached.

**What was reproduced:** the notebook's own input for the 3ch animals (`DANE_3channels_curated` = `a278f830`), on the notebook's grid (`--notebook-window`: first go cue − 5 s to last go cue + 10 s). ME comes from `fa56230e`, whose rows for these sessions are those of `e542022e`.

**Run command** (from `code/dane/`, `OMP/MKL/OPENBLAS_NUM_THREADS=5`, one process):

    /opt/conda/bin/python -m analysis.signal_correlation \
        --data-dir /root/capsule/data/DANE_3channels_curated \
        --me-root /root/capsule/data/fip_motion_energy_aligned \
        --out-dir /root/capsule/scratch/dane --notebook-window

**Run time** about 16.5 min (997 s). Nearly all of it is the 200 coherence shifts × 135 session-pairs, single core.
**Outputs:** `/root/capsule/scratch/dane/signal_correlation/`
- tables: `numbers.csv`, `sessions_da_ne.csv`, `sessions_pairs.csv`, `animals_{da_ne,pairs,bands}.csv`, `{pair,band}_comparisons.csv`, `{xcorr,coherence}_curves.csv`, `counts.csv`, `pair_rule.csv`
- figures: 5 figures, each as PNG (dpi 150) and PDF

A second run with the module default (stored-row grid) is in `.../signal_correlation_stored_window/` (see §5).

## 2. n at every filter

| step | notebook (sessions / animals) | module (sessions / animals) |
|---|---|---|
| asset | 3ch `a278f830` + 4ch `ddcccb0f` | 3ch `a278f830` only (4ch not attached) |
| session table | n/a (not printed) | 183 / 8 |
| same-side DA+NE pairs (session × side) | n/a | 38 / 5 |
| dropped: < 3 sessions on the used side | n/a | 820688 (1), 820691 (1) |
| pair rule kept = §1 | **97 / 9** | **36 / 3** (800886 5, 818585 8, 818586 23; same as the notebook for these 3) |
| no usable bottom-camera ME | 9 | 3 (status `refused` in the ME index / screen) |
| with ME = §2 | **88 / 9** | **33 / 3** (800886 4, 818585 7, 818586 22; same as the notebook for these 3) |

The remaining difference (61 sessions, 6 animals; 55 with ME) is entirely the missing 4ch asset.

## 3. Numbers

### 3a. Exact checks on the same input (3ch animals)

**§1 per-animal tables.** The notebook printed, per animal, median, min and max across sessions of: `peak_r`, `peak_r_effect`, `peak_lag`, `coh_band` and `coh_effect`, plus median, min and max of the shift-null z for `peak_r` and `coh_band`. All of these were compared for 800886, 818585 and 818586. **63 / 63 values match** at the printed precision: 3 decimals, and 1 decimal for z. That includes the null-based values (effect sizes and z), because the generator is drawn in the notebook's order and the 3ch sessions come first in the notebook's loop. Script: `compare.py` (scratchpad; the table is reproduced by `analysis.signal_correlation.per_animal_table`).

| measure (§1, DA–NE) | 800886 nb / module | 818585 nb / module | 818586 nb / module |
|---|---|---|---|
| peak r median [min, max] | 0.306 [0.281, 0.339] / same | 0.250 [0.066, 0.290] / same | 0.317 [0.257, 0.395] / same |
| peak r z median [min, max] | 37.5 [27.6, 40.1] / same | 32.7 [5.2, 44.2] / same | 36.2 [24.1, 45.0] / same |
| peak \|r\| − null median | 0.281 [0.259, 0.316] / same | 0.228 [0.043, 0.266] / same | 0.290 [0.234, 0.359] / same |
| peak lag (s) | 0.000 [−0.05, 0.05] / same | 0.275 [0.15, 1.00] / same | 0.100 [0.05, 0.15] / same |
| coherence 0.02–2 Hz | 0.075 [0.066, 0.085] / same | 0.054 [0.014, 0.072] / same | 0.086 [0.055, 0.158] / same |
| coherence z | 92.1 [82.9, 120.8] / same | 65.6 [6.1, 95.7] / same | 94.1 [65.9, 125.5] / same |
| coherence − null median | 0.069 [0.060, 0.079] / same | 0.048 [0.006, 0.066] / same | 0.079 [0.049, 0.143] / same |
| sessions p < 0.05 (xc and coh) | 5/5, 8/8, 23/23 | same | same |

**Example session 800886_2025-09-03** (figure titles and the table in the notebook's §2 example figure):

| value | notebook | module | |
|---|---|---|---|
| §1 DA–NE peak r, lag | +0.31 at +0.00 s | +0.306 at 0.00 s | Match |
| §1 example coherence p | 0.005 | 0.004975 | Match |
| DA–NE peak r / lag / r0 / coh − null | +0.31 / +0.00 / +0.31 / 0.07 | 0.306 / 0.00 / 0.306 / 0.074 | Match |
| DA–ME | +0.38 / +0.00 / +0.38 / 0.15 | 0.381 / 0.00 / 0.381 / 0.152 | Match |
| NE–ME | +0.57 / +0.15 / +0.48 / 0.32 | 0.569 / 0.15 / 0.480 / 0.319 | Match |
| coherence 0.02–2 Hz (null): DA–NE, DA–ME, NE–ME | 0.08 (0.01), 0.16 (0.01), 0.32 (0.01) | 0.080 (0.006), 0.158 (0.006), 0.325 (0.006) | Match |

### 3b. Headline numbers (notebook §3, 9 animals) vs the module (3 animals)

The notebook's headline numbers are means over 9 animals. The module could only run on 3 of them, so every headline row is a **Mismatch, cause: different animals (4ch asset `ddcccb0f` not attached)**. It is not a code difference: 3a shows the code reproduces the same input exactly. The p column cannot match either: the smallest Wilcoxon p with n = 3 is 0.25, against 0.0039 with n = 9. The module values are listed so the next run, with the 4ch asset attached, can be checked against them.

| § | measure | notebook mean (p, pos.) | module, 3 animals (p, pos.) | sessions p<0.05 nb / module |
|---|---|---|---|---|
| 1 | DA–NE peak r | 0.272 (0.0039, 9/9) | 0.281 (0.25, 3/3) | 97/97 / 36/36 |
| 1 | DA–NE peak \|r\| − null median | 0.255 | 0.258 | 97/97 / 36/36 |
| 1 | DA–NE peak lag (s) | 0.023 (0.33, 6/9) | 0.151 (0.5, 2/3) | |
| 1 | DA–NE zero-lag r | 0.260 | 0.260 | |
| 1 | DA–NE coherence − null | 0.064 | 0.062 | 97/97 / 36/36 |
| 1 | grand-mean xcorr peak | +0.265 at +0.05 s | not printed by the module (curve in `xcorr_curves.csv`) | |
| 2 | DA–NE peak r / lag / coh − null | 0.265 / 0.027 / 0.063 | 0.277 / 0.160 / 0.060 | 88/88 / 33/33 |
| 2 | DA–NE coh − null by band (0.02–0.1, 0.1–0.5, 0.5–2 Hz) | 0.127, 0.161, 0.035 | 0.143, 0.170, 0.028 | 86/88, 88/88, 88/88 / 33/33 each |
| 2 | DA–ME peak r / lag / coh − null | 0.326 / −0.059 / 0.115 | 0.324 / −0.236 / 0.127 | 88/88 / 33/33 |
| 2 | DA–ME by band | 0.197, 0.177, 0.096 | 0.195, 0.182, 0.109 | |
| 2 | NE–ME peak r / lag / coh − null | 0.627 / 0.171 (p 0.0039, 9/9) / 0.329 | 0.625 / 0.106 (3/3) / 0.275 | 88/88 / 33/33 |
| 2 | NE–ME by band | 0.684, 0.639, 0.230 | 0.705, 0.598, 0.169 | |
| 2 | zero-lag r DA–NE / DA–ME / NE–ME | 0.255 / 0.308 / 0.581 | 0.258 / 0.302 / 0.588 | |
| 2 | coh 0.02–2 Hz raw DA–NE / DA–ME / NE–ME | 0.070 / 0.121 / 0.335 | 0.067 / 0.133 / 0.282 | |
| 2 | pair comparisons (peak r, coh − null; by band) | e.g. peak r DA–NE − NE–ME −0.362, 0/9 | `pair_comparisons.csv`, `band_comparisons.csv` (n = 3) | |

Means are close (within about 0.03) except the lags and NE–ME coherence. Those differ in the direction expected from which animals are left out: the 4ch animals have short DA–NE lags, and 818585's lags are long.

**§2 shift nulls differ from the notebook even for the 3ch sessions.** The generator continues from §1, which in the notebook ran over all 97 sessions first. Observed values in §2 (peak r, lag, r0, raw coherence) do not depend on the generator, and they match wherever they can be checked (the example session). The 3ch animals' §2 null medians and p values cannot be checked: the notebook printed no per-animal §2 table.

## 4. Figures

All under `/root/capsule/scratch/dane/signal_correlation/`, each also as `.pdf`:

- `da_ne.png`: §1. Example traces and zoom; example cross-correlation and coherence with nulls; animal-mean cross-correlation and coherence; peak r and lag per session by animal. Panels a, b, c and e (example session) match the notebook's figure. Panels d, f, g and h show 3 animals instead of 9. DA and NE are drawn in the `shared.style` region colors (dark blue / orange) instead of the notebook's vermillion / blue.
- `pairs_example.png`: §2, one session. Traces with ME, the three cross-correlations and coherences, and the table. The values match the notebook's figure (table in 3a). Pair colors differ: DA–ME and NE–ME take the DA and NE colors.
- `pairs_summary.png`: §2 over animals. Same shapes as the notebook (NE–ME about 0.62 peak just after 0; DA–ME peak just before 0; DA–NE about 0.27 just after 0), with n = 3, so the stars read n.s.
- `signal_me_xcorr.png`: DA × ME and NE × ME per animal. Same shapes as the notebook, n = 3.
- `pairs_bands.png`: coherence by band. Same ordering as the notebook (NE–ME ≫ DA–ME ≥ DA–NE; all fall in 0.5–2 Hz), n = 3.

## 5. Choices I made

- **Input asset.** I used the 3ch curated asset only, because the notebook's 4ch asset is not attached. The alternative, `DANE_bilateral`, would be the switch the task said not to make yet, and it would not reproduce the notebook (808054 is missing, 809491 has 3 sessions). It matters a lot for the headline n (3 vs 9 animals); it does not matter for the code check.
- **Grid / z-score window.** The checked run uses the notebook's padded grid (`--notebook-window`). The module default is the stored rows (`Z_WINDOW = "stored"`, as in M-2). I ran both: every numbers-table mean changes by ≤ 0.0023, so it does not matter.
- **One generator, seed 0, drawn in the notebook's order** (§1 then §2; cross-correlation shifts before coherence shifts). The alternative is a separate seed per section or session, which would make §2 nulls independent of the session count in §1. That only matters for exact reproduction; nulls with 200 shifts sit far below the observed values (every session has p < 0.05).
- **Example session** fixed to `800886_2025-09-03` (the notebook's). If it is absent, the session whose DA–NE peak r is closest to the median is used (the notebook's fallback).
- **Colors.** DA and NE use `shared.style` region colors, as M-2 does. The DA–NE pair keeps Okabe-Ito reddish purple; DA–ME and NE–ME take the DA and NE colors. Animal markers in the strip plot are local (not in `shared.style`). Presentation only.
- **Numbers table rows added:** §1 raw coherence and §2 zero-lag r, peak |r| effect and raw coherence. The notebook printed these in §2's `report` but not in its §3 table. SEM and n columns were added. No new analyses.
- **Outputs:** PNG at dpi 150 and PDF for every figure. M-2 writes PDF only; PNG was asked for here.
- Unchanged from the notebook: ±3 s lags, 200 shifts, ≥ 60 s minimum shift, 1024-sample Welch segments, the 0.02–2 Hz band (inclusive), band edges `[lo, hi)`, and ME empty bins set to the session mean.

## 6. Noticed / open questions

- **The 4ch asset `ddcccb0f` needs attaching** (as `DANE_4channels_curated`) to reproduce the 9-animal numbers. Its replacement `DANE_bilateral` changes the pair-rule animal set: 808054 is gone, 809491 drops from 20 to 3 sessions, and 820688 and 820691 come in with 19 and 13 sessions. So the switch to `DANE_bilateral` will move the headline numbers through which animals are included, not only through curation.
- `DA_NE_4channels` (`6babbf3d`) is attached but uses fiber-indexed event names. The pair rule finds nothing in it, silently, so anyone pointing a module at it gets 0 sessions.
- Run time is dominated by the coherence null (200 Welch calls per session-pair, about 7 s per session-pair). At about 300 sessions on the site rule this is about 1 h single core. A vectorized Welch (FFT the segments once, roll in the frequency domain is not exact) or fewer shifts would help. Not changed here.
- 818585's DA–NE lag (median +0.275 s, up to +1.0 s) is far from the other animals' (≤ 0.1 s). With only 3 animals it drives the module's mean lag of 0.15 s. It may be worth a look when the full set is back (indicator kinetics, or fiber placement).
- DA–ME peaks at a negative lag (DA before ME) in all 3 animals here (mean −0.24 s), while the notebook's 9-animal mean was −0.06 s, p = 0.48. Not a new analysis, just a flag for the full-set rerun.
