# M-5 `transients`: port of `fip_11_transients.ipynb`

_2026-12-05, branch `remote/dane-m5-transients` (off `remote/dane-movement` 1b66025)._

## 1. What was ported, input, run

- `code/dane/analysis/transients.py` ports all of `fip_11` §1-5:
  - §1: detection and the partner rule; rate, solo and shared fractions against a circular-shift chance
    level; chance-corrected coupling with a per-session shift p and z; solo fraction by size and by task
    context; DA/NE traces around shared and solo peaks.
  - §2: the threshold sweep.
  - §3: the lag histogram against a shifted NE train, the centre of the excess, and the matched-pair
    size ρ by context.
  - §4: ME around the four groups (window mean −0.5 to +0.5 s; peak and peak time of the animal-average
    trace), with group-against-group peak comparisons.
  - §5: the numbers table.

  The structure follows `movement_responses.py`: constants; compute functions; `run(recs, roles, seed)`,
  which returns tidy tables and does no plotting; `plot_*(ax, res, ...)` panel functions and four figure
  assemblers; and `main(data_dir, me_root, out_dir, ...)`, which writes tables and then PNG (150 dpi) +
  PDF to `<out_dir>/transients/`. `code/dane/fig/fig_transients.py` calls `main`.
- Helpers ported into the module (not into `shared/`):
  - from `signal_utils`: `detect_transients`, `shift_times`, `coincidence_null`;
  - from `stats_utils`: `shift_p`, `shift_z`;
  - from `fip_utils`: `large_transients`.

  The other helpers it uses are already in `shared/`, and each is identical to its flat original once
  docstrings and comments are stripped: `zscore`, `nearest_partner`, `near_any`, `peri_event_grid`,
  `window_mean_grid`, `label_context`, `group_means`, `animal_means`, `wilcoxon_animals`, `mean_sem`.
- **Input asset.** The notebook's saved outputs come from the **CSV-curated assets**, not from
  DANE_bilateral. Its cell 5 prints `FIP asset 3ch: …/results-a278f830-…` and
  `FIP asset 4ch: …/results-ddcccb0f-…/data` (run locally, `.venv-fip`). Its 97 sessions are the
  `used_in_fip05_07` rows of `inputs/me_sessions_fip_curated.csv`, whose per-animal counts equal the
  notebook's:
  - 36 sessions from 3ch: 800886, 818585, 818586;
  - 61 sessions from the 4ch rebuild: 808054, 809487, 809491, 815334, 816212, 816214.

  What is attached here:
  - `DANE_3channels_curated` (= a278f830) is attached, so the input for these 3 animals is exactly the
    notebook's.
  - **The 4-channel rebuild (`ddcccb0f`, "DANE_4channels_curated") is NOT attached.**
    - `DA_NE_4channels` is the older JSON-curated asset: raw fiber names (`G_0_dff-…`), no `df_curation`,
      different subject ids.
    - `DANE_bilateral` is re-processed: on 800886_2025-08-22 its timestamps are shifted ~17 ms from
      3ch and the PL channel is missing.
    - It is also re-curated: its pair rule keeps only 56 of the 97 notebook sessions, with no 808054 and
      only 3 sessions of 809491.

    So the 6 four-channel animals cannot be reproduced from this capsule.
  - Reproduction was therefore run on the **3ch asset alone**. The pair rule gives exactly the notebook's
    36 sessions for those 3 animals. Per-animal values are checked against the notebook's per-animal
    tables. The 9-animal headline means cannot be computed here (see §3).
- ME table: `fa56230e`, mounted at `/root/capsule/data/fip_motion_energy_aligned`. Its rows for these
  sessions are the same as in e542022e. The video-screen CSV in `shared/inputs` is byte-identical to the
  notebook's `inputs/video_screen_fip.csv`.
- Run command (from `code/dane/`, OMP/MKL/OPENBLAS threads = 5):
  `python -m analysis.transients --data-dir /root/capsule/data/DANE_3channels_curated --me-root /root/capsule/data/fip_motion_energy_aligned --out-dir /root/capsule/scratch/dane --notebook-window --cache-dir /root/capsule/scratch/dane/cache`
  Run time: 29 s (32 s wall), one process.
- RNG alignment check: a scratch script (not committed, described in §3).

## 2. n at every filter

| step | notebook (97-session run) | module (3ch input) |
|---|---|---|
| session table | 3ch + 4ch assets | 183 sessions, 8 animals (3ch) |
| same-side DA+NE pairs | n/p | 38 (5 animals) |
| dropped: < 3 pair sessions | n/p | 820688 (1), 820691 (1) |
| pair rule kept | 97 sessions, 9 animals | 36 sessions, 3 animals (800886 5, 818585 8, 818586 23 = notebook's counts) |
| usable bottom-camera ME (§4) | 88, 9 animals (800886 4, 818585 7, 818586 22, …) | 33, 3 animals (4, 7, 22: match); 3 dropped as `refused` |
| DA peaks ≥ 1 z / large ≥ 2 z | n/p | 42,660 / 22,838 (19,473 with partner, 3,365 solo) |
| NE peaks ≥ 1 z / large ≥ 2 z | n/p | 110,541 / 48,512 (22,307 with partner, 26,205 solo) |
| §4 sessions with ≥ 3 events per group | n/p | 33/33 for all four groups |
| size ρ: animals with ≥ 20 matched pairs | rewarded 9, unrewarded 9, cue-no-response 8, licking 9, quiet 9 | 3, 3, 2, 3, 3 |

(n/p = not printed by the notebook.) All rows are in `counts.csv`.

## 3. Numbers

**Exactly checkable: the notebook's per-animal tables (§1) for the three 3ch animals.**

The module uses one `default_rng(0)`, consumed in the notebook's order. The 3ch sessions come first in
the notebook's session order, so the §1 shift nulls of these 36 sessions get identical draws.

| measure (per animal: median, min, max over sessions) | 800886 | 818585 | 818586 | result |
|---|---|---|---|---|
| large DA / min | 9.510, 8.783, 10.058 | 10.614, 8.801, 12.640 | 8.484, 7.098, 9.392 | Match (all 9 values) |
| large NE / min | 23.705, 20.674, 26.586 | 24.633, 12.823, 28.772 | 16.051, 12.191, 28.563 | Match |
| DA solo fraction | 0.086, 0.080, 0.114 | 0.162, 0.089, 0.251 | 0.162, 0.073, 0.209 | Match |
| NE solo fraction | 0.552, 0.514, 0.609 | 0.530, 0.362, 0.601 | 0.523, 0.385, 0.693 | Match |
| DA coupling | 0.691, 0.596, 0.736 | 0.381, 0.139, 0.580 | 0.594, 0.466, 0.718 | Match (same RNG draws) |
| NE coupling | 0.208, 0.160, 0.243 | 0.162, 0.049, 0.414 | 0.298, 0.112, 0.471 | Match |
| DA shift z (median, min, max); frac p < .05 | 13.7, 9.2, 15.1; 1.0 | 5.9, 1.9, 12.8; 1.0 | 11.4, 7.8, 17.3; 1.0 | Match |
| NE shift z; frac p < .05 | 16.7, 14.0, 19.7; 1.0 | 12.5, 2.7, 15.8; 1.0 | 20.4, 12.5, 25.9; 1.0 | Match |
| §3 excess matched fraction in ±0.5 s | nb 0.191 / module 0.184 | nb 0.069 / 0.066 | nb 0.21 / 0.205 | Match up to Monte Carlo noise. Exact (0.191 / 0.069 / 0.210) with the generator advanced past the 4ch draws |
| schematic window, 800886_2025-09-03 | nb [2272, 2292] / module [2272, 2292] | | | Match |

The §3 null, made exact: the notebook drew §3's one shift per session only after the §1 nulls of all
97 sessions (100 draws × 2 directions each). Its §3 loop runs in sorted-subject order, so the 4ch
animals' draws fall between 800886 and 818585. A scratch script skips 61 × 200 draws after §1 and 61
draws after 800886, and reproduces 0.191 / 0.069 / 0.210 exactly. In the module's own run (3 animals
only), the difference is Monte Carlo noise only. Seed: 0.

**Headline (9-animal) numbers: not reproducible here.** Every across-animal number in the notebook
depends on the 6 four-channel animals, whose input is not attached:

- §1 means and p, and the context table;
- the §2 sweep;
- the §3 lag centre and size ρ;
- §4 window means, peaks, peak times and comparisons;
- §5.

Per the brief, I did not substitute DANE_bilateral. For the record, here are the module's 3-animal values
next to the notebook's 9-animal values. They are not a reproduction, so no Match/Mismatch is given. With 3
animals the smallest Wilcoxon p is 0.25, so every p reads 0.25 or 1.

| measure | notebook (9 animals) | module (3 animals) |
|---|---|---|
| large DA / NE per min | 8.722 / 20.315 | 9.507 / 20.95 |
| DA / NE solo fraction | 0.174 / 0.551 | 0.138 / 0.533 |
| DA / NE coupling | 0.520 / 0.227 | 0.548 / 0.237 |
| lag centre (s, + = NE later) | +0.088 | +0.110 |
| size ρ rewarded / unrewarded / cue-no-resp / licking / quiet | 0.106 / 0.058 / −0.003 / 0.065 / 0.130 | 0.097 / −0.021 / 0.033 / 0.090 / 0.102 |
| ME −0.5…0.5 s: DA with NE / DA solo / NE with DA / NE solo | 1.676 / 1.255 / 1.650 / 1.263 | 1.683 / 1.343 / 1.665 / 1.171 |
| ME solo − with: DA / NE | −0.422 / −0.387 | −0.340 / −0.494 |
| peak ME (same order) | 2.132 / 1.472 / 2.141 / 1.764 | 2.150 / 1.566 / 2.059 / 1.542 |
| time of peak ME (same order) | −0.022 / −0.044 / −0.100 / −0.122 | −0.017 / +0.117 / −0.083 / −0.133 |

The per-animal §1 context table (`solo_by_context_animal.csv`) and the §2 sweep (`threshold_sweep.csv`)
are written out, but the notebook printed only 9-animal means for these, so they cannot be checked.

## 4. Figures (`/root/capsule/scratch/dane/transients/`, PNG + PDF)

- `transients_solo.png`: §1 in the solo view (schematic, rate, solo vs chance, coupling, by size, by
  context, traces around DA and NE peaks). Panel a matches the notebook's peak for peak: same window,
  markers, prominence bars, match windows and "solo" labels. Panels b–h have the same shapes, on 3
  animals instead of 9.
- `transients_shared.png`: the same as shared fractions; same comment.
- `matched_pairs.png`: §3 lag histogram against the shifted NE train, and size ρ by context. Same shape
  as the notebook (excess just after 0); not a numeric match (3 animals).
- `me_at_transients.png`: §4 ME around large DA and NE transients with and without a partner, and the
  window means. Qualitatively the same as the notebook: partnered transients carry more ME than solo
  ones. 3 animals.
- `me_at_transients_peak.png`: §4 peak ME and its time; 3 animals.
- Colors follow `shared.style` (DA = latNAcc blue, NE = PL orange), as `movement_responses` does. The
  notebook used DA vermillion and NE blue, so the colors differ by design.

## 5. Choices I made

- **Reproduce on 3ch only.** The notebook's 4ch input is not attached. The alternative was DANE_bilateral
  restricted to the notebook's sessions, but that keeps only 56 of 97 sessions on re-processed traces,
  so it would not be a reproduction. This matters: the 9-animal headline numbers are unchecked.
- **Grid.** The module's default is `window="stored"` (the `movement_responses` convention). The
  reproduction run used `--notebook-window` (first cue − 5 s to last cue + 10 s, padded). The window
  likely matters a little: the padded edges add flat samples to the z-score and to the duration that
  rates divide by.
- **One RNG, seed 0, consumed in the notebook's order** (§1, then §3). The alternative, a seed per
  session, would make the nulls independent of the selection. Only Monte Carlo-level differences.
- **Size ρ table.** Animal × context cells with fewer than 20 pairs are kept as NaN instead of being
  dropped. No effect on results: the Wilcoxon drops NaN.
- **Numbers table extras.** Beyond the notebook's §5 rows, the table adds the SEM, the chance solo
  fractions, the time of peak ME and the four peak comparisons. Reporting only.
- **Fig script.** `fig_transients.py` points at `/data/DANE_bilateral/`, like the existing fig script.
  That is not the reproduction input; it needs the site/pair decision.

## 6. Noticed / open questions

- Attach `ddcccb0f` (the 2026-09-22 4-channel rebuild) to finish the 9-animal check; the run is the same
  command with two `--data-dir` roots. With both roots, the RNG follows the `ses_idx` sort across both
  assets, not the notebook's 3ch-then-4ch order. So coupling p/z and the §3 null of the 4ch animals would
  differ from the notebook by Monte Carlo noise only.
- Under the pair rule, `DANE_bilateral` gives 127 sessions / 10 animals. It drops 808054 and most of
  809491, and only 56 of the 97 notebook sessions survive. Its curation differs a lot from the CSV-curated
  assets; worth knowing before the site-rule switch.
- Two differences between the 3-animal and 9-animal runs, noted only (no new analysis):
  - On 3 animals, solo NE transients carry less ME relative to partnered ones (−0.49) than on 9 (−0.39).
  - Solo DA's ME peak comes after the DA peak (+0.12 s), not before it (−0.04 s in the notebook).
