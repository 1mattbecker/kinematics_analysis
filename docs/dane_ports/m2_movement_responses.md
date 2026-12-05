# M-2 `movement_responses`: Code Ocean run against `fip_12_movement_events`

_2026-12-05, branch `remote/dane-m2-movement-responses` (off `remote/dane-movement` `1b66025`)._

**Short version.** On identical input, the module reproduces `fip_12`'s own code exactly:
every per-session count, response and trace is identical (max difference 0.0) over 56
sessions and 8 animals. It does **not** reproduce the notebook's saved headline numbers. Those
came from the CSV-curated 3-channel asset plus the 4-channel rebuild `ddcccb0f`
(`DANE_4channels_curated`), and the rebuild is not attached to this capsule. Every available
substitute loses animal 808054, and most of 809491's sessions, from the pair rule. The cause:
`DANE_bilateral` curation dropped their PL fibers. So all 17 numbers in the notebook's table
are "Mismatch, input". Sign and p < 0.05 agree in 16 of 17. The one that changes is
**DA, movement without licking**: notebook 0.082 (p = 0.039, 8/9), module 0.064 (p = 0.11, 7/8).

## 1. What the module does, input, run command, run time

`code/dane/analysis/movement_responses.py` ports `fip_12` §1–3:

- §1: DA, NE and ME around ME onsets, and ME onsets per minute.
- §2: four movement types, each response = mean over 0–1 s minus mean over −1 to −0.2 s:
  - instructed lick bouts (starting ≤ 2 s after a go cue), split into rewarded and unrewarded;
  - uninstructed lick bouts;
  - ME onsets with no lick in −0.5…+1 s, in "quiet" context.
- §3: a table of animal means, Wilcoxon p against 0, and animals positive.

It has a pair-rule mode (headline) and a site-rule mode (left untouched).

**Changes in this step.** All are optional, and no existing signature changed.

- `select_pairs(..., sessions=None)` and `main(..., sessions=None, png=True)`, plus the CLI flag
  `--sessions-file` (a CSV with a `ses_idx` column). They restrict the session table to a list
  before the pair rule, and the log reports requested sessions that are not in the asset.
- Every figure is now saved as PNG at dpi 150 next to the PDF (helper `_save`).
- Usage block updated.
- New `code/dane/fig/fig_movement_responses.py`.

**Which asset made the notebook's saved outputs.** Cell 5 of `fip_12` prints
`FIP asset 3ch: .../results-a278f830-...` and `FIP asset 4ch: .../results-ddcccb0f-...`.
These are the CSV-curated `DANE_3channels_curated` and `DANE_4channels_curated`, run on Matt's
laptop. It was not `DANE_bilateral`.

What is attached here:

- `DANE_3channels_curated`: attached.
- `ddcccb0f`: not attached under any name.
- `DA_NE_4channels`: an older 4-channel asset. Its channels are named by fiber index
  (`G_0_dff-...`), it has no `df_curation`, and it lacks 809487 and 815334. Not usable.
- `/root/capsule/scratch/fip/pairs.pkl`: built from `DANE_bilateral` (127 pairs). It is not the
  notebook's cache.

**The notebook's 97 sessions** are `inputs/me_sessions_fip_curated.csv`, column
`used_in_fip05_07`. That gives 97 sessions; per animal, 3ch: 800886 = 5, 818585 = 8,
818586 = 23; 4ch: 808054 = 16, 809487 = 8, 809491 = 20, 815334 = 4, 816212 = 8, 816214 = 5.
With ME, the 3ch animals give 4, 7 and 22 sessions, which matches the notebook's printed
counts. I copied the list to `/root/capsule/scratch/dane/movement_responses/_inputs/fip12_sessions.csv`.

**Inputs I ran on** (ME table `fa56230e` at `/root/capsule/data/fip_motion_energy_aligned` throughout):

| Run (folder under `/root/capsule/scratch/dane/movement_responses/`) | FIP input | Settings |
|---|---|---|
| `fip12_hybrid_nbwindow` (**the comparison run**) | "hybrid": a folder of symlinks. 3ch animals → `DANE_3channels_curated` (the notebook's exact input); 4ch animals → `DANE_bilateral` (closest available) | 97-session list, `window=NOTEBOOK_WINDOW`, `events_in_grid=False` (fip_12's grid and event span) |
| `fip12_hybrid_stored` | hybrid | 97-session list, module defaults (z-score over stored rows, events cut to the grid) |
| `fip12_bilateral_nbwindow` | `DANE_bilateral` (the documented `--data-dir`) | 97-session list, notebook window |
| `fip12_3ch_nbwindow` | `DANE_3channels_curated` only | its 36 sessions, notebook window |
| `documented_command_bilateral_all` | `DANE_bilateral`, no session list | module defaults. This is the documented command; it only checks that the command runs |

I did not use the documented command for the comparison. `DANE_bilateral` alone is
reprocessed: `data` differs by up to about 0.03 dF/F per sample from the 3ch asset for the same
session, with otherwise identical trials and events. Its curation also drops PL fibers (see
§2). The hybrid uses the notebook's own input wherever it is attached.

**Commands.** Each run goes through `main()`; the script is at
`/root/capsule/scratch/dane/movement_responses/_scripts/run_one.py`. The equivalent CLI:

```
cd code/dane && python -m analysis.movement_responses \
  --data-dir /root/capsule/scratch/dane/movement_responses/_inputs/hybrid \
  --me-root /root/capsule/data/fip_motion_energy_aligned \
  --out-dir /root/capsule/scratch/dane/movement_responses \
  --sessions-file /root/capsule/scratch/dane/movement_responses/_inputs/fip12_sessions.csv \
  --notebook-window --fig-name fip12_hybrid_nbwindow
```

**Run time.** 33–44 s per run from cold (56–64 sessions), about 1–2 min for the documented
command (127 sessions). The loaded-session caches are in `_cache/` (1.1 GB, scratch only).

**Notebook code on the same input.** `_scripts/nb_replica.py` runs `fip_12` cells 5, 8 and 11
verbatim, using the flat `fip_utils` / `signal_utils` / `stats_utils` / `behavior_utils`
modules, on the hybrid input restricted to the 97 sessions. `_scripts/m2_equivalence.py`
compares it with the module. Over the 56 sessions, the maximum absolute difference is 0.0 for:

- every event count;
- every response (DA, NE, ME × four types);
- onsets per minute;
- every session trace (ME onsets and all four types).

## 2. n at every filter

| Step | Notebook (saved) | Module, hybrid (comparison run) | Module, `DANE_bilateral` + list | Module, documented command |
|---|---|---|---|---|
| Session table | 3ch + 4ch curated assets (not printed) | 172 sessions, 9 animals | 296, 15 | 296, 15 |
| Restricted to the notebook's 97 | n/a | 97 found, 9 animals | 96, 9 (`818586_2026-01-30` not in `DANE_bilateral`) | n/a |
| Same-side DA+NE pairs | (not printed) | 68 session × side, 8 animals | 61, 8 | 134, 10 |
| One side per animal, ≥ 3 sessions | 97 sessions, 9 animals | 64, 8 | 55, 7 | 127, 10 |
| Usable bottom-camera ME | 88, 9 | 56, 8 (8 refused by the video screen) | 48, 7 (7 refused) | 106, 10 (20 refused, 1 no ME row) |

Per animal (pair sessions / with ME):

| Animal | Notebook | Hybrid | Why different |
|---|---|---|---|
| 800886 | 5 / 4 | 5 / 4 | same input |
| 818585 | 8 / 7 | 8 / 7 | same input |
| 818586 | 23 / 22 | 23 / 22 | same input |
| 809487 | 8 / 8 | 8 / 8 | |
| 815334 | 4 / 3 | 4 / 3 | |
| 816212 | 8 / 5 | 8 / 5 | |
| 816214 | 5 / 5 | 5 / 5 | |
| 808054 | 16 / 15 | 0 / 0 | `DANE_bilateral` keeps no PL fiber: `PL(L)` and `PL(R)` are labelled `-unconfirmed` and dropped by `fiber_metrics_curation_permissive` (19 sessions each); its df_fip has only latNAcc L and R |
| 809491 | 20 / 19 | 3 / 2 | In 15 sessions only `latNAcc(R)-DA` is left, in 2 `PL(L)` + `latNAcc(R)` (no same-side pair). `PL(L)` was dropped by `fiber_qc` in 16 sessions and `PL(R)` by `fiber_metrics_curation_permissive` in 22 |

Events per session (mean over animals) are in the numbers table below.

## 3. Numbers

Each cell is mean / Wilcoxon p / animals positive. "Verdict" compares the comparison run
(hybrid, notebook window, 8 animals) with the notebook at the notebook's rounding. **Cause of
every mismatch: input.** Animal 808054 is missing, 809491 has 2 sessions instead of 19, and the
other 4ch animals use `DANE_bilateral`'s reprocessed dF/F instead of `ddcccb0f`. The code itself
is ruled out by §1 (identical output on identical input). With 8 animals the smallest
two-sided p is 0.0078, against 0.0039 with 9, so p values cannot match even where every animal
is positive.

| Measure | Notebook (9 animals) | Hybrid, nb window (8) | Verdict | Hybrid, module default (8) | `DANE_bilateral`, nb window (7) | 3ch only, nb window (3) |
|---|---|---|---|---|---|---|
| ME onsets per minute | 5.091 / 0.0039 / 9/9 | 5.057 / 0.0078 / 8/8 | Mismatch (Δ −0.034), sign and sig. agree | 5.025 / 0.0078 / 8/8 | 5.217 / 0.0156 / 7/7 | 3.781 / 0.25 / 3/3 |
| DA instructed, rewarded | 1.996 / 0.0039 / 9/9 | 2.014 / 0.0078 / 8/8 | Mismatch (+0.018), agree | 2.015 / 0.0078 / 8/8 | 2.012 / 0.0156 / 7/7 | 2.172 / 0.25 / 3/3 |
| DA instructed, unrewarded | 0.315 / 0.0117 / 8/9 | 0.301 / 0.0234 / 7/8 | Mismatch (−0.014), agree | 0.301 / 0.0234 / 7/8 | 0.345 / 0.0312 / 6/7 | 0.254 / 0.25 / 3/3 |
| DA uninstructed lick bout | −0.047 / 0.5703 / 3/9 | −0.059 / 0.3828 / 2/8 | Mismatch (−0.012), agree (n.s.) | −0.059 / 0.3828 / 2/8 | −0.020 / 0.6875 / 2/7 | −0.158 / 0.50 / 1/3 |
| **DA movement, no lick** | 0.082 / **0.0391** / 8/9 | 0.064 / **0.1094** / 7/8 | **Mismatch (−0.018), significance DIFFERS** | 0.060 / 0.1094 / 7/8 | 0.053 / 0.2188 / 6/7 | 0.075 / 0.25 / 3/3 |
| NE instructed, rewarded | 1.272 / 0.0039 / 9/9 | 1.312 / 0.0078 / 8/8 | Mismatch (+0.040), agree | 1.328 / 0.0078 / 8/8 | 1.290 / 0.0156 / 7/7 | 1.455 / 0.25 / 3/3 |
| NE instructed, unrewarded | 0.911 / 0.0039 / 9/9 | 0.935 / 0.0078 / 8/8 | Mismatch (+0.024), agree | 0.948 / 0.0078 / 8/8 | 0.898 / 0.0156 / 7/7 | 1.095 / 0.25 / 3/3 |
| NE uninstructed lick bout | 0.563 / 0.0039 / 9/9 | 0.563 / 0.0078 / 8/8 | Mean matches (Δ < 0.0005); p and n differ (8 animals) | 0.569 / 0.0078 / 8/8 | 0.573 / 0.0156 / 7/7 | 0.546 / 0.25 / 3/3 |
| NE movement, no lick | 0.525 / 0.0078 / 8/9 | 0.399 / 0.0391 / 6/8 | Mismatch (−0.126), agree | 0.407 / 0.0391 / 6/8 | 0.463 / 0.0312 / 6/7 | 0.200 / 0.50 / 2/3 |
| ME instructed, rewarded | 1.627 / 0.0039 / 9/9 | 1.652 / 0.0078 / 8/8 | Mismatch (+0.025), agree | 1.650 / 0.0078 / 8/8 | 1.624 / 0.0156 / 7/7 | 1.668 / 0.25 / 3/3 |
| ME instructed, unrewarded | 1.013 / 0.0039 / 9/9 | 1.057 / 0.0078 / 8/8 | Mismatch (+0.044), agree | 1.056 / 0.0078 / 8/8 | 0.966 / 0.0156 / 7/7 | 1.141 / 0.25 / 3/3 |
| ME uninstructed lick bout | 0.562 / 0.0039 / 9/9 | 0.570 / 0.0078 / 8/8 | Mismatch (+0.008), agree | 0.570 / 0.0078 / 8/8 | 0.570 / 0.0156 / 7/7 | 0.545 / 0.25 / 3/3 |
| ME movement, no lick | 0.469 / 0.0039 / 9/9 | 0.366 / 0.0078 / 8/8 | Mismatch (−0.103), agree | 0.365 / 0.0078 / 8/8 | 0.417 / 0.0156 / 7/7 | 0.143 / 0.25 / 3/3 |
| DA uninstructed − instructed unrewarded | −0.361 / 0.0039 / 0/9 | −0.360 / 0.0078 / 0/8 | Mismatch (+0.001), agree | −0.360 / 0.0078 / 0/8 | −0.365 / 0.0156 / 0/7 | −0.412 / 0.25 / 0/3 |
| DA no-lick movement − uninstructed bout | 0.129 / 0.0742 / 7/9 | 0.123 / 0.1484 / 6/8 | Mismatch (−0.006), agree (n.s.) | 0.119 / 0.1484 / 6/8 | 0.073 / 0.2969 / 5/7 | 0.232 / 0.25 / 3/3 |
| NE uninstructed − instructed unrewarded | −0.348 / 0.0117 / 1/9 | −0.371 / 0.0234 / 1/8 | Mismatch (−0.023), agree | −0.379 / 0.0234 / 1/8 | −0.325 / 0.0469 / 1/7 | −0.549 / 0.25 / 0/3 |
| NE no-lick movement − uninstructed bout | −0.038 / 0.7344 / 4/9 | −0.164 / 0.1953 / 2/8 | Mismatch (−0.126), agree (n.s.) | −0.162 / 0.1953 / 2/8 | −0.110 / 0.4688 / 3/7 | −0.347 / 0.25 / 0/3 |
| Events/session, instructed rewarded | 223.1 | 216.6 | Mismatch | 215.7 | 216.8 | 230.8 |
| Events/session, instructed unrewarded | 255.3 | 249.6 | Mismatch | 248.5 | 249.7 | 247.5 |
| Events/session, uninstructed bout | 211.6 | 313.5 | Mismatch (large) | 313.3 | 319.1 | 151.6 |
| Events/session, movement no lick | 102.7 | 87.2 | Mismatch | 86.1 | 96.0 | 46.0 |
| DA peak at ME onset (z, lag) | 0.47 at 0.00 s | 0.55 at 0.00 s | Height mismatch, lag match | 0.55 at 0.00 | 0.56 at +0.05 | 0.42 at −0.05 |
| NE peak at ME onset | 1.42 at +0.15 s | 1.39 at +0.15 s | Height mismatch, lag match | 1.41 at +0.15 | 1.43 at +0.15 | 1.34 at +0.15 |
| ME peak at ME onset | 3.63 at 0.00 s | 3.54 at 0.00 s | Height mismatch, lag match | 3.54 at 0.00 | 3.53 at 0.00 | 3.65 at 0.00 |

Notes on the larger mismatches:

- **Uninstructed bouts per session** (211.6 vs 313.5) and **movement without licking**
  (NE −0.126, ME −0.103). These measures vary most between animals: the 3 exact-input
  animals give 151.6 bouts per session and NE 0.20, against 313–319 and 0.40–0.46 for the runs
  that include `DANE_bilateral` animals. Losing 808054 (15 sessions) and 18 of 809491's 19
  sessions changes an animal mean of 8–9 animals by this much.
- **Consistency check.** The notebook's 9-animal mean and the 3 exact animals imply a 4ch-animal
  mean of 241.6 uninstructed bouts per session in the notebook. The hybrid's 4ch animals average
  410.6. That is consistent with the missing 808054 and the 2-session 809491 being
  low-uninstructed animals, but it does not prove it.
- **Unexplained beyond "input".** I cannot attribute a mismatch to one animal versus the
  reprocessed dF/F, because the notebook saved no per-animal values. The strip plots show the
  points but not which animal is which.
- **Module default vs notebook window**, on the same input: response means move by ≤ 0.016,
  ME onsets per minute by 0.032, and no p or count of positive animals changes.

## 4. Censoring check

**What it is.** The upstream FIP code censors event-triggered responses: `event_triggered_response`
with `censor=True`, used by `fip_summary.compute_site_etr` and `plot_fip`. Samples after the next
event and before the previous event in the window become NaN. Upstream the censor set is the union
of all alignment times in the session. `fip_12` and the module do **not** censor. They use
`peri_event_grid` and `window_mean_grid` without `censor_after`, and the module docstring says so.

**The check of existing behaviour: done, matches.** By code inspection and by §1's exact
equivalence, the module treats neighbouring events exactly as the notebook does (no censoring).

Session edges:

- **Notebook window** (`NOTEBOOK_WINDOW`, `events_in_grid=False`): the grid runs from first cue
  − 5 s to last cue + 10 s, padded by `np.interp`, which holds the first and last stored values.
  Events go to last cue + 10 s. This is identical to the notebook (§1).
- **Module default**: the grid is clipped to the stored rows and events are cut to it. Over 56
  sessions this drops 40, 47, 6 and 44 events of the four types (mean ≤ 0.8 per session, at most
  33 in one session). The default's own ME onset detection also finds up to 3 more no-lick events
  in a few sessions. Effect on the numbers: ≤ 0.016 on any response mean, 0.032 on onsets per minute (§3).

**How often windows contain a neighbouring event.** Hybrid, notebook window; session mean →
animal mean → mean over animals; `_scripts/censor_check.py`. Percent of events with at least
one other event inside:

| Window | Type | Same type | Any of the 4 types | A go cue | Past the stored FIP rows |
|---|---|---|---|---|---|
| Response window, −1 to +1 s | instructed, rewarded | 1.0 | 1.0 | 97.4 | 0.4 |
| | instructed, unrewarded | 1.9 | 2.0 | 93.7 | 0.5 |
| | uninstructed bout | 7.4 | 7.5 | 0.2 | 0.1 |
| | movement, no lick | 10.6 | 10.6 | 5.8 | 1.5 |
| | ME onset | 16.8 | 57.5 | 40.0 | 1.1 |
| Trace window, −2 to +3 s | instructed, rewarded | 5.3 | 26.2 | 100 | 0.6 |
| | instructed, unrewarded | 9.6 | 24.0 | 100 | 0.6 |
| | uninstructed bout | 37.2 | 62.4 | 28.8 | 0.2 |
| | movement, no lick | 22.8 | 56.1 | 39.9 | 1.5 |
| | ME onset | 40.8 | 83.6 | 67.7 | 1.3 |

Censoring, or any other way of handling neighbours, would be a **new analytic choice**, so I did
not implement it. The options:

1. **Keep no censoring** (as the notebook). This is defensible for the 0–1 s response:
   same-type neighbours fall in that window for ≤ 11% of lick and no-lick events. The −2…+3 s
   traces carry overlap: 23–37% for uninstructed bouts and no-lick movement, 41% for ME onsets.
2. **Censor at neighbours of the same type** (upstream default, `censor_times=None`).
   `peri_event_grid(censor_after=next event)` already supports the forward half; a backward
   cut would need a `censor_before`.
3. **Censor at the union of all movement types and go cues** (upstream's
   `compute_site_etr` convention: the union of all bins). This hits instructed bouts in nearly
   every window, because the go cue precedes them by ≤ 2 s.
4. **Exclude events with a neighbour in the response window** instead of NaN-ing samples. This
   is cleaner for the 0–1 s response and costs about 1–17% of events by type.

Options 2–4 change the pre-window baseline mainly for ME onsets and uninstructed bouts. Whether
it matters can only be known by running one of them; that is Matt's call.

## 5. Figures

All are under `/root/capsule/scratch/dane/movement_responses/`.

- `fip12_hybrid_nbwindow/me_onsets.png`: ME, and DA and NE, around ME onsets (8 animals). Same
  shapes as the notebook's `fip_12_1_me_onsets`: ME peak at 0 s; NE peak 1.39 at +0.15 s against
  1.42; DA peak 0.55 against 0.47. The DA band is wider. Colors differ: the module takes DA blue /
  NE orange from `shared.style`; the notebook used DA vermillion / NE blue.
- `fip12_hybrid_nbwindow/movement_types.png`: traces by movement type per signal, and per-animal
  strips (filled circle = L, triangle = R). Matches the notebook's `fip_12_2_movement_types`
  qualitatively, with the same ordering and shapes. The DA "movement, no lick" star drops from *
  to n.s., as in §3.
- `fip12_hybrid_stored/me_onsets.png`, `.../movement_types.png`: the same with module defaults.
  Visually the same as the line above.
- `fip12_bilateral_nbwindow/me_onsets.png`, `.../movement_types.png`: `DANE_bilateral` only, 7
  animals.
- `fip12_3ch_nbwindow/me_onsets.png`, `.../movement_types.png`: the 3 exact-input animals.
- `documented_command_bilateral_all/me_onsets.png`, `.../movement_types.png`: the documented
  command (full `DANE_bilateral` pair rule, 106 sessions, 10 animals). Not a comparison with the
  notebook.

Each also has a PDF, `numbers.csv`, `responses_by_animal.csv` and `counts.csv` (the n log).

## 6. Choices I made

| Choice | Main alternative | Likely matters? |
|---|---|---|
| Took the notebook's 97 sessions from `inputs/me_sessions_fip_curated.csv` `used_in_fip05_07` (checked: 97 total, 3ch per-animal ME counts match the notebook) | Rerun `fu.inventory_pairs` + `choose_side` on the curated assets (impossible without `ddcccb0f`) | No, if the list is right; the 3ch check supports it |
| Hybrid input: 3ch animals from `DANE_3channels_curated`, 4ch animals from `DANE_bilateral` (symlink folder in scratch) | `DANE_bilateral` for all (the documented command): 7 animals, reprocessed 3ch data | Yes, for n (7 vs 8 animals); response means move by ≤ 0.09, onsets per minute by 0.16 |
| Restricted to the session list **before** the pair rule, so the side is recomputed within the 97 sessions | Fix each animal's side to the notebook's (not recorded anywhere I found) | Only for 809491 (hybrid side L, 3 sessions) |
| Comparison run with `window=NOTEBOOK_WINDOW, events_in_grid=False` | Module defaults (stored rows): also reported, ≤ 0.016 on responses | No |
| `fig_movement_responses.py` calls `main` with module defaults (`/data/DANE_bilateral/`, pair rule, stored window, `/results`) | Pin the notebook's session list or the site rule in the figure script | Yes, for the paper figure; the selection for the figure is Matt's decision |
| PNG at dpi 150 saved next to every PDF (also in site mode) | PDF only (previous behaviour) | No |
| Censoring: not implemented; exposure only measured | See §4 options | Possibly, for traces and ME-onset responses |

## 7. Noticed and open questions

- **Attach `ddcccb0f` (`DANE_4channels_curated`)** to get a true 9-animal reproduction. With it,
  `--data-dir <3ch root> <4ch root>` plus the session list should give the notebook's numbers
  exactly: the code is equivalent (§1).
- **`DANE_bilateral` curation removes animal 808054 from every DA–NE pair analysis** (both PL
  fibers "-unconfirmed") and leaves 809491 with 3 pair sessions. That affects all M modules on the
  pair rule, not only M-2 (H.3 / X-2).
- **The instructed-bout baseline contains the go cue.** For 94–97% of instructed bouts a go cue
  falls in the −1 to +1 s window, and the instructed onset is by definition ≤ 2 s after the cue.
  So the −1 to −0.2 s pre-window often holds the cue response (NE responds to the cue). The
  instructed "response" is therefore relative to a cue-elevated baseline, unlike the
  uninstructed and no-lick types. This bears on the "uninstructed − instructed unrewarded"
  differences. Possible new analysis (not done): baseline before the go cue for instructed bouts.
- **ME onsets per minute** for the 3 exact-input animals is 3.78, against 5.06 for the 8-animal
  hybrid. This is a large between-animal spread in movement rate. A possible moderator, not
  explored.
- **The ME-table swap was not checked file by file.** I did not check that the per-session ME
  parquet values in `fa56230e` equal `e542022e`'s; `e542022e` is not attached. Per-animal ME
  session counts for the 3ch animals match the notebook.
- **Scratch scripts and caches.** My scratch scripts (in `_scripts/`) depend on `_cache/`
  (1.1 GB). Delete `_cache/` when no longer needed.
